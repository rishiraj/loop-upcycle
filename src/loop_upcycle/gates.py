"""Bridge operations. The first core pass always bypasses the bridge."""

import math

import torch
from torch import nn


def rms(x, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class PreludeAnchor(nn.Module):
    def __init__(self, width, mode="gated"):
        super().__init__()
        self.mode = mode
        if mode == "gated":
            self.alpha = nn.Parameter(torch.zeros(7, width))
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, e, h, loop):
        weight = self.alpha[loop - 2].tanh() if self.mode == "gated" else e.new_ones(())
        return rms(e + weight * h) * self.scale, weight.abs().mean().expand(e.shape[:-1])


class BlockAttnRes(nn.Module):
    def __init__(self, layers, width):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(layers, width) * 0.02)

    def forward(self, blocks, layer):
        # [blocks, batch, sequence, hidden]. Normalize keys, keep values unnormalized.
        scores = (rms(blocks) * self.queries[layer]).sum(-1, dtype=torch.float32)
        weights = (scores / math.sqrt(blocks.size(-1))).softmax(0).to(blocks.dtype)
        return (weights[..., None] * blocks).sum(0)


class _Blend(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(2 * width, rank)
        # x is already normalized by the decoder. The raw residual summary m can
        # be orders of magnitude larger. Start its down-projection conservatively.
        with torch.no_grad():
            self.down.weight[:, width:].mul_(1 / width**0.5)
        self.up = nn.Linear(rank, 2 * width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x, m):
        z = torch.nn.functional.silu(self.down(torch.cat((x, m), -1)))
        f, g = self.up(z).tanh().chunk(2, -1)
        return (1 - f) * x + g * m, (f.abs().mean(-1) + g.abs().mean(-1)) * 0.5


class LowRankQuadGate(nn.Module):
    def __init__(self, width, rank=64):
        super().__init__()
        self.paths = nn.ModuleList(_Blend(width, rank) for _ in range(4))

    def forward(self, index, x, m):
        return self.paths[index](x, m)


class PerTokenUpdateGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(7, width))
        self.bias = nn.Parameter(torch.full((7,), -4.0))

    def forward(self, prev, h, loop):
        g = ((rms(h) * self.weight[loop - 2]).sum(-1) + self.bias[loop - 2]).sigmoid()
        return prev + g.unsqueeze(-1) * (h - prev), g
