"""Measure real decoder calls. Timing excludes tokenizer and text rendering."""

import threading
import time

import psutil
import torch

from ..wrapper import sample_token


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class PeakMemory:
    """CUDA allocator high water mark or sampled process RSS / MPS tensors."""

    def __init__(self, device):
        self.device = device
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.peak = 0

    def sample(self):
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device)
        if self.device.type == "mps":
            return torch.mps.current_allocated_memory()
        return self.process.memory_info().rss

    def _watch(self):
        while not self.stop.wait(0.005):
            self.peak = max(self.peak, self.sample())

    def __enter__(self):
        sync(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.peak = self.sample()
        if self.device.type != "cuda":
            self.thread = threading.Thread(target=self._watch, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if hasattr(self, "thread"):
            self.thread.join()
        sync(self.device)
        self.peak = max(self.peak, self.sample())


def decode(
    model, ids, max_tokens, *, temperature=0.0, top_p=1.0, eos=(), telemetry=False, **kwargs
):
    """Yield one sampled token and its predicting position at a time. Safe to pause between calls."""
    cache = None
    for _ in range(max_tokens):
        with torch.inference_mode():
            result = model(
                ids,
                use_cache=True,
                past_key_values=cache,
                return_loop_telemetry=telemetry,
                logits_to_keep=1,
                **kwargs,
            )
            cache = result.past_key_values
            ids = sample_token(result.logits[:, -1], temperature, top_p).view(1, 1)
            token = ids.item()
        yield token, result
        if token in eos:
            return


@torch.inference_mode()
def profile(model, ids, loops, policy, max_tokens=8, threshold=0.02):
    if ids.size(0) != 1 or max_tokens < 1:
        raise ValueError("Profile one prompt with at least one generated token")
    model.eval()
    steps = 0
    tokens = 0
    with PeakMemory(ids.device) as mem:
        start = time.perf_counter()
        for i, (_, out) in enumerate(
            decode(
                model,
                ids,
                max_tokens,
                num_loops=loops,
                kv_policy=policy,
                early_exit_threshold=threshold,
            )
        ):
            if i == 0:
                sync(ids.device)
                first = time.perf_counter()
            steps += out.exit_loop.sum().item()
            tokens += out.exit_loop.numel()
        sync(ids.device)
        end = time.perf_counter()
    a, b, c = model.config.layout
    # Measure convergence separately to avoid timing logit-lens overhead.
    trace = model(
        ids,
        num_loops=loops,
        early_exit_threshold=threshold,
        kv_policy=policy,
        use_cache=True,
        return_loop_telemetry=True,
    ).loop_telemetry
    means = []
    for r in range(loops):
        active = trace["exit_loop"] > r
        means.append(trace["step_deltas"][..., r][active].mean().item() if active.any() else None)
    return {
        "loops": loops,
        "kv_policy": policy,
        "device": str(ids.device),
        "peak_bytes": mem.peak,
        "kv_bytes": out.past_key_values.bytes,
        "ttft_ms": 1000 * (first - start),
        "tokens_per_second": max_tokens / (end - start),
        "avg_loops": steps / tokens,
        "flops_proxy": (a + c + b * steps / tokens) / (a + b + c),
        "mean_step_deltas": means,
    }
