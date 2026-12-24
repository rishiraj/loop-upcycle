"""Independent stopping decisions, with dense, explicitly masked telemetry."""

from dataclasses import dataclass

import torch


def step_size(current, previous):
    delta = torch.linalg.vector_norm(current.float() - previous.float(), dim=-1)
    return delta, delta / (torch.linalg.vector_norm(previous.float(), dim=-1) + 1e-8)


def distribution(logits):
    logp = logits.float().log_softmax(-1)
    p = logp.exp()
    values, ids = p.topk(min(5, p.size(-1)), dim=-1)
    return -(p * logp).nan_to_num().sum(-1), values, ids


@dataclass
class ExitController:
    criterion: str
    convergence: float
    entropy: float
    confidence: float

    @property
    def enabled(self):
        return (
            self.convergence > 0
            if self.criterion == "latent_convergence"
            else self.entropy > 0 or self.confidence < 1
        )

    def halted(self, relative, entropy=None, probs=None):
        if self.criterion == "latent_convergence":
            return relative < self.convergence
        return (entropy < self.entropy) | (probs[..., 0] > self.confidence)


def telemetry(batch, tokens, loops, vocab, device):
    shape = (batch, tokens, loops)
    data = {
        k: torch.zeros(shape, device=device)
        for k in ("step_deltas", "relative_deltas", "loop_entropies", "gate_openness")
    }
    data["exit_loop"] = torch.zeros(shape[:2], device=device, dtype=torch.long)
    data["top_probs"] = torch.zeros((*shape, min(5, vocab)), device=device)
    data["top_ids"] = torch.full_like(data["top_probs"], -1, dtype=torch.long)
    return data


@torch.no_grad()
def probe(hidden, readout, chunk_size=64):
    """Bound temporary logits memory to chunk_size × vocabulary, even on long prompts."""
    shape = hidden.shape[:-1]
    pieces = [
        distribution(readout(chunk)) for chunk in hidden.flatten(0, -2).split(chunk_size, dim=0)
    ]
    return tuple(torch.cat(group, 0).unflatten(0, shape) for group in zip(*pieces))
