"""Teacher-forced online perplexity using identical prefixes and the same weights."""

import os

import torch

from loop_upcycle.adapters import load_model
from loop_upcycle.config import POLICIES
from loop_upcycle.eval.profiler import PeakMemory

model, tok = load_model(os.getenv("LOOP_MODEL", "tiny"))
text = os.getenv(
    "LOOP_TEXT", "The train travels fifty miles per hour for three hours. It covers 150 miles."
)
ids = tok(text, return_tensors="pt").input_ids.to(model.device)
if ids.size(1) < 2:
    raise ValueError("LOOP_TEXT needs at least two tokens")
print("policy                      PPL    KV KiB    peak MiB", model.device.type)
with torch.inference_mode():
    for policy in POLICIES:
        cache = None
        losses = []
        with PeakMemory(model.device) as mem:
            for i in range(ids.size(1) - 1):
                out = model(
                    ids[:, i : i + 1],
                    num_loops=3,
                    kv_policy=policy,
                    use_cache=True,
                    past_key_values=cache,
                    early_exit_threshold=0.02,
                )
                cache = out.past_key_values
                losses.append(
                    torch.nn.functional.cross_entropy(out.logits[:, 0].float(), ids[:, i + 1])
                )
        print(
            f"{policy:24} {torch.stack(losses).mean().exp().item():7.2f} {cache.bytes / 1024:9.1f} {mem.peak / 2**20:10.1f}"
        )
        del out, cache
