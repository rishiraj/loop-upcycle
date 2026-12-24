"""Dynamic HF cache with physical slots per layer, pass and batch row."""

import inspect
from dataclasses import dataclass

import torch
from transformers.cache_utils import Cache

from .config import POLICIES


@dataclass
class Slot:
    k: torch.Tensor
    v: torch.Tensor
    indices: torch.Tensor | None = None
    end: int = 0


def _append(a, b):
    return torch.cat((a, b), dim=-2) if a is not None else b


class LoopedKVCache(Cache):
    """Pass numbers are one-based. Non-recurrent layers always use pass one.

    A call to begin() sets the absolute prefix length for the entire decoder
    traversal. bind() selects the physical rows for each native attention call.
    """

    is_compileable = False
    is_sliding = property(lambda self: [False] * len(self))

    def __init__(self, policy="per_loop_full", local_window_size=512):
        params = inspect.signature(Cache.__init__).parameters
        if "layers" in params:
            super().__init__(layers=[])
        elif "layer_classes" in params:
            from transformers.cache_utils import DynamicLayer

            super().__init__(layer_classes=DynamicLayer)
        else:
            super().__init__()
        if policy not in POLICIES or local_window_size <= 0:
            raise ValueError("Invalid cache policy or window")
        self.policy = policy
        self.window = local_window_size
        self.reset()

    def reset(self):
        self.slots = {}
        self.length = 0
        self.prefix = None
        self.mask = None
        self.batch = 0
        self.signature = None
        self.bind(1, None, None)

    def begin(self, mask, signature):
        if self.prefix is not None:
            raise RuntimeError("Unfinished cache transaction. Discard this cache after an error")
        if self.signature not in (None, signature) or self.batch not in (0, mask.size(0)):
            raise ValueError(
                "Use a fresh cache after changing depth, bridge, exit settings or batch"
            )
        self.signature = signature
        self.prefix = self.length
        self.length = mask.size(1)
        self.mask = mask
        self.batch = mask.size(0)

    def finish(self):
        self.prefix = None
        self.bind(1, None, None)

    def bind(self, loop, rows, positions):
        self.loop, self.rows, self.positions = loop, rows, positions

    def key_layout(self, device):
        """When a prefill crosses a window boundary, old/new copies need disjoint masks."""
        pos = torch.arange(self.length, device=device)
        if self.policy != "hybrid_shared_window" or self.loop == 1:
            return pos, None
        start = max(0, self.prefix + 1 - self.window)
        end = max(0, self.length - self.window)
        return torch.cat((pos[:end], pos[start:])), end

    def _row(self, layer, row, k, v, idx):
        r = self.loop
        key = (layer, 1 if self.policy == "last_loop_only" else r, row)
        old = self.slots.get(key)
        if r == 1:
            s = Slot(_append(old.k if old else None, k), _append(old.v if old else None, v))
            self.slots[key] = s
            return s.k, s.v

        base = self.slots[layer, 1, row]
        if self.policy == "last_loop_only":
            # Earlier passes already appended the current chunk. Overwrite just its active tokens.
            s = Slot(base.k.index_copy(-2, idx, k), base.v.index_copy(-2, idx, v))
            self.slots[key] = s
            return s.k, s.v

        if self.policy == "token_selective":
            s = Slot(
                _append(old.k if old else None, k),
                _append(old.v if old else None, v),
                torch.cat((old.indices, idx)) if old else idx.clone(),
            )
            self.slots[key] = s
            return base.k.index_copy(-2, s.indices, s.k), base.v.index_copy(-2, s.indices, s.v)

        hybrid = self.policy == "hybrid_shared_window"
        start = max(0, self.prefix + 1 - self.window) if hybrid else 0
        end = max(0, self.length - self.window) if hybrid else 0

        def compose(global_kv, local_kv, fresh):
            if idx.numel() == self.length - self.prefix and self.prefix == 0:
                full = fresh
            elif (
                idx.numel() == self.length - self.prefix
                and old is not None
                and old.end == self.prefix
            ):
                count = self.prefix - start
                full = _append(local_kv[:, -count:, :] if count else None, fresh)
            else:
                full = global_kv[:, start:, :]
                if old:
                    # A row can skip entire passes, leaving gaps between recorded positions.
                    offset = max(0, old.end - local_kv.size(-2))
                    lo = max(start, offset)
                    if old.end > lo:
                        full = full.slice_scatter(
                            local_kv[:, lo - offset :, :],
                            dim=1,
                            start=lo - start,
                            end=old.end - start,
                        )
                full = full.index_copy(-2, idx - start, fresh)
            if not hybrid:
                return full, full
            # Clone to release storage for evicted keys, even after large prefills.
            stored = full[:, -self.window :, :].clone()
            return stored, torch.cat((global_kv[:, :end, :], full), dim=1)

        sk, rk = compose(base.k, old.k if old else None, k)
        sv, rv = compose(base.v, old.v if old else None, v)
        s = Slot(sk, sv)
        s.end = self.length
        self.slots[key] = s
        return rk, rv

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, *args, **kwargs):
        b, _, _n, _ = key_states.shape
        if self.prefix is None:
            # Standard HF use outside the wrapper is a conventional single-pass cache.
            self.batch = b
            for j in range(b):
                key = (layer_idx, 1, j)
                old = self.slots.get(key)
                self.slots[key] = Slot(
                    _append(old.k if old else None, key_states[j]),
                    _append(old.v if old else None, value_states[j]),
                )
            self.length = max(self.length, self.slots[layer_idx, 1, 0].k.shape[-2])
            return self[layer_idx]
        result = [
            self._row(layer_idx, row, key_states[j], value_states[j], self.positions)
            for j, row in enumerate(self.rows)
        ]
        return tuple(torch.stack(t) for t in zip(*result))

    def get_seq_length(self, layer_idx=0, *args, **kwargs):
        if self.prefix is not None:
            return self.prefix
        s = self.slots.get((layer_idx, 1, 0))
        return s.k.size(-2) if s else 0

    def get_mask_sizes(self, cache_position, layer_idx):
        n = cache_position if isinstance(cache_position, int) else cache_position.shape[0]
        return self.get_seq_length(layer_idx) + n, 0

    def get_max_cache_shape(self, *args, **kwargs):
        return -1

    def get_max_length(self):
        return None

    def get_usable_length(self, new_seq_length, layer_idx=0):
        return self.get_seq_length(layer_idx)

    @property
    def bytes(self):
        return sum(
            t.numel() * t.element_size()
            for s in self.slots.values()
            for t in (s.k, s.v, s.indices)
            if t is not None
        )

    @property
    def entries(self):
        return sum(s.k.shape[-2] for s in self.slots.values())

    @property
    def is_initialized(self):
        return bool(self.slots)

    def __len__(self):
        return max((k[0] + 1 for k in self.slots), default=0)

    def __getitem__(self, layer_idx):
        if not 0 <= layer_idx < len(self):
            raise IndexError(layer_idx)
        slots = [self.slots[layer_idx, 1, j] for j in range(self.batch)]
        return torch.stack([s.k for s in slots]), torch.stack([s.v for s in slots])

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def reorder_cache(self, beam_idx):
        order = beam_idx.tolist()
        if any(i < 0 or i >= self.batch for i in order):
            raise ValueError("Invalid batch indices")
        self.slots = {
            (l, r, j): s
            for (l, r, b), s in self.slots.items()
            for j, i in enumerate(order)
            if i == b
        }
        self.batch = len(order)
        if self.mask is not None:
            self.mask = self.mask.index_select(0, beam_idx.to(self.mask.device))

    batch_select_indices = reorder_cache

    def batch_repeat_interleave(self, repeats):
        self.reorder_cache(torch.arange(self.batch).repeat_interleave(repeats))
