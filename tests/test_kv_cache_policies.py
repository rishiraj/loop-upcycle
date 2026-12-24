import pytest
import torch
from conftest import make_base, wrap
from transformers.cache_utils import Cache

from loop_upcycle import LoopedKVCache
from loop_upcycle.config import BRIDGES, POLICIES


def steps(m, ids, **kw):
    cache = None
    scores = []
    for col in ids.split(1, 1):
        out = m(col, past_key_values=cache, use_cache=True, **kw)
        cache = out.past_key_values
        scores.append(out.logits)
    return torch.cat(scores, 1), cache


@pytest.mark.parametrize("bridge", BRIDGES)
@torch.no_grad()
def test_cached_matches_recompute(bridge, ids):
    m = wrap(make_base(attention="sdpa"), bridge)
    for p in m.bridge.parameters():
        p.add_(0.02 * torch.randn_like(p))
    full = m(ids, num_loops=3).logits
    incremental, cache = steps(m, ids)
    torch.testing.assert_close(incremental, full, atol=1e-5, rtol=1e-4)
    assert isinstance(cache, Cache) and cache.entries == ids.numel() * 8
    assert torch.equal(
        m.generate(ids, max_new_tokens=5), m.generate(ids, max_new_tokens=5, use_cache=False)
    )


@pytest.mark.parametrize("policy", POLICIES)
@torch.no_grad()
def test_storage_and_masks(base, ids, policy):
    m = wrap(base, "prelude_anchor", local_window_size=3, kv_policy=policy)
    m.bridge["anchor"].alpha.normal_()
    predicted, cache = steps(m, ids)
    assert cache.get_seq_length() == ids.size(1)
    if policy == "last_loop_only":
        assert cache.entries == ids.numel() * 4 and len(cache.slots) == 8
        assert cache.bytes == ids.numel() * 4 * 2 * 2 * 16 * 4
    else:
        all_at_once = m(ids, use_cache=True)
        torch.testing.assert_close(predicted, all_at_once.logits, atol=1e-5, rtol=1e-4)
        if policy == "hybrid_shared_window":
            for candidate in [cache, all_at_once.past_key_values]:
                assert candidate.entries == 4 * ids.numel() + 4 * ids.size(0) * 3
                assert all(
                    slot.k.size(-2) <= 3 for (_, r, _), slot in candidate.slots.items() if r > 1
                )
    old = cache[0][0]
    cache.reorder_cache(torch.tensor([1, 0, 1]))
    assert torch.equal(cache[0][0], old[[1, 0, 1]])
    cache.reset()
    assert cache.entries == 0 and cache.get_seq_length() == 0


@torch.no_grad()
def test_hf_interface_and_padding(base, ids):
    cache = LoopedKVCache()
    expected = base(ids, use_cache=False).logits
    import inspect

    keyword = (
        "cache" if "cache" in inspect.signature(base.forward).parameters else "past_key_values"
    )
    a = base(ids[:, :4], **{keyword: cache}, use_cache=True).logits
    b = base(ids[:, 4:], **{keyword: cache}, use_cache=True).logits
    torch.testing.assert_close(torch.cat((a, b), 1), expected, atol=1e-5, rtol=1e-4)
    mask = torch.ones_like(ids)
    mask[0, :3] = 0
    m = wrap(base, "per_token_update_gate")
    torch.testing.assert_close(
        m(ids, attention_mask=mask).logits[0, 3:], m(ids[:1, 3:]).logits[0], atol=1e-5, rtol=1e-4
    )


@pytest.mark.parametrize("policy", ["per_loop_full", "hybrid_shared_window", "token_selective"])
@torch.no_grad()
def test_chunked_sparse_prefill(policy, base, ids):
    m = wrap(base, local_window_size=3, kv_policy=policy)
    for p in m.bridge.parameters():
        p.add_(0.01 * torch.randn_like(p))
    first = m(ids, num_loops=1, return_loop_telemetry=True)
    tau = first.loop_telemetry["relative_deltas"].flatten().sort().values[8:10].mean().item()
    config = {"early_exit_threshold": tau, "use_cache": True, "num_loops": 4}
    expected = m(ids, **config)
    cache = None
    results = []
    for part in (ids[:, :2], ids[:, 2:7], ids[:, 7:]):
        current = m(part, past_key_values=cache, **config)
        results.append(current.logits)
        cache = current.past_key_values
    torch.testing.assert_close(expected.logits, torch.cat(results, 1), atol=1e-5, rtol=1e-4)
