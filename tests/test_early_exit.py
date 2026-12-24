import pytest
import torch
from conftest import wrap

from loop_upcycle.config import POLICIES


@torch.no_grad()
def test_halting_and_telemetry(base, ids):
    m = wrap(base)
    for settings, expected in [
        ({"early_exit_threshold": 1e6}, 1),
        ({"early_exit_threshold": 0}, 3),
        ({"exit_criterion": "logit_entropy", "entropy_threshold": 10}, 1),
        ({"exit_criterion": "logit_entropy", "confidence_threshold": 0.001}, 1),
    ]:
        out = m(ids, return_loop_telemetry=True, **settings)
        t = out.loop_telemetry
        assert (t["exit_loop"] == expected).all()
        for k in ("step_deltas", "relative_deltas", "loop_entropies", "gate_openness"):
            assert t[k].shape == (*ids.shape, 3)
            assert torch.isfinite(t[k]).all() and not t[k][:, :, expected:].any()
        assert t["top_probs"].shape == (*ids.shape, 3, 5)
        torch.testing.assert_close(
            t["top_probs"][:, :, expected - 1], out.logits.softmax(-1).topk(5).values
        )
        if expected == 1:
            torch.testing.assert_close(out.logits, m(ids, num_loops=1).logits)


@pytest.mark.parametrize("policy", POLICIES)
@torch.no_grad()
def test_partial_exit_reduces_real_projection_work(base, ids, policy):
    m = wrap(base, "per_token_update_gate", kv_policy=policy, local_window_size=3)
    one = m(ids, num_loops=1, return_loop_telemetry=True)
    tau = one.loop_telemetry["relative_deltas"].median().item()
    work = []

    def count(mod, args):
        work.append(args[0].numel() // 64)

    handle = base.model.layers[1].self_attn.q_proj.register_forward_pre_hook(count)
    out = m(ids, early_exit_threshold=tau, use_cache=True, return_loop_telemetry=True)
    handle.remove()
    stopped = out.exit_loop == 1
    assert stopped.any() and not stopped.all()
    assert sum(work) == out.exit_loop.sum().item() < ids.numel() * 3
    torch.testing.assert_close(out.core_hidden_state[stopped], one.core_hidden_state[stopped])
    if policy == "token_selective":
        assert out.past_key_values.entries == ids.numel() * 2 + 2 * sum(work)
    cache = out.past_key_values
    more = m(ids[:, :1], early_exit_threshold=tau, use_cache=True, past_key_values=cache)
    assert torch.isfinite(more.logits).all()
