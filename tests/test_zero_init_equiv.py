import pytest
import torch
import transformers
from conftest import make_base, wrap

from loop_upcycle.config import BRIDGES, LoopedTransformerConfig


@pytest.mark.parametrize("bridge", BRIDGES)
@torch.no_grad()
def test_one_pass(base, ids, bridge):
    expected = base(ids, use_cache=False).logits
    model = wrap(base, bridge)
    assert model.config.layout == (1, 2, 1) and model.config.effective_depth() == 8
    assert torch.allclose(expected, model(ids, num_loops=1).logits, atol=1e-4, rtol=1e-4)
    out = model(ids, num_loops=3)
    h = out.core_hidden_state
    assert torch.isfinite(h).all() and torch.isfinite(out.logits).all()
    # Compare growth after the same scale-normalized entry into the second pass.
    seed = model(ids, num_loops=1).core_hidden_state
    naive = seed / seed.float().square().mean(-1, keepdim=True).sqrt()
    pos = torch.arange(ids.size(1))
    for _ in range(2):
        naive = model._stack(
            naive, 1, 3, pos[None].expand_as(ids), pos, ids.bool(), None, range(2)
        )[0]
    assert h.norm() < 2 * naive.norm()
    if bridge == "block_attnres_lowrank":
        torch.testing.assert_close(out.logits, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "kind",
    [
        k
        for k in (
            "Qwen2",
            "Qwen3",
            "Gemma",
            "Gemma2",
            "Mistral",
            "Mixtral",
            "Qwen2Moe",
            "Qwen3Moe",
            "Phi3",
        )
        if hasattr(transformers, k + "Config")
    ],
)
@torch.no_grad()
def test_decoder_family(kind, ids):
    base = make_base(kind)
    model = wrap(base)
    ref = base(ids, use_cache=False).logits
    for loops in (1, 3):
        torch.testing.assert_close(model(ids, num_loops=loops).logits, ref, atol=1e-4, rtol=1e-4)
    if kind == "Phi3":
        model.bridge["gates"][0].paths[1].up.bias.fill_(0.4)
        assert not torch.allclose(ref, model(ids).logits)


def test_validation(base, ids):
    model = wrap(base)
    for r in (0, 9, -2):
        with pytest.raises(ValueError):
            model(ids, num_loops=r)
    with pytest.raises(ValueError):
        LoopedTransformerConfig(prelude_end=3, core_end=2).resolve(4, 64, "llama")
    assert torch.isfinite(
        wrap(base, "prelude_anchor", anchor_mode="add")(ids, num_loops=8).logits
    ).all()
