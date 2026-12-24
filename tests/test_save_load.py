from copy import deepcopy

import pytest
import torch
from conftest import make_base, wrap

from loop_upcycle import LoopedCausalLMWrapper
from loop_upcycle.config import BRIDGES


@pytest.mark.parametrize("bridge", BRIDGES)
@pytest.mark.parametrize("lora", [False, True])
@torch.no_grad()
def test_roundtrip_and_merge(tmp_path, base, ids, bridge, lora):
    fresh = deepcopy(base)
    m = wrap(base, bridge)
    if lora:
        m.attach_lora(4)
    m.eval()
    for p in m._weights().values():
        p.add_(0.03 * torch.randn_like(p))
    before = m(ids).logits
    m.save_pretrained(tmp_path)
    assert sorted(f.name for f in tmp_path.iterdir()) == [
        "loop_adapters.safetensors",
        "loop_config.json",
    ]
    restored = LoopedCausalLMWrapper.from_pretrained(tmp_path, base_model=fresh)
    assert torch.equal(before, restored(ids).logits)
    if lora:
        restored.merge_lora()
        assert not any("lora_" in k for k, _ in restored.named_parameters())
        torch.testing.assert_close(before, restored(ids).logits, atol=1e-5, rtol=1e-4)


def test_reject_different_base(tmp_path, base):
    wrap(base).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="architecture"):
        LoopedCausalLMWrapper.from_pretrained(tmp_path, base_model=make_base(layers=5))
