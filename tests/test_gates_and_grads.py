import pytest
import torch
from conftest import make_base, wrap

from loop_upcycle.config import BRIDGES
from loop_upcycle.trainer import TrainingConfig, UpcycleTrainer


def test_three_joint_steps(base, ids):
    m = wrap(base)
    trainer = UpcycleTrainer(
        m, None, TrainingConfig(lora_r=4, joint_lr=0.004, sample_loop_depth=False)
    )
    optimizer = trainer.prepare_stage(2)
    batch = {"input_ids": ids, "labels": ids}
    losses = []
    for _ in range(3):
        loss, norm = trainer.train_step(batch, optimizer, 3)
        losses.append(loss)
        assert norm > 0
    assert losses[-1] < losses[0], losses
    assert any(".lora_" in key for key in m._weights())
    assert m.gradient_checkpointing
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, (
                name
            )
        else:
            assert p.grad is None


@pytest.mark.parametrize("bridge", BRIDGES)
def test_gate_only_and_auxiliary_losses(base, ids, bridge):
    m = wrap(base, bridge)
    trainer = UpcycleTrainer(
        m, None, TrainingConfig(contraction_weight=0.001, supervision_weight=0.2)
    )
    opt = trainer.prepare_stage(1)
    assert not any(p.requires_grad for p in m.base_model.parameters())
    _, norm = trainer.train_step({"input_ids": ids, "labels": ids}, opt, 3)
    assert norm > 0
    assert trainer.train_step({"input_ids": ids, "labels": ids}, opt, 1)[1] == 0


@torch.no_grad()
def test_moe_routing(ids):
    m = wrap(make_base("Mixtral"))
    routes = []

    def capture(module, args, output):
        routes.append((output[0] if isinstance(output, tuple) else output).clone())

    layer = m.base_model.model.layers[1]
    handle = getattr(layer, m.decoder.layers[1].ff).gate.register_forward_hook(capture)
    m(ids, num_loops=2)
    torch.testing.assert_close(routes[0], routes[1])
    routes.clear()
    m.bridge["gates"][0].paths[3].up.bias.normal_()
    m(ids, num_loops=2)
    handle.remove()
    assert len(routes) == 2 and not torch.allclose(*routes)
    assert routes[1].argmax(-1).unique().numel() > 1
    assert (routes[0].argmax(-1) != routes[1].argmax(-1)).any()


def test_high_dynamic_range_gradient_clipping():
    from loop_upcycle.trainer import clip_gradients

    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([3e24, 4e24])
    assert clip_gradients([p]) == pytest.approx(5e24, rel=1e-5)
    torch.testing.assert_close(p.grad, torch.tensor([0.6, 0.8]), atol=1e-5, rtol=1e-5)
    p.grad[0] = float("inf")
    with pytest.raises(FloatingPointError):
        clip_gradients([p])
