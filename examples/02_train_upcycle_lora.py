"""Train both stages on generated reasoning pairs or set LOOP_DATASET=gsm8k."""

import os

import torch

from loop_upcycle.adapters import load_model
from loop_upcycle.trainer import TrainingConfig, UpcycleTrainer, read_dataset

torch.manual_seed(42)
model, tok = load_model(os.getenv("LOOP_MODEL", "tiny"), bridge="block_attnres_lowrank")
settings = TrainingConfig(
    warmup_steps=4,
    joint_steps=8,
    lora_r=8,
    max_loops=3,
    sample_loop_depth=True,
    gradient_checkpointing=True,
    contraction_weight=1e-4,
    supervision_weight=0.1,
    max_length=256,
    batch_size=1,
    seed=42,
)
data = read_dataset(os.getenv("LOOP_DATASET", "synthetic"), settings.seed)
log = UpcycleTrainer(model, tok, settings).fit(data, os.getenv("LOOP_OUTPUT", "trained"))
print(f"{len(log)} steps · final loss {log[-1]['loss']:.4f}")
