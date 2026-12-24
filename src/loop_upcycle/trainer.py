"""Two-stage gate and PEFT optimization on text or prompt/completion pairs."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from rich.progress import Progress

from .config import depth


@dataclass
class TrainingConfig:
    warmup_steps: int = 100
    joint_steps: int = 200
    max_loops: int = 3
    sample_loop_depth: bool = True
    gate_lr: float = 2e-4
    joint_lr: float = 1e-4
    lora_r: int = 16
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    contraction_weight: float = 0.0
    supervision_weight: float = 0.0
    gradient_checkpointing: bool = True
    batch_size: int = 1
    max_length: int = 512
    seed: int = 42
    wandb_project: str | None = None

    def __post_init__(self):
        depth(self.max_loops)
        if self.max_loops < 2 or self.batch_size < 1 or self.max_length < 2:
            raise ValueError("Training needs at least two passes, two tokens and one example")
        if (
            min(
                self.warmup_steps,
                self.joint_steps,
                self.lora_r,
                self.contraction_weight,
                self.supervision_weight,
            )
            < 0
            or self.warmup_steps + self.joint_steps < 1
        ):
            raise ValueError("Invalid stage configuration")
        if min(self.gate_lr, self.joint_lr) <= 0:
            raise ValueError("Learning rates must be positive")


def read_dataset(source, seed=42):
    """Return an indexable dataset of strings or mappings."""
    if source == "synthetic":
        from .eval.benchmarks import tasks

        return [
            {"prompt": t.prompt, "completion": t.answer}
            for t in tasks(64, seed)
            if t.group == "manipulation"
        ]
    if source == "gsm8k":
        from datasets import load_dataset

        return load_dataset("openai/gsm8k", "main", split="train")
    with open(source, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_batch(records, tokenizer, max_length, device):
    examples = []
    eos = tokenizer.eos_token_id
    for row in records:
        if isinstance(row, str):
            row = {"text": row}
        if "text" in row:
            tokens = tokenizer.encode(row["text"], add_special_tokens=True)
            targets = tokens.copy()
        else:
            prompt = row["prompt"] if "prompt" in row else row["question"] + "\nAnswer:"
            answer = row["completion"] if "completion" in row else row["answer"]
            src = tokenizer.encode(prompt, add_special_tokens=True)
            dst = tokenizer.encode(str(answer), add_special_tokens=False)
            if not dst:
                raise ValueError("Empty completion")
            tokens = src + dst
            targets = [-100] * len(src) + dst
        if eos is not None and tokens and tokens[-1] != eos:
            tokens.append(eos)
            targets.append(eos)
        if len(tokens) < 2:
            raise ValueError("Each record needs at least two tokens")
        examples.append((tokens[-max_length:], targets[-max_length:]))
    width = max(len(x) for x, _ in examples)
    ids = torch.full((len(examples), width), tokenizer.pad_token_id or 0, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (tokens, targets) in enumerate(examples):
        ids[i, : len(tokens)] = torch.tensor(tokens)
        labels[i, : len(tokens)] = torch.tensor(targets)
        mask[i, : len(tokens)] = 1
    return {
        "input_ids": ids.to(device),
        "labels": labels.to(device),
        "attention_mask": mask.to(device),
    }


@torch.no_grad()
def clip_gradients(parameters):
    """Scale before accumulating squares so finite large gradients stay measurable."""
    params = [p for p in parameters if p.grad is not None]
    if not params:
        raise RuntimeError("No gradient path to a trainable parameter")
    peak = torch.stack([p.grad.detach().abs().amax().float() for p in params]).amax().item()
    if not math.isfinite(peak):
        raise FloatingPointError("Nonfinite adapter gradient")
    scale = max(peak, 1.0)
    if scale > 1:
        for p in params:
            p.grad.div_(scale)
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    return norm.item() * scale


class UpcycleTrainer:
    def __init__(self, model, tokenizer, config=None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or TrainingConfig()
        self.rng = random.Random(self.config.seed)

    def prepare_stage(self, stage):
        if stage not in (1, 2):
            raise ValueError("Stage must be 1 or 2")
        m, c = self.model, self.config
        if stage == 2 and c.lora_r and not m.config.lora_r:
            m.attach_lora(c.lora_r, c.target_modules)
        for name, p in m.named_parameters():
            p.requires_grad_(name.startswith("bridge.") or (stage == 2 and ".lora_" in name))
        m.train()
        m.gradient_checkpointing = c.gradient_checkpointing
        return torch.optim.AdamW(
            [p for p in m.parameters() if p.requires_grad],
            lr=c.gate_lr if stage == 1 else c.joint_lr,
            eps=1e-6,
            weight_decay=0.01,
        )

    def train_step(self, batch, optimizer, loops):
        c = self.config
        optimizer.zero_grad(set_to_none=True)
        out = self.model(
            **batch,
            num_loops=loops,
            contraction_weight=c.contraction_weight,
            supervision_weight=c.supervision_weight,
            early_exit_threshold=0.0,
            entropy_threshold=0.0,
            confidence_threshold=1.0,
        )
        if not torch.isfinite(out.loss):
            raise FloatingPointError("Nonfinite loss")
        # A depth-one sample has no bridge path. During warmup it is a baseline measurement.
        if out.loss.requires_grad:
            out.loss.backward()
            group = optimizer.param_groups[0]
            norm = clip_gradients(group["params"])
            # Adam normalizes the first update even after gradient clipping. Limit
            # the step size independently when a raw residual has a large scale.
            scheduled = group["lr"]
            self.last_lr = group["lr"] = min(scheduled, 0.05 / max(norm, 1e-12))
            try:
                optimizer.step()
            finally:
                group["lr"] = scheduled
            return out.loss.item(), norm
        self.last_lr = 0.0
        return out.loss.item(), 0.0

    def fit(self, dataset, output):
        if not len(dataset):
            raise ValueError("Empty training data")
        c = self.config
        torch.manual_seed(c.seed)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        run = None
        if c.wandb_project:
            import wandb

            run = wandb.init(project=c.wandb_project, config=vars(c))
        history = []
        try:
            with (
                (output / "train.jsonl").open("a", encoding="utf-8") as log,
                Progress() as progress,
            ):
                for stage, steps in enumerate((c.warmup_steps, c.joint_steps), start=1):
                    if not steps:
                        continue
                    opt = self.prepare_stage(stage)
                    task = progress.add_task(f"Stage {stage}", total=steps)
                    peak = opt.param_groups[0]["lr"]
                    ramp = max(1, steps // 10)
                    for i in range(steps):
                        factor = (
                            (i + 1) / ramp
                            if i < ramp
                            else (1 + math.cos(math.pi * (i - ramp + 1) / (steps - ramp + 1))) / 2
                        )
                        lr = opt.param_groups[0]["lr"] = peak * factor
                        loops = (
                            self.rng.randint(1, c.max_loops) if c.sample_loop_depth else c.max_loops
                        )
                        samples = [
                            dataset[self.rng.randrange(len(dataset))] for _ in range(c.batch_size)
                        ]
                        batch = make_batch(samples, self.tokenizer, c.max_length, self.model.device)
                        loss, norm = self.train_step(batch, opt, loops)
                        row = {
                            "stage": stage,
                            "step": i + 1,
                            "loops": loops,
                            "loss": loss,
                            "grad_norm": norm,
                            "lr": self.last_lr,
                            "scheduled_lr": lr,
                        }
                        history.append(row)
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        if run is not None:
                            run.log(row)
                        progress.advance(task)
                    del opt
                    self.model.save_pretrained(output)
        finally:
            if run is not None:
                run.finish()
            self.model.eval()
        return history
