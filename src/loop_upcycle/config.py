"""Portable adapter metadata. All layer boundaries are half-open."""

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

BRIDGES = ("prelude_anchor", "block_attnres_lowrank", "per_token_update_gate")
POLICIES = ("per_loop_full", "hybrid_shared_window", "last_loop_only", "token_selective")
CRITERIA = ("latent_convergence", "logit_entropy")


def depth(value: int) -> int:
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError("Depth must be an integer between 1 and 8")
    return value


@dataclass(frozen=True)
class LoopedTransformerConfig:
    prelude_end: int | None = None
    core_end: int | None = None
    num_loops: int = 3
    bridge_type: str = "block_attnres_lowrank"
    anchor_mode: str = "gated"
    block_size: int = 2
    gate_rank: int = 64
    kv_policy: str = "per_loop_full"
    local_window_size: int = 512
    exit_criterion: str = "latent_convergence"
    early_exit_threshold: float = 0.0
    entropy_threshold: float = 0.0
    confidence_threshold: float = 1.0
    base_model_name_or_path: str = ""
    num_layers: int | None = None
    hidden_size: int | None = None
    model_type: str = ""
    lora_r: int = 0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")

    def __post_init__(self):
        depth(self.num_loops)
        for key, options in (
            ("bridge_type", BRIDGES),
            ("anchor_mode", ("add", "gated")),
            ("kv_policy", POLICIES),
            ("exit_criterion", CRITERIA),
        ):
            if getattr(self, key) not in options:
                raise ValueError(f"{key} must be one of {options}")
        for x in (self.block_size, self.gate_rank, self.local_window_size):
            if type(x) is not int or x <= 0:
                raise ValueError("Block size, rank and window must be positive integers")
        for x in (self.prelude_end, self.core_end, self.lora_r):
            if x is not None and (type(x) is not int or x < 0):
                raise ValueError("Invalid layer boundary or LoRA rank")
        if (
            any(
                not math.isfinite(x) or x < 0
                for x in (self.early_exit_threshold, self.entropy_threshold)
            )
            or not 0 <= self.confidence_threshold <= 1
        ):
            raise ValueError("Invalid exit threshold")
        object.__setattr__(self, "target_modules", tuple(self.target_modules))

    def resolve(self, layers: int, width: int, kind: str, name: str = ""):
        if (
            self.num_layers not in (None, layers)
            or self.hidden_size not in (None, width)
            or self.model_type not in ("", kind)
        ):
            raise ValueError("Adapter and base architecture differ")
        start = layers // 4 if self.prelude_end is None else self.prelude_end
        end = layers - layers // 4 if self.core_end is None else self.core_end
        if not 0 <= start < end <= layers:
            raise ValueError(f"Expected 0 <= prelude_end < core_end <= {layers}")
        return replace(
            self,
            prelude_end=start,
            core_end=end,
            num_layers=layers,
            hidden_size=width,
            model_type=kind,
            base_model_name_or_path=self.base_model_name_or_path or str(name),
        )

    @property
    def layout(self):
        if self.num_layers is None or self.prelude_end is None or self.core_end is None:
            raise ValueError("Resolve the config against a model first")
        return (self.prelude_end, self.core_end - self.prelude_end, self.num_layers - self.core_end)

    def effective_depth(self, num_loops=None):
        a, b, c = self.layout
        return a + depth(self.num_loops if num_loops is None else num_loops) * b + c

    def save(self, path):
        Path(path).write_text(
            json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
