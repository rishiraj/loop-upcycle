from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Bridge = Literal["prelude_anchor", "block_attnres_lowrank", "per_token_update_gate"]
Policy = Literal["per_loop_full", "hybrid_shared_window", "last_loop_only", "token_selective"]


class LoopOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    loop_depth: int | None = Field(None, ge=1, le=8)
    bridge_type: Bridge | None = None
    kv_policy: Policy | None = None
    early_exit_threshold: float | None = Field(None, ge=0)
    exit_criterion: Literal["latent_convergence", "logit_entropy"] | None = None
    entropy_threshold: float | None = Field(None, ge=0)
    confidence_threshold: float | None = Field(None, ge=0, le=1)
    return_telemetry: bool = False


class Message(BaseModel):
    role: Literal["developer", "system", "user", "assistant"]
    content: str = Field(max_length=65536)


class Generation(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    max_tokens: int = Field(32, ge=1, le=2048)
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stream: bool = False


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(Generation):
    model: str = "loop-upcycle"
    messages: list[Message] = Field(min_length=1, max_length=128)
    loop_config: LoopOptions = Field(default_factory=LoopOptions)
    max_completion_tokens: int | None = Field(None, ge=1, le=2048)
    n: Literal[1] = 1
    stop: str | list[str] | None = None
    stream_options: StreamOptions | None = None

    @model_validator(mode="after")
    def stop_strings(self):
        if self.stop is not None:
            strings = [self.stop] if isinstance(self.stop, str) else self.stop
            if not 1 <= len(strings) <= 4 or any(not 0 < len(s) <= 256 for s in strings):
                raise ValueError(
                    "Provide up to four nonempty stop strings of at most 256 characters"
                )
        return self


class CompareRequest(Generation):
    prompt: str = Field(min_length=1, max_length=65536)
    loop_depth: int = Field(3, ge=1, le=8)
    loop_config: LoopOptions = Field(default_factory=LoopOptions)

    @model_validator(mode="after")
    def deterministic(self):
        if self.temperature != 0:
            raise ValueError("Compare uses greedy decoding")
        return self


class Candidate(BaseModel):
    token: str
    token_id: int
    probability: float


class TokenTrace(BaseModel):
    token: str
    token_id: int
    exit_loop: int
    step_deltas: list[float]
    relative_deltas: list[float]
    loop_entropies: list[float]
    gate_openness: list[float]
    candidates: list[list[Candidate]]


class RunResult(BaseModel):
    text: str
    loop_depth: int
    latency_ms: float
    ttft_ms: float
    peak_vram_bytes: int
    peak_memory_bytes: int
    kv_bytes: int
    tokens: list[TokenTrace]
    finish_reason: Literal["stop", "length"]
    completion_tokens: int


class Comparison(BaseModel):
    baseline: RunResult
    looped: RunResult


class ChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[dict]
    usage: dict[str, int]
    telemetry: RunResult | None = None
