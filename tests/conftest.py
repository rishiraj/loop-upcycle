import pytest
import torch
import transformers as hf

from loop_upcycle import LoopedCausalLMWrapper, LoopedTransformerConfig

torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(23)


def make_base(kind="Llama", attention="eager", layers=4):
    extra = {}
    if kind in ("Mixtral", "Qwen2Moe", "Qwen3Moe"):
        extra.update(
            num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32
        )
        extra["num_local_experts" if kind == "Mixtral" else "num_experts"] = 4
    if kind == "Phi3":
        extra.update(original_max_position_embeddings=256, sliding_window=None)
    if kind == "Gemma2":
        extra.update(sliding_window=4, query_pre_attn_scalar=16)
    if kind == "Mistral":
        extra.update(sliding_window=5)
    cfg = getattr(hf, kind + "Config")(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=layers,
        head_dim=16,
        intermediate_size=112,
        vocab_size=128,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        attention_dropout=0.0,
        **extra,
    )
    cfg._attn_implementation = attention
    return getattr(hf, kind + "ForCausalLM")(cfg).eval()


@pytest.fixture
def base():
    return make_base()


@pytest.fixture
def ids():
    return torch.randint(3, 128, (2, 9))


def wrap(base, bridge="block_attnres_lowrank", **kwargs):
    return LoopedCausalLMWrapper(
        base, LoopedTransformerConfig(bridge_type=bridge, gate_rank=8, block_size=1, **kwargs)
    ).eval()
