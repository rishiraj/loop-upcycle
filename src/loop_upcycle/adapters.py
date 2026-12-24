"""Call native decoder layers through short-lived, parameter-sharing views."""

import inspect
import json
from copy import copy
from pathlib import Path

import torch
from torch import nn

QWEN35_GUIDE = (
    "Qwen3.5 hybrid execution uses the notebook in benchmarks/gsm8k-t4/. "
    "The package decoder supports full or sliding attention, without recurrent state."
)


class HybridBackendRequired(ValueError):
    """This checkpoint needs the notebook's separate recurrent state per pass."""


def qwen35_config(name):
    """Recognize the nested and text-only formats even on older Transformers."""
    from transformers import PretrainedConfig

    path = Path(name)
    if path.is_dir() and not (path / "config.json").exists():
        meta = path / "adapter.json"
        if (
            meta.is_file()
            and json.loads(meta.read_text(encoding="utf-8")).get("backend") == "qwen3_5_hybrid_v1"
        ):
            raise HybridBackendRequired(QWEN35_GUIDE)
        return None
    try:
        raw, _ = PretrainedConfig.get_config_dict(name)
    except OSError:
        # Let AutoModel resolve e.g. a remote adapter without a top-level config.
        return None
    if raw.get("model_type") in ("qwen3_5", "qwen3_5_text"):
        return raw.get("text_config") or raw
    return None


def _view(module):
    # Only the child registry changes. Parameters, buffers, and the original model stay shared.
    view = copy(module)
    view._modules = module._modules.copy()
    return view


class _Projected(nn.Module):
    def __init__(self, projection, blend):
        super().__init__()
        self.inner = projection
        self.blend = blend

    def forward(self, x, *args, **kwargs):
        return self.inner(self.blend(x), *args, **kwargs)


class _Fused(nn.Module):
    """Handle contiguous [all Q | all K | all V], including grouped query attention."""

    def __init__(self, projection, blend, widths):
        super().__init__()
        self.inner, self.blend, self.widths = projection, blend, widths

    def forward(self, x):
        # Running the actual projection also preserves PEFT updates and quantized kernels.
        return torch.cat(
            [self.inner(self.blend(i, x)).split(self.widths, -1)[i] for i in range(3)], -1
        )


class LoopedDecoderLayerAdapter:
    def __init__(self, layer, config, index):
        self.layer = layer
        self.index = index
        self.params = inspect.signature(layer.forward).parameters
        self.cache_key = next(
            (k for k in ("cache", "past_key_values", "past_key_value") if k in self.params), None
        )
        attn = layer.self_attn
        self.ff = next(
            (n for n in ("mlp", "block_sparse_moe", "moe", "feed_forward") if hasattr(layer, n)),
            None,
        )
        self.split = all(hasattr(attn, n) for n in ("q_proj", "k_proj", "v_proj"))
        self.fused = next((n for n in ("qkv_proj", "Wqkv", "wqkv") if hasattr(attn, n)), None)
        heads = config.num_attention_heads
        dim = getattr(config, "head_dim", None) or config.hidden_size // heads
        kv = getattr(config, "num_key_value_heads", heads) * dim
        self.widths = (heads * dim, kv, kv)
        self.window = getattr(attn, "sliding_window", None)
        types = getattr(config, "layer_types", None)
        if types:
            self.window = (
                getattr(config, "sliding_window", None)
                if types[index] == "sliding_attention"
                else None
            )
        elif config.model_type in ("mistral", "mixtral", "phi3") or (
            config.model_type == "gemma2" and index % 2 == 0
        ):
            self.window = getattr(config, "sliding_window", None)
        elif getattr(config, "use_sliding_window", False) and index >= getattr(
            config, "max_window_layers", 0
        ):
            self.window = config.sliding_window

    def validate_gate(self):
        if not self.ff or not (self.split or self.fused):
            raise ValueError(
                f"Layer {self.index} needs an MLP/MoE and split or contiguous fused QKV projections"
            )
        if not self.split and getattr(
            getattr(self.layer.self_attn, self.fused), "out_features", sum(self.widths)
        ) != sum(self.widths):
            raise ValueError("Unsupported fused QKV layout")

    def _gated_view(self, blend):
        layer = _view(self.layer)
        attn = layer.self_attn = _view(layer.self_attn)
        if self.split:
            for i, n in enumerate(("q_proj", "k_proj", "v_proj")):
                setattr(attn, n, _Projected(getattr(attn, n), lambda x, i=i: blend(i, x)))
        else:
            setattr(attn, self.fused, _Fused(getattr(attn, self.fused), blend, self.widths))
        setattr(layer, self.ff, _Projected(getattr(layer, self.ff), lambda x: blend(3, x)))
        return layer

    def __call__(self, x, mask, ids, positions, rope, cache, blend=None):
        layer = self.layer if blend is None else self._gated_view(blend)
        args = {
            "attention_mask": mask,
            "position_ids": ids,
            "cache_position": positions,
            self.cache_key: cache,
            "use_cache": cache is not None,
        }
        if rope is not None:
            args["position_embeddings"] = rope
        out = layer(x, **{k: v for k, v in args.items() if k in self.params})
        return out if isinstance(out, torch.Tensor) else out[0]


class DecoderInspector:
    def __init__(self, model):
        if getattr(getattr(model, "config", None), "model_type", None) in (
            "qwen3_5",
            "qwen3_5_text",
        ):
            raise HybridBackendRequired(QWEN35_GUIDE)
        body = getattr(model, "model", None)
        if not all(hasattr(body, n) for n in ("layers", "embed_tokens", "norm")) or not hasattr(
            model, "lm_head"
        ):
            raise TypeError(
                "Expected a causal LM exposing model.layers, embed_tokens, norm and lm_head"
            )
        self.config = cfg = model.config
        if getattr(cfg, "_attn_implementation", None) not in (None, "sdpa", "eager"):
            raise ValueError("Use eager or sdpa attention for explicit 4-D masks")
        if getattr(cfg, "pretraining_tp", 1) != 1:
            raise ValueError("Set pretraining_tp=1 to route all calls through projections")
        self.embed_tokens, self.norm, self.lm_head = body.embed_tokens, body.norm, model.lm_head
        self.rotary_emb = getattr(body, "rotary_emb", None)
        self.layers = [
            LoopedDecoderLayerAdapter(layer, cfg, i) for i, layer in enumerate(body.layers)
        ]

    def embed(self, ids):
        x = self.embed_tokens(ids)
        if self.config.model_type in ("gemma", "gemma2") and not hasattr(
            self.embed_tokens, "embed_scale"
        ):
            x = x * x.new_tensor(self.config.hidden_size**0.5)
        return x

    def logits(self, x):
        logits = self.lm_head(self.norm(x))
        cap = getattr(self.config, "final_logit_softcapping", None)
        return torch.tanh(logits / cap) * cap if cap else logits


def tiny_decoder():
    """Reproducible offline Llama and a printable character tokenizer for wiring tests."""
    import string

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    chars = ["<pad>", "<s>", "</s>", "<unk>"] + list(string.printable[:95] + "\n\t")
    tokenizer = Tokenizer(models.WordLevel({t: i for i, t in enumerate(chars)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    cfg = LlamaConfig(
        vocab_size=len(chars),
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=112,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    cfg._name_or_path = "tiny"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2025)
        base = LlamaForCausalLM(cfg)
    return base.eval(), tok


def load_backbone(name, device="auto", dtype="auto", tokenizer=True):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if dtype not in ("auto", "float32", "bfloat16", "float16"):
        raise ValueError("Unknown dtype")
    precision = (
        getattr(torch, dtype) if dtype != "auto" else (torch.float32 if device == "cpu" else "auto")
    )
    if name == "tiny":
        model, tok = tiny_decoder()
        if precision != "auto":
            model.to(dtype=precision)
    else:
        from packaging.version import Version
        from transformers import __version__

        if qwen35_config(name) is not None:
            raise HybridBackendRequired(QWEN35_GUIDE)
        key = "dtype" if Version(__version__) >= Version("4.56") else "torch_dtype"
        model = AutoModelForCausalLM.from_pretrained(name, **{key: precision})
        tok = AutoTokenizer.from_pretrained(name) if tokenizer else None
    return model.to(device).eval(), tok


def load_model(name="tiny", device="auto", dtype="auto", bridge=None):
    from .config import LoopedTransformerConfig
    from .wrapper import LoopedCausalLMWrapper

    meta = Path(name) / "loop_config.json"
    if meta.is_file():
        cfg = LoopedTransformerConfig.load(meta)
        if bridge and bridge != cfg.bridge_type:
            raise ValueError("An adapter checkpoint defines its own bridge")
        if not cfg.base_model_name_or_path:
            raise ValueError("The adapter needs a base checkpoint path")
        base, tok = load_backbone(cfg.base_model_name_or_path, device, dtype)
        return LoopedCausalLMWrapper.from_pretrained(name, base_model=base), tok
    base, tok = load_backbone(name, device, dtype)
    cfg = LoopedTransformerConfig(
        bridge_type=bridge or ("prelude_anchor" if name == "tiny" else "block_attnres_lowrank"),
        base_model_name_or_path=str(name),
        block_size=1 if name == "tiny" else 2,
    )
    return LoopedCausalLMWrapper(base, cfg).eval(), tok
