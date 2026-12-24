"""Public API, imported lazily so the CLI can display help without loading Torch."""

from .config import LoopedTransformerConfig

__all__ = ["LoopedCausalLMWrapper", "LoopedKVCache", "LoopedOutput", "LoopedTransformerConfig"]


def __getattr__(name):
    if name == "LoopedKVCache":
        from .kv_cache import LoopedKVCache

        return LoopedKVCache
    if name in ("LoopedCausalLMWrapper", "LoopedOutput"):
        from . import wrapper

        return getattr(wrapper, name)
    raise AttributeError(name)
