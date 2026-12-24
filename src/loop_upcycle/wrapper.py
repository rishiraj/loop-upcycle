"""Unroll a decoder stack with shared weights and optional sparse token execution."""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.utils import ModelOutput

from .adapters import DecoderInspector
from .config import CRITERIA, POLICIES, LoopedTransformerConfig, depth
from .early_exit import ExitController, probe, step_size, telemetry
from .gates import BlockAttnRes, LowRankQuadGate, PerTokenUpdateGate, PreludeAnchor
from .kv_cache import LoopedKVCache


@dataclass
class LoopedOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    past_key_values: LoopedKVCache | None = None
    loop_telemetry: dict | None = None
    core_hidden_state: torch.Tensor | None = None
    exit_loop: torch.Tensor | None = None


def _ce(logits, labels):
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.size(-1)),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


class LoopedCausalLMWrapper(nn.Module):
    def __init__(self, base_model, config=None):
        super().__init__()
        self.base_model = base_model
        self.decoder = d = DecoderInspector(base_model)
        cfg = d.config
        self.config = c = (config or LoopedTransformerConfig()).resolve(
            len(d.layers), cfg.hidden_size, cfg.model_type, getattr(cfg, "_name_or_path", "")
        )
        w = cfg.hidden_size
        self.bridge = nn.ModuleDict()
        if c.bridge_type == "prelude_anchor":
            self.bridge["anchor"] = PreludeAnchor(w, c.anchor_mode)
        elif c.bridge_type == "per_token_update_gate":
            self.bridge["writeback"] = PerTokenUpdateGate(w)
        else:
            for layer in d.layers[c.prelude_end : c.core_end]:
                layer.validate_gate()
            self.bridge["summary"] = BlockAttnRes(c.layout[1], w)
            self.bridge["gates"] = nn.ModuleList(
                LowRankQuadGate(w, c.gate_rank) for _ in range(c.layout[1])
            )
        self.bridge.to(d.embed_tokens.weight)
        self.gradient_checkpointing = False
        if c.lora_r:
            self.attach_lora(c.lora_r, c.target_modules)
        self.train(base_model.training)

    @property
    def device(self):
        return self.decoder.embed_tokens.weight.device

    def attach_lora(self, rank=8, target_modules=("q_proj", "v_proj")):
        from peft import LoraConfig, get_peft_model

        if hasattr(self.base_model, "peft_config"):
            raise ValueError("LoRA already installed")
        lora = LoraConfig(
            r=rank, lora_alpha=2 * rank, target_modules=list(target_modules), bias="none"
        )
        self.base_model = get_peft_model(self.base_model, lora)
        self.config = replace(self.config, lora_r=rank, target_modules=tuple(target_modules))
        self.decoder = DecoderInspector(self.base_model.get_base_model())
        return self

    def merge_lora(self):
        """Fold only LoRA deltas into the backbone. Recurrent bridges remain active."""
        if self.config.lora_r:
            self.base_model = self.base_model.merge_and_unload(safe_merge=True)
            self.decoder = DecoderInspector(self.base_model)
            self.config = replace(self.config, lora_r=0, base_model_name_or_path="")
        return self

    def _weights(self):
        return {
            n: p for n, p in self.named_parameters() if n.startswith("bridge.") or ".lora_" in n
        }

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(exist_ok=True, parents=True)
        weights = {k: v.detach().cpu().contiguous() for k, v in self._weights().items()}
        save_file(weights, str(path / "loop_adapters.safetensors"))
        self.config.save(path / "loop_config.json")

    @classmethod
    def from_pretrained(cls, directory, base_model=None, **kwargs):
        path = Path(directory)
        if not path.is_dir():
            from huggingface_hub import snapshot_download

            path = Path(
                snapshot_download(
                    str(directory), allow_patterns=["loop_config.json", "loop_adapters.safetensors"]
                )
            )
        cfg = LoopedTransformerConfig.load(path / "loop_config.json")
        if base_model is None or isinstance(base_model, (str, Path)):
            from transformers import AutoModelForCausalLM

            name = base_model or cfg.base_model_name_or_path
            if not name:
                raise ValueError("Supply the exact original base_model")
            base_model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
        result = cls(base_model, cfg)
        weights = load_file(str(path / "loop_adapters.safetensors"))
        expected = result._weights()
        if weights.keys() != expected.keys() or any(
            t.shape != weights[n].shape for n, t in expected.items()
        ):
            raise ValueError("Incompatible loop adapter state")
        with torch.no_grad():
            for n, t in expected.items():
                t.copy_(weights[n])
        return result.eval()

    def _stack(
        self,
        x,
        start,
        end,
        ids,
        pos,
        valid,
        cache,
        rows,
        loop=1,
        blocks=None,
        collect=False,
        observe=False,
    ):
        d = self.decoder
        rope = d.rotary_emb(x, ids) if start < end and d.rotary_emb is not None else None
        if cache is not None:
            cache.bind(loop, rows, pos)
            keys, split = cache.key_layout(x.device)
        else:
            keys, split = pos, None
        distance = pos[:, None] - keys[None, :]
        allowed = (distance >= 0)[None, :, :] & valid.index_select(1, keys)[:, None, :]
        if split is not None:
            old = torch.arange(keys.numel(), device=x.device) < split
            allowed = allowed & (old == (distance >= cache.window))
        masks = {}
        magnitudes = []
        saved = []
        for i in range(start, end):
            layer = d.layers[i]
            if layer.window not in masks:
                keep = allowed if not layer.window else allowed & (distance < layer.window)
                masks[layer.window] = x.new_zeros(keep.shape).masked_fill_(
                    ~keep, torch.finfo(x.dtype).min
                )[:, None]
            blend = None
            if blocks is not None:
                m = self.bridge["summary"](blocks, i - start)
                gate = self.bridge["gates"][i - start]

                def blend(j, h, gate=gate, m=m):
                    out, amount = gate(j, h, m)
                    if observe:
                        magnitudes.append(amount.detach())
                    return out

            x = layer(x, masks[layer.window], ids, pos, rope, cache, blend)
            if collect and ((i - start + 1) % self.config.block_size == 0 or i + 1 == end):
                saved.append(x)
        return (
            x,
            torch.stack(saved) if saved else None,
            torch.stack(magnitudes).mean(0) if magnitudes else None,
        )

    def _pass(self, e, h, blocks, ids, pos, mask, cache, rows, r, last, observe):
        c = self.config
        amount = None
        x = h
        if r > 1:
            if "anchor" in self.bridge:
                x, amount = self.bridge["anchor"](e, h, r)
            elif "summary" in self.bridge:
                x = e
        x, saved, quad = self._stack(
            x,
            c.prelude_end,
            c.core_end,
            ids,
            pos,
            mask,
            cache,
            rows,
            r,
            blocks,
            "summary" in self.bridge and not last,
            observe,
        )
        if r > 1 and "writeback" in self.bridge:
            x, amount = self.bridge["writeback"](h, x, r)
        return x, saved, quad if quad is not None else amount

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        cache_position=None,
        num_loops=None,
        loop_depth=None,
        kv_policy=None,
        past_key_values=None,
        use_cache=False,
        return_loop_telemetry=False,
        exit_criterion=None,
        early_exit_threshold=None,
        entropy_threshold=None,
        confidence_threshold=None,
        labels=None,
        contraction_weight=0.0,
        supervision_weight=0.0,
        logits_to_keep=0,
    ):
        c = self.config
        if num_loops is not None and loop_depth is not None and loop_depth != num_loops:
            raise ValueError("Provide one loop depth")
        loops = depth(
            num_loops
            if num_loops is not None
            else loop_depth
            if loop_depth is not None
            else c.num_loops
        )
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("input_ids must be a nonempty [batch, time] tensor")
        b, n = input_ids.shape
        device = input_ids.device
        criterion = exit_criterion or c.exit_criterion
        tau = c.early_exit_threshold if early_exit_threshold is None else early_exit_threshold
        ent = c.entropy_threshold if entropy_threshold is None else entropy_threshold
        conf = c.confidence_threshold if confidence_threshold is None else confidence_threshold
        if criterion not in CRITERIA or not (
            0 <= conf <= 1 and 0 <= tau and 0 <= ent and math.isfinite(ent + tau)
        ):
            raise ValueError("Invalid exit settings")
        ctrl = ExitController(criterion, tau, ent, conf)
        policy = kv_policy or (
            past_key_values.policy if past_key_values is not None else c.kv_policy
        )
        if policy not in POLICIES:
            raise ValueError("Invalid KV policy")
        if labels is not None and (
            logits_to_keep or labels.shape != input_ids.shape or not (labels[:, 1:] != -100).any()
        ):
            raise ValueError("Provide at least one valid shifted target and all logits")
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be nonnegative")
        if past_key_values is not None:
            if not isinstance(past_key_values, LoopedKVCache) or past_key_values.policy != policy:
                raise ValueError("Expected a LoopedKVCache with matching policy")
            use_cache = True
        if self.training and torch.is_grad_enabled() and (use_cache or ctrl.enabled):
            raise ValueError("Disable cache and adaptive exit during training")
        if supervision_weight and (use_cache or ctrl.enabled or labels is None):
            raise ValueError("Deep supervision requires dense uncached execution")
        cache = past_key_values
        if cache is None and (use_cache or ctrl.enabled):
            cache = LoopedKVCache(policy if use_cache else "token_selective", c.local_window_size)
        prefix = cache.length if cache is not None else 0
        pos = torch.arange(prefix, prefix + n, device=device)
        if cache_position is not None and not torch.equal(pos, cache_position):
            raise ValueError("cache_position must extend the contiguous prefix")
        valid = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None
            else attention_mask.bool()
        )
        if prefix and valid.shape == (b, n):
            valid = torch.cat((cache.mask, valid), dim=1)
        if valid.shape != (b, prefix + n):
            raise ValueError("Expected a 2-D attention_mask for the suffix or the full context")
        ids = (
            position_ids
            if position_ids is not None
            else (valid.long().cumsum(1) - 1).clamp_min(0)[:, -n:]
        )
        ids = ids.expand(b, n)
        if cache is not None:
            cache.begin(valid, (loops, c.bridge_type, criterion, tau, ent, conf))
        rows = range(b)
        e = self._stack(
            self.decoder.embed(input_ids), 0, c.prelude_end, ids, pos, valid, cache, rows
        )[0]
        h = e
        blocks = None
        active = valid[:, -n:].clone()
        exits = active.long() * loops
        trace = (
            telemetry(b, n, loops, self.decoder.config.vocab_size, device)
            if return_loop_telemetry
            else None
        )
        prev_delta = None
        aux = e.new_zeros((), dtype=torch.float32)

        def coda(y, with_cache=False):
            return self._stack(
                y, c.core_end, c.num_layers, ids, pos, valid, cache if with_cache else None, rows
            )[0]

        for r in range(1, loops + 1):
            previous = h
            last = r == loops
            if r == 1 or not ctrl.enabled or bool(active.all()):
                args = (e, h, blocks, ids, pos, valid, cache, rows, r, last, return_loop_telemetry)
                if self.training and torch.is_grad_enabled() and self.gradient_checkpointing:
                    h, blocks, amount = checkpoint(self._pass, *args, use_reentrant=False)
                else:
                    h, blocks, amount = self._pass(*args)
            else:
                if not active.any():
                    break
                # Gather queries before executing any projections. The cache reconstructs
                # the full ordered K/V axis, including frozen tokens, for each active row.
                h = h.clone()
                fresh = None
                amount = e.new_zeros(b, n)
                for row in rows:
                    take = active[row].nonzero(as_tuple=True)[0]
                    if not take.numel():
                        continue
                    j = slice(row, row + 1)
                    piece, s, op = self._pass(
                        e[j, take],
                        previous[j, take],
                        None if blocks is None else blocks[:, j, take],
                        ids[j, take],
                        pos[take],
                        valid[j],
                        cache,
                        [row],
                        r,
                        last,
                        return_loop_telemetry,
                    )
                    h[j, take] = piece
                    if s is not None:
                        if fresh is None:
                            fresh = torch.zeros_like(blocks)
                        fresh[:, j, take] = s
                    if op is not None:
                        amount[j, take] = op
                blocks = fresh
            if supervision_weight and not last:
                aux = aux + supervision_weight * _ce(self.decoder.logits(coda(h)), labels) / max(
                    1, loops - 1
                )
            if not (ctrl.enabled or return_loop_telemetry or contraction_weight):
                continue
            delta, relative = step_size(h, previous)
            if contraction_weight:
                if prev_delta is not None:
                    aux = aux + contraction_weight * F.relu(delta - prev_delta)[
                        active
                    ].mean() / max(1, loops - 1)
                prev_delta = delta
            entropy = probs = None
            if not last and (
                return_loop_telemetry or (ctrl.enabled and criterion == "logit_entropy")
            ):
                # Tied logit lens. Does not write provisional Coda states into the real cache.
                with torch.no_grad():
                    entropy, probs, top = probe(h, self.decoder.logits)
            if trace is not None:
                for key, value in (
                    ("step_deltas", delta),
                    ("relative_deltas", relative),
                    ("gate_openness", amount),
                    ("loop_entropies", entropy),
                    ("top_probs", probs),
                    ("top_ids", top if probs is not None else None),
                ):
                    if value is not None:
                        trace[key][:, :, r - 1][active] = value.detach()[active].to(
                            trace[key].dtype
                        )
            if ctrl.enabled and not last:
                stop = active & ctrl.halted(relative, entropy, probs)
                exits[stop] = r
                active = active & ~stop

        # Run the actual coda exactly once. Telemetry uses final readout for each token's last pass.
        final = coda(h, True)
        logits = self.decoder.logits(final[:, -logits_to_keep:])
        if cache is not None:
            cache.finish()
        if trace is not None:
            with torch.no_grad():
                trace["exit_loop"] = exits
                ix, iy = (exits > 0).nonzero(as_tuple=True)
                last_ix = exits[ix, iy] - 1
                ent, pr, tok = probe(final, self.decoder.logits)
                for k, v in zip(("loop_entropies", "top_probs", "top_ids"), (ent, pr, tok)):
                    trace[k][ix, iy, last_ix] = v[ix, iy]
        loss = _ce(logits, labels) + aux if labels is not None else None
        return LoopedOutput(loss, logits, cache if use_cache else None, trace, h, exits)

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=20,
        attention_mask=None,
        use_cache=True,
        eos_token_id=None,
        pad_token_id=None,
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        **kwargs,
    ):
        if max_new_tokens < 0:
            raise ValueError("Invalid generation length")
        eos = (
            eos_token_id
            if eos_token_id is not None
            else getattr(self.decoder.config, "eos_token_id", None)
        )
        eos = torch.as_tensor([] if eos is None else eos, device=input_ids.device).view(-1)
        pad = pad_token_id if pad_token_id is not None else (int(eos[0]) if eos.numel() else 0)
        done = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        seq = input_ids
        mask = torch.ones_like(seq) if attention_mask is None else attention_mask
        if not mask[:, -1].all():
            raise ValueError("Use left-padded prompts for generation")
        cache = None
        for _ in range(max_new_tokens):
            out = self(
                seq if cache is None else seq[:, -1:],
                attention_mask=mask,
                use_cache=use_cache,
                past_key_values=cache,
                logits_to_keep=1,
                **kwargs,
            )
            cache = out.past_key_values
            token = sample_token(out.logits[:, -1], temperature if do_sample else 0.0, top_p)
            token = token.masked_fill(done, pad)
            mask = torch.cat((mask, (~done)[:, None].to(mask.dtype)), 1)
            seq = torch.cat((seq, token[:, None]), 1)
            done |= torch.isin(token, eos)
            if done.all():
                break
        return seq


def sample_token(logits, temperature=0.0, top_p=1.0):
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling parameters")
    if not temperature:
        return logits.argmax(-1)
    p = (logits.float() / temperature).softmax(-1)
    if top_p == 1:
        return torch.multinomial(p, 1).squeeze(-1)
    values, indices = p.sort(descending=True)
    values = values.masked_fill(values.cumsum(-1) - values >= top_p, 0)
    return indices.gather(-1, torch.multinomial(values, 1)).squeeze(-1)
