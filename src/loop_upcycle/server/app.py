"""Local, single-model OpenAI chat endpoint and Loop Studio comparison API."""

import asyncio
import json
import time
import uuid
from dataclasses import replace
from importlib.resources import files

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ..config import BRIDGES, POLICIES
from .schemas import ChatRequest, ChatResponse, CompareRequest, Comparison, RunResult


def _sse(obj):
    return "data: " + (obj if isinstance(obj, str) else json.dumps(obj, allow_nan=False)) + "\n\n"


def _trace(tokenizer, token, result):
    tr = result.loop_telemetry
    r = int(tr["exit_loop"][0, -1])
    values = {k: t[0, -1, :r].tolist() for k, t in tr.items() if k != "exit_loop"}
    ids = values.pop("top_ids")
    probs = values.pop("top_probs")
    candidates = [
        [
            {"token_id": i, "token": tokenizer.decode([i]), "probability": p}
            for i, p in zip(row, weights)
        ]
        for row, weights in zip(ids, probs)
    ]
    return dict(
        token_id=token,
        token=tokenizer.decode([token]),
        exit_loop=r,
        candidates=candidates,
        **values,
    )


class Engine:
    def __init__(self, model, tokenizer, name, max_context):
        self.primary = model.eval()
        self.tokenizer = tokenizer
        self.name = name
        self.alternative = None
        self.latest = None
        self.max_context = min(
            max_context, getattr(model.decoder.config, "max_position_embeddings", max_context)
        )
        self.created = int(time.time())
        self.count = sum(p.numel() for p in model.parameters())
        self.size = sum(p.numel() * p.element_size() for p in model.parameters())

    def select(self, bridge):
        if not bridge or bridge == self.primary.config.bridge_type:
            return self.primary
        if self.alternative is None or self.alternative.config.bridge_type != bridge:
            from ..wrapper import LoopedCausalLMWrapper

            # Only one experimental bridge is retained, with all base parameters shared.
            cfg = replace(self.primary.config, bridge_type=bridge, lora_r=0)
            base = self.primary.base_model
            self.alternative = None
            self.alternative = LoopedCausalLMWrapper(
                base.get_base_model() if self.primary.config.lora_r else base, cfg
            ).eval()
        return self.alternative

    def encode(self, messages, limit):
        tok = self.tokenizer
        if sum(len(m["content"]) for m in messages) > 65536:
            raise HTTPException(413, "Prompt too long")
        try:
            if getattr(tok, "chat_template", None):
                ids = tok.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_tensors="pt",
                    return_dict=False,
                )
            else:
                prompt = (
                    "\n".join(m["role"] + ": " + m["content"] for m in messages) + "\nassistant:"
                )
                ids = tok(prompt, return_tensors="pt").input_ids
        except (ValueError, TypeError) as e:
            raise HTTPException(422, str(e)) from e
        if not ids.shape[-1] or ids.shape[-1] + limit > self.max_context:
            raise HTTPException(400, f"Prompt plus generation must fit {self.max_context} tokens")
        return ids.to(self.primary.device)

    def generate(self, req, ids, loops, trace):
        from ..eval.profiler import PeakMemory, decode

        m = self.select(req.loop_config.bridge_type)
        settings = req.loop_config.model_dump(
            exclude={"bridge_type", "return_telemetry", "loop_depth"}, exclude_none=True
        )
        count = getattr(req, "max_completion_tokens", None) or req.max_tokens
        tok = self.tokenizer
        eos = getattr(getattr(m.base_model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            eos = tok.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        stops = getattr(req, "stop", None) or []
        stops = [stops] if isinstance(stops, str) else stops
        stopped = False
        generated = []
        tokens = []
        emitted = ""
        with PeakMemory(m.device) as mem:
            start = time.perf_counter()
            for token, out in decode(
                m,
                ids,
                count,
                num_loops=loops,
                temperature=req.temperature,
                top_p=req.top_p,
                eos=eos,
                telemetry=trace,
                **settings,
            ):
                generated.append(token)
                if len(generated) == 1:
                    ttft = (time.perf_counter() - start) * 1000
                text = tok.decode(
                    generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                piece = None
                if trace:
                    piece = _trace(tok, token, out)
                    tokens.append(piece)
                # Buffer incomplete UTF-8 bytes across subword boundaries.
                matches = [text.index(stop) for stop in stops if stop in text]
                if matches:
                    text = text[: min(matches)]
                    stopped = True
                stable = text.rstrip("\ufffd")
                if stops and not stopped:
                    # Withhold a suffix that might be the start of a multi-token stop.
                    pending = max(
                        (
                            k
                            for stop in stops
                            for k in range(1, len(stop))
                            if stable.endswith(stop[:k])
                        ),
                        default=0,
                    )
                    if pending:
                        stable = stable[:-pending]
                delta = stable[len(emitted) :]
                emitted = stable
                yield {"delta": delta, "token": piece}
                if stopped:
                    break
        if text != emitted:
            yield {"delta": text[len(emitted) :], "token": None}
        result = {
            "text": text,
            "loop_depth": loops,
            "latency_ms": 1000 * (time.perf_counter() - start),
            "ttft_ms": ttft,
            "peak_memory_bytes": mem.peak,
            "peak_vram_bytes": 0 if m.device.type == "cpu" else mem.peak,
            "kv_bytes": out.past_key_values.bytes,
            "tokens": tokens,
            "finish_reason": "stop" if stopped or generated[-1] in eos else "length",
            "completion_tokens": len(generated),
        }
        if trace:
            self.latest = result
        yield {"result": result}


async def _events(engine, req, ids, r, trace):
    iterator = engine.generate(req, ids, r, trace)
    try:
        while (item := await run_in_threadpool(next, iterator, None)) is not None:
            yield item
    finally:
        iterator.close()


def create_app(
    model=None, tokenizer=None, *, model_name="loop-upcycle", demo_tiny=False, max_context=4096
):
    if demo_tiny:
        from ..adapters import load_model

        model, tokenizer = load_model("tiny", "cpu")
    if model is None or tokenizer is None:
        raise ValueError("Supply a model and tokenizer or enable demo_tiny")
    app = FastAPI(title="Loop Studio", version="0.1.0")
    engine = Engine(model, tokenizer, model_name, max_context)
    lock = asyncio.Lock()
    cfg = model.config
    html = files(__package__).joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    def home():
        return html

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": engine.created,
                    "owned_by": "local",
                }
            ],
        }

    @app.get("/api/model-info")
    def info():
        a, b, c = cfg.layout
        latest = engine.latest
        values = [x for t in latest["tokens"] for x in t["gate_openness"][1:]] if latest else []
        return {
            "model": model_name,
            "model_type": cfg.model_type,
            "tiny": cfg.base_model_name_or_path == "tiny",
            "prelude": a,
            "core": b,
            "coda": c,
            "stored_layers": cfg.num_layers,
            "effective_layers": cfg.effective_depth(),
            "num_loops": cfg.num_loops,
            "parameter_count": engine.count,
            "stored_bytes": engine.size,
            "device": str(model.device),
            "bridge_type": cfg.bridge_type,
            "bridges": BRIDGES,
            "kv_policy": cfg.kv_policy,
            "kv_policies": POLICIES,
            "max_context": engine.max_context,
            "gate_openness": {
                "mean": sum(values) / len(values) if values else None,
                "samples": len(values),
            },
        }

    @app.get("/api/telemetry")
    def latest():
        return {"latest": engine.latest}

    @app.post("/api/telemetry", response_model=RunResult)
    async def telemetry(req: CompareRequest):
        ids = engine.encode([{"role": "user", "content": req.prompt}], req.max_tokens)
        async with lock:
            async for event in _events(
                engine, req, ids, req.loop_config.loop_depth or req.loop_depth, True
            ):
                if "result" in event:
                    return event["result"]

    @app.post("/api/compare", response_model=Comparison)
    async def compare(req: CompareRequest):
        ids = engine.encode([{"role": "user", "content": req.prompt}], req.max_tokens)

        async def run():
            async with lock:
                for side, r in (
                    ("baseline", 1),
                    ("looped", req.loop_config.loop_depth or req.loop_depth),
                ):
                    async for event in _events(engine, req, ids, r, True):
                        yield dict(side=side, **event)

        if req.stream:

            async def stream():
                async for event in run():
                    yield _sse(event)
                yield _sse("[DONE]")

            return StreamingResponse(
                stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return {e["side"]: e["result"] async for e in run() if "result" in e}

    @app.post("/v1/chat/completions", response_model=ChatResponse, response_model_exclude_none=True)
    async def chat(req: ChatRequest):
        if req.model not in (model_name, "loop-upcycle"):
            raise HTTPException(404, "Unknown model")
        ids = engine.encode(
            [msg.model_dump() for msg in req.messages], req.max_completion_tokens or req.max_tokens
        )
        meta = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "created": int(time.time()),
            "model": model_name,
        }
        r = req.loop_config.loop_depth or cfg.num_loops
        trace = req.loop_config.return_telemetry

        async def stream():
            def chunk(delta, finish=None, **extra):
                return _sse(
                    dict(
                        **meta,
                        object="chat.completion.chunk",
                        choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
                        **extra,
                    )
                )

            async with lock:
                yield chunk({"role": "assistant", "content": ""})
                async for e in _events(engine, req, ids, r, trace):
                    if "result" in e:
                        yield chunk(
                            {},
                            e["result"]["finish_reason"],
                            **({"telemetry": e["result"]} if trace else {}),
                        )
                        if req.stream_options and req.stream_options.include_usage:
                            n, k = ids.shape[-1], e["result"]["completion_tokens"]
                            yield _sse(
                                dict(
                                    **meta,
                                    object="chat.completion.chunk",
                                    choices=[],
                                    usage={
                                        "prompt_tokens": n,
                                        "completion_tokens": k,
                                        "total_tokens": n + k,
                                    },
                                )
                            )
                    elif e["delta"]:
                        yield chunk({"content": e["delta"]})
                yield _sse("[DONE]")

        if req.stream:
            return StreamingResponse(
                stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        async with lock:
            async for event in _events(engine, req, ids, r, trace):
                if "result" in event:
                    result = event["result"]
        n = ids.shape[-1]
        k = result["completion_tokens"]
        return ChatResponse(
            **meta,
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["text"]},
                    "finish_reason": result["finish_reason"],
                }
            ],
            usage={"prompt_tokens": n, "completion_tokens": k, "total_tokens": n + k},
            telemetry=result if trace else None,
        )

    return app


def boot_demo(loader, **settings):
    """Serve the Studio shell immediately while loading Torch and the tiny model once."""
    from contextlib import asynccontextmanager

    from starlette.applications import Starlette
    from starlette.routing import Mount, Route

    def initialize():
        model, tokenizer = loader()
        return create_app(model, tokenizer, **settings)

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = asyncio.get_running_loop().run_in_executor(None, initialize)
        yield

    async def shell(request):
        return HTMLResponse(
            files(__package__).joinpath("static/index.html").read_text(encoding="utf-8")
        )

    async def api(scope, receive, send):
        future = scope["app"].state.engine
        # A disconnect must not cancel weight initialization for the next request.
        service = await asyncio.shield(future)
        await service(scope, receive, send)

    return Starlette(routes=[Route("/", shell), Mount("/", app=api)], lifespan=lifespan)
