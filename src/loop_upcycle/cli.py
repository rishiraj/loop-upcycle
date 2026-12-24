"""Command-line entry points. Imports stay local to the selected subcommand."""

from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .config import POLICIES, LoopedTransformerConfig, depth

app = typer.Typer(
    no_args_is_help=True,
    help="Reuse decoder layers at variable inference depth.",
    pretty_exceptions_show_locals=False,
)
console = Console()


def _cpu_tiny(name):
    if name == "tiny":
        import torch

        torch.set_num_threads(1)


@contextmanager
def _backend_errors():
    from .adapters import HybridBackendRequired

    try:
        yield
    except HybridBackendRequired as exc:
        raise typer.BadParameter(str(exc)) from exc


def _load(name, device, dtype, bridge=None):
    from .adapters import load_model

    _cpu_tiny(name)
    with _backend_errors():
        return load_model(name, device, dtype, bridge)


@app.command("inspect")
def inspect_model(model_name_or_path: str, loops: int = 3, context: int = 4096, window: int = 512):
    """Inspect layer counts and projected KV usage without downloading weights."""
    from transformers import AutoConfig

    from .adapters import QWEN35_GUIDE, qwen35_config

    name = model_name_or_path
    path = Path(name) / "loop_config.json"
    c = LoopedTransformerConfig.load(path) if path.is_file() else LoopedTransformerConfig()
    name = c.base_model_name_or_path or name
    with _backend_errors():
        hybrid = None if name == "tiny" else qwen35_config(name)
    if hybrid is not None:
        layers, width, kind = hybrid["num_hidden_layers"], hybrid["hidden_size"], "qwen3_5_text"
    elif name == "tiny":
        layers, width, kind = 4, 64, "llama"
    else:
        cfg = AutoConfig.from_pretrained(name)
        layers, width, kind = cfg.num_hidden_layers, cfg.hidden_size, cfg.model_type
    if min(window, context) < 1:
        raise typer.BadParameter("Use a positive context and window")
    c = c.resolve(layers, width, kind, name)
    a, b, d = c.layout
    effective = c.effective_depth(loops)
    console.print(f"{kind} · {layers} layers · width {width}")
    console.print(f"Prelude {a} / Core {b} / Coda {d} · Effective depth {effective} at {loops}×")
    if hybrid is not None:
        kinds = hybrid.get("layer_types")
        if kinds and len(kinds) == layers:
            visits = kinds[:a] + kinds[a : a + b] * loops + kinds[a + b :]
            for key, label in (
                ("linear_attention", "Gated DeltaNet"),
                ("full_attention", "Full attention"),
            ):
                console.print(f"{label} · {kinds.count(key)} stored · {visits.count(key)} executed")
        console.print(QWEN35_GUIDE)
        console.print("Dense KV estimates omit recurrent and convolution state and are suppressed.")
        return
    table = Table("KV policy", "Layer-token slots", "Savings vs full")
    full = context * effective
    for policy, n in zip(
        POLICIES,
        [full, layers * context + (loops - 1) * b * min(context, window), layers * context, full],
    ):
        table.add_row(
            policy,
            f"{n:,}",
            f"{1 - n / full:.1%}" if policy != "token_selective" else "depends on exit",
        )
    console.print(table)
    console.print(
        f"Context {context}, local window {window}. Selective shows worst case before indices."
    )


@app.command()
def upcycle(
    model_name_or_path: str,
    output: Annotated[Path, typer.Option()],
    bridge: str = "block_attnres_lowrank",
    prelude: int | None = None,
    core: int | None = None,
    coda: int | None = None,
    loops: int = 3,
    gate_rank: int = 64,
    block_size: int = 2,
    kv_policy: str = "per_loop_full",
    local_window_size: int = 512,
    anchor_mode: str = "gated",
    device: str = "cpu",
    dtype: str = "auto",
):
    """Initialize and save adapter-only weights. Slice arguments are layer counts."""
    from .adapters import load_backbone
    from .wrapper import LoopedCausalLMWrapper

    _cpu_tiny(model_name_or_path)
    with _backend_errors():
        base, _ = load_backbone(model_name_or_path, device, dtype, tokenizer=False)
    total = len(base.model.layers)
    a = total // 4 if prelude is None else prelude
    end = a + core if core is not None else total - (total // 4 if coda is None else coda)
    if coda is not None and total - end != coda:
        raise typer.BadParameter("Prelude, core and coda must cover the decoder exactly")
    cfg = LoopedTransformerConfig(
        prelude_end=a,
        core_end=end,
        num_loops=loops,
        gate_rank=gate_rank,
        block_size=block_size,
        bridge_type=bridge,
        kv_policy=kv_policy,
        local_window_size=local_window_size,
        anchor_mode=anchor_mode,
        base_model_name_or_path=str(model_name_or_path),
    )
    m = LoopedCausalLMWrapper(base, cfg)
    m.save_pretrained(output)
    console.print(f"Saved {bridge} adapters to {output} · split {m.config.layout}")


@app.command()
def train(
    model: Annotated[str, typer.Option()],
    dataset: str = "synthetic",
    output: Path = Path("trained"),
    max_loops: int = 3,
    lora_r: int = 16,
    target_modules: str = "q_proj,v_proj",
    warmup_steps: int = 100,
    joint_steps: int = 200,
    batch_size: int = 1,
    max_length: int = 512,
    sample_loop_depth: bool = True,
    gradient_checkpointing: bool = True,
    gate_lr: float = 2e-4,
    joint_lr: float = 1e-4,
    contraction_weight: float = 0.0,
    supervision_weight: float = 0.0,
    wandb_project: str | None = None,
    bridge: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
    seed: int = 42,
):
    """Warm up gates, then jointly refine optional LoRA weights on JSONL, synthetic or gsm8k data."""
    import torch

    from .trainer import TrainingConfig, UpcycleTrainer, read_dataset

    torch.manual_seed(seed)
    m, t = _load(model, device, dtype, bridge)
    cfg = TrainingConfig(
        max_loops=max_loops,
        lora_r=lora_r,
        target_modules=tuple(x.strip() for x in target_modules.split(",")),
        warmup_steps=warmup_steps,
        joint_steps=joint_steps,
        batch_size=batch_size,
        max_length=max_length,
        seed=seed,
        sample_loop_depth=sample_loop_depth,
        gradient_checkpointing=gradient_checkpointing,
        gate_lr=gate_lr,
        joint_lr=joint_lr,
        contraction_weight=contraction_weight,
        supervision_weight=supervision_weight,
        wandb_project=wandb_project,
    )
    history = UpcycleTrainer(m, t, cfg).fit(read_dataset(dataset, seed), output)
    console.print(f"Saved {len(history)} steps to {output}")


def _launch(model, host, port, device, dtype, bridge, demo_tiny, max_context):
    import uvicorn

    from .server.app import boot_demo, create_app

    if demo_tiny:
        model, device = "tiny", "cpu"
    if model == "tiny":
        api = boot_demo(
            lambda: _load(model, device, dtype, bridge), model_name=model, max_context=max_context
        )
    else:
        m, t = _load(model, device, dtype, bridge)
        api = create_app(
            m,
            t,
            model_name=model if not Path(model).exists() else Path(model).name,
            max_context=max_context,
        )
    console.print(f"Loop Studio · http://{host}:{port}/")
    uvicorn.run(api, host=host, port=port)


@app.command()
def serve(
    model: str = "tiny",
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "auto",
    dtype: str = "auto",
    bridge: str | None = None,
    demo_tiny: bool = False,
    max_context: int = 4096,
):
    """Run the OpenAI-compatible API and web UI."""
    _launch(model, host, port, device, dtype, bridge, demo_tiny, max_context)


@app.command()
def demo(
    model: str = "tiny",
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "auto",
    dtype: str = "auto",
    bridge: str | None = None,
    demo_tiny: bool = False,
    max_context: int = 4096,
):
    """Open Loop Studio locally. The default model is a tiny random Llama."""
    _launch(model, host, port, device, dtype, bridge, demo_tiny, max_context)


@app.command()
def bench(
    model: str = "tiny",
    loops: str = "1,2,3,4",
    kv_policies: str = ",".join(POLICIES),
    samples: int = 1,
    max_tokens: int = 8,
    early_exit_threshold: float = 0.02,
    seed: int = 17,
    nodes: int = 8,
    hops: int = 3,
    output: Path = Path("results"),
    dataset: Path | None = None,
    bridge: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
):
    """Evaluate matched prompts and write Markdown and JSON reports."""
    from .eval import evaluate, report

    depths = [depth(int(x)) for x in loops.split(",")]
    policies = [s.strip() for s in kv_policies.split(",")]
    if set(policies) - set(POLICIES):
        raise typer.BadParameter(f"Choose policies from {POLICIES}")
    m, t = _load(model, device, dtype, bridge)
    results = evaluate(
        m,
        t,
        depths,
        policies,
        samples,
        seed,
        max_tokens,
        early_exit_threshold,
        nodes,
        hops,
        dataset,
    )
    typer.echo(report(results, output))
    console.print(f"Reports saved to {output}")


if __name__ == "__main__":
    app()
