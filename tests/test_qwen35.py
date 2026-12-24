"""Check hybrid metadata without downloading weights or requiring Transformers 5."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from loop_upcycle.adapters import DecoderInspector, HybridBackendRequired, load_backbone
from loop_upcycle.cli import app


@pytest.fixture(params=[True, False], ids=["nested", "text"])
def hybrid(tmp_path, request):
    cfg = {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 24,
        "hidden_size": 1024,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 6,
    }
    if request.param:
        cfg = {"model_type": "qwen3_5", "text_config": cfg}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path


def test_hybrid_inspect(hybrid):
    result = CliRunner().invoke(app, ["inspect", str(hybrid), "--loops", "3"])
    assert result.exit_code == 0, result.output
    assert "Effective depth 48" in result.output
    assert "Gated DeltaNet · 18 stored · 36 executed" in result.output
    assert "Full attention · 6 stored · 12 executed" in result.output
    assert "benchmarks/gsm8k-t4/" in result.output
    assert "Layer-token slots" not in result.output


def test_guard_before_loading_weights(hybrid):
    with pytest.raises(HybridBackendRequired, match="notebook"):
        load_backbone(str(hybrid), "cpu")
    args = ["upcycle", str(hybrid), "--output", str(hybrid / "out")]
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 2 and "notebook" in res.output and not (hybrid / "out").exists()


def test_hybrid_object_and_notebook_adapter(tmp_path):
    with pytest.raises(HybridBackendRequired, match="Qwen3.5"):
        DecoderInspector(SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5_text")))
    (tmp_path / "adapter.json").write_text('{"backend":"qwen3_5_hybrid_v1"}')
    res = CliRunner().invoke(app, ["inspect", str(tmp_path)])
    assert res.exit_code == 2 and "notebook" in res.output


def test_standard_config_still_estimates_kv(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"model_type":"llama","hidden_size":64,"num_hidden_layers":4}'
    )
    result = CliRunner().invoke(app, ["inspect", str(tmp_path)])
    assert result.exit_code == 0 and "Layer-token slots" in result.output
