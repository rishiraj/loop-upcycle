import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from loop_upcycle.cli import app
from loop_upcycle.eval import tasks
from loop_upcycle.server.app import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(demo_tiny=True)) as api:
        yield api


def test_model_and_studio(client):
    assert "Loop Studio" in client.get("/").text
    info = client.get("/api/model-info").json()
    assert info["stored_layers"] == 4 and info["effective_layers"] == 8
    assert client.get("/v1/models").json()["data"][0]["id"] == "loop-upcycle"


def test_chat_and_stream(client):
    args = {
        "model": "loop-upcycle",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
        "loop_config": {"loop_depth": 3, "return_telemetry": True},
    }
    response = client.post("/v1/chat/completions", json=args)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["usage"]["completion_tokens"] == len(result["telemetry"]["tokens"]) > 0
    args["stream"] = True
    stream = client.post("/v1/chat/completions", json=args)
    assert stream.headers["content-type"].startswith("text/event-stream")
    lines = [x[6:] for x in stream.text.splitlines() if x.startswith("data: ")]
    assert lines.pop() == "[DONE]"
    chunks = [json.loads(x) for x in lines]
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    assert (
        "".join(x["choices"][0]["delta"].get("content", "") for x in chunks)
        == result["choices"][0]["message"]["content"]
    )
    args["loop_config"]["loop_depth"] = 9
    assert client.post("/v1/chat/completions", json=args).status_code == 422
    args["loop_config"] = {}
    args["model"] = "missing"
    assert client.post("/v1/chat/completions", json=args).status_code == 404


def test_compare_and_telemetry(client):
    args = {
        "prompt": "2+3?",
        "loop_depth": 3,
        "max_tokens": 3,
        "loop_config": {"kv_policy": "token_selective", "bridge_type": "per_token_update_gate"},
    }
    response = client.post("/api/compare", json=args)
    assert response.status_code == 200, response.text
    results = response.json()
    for name, depth in (("baseline", 1), ("looped", 3)):
        row = results[name]
        assert row["latency_ms"] > 0 and row["kv_bytes"] > 0
        assert row["tokens"][0]["exit_loop"] == depth
        assert len(row["tokens"][0]["candidates"][-1]) == 5
    assert client.get("/api/telemetry").json()["latest"] == results["looped"]
    assert client.get("/api/model-info").json()["gate_openness"]["mean"] > 0
    args["loop_config"]["early_exit_threshold"] = 1000.0
    assert client.post("/api/telemetry", json=args).json()["tokens"][0]["exit_loop"] == 1
    args["stream"] = True
    events = client.post("/api/compare", json=args).text
    assert events.count('"result":') == 2 and events.endswith("data: [DONE]\n\n")


def test_cli(tmp_path):
    runner = CliRunner()

    def run(*args):
        result = runner.invoke(app, list(args), catch_exceptions=False)
        assert result.exit_code == 0, result.output
        return result.output

    assert "bench" in run("--help")
    for cmd in ("train", "serve", "demo", "upcycle"):
        assert "Usage" in run(cmd, "--help")
    assert "Effective depth" in run("inspect", "tiny")
    target = str(tmp_path / "adapter")
    run(
        "upcycle",
        "tiny",
        "--prelude",
        "1",
        "--core",
        "2",
        "--coda",
        "1",
        "--output",
        target,
        "--gate-rank",
        "4",
        "--block-size",
        "1",
    )
    train_dir = tmp_path / "trained"
    run(
        "train",
        "--model",
        target,
        "--dataset",
        "synthetic",
        "--max-length",
        "32",
        "--warmup-steps",
        "1",
        "--joint-steps",
        "1",
        "--lora-r",
        "2",
        "--no-sample-loop-depth",
        "--output",
        str(train_dir),
    )
    assert len((train_dir / "train.jsonl").read_text().splitlines()) == 2
    output = run(
        "bench",
        "--model",
        str(train_dir),
        "--loops",
        "1,2",
        "--kv-policies",
        "per_loop_full",
        "--max-tokens",
        "1",
        "--output",
        str(tmp_path),
    )
    assert "TTFT" in output
    data = json.loads((tmp_path / "benchmark.json").read_text())
    assert (
        len(data["rows"]) == 2
        and len(data["answers"]) == 12
        and (tmp_path / "benchmark.md").is_file()
    )
    assert data["rows"][1]["kv_bytes"] >= data["rows"][0]["kv_bytes"]


def test_benchmark_answers():
    cases = list(tasks(4, 7, nodes=9, hops=4))
    assert cases == list(tasks(4, 7, nodes=9, hops=4))
    assert {t.answer for t in cases if t.name == "bfs"} == {"4"}
    assert len({t.name for t in cases}) == 6


def test_stream_usage_and_stop(client):
    args = {"messages": [{"role": "user", "content": "math"}], "max_tokens": 12}
    result = client.post("/v1/chat/completions", json=args).json()
    output = result["choices"][0]["message"]["content"]
    assert output
    args.update(stop=output[:2], stream=True, stream_options={"include_usage": True})
    lines = client.post("/v1/chat/completions", json=args).text.splitlines()
    chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
    assert chunks[-1]["usage"]["completion_tokens"] <= 12
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert not any(c["choices"][0]["delta"].get("content") for c in chunks[:-1])


def test_demo_boot():
    from loop_upcycle.adapters import load_model
    from loop_upcycle.server.app import boot_demo

    with TestClient(boot_demo(lambda: load_model("tiny", "cpu"))) as client:
        assert "Loop Studio" in client.get("/").text
        assert client.get("/api/model-info").json()["tiny"]
        assert client.get("/openapi.json").status_code == 200
