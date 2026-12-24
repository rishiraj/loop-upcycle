"""Reproducible answer-only tasks. No generated code is executed."""

import itertools
import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch

from .profiler import profile


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    answer: str
    group: str = "manipulation"


def bfs(rng, nodes=8, hops=3):
    if not 1 <= hops < nodes:
        raise ValueError("Choose 1 <= hops < nodes")
    order = rng.sample(range(nodes), nodes)
    edges = list(itertools.pairwise(order[: hops + 1]))
    for j in range(hops + 1, nodes):
        edges.append((rng.choice(order[:j]), order[j]))
    # Add back edges, preserving the distance to the designated target.
    edges.extend(
        (order[j], rng.choice(order[:j])) for j in range(1, hops + 1) if rng.random() < 0.4
    )
    rng.shuffle(edges)
    queue = deque([(order[0], 0)])
    seen = {order[0]}
    while queue:
        v, d = queue.popleft()
        if v == order[hops]:
            break
        for src, dst in edges:
            if v == src and dst not in seen:
                seen.add(dst)
                queue.append((dst, d + 1))
    return Task(
        "bfs",
        f"Directed edges {edges}. Shortest path length from {order[0]} to {order[hops]}? Reply with one integer.\n",
        str(d),
    )


def arithmetic(rng, steps=4):
    a, b = rng.sample(range(17), 2)
    lines = [f"x={a}, y={b}"]
    for _ in range(steps):
        k = rng.randint(1, 7)
        if rng.getrandbits(1):
            a = (a * k + b) % 17
            lines.append(f"x=(x*{k}+y)%17")
        else:
            b = (b + k * a) % 17
            lines.append(f"y=(y+{k}*x)%17")
    return Task("modular", "\n".join(lines) + "\nFinal x+y? One integer.\n", str(a + b))


def parentheses(rng):
    chars = []
    height = peak = 0
    for _ in range(12):
        up = height == 0 or rng.random() < 0.5
        height += 1 if up else -1
        peak = max(height, peak)
        chars.append("(" if up else ")")
    text = "".join(chars) + ")" * height
    return Task("stack", f"Maximum nesting depth of {text}? One integer.\n", str(peak))


def code_fix(rng):
    op, wrong, description = rng.choice(
        [
            ("+", "-", "add"),
            ("-", "+", "subtract b from a"),
            ("*", "+", "multiply"),
            ("==", "!=", "test equality"),
        ]
    )
    return Task(
        "bug_fix",
        f"Python should {description}. Fix def f(a,b): return a {wrong} b\nReply with the replacement operator only.\n",
        op,
    )


FACTS = (
    ("Japan", "Tokyo"),
    ("Italy", "Rome"),
    ("Peru", "Lima"),
    ("France", "Paris"),
    ("India", "New Delhi"),
    ("Germany", "Berlin"),
    ("Egypt", "Cairo"),
    ("Canada", "Ottawa"),
)


def tasks(samples=1, seed=17, nodes=8, hops=3):
    if samples < 1:
        raise ValueError("samples must be positive")
    rng = random.Random(seed)
    facts = list(FACTS)
    rng.shuffle(facts)
    for i in range(samples):
        yield bfs(rng, nodes, hops)
        yield arithmetic(rng)
        yield parentheses(rng)
        yield code_fix(rng)
        country, capital = facts[i % len(facts)]
        yield Task("fact", f"Capital of {country}? City name only.\n", capital, "capacity")
        pairs = [(f"id{x}", rng.randrange(100, 999)) for x in range(5)]
        k, v = rng.choice(pairs)
        yield Task("lookup", f"{dict(pairs)}\nValue for {k}? Number only.\n", str(v), "control")


def evaluate(
    model,
    tokenizer,
    loops=(1, 2, 3, 4),
    policies=("per_loop_full", "hybrid_shared_window", "last_loop_only", "token_selective"),
    samples=1,
    seed=17,
    max_tokens=8,
    threshold=0.02,
    nodes=8,
    hops=3,
    dataset=None,
):
    model.eval()
    cases = list(tasks(samples, seed, nodes, hops))
    if dataset:
        with open(dataset, encoding="utf-8") as f:
            cases.extend(Task(**json.loads(line)) for line in f if line.strip())

    def encode(text):
        return tokenizer(text, return_tensors="pt")["input_ids"].to(model.device)

    encoded = [encode(t.prompt) for t in cases]
    rows = []
    details = []
    for r in loops:
        for policy in policies:
            with torch.inference_mode():
                model(encoded[0], num_loops=r, use_cache=True, kv_policy=policy, logits_to_keep=1)
            row = profile(model, encoded[0], r, policy, max_tokens, threshold)
            counts = {}
            for case, ids in zip(cases, encoded):
                seq = model.generate(
                    ids,
                    max_new_tokens=max_tokens,
                    num_loops=r,
                    kv_policy=policy,
                    early_exit_threshold=threshold,
                    eos_token_id=tokenizer.eos_token_id,
                )
                text = tokenizer.decode(seq[0, ids.shape[1] :], skip_special_tokens=True).strip()
                answer = text.splitlines()[0].strip() if text else ""
                ok = answer.casefold() == str(case.answer).strip().casefold()
                counts.setdefault(case.name, []).append(ok)
                details.append(
                    dict(loops=r, policy=policy, **vars(case), prediction=text, correct=ok)
                )
            row["accuracy"] = {k: sum(v) / len(v) for k, v in counts.items()}
            rows.append(row)
    return {
        "seed": seed,
        "max_tokens": max_tokens,
        "threshold": threshold,
        "model": model.config.base_model_name_or_path,
        "bridge": model.config.bridge_type,
        "rows": rows,
        "answers": details,
    }


def report(results, output):
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    names = list(results["rows"][0]["accuracy"])
    header = [
        "R",
        "KV policy",
        "Peak MiB",
        "KV KiB",
        "TTFT ms",
        "tok/s",
        "Mean R",
        "Depth ×",
        *names,
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in results["rows"]:
        values = [
            row["loops"],
            row["kv_policy"],
            row["peak_bytes"] / 2**20,
            row["kv_bytes"] / 1024,
            row["ttft_ms"],
            row["tokens_per_second"],
            row["avg_loops"],
            row["flops_proxy"],
            *[row["accuracy"][k] for k in names],
        ]
        lines.append(
            "| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in values) + " |"
        )
    table = "\n".join(lines) + "\n"
    (target / "benchmark.md").write_text(table, encoding="utf-8")
    (target / "benchmark.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return table
