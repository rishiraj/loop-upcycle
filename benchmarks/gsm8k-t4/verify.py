"""Rebuild the reported comparisons using NumPy and the shareable run tables."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parent
SHARED = ("R1", "R3", "lora_only")


def read(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def grouped(name):
    rows = defaultdict(list)
    for row in read(name):
        rows[row["split"], row["arm"]].append(row)
    return rows


def compare(a, b):
    assert a.keys() == b.keys()
    n = len(a)
    wins = sum(a[k] > b[k] for k in a)
    losses = sum(a[k] < b[k] for k in a)
    flips = wins + losses
    tail = sum(math.comb(flips, k) for k in range(min(wins, losses) + 1))
    p = min(1, 2 * tail / 2**flips)
    draws = np.random.default_rng(173).multinomial(
        n, [wins / n, losses / n, (n - flips) / n], size=20_000
    )
    interval = np.quantile(100 * (draws[:, 0] - draws[:, 1]) / n, [0.025, 0.975])
    delta = 100 * (wins - losses) / n
    print(
        f"  {wins} wins, {losses} losses, {delta:+.3f} pp, 95% interval "
        f"[{interval[0]:+.3f}, {interval[1]:+.3f}], p = {p:.5f}"
    )
    return wins, losses


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable data checks.")
    order = np.random.default_rng(73).permutation(7473)
    ids = {"pilot": set(order[:64]), "confirm": set(order[64:250])}
    scores = grouped("scores")
    batches = grouped("generation_batches")
    fixed = grouped("fixed_length_trials")
    summaries = grouped("summary")
    assert len(scores) == 10 and scores.keys() == batches.keys() == fixed.keys() == summaries.keys()
    assert sum(map(len, scores.values())) == 1006
    assert sum(map(len, batches.values())) == 253
    correct = {}
    for key, rows in scores.items():
        split, arm = key
        answers = {int(r["gsm8k_train_row"]): int(r["correct"]) for r in rows}
        assert set(answers) == ids[split] and len(answers) == len(rows)
        assert set(answers.values()) <= {0, 1}
        correct[key] = answers
        timing = fixed[key]
        costs = batches[key]
        assert len(summaries[key]) == 1
        summary = summaries[key][0]
        assert sorted(int(r["repeat"]) for r in timing) == list(range(6))
        assert all(int(r["batch"]) == 1 and int(r["steps"]) == 32 for r in timing)
        assert sorted(int(r["batch_id"]) for r in costs) == list(range(math.ceil(len(rows) / 4)))
        for r in costs:
            group = [x for x in rows if x["batch_id"] == r["batch_id"]]
            assert len(group) == int(r["batch"]) <= 4
            assert max(int(x["generated"]) for x in group) == int(r["steps"])
            assert sum(int(x["input_tokens"]) for x in group) == int(r["prompt_tokens"])
        for r in timing + costs:
            duration = float(r["ttft_ms"]) + float(r["decode_ms"]) * (int(r["steps"]) - 1)
            assert math.isclose(duration, 1000 * float(r["seconds"]), abs_tol=1e-5)
            cache = sum(float(r[k]) for k in ("kv_mib", "recurrent_mib", "index_mib"))
            assert math.isclose(cache, float(r["cache_mib"]), abs_tol=1e-6)
        wall = sum(float(r["seconds"]) for r in costs)
        count = sum(answers.values())
        computed = {
            "correct": count,
            "n": len(rows),
            "strict_pct": 100 * count / len(rows),
            "flexible_pct": 100 * mean(int(r["loose_correct"]) for r in rows),
            "parsed_pct": 100 * mean(int(r["parsed"]) for r in rows),
            "capped_pct": 100 * mean(r["capped"] == "True" for r in rows),
            "effective_layers": mean(float(r["effective_layers"]) for r in rows),
            "answers_s_total": wall,
            "correct_min": 60 * count / wall,
            "fixed_s": median(float(r["seconds"]) for r in timing),
            "decode_ms": median(float(r["decode_ms"]) for r in timing),
            "ttft_ms": median(float(r["ttft_ms"]) for r in timing),
            "peak_gib": max(float(r["peak_gib"]) for r in timing),
            "cache_mib": mean(float(r["cache_mib"]) for r in timing),
            "generation_peak_gib": max(float(r["peak_gib"]) for r in costs),
        }
        for col, value in computed.items():
            assert math.isclose(value, float(summary[col]), abs_tol=1e-6), (key, col, value)
        print(
            f"{split:8} {arm:10} {count}/{len(rows)}  {wall:7.2f} s  "
            f"{60 * count / wall:5.2f} correct/min"
        )
    for arm in SHARED:
        correct["pooled", arm] = correct["pilot", arm] | correct["confirm", arm]
    for split, expected in [("pilot", (2, 4)), ("confirm", (4, 4)), ("pooled", (6, 8))]:
        print(split, "R3 vs R1")
        assert compare(correct[split, "R3"], correct[split, "R1"]) == expected
        print(split, "R1 vs separate LoRA")
        compare(correct[split, "R1"], correct[split, "lora_only"])
    gates = read("pilot_gates")
    assert len(gates) == 128
    medians = {
        (int(r["gsm8k_train_row"]), int(r["pass"])): float(r["median_relative_step"]) for r in gates
    }
    assert all(medians[i, 3] < medians[i, 2] for i in ids["pilot"])
    for arm in SHARED:
        values = [float(r["decode_ms"]) for r in batches["confirm", arm]]
        print(f"{arm} median batch decode step {median(values):.2f} ms")
    print("All checks passed. The fixed-length confirmation trials have substantial R1 drift.")


if __name__ == "__main__":
    main()
