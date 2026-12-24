"""Send depth-routed chat requests to a running local server."""

import os
import re
import sys

import requests


def choose_depth(prompt):
    signals = len(
        re.findall(r"\d+|[+*/=]|\b(?:if|then|why|prove|debug|trace|steps?)\b", prompt.lower())
    )
    return 4 if signals >= 5 else 3 if signals >= 2 or len(prompt) > 200 else 1


def ask(prompt):
    depth = choose_depth(prompt)
    response = requests.post(
        os.getenv("LOOP_URL", "http://127.0.0.1:8000") + "/v1/chat/completions",
        json={
            "model": "loop-upcycle",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 48,
            "loop_config": {
                "loop_depth": depth,
                "kv_policy": "token_selective",
                "early_exit_threshold": 0.02,
                "return_telemetry": True,
            },
        },
        timeout=180,
    )
    response.raise_for_status()
    data = response.json()
    trace = data["telemetry"]["tokens"]
    print(f"Budget {depth} · mean passes {sum(t['exit_loop'] for t in trace) / len(trace):.2f}")
    return data["choices"][0]["message"]["content"]


if __name__ == "__main__":
    print(ask(" ".join(sys.argv[1:]) or "If x = 2 and y = 3, then what is x * y + 4?"))
