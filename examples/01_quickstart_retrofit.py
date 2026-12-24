import os

from loop_upcycle.adapters import load_model

try:
    model, tok = load_model(os.getenv("LOOP_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct"))
except OSError as error:
    print(f"Checkpoint unavailable ({error}). Using random tiny Llama weights.")
    model, tok = load_model("tiny", "cpu")

ids = tok("The capital of France is", return_tensors="pt").input_ids.to(model.device)
for r in (1, 3):
    output = model.generate(ids, num_loops=r, max_new_tokens=12)
    print(f"R={r} · {model.config.effective_depth(r)} layers · {tok.decode(output[0])}")
