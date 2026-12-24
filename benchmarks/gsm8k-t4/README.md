# Does looping help Qwen3.5-0.8B solve more math problems?

**Three passes and one pass each solved 67 of 186 fresh problems.** Three passes corrected four answers and lost four. They used 87% more generation time on a Tesla T4. For this checkpoint, one pass is the better default.

![One and three passes tied at 36.02% accuracy. The full run took 381 seconds for one pass and 713 seconds for three. Early one-pass batches were unusually slow.](confirmation.png)

These are held-out questions from the GSM8K **training** split. Both adapters were trained once. The official test set was untouched. The notebooks use the library's gate and configuration code with a separate text-only Qwen3.5 hybrid decoder. The package CLI supports metadata inspection for this model. The notebooks handle actual training and generation.

## Two questions, two controls

1. **Does extra inference depth help?** Run the same jointly trained weights at one and three passes. Only the second and third passes use the learned write gate.
2. **Does training at several depths help one-pass inference?** Compare that checkpoint at one pass with a separate LoRA trained at one pass throughout. This comparison is exploratory because the schedules and training compute differ.

| Evaluation | Standard LoRA | Joint, 1 pass | Joint, 3 passes | Three vs one |
| --- | ---: | ---: | ---: | ---: |
| Pilot, 64 questions | 25 (39.06%) | 29 (45.31%) | 27 (42.19%) | −3.13 pp |
| **Fresh confirmation, 186 questions** | **65 (34.95%)** | **67 (36.02%)** | **67 (36.02%)** | **0.00 pp** |
| Pooled, 250 questions | 90 (36.00%) | 96 (38.40%) | 94 (37.60%) | −0.80 pp |

The pilot also scored the unmodified model (17/64), the untrained gate at three passes (18/64), and the joint checkpoint at two and four passes (29/64 and 25/64). The base model hit the token limit 38 times. Improvements over that control can reflect shorter, better-formatted answers.

### Paired results on the fresh questions

| Treatment vs control | Fixed | Lost | Change | 95% paired interval | Exact p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint 3 vs joint 1 | 4 | 4 | 0.00 pp | −3.23 to +2.69 pp | 1.000 |
| Joint 1 vs standard LoRA | 6 | 4 | +1.08 pp | −2.15 to +4.30 pp | 0.754 |
| Joint 3 vs standard LoRA | 7 | 5 | +1.08 pp | −2.69 to +4.84 pp | 0.774 |

At one and three passes, 63 questions were right both times and 115 were wrong both times. Of the four regressions, three ended in incorrect numbers and one hit the token limit. The separate LoRA comparison shrank from a 6.25-point pilot advantage to 1.08 points. Neither comparison establishes an improvement. The pooled row is descriptive and reuses the initial pilot.

Intervals use 20,000 paired question resamples with seed 173. The two-sided exact McNemar test conditions on changes in correctness. These statistics cover question sampling for one pair of checkpoints. Repeated training seeds and matched LoRA update counts would be needed to study the training effect further.

## Costs on the fresh questions

| Configuration | Total generation | Correct/min | Median decode step | Peak allocation | Hit cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard LoRA | 346.26 s | 11.26 | 57.52 ms | 1.614 GiB | 15/186 |
| Joint 1 | 381.38 s | 10.54 | 59.81 ms | 1.614 GiB | 10/186 |
| Joint 3 | 713.37 s | 5.64 | 114.08 ms | 1.699 GiB | 14/186 |

There were 46 batches of four and a final batch of two per condition. Each batch ran until all sequences stopped or reached the limit. Generation time includes prefill and decoding. Loading, tokenization, scoring and disk I/O are excluded. A decode step advances the batch by one position. The column reports the median of 47 per-batch mean step times after the first token. Peak memory uses PyTorch's maximum allocated bytes across these batches. The three-pass increase was **86.35 MiB**. Driver overhead and other processes are excluded.

### Why the short timing trials disagree

The original notebook timed configurations sequentially. Six forced 32-token trials at batch size one recorded a median of **4.51 s for one pass and 3.45 s for three**. The one-pass trials ranged from 2.74 to 5.47 s. In natural generation the first four one-pass batches had a median step time of 120.9 ms, compared with 59.4 ms over the remaining 43. The logs do not establish the cause. The first pilot had measured 1.75 and 3.46 seconds for one and three passes respectively.

Use the complete generation totals for the observed workload. Treat the short confirmation trials as unstable. All trials are retained. The public notebooks now interleave fixed-length measurements, warm each condition after switching adapters, flag large variation and store complete rounds. The follow-up balances all six orders of its three conditions. The archived numbers predate that change.

The batch-one measurements still show how storage scales. For one and three passes, mean cache size was 20.43 and 40.85 MiB. Of the 20.43 MiB added, 18.84 MiB came from recurrent and convolution state. The rest came from attention keys and values. The peak allocation increased by 20.75 MiB at this shorter length.

### Did the gate open?

A separate teacher-forced replay used the 64 pilot completions. Across 5,851 text positions, the median coefficient rose from an initial 1.80% to 3.06% at pass two and 2.86% at pass three. Median relative hidden-state changes were 1.78% and 1.63%. Within every question the median step shrank, including all four regressions. A smaller step alone cannot certify correctness. The replay excludes EOS and measures updates before the FP16 cast. [Per-question medians](pilot_gates.csv) are separate from the pooled position statistics.

## Reproduce in Colab

1. Open [01_pilot.ipynb](01_pilot.ipynb) in a fresh T4 runtime and run all cells with the default pilot settings. Keep the exported ZIP. The pilot trains both adapters, evaluates seven conditions and exports the weights separately from the base checkpoint.
2. Open [02_confirm.ipynb](02_confirm.ipynb) in a fresh T4 session. Select that ZIP via Drive, a mounted path or upload. The notebook checks settings and split IDs, records input hashes, freezes both adapters and evaluates the remaining 186 questions. It never retrains. Protocol 3 and 4 pilot ZIPs are accepted.
3. Compare the fresh scores before examining the pooled totals. Do not use the full profile to reproduce the pilot. That profile changes the training budget, generation limit and evaluation split.

Only run the first notebook's **pilot** profile with default settings for this comparison. Other profiles explore separate questions. The public notebooks are self-contained. No adapter weights, private outputs or tracking credentials are included in the repository.

### Run settings

| Setting | Value |
| --- | --- |
| Model | `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17` |
| Data | `openai/gsm8k` main at `740312add88f781978c0658806c59bc2815b9866` |
| Split | Seed 73 reserved 256 training rows. The first 64 were scored in the pilot, the next 186 in confirmation and the final six used for timing. |
| Model layout | 6 prelude, 12 core, 6 coda. The 24 layers include 18 Gated DeltaNet and 6 full-attention layers. |
| Optimization | 208 examples in the same order, 104 updates per arm. Rank-8 LoRA on every MLP down projection. Joint training used eight gate-only steps at three passes then 24 steps at each depth from one to four. |
| Training costs | The joint run took 202.80 s of training steps and peaked at 1.617 GiB. Separate LoRA took 186.44 s and peaked at 1.577 GiB. |
| Inference | Greedy, thinking disabled, 192 output tokens, per-token update gate, independent cache per pass and no early exits |
| Scoring | Exact final number after a separate `####` marker. A flexible extraction check gave the same scores on all three confirmation conditions. |
| Hardware | Tesla T4, CUDA 13.0, FP16 backbone, FP32 adapters, Torch 2.14.1+cu130, Transformers 5.27.1, PEFT 0.22.0 |

## Audit the published tables

With NumPy installed, run this from the repository root. No model download or GPU is needed.

```bash
python benchmarks/gsm8k-t4/verify.py
```

The verifier checks split membership and reconstructs results from [per-question flags](scores.csv), [fixed-length trials](fixed_length_trials.csv), [generation batches](generation_batches.csv) and [gate summaries](pilot_gates.csv). See the [score summary](summary.csv) and [training measurements](training.csv). The public tables omit questions, reference answers, generated text and tensors. A fresh text regrade requires the original archives or a rerun.
