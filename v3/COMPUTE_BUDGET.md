# PaperSentry V3: compute budget

**Hardware (measured):**
- GPU: NVIDIA RTX 3070 Ti Laptop, 8 GB, BF16 supported.
- CPU: Intel i7-12700H, 20 threads.
- RAM: 31.7 GB.
- Disk: 499 GB free on F:.
- Software: torch 2.7.1+cu128, Python 3.11.

## 1. Measured basis (V2 run `followup-01`, SciBERT-base, BF16, batch 12 × accumulate 2, max length 192)

| Job | Training examples | Seconds per epoch (train + probe + validation) | Peak reserved VRAM | Epochs run |
|---|---|---|---|---|
| Verifier | 1,748 pairs | 22.1 | 2.98 GiB | 10 |
| Ranker | 5,950 pairs | 44.5 | 4.32 GiB | 6 |
| PubMed roles | 12,000 abstracts (about 140K sentences) | 1,218.5 | 4.32 GiB | 8 |

The whole V2 training charged 172.6 minutes. Each checkpoint, which includes optimiser state, takes 1.3 GB.

## 1b. Measured on the V3 trainer (code-path smoke tests, fold 0, 2026-12-18, bf16)

These are measurements of throughput and memory from smoke runs (2 capped epochs). Their accuracy numbers are not evidence.

| Component | Training examples (fold 0) | Train time per epoch | Full epoch incl. validation + probe | Throughput | Peak reserved VRAM | GPU util (mean) |
|---|---|---|---|---|---|---|
| Verifier (B0) | 1,212 pairs | 9.5 s | 12–16 s | 124–127 ex/s | 2.94–3.30 GiB | 68–96% |
| Verifier (E2, + retrieved NEI) | 2,118 pairs | about 17 s | 23–34 s | 123–125 ex/s | 3.12–3.40 GiB | n/a |
| Ranker (B0, v2_reference) | 4,225 rows | 26 s | 40–45 s | 158–162 ex/s | 3.50–4.29 GiB | 74–82% |
| Ranker (E5, exclude_unlabeled) | 2,127 rows | about 13 s | 31–37 s | 155–159 ex/s | 3.36–4.13 GiB | n/a |
| Held-out evaluation + pipeline (3 conditions, 132 claims) | n/a | n/a | about 90 s per unit | n/a | under 3 GiB | n/a |

- GPU temperature peaked at 80 °C, mean power 109 W. No throttling event was logged.
- Index build (5,183 abstracts, frozen hybrid): 24.9 s, once per preparation.
- `best_weights.pt`: 420 MB per component (model state only). Resumable checkpoints (model + AdamW + scheduler) are deleted when the component finishes.

**E1 projection (15 units = 5 folds × 3 seeds), from these measurements:**
- Expected epochs from V2's selection behaviour: verifier about 10–11 (best epoch ≈ 5 + patience 5); ranker about 6–7 (best epoch ≈ 1–2 + patience 5).
- Per unit: verifier 11 × 16 s ≈ 3 min, ranker 7 × 45 s ≈ 5 min, evaluation ≈ 1.5 min, giving **≈ 10 min per unit** and **≈ 2.5 h for E1** (range ≈ 2.5–5.5 h if epochs double).
- Hard ceiling (both components reach 100 epochs in every unit): ≈ 1.7 h per unit, ≈ 26 h for E1. Early stopping makes this implausible but it bounds the worst case.
- Storage: 15 units × 2 × 420 MB ≈ **12.6 GB** of kept weights, plus ≈ 2.5 GB transient checkpoints per component in progress. 499 GB are free.

## 2. Per-run estimates for V3

Estimates scale the measurements above. They carry a 1.3× margin for laptop thermal throttling and model loading. **They are estimates, to be replaced by measurements logged in every V3 run.**

| Run type | Assumption | Minutes per run | Peak VRAM (estimate) |
|---|---|---|---|
| Verifier, base encoder (SciBERT / PubMedBERT), one fold × seed | About 620 training claims per fold; about 8 epochs with patience 3; M1 adds up to about 60% more pairs | 4–6 | 3–3.5 GiB |
| Ranker, base encoder, pointwise or pairwise | About 6 epochs; pairwise sampling capped to the same example count | 5–7 | 4.3–5 GiB |
| DeBERTa-v3-base verifier (184M parameters) | About 2× SciBERT time; batch 8 × accumulate 3 | 9–12 | 5–6.5 GiB (**unmeasured; OOM risk**, fallback is gradient checkpointing) |
| Abstract-level joint model, 512 tokens, base encoder | About 1,100 claim-abstract examples; batch 4 × accumulate 6 | 12–15 | 5–6 GiB |
| PubMed roles, base encoder, 12K abstracts | 3–4 epochs (validation NLL minimum was epoch 2 in V2) | 70–95 | 4.3 GiB |
| Pipeline inference per fold (about 155 claims) | STANDARD measured 0.3 s per claim | about 1 | under 3 GiB |
| SciFact-Open dense index, 500K abstracts, base encoder | About 250–400 abstracts/s in BF16 | 25–35 per encoder | under 3 GiB |

## 3. Programme totals (from EXPERIMENT_MATRIX; 3 seeds initial, 5 for shortlisted)

| Tier | GPU-hours |
|---|---|
| Tier 0 (oracle substitution, retrieval check incl. reranker ablation, IG faithfulness; E0.1 deferred) | about 2.5 |
| Tier 1 (E1–E8; E6 and its reference at 5 seeds) | about 18 |
| Tier 2 core (E9, E11, E12, E15) | about 13.5 |
| Tier 2 optional (E10 DeBERTa, E13 contrastive; E14 agent frozen) | about 4.5 |
| Tier 3 PubMed core (P1–P3) | about 14 |
| Tier 3 optional (P4) | about 3 |
| FINAL-1 confirmatory (C1–C4) + SciFact-Open index | about 3.5 |
| **Core programme** | **about 51** |
| **Everything** | **about 59** |

Number of training runs: core about 320 short SciFact runs plus 9 PubMed runs; everything about 350 plus 10.

At roughly 10–12 GPU-hours per night or weekend day, the core needs about 5 overnight sessions. R0–R5 used no GPU time (the grouping embeddings ran on CPU in under a minute).

## 4. Storage

| Item | Size |
|---|---|
| Downloaded models (PubMedBERT 0.44 GB, DeBERTa-v3-base about 0.74 GB, SPECTER2 base + adapter about 0.5 GB, MedCPT query + article about 0.9 GB) | about 2.6 GB |
| SciFact-Open corpus text | about 0.6–1 GB (verify) |
| Dense embeddings, 500K × 768 FP16, per encoder (up to 3) | 0.77 GB each, up to 2.3 GB |
| BM25 index for 500K abstracts | 1–2 GB on disk, under 8 GB RAM |
| Per-run predictions (IDs + probabilities, no text), about 700 runs | under 3 GB |
| Transient resume checkpoint per active run (deleted on completion) | 1.3–2.2 GB |
| Kept finalist weights (model only, no optimiser), about 8 | about 4–6 GB |
| **Peak total** | **under 25 GB** (V2 runs already use 7.5 GB; STANDARD artifacts 13 GB) |

All of it goes under `v3/` (data, cache and runs git-ignored), inside the project root.

## 5. Expected bottlenecks

1. **Thermal throttling** on a laptop GPU during multi-hour runs. Throughput can fall 10–25%. Log clocks and seconds per epoch, and use a cooling pad and fixed power mode.
2. **8 GB VRAM** caps batch size for DeBERTa and 512-token inputs. Gradient accumulation keeps the effective batch at 24; gradient checkpointing is the fallback, at about 30% slower.
3. **CPU tokenisation and Python overhead** for many short SciFact runs. Tokenise once per fold and cache under `v3/.cache/`. Load the model once per process and run seeds sequentially.
4. **WDDM / Windows** overhead and occasional driver resets. Every run must be resumable (the V2 checkpoint scheme).
5. **RAM for the 500K-document BM25 index** (31.7 GB available). Use a sparse-matrix BM25 rather than Python dicts.
6. **Human time, not GPU time, is the real constraint:** manual audits (about 4–6 hours), the grouping audit (about 2 hours) and error taxonomy (about 4 hours).

## 6. Priority by scientific value per GPU hour

1. Tier 0 (about 2.5 h): it decides what matters and makes the numbers comparable.
2. E2, E3, E5 (about 6 h): direct tests of the three strongest root causes.
3. E1 reference, E6 combination, E7 calibration (about 7.5 h).
4. E9 PubMedBERT, E15 Protocol B (about 10 h): encoder effect and generalisation.
5. E11 joint model (about 6 h): only if oracle substitution shows rationale selection loses ≥ 0.05.
6. E8 ablations (about 7 h): needed for any claim that a component matters.
7. E12 retrieval (about 2.5 h): essential for the open-corpus confirmatory set, minor on the closed corpus.
8. PubMed P1–P3 (about 14 h): low expected headroom.
9. Optional: DeBERTa, contrastive learning, agent stopping, PubMed scaling.

**Explicitly infeasible on 8 GB for fine-tuning:** large encoders (DeBERTa-v3-large, BiomedBERT-large), Longformer at 4,096 tokens with useful batch sizes, and LLM fine-tuning.
