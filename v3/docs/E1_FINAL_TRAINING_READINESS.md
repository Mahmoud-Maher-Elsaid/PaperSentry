# PaperSentry V3: E1 final training readiness

**Readiness date:** 2026-12-18 (Cairo time)
**Base commit:** `66e237c17e70b987f5f564fc32f14a845b4f41f6`
**Status: READY for operator-run initial E1 training.** The bounded engineering smoke runs, validation gates, and regression suites passed. Full E1 research training has **not** been started. The final command appears at the end.

## Final decisions and audit provenance

- Primary similarity threshold remains **0.65**. Item 10 is **UNSURE**.
- All 50 official pairs were reviewed independently by this AI reviewer, blind to the existing Claude proposal during the first pass. The proposed and independent verdicts were compared only after the first-pass record was fixed. A disagreement becomes UNSURE. The separate final file records rationale, confidence, reviewer provenance, UTC timestamp, and hashes for the original sheet, manifest, and proposal. No AI decision is represented as a human annotation.
- Final adjudication: **10 YES, 34 NO, 6 UNSURE**. There were 46 exact agreements; four disagreements were conservatively marked UNSURE. The five strata counts (YES/NO/UNSURE) are **1/8/1, 2/7/1, 0/10/0, 1/7/2, 6/2/2**.
- All YES and UNSURE pairs are protected as must-link relations for leakage control. Automated edges are retained. The AI-only alternative is documented as a transparent amendment in `EVALUATION_PROTOCOL.md` and D-037 in `DECISION_LOG.md`; the original human-audit workflow remains available and the original human sheet is unchanged.
- The primary threshold was not changed in response to AI votes. The original STANDARD evaluation retains its frozen designation. Any future V3 reuse of that previously evaluated split must be labeled exploratory follow-up, not independent confirmation.
- The original human audit, Claude proposal, source archives, sealed test set, V2 and STANDARD artifacts remain unchanged. The AI audit and visual review materials remain private and git-ignored.

## Group and fold integrity

The final 50 records, source hashes, proposal identities, explicit item 10 decision, and required fields passed `validate-ai-grouping`. Both protocols were recalculated and validated before publication. Both have five balanced folds covering the same 658 eligible claims, with fold sizes 131–132 and maximum label deviation 0.0073. There are **zero overlapping claim groups crossing outer or inner train/validation folds** in either protocol. The 117-claim reserve remains intact; no pool claim was removed due to reserve adjacency. Threshold 0.65 and original automated edges are preserved.

Fold fingerprints:

- Protocol A: `ebb07e8088926f3b768370351d883f0a20e79cdc76a90bd93cfcebfb9d187c2f`
- Protocol B: `5965b7943f4db94d0feac89b2cbe096231070f8cee18492feb488ea64ac10bd4`

Training preparation, checkpoint reuse, status, and aggregation bind to current fold fingerprints. Stale or unfinished artifacts with a different fingerprint are rejected; no old output is overwritten or deleted.

## Trainer and experimental protocol

E1 uses the existing SciBERT verifier and evidence ranker, a 100 epoch ceiling, validation early stopping with patience **5** and macro-F1 minimum improvement **0.001**, and restores the best validation-selected checkpoint. AdamW uses learning rate 1.8e-5 and weight decay 0.02 on weight matrices, dropout 0.20, gradient clipping at 1.0, warmup and cosine decay, and class-imbalance-aware loss weights. Each epoch records training and validation losses and macro-F1, generalization gaps, throughput, GPU memory, and device telemetry. Precision is selected only after the environment-specific numerical check.

Initial experiments use 3 pre-registered seeds (231000814–816); finalists use 5 (add 817–818). Model selection uses inner training/validation data. The protocol does not tune on the official development split previously used for final evaluation. Any additional analysis on that previously evaluated split must be labeled exploratory. No research metric is claimed by this readiness check.

## Validation completed

| Gate | Result |
|---|---|
| AI grouping audit validation | PASS, 50 complete and source hashes verified |
| Fold integrity | PASS, A and B outer/inner leakage checks, balanced partitions and reserve checks |
| Scorer self-check | PASS, all 7 built-in checks |
| Training preparation | PASS, verified local model assets and bf16 precision check |
| Dry-run | PASS, all five Protocol A fold plans |
| GPU smoke train and evaluation | PASS, bounded fold 0 / one seed / one capped epoch per component |
| Resume and checkpoint integrity | PASS, CPU continuous/resumed equivalence and checkpoint SHA guard |
| V3 tests | PASS, 73 passed |
| V2 tests | PASS, 26 passed |
| Original project tests | PASS, 30 passed |
| Ruff | PASS, repository-wide |
| E1 launch readiness/status | PASS, zero completed units and no blockers; full E1 was not launched |
| Independent code review | PASS, no release blocker; reviewer did not access private claim audit material |

The GPU smoke was an engineering check only. It ran for 269.8 seconds overall; the verifier and ranker trained 22.10 and 77.49 seconds respectively, with full epoch-plus-validation times of 25.17 and 93.51 seconds. No smoke accuracy or other score is reported as a research result. CPU resume equivalence and GPU bounded smoke are separate checks.

## Hardware, runtime, and storage

Measured environment: RTX 3070 Ti Laptop GPU, 8 GiB VRAM, driver 610.91, CUDA 12.8, PyTorch 2.7.1+cu128, Python 3.11.0. The numerical check passed for bf16 (100% argmax agreement, maximum logit difference 0.00358, relative loss difference 0.057%). Smoke device memory peaked at 4,595 MiB; PyTorch reserved 3.00 GiB for verifier and 3.51 GiB for ranker. GPU temperature reached 76 °C. These measurements were made under other regression workload, so timing may vary.

Based on the measured epoch and per-unit evaluation times, initial E1 (15 fold/seed units, verifier plus ranker) is estimated at **about 3.6–6.6 hours** for roughly 6–12 epochs per component, with material hardware and early-stopping variation. This is a planning estimate, not a performance result or a promise. Thirty retained component checkpoints are estimated at about **12.3 GiB**; reserve **at least 18 GiB** for checkpoints and transient files. The workspace had approximately 498 GiB free at measurement time.

## Limitations and remaining work

The AI-assisted audit is explicitly not human annotation. It covers the authorized 50-pair sample and cannot establish human inter-annotator reliability. Protocol A intentionally permits distinct claim groups from the same abstract, while Protocol B is retained as the stricter sensitivity protocol. Full E1 and all V3 research evaluations remain unrun. Official upstream scorer-script parity is an optional follow-up and was not part of the passed seven-check built-in scorer gate. Separate E4/E5 audit requirements remain relevant to those experiments, not E1. GPU kernels may introduce small nondeterministic numerical variation across runs or environments.

The readiness and public source documentation contain no claim text. The final private audit, dataset content, model weights, checkpoints, and run outputs are excluded from Git. The repository visibility was verified as PRIVATE.

## Exact final PowerShell command

Run this from PowerShell only when ready to begin the full 15-unit E1 initial-seed experiment. This command was checked against the live E1 gate and does **not** set smoke or epoch limits. It was not executed during this readiness work.

```powershell
Set-Location 'F:\AI\Ran_Project\PaperSentry'
& '.\.venv\Scripts\python.exe' -B v3\run.py train --experiment E1 --seeds initial
```
