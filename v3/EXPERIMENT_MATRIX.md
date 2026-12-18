# PaperSentry V3: experiment matrix

**Status:** R0–R5 and the R6 trainer implemented (E1–E5, `run.py train`). **No experiment has run**; only code-path smoke tests (never evidence). Readiness: `python v3/run.py gates` and `run.py train-status --experiment E1`.

**Component reuse (D-032):** E2–E4 train only the verifier and reuse E1's ranker for the same fold and seed; E5 trains only the ranker and reuses E1's verifier. E1 must therefore finish first, for the same seeds.

**Defaults:**
- **Initial runs:** Protocol A 5-fold CV × **3 seeds** (15 runs per configuration).
- **Shortlisted finals and their reference:** **5 seeds** (25 runs).
- **PubMed:** 3 seeds.
- **Protocol B:** reported for every finalist.

**Paired design.** Every comparison uses identical folds, claims and seeds, with a grouped paired bootstrap (EVALUATION_PROTOCOL §11).

**Columns:**
- "Value" is expected scientific information per GPU hour, a prioritisation judgement and not a predicted gain.
- GPU-hours follow [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md).

**Baselines carried forward (frozen, never retrained):**
- STANDARD and V2 models;
- BM25, dense MiniLM and hybrid RRF retrieval.

V3 reimplements its own reference **B0** (the V2 recipe on SciBERT, including V2's negative handling via `ranker_rows(policy="v2_reference")`) under the V3 protocol.

**The old document reranker is an ablation.** It is never assumed to help (D-016). The default pipeline is hybrid retrieval *without* the cross-encoder document reranker; the reranker appears only as an ablation arm.

**Agent optimisation is frozen** (D-018). The agent runs only as a fixed-policy reference until the core pipeline beats B0 on the pre-registered primary comparison.

## Tier 0: no training

| ID | Experiment | Question | Gate | GPU-h | Value |
|---|---|---|---|---|---|
| E0.1 | Re-score STANDARD dev predictions with the original SciFact scorer | Comparability with the literature | **Needs `EXPLORATORY_ACCESS: scifact_dev` (dev labels are final-evaluation labels)** + official-script cross-check | 0 | High |
| E0.2 | Oracle substitution on Protocol A folds with B0 (gold docs → gold sentences → gold aggregation) | Where accuracy is lost | Core gates | about 1 | High |
| E0.3 | Retrieval on T1 folds: BM25, dense, hybrid, **hybrid + old reranker (ablation)** | Is the reranker harmful outside dev? | Core gates | under 0.5 | High |
| E0.4 | Hard-negative audit (150 items, prepared) | Rate of relevant "negatives" | Human verdicts | 0 | High |
| E0.5 | IG faithfulness on the frozen V2 verifier, internal validation | Is IG faithful at all? | none beyond licences | about 1 | Medium |

## Tier 1: highest value per GPU hour (SciBERT; 3 seeds unless marked)

| ID | Configuration (vs B0) | Root cause | Primary metric | Runs | GPU-h | Value | Extra gate |
|---|---|---|---|---|---|---|---|
| **E1** | **B0 reference** (verifier + ranker) under the V3 protocol | n/a | All | 15 + 15 | 2.1 | Required first | Core |
| E2 | M1: retrieval-realistic NEI supervision (judged + 2 retrieved unjudged NEI pairs per claim, D-035) | RC1 | Pipeline abstract-label F1 | 15 | 1.1 | High | Core |
| E3 | M2: class-aware loss + NLL-aware selection | RC2, RC4 | Directional-error rate | 15 | 1.1 | High | Core |
| E4 | M3: **manually verified** contradiction minimal pairs only | RC2 | CONTRADICT recall; directional errors | 15 | 1.2 | High | Contradiction audit complete |
| E5 | M5: unmarked sentences unlabelled (`exclude_unlabeled`); recall@3 selection; pointwise loss (pairwise deferred as E5b, D-034) | RC3 | Rationale recall@3 | 15 | 1.5 | High | Hard-negative audit complete |
| E6 | Best of E2–E5 combined (**shortlisted, 5 seeds**) + B0 re-run at 5 seeds | n/a | Pipeline abstract-label F1 | 25 + 25 | 5.4 | High | Core |
| E7 | M10: per-fold calibration and abstention on E6 | RC4 | ECE, AURC | post-hoc | 0.2 | High | n/a |
| E8 | Ablations of E6 (each component removed; **old reranker added back as an arm**) | n/a | Pipeline F1 | 5 × 15 | 5.3 | High | n/a |

**Pre-registered primary comparisons**, recorded in the decision log before E2 runs:
1. E6 − B0 (5 seeds), pipeline abstract-label F1, Protocol A.
2. E3 − B0 (3 seeds), directional-error rate.
3. E5 − B0 (3 seeds), rationale recall@3.

## Tier 2: conditional on Tier 1 evidence

| ID | Configuration | Condition | Runs | GPU-h | Value |
|---|---|---|---|---|---|
| E9 | PubMedBERT with the E6 recipe (3 seeds; 5 if shortlisted) | Asset + licence | 15 | 1.5 | High |
| E10 | DeBERTa-v3-base with the E6 recipe | Asset + licence; VRAM measured | 15 | 2.9 | Medium |
| E11 | Abstract-level joint model (512 tokens), best encoder | E0.2 shows selection loss ≥ 0.05 | 15 | 3.6 | High |
| E12 | Scientific dense retrievers, zero-shot, + hybrid | Licences | inference | 1.0 (+1.5 for the SciFact-Open index) | Medium; High for open corpus |
| E13 | Evidence-aware contrastive auxiliary loss | E6/E11 gains < 0.02 | 15 | 1.8 | Low–Medium |
| E14 | Agent stopping policies | **FROZEN** (D-018) | n/a | n/a | n/a |
| E15 | Protocol B re-run of the finalists (5 seeds) | Always for finalists | 3 × 25 | 6.0 | High |

## Tier 3: PubMed (expensive, low expected headroom)

| ID | Configuration | Runs | GPU-h | Gate |
|---|---|---|---|---|
| P1 | V2 recipe, SciBERT, 12K abstracts (excluding the sealed slice), 3 seeds | 3 | 4.5 | PubMed licence confirmed |
| P2 | PubMedBERT, same recipe | 3 | 4.5 | + asset |
| P3 | Whole-abstract sequential classifier, best encoder | 3 | 5.0 | n/a |
| P4 | 24K-abstract scaling point (only if P2/P3 gain), 1 seed | 1 | 3.0 | n/a |

## FINAL-1: single-access confirmatory run (EVALUATION_PROTOCOL §9)

| ID | What | GPU-h |
|---|---|---|
| C1 | Frozen SciFact system on SciFact-Open (open corpus, label-only scorer), **or** on the internal reserve (original scorer) | 1.0 + index |
| C2 | Zero-shot transfer: HealthVer (conservative licence rules) and Check-COVID | 0.5 |
| C3 | Frozen PubMed model on the sealed slice | 0.2 |
| C4 | Exploratory dev, only with `EXPLORATORY_ACCESS` logged | 0.3 |

## Recording rules

`runner.RunRecorder` writes `v3/runs/<id>/record.json` for every run, including failures. Each record holds:
- config digest;
- input and source fingerprints;
- metrics;
- wall time;
- peak allocated and reserved VRAM.

Predictions are stored with IDs only. Only finalists' best weights are kept. Every row gets a status in `v3/results/STATUS.md` once experiments start.
