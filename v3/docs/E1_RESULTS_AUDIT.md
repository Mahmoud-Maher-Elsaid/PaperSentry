# PaperSentry V3: E1 results audit

**Date:** 2026-12-19. **Auditor role:** independent, read-only. **Scope:** E1 (B0 = V2 recipe), 5 Protocol A outer folds × 3 seeds = 15 units, 30 trained components.

**Method:**
- Every number below was recomputed from saved artefacts.
- Every saved model was re-run in inference only. No training was started, and no file under `v3/runs/E1`, `v3/protocol`, STANDARD (`src/`, `artifacts/`) or V2 (`v2/`) was modified.
- **Scripts:** `v3/diagnostics/e1_audit.py` (inference, resumable) and `v3/diagnostics/e1_audit_aggregate.py`.
- **Outputs:**
  - Per-unit detail: `v3/runs/E1_audit/` (git-ignored; IDs and labels only).
  - Aggregates: `v3/docs/E1_results_audit_stats.json`.

**Estimator (D-033):** per seed, the 5 outer folds are pooled (each of the 658 pool claims is held out exactly once). Values are reported as mean ± SD over the 3 seeds. The 117-claim sealed reserve and all final-evaluation labels were not used.

---

## Verdict

| Question | Answer |
|---|---|
| Are the reported E1 numbers correct? | **Yes.** All four reproduce exactly (§1) |
| Is the scorer integration correct? | **Yes.** An independently written scorer agrees on all 15 units and all 3 conditions (§2) |
| Any leakage or sealed-set access? | **None found** (§6). One disclosed protocol deviation: the grouping audit was AI-adjudicated, not human (D-037) |
| Why is end-to-end F1 low? | **The verifier almost never abstains on irrelevant abstracts.** 93% of false positives come from abstracts that are not evidence, or from claims with no evidence at all. Retrieval is a secondary limit; label accuracy on true evidence is the second bottleneck (§3) |
| Is E1 acceptable as final performance? | **No.** E1 is the baseline (B0) and must not be reported as the system's final performance |
| Next step | **GO for E2, then E3** (pre-registered, gates pass, no protocol change needed). **NO-GO** for E4 and E5 (human audits missing), for any tuning on outer-fold results, and for any access to the sealed reserve (§7) |

---

## 1. Recomputation and checkpoint integrity

| Reported | Recomputed from saved files | Note |
|---|---|---|
| Mean best inner-validation verifier F1 0.76782 | **0.76783** (SD 0.060, range 0.691–0.892) | A maximum over epochs on 110–134 inner pairs: selection-biased, not a performance estimate |
| Mean best inner-validation ranker F1 0.80411 | **0.80411** (SD 0.025, range 0.762–0.834) | Same caveat |
| Mean outer hybrid abstract-label-only F1 0.22830 | **0.2283** (mean of 15 units, SD 0.025) | Under the pre-registered estimator (pooled per seed): **0.2282 ± 0.0141** |
| All 30 models early-stopped | **30/30** `early_stopping` | Verifier ran 7–19 epochs; ranker 6–16 |
| Peak GPU memory 5.98 GiB | **5.98 GiB** (ranker); verifier 4.81 GiB | |

**Integrity (15/15 units for every check):**
- The SHA-256 of every `best_weights.pt` matches its report.
- Resumable checkpoints were removed after completion.
- Configuration digest = current E1 registry.
- Fold identity = current folds.
- No smoke units.
- Each component signature was recomputed from scratch: training/validation data rebuilt from the current folds, plus hyperparameters, seed and precision. All 30 match the stored signatures, which proves every model was trained on exactly the leakage-checked data.

**Provenance:** all 15 `unit.json` files record commit `1e73afd` with no uncommitted source changes, bf16 precision, and an identical source-tree digest.

**Exact reproduction:** re-running the saved models through the pipeline gave the stored per-claim counts for all 4 metrics × 3 conditions, plus identical document lists: **225/225 checks exact**.

## 2. SciFact scorer integration

- **Independent scorer:** `reference_score` in `e1_audit.py` was written from the SciFact paper's definitions without reusing `scifact_metrics`. It gives identical correct/predicted/gold counts for every metric, condition and unit (45/45 condition-units).
- **Label mapping:** `LABELS` order is shared by data, training and evaluation. Gold abstracts carry one label each (asserted for every evidence abstract).
- **Document IDs:** gold and predicted keys are normalised to strings in the scorer; the pipeline uses integer corpus IDs consistently. Retrieved document lists match the stored ones exactly.
- **Sentence indices:** 0-based abstract sentence indices, the same as the gold `sentences` lists. Abstract-level rationale credit uses the first 3 predicted sentences. Sentence-level credit requires the whole gold rationale set to be predicted.
- **NEI handling:** NEI predictions are not counted as predictions (they do not enter the precision denominator). Claims with no gold evidence contribute 0 gold abstracts, so any non-NEI prediction for them is a false positive. This matches the official SciFact definition.
- **Conclusion:** the low F1 is not a scoring or formatting artefact.

## 3. Why end-to-end F1 is low

### 3.1 Stage-by-stage decomposition (abstract label-only F1; mean ± SD over seeds)

| Condition | Precision | Recall | F1 |
|---|---|---|---|
| Hybrid top-3 + ranker rationale + verifier (**primary**) | 0.143 | 0.567 | **0.228 ± 0.014** |
| Hybrid top-20 reranked by ranker, top-3 kept (ablation) | 0.139 | 0.550 | 0.222 ± 0.017 |
| Oracle documents (cited abstracts) + ranker rationale | 0.436 | 0.667 | 0.527 ± 0.018 |
| Gold evidence abstracts + ranker rationale | 0.696 | 0.667 | 0.681 ± 0.022 |
| Gold evidence abstracts + **gold rationale** (oracle evidence) | 0.702 | 0.654 | 0.677 ± 0.024 |

**Counterfactuals on the primary condition** (descriptive, computed from the error taxonomy):

| Scenario | F1 |
|---|---|
| Observed | 0.228 ± 0.014 |
| Same model, but no predictions on non-evidence abstracts | **0.627 ± 0.025** |
| Additionally, every retrieved evidence abstract labelled correctly (retrieval-only ceiling) | 0.917 |

### 3.2 Retrieval (frozen hybrid BM25 + MiniLM; seed-independent)

| k | Evidence-abstract recall@k | Claims with ≥ 1 evidence abstract in top k |
|---|---|---|
| 1 | 0.690 | 0.766 |
| 3 | **0.846** | 0.892 |
| 5 | 0.887 | 0.906 |
| 10 | 0.924 | 0.933 |
| 20 | 0.961 | 0.971 |

Retrieval at k = 3 misses 15% of evidence abstracts, which is 36% of false negatives. It is a real but **secondary** limit: it caps F1 at 0.917 with everything else perfect.

### 3.3 Error taxonomy (primary condition, mean per seed over 658 held-out claims)

**False positives: 1,570.**

| Source | Count | Share |
|---|---|---|
| Uncited retrieved abstract (claim has evidence elsewhere) | 797 | **50.8%** |
| Any abstract for a claim with **no** evidence (243 of 658 claims) | 658 | **41.9%** |
| Evidence abstract, wrong label (SUPPORT ↔ CONTRADICT) | 111 | 7.1% |
| Cited non-evidence abstract | 4 | 0.2% |

**False negatives: 200.**

| Source | Count | Share |
|---|---|---|
| Evidence abstract retrieved, wrong label | 111 | **55.8%** |
| Evidence abstract not in top 3 | 71 | 35.7% |
| Evidence abstract retrieved, predicted NEI | 17 | 8.5% |

**NEI behaviour:**
- On retrieved non-evidence abstracts, the verifier predicts NEI only **7.9%** of the time (seeds: 14.3%, 7.5%, 1.9%).
- On the held-out V2-style NEI pairs (cited abstracts of no-evidence claims, BM25 sentences), NEI recall is **0.76** with precision 0.98.
- This 0.76 vs 0.08 gap is the central finding: the verifier learned to abstain on the NEI distribution it was trained on, not on the one the pipeline produces.

**Cause:**
- E1's verifier sees NEI only as cited abstracts of no-evidence claims, with BM25-chosen sentences: 179 of 1,256 training pairs (14%), the minority class.
- At inference, about 80% of verifier inputs in the primary condition are non-evidence abstracts (1,584 of 1,974 per seed), mostly uncited retrieved ones, with **ranker-chosen** sentences that look maximally relevant.
- This is RC1 from the diagnostic audit, now measured on V3 folds.

### 3.4 Per-class results (primary condition, abstract level)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| SUPPORT | 0.161 | 0.653 | 0.257 |
| CONTRADICT | 0.108 | 0.393 | 0.169 |

**Confusion** (mean counts per seed; rows = gold, columns = predicted):

| Gold \ predicted | SUPPORT | CONTRADICT | NEI |
|---|---|---|---|
| SUPPORT abstract | 201.7 | 45.3 | 12.0 |
| CONTRADICT abstract | 66.0 | 59.7 | 5.3 |
| No evidence (retrieved) | 1,000.7 | 458.0 | 125.3 |

**Held-out verifier pairs** (gold rationales, calibrated):
- macro-F1 0.703, accuracy 0.717;
- NEI F1 0.855, SUPPORT 0.752, CONTRADICT 0.502;
- directional error rate (SUPPORT ↔ CONTRADICT) **0.294**.

CONTRADICT is the weakest class: almost half of gold CONTRADICT abstracts are labelled SUPPORT.

### 3.5 Evidence selection

- Ranker rationale recall@3 on held-out evidence abstracts: **0.785**; sentence recall@3: 0.789.
- With gold abstracts, the ranker's rationale gives the same label F1 as the gold rationale (0.681 vs 0.677), so **sentence selection is not the bottleneck** for labels.
- Sentence-level selection F1 in the primary condition is 0.266, low because of predictions on irrelevant abstracts rather than poor ranking.
- Using the ranker to rerank documents (hybrid_reranked) does not help (0.222 vs 0.228), consistent with D-016.

### 3.6 Calibration and abstention

- **Temperature** (fitted on inner claims): 0.97–3.85, median ≈ 2.2. The verifier is usually strongly overconfident.
- **Held-out pair metrics, calibrated vs uncalibrated:** NLL 0.695 vs 1.148; ECE 0.099 vs 0.201.
- On non-evidence abstracts the mean calibrated maximum probability is still **0.75**.
- **Abstention curve** (predict a label only if its calibrated probability ≥ t; descriptive only, never used for selection):

| t | 0 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|
| Precision | 0.143 | 0.146 | 0.155 | 0.163 | 0.172 | 0.179 |
| Recall | 0.567 | 0.554 | 0.511 | 0.459 | 0.292 | 0.111 |
| F1 | 0.228 | 0.231 | 0.237 | 0.240 | 0.216 | 0.133 |

Confidence does not separate evidence from non-evidence abstracts: precision never exceeds 0.18. **Post-hoc thresholding cannot fix the problem.** No threshold should be selected from this curve; it is computed on outer folds.

### 3.7 Error propagation

1. **Retrieval:** passes 85% of evidence abstracts, plus 2 or 3 non-evidence abstracts per claim.
2. **Ranker:** chooses plausible sentences in every abstract, including irrelevant ones, so non-evidence inputs look like evidence to the verifier.
3. **Verifier:** labels about 92% of non-evidence inputs SUPPORT or CONTRADICT, and mislabels about 30% of true evidence.

Stage 3's failure to abstain costs about 0.40 F1 (0.228 → 0.627). Label errors and retrieval misses cost the rest of the distance to 0.917.

## 4. Overfitting, checkpoint selection and variability

| | Verifier | Ranker |
|---|---|---|
| Epoch of minimum validation NLL | 2–4 | 1–2 |
| Selected epoch (macro-F1) | 2–14 | 1–11 |
| Selected after the NLL minimum | **12/15** | **11/15** |
| Validation-NLL rise at the selected epoch (mean / max) | 0.33 / 0.97 | 0.22 / 0.61 |
| Validation-NLL rise from selected to final epoch | 0.44 | 0.36 |
| Train-probe − validation macro-F1 at the selected epoch (mean, range) | 0.19 (0.05–0.31) | 0.15 (0.04–0.20) |
| Training time (15 runs) | 0.65 h | 1.6 h |

**Overfitting:**
- Both models start overfitting in validation loss after 1–4 epochs, while macro-F1 keeps rising for a few more epochs.
- F1-based selection therefore picks overconfident checkpoints (temperatures up to 3.85). This is RC4, reproduced.
- Early stopping worked as designed: every run stopped by patience, and none came near the 100-epoch ceiling.

**Variability:**
- Inner-validation verifier F1 varies more between folds (fold 1: 0.69–0.73; fold 2: 0.81–0.89) than between seeds within a fold.
- Inner slices are small (110–134 verifier pairs), so selection is noisy.
- Pipeline F1 per unit ranges from 0.176 to 0.264. Seed SD of the pooled estimate is 0.014.
- Seed variability in NEI behaviour is large (NEI rate on non-evidence 1.9%–14.3%), so abstention is an unstable, weakly learned behaviour.

## 5. Do E2 and E3 address the bottlenecks (frozen protocol)?

| Experiment | Change (pre-registered) | Bottleneck addressed | Expected limits |
|---|---|---|---|
| **E2** (RC1) | Adds NEI pairs for every fit claim: judged cited non-evidence abstracts (weight 0.65) and 2 hybrid-retrieved, unlinked, non-group abstracts per claim (weight 0.35), with BM25 sentences | **Directly targets the dominant error** (93% of false positives come from non-evidence abstracts). Its retrieved negatives come from the same retriever the pipeline uses | (a) Sentences are BM25-chosen in training but ranker-chosen at inference, so a residual shift remains. (b) Its selection metric and temperature use V2-style inner validation, which contains no retrieval-realistic NEI (KNOWN_LIMITATIONS #26); only the pipeline metric will show its effect. (c) Retrieved negatives are unjudged (#25) |
| **E3** (RC2/RC4) | Inverse-frequency class weights (NEI is the minority, so its weight rises to the 3.0 cap) + selection on inner NLL | Overconfident selection (12/15 after the NLL minimum) and SUPPORT ↔ CONTRADICT errors (56% of false negatives, 7% of false positives). Higher NEI weight may raise abstention modestly | Does not change the NEI training distribution, so it cannot fix the main precision problem alone |

- **Conclusion:** E2 is the correct next experiment under the frozen protocol, and E3 is complementary. Neither is promised to improve F1.
- **Pre-registered tests (D-033):** E2 − B0 on `pipeline:hybrid:abstract_label_only`; E3 − B0 on `directional_error_rate`.
- **E6 rule:** E6 combines only components whose own comparison is favourable.

**Not permitted without a new, dated DECISION_LOG amendment made before seeing E2 results:**
- changing the number of retrieved documents, the rationale threshold or an abstention threshold;
- building training NEI with ranker-chosen sentences (a candidate "E2b" that would remove limit (a));
- validating on retrieval-realistic inner pairs.

Any such setting must be chosen on inner data, never on the outer-fold numbers in this audit.

## 6. Leakage and sealed sets

| Check | Result |
|---|---|
| Claim overlap between held-out / fit / inner, all 5 folds | 0 |
| Protocol A group overlap held-out vs training, and fit vs inner | 0 |
| Sealed reserve IDs in any fold | 0 (pool = 658 in every fold) |
| Each pool claim held out exactly once | Yes |
| Training supervision from fit claims only; validation from inner claims only (all folds, both components) | Yes |
| Recomputed training-data signatures = stored signatures | 30/30 |
| `protocol/sealed.json` SHA-256 | `279dbd34…` (unchanged) |
| Seal access markers (`protocol/access/`) | None exist |
| `EXPLORATORY_ACCESS:` line in DECISION_LOG (dev-label access) | None |
| Pool claims sharing a group with the reserve | 0 |

**Disclosed protocol deviation (not leakage):**
- The grouping audit was **AI-adjudicated** under D-037 (commit `1e73afd`, authorised by the project lead), not human-annotated: 10 YES, 6 UNSURE, 34 NO; item 10 UNSURE; τ = 0.65.
- YES and UNSURE pairs were added as must-link edges, so the change merges more claims (the leakage-protective direction). This audit confirmed that all 16 forced pairs share a group in both Protocol A and Protocol B.
- The official human sheet remains empty (`ba826a66…`).
- **Any report must state that fold grouping had no human validation.**

## 7. GO / NO-GO

- **GO:** E2, then E3, with the initial 3 seeds, under the frozen protocol. Gates pass and the preparation is current (verified read-only: `runs.blockers` returns none for E2 and E3). Each reuses E1's ranker.
- **GO:** pre-register now, before E2 results, any follow-up beyond the matrix (for example E2b, retrieval-realistic inner validation), as a dated DECISION_LOG entry with its primary metric.
- **NO-GO:** reporting E1 as final performance; tuning any threshold, retrieval depth or checkpoint on outer-fold results; touching the sealed reserve, SciFact dev or SciFact-Open labels; E4 (contradiction audit missing) and E5 (hard-negative audit missing).

**Estimated cost** (from E1 measurements):
- E3: about 0.7 h of verifier training plus about 0.4 h of evaluation.
- E2: about 1.7× the verifier examples, so about 1.5 h in total.

### Exact PowerShell commands (from the repository root; not executed by this audit)

```powershell
Set-Location F:\AI\Ran_Project\PaperSentry
$py = ".\.venv\Scripts\python.exe"

# 0. Read-only checks
& $py -B v3\run.py gates
& $py -B v3\run.py train-status --experiment E1
# Run this only if 'train' refuses because the preparation record is stale:
# & $py -B v3\run.py prepare-training

# 1. E2 (RC1): retrieval-realistic NEI; reuses E1 rankers
& $py -B v3\run.py train --experiment E2 --seeds initial

# 2. E3 (RC2/RC4): inverse class weights + NLL selection; reuses E1 rankers
& $py -B v3\run.py train --experiment E3 --seeds initial

# Monitoring (second window)
Get-Content v3\runs\E2\train.log -Wait -Tail 20
nvidia-smi -l 5

# 3. Results and the pre-registered comparisons
& $py -B v3\run.py results --experiment E1 --seeds initial
& $py -B v3\run.py results --experiment E2 --seeds initial
& $py -B v3\run.py results --experiment E3 --seeds initial
& $py -B v3\run.py compare --left E2 --right E1 --metric pipeline:hybrid:abstract_label_only --seeds initial
& $py -B v3\run.py compare --left E3 --right E1 --metric directional_error_rate --seeds initial

# 4. Re-run this audit's diagnostics for comparison (read-only; resumable)
& $py -B v3\diagnostics\e1_audit.py
& $py -B v3\diagnostics\e1_audit_aggregate.py
```

An interrupted `train` resumes with the same command. Report null or negative E2/E3 outcomes as they come out.
