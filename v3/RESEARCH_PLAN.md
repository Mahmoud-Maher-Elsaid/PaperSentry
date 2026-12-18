# PaperSentry V3: research plan

**Status:** R0–R5 implemented (2026-12-18, D-015). Nothing is trained.
**Date:** 2026-12-18.
**Companion documents:**
- [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md): data access and splits
- [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md): every planned run
- [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md): GPU hours, VRAM and storage
- [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md): limitations
- [DECISION_LOG.md](DECISION_LOG.md): every decision and its reason

**Evidence base.** Every number in Phase 1 comes from existing records. `v3/diagnostics/phase1_summary.py` reproduces them into `v3/diagnostics/phase1_summary.txt`. It reads the V2 run records and STANDARD aggregates only: no claim text, no per-example final labels, no checkpoints.

- **"Internal validation"** is the 156-claim STANDARD internal validation split. V2 used it for checkpoint, temperature and policy selection, so its numbers are optimistic.
- **"Dev"** is the official SciFact development set (300 claims). STANDARD already evaluated it, so it is **exploratory only**.

---

## Phase 1: diagnostic audit (root causes)

### 1. Verifier generalisation gap

| Epoch | Train-probe F1 | Validation F1 | Train-probe NLL | Validation NLL |
|---|---|---|---|---|
| 3 | 0.919 | 0.818 | 0.218 | **0.488** (minimum) |
| 5 (selected) | 0.989 | **0.832** | 0.034 | 0.586 → 0.708 (uncalibrated, at calibration) |
| 10 | 1.000 | 0.823 | n/a | n/a |

**Symptoms.**
- The model memorises within 4–5 epochs on 1,748 fit pairs.
- Selection by macro-F1 chose an epoch at which validation NLL had already risen 45% above its minimum.
- The fitted temperature, 2.12, confirms strong over-confidence: calibrated ECE fell from 0.160 to 0.072.

**Root causes.**
1. **Too little supervision for a 110M-parameter encoder.** There are 619 fit claims, with 124 CONTRADICT claims (one claim can yield several pairs).
2. **The selection signal is noisy.** Validation has 229 pairs from 156 claims. Epoch-to-epoch F1 differences of 0.01 are well inside sampling noise; the CONTRADICT recall standard error is about 0.06 even before claim clustering. Early stopping therefore chases noise.
3. **The selection metric is misaligned.** Choosing on F1 while NLL rises picks the sharpest overfit model that still classifies the validation set well.

### 2. Ranker degrades from the first epoch

- Best validation F1 was 0.795 at epoch 1, then 0.766, 0.775, 0.759, 0.758 and 0.739.
- Validation NLL rose monotonically, from 0.390 to 0.789 by epoch 4.

**Root causes.**
1. **Noisy negative labels.** 2,683 fit negatives are *unmarked sentences in cited abstracts* (weight 0.45). SciFact rationales are minimal sufficient sets, not exhaustive, so some unmarked sentences are genuinely relevant. These are false-negative labels. Their rate is unmeasured; a manual audit is planned in Phase 0.
2. **Train and validation distributions differ.** 41% of fit ranker rows (2,467 of 5,950) are BM25-mined unjudged sentences from other abstracts. Validation contains none. A model that learns "other-abstract sentences are irrelevant" gains on training and gives nothing on validation.
3. **Objective and metric are misaligned.** The ranker is trained and selected as a pointwise binary classifier (macro-F1 on 831 pairs). It is used to *rank* sentences within an abstract, and rationale recall@k or MRR are never measured during selection.

### 3. PubMed sentence-role generalisation

- Internal validation macro-F1 is 0.871 (accuracy 0.918) at epoch 3. NLL was minimal at epoch 2, and the run early-stopped at epoch 8.
- **The error mass sits in two classes.** 755 OBJECTIVE→BACKGROUND and 346 BACKGROUND→OBJECTIVE confusions out of 2,369 total errors (46%). OBJECTIVE F1 is 0.734 and BACKGROUND F1 is 0.776; every other class is above 0.93.

**Root cause.** The label boundary itself is ambiguous. In PubMed RCT, roles come from author section headings, and many abstracts use BACKGROUND and OBJECTIVE interchangeably. The context model sees only the neighbouring sentences, not where the sentence sits in the whole abstract.

**Implication.** The headroom is small. Even a perfect model cannot fix heading inconsistency. Gains here buy little per GPU hour (Phase 5).

### 4. Class-specific performance and CONTRADICT

| Setting | SUPPORT→CONTRADICT | CONTRADICT→SUPPORT | CONTRADICT recall |
|---|---|---|---|
| Internal validation, gold pairs (V2) | 15 / 105 | 21 / 68 | 0.68 |
| Dev gold pairs (STANDARD, exploratory) | 79 / 216 | 37 / 122 | 0.63 |
| Dev, oracle documents (STANDARD) | 35 / 124 claims | 21 / 64 claims | 0.58 |
| Dev, full pipeline (agent) | 30 / 124 claims | 16 / 64 claims | 0.33 |

**Symptoms.**
- **Polarity errors exist with perfect evidence.** These SUPPORT→CONTRADICT errors are the most damaging kind for a fact-checking tool.
- **Internal validation hides how bad they are.** SUPPORT recall on gold pairs is 0.86 on internal validation and 0.57 on dev.

**Root causes.**
1. **Few CONTRADICT examples.** There are 124 fit claims, and many are annotator negations of a supported claim.
2. **No training signal targets polarity.** There are no minimal pairs, no negation- or quantity-aware examples, and no penalty asymmetry.
3. **The internal validation set is unrepresentative,** probably for two reasons (both hypotheses to test, H4):
   - its NEI pairs are easy to construct (see 5a);
   - grouping by shared documents keeps a claim and its negation in the same split, which is correct but removes cross-split near-duplicates that dev may contain.

### 5. Hard-negative quality and false-negative risk

**(a) NEI construction shortcut.**
- Verifier NEI pairs come *only* from NEI claims: the claim plus the top-3 BM25 sentences of its cited abstract (257 fit pairs, weight 0.65). Validation is built the same way (NEI F1 0.964).
- The verifier never sees a SUPPORT or CONTRADICT claim paired with non-rationale text and labelled NEI. That is exactly what it receives inside the pipeline, after retrieval and selection.
- This train/inference mismatch is a primary root cause of the 0.71 (oracle) vs 0.50 (pipeline) gap.

**(b) Ranker false negatives.** See 2.1. The rate needs a manual audit of a 100-sentence sample.

**(c) Mined negatives.** All 1,238 mined documents come from the training pool. 0 duplicates of positive documents were admitted.

358 mined documents are also evidence for dev claims. That is not a label leak: no dev labels were used, and they sit in the shared corpus. It does mean V2 learned to call some dev-gold abstracts irrelevant for similar training claims. The effect is small (weight 0.20) but non-zero and unmeasured.

### 6. Retrieval bottlenecks (dev, STANDARD, exploratory)

Document recall@k over 188 dev queries with evidence:

| Retriever | @1 | @5 | @10 | @20 |
|---|---|---|---|---|
| BM25 | 0.691 | 0.873 | 0.930 | 0.948 |
| Dense (general MiniLM) | 0.613 | 0.869 | 0.912 | 0.952 |
| Hybrid (RRF) | 0.666 | **0.909** | **0.941** | 0.958 |
| Hybrid + cross-encoder rerank | 0.637 | 0.862 | 0.939 | 0.958 |

**Diagnosis.**
- **Document retrieval is not the main bottleneck** on the closed 5,183-abstract corpus.
- **The reranker hurts.** It costs about 0.05 recall@5 relative to hybrid.
- **The real bottleneck is evidence selection and verification on retrieved text.** Pipeline sentence F1 is 0.27–0.30 (precision 0.19–0.22), oracle-document claim macro-F1 is 0.709, and the agent reaches 0.502.
- **An open corpus changes this.** On SciFact-Open (500K abstracts), retrieval will become a bottleneck, so dense scientific retrieval matters for the confirmatory set even if it does not on dev.

### 7. Agent vs budget-matched baselines (dev, STANDARD, exploratory)

| Comparison | Point Δ (claim macro-F1) | 95% CI | Interpretation |
|---|---|---|---|
| Agent − single pass | +0.007 | [−0.007, +0.024] | not significant |
| Agent − budget-matched single pass | +0.009 | [−0.003, +0.025] | not significant |

- 295 of 300 agent runs stopped on budget, so the stopping policy almost never adapts.
- V2's policy was selected over a 72-point grid on 156 claims. The selected policy reaches 0.562 macro-F1 at 0.596 coverage on internal validation, a selection-biased estimate.

**Root cause.** The agent can only re-query and re-verify. While the verifier mislabels retrieved text (5a) and the ranker mis-selects rationales (2), more rounds add more chances to accept a wrong label. Agent value cannot be judged until the components are fixed.

### 8. Integrated Gradients

After the adaptive-quadrature correction (`v2/docs/EXPLAINABILITY_AUDIT.md`), IG is **numerically reliable**:
- 12 of 12 internal validation claims pass;
- the largest token-level error against a 2,048-evaluation reference is 0.65%.

**Faithfulness is untested.**
- There is no deletion or insertion test, no rationale agreement and no randomisation check.
- The all-`[MASK]` path concentrates the logit change off-manifold near α ≈ 0.6.

These attributions must not be read as the model's reasoning.

### 9. Train-probe vs validation comparability

**The reported "gap" is not a clean generalisation measure.** The train probe is 2,048 rows sampled from the *training rows*:
- **Verifier probe.** It includes the `rationale_with_context` augmentations (743 near-duplicates of gold pairs) and the easy NEI construction.
- **Ranker probe.** 41% are mined other-abstract negatives that never occur in validation.
- **Weighting.** Training uses weighted loss, but probe F1 is unweighted.

The probe therefore measures *fit to the training distribution*, which differs from the validation distribution. Part of the gap is distribution shift, not memorisation. Memorisation is also real: verifier train NLL is 0.034.

**V3 fix.** Probe on a held-out slice of training *gold* pairs built exactly like validation, and report both views.

### 10. Additional finding: metrics are not comparable to the literature

STANDARD and V2 report claim-level macro-F1, computed with their own aggregation rules. The SciFact literature reports **abstract-level** (label-only and rationale-selected) and **sentence-level** F1 with the official scorer.

STANDARD's nearest analogues (document-label F1 0.24, joint 0.24) look far below published systems, but this cannot be judged until the official metric is implemented. Strong claims about absolute quality are premature until then.

### Root-cause summary

| ID | Root cause | Affects | Evidence strength |
|---|---|---|---|
| RC1 | Verifier never trained on "claim with evidence + non-rationale text → NEI" | Pipeline vs oracle gap, NEI and polarity errors | Strong (code + numbers) |
| RC2 | No polarity-targeted supervision; few CONTRADICT examples | Polarity errors even with gold evidence | Strong |
| RC3 | Ranker trained pointwise on noisy negatives, with a train-only mined distribution and a misaligned selection metric | Degrades from epoch 1; sentence precision about 0.2 | Strong (code + curves); false-negative rate unmeasured |
| RC4 | Validation too small and too easy for selection; F1 selection ignores NLL | Over-confident checkpoints; optimistic internal numbers | Strong |
| RC5 | Cross-encoder reranker hurts document recall | Retrieval | Moderate (one split) |
| RC6 | Agent cannot help while components mislabel; stopping almost always on budget | No agent gain | Strong |
| RC7 | Ambiguous PubMed label boundary (BACKGROUND/OBJECTIVE) | PubMed ceiling | Moderate |
| RC8 | Non-standard SciFact metrics | Comparability | Strong |

---

## Phase 2: data and evaluation design (summary)

The full specification is in [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).

1. **Protocol A, claim-group-disjoint 5-fold cross-validation** on the 775-claim training pool. Groups merge reworded, negated and semantically overlapping claims; documents may repeat across folds.
2. **Protocol B, document-disjoint cross-validation.** Groups also merge claims sharing any cited or evidence document; this tests unseen-document generalisation.
3. **Protocol C, external evaluation.**
   - **Primary confirmatory:** SciFact-Open, if its provenance (expected: SciFact *test* claims, whose labels this project has never accessed) and licence are verified.
   - **Secondary, transfer only:** HealthVer and Check-COVID.
   - **PubMed:** a sealed slice of the 178K PubMed RCT training abstracts that no model has used.
4. **Dev stays exploratory,** reported only for continuity with STANDARD and V2, never for selection.
5. **The confirmatory sets are sealed** by hashed manifest *before* any V3 model selection.

## Phase 3: model improvements (hypotheses, not promises)

Each item is a hypothesis with a pre-specified test. None is assumed to help.

| ID | Intervention | Targets | Hypothesis tested |
|---|---|---|---|
| M1 | Retrieval-realistic verifier supervision: NEI pairs from non-rationale and retrieved sentences of evidence claims; label noise controlled by excluding sentences adjacent to rationales | RC1 | Pipeline claim macro-F1 rises at fixed oracle score |
| M2 | Class-aware training: class-balanced focal or cost-sensitive loss with an explicit SUPPORT↔CONTRADICT penalty; selection on macro-F1 *and* NLL | RC2, RC4 | Fewer directional errors at matched macro-F1 |
| M3 | Curated contradiction hard negatives: natural SciFact negation pairs as minimal pairs, plus rule-based negation, quantity and direction flips, with a 100-example manual audit before use | RC2 | CONTRADICT recall rises without SUPPORT loss |
| M4 | Encoder comparison: SciBERT vs PubMedBERT (BiomedBERT, abstract) vs DeBERTa-v3-base, same recipe | All | Domain vocabulary vs architecture effect |
| M5 | Ranker as within-abstract ranking with pairwise or listwise loss; unmarked sentences treated as unlabelled (excluded or low-weight positive-unlabelled); selection on rationale recall@3 | RC3 | Better sentence F1 and pipeline label |
| M6 | Abstract-level joint verifier: whole abstract within 512 tokens, joint rationale tagging + label (MultiVerS-style, base size) | RC1, RC3 | Removes compounding of pipeline errors |
| M7 | Evidence-aware contrastive auxiliary loss (claim-rationale vs claim-non-rationale) | RC1 | Only if M1 and M6 plateau |
| M8 | Scientific dense retrieval (SPECTER2, MedCPT or BiomedBERT-based) + hybrid; reranker kept only if it beats hybrid in cross-validation | RC5; open corpus | Recall@5 on CV and SciFact-Open |
| M9 | Agent stopping: learned stop on calibrated uncertainty vs fixed budget, compared with budget-matched controls | RC6 | Agent beats budget-matched single pass (pre-registered) |
| M10 | Calibration and abstention: temperature or vector scaling fitted inside folds; risk-coverage and AURC | RC4 | Lower ECE and AURC at equal accuracy |
| M11 | PubMed: whole-abstract sequential classifier vs neighbour context; PubMedBERT | RC7 | Small gain expected; low priority |
| M12 | IG faithfulness: ERASER comprehensiveness and sufficiency, deletion/insertion AUC, agreement with human rationales, model-randomisation sanity check | Explainability | Whether IG is faithful at all |

## Phase 4: experimental design (summary)

The full matrix is in [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md).

- **Seeds.** 5 for every SciFact configuration, which is cheap. 3 for PubMed, which is expensive.
- **Cross-validation.** 5-fold Protocol A is the primary selection protocol. Protocol B is the generalisation check, reported for every finalist.
- **Hyperparameters.** Small fixed grids, tuned inside the training folds only.
- **Statistics.**
  - Grouped paired bootstrap over claim groups (10,000 draws).
  - 95% CIs; seed mean ± SD.
  - Holm correction across the pre-registered secondary comparisons.
  - Pre-registered minimum meaningful effect: +0.02 claim macro-F1 or official abstract-label F1.
- **Ablations.** Remove each of M1, M2, M3 and M5 from the best system.
- **Error analysis.** Per-class confusion, directional-error rate, error taxonomy on 100 sampled errors.
- **Measurements.** Runtime and peak VRAM for every run.

## Phase 5: computational feasibility (summary)

The full budget is in [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md).

- **Core programme:** about 51 GPU-hours on the RTX 3070 Ti Laptop (8 GB); about 59 with every optional experiment (3 seeds initially, 5 for shortlisted finals; agent optimisation frozen).
- **What dominates:** SciFact experiments cost minutes per run. PubMed costs about 20 minutes per epoch at 12K abstracts.
- **Capacity limits:**
  - DeBERTa-v3-base fits with batch 8 and accumulation.
  - Large models do not fit for fine-tuning.
- **Open corpus:** SciFact-Open's 500K-abstract index costs about 1–2 GPU-hours to build once and 1–3 GB of disk.

## Phase 6: documentation

This plan, the protocol, the matrix, the budget, the limitations and the decision log.

---

## Exact implementation roadmap (R0–R5 implemented; status column added)

| Step | Work | Output | Gate | Status (2026-12-18) |
|---|---|---|---|---|
| R0 | Operator: verify licences; download SciFact-Open, PubMedBERT and DeBERTa-v3-base into project-local caches; record SHA-256 | `v3/assets.json` | Licences compatible with non-commercial academic use | Code done (`run.py assets`, `protocol/licences.json`); SciBERT and MiniLM hashes verified; downloads and licence reading await the operator |
| R1 | Build claim groups (lexical + negation-normalised + embedding similarity, with a manual audit of 50 borderline pairs) and Protocol A/B folds | `v3/protocol/folds_*.json` with hashes | Audit agreement recorded | Groups, component audit and balanced folds built at conservative τ = 0.65; 50-pair audit frozen; **folds not final until human verdicts** |
| R2 | Seal confirmatory sets (SciFact-Open, PubMed sealed slice) by hash, before any V3 model is selected | `v3/protocol/sealed.json` | Seal committed to git | Internal reserve (117) and PubMed slice (5,000) sealed; SciFact-Open awaits download |
| R3 | Implement the official SciFact scorer; re-score STANDARD on dev (exploratory) for comparability | `v3/eval/` + tests | Matches the official script on its examples | Original and SciFact-Open scorers implemented separately and pass hand-computed checks; official-script cross-check pending; dev re-scoring deferred (D-026) |
| R4 | Separate train-probe and validation construction; per-fold calibration; experiment runner with runtime/VRAM logging and per-run fingerprints (V2 style) | `v3/src/papersentry_v3/` | Unit tests; dry run on CPU | Implemented; 5-fold CPU dry run passes |
| R5 | Manual audits: 100 unmarked-sentence negatives (RC3); 100 synthetic contradictions (M3) | `v3/audits/*.md` | Recorded false-negative rate | Sheets frozen (grouping 50, hard negatives 150, contradictions 100); human verdicts pending |
| R6 | Tier 1 experiments (E1–E8, EXPERIMENT_MATRIX) | CV results + bootstrap | Pre-registered comparisons | Trainer, evaluation and statistics for E1–E5 implemented, independently reviewed and smoke-tested on the GPU (D-029–D-036); **no experiment run**: blocked by the human grouping audit (see `docs/E1_FINAL_TRAINING_READINESS.md`) |
| R7 | Tier 2 (encoders, joint model, retrieval) conditional on Tier 1 | CV results | Each conditional on evidence | Not started |
| R8 | Freeze the final configuration in a dated decision-log entry, then one confirmatory evaluation | `v3/confirmatory_results.json` | Single access, sealed marker | Not started |
| R9 | Report: confirmatory primary, CV secondary, dev exploratory; limitations; IG faithfulness | `v3/REPORT.md` | Independent audit before publication | Not started |

## Estimated completion time

Ranges are for one engineer with overnight GPU runs.

| Block | Engineering | GPU wall clock | Calendar |
|---|---|---|---|
| R0–R5 protocol, scorer, runner, audits | 6–9 days | under 2 h | 1.5–2 weeks |
| R6 Tier 1 | 2–3 days | about 18 h | 1 week |
| R7 Tier 2 + PubMed | 3–5 days | about 27–35 h | 1.5–2 weeks |
| R8–R9 confirmatory + report + audit | 3–4 days | 2–4 h | 1 week |
| **Total** | **14–21 days** | **about 51 h core, 59 h all** | **about 5–7 weeks** |

**Risks that extend the timeline:**
- SciFact-Open licence or provenance problems, which force a fallback confirmatory design (EVALUATION_PROTOCOL §5);
- manual audit time;
- Windows tooling friction.

## Expected scientific contribution (honest scope)

No accuracy improvement is promised. The defensible contributions, in order of confidence:

1. **A leakage-controlled evaluation of a scientific claim-verification pipeline.** Claim-group- and document-disjoint CV, plus an untouched confirmatory set and the official metrics.
2. **A measured decomposition of where pipeline accuracy is lost:** retrieval → selection → verification → aggregation, using oracle substitution at each stage.
3. **Controlled tests of specific fixes** (RC1–RC3) with multi-seed paired statistics. Null results will be reported as null.
4. **A negative or positive result on agentic retrieval** against budget-matched controls.
5. **Numerically verified IG with a faithfulness evaluation,** which most applied work omits.

## GO / NO-GO

- **GO** for R0–R5: protocol, sealing, scorer, runner and audits. These are cheap, reduce risk, and are required before any trustworthy experiment.
- **NO-GO** for any model training until all three hold:
  - the folds and confirmatory seals are committed;
  - the official scorer passes its tests;
  - licences are verified.
- **Note on the submission:** the existing deadline is 18 December 2026, 22:00 Cairo. V3 cannot produce results before then. STANDARD, with V2 as documented exploratory follow-up, remains a valid submission. Whether to submit now and continue V3 as research, or delay, is your decision.
