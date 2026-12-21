# PaperSentry V3: decision log

**Format:** ID, date, decision, reason, alternatives considered, and status. Entries are append-only. A reversed decision gets a new entry that references the old one; old entries are never edited except to change their status.

**Statuses:**
- **Adopted:** in force.
- **Proposed:** waiting for operator or supervisor approval.
- **Pending:** waiting for evidence.
- **Superseded.**

---

### D-001 · 2026-12-18 · Switch from deadline mode to research-quality mode
- **Decision:** start an isolated V3 under `v3/`. STANDARD and V2 stay frozen and preserved.
- **Reason:** the user prioritises defensible results over the 18 December deadline.
- **Alternative:** keep improving V2 in place. Rejected because V2's run binding and selection history would mix protocols.
- **Status:** adopted (user instruction).

### D-002 · 2026-12-18 · Official SciFact dev is permanently exploratory
- **Reason:** STANDARD already evaluated it, and V2's design was informed by STANDARD's dev results.
- **Alternative:** use dev for selection. Rejected: it would inflate the final estimate.
- **Status:** adopted.

### D-003 · 2026-12-18 · Primary selection protocol is claim-group-disjoint 5-fold CV on the 775-claim training pool; document-disjoint CV is a mandatory check, never used for selection
- **Reason:** the 156-claim internal validation set is too small and too easy for selection (RC4). CV uses all training claims for both training and estimation.
- **Alternatives:**
  - keep the single validation split: rejected (noise);
  - select on Protocol B: rejected, because it is less representative of the familiar-literature use case and would make B no longer an independent check.
- **Status:** adopted.

### D-004 · 2026-12-18 · Confirmatory evaluation is sealed before any V3 model selection, and accessed once
- **Reason:** without an untouched set, no V3 improvement claim is defensible.
- **Primary candidate:** SciFact-Open (test-split claims, labels never accessed here). **Fallback:** a 15% group-disjoint internal held-out set sealed now.
- **Status:** proposed. Needs operator licence and provenance verification (R0).

### D-005 · 2026-12-18 · Retrieval may use the whole corpus; supervision uses only training-fold labels
- **Reason:** this keeps retrieval realistic without leaking held-out labels through hard-negative filters. It fixes V2's global "other-claim documents" filter (RC3 note).
- **Status:** adopted.

### D-006 · 2026-12-18 · Implement the official SciFact metrics before any model work
- **Reason:** current claim-level metrics are not comparable to the literature (RC8).
- **Status:** adopted.

### D-007 · 2026-12-18 · Prioritise verifier supervision (RC1), polarity (RC2) and ranking objective (RC3) over encoder swaps
- **Reason:** the evidence points to supervision and objective mismatch, not representation capacity:
  - the oracle-to-pipeline gap is 0.71 to 0.50;
  - polarity errors persist with gold evidence;
  - the ranker degrades from epoch 1.

  Encoder swaps (PubMedBERT, DeBERTa) remain in Tier 2 because they are cheap, but they are not presumed to help.
- **Status:** adopted, pending Tier 0 confirmation (E0.2 oracle substitution).

### D-008 · 2026-12-18 · Agent work is deferred until the components are fixed
- **Reason:** the agent is not significantly better than budget-matched single pass (Δ +0.009, CI [−0.003, 0.025]), and 295 of 300 runs stop on budget. More rounds cannot help while components mislabel retrieved text.
- **Status:** adopted.

### D-009 · 2026-12-18 · PubMed work is low priority
- **Reason:**
  - accuracy is 0.918 and macro-F1 0.871 on internal validation;
  - 46% of the errors are BACKGROUND/OBJECTIVE ambiguity;
  - each run costs about 20 minutes per epoch.

  Expected gain per GPU hour is the lowest in the plan.
- **Status:** adopted.

### D-010 · 2026-12-18 · Seeds: 5 for SciFact, 3 for PubMed; minimum meaningful effect +0.02 with a CI excluding 0; at most 3 pre-registered primary comparisons, Holm for the rest
- **Reason:** SciFact runs take minutes, so 5 seeds are affordable. PubMed takes hours. The +0.02 threshold reflects the detectable effect size at about 280 claims.
- **Status:** adopted. The comparisons themselves are recorded in D-0xx before E2 runs.

### D-011 · 2026-12-18 · Integrated Gradients is reported as numerically verified only, until the faithfulness evaluation (E0.5) reports
- **Status:** adopted.

### D-012 · 2026-12-18 · Unverified licences mean exclusion, not assumption
- **Affects:** COVID-Fact, Climate-FEVER and CSAbstruct, until checked. HealthVer is used only if the original repository licence is confirmed.
- **Status:** adopted.

### D-013 · 2026-12-18 · No training until R0–R3 gates pass
- **Gates:**
  - licences verified;
  - groups and folds built and committed;
  - confirmatory set sealed;
  - official scorer tested.
- **Status:** adopted.

### D-014 · 2026-12-18 · Submission timing
- **Context:** the existing STANDARD submission (with V2 as documented exploratory follow-up) is valid for the 18 December 2026, 22:00 Cairo deadline. V3 cannot produce results before it.
- **Decision:** whether to submit now and continue V3, or to delay, is the user's.
- **Status:** proposed. Awaiting user decision.

---

## Implementation stage (R0–R5)

### D-015 · 2026-12-18 · User approval: proceed with R0–R5 only
- **Decision:** the user reviewed the Phase 1 audit and approved R0–R5 (protocol, sealing, scorers, runner, audits). No training, no changes to STANDARD or V2, no access to hidden final labels; all files under `v3/`.
- **Effect on D-014:** the user accepts delaying in favour of research quality.
- **Status:** adopted.

### D-016 · 2026-12-18 · The old cross-encoder document reranker is an ablation, not a default
- **Reason:** Phase 1 (RC5) measured recall@5 falling from 0.909 to 0.862 when it was applied on dev. Assuming it helps is unsupported.
- **Decision:** the default V3 pipeline is hybrid retrieval without the reranker. The reranker appears only as an ablation arm (E0.3, E8).
- **Status:** adopted.

### D-017 · 2026-12-18 · Embedding grouping threshold τ = 0.65 (conservative), with a pre-registered audit rule
- **Measurements (775 T1 claims):**

  | τ | Protocol A groups | Protocol B groups | Largest group |
  |---|---|---|---|
  | 0.9 | 629 | 470 | 8 |
  | 0.65 | 501 | 451 | 8 (1.0%) |
  | 0.6 | 462 | 430 | 12 |

  No giant component at any of these.
- **Reason:** lower τ only merges groups, which is always leakage-safe. τ = 0.65 merges well past the near-duplicate range (≥ 0.85) without destroying balance.
- **Rule** (`run.py confirm-grouping`): a 50-pair audit is frozen in 5 cosine bins. If ≥ 3 decided pairs in a below-threshold bin ([0.55, 0.60) or [0.60, 0.65)) are judged overlapping, τ is lowered to that bin's lower edge and groups and folds are rebuilt. Folds become `final` only through this rule.
- **Implementation detail:** the negation rule also removes do-support ("does/do/did"), so "X does not reduce Y" matches "X reduces Y". This added 2 negation edges (21 → 23).
- **Status:** adopted. Confirmation pending human verdicts.

### D-018 · 2026-12-18 · Agent optimisation frozen
- **Reason:** RC6. The agent gained +0.009 (CI [−0.003, 0.025]) and 295/300 runs stopped on budget. Optimising it before the core pipeline improves wastes compute.
- **Decision:** E14 is frozen, and `gates.py` reports it as FROZEN. The agent may run only as a fixed-policy reference. Unfreezing requires a logged decision after the primary comparison E6 − B0 reports.
- **Status:** adopted.

### D-019 · 2026-12-18 · Seeds: 3 for initial experiments, 5 for shortlisted finals; all comparisons paired
- **Supersedes:** the seed part of D-010. The effect threshold, primary-comparison limit and Holm correction in D-010 are unchanged.
- **Seeds:** 231000814–231000816 initially; 231000817–231000818 added for shortlisted configurations and the reference they are compared to.
- **Comparisons:** paired over identical folds, claims and seeds, using a grouped paired bootstrap.
- **Status:** adopted.

### D-020 · 2026-12-18 · Internal reserve sealed now as the fallback confirmatory set; release rule
- **Decision:** 117 claims (15% of claims, drawn as whole Protocol-B groups at τ = 0.65; seed 231000814) are sealed as `scifact-internal-reserve` before any V3 experiment.
- **Release:** if SciFact-Open is sealed and its licence verified **before the first V3 training run**, the reserve may be released into the pool by a logged entry and folds rebuilt. Once any V3 training has run, it stays sealed.
- **If the grouping audit lowers τ:** pool claims merged with reserve claims are excluded from the pool. The seal is never edited.
- **Status:** adopted.

### D-021 · 2026-12-18 · Per-experiment training gates
- **Refines:** D-013. Implemented in `gates.py` (`run.py gates`).
- **Core gates (E1–E3):**
  - final, balanced, intact Protocol A and B folds;
  - completed grouping audit;
  - a sealed confirmatory set;
  - passing scorer self-check;
  - SciFact, SciBERT and MiniLM licences recorded as usable;
  - SciBERT asset hash verified.
- **Additional gates:**
  - E4: contradiction audit;
  - E5: hard-negative audit;
  - E9/E10: asset and licence;
  - P1: PubMed seal and licence;
  - C1: SciFact-Open sealed and licensed.
- **Status:** adopted.

### D-022 · 2026-12-18 · SciFact-Open: provenance, scope and a separate label-only scorer
- **Facts:**
  - SciFact-Open's 279 claims come from the original SciFact **test** split. Their labels have never been accessed by this project, so the set is untouched.
  - Its evidence was annotated by **pooling** retrievals from several systems over about 500K abstracts, so coverage is incomplete.
- **Decision:**
  - It tests **open-domain generalisation**, not **independent-claim generalisation**, because the claims share SciFact's construction process. The latter is assessed only with external transfer sets.
  - It is scored by `scifact_open.py`: abstract-level label-only, unjudged predictions counted as wrong, judged-only precision as sensitivity. This is kept separate from the original SciFact scorer, and the two are never combined.
  - Licence unverified, so blocked until R0.
- **Status:** adopted.

### D-023 · 2026-12-18 · HealthVer licence discrepancy: conservative rules
- **Facts:** the upstream repository states CC BY 4.0. The Hugging Face mirror's metadata says CC BY-NC 2.0.
- **Decision** (refines D-012): until upstream clarifies in writing, apply the more restrictive terms:
  - non-commercial;
  - evaluation only, no training;
  - no redistribution of data or derived per-example outputs (only aggregate metrics are published);
  - attribution;
  - files kept in git-ignored `v3/data/external/`.

  Recorded in `protocol/licences.json` with status `discrepancy`.
- **Status:** adopted.

### D-024 · 2026-12-18 · Unmarked sentences are unlabelled; hard-negative audit gates E5
- **Decision:** sentences that are not rationales, in abstracts that contain evidence, get status `unlabeled`, not negative. Only `rationale` and `judged_non_rationale` (cited abstracts with no evidence) supervise the ranker by default. V2's behaviour (`v2_reference`) is kept only for the B0 reference.
- **Audit:** 150 frozen items (100 unmarked cited, 50 mined) estimate the relevant-"negative" rate with Wilson CIs.
- **Status:** adopted. Audit pending human verdicts.

### D-025 · 2026-12-18 · Generated contradictions require manual verification
- **Decision:** rule-based contradictions (negate-auxiliary, antonym) are candidates only. 100 are frozen for audit (53 and 47). `audits.usable_contradictions()` returns nothing until every item has a verdict, and then only items judged usable. E4 is gated on this.
- **Status:** adopted.

### D-026 · 2026-12-18 · E0.1 (re-scoring STANDARD on SciFact dev) deferred
- **Reason:** dev labels are final-evaluation labels under the current restriction. Re-scoring requires a logged `EXPLORATORY_ACCESS: scifact_dev` decision by the user, and the official-script cross-check (R0).
- **Status:** deferred.

### D-027 · 2026-12-18 · PubMed sealed slice
- **Decision:** 5,000 PMIDs drawn (seed 231000814) from the PubMed RCT training file after excluding:
  - the 12,000 abstracts STANDARD and V2 used;
  - 13,784 abstracts sharing an exact normalised sentence with a used abstract or with PubMed dev/test.

  The pool after filtering was 164,870. Sealed as `pubmed-sealed-slice` (IDs only).
- **Status:** adopted.

### D-028 · 2026-12-18 · Fixes from the independent R0–R5 audit
- **Context:** an independent read-only audit confirmed:
  - all user requirements are met;
  - fold, reserve and seal integrity reproduces bit for bit;
  - no claim text, sentences, credentials or weights are in the committable files.

  It found no correctness bug in the scorers, union-find or fold algorithm, but reported guard weaknesses.
- **Fixed:**
  1. `training_pool()` now fails closed if the reserve seal is missing. Previously it silently returned all 775 claims.
  2. Audit sheets never show reserve claims; the grouping audit sample was regenerated from pool claims only. Only `access.py` and `protocol.py` may call `t1_all()` (tested).
  3. Committed audit manifests no longer carry claim, document or sentence IDs, which implied training labels (all-SUPPORT contradiction sources; evidence pairs). The IDs live in the private sheets, and the manifest keeps a digest that detects swaps. Per-component label counts were removed from `component_audit.json`.
  4. Approval lines inside fenced code blocks or HTML comments no longer count.
  5. HealthVer and Check-COVID are evaluation-only in code (`assets.training_allowed` is False). FINAL-1's transfer step has gate C2.
  6. Fold files record whether the reserve was drawn from the current groups.
- **Accepted:** `seal_pubmed` reads PubMed dev/test sentence text (not labels) solely to exclude overlapping abstracts (D-027). The exclusion of the PubMed sealed slice from training loaders will be enforced when the PubMed loader is written (P1).
- **Status:** adopted. All three audit samples were regenerated before any verdict was entered, so no frozen sample was replaced after use.

---

## R6: grouping workflow and E1-E5 trainer (2026-12-18)

### D-029 · 2026-12-18 · Grouping threshold and the human review workflow
- **Context:** an AI-proposed review of the 50 grouping pairs exists (private, git-ignored: `audits/private/grouping.ai_proposed.csv`). It is not a human annotation.
- **Project lead's decisions:**
  - τ stays at 0.65;
  - item 10 is treated as UNSURE, not YES, so under the proposal bin 0.60–0.65 has 2 YES and the D-017 rule does not lower τ;
  - AI verdicts never go into `human_overlapping`.
- **Binding rule unchanged:** the official outcome comes only from a human reviewer through D-017 (`confirm-grouping`). If the human finds ≥ 3 overlapping pairs in a below-threshold bin, the rule lowers τ, and that overrides 0.65. Leakage protection is never weakened to avoid this.
- **UNSURE:** completes an item but never counts towards lowering τ (`protocol.confirm_grouping` counts only `yes`).
- **Workflow (`review.py`):**
  1. `review-sheet` writes an offline HTML page that is **blind**: no similarity scores, strata or AI suggestions, so the reviewer is not anchored.
  2. `review-import` validates the reviewer's CSV, writes only the verdict and notes columns (identifiers re-verified against the frozen digest), refuses AI-proposal files, and records provenance in `protocol/audits/grouping_provenance.json`.
  3. `review-agreement` then reports human–AI agreement (Cohen's κ) for transparency.
- **Preservation:** the AI proposal file is kept unchanged, including its original "yes (medium)" for item 10; the lead's override is recorded here.
- **Status:** adopted. Human verdicts pending.

### D-030 · 2026-12-18 · Defect fixed: B0 ranker supervision did not reproduce V2
- **Found while implementing R6:** `supervision.ranker_rows(policy="v2_reference")` used every judged sentence at weight 1.0. V2 instead:
  - samples 4 negatives at weight 0.45 per evidence abstract (unmarked sentences), and per cited abstract of claims without evidence;
  - uses no negatives from cited non-evidence abstracts of claims that have evidence elsewhere.
- **Fixed** to mirror `papersentry_v2.inputs.scifact_supervision`, with a regression test comparing per-claim label and weight counts against V2's own function.
- **Impact:** the `exclude_unlabeled` policy (V3 default) is unchanged. The frozen hard-negative audit sample is unaffected (it is built from sentence statuses, not ranker rows).
- **Status:** adopted.

### D-031 · 2026-12-18 · Trainer design
- **Hyperparameters** (`experiments.BASE`, identical to V2 followup-01 so that B0 reproduces V2):
  - max 100 epochs (a ceiling only), patience 5, min_delta 0.001;
  - AdamW, weight decay 0.02 on weight matrices only (biases and LayerNorm excluded; within the usual 0.01–0.1 BERT range; V2-validated);
  - dropout 0.2, gradient clipping at norm 1.0;
  - linear warmup over 0.5 epoch, then cosine decay to 10% over 12 epochs, held at 10% afterwards;
  - batch 12 × accumulation 2, maximum length 192.
- **Class imbalance:** V2's sqrt-inverse effective-frequency weights (clipped 0.65–1.65) for B0. E3 uses inverse effective frequency (clipped 0.5–3.0).
- **Monitoring:** every epoch logs:
  - weighted training loss;
  - validation NLL and macro-F1 (plus ranker recall@3);
  - a training probe built like validation, and the train–validation gaps;
  - learning rate, throughput and peak VRAM;
  - GPU utilisation, temperature and power (`nvidia-smi` sampling).

  The report flags whether the selected epoch comes after the validation-NLL minimum, and the overfitting onset.
- **Early stopping:** on the pre-registered selection metric. The restored checkpoint is the true best epoch; patience counts epochs without an improvement of at least min_delta.
- **Resume:** atomic, SHA-256-verified checkpoints of each completed epoch (model, optimiser, scheduler, monitor, history). Epoch-level seeding keeps the data order identical after a resume. A signature over configuration, data identity, seed and precision refuses to resume a changed run (all tested).
- **Determinism and data:** CUBLAS workspace is configured and deterministic algorithms are requested (`warn_only`: PyTorch's memory-efficient attention backward is not deterministic, KNOWN_LIMITATIONS #15). Data construction is seeded per fold (config seed + fold), so seeds differ only in training stochasticity.
- **Mixed precision:** the first bf16 check failed: 7.7% mean relative loss deviation against a 5% tolerance, with a 3.4% difference before any update. The cause was dropout masks drawn differently by the bf16 and fp32 attention kernels, not numerics. The check was corrected to run the 10-step trajectory with dropout off, and it now also reports an fp32-vs-fp32 repeat.
  - Corrected result: logit max |Δ| 0.0049, argmax agreement 1.0, loss deviation 0.03% (repeat 0.0%).
  - bf16 is used only while this record matches the GPU, torch version and SciBERT revision; otherwise fp32. Regression test added.
- **Storage:** after a component finishes, its best weights (model state only, about 420 MB, SHA-256 recorded) are kept for reuse and inspection. The resumable checkpoints (with optimiser state) are deleted.
- **Status:** adopted.

### D-032 · 2026-12-18 · Pipeline evaluation and component reuse (pre-registered before any result)
- **Pipeline** (identical for all experiments; `experiments.PIPELINE`, `evaluate.pipeline`):
  - frozen hybrid retrieval returns the top 3 abstracts;
  - the ranker scores every sentence;
  - predicted rationale = top-3 sentences with probability ≥ 0.5, or the single best sentence if none passes;
  - the verifier reads that rationale (V2 span format) and NEI predictions are dropped;
  - scored with the original SciFact scorer on held-out claims.
- **Conditions:**
  - `hybrid` (primary);
  - `hybrid_reranked`: the top-20 pool reordered by the best ranker sentence (the old reranker, ablation only, D-016);
  - `oracle_documents`: the claim's cited abstracts (decomposition).
- **Temperature:** fitted on the inner slice only.
- **Reuse:** E2–E4 change only the verifier and reuse E1's ranker for the same fold and seed; E5 changes only the ranker and reuses E1's verifier. The runner refuses reuse unless the component configuration digests are identical and the source unit exists. This keeps comparisons paired and halves compute.
- **Status:** adopted.

### D-033 · 2026-12-18 · Statistics: out-of-fold pooling, paired grouped bootstrap, primary comparisons and the E6 rule
- **Clarifies EVALUATION_PROTOCOL §11, before any result exists:** "seed-averaged probabilities" cannot apply to the pipeline, because sentence selection differs per seed.
- **Instead:**
  - per seed, the held-out predictions of all 5 folds (each pool claim exactly once) are pooled;
  - the point estimate is the mean ± SD over seeds;
  - the paired bootstrap resamples Protocol A claim groups (10,000 draws, seed 231000814). In each draw it recomputes the metric from summed counts per seed (F1 never averaged per claim), averages over seeds, and takes the difference between experiments on the same resampled claims.
- **Verdicts:**
  - improvement: the CI excludes 0 and the gain is ≥ 0.02;
  - "reliable but below 0.02": the CI excludes 0 with a smaller gain;
  - worse;
  - no reliable difference.
- **Pre-registered primary comparisons** (supersedes "recorded before E2 runs" in D-010):
  1. E6 − B0, `pipeline:hybrid:abstract_label_only`, 5 seeds;
  2. E3 − B0, `directional_error_rate`, 3 seeds;
  3. E5 − B0, `ranker_recall_at_3`, 3 seeds.

  Everything else is secondary (Holm-corrected) or descriptive.
- **E6 composition rule:**
  - A component from E2–E5 enters E6 only if its own primary-metric comparison with B0 has a 95% CI excluding 0 in the favourable direction:
    - E2: `pipeline:hybrid:abstract_label_only`;
    - E3: `directional_error_rate`;
    - E4: `directional_error_rate`, only if its audit is complete;
    - E5: `ranker_recall_at_3`.
  - If none qualifies, E6 is not run, and the null result is reported as the Tier 1 outcome.
- **Status:** adopted.

### D-034 · 2026-12-18 · E5 is pointwise; pairwise/listwise ranking deferred (E5b)
- **Reason:** under `exclude_unlabeled`, evidence abstracts contain no judged negative sentences: unmarked sentences are unlabelled (D-024). Within-abstract pairs would therefore require treating unlabelled sentences as negatives, which is the very practice E5 tests.
- **E5 =** unlabelled sentences excluded + selection on inner rationale recall@3, with a pointwise loss.
- **E5b** (pairwise against judged negatives from the same claim's non-evidence cited abstracts) is deferred until the hard-negative audit reports the rate of relevant unmarked sentences.
- **Status:** adopted.

### D-035 · 2026-12-18 · E2 definition and a property of its training distribution
- **E2 (RC1)** adds NEI pairs for every fit claim, all with BM25 top-3 sentences:
  - judged pairs: cited abstracts without evidence for claims with evidence (weight 0.65, the same as V2's judged NEI);
  - 2 unjudged pairs per claim: top hybrid-retrieved abstracts not linked to the claim and not near-duplicates of its linked abstracts (weight 0.35, because they may hide unannotated evidence).
- **Observed in the code-path smoke test (not a result):** in fold 0, judged pairs are rare (12) and retrieved pairs number 894, so NEI becomes the majority verifier class (173 → 1,079 of 2,118 pairs). The sqrt class weights partially compensate. Any E2 effect must be read with this in mind.
- **Status:** adopted.

### D-036 · 2026-12-18 · Independent review of the R6 trainer: findings and fixes (before any experiment)
An independent read-only review of the trainer, data paths, statistics, gating and review workflow found the defects below. Each fix has a regression test (`tests/test_training_data.py`, `tests/test_review.py`, `tests/test_trainer.py`).

| ID | Severity | Defect | Fix |
|---|---|---|---|
| A1 | High | Epoch seeds were `seed + epoch + 1`, so consecutive pre-registered seeds replayed each other's shuffles shifted by one epoch, understating seed variance. Data seeds `config seed + fold` had the same flaw across folds. | Seeds derived by `paths.derived_seed` (SeedSequence over hashed parts) for epochs and per-fold data. |
| A2 | Medium | Finished units were skipped on configuration digest only. Reused components were checked on configuration only, not data, precision or folds. `stats` did not check fold identities. After a fold rebuild, stale results or components could be silently reused. | Unit key = configuration + fold identity + precision + index + smoke settings; a mismatching result raises an error instead of being returned or overwritten. Reuse recomputes the component signature on the current data and refuses a mismatch. `stats` refuses smoke results, other configurations, mixed fold identities and differing shared-component signatures. |
| A3 | Medium | The gate test called real `train()` and would start real GPU training once the gates pass. | Test stubs gates and the unit runner. |
| A4 | Medium | E2's retrieved NEI could use the gold abstract of a paraphrase or negation in the same Protocol A group (9 pairs in fold 0). | Abstracts linked to any claim of the same group are excluded and counted (`group_linked_skipped`). |
| A6 | Low | `torch.cuda.is_available()` is True with no visible device. | `precision.cuda_usable()` also requires `device_count() > 0`; applied in `runs` and `runner`. |
| A7 | Low | Folds became `final` from a free-text `--status` starting with "confirmed". | `final` only from a `confirmation` record written by `confirm-grouping`, which now also requires the `review-import` provenance for the current sheet hash. |
| A8 | Low | Reproducibility metadata was incomplete; `experiment.json` was overwritten outside the lock. | Per-unit `unit.json` (configuration, unit key, data seed, fold identity, index signature, preparation hash, environment, git commit, source-tree digest, package versions, environment variables). Invocations are appended to `invocations.jsonl` under the lock. |
| A10 | Low | The review page escaped only `</`; the import wrote the official sheet before verifying it. | All `<` and `>` in embedded data are escaped; the import verifies a staged copy, then replaces the sheet atomically. |
| (own) | Medium | The frozen grouping sheet lists items by similarity (Spearman ρ = 0.96 between item number and cosine). The review page showed that order and the item numbers, revealing strata. | The page shows items in a fixed shuffled order as "Pair k of N". |

Documented rather than changed: A5 (the hard-negative page reveals the stratum through a frozen field, KNOWN_LIMITATIONS #30), A9 (smoke reuse across epoch caps, docstring corrected), A11 (B0 draws are distributionally identical to V2, #29).

**Statistics amendments, made before any result exists:**
- (a) The paired bootstrap also resamples training seeds, paired across the two experiments, so the CI reflects seed variance as well as claim sampling.
- (b) `contradict_recall` (held-out gold CONTRADICT pairs predicted CONTRADICT) is added, so E4's matrix metric is computable.

No evaluation definition was changed after seeing results: none exist.

**Verification after the fixes:**
- 66 V3 tests pass (also with the GPU hidden).
- Smoke runs of E1, E2 (reusing E1's ranker under the new identity check) and E5 (reusing E1's verifier) completed on the GPU.
- **Status:** adopted.
### D-037 · 2026-12-18 · Authorised AI-only grouping adjudication

AI_GROUPING_AUTHORIZATION: scifact-grouping-d037

- The project lead authorised two AI passes on the frozen grouping sample, fixed the primary embedding threshold at 0.65, and fixed item 10 as UNSURE. This amendment applies to the V3 grouping audit alone, before real E1 training.
- Codex locked a first pass based on the pair texts before viewing Claude's archived decisions. YES covers the same proposition or a genuine polarity reversal. NO covers distinct propositions. Disagreements and unresolved pairs are UNSURE. The private reconciliation records both AI sources, confidence, rationale, UTC time, and SHA-256 provenance.
- Apply YES and UNSURE as explicit must-link edges in both protocols. Keep the original lexical, negation, and embedding edges, plus shared-document edges in Protocol B. AI votes cannot reduce the threshold. The human import and D-017 route remain available as a distinct workflow.
- Bind the adjudication to fold fingerprints and check both folds before publication. Keep the sealed reserve intact. Any pool claims connected to a reserve component remain excluded. Treat results for previous fold fingerprints as stale without removing stored files.
- Record this as AI-assisted leakage protection. It supplies neither human annotation nor independent human validation. The hard-negative and contradiction audits retain their original requirements.

### D-038 · 2026-12-19 · Pre-result hypothesis: joint full-abstract verification

- Before any E2 unit completed evaluation and before E3 started, record the architecture hypotheses in `docs/ARCHITECTURE_SELECTION_AUDIT_2026-12-19.md`. At the 01:34 Cairo status check, E2 fold 0 / seed 231000814 was resumable at epoch 2 and unevaluated; E3 had no units. E2 training had already started. This entry does not claim to predate E2 training.
- H1–H6 in the proposal are frozen before E2/E3 outcome metrics are reviewed. Changing them after results requires a dated, explicitly exploratory amendment.
- The proposal recommends a single shared encoder with full claim/title/abstract inputs, masked sentence evidence supervision, and an evidence-conditioned SUPPORT/CONTRADICT/NEI head. Keep hybrid retrieval frozen and train/infer with the same full-abstract representation.
- Compare SciBERT, BiomedBERT, and DeBERTa-v3-base only on the five internal fit/inner-validation partitions. The selected checkpoint, calibration, confidence threshold, and any architecture decision must use inner data only. E1 outer-fold results are development evidence and are prohibited for tuning; sealed and official evaluation data remain inaccessible.
- Keep registered E2/E3 and all their fingerprints and artifacts unchanged. The proposal is not code or authorization to train. Any future model requires independent Claude Code review, a new experiment ID and directory, a separate approved implementation, and the stated 11.5-GPU-hour ceiling.
- **Status:** preregistered proposal, awaiting independent review; no implementation or training authorized by this entry.

### D-039 · 2026-12-19 · FINAL_JRV pre-registration (new experiment ID; V3 E1–E5 unchanged)

- New experiment **FINAL_JRV** (joint retrieval-aligned verifier), implemented in `v3/src/final_jrv/` under the project lead's FINAL_JRV instruction (2026-12-19). It is distinct from V3 E4 and from the D-038 proposal. STANDARD, V2, V3 E1–E5 files, fingerprints, checkpoints and protocols are unchanged.
- Fixed before any FINAL_JRV training (`v3/configs/final_jrv.yaml`):
  - seed 231000814 only; Protocol A folds;
  - candidates C1 (λ 5, 4 negatives) and C2 (λ 5, 8 negatives); C0 (λ 0) is an ablation that is never eligible;
  - gates G1 and G2 and the Tier 1/2/3 fallback ladder, as written in `docs/final/ARCHITECTURE.md`;
  - paired bootstrap over Protocol A groups, 2,000 resamples.
- Mined negatives are unjudged weak supervision, kept separate from annotated NEI pairs. They follow the E2 exclusion rules (linked, group-linked and near-duplicate abstracts) and get label smoothing 0.1 and rationale weight 0.5. The retriever is the label-free frozen hybrid.
- Selection, early stopping, temperature and thresholds use inner validation only. Outer folds are development evidence. The internal reserve is opened once, after a committed freeze manifest, through `seal.unseal`; no reopen mechanism exists. The PubMed sealed slice stays sealed.
- **Status:** pre-registered; no FINAL_JRV results existed when this entry was written (E1 reference inference only).

### D-041 · 2026-12-19 · FINAL_JRV window-level supervision (before any FINAL_JRV outer-fold or reserve result)

- Keep consecutive whole-sentence windows (no overlap; each repeats the claim and title). Window labels:
  1. A gold window holding at least one gold rationale sentence gets the abstract's label and rationale targets.
  2. A gold window holding none gets NEI, with label smoothing 0.1 and label and rationale weight 0.5. It is not judged on its own.
  3. Every window of an annotated NEI abstract gets NEI at full weight.
  4. Every window of a mined negative gets NEI, with smoothing 0.1 and rationale weight 0.5.
- Negatives are sampled per abstract, and all of an abstract's windows are used. Per-job data statistics log the windows by rule, the multi-window abstracts, and zero gold rationale sentences lost.
- Reason: Phase 1 skipped gold windows without rationale, which left their label undefined. Rule 2 gives them explicit, reduced-trust supervision.

### D-042 · 2026-12-19 · One abstract-level decision function

- `final_jrv.decide.aggregate_abstract` is the only producer of abstract-level decisions. It is used in early stopping, calibration, threshold search, CV, the reserve, the notebook and Streamlit.
- A window passes only if its argmax is not NEI, max(P_sup, P_con) ≥ τ_label, and some sentence has P_rat ≥ τ_rat. The abstract takes the label of the passing window with the highest directional probability; disagreements are counted as `window_label_conflicts`.
- If no window passes, the abstract is NEI. Rationales come only from passing windows that carry the abstract's label: the top 3 by probability, returned in document order.
- Confidence is the winning probability, or 1 − max directional probability for NEI.
- Temperature is fitted by NLL on inner-validation window labels (D-041, without smoothing). ECE and Brier are reported at abstract level from the aggregated confidence, before and after temperature scaling.
- Reason: Phase 1 picked the window by P(SUP)+P(CON) before the decision rule, so a window that predicted NEI could still decide the abstract.

### D-043 · 2026-12-19 · E1_CAL baseline validated (gate bar)

- E1_CAL (the saved E1 models with FINAL_JRV's calibration and grid, tuned per fold on inner validation only) was recomputed under D-041 and D-042 into `v3/runs/FINAL_JRV/E1_CAL/`. The Phase 1 `E1_ref` folder is kept; original E1 artifacts are untouched.
- Evidence is in `v3/results/FINAL_JRV/E1_CAL/VALIDITY.md`: the code-path trace, a poisoned-outer-label test, per-fold tuning, fairness, partition identity, and results.
- Verdict VALID. Mean outer F1: E1 0.2329, E1_CAL 0.4307.
- The temperature hit its bound of 20 on all folds, so τ_label is inactive for E1; the gain comes from k and the ranker gate. This is disclosed.
- The G2 bar remains E1_CAL on the folds FINAL_JRV completes, exactly as fixed in D-039.

### D-044 · 2026-12-19 · Crash-safe reserve evaluation (single-process path)

- `seal.unseal` cannot give reserve claim text without the labelled rows, so R1 and R2 run in one process:
  - **R1:** verify the committed manifest and all hashes, including the retriever signature; unseal once; keep only `{id, claim}`; predict through `aggregate_abstract`; write `predictions.jsonl` with fsync; record and commit its SHA-256.
  - **R2:** verify the hash, read the labels, and score.
- After an R2 crash, rescoring the same hash-verified file is allowed and logged.
- New predictions after the seal has been opened are refused; an R1 crash after unsealing needs a human `CONFIRMATORY_REPEAT` decision under the existing seal policy.
- No force or reopen path exists. The tests use a synthetic reserve only.

### D-045 · 2026-12-19 · Speed and memory settings (no tuning runs)

- Tokenized text is cached under `.cache/e4_tokens`, keyed by the tokenizer vocab, max_len and input config. Evaluation uses inference mode with batch 64, and `num_workers` stays 0.
- The validate stage's 20-step probe at 16 × 512 peaked at 4.4 GiB, below 6.5 GiB, so training uses micro-batch 16 × 1, the same effective batch of 16.
- Throughput was re-measured on real fold-1 training data with windows (`smoke.json`): 79.6 ex/s, 4.64 GiB peak.
- The planner drops work in this order when time runs short: C0, then extra seeds (none planned), then Plan A (falling back to Plan B), then the remaining CV folds (reported as partial).

### D-046 · 2026-12-19 · Deliverables

- The submitted notebook is the executed one, with outputs. Before commit it is scanned for reserve claim IDs and text, absolute user paths and credentials.
- The official allenai scorer is used only if it is present under `third_party/scifact_eval/` (non-blocking).
- README, PDF, notebook and Streamlit numbers come from `summary.json`; the verify stage checks this.
- Gates G1/G2 and the tiers from D-039 are unchanged. Config sha256 after these entries: a729d9a10f718aa7…

### D-040 · 2026-12-19 · FINAL_JRV freeze and single confirmatory access

- Frozen system: Tier 1 (A); manifest `results/FINAL_JRV/FREEZE_MANIFEST.json` (sha256 8af99704d095dc2e...). Selection used inner validation and outer folds only.
- Authorised by the project lead's FINAL_JRV instruction (2026-12-19): evaluate the frozen system once on the internal reserve. No repeat is authorised; the PubMed sealed slice stays sealed.

CONFIRMATORY_UNSEAL: scifact-internal-reserve

### D-047 · 2026-12-19 · Phase 2: notebook execution fix and completed-run guard (no training, no recalibration)

- **Root cause:** the notebook stage ran `python -m jupyter nbconvert`. `jupyter_core`'s dispatcher then runs the first `jupyter-nbconvert` executable on PATH. The project venv's `Scripts` folder was not on PATH, so it ran the global `Python311\Scripts\jupyter-nbconvert.exe`, whose interpreter has no `jupyter_core` (`ModuleNotFoundError`). The venv itself already contains jupyter_core, nbconvert, nbclient, ipykernel and nbformat; nothing was installed.
- **Fix:**
  - The venv interpreter runs nbconvert as a module: `.venv\Scripts\python.exe -m nbconvert --execute ... --ExecutePreprocessor.kernel_name=papersentry-venv`.
  - A project-local kernelspec is written to `.jupyter/data/kernels/papersentry-venv`.
  - JUPYTER_CONFIG_DIR, JUPYTER_DATA_DIR, JUPYTER_RUNTIME_DIR, JUPYTER_PATH and IPYTHONDIR now point inside the project.
  - The venv `Scripts` folder is put first on PATH in `run_final.ps1` and `final_jrv_run.py`.
- **Guard:** once `FREEZE_MANIFEST.json` and `reserve/scoring_record.json` exist, the orchestrator refuses validate, prepare, smoke, screen, cv, freeze and evaluate (exit 6). `run_final.ps1 -Stage all` then runs only collect, notebook, report and verify. A test covers this.
- **Code changed after the freeze:** only orchestration (`orchestrate.py`, `collect.py`). The decision, model, calibration, scoring and reserve sources are byte-identical to the freeze manifest; the independent verification checks this.
- **Frozen artifacts:** fingerprinted before Phase 2 (`v3/results/FINAL_JRV/phase2/FROZEN_LEDGER_BEFORE.json`) and compared at the end.
- **Placeholder renders** from Phase 1 were moved to `.tmp/placeholder_renders/` (never committed).

### D-048 · 2026-12-19 · Phase 2: independent verification and reporting of the pre-declared reserve comparators

- **Independent verification:** `scripts/phase2_independent_verify.py` imports no FINAL_JRV training, evaluation, aggregation or scoring code. It re-implements from their specifications the SciFact rules, the D-042 decision rule, the Protocol-A group bootstrap and abstract-level ECE/Brier. It re-derives FINAL_JRV's and E1_CAL's decisions from the saved scores, and rescores the saved, hash-verified reserve predictions through the seal API. This is a logged D-044 rescore: no new unseal, no new prediction, the access record is unchanged, and the log is `phase2/RESCORE_LOG.json`.
  - Result: 315 checks, all MATCH (tolerance 1e-6), 0 mismatches.
  - The official allenai scorer is not available offline and was not downloaded.
- **Summary:** `results/FINAL_JRV/final/summary.json` is now built only from `INDEPENDENT_VERIFICATION.json` plus run artifacts that contain no recomputed metric. It carries `run_id` = the SHA-256 prefix of the verification file.
- **Reserve comparators:** the single reserve pass also scored E1 and E1_CAL. They were declared as comparators in the committed freeze manifest (67ab1da, `comparators_declared`) before the seal was opened, and come from the same hash-recorded predictions file. The Phase 2 brief assumed that only FINAL_JRV had reserve results; that assumption was wrong. The comparator results are reported, because omitting existing pre-declared results would be selective reporting. No reserve prediction was made afterwards.
  - On the reserve, FINAL_JRV's F1 is below E1_CAL's, and the paired ΔF1 CI includes 0.
  - G1/G2 were defined on CV, passed there, and remain as recorded. The tier decision is not revisited.
- **Temperature finding:** FINAL_JRV's fitted temperature stayed inside the clip range [0.05, 20] on every fold and in the Plan A calibration. E1_CAL's hit the upper bound (20) on every fold.

## D-049 — FINAL_JRV Phase 2 deliverables, consistency check, ledger finding (2026-12-19)
- **Deliverables regenerated from verified files:** README.md and docs/final LIMITATIONS, REPRODUCIBILITY and the ARCHITECTURE outcome section are generated by `scripts/phase2_docs.py` from `final/summary.json`. The notebook, HTML, PDF and Streamlit panel are regenerated with the same run_id. `scripts/phase2_consistency.py` checks every 4-decimal metric and 1-decimal percentage in these against summary.json, plus run_id, timestamps and leak patterns. It is part of `-Stage verify`.
- **Post-completion stages write outside the frozen trees:** once the run is complete, the status heartbeat goes to `results/FINAL_JRV/phase2/status.txt` and verify output to `phase2/verify.json` (`orchestrate.py`).
- **Ledger finding (blocking, reported to the operator):** before that fix, the Phase 2 collect/notebook/report/verify runs rewrote `v3/runs/FINAL_JRV/status.txt`, the git-ignored run heartbeat (stage name and time; not a model, configuration, calibration, prediction, manifest, seal or result file). It cannot be restored from git, and reconstructing its earlier bytes was not attempted. The AFTER ledger therefore differs in this one file. 593 of 594 fingerprinted files are identical, and the decision log only grew.
- **Dry-run test scope:** `test_miniature_dry_run_all_stages` now rehearses validate → evaluate only. After the real run, collect/notebook/report/verify consume the Phase 2 independent verification of the real artifacts, which a synthetic run cannot produce; they are exercised by `run_final.ps1 -Stage verify`. Its last assertion changed from "the real access marker does not exist" (false since the single reserve access) to "the real access marker is byte-identical before and after".
- **Notebook:** IG uses at most 512 quadrature steps and shows the first development claims (at most 6 tried) whose attribution converged. The notebook reports one claim that did not converge as such.

## D-050 — Operator-approved frozen-ledger exception: run heartbeat (2026-12-19)
- **Approval:** the operator approved, in writing, the documented `status.txt` heartbeat exception and authorised the final submission release.
- **Exact exception:** one file, `v3/runs/FINAL_JRV/status.txt` (git-ignored run heartbeat: stage name and time).
  - BEFORE SHA-256: `c40d6ac172e96fbe16ad409ba3cee71949f22027cfc0caad55322614b3b2b9ea`
  - AFTER SHA-256: `f6efce1afeb679d019635532ea4ee50c554f61a3055cc5c03953584410310112`
  - Cause: Phase 2 stage runs rewrote it before D-049 redirected post-completion status to `phase2/status.txt`.
  - It was not restored, and it was not reconstructed. One hash-search reconstruction attempt was blocked before it ran and was not retried.
- **Integrity ledgers preserved:** `FROZEN_LEDGER_BEFORE.json`, `FROZEN_LEDGER_AFTER.json` and `FROZEN_LEDGER_COMPARE.json` (`identical: false`) are kept unchanged; their SHA-256s are pinned in `phase2/LEDGER_EXCEPTION.json`.
- **Checks not weakened:** later ledger runs write `FROZEN_LEDGER_RECHECK*.json`. A recheck is accepted only if:
  - the original ledgers are unchanged;
  - no file is missing or added;
  - the decision-log prefix holds;
  - the only changed file is the one above, at exactly the AFTER hash.
  Any other change, or any further change to the heartbeat, fails `-Stage verify`. All scientific artifact fingerprints (checkpoints, configs, calibration, predictions, manifest, seal, historical results) must remain identical.
- **Reporting:** improvements over E1 are reported as observed improvements (no paired CI against E1 was computed, so no significance is claimed). FINAL_JRV's CV advantage over E1_CAL (paired CI above 0) is reported as not replicated on the reserve. FINAL_JRV remains the frozen final model. There was no retraining, no recalibration and no new reserve predictions.
- **Addendum (same day):** the verify stage's test run showed that two unit tests wrote the real heartbeat: the D-047 guard test (`orchestrate.main(["cv"])` with stubbed stages) and the training tests (via `budget.status`). The guard test also appended stubbed "stage cv/collect/notebook/report/verify" lines to `RUN_LOG.md` (at 16:03:09Z and 16:22:38Z); these are test artifacts, not run events, and are left in place because the log is append-only. The tests are now isolated, and a full test run afterwards left the heartbeat byte-identical. Because of these test writes, the heartbeat's final SHA-256 is `a380a7eea3296d0cd5263a1d8a86fce3bbdec7bfd7e53f4ec5e7c4d9efd7c9bb`, which is now the pinned value in LEDGER_EXCEPTION.json. The AFTER-ledger value `f6efce1a…` stays recorded there and in the original AFTER ledger. The scope is unchanged: one heartbeat file. No scientific artifact changed.

## D-051 — Submission update: agentic component and PubMed results documented (2026-12-20)
- **Why:** this is a course-requirements check. The executed final notebook did not document or demonstrate the agentic evidence auditor from the STANDARD stage.
- **What was added:**
  - `scripts/build_agentic_notebook.py` builds `notebooks/PaperSentry_Agentic_Supplement.ipynb`. `-Stage notebook` executes it with the project kernel and exports it to HTML. It reuses the existing STANDARD workflow (`src/papersentry/agents/workflow.py`, unchanged) and the frozen STANDARD index, ranker and verifier through `demo_runtime("standard")`.
  - Its claims are SciFact official dev claims (the STANDARD test set). They are disjoint from the sealed reserve, checked by ID only; no reserve label is read.
  - Live runs reproduced the saved action traces exactly (3 of 3).
  - The final notebook gains Section 23 (agent summary and a link), and its Section 22 now highlights the PubMed result as a separate task. The README and the report (new Section 15; later sections renumbered) carry the same material.
- **Numbers:** `collect.py` copies the STANDARD agent and PubMed figures, never recomputed, from `artifacts/metrics/standard/results.json` into `summary.json` (`context.standard_agent`, `context.standard_pubmed`). The run_id is unchanged. The consistency check covers the supplement (against the saved STANDARD results) and the new notebook, README and PDF text (against summary.json).
- **Claims:** the saved paired CIs for agent − single pass and agent − budget-matched single pass both include zero, so no agent improvement is claimed anywhere. The agent was evaluated only with the STANDARD models, not with FINAL_JRV.
- **Not changed:** no training, no change to any frozen artifact (ledger recheck), no reserve labels, and the `v1.0-submission` tag is unchanged.
- **Line-ending incident (found by -Stage verify during this update):** the system-wide git setting `core.autocrlf=true` (C:/Program Files/Git/etc/gitconfig) made the `git checkout main` / `checkout final-jrv` of the v1.0 release (16:32:35Z) rewrite working-tree files that differ between the branches with CRLF line endings. Git content was unchanged.
  - Restored from git: `v3/configs/final_jrv.yaml`, `v3/protocol/access/scifact-internal-reserve.json`, `v3/results/FINAL_JRV/BUDGET.json` and six freeze-manifest sources (`__init__.py`, `calibrate.py`, `decide.py`, `freeze.py`, `negatives.py` in final_jrv). Each was written from its committed blob only after checking that the blob's SHA-256 equals the BEFORE-ledger or freeze-manifest hash, and all now match. Independent verification is again 315/315 MATCH.
  - Not restorable: `v3/DECISION_LOG.md`. Its BEFORE bytes (38,035) had mixed line endings that git normalised at commit, so they are not stored in git, and they were not reconstructed. The byte-prefix check fails. Content-level evidence: `git diff 67ab1da a9011c2` and `git diff a9011c2` on the file show only added lines (48 and 11; 0 deleted).
  - `test_resume_after_stop` failed because the training code reads the real session clock (BUDGET.json, started at Phase 0), which is now past its 300-minute budget. The conftest fixture now gives tests their own clock; 26 passed.
  - Status: verify passes every check except the decision-log byte prefix. This update is not committed pending the operator's decision.

## D-052 — Operator-approved decision-log line-ending exception (2026-12-20)

- **Approval:** the operator approved this exception in writing on 2026-12-20, together with the release of the D-051 update.
- **Problem:** the append-only check required the BEFORE bytes of `v3/DECISION_LOG.md` (38,035 bytes, SHA-256 54e69708…f389f07) to be an exact byte prefix of the current file. The v1.0 release checkout (system `core.autocrlf=true`, D-051) rewrote the file's line endings. The BEFORE bytes had mixed line endings that git normalised at commit, so they are not stored anywhere and were not reconstructed.
- **Content check that replaces the byte prefix for this one file:** the git-recorded versions at 67ab1da (freeze), fc7f17d (reserve-hash commit, HEAD when the BEFORE ledger was written) and a9011c2 (v1.0 submission), after CRLF→LF normalisation, are each an exact prefix of the current file after the same normalisation. The historical content is therefore unchanged apart from line endings and appended lines. The size difference (38,035 − 37,817 = 218 bytes) is consistent with 218 CRLF line endings among the 432 lines; it is not used as evidence.
- **New byte baseline:** after this entry was written, the file's byte length and SHA-256 were pinned in `v3/results/FINAL_JRV/phase2/LEDGER_EXCEPTION_D052.json`. From now on those bytes must be an exact prefix of the file (append-only resumes from this baseline).
- **Unchanged:** the original ledgers (BEFORE, AFTER, COMPARE) and `LEDGER_EXCEPTION.json` (D-050). Every other fingerprint must still be identical, with only the D-050 heartbeat exception. No other check is weakened.
- **Prevention:** checkouts and merges use per-command `-c core.autocrlf=false`. The D-051 merge into `main` is built without a working-tree checkout. Staging uses per-command `-c core.autocrlf=input`, which normalises to LF in the repository like earlier commits and never rewrites working files. No system or global git setting was changed.

## D-053 — Phase 3 ledger and its own output folder (2026-12-20)

- **What:** `scripts/phase3_ledger.py before|after` fingerprints the same frozen trees as the Phase 2 ledger. AFTER requires: (1) every fingerprint identical to Phase 3 BEFORE, with no file changed, missing or added; (2) the original-ledger check still accepted, with only the D-050 and D-052 exceptions; (3) the Phase 3 BEFORE bytes of `RUN_LOG.md` and `DECISION_LOG.md` still an exact prefix (append-only). Outputs go to `v3/results/FINAL_JRV/phase3/`.
- **Phase 2 ledger change:** `v3/results/FINAL_JRV/phase3/` is added to its exclusion list (new derived outputs, like `phase2/`). Its acceptance logic moved into a function `evaluate()` with the same rules. Nothing else is weakened.
- **Sandbox:** commands that execute project code in Phase 3 redirect the heartbeat and logs to `.tmp/phase3/`. `v3/runs/FINAL_JRV/status.txt` stays at its pinned hash.

## D-054 — Correction: paired CIs against E1 exist (2026-12-20)

- **Defect found by the Phase 3 audit:** the README, LIMITATIONS, report, notebook and demo page said that no paired CI against E1 was computed. Phase 2 independent verification had already matched the paired Δ against E1 as frozen, for both the reserve (+0.1526 [0.0443, 0.2677]) and pooled CV (+0.2482 [0.2048, 0.2891]).
- **Fix:**
  - `collect.py` copies these existing, verified values into `summary.json` (`cv_delta_vs_e1`, `reserve_delta_vs_e1` and their CIs). No new computation and no reserve access.
  - The wording now says that both intervals exclude zero, and that E1_CAL gains as much, so the gain is credited to calibrated abstention, not to the architecture.
  - The post-run stages (collect, notebook, report) and `phase2_docs.py` regenerated the README, LIMITATIONS, notebooks, PDF and the demo page.
- **Unchanged:** run_id `551eab8ed5566b58` and every other number. Consistency check: exit 0.

## D-055 — Interactive Evidence Voyage and comprehensive final audit (2026-12-20)

- **Added:**
  - `PaperSentry_Interactive_Evidence_Voyage.html`, with a copy in `docs/final/`): one offline file with a CSP that blocks all network access. Modes: Voyage (20 stations), Explorer, Report and Discussion (50 Q&As).
  - Its builder, templates and verifier in `tools/voyage/`.
  - `scripts/phase3_audit_recompute.py`, which wrote `phase3/AUDIT_RECOMPUTE.json` (153/153 checks).
  - `docs/final/COMPREHENSIVE_FINAL_AUDIT.md`, and the screenshots in `docs/final/voyage_screenshots/`.
- **Provenance rule:** every number marked RECORDED is read from a hash-registered artifact, and `verify_voyage.py` re-resolves it. Worked examples and illustrations are labelled.
- **Recorded inference:** attention weights, embeddings and window logits shown in the voyage come from CPU inference with the frozen FINAL_A checkpoint on a training-pool claim (`tools/voyage/recorded_inference.json`). Checks: CPU reproduction of saved C1 fold-0 logits within 0.0098, argmax 7/7.
- **Reserve:** no reserve claim ID, text or per-claim output appears. The page's claims are checked against the seal registry (IDs only).
- **Audit findings left open (not fixable by packaging):**
  - the `v1.0-submission` tag is dated after the deadline written in `docs/PROJECT_PLAN.md`;
  - no demonstration video exists;
  - the lecturer's instructions are not in the repository.

## D-056 — Incident: decision-log line endings rewritten during Phase 3 (2026-12-20) — pending operator decision

- **What happened:** after appending D-053 to D-055, a one-line typo fix in the new D-055 text was made with `sed -i`. On this Windows/Git Bash setup, `sed -i` rewrote the whole file and dropped the carriage returns that some earlier lines still carried. The D-052 baseline (52,249 bytes, SHA-256 5c73339e…) is therefore no longer an exact byte prefix. `scripts/phase3_ledger.py after` reports `v3/DECISION_LOG.md` prefix false and is NOT accepted. Every other fingerprint (594 files) and the RUN_LOG.md prefix are unchanged.
- **Content evidence:** the git-recorded version at HEAD b6a0f5e (51,764 bytes, LF-normalised at commit from that baseline) is an exact byte prefix of the current file. The historical text is therefore unchanged apart from line endings. The difference (52,249 − 51,764 = 485 bytes) is consistent with 485 CRLF line endings; it is not used as evidence.
- **Not done:** the CRLF bytes were not reconstructed, and nothing was restored from git. No search over line-ending patterns was attempted. No copy of the baseline bytes exists in the project.
- **Consequence:** Phase 3 git delivery and `-Stage verify` are on hold until the operator decides (for example, approves a D-052-style content-level exception with a new pinned baseline).
- **Prevention:** append-only files are changed only by appending. No in-place rewriting tool (`sed -i`, editors) is used on them.

## D-057 — Voyage: Discussion mode removed at the operator's request (2026-12-20)

- The operator asked for the Discussion tab and its 50 prepared questions to be removed from the Interactive Evidence Voyage. The Voyage, Explorer and Report modes, the embedded figures, the recorded results, the demos and the visual design are unchanged.
- Removed: the Discussion button, section, builder function, the question list, equation and design-decision tables in `tools/voyage/content.py` that only it used, and their styles. Keyboard shortcuts are now 1–3; an unknown `mode` falls back to Voyage.
- Self-test updated (46 checks: navigation has exactly Voyage, Explorer and Report; unknown mode and key 4 open nothing). Rebuilt both HTML copies; `verify_voyage.py` 20/20; self-test 46/46 at four sizes and offline; 72 screenshots regenerated.
- No model, artifact, metric, threshold or reserve file was touched.

## D-058 — D-056 resolved: operator-approved decision-log line-ending exception (2026-12-20)

- The operator approved resolving D-056 with a documented integrity exception, provided that only line endings changed.
- Shown at content level, without reconstructing any bytes: the D-052 baseline (52,249 bytes, SHA-256 5c73339e…) was pinned at 05:39Z and was still the whole file at the Phase 3 BEFORE ledger (17:51Z). Commit 59d2a3c (05:47Z, between the two, staged with CRLF→LF normalisation) therefore stores exactly that baseline with line endings normalised: blob b677dc27, 51,764 bytes = 52,249 − 485 CR bytes. That blob is an exact byte prefix of the current file, and the current file contains no CR bytes. Only the 485 CRs were removed; no character of text changed. The tail after the blob is D-053 to D-058 only.
- Exception (`v3/results/FINAL_JRV/phase3/LEDGER_EXCEPTION_D056.json`): for the decision log only, the old byte-prefix checks (Phase 2 D-052 baseline, Phase 3 BEFORE) are replaced by: (a) the blob of `v3/DECISION_LOG.md` at commit 59d2a3c is an exact byte prefix of the current file, and (b) the new pinned baseline (the file's bytes right after this entry) is an exact byte prefix. Both must hold. Every other check is unchanged.
- No other file was affected; all frozen fingerprints are identical. The old bytes were not reconstructed and nothing was restored from git.

## D-059 — Release preparation: dataset attribution and commit identity (2026-12-20)

- Dataset attribution completed where SciFact text is shown without it: the agentic supplement notebook (new "Data and licences" paragraph in `scripts/build_agentic_notebook.py`, notebooks regenerated by `run_final.ps1 -Stage notebook`, 0 errors; outputs unchanged), both Streamlit pages (caption), and `docs/CLAUDE_INDEPENDENT_AUDIT.md` (appended note). SciFact: Wadden et al. (2020), CC BY-NC 2.0. PubMed 200k RCT (Dernoncourt and Lee, 2017): aggregate metrics only.
- At the operator's request, commits from now on use the operator's GitHub identity with the GitHub noreply address (repository-local git config) and carry no automatic co-author trailer. Earlier commits are unchanged. AI use stays disclosed in the project documents.
- The repository stays private until the operator explicitly approves publishing the e-mail address in the earlier commits and the registration number.
- No model, result, threshold or reserve file was touched.

## D-060 — Public release fixes from the public release audit (2026-12-21)

- Applied the documentation, packaging and presentation fixes from the public release audit. No model was retrained, recalibrated or rescored; the sealed reserve was not accessed; no checkpoint, prediction, configuration, threshold, calibration, manifest, ledger, seal record or existing decision-log entry changed. The read-only ledger check (all 594 frozen fingerprints) was identical before and after; the only difference from the original Phase 2 ledger is the documented D-050 heartbeat, and the decision log and RUN_LOG stayed append-only.
- **SciFact licence.** Primary sources re-read 2026-12-20 (UTC). allenai/scifact `LICENSE.md` was CC BY-NC 2.0 at commit a61d485 (2020-07-30); since commits 7e07702 and a5254a1 (2023-09-28; unchanged at master 68b98a5) the claims are CC BY 4.0 and the corpus abstracts ODC-By 1.0 (from S2ORC). The Hugging Face card (revision 1fe5466) still says CC BY-NC 2.0. Every place that stated the licence now gives both statements and says that the project's non-commercial academic use is consistent with either; reproduced abstract sentences are attributed to S2ORC / Semantic Scholar (Lo et al., 2020) and SciFact. The frozen `v3/protocol/licences.json` is not edited. Its correction is `docs/final/LICENCES_CORRECTION.md`, kept in `docs/final/` because `v3/protocol/` is a fingerprinted ledger tree, where any added file would count as a frozen change. Added `THIRD_PARTY_NOTICES.md`.
- **Fresh clone.** README section "What runs from a fresh clone". The Streamlit page now checks that every freeze-manifest file exists before loading the pipeline and names the missing files instead of raising; the pipeline's SHA-256 verification is unchanged. App checks re-run on 3 development claims (written to `.tmp`): decisions equal to the reference on GPU and CPU. The README no longer cites the git-ignored STANDARD results file as the public source of the PubMed numbers.
- **PubMed subset.** Next to every PubMed score (README, LIMITATIONS, PDF §15.2 and §18, both notebooks, the voyage), the models are disclosed as trained on 2,500 of 190,654 training abstracts (1.3%; `configs/profiles.json:3`, `src/papersentry/data/prepare.py:197`) and evaluated on the full 29,493-sentence test split. `scripts/phase2_consistency.py` allows exactly this one non-summary percentage, recomputed from those sources.
- **Licence and citation.** MIT `LICENSE` for the project's own code (datasets, weights and third-party content keep their own licences), `CITATION.cff` (version 1.1.0).
- **Notebook and tests.** `notebooks/PaperSentry_Research.ipynb` (never executed) moved unchanged to `archive/` with a README; the root test path updated. V3 tests that need unpublished local data are skipped with "requires local data: <path>" when it is absent (a collection hook in `v3/tests/conftest.py`; no test body or expected value changed). The two V2 tests that need local data stay as they are, because `v2/` is a fingerprinted tree.
- **Presentation.** Architecture figure: the x-axis now starts at −0.02, so the "Claim" and "Label head" boxes are no longer clipped. The repeated clause in the PDF conclusion was removed, and S2ORC was added to the references. PDF metadata is now title, author and subject, with a day-precision date and no time zone or creator. The report date is now the rebuild date (2026-12-21). Notebooks and PDF were regenerated through `run_final.ps1 -Stage notebook|report`: code-cell outputs are identical except the execution date. The voyage was rebuilt and verified (20/20) and passed its self-test (46/46 at four sizes). The consistency check is OK.
- **Hygiene.** `docs/CODE_MAP.md` (cross-generation imports and glossary); `.claude/` added to `.gitignore`; the AI-assistance statement and the purpose of `AGENTS.md`/`CLAUDE.md` added to the README; runbook paths replaced by `<PROJECT_ROOT>`; "prompt"/"operator" wording replaced in current documents (decision log, audits and historical records unchanged); Windows label and untested macOS/Linux commands in the quickstart; `tokenizers`, `pandas`, `PyYAML` and `ipython` pinned in `requirements.txt` at the installed versions; README limitations now cover the reserve timeline's reliance on git timestamps and the intentionally published registration number (also the seed).
- Unchanged by decision: the e-mail address in earlier commit metadata, reserve claim IDs used as V2 examples (IDs only, already public), existing tags. Details and verification: `docs/final/PUBLIC_RELEASE_FIXES.md`.

## D-061 — Public release fixes: fresh-clone walkthrough and records (2026-12-21)

- A clean clone of `public-release-fixes` (b314e17), without data, weights or `.venv`, was walked through following the new README. Root tests: 30 passed. V3 tests: 72 passed, 28 skipped (27 "requires local data", 1 existing), 0 failed. V2 tests: 15 passed, 9 skipped, 2 failed on missing `data/processed/standard/`; `v2/` is frozen, so these are documented rather than marked. Streamlit: renders, names the missing `FINAL_A` files on submit, HTTP 200 headless. All 54 links resolve.
- The voyage cannot be rebuilt from a fresh clone: it needs the git-ignored STANDARD results file, and its source hashes expect LF line endings. The README's fresh-clone table, test counts and macOS/Linux block now say so.
- Records: `docs/final/PUBLIC_RELEASE_FIXES.md` (each fix with its audit finding ID, verification and open items) and a new section in `docs/final/TESTING_REPORT.md`. `scripts/phase2_independent_verify.py` was not run, because it rescores the reserve; no number changed (ledger identical, consistency OK).

## D-062 — Portfolio release v1.1: frozen FINAL_JRV published on the Hugging Face Hub (2026-12-21)

- Approved by the author: the GitHub About box and topics, a GitHub release `v1.1-portfolio`, and publication of the frozen FINAL_JRV inference model on the Hugging Face Hub, with a verified download path for the demo. No model was retrained, recalibrated or rescored; thresholds, k and temperature are unchanged; the sealed reserve was not accessed, and no reserve ID, text, label or per-claim output is published. The read-only ledger check (594 fingerprints) was identical before and after; against the original Phase 2 ledger only the D-050 heartbeat differs.
- **Published:** `Mahmoud-Maher1210/papersentry-final-jrv`, revision `9e66e9d6b9fbc29817b722af068674106453ae56`, licence CC BY-NC 4.0. `model.safetensors` is a DERIVED artifact: a weights-only export of the frozen `FINAL_A/best.pt` (SHA-256 458c0699…adc3). `calibration.json` and `vocab.txt` are byte-identical copies. `models/PUBLIC_MODEL_MANIFEST.json` links every file to its SHA-256 and the frozen source hash.
- **Gates.**
  - G1, rights: SciBERT Apache-2.0 permits derivatives, and the SciFact statements are resolved by the non-commercial licence (`docs/final/MODEL_RELEASE_RIGHTS.md`).
  - G2, equivalence: 203/203 tensors equal; logits and decisions bit-identical on 250 development pairs on CPU and CUDA; the saved demo outputs reproduced (`docs/final/MODEL_EQUIVALENCE_REPORT.md`).
  - G3, model card: every metric from `summary.json`; scripted leak and privacy check clean.
  - G4: private upload verified; then public; anonymous download 12/12 hashes; the official SciFact archive equals the project copy; rebuilt retrieval reproduces the frozen top-20 for 50/50 claims.
- **Repository.** `demo/public_bundle.py` adds a public-bundle mode that reuses `final_jrv.pipeline.Pipeline` unchanged; `pipeline.py` and its hash verification are not modified. Also added: `scripts/download_model.py`, `scripts/download_scifact.py`, `tools/model_release/`, `tests/test_public_bundle.py` and `tests/fixtures/public_bundle_expected.json` (development claims only).
- **Fresh clone of the public repository:** downloads verified; Streamlit reproduces the frozen decisions for the 3 demo claims; HTTP 200; tests pass, except the documented skips and the 2 known frozen V2 failures. Details: `docs/final/PORTFOLIO_RELEASE_REPORT.md`, `docs/final/TESTING_REPORT.md`.
- **Worktree line endings:** after the D-060 merge, `core.autocrlf=true` had rewritten merged files, including this log, with CRLF. Content was unchanged, but the D-052/D-056 byte-prefix checks failed. The exact LF bytes were restored from git before this release began, and later checkouts and merges use `core.autocrlf=false`.

## D-063 — Housekeeping: AI-assistant instruction files no longer tracked (2026-12-21)

- **Review:** all 384 tracked files, at every depth, were searched for AI-tool configuration or instruction files
  (`AGENTS.md`, `CLAUDE.md`, `CLAUDE.local.md`, `.claude/`, and Cursor, Copilot, Aider, MCP and editor settings). Only
  the root `AGENTS.md` and `CLAUDE.md` were tracked; `.claude/` was already ignored.
- **Change:** `AGENTS.md` and `CLAUDE.md` were removed from the tracked tree at the operator's request. `.gitignore`
  now covers `AGENTS.md`, `CLAUDE.md`, `CLAUDE.local.md` and `.claude/` at any depth. The local copies are kept. The
  files remain in the git history up to commit e41b403; history was not rewritten and no tag was moved.
- **Historical metadata:** 17 earlier commits, from 07609f5 to 69d5e5c, carry a `Co-Authored-By: Claude` trailer, and
  18 commits use an earlier author e-mail address. Commits since D-059 use the noreply identity with no trailer. The
  earlier metadata cannot change without rewriting history, which was not done.
- **Disclosure kept:** the README's AI-assistance statement still says the project was built with Claude Code and names
  both instruction files, with where they can still be found.
- **Effect:** no code, test, script or generator reads either file, and neither is in the fingerprint ledger. No
  result, threshold, checkpoint, prediction or frozen artifact changed; the reserve was not accessed.
