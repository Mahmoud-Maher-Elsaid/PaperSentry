# REPO_STATE: PaperSentry before FINAL_JRV (Phase 0, 2026-12-19)

The Phase 0 inspection started at **12:53:29Z**, which is the start of the budget clock (`v3/results/FINAL_JRV/BUDGET.json`). This file records what the inspection found and the decision taken before the FINAL_JRV code was written.

## Repository
- Branch `main`, HEAD `7c1ad0e` (E1 results audit). The remote is the private `Mahmoud-Maher-Elsaid/PaperSentry`; its visibility is unchanged.
- **Uncommitted work by another session:**
  - the D-038 entry in `v3/DECISION_LOG.md`, a pre-result architecture proposal that authorises no implementation;
  - `v3/docs/ARCHITECTURE_SELECTION_AUDIT_2026-12-19.md`;
  - `v3/docs/CLAUDE_ARCHITECTURE_REVIEW_2026-12-19.md`.

  FINAL_JRV keeps them unchanged.
- Layout: STANDARD in `src/papersentry`, V2 in `v2/`, V3 in `v3/src/papersentry_v3`. The established layout was kept, so the specification's `papersentry/e4/` maps as follows:

  | Specification path | Path used |
  |---|---|
  | `papersentry/e4/*` | `v3/src/final_jrv/*` |
  | `configs/e4.yaml` | `v3/configs/final_jrv.yaml` |
  | `tests/e4` | `v3/tests/final_jrv` |
  | `results/E4` | `v3/results/FINAL_JRV` |
  | `runs/E4` (git-ignored) | `v3/runs/FINAL_JRV` |

  The experiment ID is **FINAL_JRV**, because a V3 E4 already exists (verified contradictions, blocked on its human audit).

## Data and protocol facts (verified from files)
- **SciFact T1:** 775 claims (STANDARD fit + validation) = a 658-claim development pool + a 117-claim sealed internal reserve (`v3/protocol/sealed.json`, entry `scifact-internal-reserve`).
- **Corpus:** 5,183 abstracts (`data/raw/scifact/corpus.jsonl`). The official SciFact test labels are not used.
- **Folds:** Protocol A, 5 outer folds, final, digests checked by `protocol.verify_folds()`. Inner validation is a group-disjoint 15% slice per outer-training split (`supervision.inner_split`). Groups (τ = 0.65 plus the D-037 AI-assisted must-links) cover all 775 claims.
- **Reserve protection:**
  - `access.training_pool()` excludes reserve IDs.
  - `seal.unseal()` needs a standalone decision-log line `CONFIRMATORY_UNSEAL: scifact-internal-reserve`, writes `protocol/access/<name>.json`, and refuses repeats unless `CONFIRMATORY_REPEAT` is logged.
  - The access marker is absent (never opened). FINAL_JRV uses this mechanism unchanged.
- **Retrieval:** frozen STANDARD hybrid = BM25 + **off-the-shelf** MiniLM (`all-MiniLM-L6-v2`, never fine-tuned) with reciprocal rank fusion (`papersentry_v3.retrieval.hybrid`). It uses no labels, so it is fold-safe by construction; the dense index is cached in `v3/.cache/index`.
- **Scorer:** `papersentry_v3/scifact_metrics.py`, reimplemented from the SciFact definitions. It reproduced the stored E1 counts exactly (225/225 in the E1 audit). The official allenai evaluator script is not available offline (no downloads allowed). Equivalence is shown against an independent reference scorer (`v3/diagnostics/e1_audit.py`) instead; this is disclosed.
- **Local models:** SciBERT `allenai/scibert_scivocab_uncased` @ 24f92d3 and MiniLM @ 1110a24, both under `.cache/hf/hub`, with hashes in `models/assets.json`.

## E1, E2 and E3 status
- **E1:** 15 units complete (3 seeds × 5 folds). Hybrid label-only F1 0.228 ± 0.014 over seeds. The audit verdict: the verifier abstains on only 7.9% of retrieved non-evidence abstracts.
- **E2:** started 01:24, fold 0 / seed 814 stopped after epoch 3 with no evaluation. No usable results.
- **E3:** never started.
- **Decision:** neither E2 nor E3 implements a joint full-abstract verifier, and neither has results, so FINAL_JRV is implemented as specified. It reuses E2's group-linked and near-duplicate exclusion rules for mined negatives (`papersentry_v3.data._near_duplicate`, review finding A4). E2 and E3 files stay untouched.

## Measured throughput
| | Throughput | Settings | Epochs to early stop | Wall time | Peak memory |
|---|---|---|---|---|---|
| E1 verifier (`train.log`) | 108–161 ex/s | max_length 192, batch 12 × 2 | median 12 (range 7–19) | median 213 s per verifier job | 3.3 GiB (verifier), 5.98 GiB (ranker) |
| FINAL_JRV smoke (`smoke.json`) | 55.4 ex/s | max_len 512, micro-batch 8 | n/a | n/a | 3.46 GiB |

## Token lengths
Inputs are claim + title + all sentences, measured with the SciBERT tokenizer over gold, cited and top-5 retrieved pairs (`data_stats.json`).
- P50 303, P90 501, **P95 590**, P99 808, max 1,937 tokens, so max_len = min(512, round-up-to-32(P95)) = **512**.
- **Gold rationale sentences ending beyond the window:** 26.3% at 384 tokens and 12.6% at 512. Because 12.6% is too large to truncate, FINAL_JRV splits long abstracts into consecutive **sentence-aligned windows** instead of dropping trailing sentences. No sentence is lost, and only a single sentence longer than a whole window would be cut. This deviates from §2.3 of the FINAL_JRV specification, which drops trailing sentences.

## Contradictions with the specification, and resolutions
1. The FINAL_JRV specification says `E4`; its addendum says `FINAL_JRV`. FINAL_JRV is used everywhere.
2. The official allenai evaluator is unavailable offline. See "Scorer" above.
3. The specification has a `--force-reopen` option. Per its addendum it does not exist: there is no reopen path at all.
4. Truncation is replaced by sentence-aligned windows (see "Token lengths").
5. C0 runs after CV, and only if budget remains (specification addendum 17: completing the submission comes before optional ablations).
6. The specification's "Tier 2 for the reserve" picks the E1 unit with the best tuned inner F1. Only seed 231000814's five units are tuned, which matches the single-seed design.

## Phase 2 state (2026-12-19, submission verification)
- Branch `final-jrv`. HEAD `fc7f17d` (reserve predictions hash) on top of the freeze commit `67ab1da`. Remote: private `Mahmoud-Maher-Elsaid/PaperSentry`, default branch `main`; visibility checked PRIVATE.
- Training, freeze and reserve stages are locked (D-047). Phase 2 changed only orchestration and reporting code (`orchestrate.py`, `collect.py`, `final_jrv_run.py`, `run_final.ps1`, the demo page, scripts) and regenerated the deliverables. The changed sources are listed in `INDEPENDENT_VERIFICATION.json` (`sources_changed_after_freeze`).
- Placeholder renders from before the run were moved to `.tmp/placeholder_renders/` (not committed).
- Frozen-artifact ledger: see D-049 and `v3/results/FINAL_JRV/phase2/FROZEN_LEDGER_COMPARE.json`.
