# Independent audit of PaperSentry

Auditor: Claude (Opus 5.5), acting as an independent reviewer of the Codex implementation.
Date: 17 December 2026. Scope: every module in `src/papersentry/`, `configs/`, `scripts/`, `tests/`, `notebooks/`, `demo/`, `reports/`, `docs/`, packaging, and `.gitignore`. Both supplied archives were re-verified with an independent parser.

No training, model download, package installation, or remote Git operation was performed. No results, metrics, or notebook outputs were created. Every statement below about behaviour after training is a design review, not a measured outcome.

## 1. Verdict

The pipeline is methodologically careful. It uses official splits, train-only fitting, validation-only selection, grouped bootstrap, a locked final evaluation, and a report gated on verified artifacts. I found no data leakage that would invalidate the final test sets.

I confirmed four defects that would have weakened or biased the reported science and one engineering defect. All five are fixed and covered by regression tests (Section 4). The decision for STANDARD is **GO, conditional on the SMOKE gate** in `docs/PRE_TRAINING_CHECKLIST.md`.

## 2. Independent data verification

Script: `.cache/audit/verify_data.py` (git-ignored). It reads the archives directly and does not reuse the project's parser.

| Check | Result |
|---|---|
| `archive (4).zip` SHA-256 | `09b01dcd…487a2`, 541,039,768 bytes, matches `DATASET_PROVENANCE.md` |
| `data.tar.gz` SHA-256 | `11c62128…76be`, 3,115,079 bytes, matches |
| SciFact TAR members | 17 regular files, 7 directories, no links or devices |
| SciFact counts | corpus 5,183 · train 809 · dev 300 · test 300 (matches Wadden et al. 2020) |
| SciFact test gold | every test row has only `id` and `claim`, so no local gold |
| SciFact labels | train SUPPORT 332 / NEI 304 / CONTRADICT 173; dev 124 / 112 / 64; no MIXED claims |
| Evidence indices | 0 out-of-range sentence indices; every evidence document is also in `cited_doc_ids` |
| Claim ID overlap | train∩dev = train∩test = dev∩test = 0 |
| PubMed 200k counts | train 190,654 abstracts / 2,211,861 sentences; dev 2,500 / 28,932; test 2,500 / 29,493 (matches Dernoncourt & Lee 2017) |
| PubMed PMID overlap across splits | 0 for every pair |
| PubMed exact-text overlap | train/dev 2, train/test 1, dev/test 0. The project's priority rule (test > dev > train) drops the train copies |
| Project SciFact split (seed 231000814) | fit 619, validation 156, 34 train claims removed; fit/validation document overlap **0** (confirmed independently) |
| Verifier pairs | fit 1,640 (NEI 892 / SUP 504 / CON 244), validation 393 |
| Ranker pairs | fit 6,009 (5,209 negative / 800 positive), validation 1,483 |

### Leakage pathways checked

| Pathway | Status |
|---|---|
| PubMed abstract-level leakage | None. Splits are official and examples stay grouped by PMID |
| Context window crossing abstracts | None. `role_examples` builds neighbours inside one abstract, and `test_role_shapes_and_no_context_leakage` covers it |
| Vocabulary / TF-IDF / IDF fitting | Train split only (`vocabulary(train_roles)`, `LogisticBaseline.fit`) |
| Checkpoint selection, temperature, thresholds | Validation only (`train()` reads only the train, validation, and corpus files) |
| SciFact official dev (final) | Read only by `evaluate()` after `selection.json` is frozen and signature-checked |
| Retrieval using gold evidence | Not in normal inference. `audit()` sees only the claim, the index, and the models. Gold evidence is used only in the explicitly labelled `oracle*` conditions and in metrics |
| Negative sampling | Training uses train claims and the public corpus only. Final pair diagnostics use their own seed |
| BM25 IDF and dense index over the full corpus | Transductive but label-free. This matches the SciFact open-corpus setting and is documented |
| **SciFact claim variants across the official split** | **Present in the official benchmark** (finding H-3) |

## 3. Findings

Severity scale: Critical means results would be invalid. High means results would be biased or misleading. Medium is a risk that requires operator action or disclosure. Low is minor.

### Critical

None confirmed.

### High (all fixed)

**H-1. Sentence-selection F1 counted sentences from abstracts the model labelled NEI.** In `evaluation/metrics.py::verification_counts`, every displayed sentence of every assessed abstract (3 per abstract) counted as a predicted rationale.
- **Impact.** The SciFact convention scores rationales only for abstracts with a non-NEI prediction. Under the old rule, sentence precision fell mechanically with reading budget: the agent reads up to 12 abstracts, single-pass reads 5. The RQ4 "evidence quality" comparison was therefore biased against the agent, whatever its actual quality.
- **Correction.** `sentences` now counts only abstracts with a directional label at or above the frozen threshold. The old quantity is kept as the diagnostic `sentences_all_assessed`.
- **Verification.** `test_sentence_f1_ignores_rationales_of_non_directional_abstracts`. The old code returns `(1, 5, 0)` and the fixed code returns `(1, 1, 0)`. Adding more NEI abstracts no longer changes the metric.

**H-2. The agent vs single-pass comparison was confounded by reading budget.** The agent may assess 12 abstracts across 3 rounds, while single-pass assesses 5.
- **Impact.** `agent − single` mixes "adaptive counter-evidence search" with "read more documents". On its own it cannot support a claim that the agentic policy helps.
- **Correction.** New condition `single_budget_matched` (`experiment.MATCHED_BUDGET`): one pass over the 12 top reranked abstracts, the agent's ceiling. New paired bootstraps: `agent_minus_single_budget_matched` and `single_budget_matched_minus_single`.
- **Verification.** `test_budget_matched_single_pass_reads_the_agent_ceiling` and `test_scifact_evaluation_runs_end_to_end_with_stub_models`.

**H-3. SciFact claim variants cross the official train/dev split.** 27 train claims are word-level variants (mostly negations) of dev claims that the project's 0.92 near-duplicate rule does not remove. 26 of them cite the same abstract, often with the opposite label. Examples:
- T172 "Basophils *promote* disease development in … SLE" (SUPPORT) vs D171 "Basophils *counteract* …" (CONTRADICT).
- T500 "Headaches are correlated with cognitive impairment" vs D501 "… are *not* correlated …".

More broadly, 272 of 809 train claims share a linked abstract with some dev claim. Similarity forms a continuum with no clean threshold.
- **Impact.** This is inherent to the official SciFact split and to all published SciFact dev results. It still means the final verifier has seen the same evidence abstract with a near-identical claim, which can inflate or distort final scores.
- **Correction.** Removing all overlapping training claims would discard about a third of the training data and break comparability with the official protocol, so I did not do that. Instead, evaluation adds `verification_document_disjoint`: every condition is re-scored on final claims whose linked abstracts appear in no training or validation claim. The report and notebook print this subset. The protocol now states it.
- **Verification.** `test_document_disjoint_subset_excludes_claims_sharing_training_abstracts` and the end-to-end stub test.

**H-4. STANDARD under-trained the SciFact heads and the BiLSTM baseline.** One `epochs: 2` budget applied to every model.
- For the verifier that is 1,640 pairs at an effective batch of 24, about **138 optimizer steps in total**, with the 244-example CONTRADICT class most at risk of collapsing.
- For the BiLSTM (trained from scratch at learning rate 1e-3), 2 epochs is far from convergence. That would unfairly handicap the baseline in the SciBERT comparisons.
- Early stopping (`patience: 2`) could never trigger.
- **Correction.** A new per-family `epochs_by_kind` replaces the single value (`experiment.training_config`). STANDARD uses roles 2, bilstm 8, verification 8, ranking 4, with `patience: 3`, so validation macro-F1 early stopping now governs selection. Bootstrap draws went from 500 to 2,000 for more stable percentile tails (a few minutes of CPU).
- **Cost.** The added epochs fall on small datasets: 1,640 verifier pairs, 6,009 ranker pairs, and two very small BiLSTMs. SciBERT role training (the dominant cost) is unchanged. Wall time has not been measured; see the checklist for how to measure it.
- **Verification.** `test_profiles_give_each_family_a_validated_epoch_budget`.

### Medium

**M-1 (fixed). Checkpoints were never pruned.** Each SciBERT epoch file holds weights plus AdamW state, about 1.3 GB. STANDARD would have kept about 22 GB. `Checkpoints.save` now deletes generations other than `last` and `best`, after the index commit, so a crash can only leave extra files and never lose a referenced one. Covered by `test_checkpoints_keep_only_last_and_best_generations`; the resume test still passes.

**M-2 (operator). Git cannot be used as-is.** `.git` is owned by the `CodexSandboxOffline` account, so every plain `git` command fails with "dubious ownership". There are no commits yet. See the checklist for the two ways to resolve this.

**M-3 (operator). The tested environment is not the pinned environment.** My tests ran on the user-level Python 3.11.0 with torch 2.11.0+cu128, transformers 5.9.0, numpy 1.26.2, and scikit-learn 1.6.0. `requirements.txt` and `setup.ps1` pin torch 2.7.1, transformers 4.53.3, and numpy 2.2.6. `reportlab`, `streamlit`, and `ipykernel` are absent from the user-level Python, so PDF rendering, the demo, and nbconvert execution were **not** exercised. Re-run pytest inside `.venv` after setup.

**M-4 (disclosed). Verifier threshold domain shift.** The threshold and temperature are fitted on validation *pairs* built from gold rationales and weak negatives. They are then applied to retrieved top-3 sentences at claim level. This is validation-only and leak-free, but it may not be optimal end-to-end. It is not changed, because end-to-end threshold tuning would need a new validation retrieval pass and the deadline does not allow it.

**M-5 (disclosed). Abstention and NEI share one label.** A conflict-triggered abstention is scored as an NEI prediction, so it counts as correct for gold-NEI claims. `coverage` and `conflicting_signals` are reported next to F1. Interpret agent F1 together with them.

**M-6 (disclosed). STANDARD PubMed uses 2,500 of 190,654 training abstracts (1.3%).** This is a legitimate controlled study of the context effect at fixed data. Absolute scores will be below full-data literature values and must not be presented as comparable to them.

**M-7 (operator). Code freeze.** The experiment signature hashes every `src/papersentry/*.py` except `report.py`, `figures.py`, and `__main__.py`. Any edit to another source file after STANDARD training starts invalidates every checkpoint ("Incompatible checkpoint signature"). Freeze the code before `run`.

**M-8 (disclosed). The agent's stopping and query rules are heuristics.** Follow-up queries depend on the provisional label: SUPPORT leads to a search for null or contrary findings, CONTRADICT to a search for supporting findings, NEI to a keyword or BM25 strategy. The agent stops on opposing confident signals, on the document budget, or when candidates run out. These are real data-dependent decisions, but they are lexical templates, not learned policies. There is no early stop when evidence converges. Opposing predictions trigger abstention with the wording "opposing model signals" in the demo, report, and notebook, never "proven disagreement".

### Low

- **L-1.** The TF-IDF role baseline is target-only. Context ablations exist only for the BiLSTM and SciBERT (the README wording is accurate for neural models).
- **L-2.** `demo/app.py` catches `OSError`, `RuntimeError`, and `ValueError`. A malformed `selection.json` (`KeyError`) would surface as a Streamlit traceback.
- **L-3.** The PubMed near-duplicate audit is approximate (bucketed by minimum hash, capped at 24 per bucket). It is disclosed as incomplete recall.
- **L-4.** Evaluation inference runs in FP32 at the training batch size (12). It is correct but slower than necessary. Left unchanged to avoid numeric drift.
- **L-5.** A single training seed is used. Intervals exclude seed variance, and the report says so.
- **L-6.** The notebook and the EDA cell describe label counts of the final split. This is descriptive only; no decision depends on it.

### Verified correct (no change needed)

- **ContextBiLSTM.** Tensors go from `(B, 3, W)` to `(3B, W)`, then packed. The final forward and backward states give `(3B, 2H)`, which is masked for empty neighbours, reshaped to `(B, 6H)`, and concatenated with position: `6H+1 = 385`, matching the head.
- **Transformers.** The tokenizer pair handles attention masks and padding. Labels are int64. Cross-entropy uses `reduction="sum"` divided by the true accumulation-group size, which is correct for the last partial group. The BF16 autocast on the RTX 3070 Ti keeps the GradScaler disabled. Gradients are clipped at 1.0. The schedule is linear warmup (10%) then linear decay, stepping once per optimizer step.
- **Resume.** Per-epoch seeding, DataLoader generator seeding, and restoring optimizer, scheduler, and scaler state reproduce uninterrupted training bit-exactly on CPU (existing test). Checkpoints are SHA-256-verified and loaded with `weights_only=True`.
- **BM25 and RRF.** BM25 uses the Lucene IDF `log1p((N−n+0.5)/(n+0.5))` and the standard k1/b saturation. RRF uses `Σ 1/(60+rank)` with deterministic tie-breaks. Dense retrieval uses masked mean pooling and L2 normalisation (correct for all-MiniLM-L6-v2).
- **Metrics.** Accuracy, macro P/R/F1, support-weighted F1, the confusion matrix, 10-bin ECE, multiclass Brier, NLL, Recall/Precision/MRR/nDCG@K (binary relevance, ideal DCG over min(K,|rel|)), joint label plus complete-rationale scoring, and selective risk curves.
- **Bootstrap.** Cluster bootstrap over whole PubMed abstracts (exact duplicates merged) and over SciFact claim components (shared documents or near-identical text), with common draws for paired deltas and percentile intervals. The resampling units are appropriate.
- **Integrated Gradients.** Mask-token baseline, trapezoidal rule, completeness residual reported, single-token occlusion, and size-matched seeded random deletion control. Human rationales are stored separately from model attributions.
- **Archive extraction.** The whole member table is validated before writing. Links and devices are rejected, as are Windows reserved names and traversal. Size caps apply. Only allow-listed members are extracted.
- **Report gating.** `build_report` refuses SMOKE and refuses any run without a completed, hash-verified `results.json` (existing test). Every table and figure is read from `results.json` and the prediction files.
- **Notebook.** Zero stored outputs, so nothing is fabricated. Every result cell is guarded by `if results:` and reads verified artifacts. The source cells display the repository implementation through `inspect`. The test suite executes every code cell and fails if training starts.
- **CLI.** All runbook commands (`assets`, `doctor`, `prepare`, `run`, `report`) exist in `__main__.py`.

## 4. Changes made

| ID | File | Exact correction |
|---|---|---|
| H-1 | `src/papersentry/evaluation/metrics.py` | `verification_counts`: rationale sentences come only from directional, above-threshold abstracts; adds `sentences_all_assessed` |
| H-2 | `src/papersentry/experiment.py` | `MATCHED_BUDGET`; `single_budget_matched` condition; two new paired comparisons |
| H-3 | `src/papersentry/experiment.py` | `document_disjoint()`; `verification_document_disjoint` in results |
| H-4 | `src/papersentry/experiment.py`, `configs/profiles.json` | `training_config()` applies `epochs_by_kind`; STANDARD/EXTENDED epochs, patience 3, bootstrap 2,000 |
| M-1 | `src/papersentry/training/checkpoint.py` | Prune epoch files other than `last`/`best` after the index commit |
| Report | `src/papersentry/evaluation/report.py` | States the sentence-F1 convention and matched control; prints the document-disjoint table |
| Notebook | `notebooks/PaperSentry_Research.ipynb` | §17 and §22 text; ablation table adds `single_budget_matched` and the disjoint subset (still 0 outputs) |
| Release | `.gitignore` | Global patterns for weights, checkpoints, arrays, archives, `*.jsonl` |
| Tests | `tests/test_audit_regressions.py`, `tests/test_research.py` | 6 new tests; one expected dict extended with the new diagnostic key |
| Docs | `docs/*` | This audit, the pre-training checklist, and updates to the status, runbook, and protocol |

## 5. Tests executed

All runs used the user-level Python 3.11.0 with `scripts/env.ps1` caches. Command: `python -m pytest` (`-q`/`-rA`), then `python -m ruff check .`.

| Run | Collected | Passed | Failed | Skipped | Warnings | Exit |
|---|---|---|---|---|---|---|
| Baseline, before changes (`-W default`) | 24 | 24 | 0 | 0 | 5 | 0 |
| After changes (`-W default`) | 30 | 30 | 0 | 0 | 5 | 0 |
| After changes (plain `python -m pytest`) | 30 | 30 | 0 | 0 | 15 instances of the same 5 | 0 |

All warnings come from third-party code: pyparsing deprecations raised inside matplotlib, and SWIG `__module__` deprecations. None come from PaperSentry.
| Ruff, before and after | — | All checks passed | — | — | — | 0 |

Not executed: SMOKE or STANDARD runs, setup, model download, PDF build, Streamlit demo, and nbconvert execution. These need the pinned environment and model snapshots.

## 6. GitHub release readiness

- `git add --dry-run .` selects 46 files, all source, configuration, docs, tests, or the output-free notebook. The largest is 41 KB.
- No archives, processed data, model weights, checkpoints, artifacts, `.venv`, caches, or PDFs are included.
- A token-pattern scan (GitHub, Hugging Face, OpenAI, AWS, private keys) found nothing.
- `gh` 2.97.0 is authenticated as `Mahmoud-Maher-Elsaid` with `repo` scope.
- Blockers before the first commit: the git ownership issue (M-2) and the operator's approval of the repository name.
- After the notebook is executed it will contain SciFact and PubMed text in its outputs. Keep the repository **private** (see the PubMed licensing note in `DATASET_PROVENANCE.md`).
- No remote repository was created and nothing was pushed.

## Data attribution (added 2026-12-20)

The SciFact claim quoted in this audit comes from SciFact (Wadden et al., 2020, EMNLP; https://github.com/allenai/scifact), licensed CC BY-NC 2.0, and is reproduced for non-commercial academic use with attribution. PubMed 200k RCT: Dernoncourt and Lee (2017), IJCNLP. See `docs/final/DATASET_PROVENANCE.md`.
