# TESTING_REPORT (FINAL_JRV)

## Portfolio release v1.1 (D-062), 2026-12-21 (summary run_id 551eab8ed5566b58)

The frozen FINAL_JRV model was published on the Hugging Face Hub as `Mahmoud-Maher1210/papersentry-final-jrv` at
revision `9e66e9d6b9fbc29817b722af068674106453ae56`. Nothing was retrained, recalibrated or rescored, and the reserve
was not accessed. The heartbeat and the seal access record were hashed before and after: unchanged.

| Check | Result |
|---|---|
| Equivalence (`tools/model_release/equivalence.py`) | 203/203 tensors equal; tokenizer identical on 51,185 texts; 250/250 development claim-abstract pairs with bit-identical logits and rationale probabilities and equal decisions, on CPU and on CUDA; the 4 saved notebook demo claims reproduced |
| Model card check (`model_card.py --check`) | 135 numbers, all source values; 0 leak findings; no private strings |
| Private Hub upload | every file downloaded at the pinned revision equals MANIFEST.json (12/12) |
| Download path on the private copy | `scripts/download_model.py` and `download_scifact.py` verified every file; public-mode check OK |
| Anonymous download after publishing (no token, empty cache) | 12/12 files equal `models/PUBLIC_MODEL_MANIFEST.json`; `test_hub_files_match_manifest_online` passed; the card's `inference.py` example reproduces the frozen CPU decisions exactly |
| Official SciFact archive | byte-identical to the project's copy (SHA-256 11c62128…) |
| Rebuilt retrieval (fresh clone, CPU and CUDA) | 50/50 development claims: top-20 equal to the frozen pools |
| Fresh clone of the public GitHub repository (branch `portfolio-v1.1`, empty HF cache) | downloads 2 min 50 s (model) and 22 s (corpus and index, with GPU); every hash verified; public-mode check OK on CPU and CUDA |
| Streamlit in the fresh clone | AppTest: mode "verified public bundle" with revision; demo claims 12, 28, 32 display the frozen labels, confidences (91%, 98%, 94% for the top abstract) and rationales; headless HTTP 200 and health OK, stopped by PID. Clean clone before download: download button shown, 0 exceptions |
| Tests, fresh clone | root 34 passed (33 passed and 1 skipped before the download); V3 72 passed, 28 skipped; V2 15 passed, 9 skipped, 2 known data failures (frozen `v2/` tree) |
| Tests, local | root 34, V2 26, V3 100 passed |
| Links | 60 relative links, 0 broken; Hub model page and pinned card: HTTP 200 |
| Consistency, voyage, notebooks | consistency OK; voyage 20/20; both notebooks: 0 error outputs, 0 leak findings |
| Frozen ledger | see `docs/final/PORTFOLIO_RELEASE_REPORT.md` |

`scripts/phase2_independent_verify.py` was not run, because it rescores the reserve.

## Public release fixes (D-060), 2026-12-21 (summary run_id 551eab8ed5566b58)

No retraining, recalibration, rescoring or reserve access. Commands that execute project code wrote their temporary
files under `.tmp/`. The run heartbeat `v3/runs/FINAL_JRV/status.txt` and the seal access record were hashed before and
after: unchanged.

| Check | Command | Result |
|---|---|---|
| Frozen ledger (read-only) | `.tmp/release_fixes/ledger_check.py snapshot` before, `compare` after; reuses `scripts/phase2_ledger.py` without writing its records | **accepted**: 594 fingerprints, 0 changed / missing / added; DECISION_LOG and RUN_LOG append-only; against the original Phase 2 ledger only the D-050 heartbeat differs (covered); D-052 and D-056 checks OK |
| Root tests, local data | `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp=<.tmp> tests` | **30 passed** |
| V2 tests, local data | same, from `v2/` | **26 passed** |
| V3 tests, local data | same, from `v3/`, `-m "not slow"` | **100 passed** (the new local-data marks are no-ops when the data exist) |
| Root tests, fresh clone (no data, no weights) | same, in a clean clone of the branch | **30 passed** |
| V2 tests, fresh clone | same | 15 passed, 9 skipped, **2 failed** (`test_audit.py::test_disjoint_subset_matches_standard_definition_on_frozen_data`, `test_science.py::test_runtime_plan_reads_completed_reference_without_writing`: `data/processed/standard/` missing; `v2/` is frozen, so not marked) |
| V3 tests, fresh clone | same | **72 passed, 28 skipped**: 27 "requires local data: <path>" (data, model snapshots or the project venv) and 1 existing skip; 0 failed (before D-060: 10 failed, 17 errors) |
| Streamlit, fresh clone | `streamlit.testing` AppTest: render, then submit a claim | renders with the verified results; on submit, an error message naming `FINAL_A/calib.json` and `FINAL_A/best.pt` and linking to the README; 0 exceptions (before: uncaught `FileNotFoundError`) |
| Streamlit headless, fresh clone | `python -m streamlit run demo\pages\1_FINAL_JRV.py --server.headless true --server.port 8611` | HTTP 200, health ok; stopped by PID; port closed |
| Streamlit app checks, local | `scripts/phase2_app_checks.py` with its output redirected to `.tmp` | the 3 development claims' displayed decisions equal the evaluation-path reference; CPU-only pipeline equal; limitations panel from `summary.json` |
| Notebooks | `run_final.ps1 -Stage notebook` | 0 errors, 0 scan problems; code-cell outputs identical to the previous commit except the execution date (markdown changed: licences, PubMed subset) |
| PDF report | `run_final.ps1 -Stage report` | 15 pages, inspected as images: architecture figure no longer clipped, licence table, §15.2, §18 and §19 as intended; docs/final copy identical; metadata title, author, subject and date `D:20261221` |
| Voyage | `tools/voyage/build_voyage.py`, `verify_voyage.py`; headless Edge `#selftest` at 1440×900, 1024×768, 768×1024, 504×844 | **20/20** verify checks; self-test **46/46** at each size, 0 errors |
| Cross-artifact consistency | `scripts/phase2_consistency.py` | **OK** (numbers in every deliverable are `summary.json` values; the single allowed extra is the PubMed subset share, recomputed from its sources) |
| Links | relative Markdown links and anchors in a fresh clone | 54 checked, 0 broken |

Not run: `scripts/phase2_independent_verify.py` and `run_final.ps1 -Stage verify`, which calls it. Both rescore the
reserve through the seal API, which the release-fix rules exclude. No number changed: every result file is
fingerprinted in the ledger (identical), and the consistency check compares every deliverable with `summary.json`.

## Phase 3: interactive voyage and comprehensive audit, 2026-12-20 (summary run_id 551eab8ed5566b58)

No training, recalibration, threshold change or reserve access happened. Commands that execute project code redirected the heartbeat and logs to `.tmp/phase3/`. `v3/runs/FINAL_JRV/status.txt` stayed at SHA-256 a380a7ee… before and after every run.

| Check | Command | Result | Proof |
|---|---|---|---|
| Phase 3 recomputation (fresh code) | `.\.venv\Scripts\python.exe scripts\phase3_audit_recompute.py` | **153/153 OK**: PubMed metrics; agent metrics and traces (295/5 stop reasons, 146 answered); independent agent bootstrap (both CIs include 0); CV means; leakage (658 pool, 117 reserve, 416 groups, PMID overlap 0); windowing (838 gold sentences covered, 0 lost) | `v3/results/FINAL_JRV/phase3/AUDIT_RECOMPUTE.json` |
| Voyage verifier | `.\.venv\Scripts\python.exe tools\voyage\build_voyage.py; .\.venv\Scripts\python.exe tools\voyage\verify_voyage.py` | **20/20 PASS**: 276 metrics re-resolved; 69 source hashes; 145 rendered tokens; 18 original figures byte-identical; node reproduces all 5 outer-fold F1 exactly (mean 0.4804318159446813); reserve overlap 0; no paths, e-mails, secrets or network references; 2.41 MB | `tools/voyage/verify_report.json` |
| Voyage self-test | headless Edge (project-local profile in `.tmp/edge-profile`) `--dump-dom "…#selftest"` at 1440×900, 1024×768, 768×1024 and 504×844 | **46/46** at each size, 0 console errors or warnings | `<pre id="selftest-result">` output |
| Voyage offline | same, with `--proxy-server=127.0.0.1:9` | **46/46** | same |
| Voyage screenshots | headless Edge `--screenshot`; the 390×844 shots go through a 390×844 iframe, because headless Edge's minimum window width is about 504 px | 72 PNGs (9 views × 4 sizes × 2 themes), inspected; the defects found were fixed | `docs/final/voyage_screenshots/` |
| Root suite | `.\.venv\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider -m "not slow" --basetemp=.tmp\phase3\pytest\root` | **30 passed** | this section |
| V2 suite | same for `v2/tests` | **26 passed** | this section |
| V3 suite | same for `v3/tests` (includes FINAL_JRV and the miniature dry run) | **100 passed** in 214.6 s | this section |
| CPU reproduction of the frozen model | `tools/voyage/extract_recorded.py` (CPU, sandboxed) | max logit difference 0.0098 vs saved C1 fold-0 scores; argmax 7/7 | `tools/voyage/recorded_inference.json` |
| Streamlit headless | `.\.venv\Scripts\python.exe -m streamlit run demo\pages\1_FINAL_JRV.py --server.headless true --server.port 8599` | **HTTP 200**, health `ok`; stopped by PID; port closed | this section |
| Cross-artifact consistency | `.\.venv\Scripts\python.exe -B scripts\phase2_consistency.py` | **OK** (exit 0) after the D-054 regeneration | `phase2/CONSISTENCY_REPORT.json` |
| Phase 3 ledger | `.\.venv\Scripts\python.exe scripts\phase3_ledger.py after` | **accepted (exit 0)**: 594/594 fingerprints identical; RUN_LOG prefix intact; DECISION_LOG accepted via the author-approved D-056 exception (D-058) after a content-level proof that only CR bytes were removed | `v3/results/FINAL_JRV/phase3/LEDGER_COMPARE.json` |
| Verify stage | `powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage verify` | **exit 0**: pytest 26 passed; independent verification 315/315 MATCH; consistency OK; frozen ledger accepted; reserve accessed once after the freeze; heartbeat unchanged | `v3/results/FINAL_JRV/phase2/verify.json` |

---

## Phase 2: submission verification, 2026-12-19 (summary run_id 551eab8ed5566b58)

No training, recalibration or new reserve predictions happened in this phase. Every check below was run in this phase.

| Check | Command | Result | Proof |
|---|---|---|---|
| FINAL_JRV unit tests | `cd v3; ..\.venv\Scripts\python.exe -B -m pytest -q tests/final_jrv -m "not dryrun"` | **26 passed** (includes the 2 new tests: locked stages after completion, project-local kernelspec) | this section; `v3/results/FINAL_JRV/phase2/verify.json` |
| Miniature dry run | `... pytest -q tests/final_jrv -m dryrun` | **1 passed in 180.0 s** (scope: validate → evaluate, see D-049; asserts the real seal record is byte-identical) | this section |
| V3 suite | `... pytest -q tests --ignore=tests/final_jrv` | **73 passed** | this section |
| Independent verification | `.\.venv\Scripts\python.exe scripts\phase2_independent_verify.py` | **315 checks: 315 MATCH, 0 MISMATCH** (tolerance 1e-6) | `v3/results/FINAL_JRV/phase2/INDEPENDENT_VERIFICATION.md` |
| Official allenai scorer | n/a | **not available offline** (`third_party/scifact_eval` absent, nothing downloaded); equivalence evidence in the report, Section 16 | `INDEPENDENT_VERIFICATION.json` (`official_scorer`) |
| Notebook execution | `powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage notebook` | **0 errors, 14 figures, 56 cells, 0 unexecuted code cells, scan problems none**; HTML exported | `notebooks/notebook_check.json`, `notebooks/PaperSentry_Final.html` |
| PDF report | `powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage report` | **15 pages** (14 before the D-051 update; the new section 15 and the renumbered pages were re-inspected); each page rendered to PNG (`.tmp/pdf_pages`, Poppler pdftoppm) and inspected: no clipped text, tables or figures; run_id in the footer and PDF metadata; root and docs/final copies byte-identical | `PaperSentry_Final_Report.pdf` |
| Streamlit (a) AppTest | `.\.venv\Scripts\python.exe -B scripts\phase2_app_checks.py` | decisions shown by the app equal the evaluation-path decisions on 3 development claims; limitations panel shows the summary.json numbers; not-medical-advice notice present | `v3/results/FINAL_JRV/phase2/APP_CHECKS.json` |
| Streamlit (b) headless | `.\.venv\Scripts\python.exe -m streamlit run demo\pages\1_FINAL_JRV.py --server.headless true --server.port 8599` | **HTTP 200** on `/`, health `ok`; stopped by PID, port no longer listening | `APP_CHECKS.json` (`b_headless_http`) |
| Streamlit (c) CPU only | in `phase2_app_checks.py` | `Pipeline("cpu")` labels and rationales equal the reference on the 3 claims | `APP_CHECKS.json` (`c_cpu_only`) |
| Cross-artifact consistency | `.\.venv\Scripts\python.exe -B scripts\phase2_consistency.py` | **OK**: README block, notebook outputs, HTML, PDF text, generated docs and the Streamlit panel agree with summary.json, embed run_id 551eab8ed5566b58, are newer than the reserve scoring record, and contain no reserve IDs/text, user paths, emails or credential patterns | `v3/results/FINAL_JRV/phase2/CONSISTENCY_REPORT.json` |
| Verify stage (final) | `powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage verify` | **exit 0**: pytest 26 passed; independent verification 315/315 MATCH; consistency OK; notebook 0 errors / 14 figures; reserve accessed once, after the freeze; predictions hash OK; frozen ledger accepted | `v3/results/FINAL_JRV/phase2/verify.json` |
| Frozen-artifact ledger | `.\.venv\Scripts\python.exe scripts\phase2_ledger.py after` (run by verify) | 594 files compared: 593 identical, 0 missing, 0 added, decision log only appended (byte prefix until the v1.0 release checkout; since then the D-052 content check: the git versions at 67ab1da, fc7f17d and a9011c2, line endings normalised, are each a prefix of the current file, and the pinned D-052 baseline bytes are an exact prefix; a negative test showed an edited old line or changed old line endings are rejected). The only changed file is `v3/runs/FINAL_JRV/status.txt` (git-ignored run heartbeat), covered by the author-approved, hash-pinned exception (D-050). The original BEFORE/AFTER/COMPARE ledgers are unchanged (SHA-256 pinned) | `FROZEN_LEDGER_COMPARE.json` (original, `identical: false`), `LEDGER_EXCEPTION.json`, `LEDGER_EXCEPTION_D052.json`, `FROZEN_LEDGER_RECHECK_COMPARE.json` (`accepted: true`) |
| Full V3 tests (D-052 release) | `.\.venv\Scripts\python.exe -m pytest v3/tests -q -p no:cacheprovider -m "not slow"` | **100 passed** in 190.9 s; heartbeat byte-identical before and after | this section |
| Test isolation | FINAL_JRV suite and dry run, with SHA-256 of the heartbeat and seal before and after | heartbeat and seal record byte-identical after the fix (conftest autouse fixture; guard test redirects the heartbeat and run log) | D-050 |
| Agentic supplement (submission update, D-051) | `powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage notebook` | `notebooks/PaperSentry_Agentic_Supplement.ipynb` executed: **0 errors, 2 figures**. Live agent runs with the existing STANDARD models: **3 of 3 action traces identical to the saved traces**; 0 STANDARD test claims overlap the sealed reserve (IDs only). Its evaluation numbers match `artifacts/metrics/standard/results.json` (consistency check) | `notebooks/notebook_check.json` (`supplement`), `phase2/CONSISTENCY_REPORT.json` |
| Metric identity | direct check of 13 headline metrics in README, executed notebook outputs, PDF text and the rendered Streamlit panel | all 13 present and identical in all four; "did not replicate on the reserve" stated in each | this section |

---

## Phase 1 and preparation (historical record)

Command: `cd v3; ..\.venv\Scripts\python.exe -B -m pytest -v tests/final_jrv --basetemp=..\.tmp\pytest\final_jrv`. CUDA tests ran on an RTX 3070 Ti Laptop GPU.

| # (specification §4) | Test | What it proves |
|---|---|---|
| 1 | test_sep_indices_and_windows, test_rationale_targets_align_with_windows | Every recorded [SEP] index is a [SEP] token; windows cover every sentence exactly once; rationale targets line up with each window's sentences |
| 2 | test_label_mapping_round_trip | NEI/SUPPORT/CONTRADICT round trip, plus SciFact/FEVER alias strings |
| 3 | test_mined_negatives_never_gold_and_fold_safe, test_judged_and_mined_negatives_are_distinct | No evidence or group-linked abstract is mined; mining uses fit claims only; seeded sampling is deterministic; annotated and mined negatives are separate |
| 4 | test_split_disjointness_all_folds | fit / inner / outer / reserve are disjoint by claim and by group in all 5 folds (reserve IDs only) |
| 5 | test_scorer_matches_independent_reference_on_synthetic, test_e1_reproduction_and_scorer_on_saved_e1_predictions | The repository scorer equals an independent reference scorer (F1 to 1e-9); FINAL_JRV's E1 recomputation reproduces E1's stored counts exactly on all 5 folds. The official allenai script is not available offline. |
| 6 | test_decision_rule | τ_label, τ_rat, "label but no rationale → NEI", "directional never overrides NEI", at most 3 sentences |
| — | test_group_bootstrap_resamples_groups | The bootstrap resamples groups and is paired |
| 7 | test_resume_after_stop | A STOP during epoch 2 leaves last.pt at epoch 1 with the right optimiser step; resuming finishes epoch 2 and matches the uninterrupted run's loss (tolerance 5e-3) |
| 8 | test_tiny_overfit | 32 examples, 30 steps: the loss falls by at least 50% |
| 9 | test_reserve_guard, test_reserve_guard_hash_mismatch, test_only_reserve_eval_reads_reserve_labels | Refuses without a manifest, on a hash mismatch, and on a second run; there is no force or reopen mechanism; only reserve_eval reads reserve labels, and only after `seal.unseal` |
| 10 | test_notebook_inlined_sources_match_package | The inlined notebook sources are byte-identical to the package files |

| 11 (D-041) | test_window_labelling_rules, test_rationale_targets_align_with_windows | Window rules 1–4: a gold abstract whose rationale is only in window 2 gives window 1 = NEI (smoothing 0.1, weight 0.5, rule 2) and window 2 = the gold label (rule 1); annotated NEI → full-weight NEI; mined → NEI with smoothing 0.1 and rationale weight 0.5; every window of a sampled abstract is used |
| 12 (D-042) | test_aggregate_abstract_rules, test_decision_rule | NEI argmax never overridden; conflict counted, higher directional probability wins; rationale only from windows with the winning label; cap 3 by probability, returned in document order; NEI confidence = 1 − max directional; temperature applied first |
| 13 (D-041) | test_no_gold_rationale_lost_on_development_data | On the 658-claim development pool (no reserve), windows at max_len 512 keep every gold rationale sentence (0 lost) |
| 14 (D-043) | test_e1_cal_poisoned_outer_labels | Random outer-fold labels leave E1_CAL's T, τ_label, τ_rat and k byte-identical (and equal to the saved calib.json) while the outer F1 changes |
| 15 (D-044) | test_reserve_r1_reads_no_labels_and_r2_scores, test_reserve_r2_crash_then_rescore_and_no_repredict, test_reserve_refuses_new_predictions_after_opening, test_reserve_r1_refuses_without_manifest | Synthetic 6-claim reserve only. A spy shows no label accessor is called before predictions are hashed and recorded. A crash in R2 leaves a hash-verified file that is rescored, never re-predicted (logged). Tampered predictions are refused. New predictions after the seal opens are refused. No manifest means no unseal |
| 16 (§6) | test_miniature_dry_run_all_stages (marker `dryrun`) | Every `run_final` stage (validate → verify) runs end to end in a temporary MINI folder: 1 epoch, trimmed folds, synthetic reserve from fold-0 development claims, Tier 1 path forced, no git commit, real seal untouched; must finish in under 5 minutes |

Runs on 2026-12-19 (Preparation phase):

- `pytest -q tests/final_jrv -m "not dryrun"` → **24 passed**
- `pytest -q tests/final_jrv -m dryrun` → **1 passed in 194.9 s** (limit 300 s)
- `pytest -q tests --ignore=tests/final_jrv` (V3 suite) → **73 passed**

The existing V3 suite (`pytest -q tests --ignore=tests/final_jrv`) still passes: 73 passed.

## Actual output
```
test_sep_indices_and_windows PASSED   [  6%]
test_rationale_targets_align_with_windows PASSED [ 12%]
test_label_mapping_round_trip PASSED  [ 18%]
test_mined_negatives_never_gold_and_fold_safe PASSED [ 25%]
test_judged_and_mined_negatives_are_distinct PASSED [ 31%]
test_split_disjointness_all_folds PASSED [ 37%]
test_scorer_matches_independent_reference_on_synthetic PASSED [ 43%]
test_e1_reproduction_and_scorer_on_saved_e1_predictions PASSED [ 50%]
test_decision_rule PASSED             [ 56%]
test_group_bootstrap_resamples_groups PASSED [ 62%]
test_resume_after_stop PASSED         [ 68%]
test_tiny_overfit PASSED              [ 75%]
test_reserve_guard PASSED             [ 81%]
test_reserve_guard_hash_mismatch PASSED [ 87%]
test_only_reserve_eval_reads_reserve_labels PASSED [ 93%]
test_notebook_inlined_sources_match_package PASSED [100%]
============================= 16 passed in 32.63s =============================
```

## Smoke test (≤ 5 min GPU)
`final_jrv_run.py smoke`: fold 0, 40 fit claims, 207 training pairs, 1 epoch, max_len 512. Result: 55.4 ex/s, peak 3.46 GiB, wall time 12 s (`v3/results/FINAL_JRV/smoke.json`). The notebook, report and collect stages ran on partial results (E1 reference only). The Streamlit page passed a headless health check, and `Pipeline` plus Integrated Gradients ran on the smoke checkpoint with a test manifest.
