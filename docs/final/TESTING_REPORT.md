# TESTING_REPORT (FINAL_JRV, Phase 1, 2026-12-19)

Command: `cd v3; ..\.venv\Scripts\python.exe -B -m pytest -v tests/final_jrv --basetemp=..\.tmp\pytest\final_jrv`. CUDA tests ran on an RTX 3070 Ti Laptop GPU.

| # (prompt §4) | Test | What it proves |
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
