# Submission checklist (verified in Phase 2, summary run_id 551eab8ed5566b58)

- [x] `pytest tests/final_jrv` passes: 26 passed, dry run 1 passed; V3 suite 73 passed (`docs/final/TESTING_REPORT.md`)
- [x] Screening gate G1 decided and logged (`v3/results/FINAL_JRV/screening.json`): PASS
- [x] CV gate G2 decided and logged (`v3/results/FINAL_JRV/cv.json`): PASS on all 5 folds (no partial CV)
- [x] Exactly one system frozen (`v3/results/FINAL_JRV/FREEZE_MANIFEST.json`, commit 67ab1da, before the reserve was opened)
- [x] Reserve opened exactly once, after the freeze (`v3/protocol/access/scifact-internal-reserve.json`; `phase2/verify.json`)
- [x] Reserve metrics independently recomputed from the saved, hash-verified predictions (`v3/results/FINAL_JRV/phase2/INDEPENDENT_VERIFICATION.md`, 315/315 MATCH)
- [x] `v3/results/FINAL_JRV/final/summary.json` and figures (PNG + SVG) generated from verified files
- [x] Notebook executed with no errors; inlined sources match the package (`notebooks/notebook_check.json`, `test_notebook_inlined_sources_match_package`)
- [x] PDF rendered and every page visually checked: 14 pages (15 pages after the D-054 regeneration; page 1 re-checked) (`PaperSentry_Final_Report.pdf`, `docs/final/TESTING_REPORT.md`)
- [x] Streamlit app checked: AppTest, headless HTTP 200, CPU only (`v3/results/FINAL_JRV/phase2/APP_CHECKS.json`)
- [x] README results table generated from summary.json (`phase2/CONSISTENCY_REPORT.json`)
- [x] Cross-artifact consistency OK (`v3/results/FINAL_JRV/phase2/CONSISTENCY_REPORT.json`)
- [x] Frozen-artifact ledger: not identical in one git-ignored heartbeat file (`v3/runs/FINAL_JRV/status.txt`). The operator approved this exception, and it is hash-pinned (D-050, `phase2/LEDGER_EXCEPTION.json`). All other 593 fingerprints are identical, and the recheck is accepted (`phase2/FROZEN_LEDGER_RECHECK_COMPARE.json`)
- [x] `-Stage verify` exit 0 (`v3/results/FINAL_JRV/phase2/verify.json`)
- [x] Staged files reviewed (no data, reserve IDs/text, weights or secrets); committed, merged and tagged `v1.0-submission` on the private remote
- [x] Agentic component documented and demonstrated (submission update, D-051). The executed `notebooks/PaperSentry_Agentic_Supplement.ipynb` (+ HTML) covers autonomous decisions, multi-step retrieval, counter-evidence search, adaptive follow-up queries, tools, confidence-based abstention, action traces, the saved evaluation and the budget-matched single-pass comparison. It is linked from Section 23 of the final notebook, the README and Section 15 of the report. No agent improvement is claimed (paired CIs include 0)
- [x] PubMed 200k RCT classification highlighted as a separate task (SciBERT with context: accuracy and macro F1 printed from `artifacts/metrics/standard/results.json`) in the final notebook (Section 22), the supplement, the README and Section 15.2 of the report

## Phase 3 (2026-12-20)

- [x] E1 wording defect corrected and artifacts regenerated (D-054); consistency OK; run_id unchanged
- [x] Interactive Evidence Voyage built and verified: `verify_voyage.py` 20/20; self-test 46/46 at 4 sizes and offline; 72 screenshots (`docs/final/TESTING_REPORT.md`)
- [x] Comprehensive final audit written (`docs/final/COMPREHENSIVE_FINAL_AUDIT.md`); Phase 3 recomputation 153/153
- [x] Test suites pass: root 30, V2 26, V3 100; heartbeat unchanged
- [x] Phase 3 ledger accepted (D-056 resolved by the operator-approved exception D-058; `phase3/LEDGER_COMPARE.json`)
- [x] `-Stage verify` rerun: exit 0 (`phase2/verify.json`)
- [x] Phase 3 committed on `phase3-voyage-audit`, pushed and merged into `main`
- [ ] Demonstration video — **none exists** in the repository; not created or claimed
