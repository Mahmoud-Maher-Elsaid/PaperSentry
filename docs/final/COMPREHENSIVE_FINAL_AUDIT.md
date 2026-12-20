# PaperSentry — Comprehensive Final Audit (Phase 3)

Date: 2026-12-20 · Results bundle `run_id 551eab8ed5566b58` · Student: Mahmoud Maher (231000814), Natural Language Processing.

**Who did this audit.** An AI assistant (Claude) ran it under the operator's instructions. It is **not a human review**. Every PASS below rests on a command or a file that anyone can re-run or re-read. Where something could not be checked, the audit says so.

**Ground rules kept during the audit:**
- No model was retrained, recalibrated or re-thresholded.
- The sealed reserve was not reopened, and no new reserve predictions were made.
- Reserve metrics were checked only from the saved, hash-verified records.
- No frozen artifact was modified, moved or restored from git.
- Commands that execute project code redirected the heartbeat and logs into `.tmp/phase3/`. The frozen heartbeat `v3/runs/FINAL_JRV/status.txt` stayed at SHA-256 `a380a7ee…` throughout.

Result key: **PASS** = checked and correct · **ISSUE** = a defect (severity in §9) · **N/A** = does not apply · **NOT VERIFIABLE** = cannot be checked from this machine or repository (reason given).

---

## 1. Verdict

**GO, with documented limitations.** Every mandatory requirement that can be identified from the repository has evidence (see the matrix in §8). Incident D-056 (line endings of the append-only `v3/DECISION_LOG.md` rewritten by an in-place edit; text unchanged) was resolved by the operator-approved, hash-pinned exception D-058 after showing that only CR bytes were removed. The Phase 3 ledger and `-Stage verify` both pass (§12).

- **Fixed in this phase:** one genuine wording defect. The submission stated that "no paired CI against E1 was computed", but such CIs exist and had been independently verified. The text and every generated artifact were corrected (D-054).
- **Open items that cannot be fixed by packaging:**
  - The `v1.0-submission` tag is dated **19 Dec 2026, 18:32 (+02:00)**. That is after the deadline written in `docs/PROJECT_PLAN.md` (18 Dec 2026, 22:00 Cairo time).
  - **No demonstration video** exists in the repository.
  - No original lecturer instructions file is in the repository, so the requirement list in §8 is reconstructed from the project's own documents.

Because of these three items, **this audit does not claim full compliance with the lecturer's brief**. It does claim that every requirement it could identify has evidence.

---

## 2. Section A — Data

| # | What was checked | How | Result | Evidence |
|---|---|---|---|---|
| A1 | PubMed 200k RCT sample sizes: 2,500 abstracts each for train, validation and final | Fresh recount, `scripts/phase3_audit_recompute.py` | PASS | `v3/results/FINAL_JRV/phase3/AUDIT_RECOMPUTE.json` → `leakage.pubmed_abstracts` |
| A2 | PubMed PMID overlap between splits | Set intersection on PMIDs in the same script | PASS (0 overlap) | same file, `checks` |
| A3 | SciFact pool and reserve sizes: 658 pool + 117 reserve = 775 (809 official train − 34 removed for sharing documents with STANDARD evaluation claims) | Reserve IDs read from the seal registry (IDs only, `seal.sealed_ids`); pool from the fold files | PASS | `AUDIT_RECOMPUTE.json` → `leakage` |
| A4 | Pool and reserve are disjoint; every fold claim is in the pool | Set operations on IDs | PASS (overlap 0; 658 fold claims) | same |
| A5 | Grouped folds: 416 Protocol A groups; no group split across folds | Recount from the fold assignment | PASS | same, `checks` |
| A6 | Reserve opened exactly once, after the freeze | Access marker vs `FREEZE_MANIFEST.json` time | PASS (1 access, after freeze) | `v3/protocol/access/scifact-internal-reserve.json`, `v3/results/FINAL_JRV/phase2/verify.json` |
| A7 | Reserve predictions unchanged since scoring | SHA-256 vs `reserve/predictions_record.json` | PASS | `phase2/verify.json` (`reserve_predictions_hash_ok`) |
| A8 | No dataset, claim set, abstract file, weights or checkpoint is tracked by git | `git ls-files` scan by extension and path during staging review (§13) | PASS | §13 |
| A9 | Licensing and attribution of the SciFact examples shown in the voyage (CC BY-NC 2.0) | Read the report's reference list | PASS | Voyage → Report → References |
| A10 | PubMed models trained on a sample (2,500 of 190,654 training abstracts) | Read the config and results | ISSUE (limitation, Low) | §9 L-2 |

## 3. Section B — Architecture and training

| # | What was checked | How | Result | Evidence |
|---|---|---|---|---|
| B1 | FINAL_JRV parameter counts: encoder 109,918,464; label head 2,307 (768→3); rationale head 769 (768→1); total 109,921,540 | CPU load of the frozen checkpoint, count of `numel` | PASS | `tools/voyage/recorded_inference.json` → `facts` |
| B2 | Architecture: 12 layers, 12 heads, hidden size 768, vocabulary 31,090, max_len 512 | Model config read at load time | PASS | same |
| B3 | The frozen checkpoint reproduces saved scores on CPU | C1 fold-0 inference on 7 saved windows | PASS (max logit difference 0.0098; argmax 7/7) | `recorded_inference.json` → `cpu_reproduction` |
| B4 | Plan A decision: k = 3, τ_label = 0.34, τ_rat = 0.3, T = 1.1161; fixed 6 epochs (median of CV best epochs [6, 5, 9, 7, 2]) | Read `FREEZE_MANIFEST.json` and the summary | PASS | voyage stations 14–15 (RECORDED badges with SHA-256) |
| B5 | Whole-sentence windowing: no gold rationale sentence lost | Recount over 461 evidence abstracts | PASS (838 covered, 0 lost, 103 multi-window) | `AUDIT_RECOMPUTE.json` → `windowing` |
| B6 | Training ran with micro-batch 16 × 1; the config lists 8 × 2 | Compared config with `validate.json`'s probe rule | ISSUE (documentation, Low): same effective batch of 16, chosen by the documented probe rule | §9 L-5 |
| B7 | E1_CAL fitted temperature = 20.0 (the upper limit of the search range) in every fold | Read `E1_CAL/validity.json` | ISSUE (limitation, Low) | §9 L-6 |
| B8 | Screening: the C0 ablation (no rationale loss) had a higher inner F1 (0.5957) than the chosen C1 (0.5714) | Read `screening.json` | ISSUE (interpretation, Low): C1 was chosen by the pre-registered rule; this is disclosed | §9 L-7 |
| B9 | Training used one seed (231000814) | Config | ISSUE (limitation, Medium) | §9 L-1 |
| B10 | STANDARD models: TF-IDF (1–2-grams, min_df 2, ≤ 80,000 features, sublinear tf; scikit-learn defaults smooth_idf=True, L2 norm) + LogisticRegression (max_iter 300); BiLSTM (embedding 96, hidden 64, previous/next sentence + relative position); SciBERT-Context (target paired with "prev [SEP] next") | Read `src/papersentry/models/classical.py` and the configs | PASS | voyage stations 6–8, code snippets with file:line |

## 4. Section C — Evaluation recomputation

| # | What was checked | How | Result | Evidence |
|---|---|---|---|---|
| C1 | PubMed accuracy, macro and per-class F1 for all 5 models, recomputed from saved predictions | Fresh code (imports no evaluation module) | PASS | `AUDIT_RECOMPUTE.json` (153/153 checks OK) |
| C2 | CV mean outer F1: FINAL_JRV 0.4804, E1_CAL 0.4307, E1 0.2329 | Recomputed per fold from `predictions_outer.jsonl` | PASS | same |
| C3 | The voyage's JavaScript decision rule (`aggregate_abstract`) reproduces every recorded outer-fold F1 and the mean exactly (|Δ| < 1e-12; correct and predicted counts equal) | node v24, decision block extracted from `app.js` | PASS (5/5 folds; mean 0.4804318159446813) | `tools/voyage/verify_report.json` |
| C4 | Reserve: P 0.5088, R 0.3580, F1 0.4203 [0.3053, 0.5390]; Δ vs E1_CAL −0.0607 [−0.1652, 0.0439]; Δ vs E1 +0.1526 [0.0443, 0.2677] | Phase 2 independent verification (315/315 MATCH), checked again in this phase | PASS | `phase2/INDEPENDENT_VERIFICATION.md`; verify stage rerun (§12) |
| C5 | CV paired Δ vs E1_CAL 0.0496 [0.0052, 0.0925] and vs E1 0.2482 [0.2048, 0.2891] | Same | PASS | same |
| C6 | Statement "no paired CI against E1 was computed" in the README, LIMITATIONS, report, notebook and demo page | Compared text with the verified records (C4, C5) | **ISSUE → FIXED** (D-054) | §10 |
| C7 | Agent claim macro-F1: agent 0.5022, budget-matched 0.4932, single 0.4956; paired CIs include 0 | Recomputed from `artifacts/predictions/standard/scifact.jsonl`; independent bootstrap (seed 20261220): [−0.0075, 0.0235] and [−0.0031, 0.0249] | PASS (no significant improvement, as claimed) | `AUDIT_RECOMPUTE.json` → `agent` |
| C8 | Official SciFact scorer | Not available offline. Metrics were re-implemented twice and cross-checked | NOT VERIFIABLE (offline) | §11 |
| C9 | Every RECORDED number in the voyage re-resolves from its source file, and every source file matches its embedded SHA-256 | `tools/voyage/verify_voyage.py` (independent resolver) | PASS (276 metrics, 69 sources, 145 rendered tokens) | `tools/voyage/verify_report.json` |

## 5. Section D — Agentic AI (bonus)

| # | What was checked | How | Result | Evidence |
|---|---|---|---|---|
| D1 | Autonomous decisions, multi-step retrieval, counter-evidence search, adaptive follow-up queries, tool use, confidence-based abstention, action traces | Read `src/papersentry/agents/workflow.py` and the saved traces | PASS | executed `notebooks/PaperSentry_Agentic_Supplement.ipynb` (0 errors); voyage station 17 replays 3 saved traces |
| D2 | Budget defaults: initial 5, max 12 documents, pool 12, ≤ 3 rounds | Read from code (AST) | PASS | voyage (RECORDED, `op: ast`) |
| D3 | Traces match the reported counts: stop reasons document_budget 295 and conflicting_model_signals 5; 146 answered, 154 abstained | Recount from the saved traces | PASS | `AUDIT_RECOMPUTE.json` → `agent.trace` |
| D4 | Evaluated against a budget-matched single pass | Results file | PASS; no improvement claimed | C7 |
| D5 | Agent evaluated only with STANDARD models, not FINAL_JRV | Read the code and docs | ISSUE (limitation, Low): disclosed | §9 L-8 |

## 6. Section E — Submission materials

| # | What was checked | How | Result | Evidence |
|---|---|---|---|---|
| E1 | Final notebook and agentic supplement executed with 0 errors | `notebooks/notebook_check.json` after regeneration | PASS (59 cells / 14 figures; 21 cells / 2 figures) | same |
| E2 | PDF report regenerated; root and `docs/final` copies byte-identical | Rendered and opened page 1; `cmp` | PASS (15 pages) | `PaperSentry_Final_Report.pdf` |
| E3 | README results table generated from summary.json; cross-artifact consistency | `scripts/phase2_consistency.py` | PASS (exit 0) | `phase2/CONSISTENCY_REPORT.json` |
| E4 | Streamlit demo | Headless run, HTTP check | see §12 | `APP_CHECKS` evidence in §12 |
| E5 | Interactive Evidence Voyage: one offline file < 6 MB; self-test; screenshots; offline run | `verify_voyage.py`, headless Edge `#selftest`, 72 screenshots, dead-proxy run | PASS (§12) | `docs/final/voyage_screenshots/`, `tools/voyage/verify_report.json` |
| E6 | Demonstration video | File search (`*.mp4`, `*.webm`, `*.mov`, `*.mkv`, `*.avi`) | **ISSUE (Missing)**: no video in the repository. None was created or claimed | §9 H-2 |
| E7 | Submission timing | `git for-each-ref refs/tags/v1.0-submission` | **ISSUE**: tag dated 2026-12-19 18:32 +02:00, after the 18 Dec 22:00 deadline in `docs/PROJECT_PLAN.md` | §9 H-1 |
| E8 | Discussion preparation | Removed at the operator's request after the first build (D-057): the voyage has Voyage, Explorer and Report modes only; the self-test checks that navigation has exactly these three | NOT APPLICABLE | voyage |

## 7. Section F — Hygiene

| # | What was checked | How | Result | Evidence |
|---|---|---|---|---|
| F1 | Frozen ledger: 594 fingerprints identical to Phase 3 BEFORE; append-only prefixes of RUN_LOG.md and DECISION_LOG.md intact; original-ledger check (D-050, D-052 exceptions) accepted | `scripts/phase3_ledger.py after` | PASS (exit 0): 594/594 fingerprints identical, RUN_LOG prefix intact; DECISION_LOG accepted via the D-056 exception (D-058: the 59d2a3c blob and the pinned D-058 baseline are both exact byte prefixes); original-ledger check accepted | `v3/results/FINAL_JRV/phase3/LEDGER_COMPARE.json`, `phase3/LEDGER_EXCEPTION_D056.json` |
| F2 | No reserve claim ID or reserve claim text in any new file | Seal IDs (IDs only) and 50-character claim prefixes held in memory; regex and substring scans | PASS (664 claim IDs in the voyage, overlap 0) | `verify_report.json`; staged-file scan (§13) |
| F3 | No absolute paths, e-mail addresses, tokens or network references in the voyage; CSP `default-src 'none'` | `verify_voyage.py` | PASS | same |
| F4 | Line-ending incidents (D-050 heartbeat, D-052 decision log) | Exceptions kept and pinned; staging uses per-command `core.autocrlf=input`. Regenerated files carry CRLF in the working tree and are normalised to LF in the repository, as for earlier commits | PASS | D-052; §13 |
| F5 | No frozen file restored from git, no global git setting changed, repository private | Command history; `gh repo view --json visibility` | PASS (§13) | §13 |

---

## 8. Requirement-by-requirement compliance matrix

**Source of requirements.** The original lecturer instructions are **not in the repository**. The rows below are reconstructed from `docs/PROJECT_PLAN.md`, `docs/EXPERIMENT_PROTOCOL.md`, the submission checklist and the operator's phase prompts. A requirement in the real brief that is missing here cannot be assessed (classification: *Not independently verifiable*).

| Requirement | Kind | Classification | Evidence |
|---|---|---|---|
| Load, validate and explore the datasets (EDA, label distributions) | Mandatory | Fully satisfied | Final notebook; `AUDIT_RECOMPUTE.json`; voyage station 3 |
| Text preprocessing: sentence segmentation, tokenisation, windowing, leakage-safe splits | Mandatory | Fully satisfied | A1–A5, B5 |
| Classical baseline (TF-IDF + logistic regression) | Mandatory | Fully satisfied | B10, C1 |
| Recurrent neural model (BiLSTM, with and without context) | Mandatory | Fully satisfied | B10, C1 |
| Transformer model fine-tuned (SciBERT; FINAL_JRV joint verifier) | Mandatory | Fully satisfied | B1–B4, C2–C5 |
| Retrieval (BM25, dense, hybrid RRF, reranking) evaluated with Recall@k | Mandatory | Fully satisfied | `artifacts/metrics/standard/results.json`; voyage stations 10–11 |
| Appropriate metrics, held-out evaluation and uncertainty (bootstrap CIs) | Mandatory | Fully satisfied | C1–C5, C7, A6–A7 |
| Model comparison and interpretation of results (including negative results) | Mandatory | Fully satisfied | report §§ results; voyage station 19; voyage Report mode |
| Explainability / error analysis | Mandatory | Partially satisfied | IG attributions saved; they did not converge with 24 steps (residual reported) — §9 L-9 |
| Executed notebook | Mandatory | Fully satisfied | E1 |
| Written report (PDF) | Mandatory | Fully satisfied | E2 |
| Working demo application | Mandatory | Fully satisfied | E4, §12 |
| Reproducibility (configs, seeds, commands, hashes) | Mandatory | Fully satisfied (single seed noted) | `docs/final/REPRODUCIBILITY.md`; F1; L-1 |
| Submission by the stated deadline | Mandatory | **Not satisfied as recorded** (tag after the plan's deadline); an extension or other submission channel cannot be verified | E7 |
| Demonstration video | Unknown whether required | **Missing** | E6 |
| Agentic AI component (bonus) | Bonus | Fully satisfied (implemented, demonstrated and evaluated; no improvement claimed) | D1–D4 |
| Interactive visual explanation for discussion (this phase) | Operator requirement | Fully satisfied | E5, §12 |
| Official SciFact scorer agreement | Quality | Not independently verifiable (offline) | C8 |
| Human review of results | Quality | Not independently verifiable (this audit is AI-assisted) | header |

## 9. Issues and severity

| ID | Severity | Issue | Status |
|---|---|---|---|
| H-1 | High (process) | `v1.0-submission` tagged 2026-12-19 18:32 +02:00, later than the 18 Dec 22:00 deadline in `docs/PROJECT_PLAN.md` | Open; cannot be fixed by packaging. The operator should check whether the deadline was extended |
| H-3 | High (integrity process) | Phase 3 `sed -i` typo fix rewrote CRLF line endings in `v3/DECISION_LOG.md`; D-052 byte baseline no longer a prefix; content unchanged | **Resolved** (D-056 → D-058): shown that only the 485 CR bytes were removed (commit 59d2a3c stores the D-052 baseline LF-normalised and is an exact byte prefix of the file); operator-approved exception, hash-pinned. Bytes not reconstructed, nothing restored from git |
| H-2 | High if a video is required | No demonstration video in the repository | Open; not created or claimed. The voyage's autoplay mode can be screen-recorded by the student |
| M-1 | Medium (wording) | "No paired CI against E1 was computed" contradicted the verified records | **Fixed** (D-054), §10 |
| L-1 | Medium (limitation) | One training seed; seed variance unknown | Disclosed |
| L-2 | Low | PubMed models trained on 2,500 of 190,654 abstracts | Disclosed |
| L-3 | Medium (finding) | FINAL_JRV's CV advantage over E1_CAL did not replicate on the reserve (Δ −0.0607, CI includes 0) | Disclosed in every artifact |
| L-4 | Low | Reserve of 117 claims gives wide intervals | Disclosed |
| L-5 | Low | Micro-batch 16×1 at run time vs 8×2 in the config (same effective batch, documented probe rule) | Disclosed here |
| L-6 | Low | E1_CAL temperature at the search limit (20.0) | Disclosed |
| L-7 | Low | C0 ablation inner F1 higher than C1 in screening | Disclosed |
| L-8 | Low | Agent evaluated only with STANDARD models | Disclosed |
| L-9 | Low | IG attributions not converged (24 steps) | Disclosed; the voyage shows the residual |
| L-10 | Low | Mined negatives are unjudged (possible label noise) | Disclosed |

## 10. Fixes made in this phase

| Decision | Fix | Files | Commit |
|---|---|---|---|
| D-053 | Phase 3 ledger (before/after) and exclusion of `v3/results/FINAL_JRV/phase3/` from the frozen set | `scripts/phase3_ledger.py`, `scripts/phase2_ledger.py` (exclusion and refactor; acceptance rules unchanged) | see branch `phase3-voyage-audit` |
| D-054 | E1-delta wording corrected; `summary.json` gains `cv_delta_vs_e1` and `reserve_delta_vs_e1` (+ CIs) read from existing verified records; README, LIMITATIONS, PDF, notebooks and the demo page regenerated by the existing post-run stages (collect → notebook → report) | `v3/src/final_jrv/collect.py`, `scripts/phase2_docs.py`, `scripts/build_report.py`, `scripts/build_notebook.py`, `demo/pages/1_FINAL_JRV.py` and regenerated outputs | same |
| D-055 | Interactive Evidence Voyage, its builder and verifier, the Phase 3 recomputation, and this audit | `PaperSentry_Interactive_Evidence_Voyage.html` (+ `docs/final` copy), `tools/voyage/`, `scripts/phase3_audit_recompute.py`, `docs/final/COMPREHENSIVE_FINAL_AUDIT.md`, screenshots | same |

**No number changed.** The run_id is still `551eab8ed5566b58`, and the regenerated `summary.json` differs only by the added Δ-vs-E1 fields.

## 11. What could not be verified, and why

- **Official SciFact scorer:** not available offline (`third_party/scifact_eval` is absent). Scorer equivalence rests on the two independent re-implementations.
- **Lecturer instructions:** not in the repository; the requirement list is reconstructed (§8).
- **Deadline extension:** no record in the repository.
- **Human review:** none recorded; this audit is AI-assisted.
- **GPU numerical identity:** CPU reproduction differs from saved GPU logits by at most 0.0098, with identical argmax. Bit-identity across devices is not expected and was not tested.
- **The 390 × 844 screenshots:** headless Edge enforces a minimum window width of about 504 px. These shots were therefore taken through a 390 × 844 iframe, a true 390-px layout viewport, and cropped. The self-test ran at 504 px.

## 12. Phase 3 test results

| Check | Command | Result |
|---|---|---|
| Voyage verifier | `.venv/Scripts/python.exe tools/voyage/verify_voyage.py` | 20/20 PASS (276 metrics, 69 sources, 145 rendered tokens, 18 figures byte-identical, node decision rule exact, reserve overlap 0, 2.41 MB) |
| In-page self-test | headless Edge `--dump-dom …#selftest` at 1440×900, 1024×768, 768×1024 and 504×844 (Edge's minimum headless width) | 46/46 each, 0 console errors or warnings |
| Offline run | same, with `--proxy-server=127.0.0.1:9` (dead proxy) | 46/46; CSP `default-src 'none'` |
| Screenshots | 9 views × 4 sizes × light/dark | 72 PNGs in `docs/final/voyage_screenshots/`, inspected; layout defects found were fixed (equation layout, explorer fit and labels, narrow header height, scene overlap) |
| Root suite | `python -m pytest tests -q -p no:cacheprovider -m "not slow" --basetemp=.tmp/phase3/pytest/root` | 30 passed |
| V2 suite | same for `v2/tests` | 26 passed |
| V3 suite (incl. FINAL_JRV, dry run) | same for `v3/tests` | 100 passed in 214.6 s |
| Phase 3 recomputation | `.venv/Scripts/python.exe scripts/phase3_audit_recompute.py` | 153/153 OK |
| Streamlit | `python -m streamlit run demo/pages/1_FINAL_JRV.py --server.headless true --server.port 8599` | HTTP 200, health `ok`; stopped by PID; port closed |
| Heartbeat | SHA-256 of `v3/runs/FINAL_JRV/status.txt` before and after every run | unchanged (a380a7ee…) |
| Ledger | `.venv/Scripts/python.exe scripts/phase3_ledger.py after` | **accepted** (exit 0): 594/594 identical; RUN_LOG prefix intact; DECISION_LOG via the D-056 exception (D-058) |
| `-Stage verify` | `powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage verify` | **exit 0**: pytest 26 passed; independent verification 315/315 MATCH; consistency OK; frozen ledger accepted (D-050 heartbeat; D-052 with the D-056 exception); reserve accessed once, after the freeze; reserve predictions hash OK; heartbeat `a380a7ee…` unchanged |

## 13. Git delivery

Delivered on branch `phase3-voyage-audit` (from `main`), merged into `main` with a normal merge commit. Staging used per-command `core.autocrlf=input`; the staged files were reviewed (no data, weights, reserve predictions, secrets or files over 50 MB). `v1.0-submission` → f96614f is untouched; no history was rewritten. Commit hashes are in the final delivery report.

## 14. Public-release review (2026-12-20)

| Check | How | Result |
|---|---|---|
| Credentials in history | `git grep` over all 16 commits for GitHub, Hugging Face, OpenAI/Anthropic, AWS and Google keys, private keys and password/token/secret assignments | PASS: only the scanner patterns themselves (`scripts/phase2_consistency.py`, `v3/src/final_jrv/orchestrate.py`) |
| Data, weights and checkpoints in history | every path ever committed (`git rev-list --objects --all`); largest blobs | PASS: no dataset file, `.pt`/`.bin`/`.safetensors`/archive or checkpoint was ever committed; largest blob 1.3 MB (notebook HTML) |
| Reserve | 109 reserve claim-text prefixes against every blob in history and the new deliverables; `reserve/predictions.jsonl` | PASS: 0 hits; predictions never committed. `v3/protocol/sealed.json` lists the reserve's SciFact claim **IDs** (public dataset IDs; the single confirmatory evaluation is complete) |
| PubMed 200k RCT text | 8-token prefixes of all 2.08 M PubMed RCT sentences against every blob and the voyage | PASS: the only hits are sentences of one SciFact corpus abstract (doc 21636085) that is also in PubMed RCT; shown as SciFact content |
| Dataset licences | `v3/protocol/licences.json`, Hugging Face dataset card | SciFact CC BY-NC 2.0: a few development claims and abstracts appear in the notebooks and the voyage, attributed in README, PDF report, both notebooks, the Streamlit pages and the voyage (non-commercial; attribution completed in D-059). PubMed 200k RCT: no licence found upstream; only aggregate metrics are published |
| Model licences | `licences.json`; SciBERT maintainers' statement | SciBERT Apache-2.0, MiniLM Apache-2.0 (recorded); no weights redistributed |
| Personal information | identities in all commits; e-mail and path scan over all blobs | Commit metadata carries the author's name and e-mail address (all 16 commits; cannot be changed without rewriting history). Files carry the student's name and registration number (intended for the submission). No other e-mail addresses, user paths or personal data in file contents |
| Release decision | operator | Repository kept **private** until the operator explicitly approves publishing the commit e-mail address and the registration number. New commits use the GitHub noreply address and no automatic co-author trailer (D-059) |

