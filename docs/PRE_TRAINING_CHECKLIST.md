# Pre-training checklist (STANDARD)

Work through the gates in order, in PowerShell from `F:\AI\Ran_Project\PaperSentry`. Do not start STANDARD `run` until gates 1–4 pass. Background for each item is in `docs/CLAUDE_INDEPENDENT_AUDIT.md`.

## Gate 0: Git ownership (needed only for commits; does not block training)

`.git` belongs to the Codex sandbox account, so plain `git` fails with "dubious ownership". Choose one option:

```powershell
# Option A: per command, changes nothing outside the project
git -c safe.directory=F:/AI/Ran_Project/PaperSentry status
# Option B: permanent; edits your user-level ~/.gitconfig (operator decision)
git config --global --add safe.directory F:/AI/Ran_Project/PaperSentry
```

## Gate 1: Pinned environment

```powershell
Set-Location 'F:\AI\Ran_Project\PaperSentry'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
. .\scripts\env.ps1
& $PaperSentryPython -m papersentry doctor
```

Pass criteria:
- `doctor` reports `"cuda": true`, the RTX 3070 Ti, and `"bf16": true`.
- `models/assets.json` exists and lists both `scientific` and `dense`.

## Gate 2: Tests in the pinned environment

```powershell
& $PaperSentryPython -m pytest -q
& $PaperSentryPython -m ruff check .
```

Pass criteria: 30 passed, 0 failed, and Ruff reports "All checks passed". The audit ran these tests only on the user-level Python, with torch 2.11 and transformers 5.9. This gate is the first run on the pinned torch 2.7.1 and transformers 4.53.3.

## Gate 3: SMOKE end to end

```powershell
& $PaperSentryPython -m papersentry --profile smoke prepare
& $PaperSentryPython -m papersentry --profile smoke run
```

Pass criteria:
- `artifacts/metrics/smoke/results.json` exists and the console prints `Completed SMOKE final evaluation`.
- `results.json` → `scifact.verification` contains `single_budget_matched`.
- `scifact.verification_document_disjoint.n_claims` is greater than 0.
- Each `artifacts/checkpoints/smoke/<model>/` folder holds at most 2 `epoch-*.pt` files.

SMOKE numbers are meaningless. They only prove the wiring.

## Gate 4: Before STANDARD `run`

- [ ] **Code freeze.** Do not edit `src/papersentry/**/*.py` from now until the report is built. Any edit (except `report.py`, `figures.py`, `__main__.py`) changes the experiment signature and invalidates every checkpoint.
- [ ] `nvidia-smi` shows less than 500 MiB used. Close browsers, games, and other GPU jobs.
- [ ] The laptop is on AC power with the high-performance power plan. Leave it lid-open or on a cooling pad. Thermal throttling slows training but does not affect correctness.
- [ ] Prepare STANDARD and check the audit numbers:

```powershell
& $PaperSentryPython -m papersentry --profile standard prepare
```

Expected values (verified independently by the audit):
- SciFact `official_counts` = train 809, dev 300, test 300.
- `internal_document_overlap` = 0.
- 34 entries in `removed_cross_final_claim_ids`.
- PubMed train `selected_abstracts` = 2500.
- Validation and final `selected_abstracts` = 2500 each, minus any exact or near exclusions. Final is the highest priority, so it keeps all 2,500.

## Gate 5: STANDARD run and monitoring

```powershell
& $PaperSentryPython -m papersentry --profile standard run
```

In a second PowerShell window:

```powershell
nvidia-smi -l 10
Get-Content artifacts\logs\standard\operations.log -Wait -Tail 20
```

- Training order: tfidf → bilstm_context → bilstm_target → scibert_context → scibert_target → classical → verifier → ranker. Final evaluation follows.
- **Measure the time instead of guessing.** The first `scibert_context epoch 1 | ... examples/s` line gives the throughput. PubMed STANDARD has about 29,000 training sentences per epoch, so epoch time ≈ 29,000 / examples-per-second, plus validation on about 28,900 sentences.
- Expected memory: SciBERT-base with AdamW, BF16 autocast, batch 12, at most 192 tokens. This is a design estimate of roughly 3–5 GiB, well under 8 GiB. `peak_reserved_gpu_bytes` in `history.json` records the actual value.
- **If CUDA runs out of memory:** stop the run, set `"batch": 8, "accumulate": 3` for `standard` in `configs/profiles.json` (the effective batch stays 24), move `artifacts/checkpoints/standard` and `artifacts/metrics/standard` to an archive folder, then rerun. Changing the batch invalidates the checkpoint signature by design.
- **If the run is interrupted:** rerun the same `run` command. It resumes from the last committed epoch of the current model.

## Gate 6: After STANDARD

```powershell
& $PaperSentryPython -m papersentry --profile standard report
& $PaperSentryPython -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/PaperSentry_Research.ipynb
New-Item -ItemType Directory -Force artifacts/figures/standard/report_render
pdftoppm -r 120 -png reports/PaperSentry_Technical_Report.pdf artifacts/figures/standard/report_render/page
& $PaperSentryPython -m streamlit run demo/app.py
```

Scientific reading rules for the write-up:
- [ ] Claim the agent helps only if `agent_minus_single_budget_matched` has a 95% interval that excludes 0. `agent_minus_single` alone also reflects reading more documents.
- [ ] Report the document-disjoint subset next to the full-dev SciFact numbers. If the two differ noticeably, say that claim-variant overlap in the official split inflates the full-dev figure.
- [ ] Read agent claim F1 together with `coverage` and `conflicting_signals`, because conflict abstention is scored as NEI.
- [ ] Do not compare PubMed scores with full-data literature: STANDARD trains on 2,500 abstracts.
- [ ] Describe opposing predictions as "opposing model signals requiring expert review", never as established scientific disagreement.
- [ ] Every number in the PDF and notebook must come from `artifacts/metrics/standard/results.json`. The report prints its SHA-256.
