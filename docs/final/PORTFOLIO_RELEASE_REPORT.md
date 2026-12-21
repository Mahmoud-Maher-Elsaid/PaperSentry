# Portfolio release report: PaperSentry v1.1 and FINAL_JRV on the Hugging Face Hub (D-062)

**Date:** 2026-12-21.

**Starting point:** `main` was at 73ed96458ac8f1c98b26306ef24abcae176bb2fb, equal to `origin/main`. The tag
`v1.0-submission` was at commit f96614f (tag object 402617d).

**Branch:** `portfolio-v1.1`.

**Published model:** https://huggingface.co/Mahmoud-Maher1210/papersentry-final-jrv at revision
`9e66e9d6b9fbc29817b722af068674106453ae56` (CC BY-NC 4.0).

**Rules kept:**
- No retraining, recalibration, threshold, k or temperature change, rescoring, or reserve access.
- No reserve ID, text, label or per-claim output is published.
- `pipeline.py` is unchanged.
- No tag was moved, no history was rewritten, and nothing was force-pushed.

## Acceptance criteria

| | Criterion | Status | Evidence |
|---|---|---|---|
| A1 | G1: rights verified from primary sources; licence decision documented; no blocker | **MET** | [MODEL_RELEASE_RIGHTS.md](MODEL_RELEASE_RIGHTS.md) |
| A2 | G2: tensor-identical export; identical logits and decisions on 50 development claims; saved demo outputs reproduced | **MET** | [MODEL_EQUIVALENCE_REPORT.md](MODEL_EQUIVALENCE_REPORT.md) |
| A3 | G3: model card complete; metrics equal `summary.json`; no reserve data, paths, e-mails or secrets | **MET** | `tools/model_release/model_card.py --check`: 135 numbers, all source values; 0 leak findings |
| A4 | G4: public Hub repository at a pinned revision; anonymous download; hashes match both manifests | **MET** | 12/12 files, no token, empty cache; `test_hub_files_match_manifest_online` passed |
| A5 | Fresh clone works: downloads, hashes, retrieval, Streamlit, demo claims, tests | **MET** | [TESTING_REPORT.md](TESTING_REPORT.md), section "Portfolio release v1.1" |
| A6 | Ledger unchanged apart from D-050; consistency passes; `pipeline.py` verification unchanged | **MET** | Ledger compare accepted (below); consistency OK; `git diff` of `pipeline.py` empty |
| A7 | About and topics; release on the verified merge commit with 6 hash-verified assets; `v1.0-submission` unchanged | recorded after the release (follow-up commit) | — |
| A8 | Git: normal merge, local = remote, merged branches deleted, no secrets or large files | recorded after the merge (follow-up commit) | — |

## Verification checklist

- [x] Starting `main` SHA recorded; ledger BEFORE saved (594 fingerprints, accepted against the original with the
  D-050 exception only).
- [x] Checkpoint contents listed: 203 float32 tensors, 439,686,160 bytes; no optimizer, scheduler or RNG state; all
  strings scanned (only key names and `cuda:0`).
- [x] Training splits recorded: 658 claims from the official SciFact train split; no dev or test claims. The
  contamination warning is in the card.
- [x] Licences verified from primary sources: base model, data, tokenizer and retriever.
- [x] MODEL_RELEASE_RIGHTS.md written; G1 passed.
- [x] Bundle built; MANIFEST.json complete (11 files, plus MANIFEST.json itself in the public manifest).
- [x] Tensor equality proven; logits and decisions equal on 50 claims × top-5 (250 pairs), CPU and CUDA.
- [x] Saved demo outputs reproduced (notebook: 4 claims; Streamlit-check claims 12, 28, 32);
  MODEL_EQUIVALENCE_REPORT.md written; G2 passed.
- [x] Model card written; metric check and privacy scan passed; G3 passed.
- [x] Private Hub upload; revision 9e66e9d6 recorded; private download: 12/12 hashes verified.
- [x] PUBLIC_MODEL_MANIFEST.json, download_model.py, download_scifact.py, the demo's public-bundle mode and the tests
  added.
- [x] The official SciFact archive is byte-identical to the project's copy (SHA-256 11c62128…).
- [x] Rebuilt retrieval reproduces the frozen top-20 (50/50 claims, CPU and CUDA). The dense vectors differ by at most
  2.5 × 10⁻⁷ (GPU vs CPU float32), which changes no ranking.
- [x] Hub repository made public; anonymous download hashes verified; G4 passed.
- [x] Fresh-clone walkthrough passed (A5).
- [x] Documentation and decision log updated (README, THIRD_PARTY_NOTICES, TESTING_REPORT, SUBMISSION_CHECKLIST,
  D-062).
- [x] Ledger AFTER equals BEFORE (except D-050); consistency check passed.
- [ ] Commit reviewed, pushed and merged; local = remote; merged branches deleted (follow-up commit).
- [ ] About and topics set (follow-up commit).
- [ ] Tag `v1.1-portfolio` created on the verified merge commit; release published; 6 assets attached and
  hash-verified; `v1.0-submission` untouched (follow-up commit).

## Ledger

`.tmp/portfolio/ledger_check.py` reads `scripts/phase2_ledger.py` and writes only under `.tmp/`.
- **Before:** 594 files.
- **After:** 0 changed, 0 missing, 0 added.
- The decision log and RUN_LOG are append-only.
- Against the original Phase 2 ledger, only `v3/runs/FINAL_JRV/status.txt` differs; the D-050 exception covers it.
- The D-052 and D-056 checks are OK.

Before this release began, the D-060 merge had left CRLF line endings in the worktree copies of the decision log and
RUN_LOG (`core.autocrlf=true`). Their content was unchanged, but the D-052/D-056 byte-prefix checks failed. The exact
LF bytes were restored from git; all 42 affected files differed only by CRLF. Since then, checkouts and merges use
`core.autocrlf=false`.

## Not done, and why

- **`scripts/setup.ps1` was not run** in the fresh clone. It installs packages, and no install was approved; the
  existing project interpreter was used. A brand-new virtual environment was therefore not tested.
- **`scripts/phase2_independent_verify.py` was not run.** It rescores the reserve.
- **Two V2 tests still fail in a fresh clone.** They need local data, and `v2/` is frozen. This is documented.
- **The voyage cannot be rebuilt from a fresh clone.** It needs the git-ignored STANDARD results file. Its
  verification passes locally (20/20).
- **`hf_xet` is not installed**, so the Hub falls back to plain HTTP downloads. This works and was verified.
