# PaperSentry V2: independent audit

**Auditor:** Claude (independent review, requested by the project operator)
**Date:** 17 December 2026, Cairo time
**Scope:** every file under `v2/` (README, config, `run.py`, `src/papersentry_v2/*`, tests) and the STANDARD modules it reuses.
**Constraints:** nothing was installed or downloaded, no GPU training ran, and the official final split was not evaluated. The only model computation was a CPU Integrated Gradients check on three internal validation claims, using the frozen STANDARD verifier.

## Decision

**GO.** V2 can train without affecting the completed STANDARD submission. Two confirmed defects were fixed in V2 only, each with a regression test. No final-set leakage was found.

## 1. STANDARD reference unchanged

| Check | Result |
|---|---|
| Experiment fingerprint recomputed from current code, data, config and model assets | `c283c5785db6102d8ad8a5ebdfc9f850d8f804aad02660946f4c20af295e60c1` (matches) |
| `selection.json` hash recorded in `results.json` | matches |
| `pubmed.jsonl`, `scifact.jsonl`, `attribution.json` hashes | match |
| 6 neural `best` checkpoints: selection record = index `best`, file SHA-256, signature | all match |
| 2 classical joblib hashes | match |
| 7 processed data files | match |
| `configs/profiles.json` STANDARD block equals recorded config | equal |
| Tracked-file changes | none; `git status` showed only `?? v2/` before this commit |

V2 reads STANDARD artifacts but never writes to them. `context.open_run` refuses to continue if the STANDARD results, selection or data-manifest hashes change. Output: `v2/audit/outputs/standard_integrity.txt`.

## 2. Optimisation and early stopping (`training.py`)

| Item | Implementation | Verdict |
|---|---|---|
| Epoch ceiling | `max_epochs` 100, validated as 1–100 in `context.config` | correct |
| Early stopping | patience 5; an epoch counts toward patience unless macro-F1 beats the anchor by at least `min_delta` (0.001) | correct |
| Best checkpoint | tracks the true maximum separately from the patience anchor, so small gains still update `best` | correct, tested |
| Optimizer | AdamW at lr 1.8e-5; weight decay 0.02 on tensors with ndim > 1, none on biases or LayerNorm | correct |
| Dropout | `hidden_dropout_prob` and `classifier_dropout` 0.2; attention dropout stays at the SciBERT default of 0.1 | correct |
| Gradient clipping | norm 1.0, applied after `scaler.unscale_`; a non-finite gradient raises in BF16 | correct |
| Label smoothing | 0.05 for PubMed training loss only; validation NLL is unsmoothed; SciFact uses hard labels | correct |
| Loss weighting | per-group sum of weighted losses divided by the group's weight sum, so it is a weighted mean under accumulation | correct |
| Scheduler step | skipped when the FP16 scaler reduces its scale; always steps in BF16 | correct |
| Restoration | `restore()` loads `best` through the SHA-256-verified `Checkpoints.load` | correct |

## 3. Warmup and cosine schedule against the real budget

Warmup lasts half an epoch, followed by a cosine decay over **12 epochs** down to a 10% floor. The horizon is fixed at 12 epochs and is independent of the 100-epoch ceiling.

- **PubMed:** 12,000 abstracts take about 21 min per epoch, so the budget allows 12–16 epochs. The cosine decay completes within the budget, which is appropriate.
- **SciFact verifier and ranker:** they are likely to early-stop around epochs 6–10, while the learning rate is still at 50–85% of its peak. STANDARD's verifier peaked at epoch 3. This is acceptable because the true best checkpoint is restored, but these heads will not be fully annealed.

**Not a defect.** Report the stopping epochs.

## 4. Budget, interruption and resume (`budget.py`, `training.fit`)

- **Ledger:** charged seconds accumulate across resumes in `training_budget.json`.
- **Cutoff:** must include an explicit UTC offset; it is checked at every batch and inference microbatch.
- **New epochs:** an epoch starts only if at least 1.05 × the median of the last three epoch times remains.
- **Interrupted epochs:** a `BudgetExpired` during an epoch or its diagnostics discards that epoch. `Checkpoints.save` is atomic (temporary file, fsync, rename, index) and prunes everything except `last` and `best`.
- **Resume state:** restores model, optimizer, LambdaLR, scaler and early-stop state. Each epoch reseeds Python, NumPy, Torch and CUDA, and the data order comes from `seed + epoch + 1`. The CPU test shows resume is bit-identical to an uninterrupted run.
- **Determinism:** `use_deterministic_algorithms(warn_only=True)` with `CUBLAS_WORKSPACE_CONFIG` set makes GPU runs deterministic on a best-effort basis, not guaranteed.
- **Caveat:** the budget limit is the `--budget-minutes` value of the current invocation. Resume with the same value.
- **Phase caps:** SciFact phases may use up to 12% (verifier) and 18% (ranker) of the remaining budget, about 108 min. The planner assumes only 20 min. In the worst case PubMed would get about 11 epochs, which the budget guard enforces safely.

## 5. Hard-negative mining (`inputs.py`): CPU audit on real data

Output: `v2/audit/outputs/v2_mining_audit.txt`.

| Quantity | Value |
|---|---|
| Fit / internal-validation claims | 619 / 156 |
| Documents linked to training claims; overlap with validation; overlap with final | 432; 0; 127 |
| Mined unjudged documents | 1,238 (2,467 ranker sentences at weight 0.20) |
| Mined documents outside the training-linked pool | **0** |
| Mined documents linked to a near-duplicate or variant training claim | 1, and **0** where it is that variant's gold evidence |
| Near-duplicate filter skips | 0 |
| Mined examples given a verifier target | **0** (ranker only) |
| Internal validation mining | none (`training=False`) |

**No final-set leakage.** Mining searches only documents linked to training claims and uses only training-claim annotations. 358 mined documents are also cited by final claims. No final label is used, and STANDARD already trained on these texts, so this is reported for transparency only. The low weight (0.20) limits the cost of mislabelling unjudged evidence.

Supervision sizes:

| Model | Split | Examples | Labels |
|---|---|---|---|
| Verifier | fit | 1,748 | NEI 257, SUPPORT 1,004, CONTRADICT 487 |
| Verifier | validation | 229 | NEI 56, SUPPORT 105, CONTRADICT 68 |
| Ranker | fit | 5,950 | — |
| Ranker | validation | 831 | — |

## 6. Calibration and agent stopping use internal validation only

- **Temperatures:** `calibrate` fits them on the internal SciFact validation pairs (rebuilt with the same seed as training) and on PubMed dev.
- **Agent policy:** `select_policy` scores a fixed grid of 72 combinations (confidence × margin × relevance × early-agreement sources) on the 156 internal validation claims only.
- **Frozen afterwards:** the selection and checkpoint references are written to `selection.json`, and training is then blocked.
- **Optimistic validation:** the same validation set also chooses the checkpoints, so validation numbers are optimistic and are labelled descriptive.

## 7. Integrated Gradients (`attribution.py`)

**Numerics.**
- Gauss–Legendre nodes on [−1, 1] are mapped to [0, 1] with weights × 0.5.
- Gradients are accumulated in float64. Only nonspecial tokens are masked in the reference.
- The path runs over word embeddings, with position and segment embeddings added by the model.
- The target is the argmax logit. The model is in eval mode and autocast is off.

**Gates.** Token values are emitted only if both conditions hold at the same resolution:
- completeness: |residual| ≤ 0.001 + 1% of the endpoint difference;
- stability: the L1 change from the previous resolution is ≤ 0.001 + 2% of the L1 norm.

Resolution doubles from 16 to 256 nodes. Otherwise only diagnostics are emitted.

**Independent CPU check** (frozen STANDARD verifier, internal validation claims, oracle rationale; output in `v2/audit/outputs/ig_check_cpu.txt`):

| Claim | Status | Nodes | Residual | Endpoint difference |
|---|---|---|---|---|
| 306 | converged | 256 | −0.00766 | 3.110 |
| 52 | converged | 256 | 0.01820 | 1.943 |
| 22 | quadrature limit, **attributions withheld** | 256 | 0.00047 (completeness passed, stability failed) | 2.894 |

The gates behave as designed. Convergence needs the maximum resolution, and claim 22 is `explain`'s default choice. Report every attempt, including failed ones. A new test covers a non-zero baseline analytically.

## 8. Runtime and GPU memory (RTX 3070 Ti Laptop, 8 GiB)

STANDARD measured a peak reserved memory of 2.97 GiB for contextual SciBERT, 3.07 GiB for the verifier and 4.38 GiB for the ranker. V2 keeps batch 12 and maximum length 192, so memory is feasible. Checkpoints use at most about 8.6 GiB (3 models × 2 generations × 1.23 GiB, plus one transient file), and 507 GB are free.

| Stage | Estimate |
|---|---|
| prepare | 3–5 min |
| verifier | 4–8 min (about 25 s per epoch) |
| ranker | 7–20 min (about 50 s per epoch) |
| PubMed, 12,000 abstracts (about 139k sentences) | about 21 min per epoch (18.5 min training + about 2.4 min validation, probe and checkpoint); 12–16 epochs |
| **train total** | **about 5.2–6.0 h** (360 min cap) |
| calibrate | 10–15 min |
| explain | under 2 min |
| exploratory evaluate | 10–15 min |

The planner's 24 min per epoch is conservative.

## 9. Containment

`run.py` redirects the following into `v2/.cache`: TEMP/TMP, Hugging Face, Torch, CUDA, Matplotlib, XDG, joblib, pip and IPython. It forces offline Hugging Face access.

All run writes go through `contained()`, which rejects any path that escapes V2 or is redirected. The dense index is cached under the run folder. The audit's own scripts and outputs are in `v2/audit/`.

## 10–11. STANDARD validity and exploratory labelling

- `evaluate` requires `--exploratory`.
- It writes `exploratory_started.json` before touching the final split. Training and calibration then refuse to run, and the selection is frozen.
- Outputs carry the explicit label "Exploratory follow-up on the previously evaluated official split; no independent confirmation."
- They stay under `v2/runs/<id>/`.

## 12. Git exclusions

`git check-ignore` confirms that the following are ignored:
- under `v2/runs/**`: checkpoints, prepared data, dense index, logs, selection and explanations;
- `v2/.cache/**`.

The root `.gitignore` also ignores `*.pt`, `*.npy`, `*.jsonl`, archives and model binaries. To publish V2 summary JSON later, add the specific small files with `git add -f`.

## Confirmed defects fixed (V2 only)

1. **Exploratory document-disjoint subset used a different definition from STANDARD** (`workflow.py`).
   - V2 excluded documents linked only to *training* claims. STANDARD also excludes documents linked to *validation* claims, which V2 uses for checkpoint choice, temperatures and policy gates.
   - On the frozen data the old rule admitted 158 claims instead of STANDARD's 124, so 34 of them were not unseen.
   - Fix: `document_disjoint()` on train + validation, with the definition text recorded, and both agent and single-pass metrics.
   - Tests: synthetic case, and the 124-claim match on frozen data.
2. **Run fingerprint bound presentation-only STANDARD files** (`context.py`).
   - `source_fingerprints()` hashed `report.py`, `figures.py` and `__main__.py`. V2 never imports them, and STANDARD's fingerprint excludes them.
   - Finishing the STANDARD report would therefore have blocked resume, calibration and evaluation of an in-progress V2 run.
   - Fix: exclude the same three files. Test added.
3. **Test gap:** added a non-zero-baseline analytic IG test.

No run had been prepared, so the fingerprint change invalidates nothing.

## Scientific risks to report (not defects)

- **Train/inference mismatch for the verifier.** It learns NEI only from documents cited by evidence-absent claims (about 15% of fit pairs). At inference most assessed documents are retrieved, irrelevant abstracts. The relevance and margin gates tuned on validation are the mitigation.
- **Noisy selection.** The SciFact validation set is small (229 verifier pairs, 831 ranker pairs, versus STANDARD's 393 and 1,483), and the same set selects checkpoints, temperatures and policy. Expect noisy selection and optimistic validation.
- **Single seed.** Any comparison with STANDARD on the final split is exploratory, because that split has already been seen.

## Test and lint results

| Suite | Result |
|---|---|
| V2 (`v2/tests`) | **14 passed** (10 original + 4 audit regressions) |
| Root (`tests`) | **30 passed** |
| Ruff (`ruff check --no-cache`) | **All checks passed** |

## Operator commands

```powershell
Set-Location 'F:\AI\Ran_Project\PaperSentry'
$V2Python = '.\.venv\Scripts\python.exe'
$V2Run = 'followup-01'
& $V2Python -B v2/run.py plan --budget-minutes 360
& $V2Python -B v2/run.py prepare --run-id $V2Run --budget-minutes 360
& $V2Python -B v2/run.py train --run-id $V2Run --budget-minutes 360 --stop-at '2026-12-18T20:00:00+02:00'
# Interrupted (exit 75 or 130): rerun the identical train command, then:
& $V2Python -B v2/run.py status --run-id $V2Run
& $V2Python -B v2/run.py calibrate --run-id $V2Run --stop-at '2026-12-18T20:30:00+02:00'
& $V2Python -B v2/run.py explain --run-id $V2Run
& $V2Python -B v2/run.py explain --run-id $V2Run --claim-id 306
# Optional and exploratory only:
& $V2Python -B v2/run.py evaluate --run-id $V2Run --exploratory --stop-at '2026-12-18T21:00:00+02:00'
```

While a run is in progress, do not edit `v2/src` or `src/papersentry`, except the STANDARD `report.py`, `figures.py` and `__main__.py`.

## Reproducing this audit

These scripts are read-only and write only to stdout. Run them from the project root with the project interpreter.

```powershell
$env:HF_HUB_OFFLINE = '1'; $env:CUDA_VISIBLE_DEVICES = ''
& .\.venv\Scripts\python.exe -B v2/audit/scripts/integrity.py     # STANDARD fingerprint and hashes
& .\.venv\Scripts\python.exe -B v2/audit/scripts/recompute.py     # STANDARD metrics from predictions
& .\.venv\Scripts\python.exe -B v2/audit/scripts/mining_audit.py  # V2 supervision and mining leakage
& .\.venv\Scripts\python.exe -B v2/audit/scripts/ig_check.py 306 22 52  # CPU IG gates
```
