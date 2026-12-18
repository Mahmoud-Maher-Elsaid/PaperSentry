# PaperSentry V3: E1 final training readiness

**Date:** 2026-12-18. **Base commit:** `f64005e` plus the R6 work described here.

## Verdict: E1 is NOT ready to run

**One external blocker remains: the human grouping audit.**

- The 50 grouping pairs need verdicts from a human team member. An AI proposal exists, but it is not a human annotation; it is stored separately and can never be imported.
- Until those verdicts exist, the Protocol A/B folds stay provisional (`final: false`), and `run.py train` refuses to start E1.
- This was verified on the real repository: the command exits with `PermissionError: E1 is not ready: folds_A_final_and_balanced; folds_B_final_and_intact; grouping_audit_complete; …`.

**Everything that does not need human approval is done:**
- The trainer, evaluation and statistics are implemented.
- An independent review was carried out; every defect it found is fixed and has a regression test.
- All test suites pass.
- Smoke runs completed on the GPU, and the measurements below come from them.

**No experiment has been trained.** Smoke runs (2 capped epochs, fold 0 only) check the code path; their accuracy numbers are not results and are not reported as such.

---

## 1. Final research decisions

| Decision | Record |
|---|---|
| Grouping threshold stays at **τ = 0.65** (project lead) | DECISION_LOG D-029 |
| Item 10 of the grouping audit is **UNSURE**, not YES (project lead). Under the AI proposal, bin 0.60–0.65 then has 2 YES, below the D-017 trigger of 3, so the proposal supports keeping 0.65 | D-029 |
| AI verdicts are **never** written to `human_overlapping`. The AI proposal (`audits/private/grouping.ai_proposed.csv`, git-ignored) is kept unchanged, including its original "yes (medium)" for item 10 | D-029 |
| The binding outcome is the **human** audit through the pre-registered D-017 rule. If the human finds ≥ 3 overlaps in a below-threshold bin, τ is lowered (more merging), overriding 0.65. Leakage protection is never weakened to avoid this | D-017, D-029 |
| UNSURE completes an item but never counts towards lowering τ | `protocol.confirm_grouping` |
| B0 reproduces the V2 recipe exactly; a V2-parity defect in the B0 ranker supervision was found and fixed | D-030, D-031 |
| Pipeline, temperature and component reuse pre-registered before any result | D-032 |
| Statistics: out-of-fold pooling per seed; paired bootstrap over Protocol A claim groups **and** seeds; 3 primary comparisons and the E6 composition rule pre-registered | D-033, D-036 |
| E5 is pointwise (pairwise deferred to E5b); E2 defined, with its class-balance property disclosed | D-034, D-035 |

## 2. Implemented architecture (all in `v3/src/papersentry_v3/`)

| Module | Role |
|---|---|
| `review.py` | Blind offline HTML review page: no scores, strata or AI suggestions, fixed shuffled order. The import validates the reviewer's CSV, refuses AI-proposal files, writes only the verdict and notes columns, re-verifies identifiers on a staged copy, replaces the sheet atomically and writes a provenance record. Also computes human–AI agreement (Cohen's κ) |
| `experiments.py` | Frozen registry: `BASE` hyperparameters (= V2 followup-01), B0 components, E1–E5 deltas, which component each experiment trains or reuses, configuration and component digests |
| `data.py` | Per-fold data: outer held-out / fit / inner split (Protocol A groups, reserve excluded), verifier and ranker sets, E2 retrieval-realistic NEI, E4 human-verified contradictions |
| `supervision.py` | Sentence statuses and ranker policies (`v2_reference` = V2; `exclude_unlabeled`) |
| `trainer.py` | Monitor (early stopping), class weights, LR schedule, epoch loop, resumable checkpoints, overfitting diagnostics, `fit` / `load` |
| `precision.py` | fp32-vs-bf16 numerical check; bf16 allowed only with a passing record for this exact environment |
| `evaluate.py` | Held-out verifier evaluation (temperature fitted on inner claims), ranker recall@3, end-to-end pipeline scored with the original SciFact scorer |
| `runs.py` | Preparation record, gates, gated training over folds × seeds, component reuse with identity proof, `unit.json` reproducibility records, status |
| `stats.py` | Results aggregation; paired two-level bootstrap comparisons |
| `gpu.py` | `nvidia-smi` sampler (utilisation, memory, temperature, power every 5 s) |
| `retrieval.py` | Frozen STANDARD hybrid index (BM25 + MiniLM), cached in `v3/.cache/index` |

**Output layout** (all git-ignored):
- Each unit writes to `v3/runs/<exp>/fold-<f>/seed-<s>/`:
  - `{verifier,ranker}/report.json`, `best_weights.pt` and `supervision.json`;
  - `evaluation.json` (IDs, labels, logits and per-claim counts only);
  - `unit.json`.
- Experiment-level files go to `v3/runs/<exp>/`: `train.log`, `experiment.json`, `invocations.jsonl` and `results_<seeds>.json`.
- Comparisons go to `v3/runs/comparisons/`.

## 3. Training configuration (B0 = E1; `experiments.BASE`)

| Setting | Value | Justification |
|---|---|---|
| Encoder | SciBERT scivocab-uncased, revision `24f92d32…`, SHA-256-verified | Same as V2/STANDARD; offline |
| Epoch ceiling | 100 (a ceiling, never a target) | Brief; early stopping decides |
| Early stopping | patience 5, min_delta 0.001, best checkpoint restored | Brief; V2 semantics |
| Selection metric | verifier: inner macro-F1 (E3: inner NLL); ranker: inner macro-F1 (E5: recall@3) | Pre-registered per experiment |
| Optimiser | AdamW, lr 1.8e-5; weight decay 0.02 on weight matrices only (no decay on biases or LayerNorm) | V2-validated; within the usual 0.01–0.1 BERT range |
| Schedule | linear warmup over 0.5 epoch, then cosine decay to 10% over 12 epochs, held at 10% afterwards | V2 |
| Regularisation | dropout 0.2; gradient clipping at norm 1.0 (non-finite gradient = error) | V2 |
| Batch | 12 × gradient accumulation 2; max length 192 | Fits 8 GB with margin (peak 4.3 GiB measured) |
| Class imbalance | sqrt-inverse effective-frequency weights clipped to [0.65, 1.65] (V2); E3: inverse, clipped to [0.5, 3.0]; loss normalised by the group's summed weights | V2 / RC2 |
| Precision | bf16 autocast for the forward pass; fp32 loss and fp32 evaluation; only after the check passes (§4) | Measured |
| Seeds | initial 231000814–816 (3); shortlisted adds 817–818 (5) | `config.json`, pre-registered |
| Determinism | `CUBLAS_WORKSPACE_CONFIG=:4096:8`; deterministic algorithms requested (`warn_only`); SeedSequence-derived epoch and data seeds | Review A1 |

## 4. Early stopping, selection and overfitting design

- **Monitor:** tracks the true best value and epoch (strict improvement; ties keep the earlier epoch). Patience counts epochs without an improvement of at least `min_delta` against a separate anchor. Direction-aware, so NLL selection uses min. NaN raises an error.
- **Every epoch logs:**
  - weighted training loss;
  - inner-validation NLL and macro-F1 (plus recall@3 for the ranker);
  - a training probe built like validation (NLL and F1);
  - train − validation F1 and validation − train NLL gaps;
  - learning rate, throughput and peak VRAM;
  - GPU utilisation, temperature and power.
- **Each report** records:
  - the selected epoch and its value, and why training stopped (`early_stopping` or `epoch_ceiling`);
  - the epoch with minimum validation NLL;
  - a flag when the selected epoch comes after the NLL minimum (the RC4 pattern);
  - the overfitting onset epoch;
  - the gaps at the selected epoch.
- **Restore and resume:**
  - The best epoch's weights are restored from an atomic, SHA-256-verified checkpoint.
  - Resume restores model, optimiser, scheduler, monitor and history, and epoch seeding replays the same data order.
  - A signature over job, hyperparameters, options, seed, precision and exact data refuses to resume, or to return, a run whose configuration changed.
  - Tested: an interrupted and resumed run reproduces the uninterrupted loss history.
- **Mixed-precision check** (`protocol/precision_check.json`):
  - Method: fp32 vs bf16 forward on 48 real fold-0 pairs, then 10 AdamW steps from identical weights with dropout off.
  - First version failed: 7.7% loss deviation. The cause was dropout masks drawn differently by the bf16 and fp32 kernels, not numerics. The check was corrected (D-031).
  - **Result:** max |Δlogit| 0.0049 (tolerance 0.10); argmax agreement 1.0 (≥ 0.95); loss deviation 0.03% (≤ 5%); fp32 repeat 0.0%; all values finite. bf16 passes for this GPU, torch and SciBERT revision; any change falls back to fp32.

## 5. Leakage safeguards

| Risk | Safeguard | Verified by |
|---|---|---|
| Held-out claims in training, selection or calibration | Outer split by Protocol A groups; inner split by groups inside fit claims; temperature fitted on inner claims only; threshold and k are pre-registered constants | Test `test_fold_partitions_are_disjoint…` (claims and groups disjoint, 658 pool claims); independent review measured 0 overlap in all 5 folds |
| Sealed internal reserve (117) | `training_pool()` excludes it and raises if unsealed; folds digest checked against groups | Tests; review |
| Final SciFact dev / SciFact-Open labels | Never read: dev is gated by `EXPLORATORY_ACCESS`; no V3 code path opens it | `sealed.json` hash unchanged (`279dbd34…`) |
| Paraphrase or negation evidence used as NEI (E2) | Abstracts linked to any claim of the same group excluded | Regression test; fold-0 smoke: 10 skipped |
| Mining from held-out abstracts | Mining index built from fit-linked abstracts only; held-out-linked hits counted | Review |
| Stale or reused components from other folds | Reuse recomputes the signature on current data; results keyed by fold identity, precision and index; stats refuse mixed identities | Regression tests (review A2) |
| AI verdicts entering the official audit | Import refuses AI-proposal files; `confirm-grouping` requires `review-import` provenance matching the current sheet hash; folds become final only through `confirm-grouping` | Regression tests (review A7) |
| Accidental real training | Gates + current preparation record + GPU; `--max-epochs` only for smoke; smoke isolated in `v3/.cache/smoke`; the gating test cannot launch training | Real refusal observed; regression test (review A3) |

## 6. Test results (run on 2026-12-18 after all fixes)

| Suite | Result |
|---|---|
| V3 (`cd v3; pytest`) | **66 passed** (also 66 passed with the GPU hidden) |
| V2 (`cd v2; pytest`) | **26 passed** |
| Root / STANDARD (`pytest tests`) | **30 passed** |
| Ruff (whole repository) | **All checks passed** |
| STANDARD integrity (`v2/audit/scripts/integrity.py`) | matches results: True; matches fingerprint `c283c578…`: True |
| V2 checkpoints and IG explanation (SHA-256) | all 7 unchanged (`f71c472d…`, `1ba2e76a…`, `e821c56c…`, `40702103…`, `be562715…`, `8e57cc9e…`, `9ca1e0a5…`) |
| Official grouping sheet | unchanged (`ba826a66…`, 50 empty verdicts) |
| Files changed outside `v3/` | none |

## 7. Independent audit results

A separate read-only reviewer (CPU only, no file changes) examined leakage, early stopping, the loss, B0 fidelity, evaluation, statistics, gating, the review workflow and reproducibility. Full findings and fixes are in DECISION_LOG D-036.

**Defects fixed (each with a regression test):**
- **A1 (high):** consecutive seeds replayed each other's shuffles.
- **A2:** stale results or components could be silently reused after a fold rebuild.
- **A3:** the gate test would have launched real training once the gates passed.
- **A4:** E2 NEI could use a paraphrase's gold abstract.
- **A6:** a CUDA check accepted no visible device.
- **A7:** folds could be finalised by free text.
- **A8:** reproducibility metadata was incomplete.
- **A10:** page escaping and a non-atomic import.
- **Own finding:** the review page revealed the similarity order (ρ = 0.96).

**Disclosed, not changed:** see KNOWN_LIMITATIONS #23–31.
- The hard-negative page reveals the sampling stratum through a frozen field.
- E2 is selected on V2-style NEI.
- E6 selection is optimistic in cross-validation.
- B0 trains on fewer claims than V2.
- GPU weights are not bit-reproducible.

**Confirmed correct by the reviewer:**
- 0 claim or group overlap in all folds.
- Monitor equivalent to V2's `EarlyStop` over 20,000 random sequences.
- Resume and checkpoint correctness.
- Loss normalisation, class weights and schedule identical to V2.
- Scorer input formats and per-claim count sums.
- Bootstrap pairing and F1 recomputed from counts.

**Reproducibility across seeds (GPU, fold 0, 1 epoch):**
- The same seed run twice gave training loss 0.92703 vs 0.92708 and identical validation macro-F1 (0.6202) and pipeline F1, but different weight hashes (non-deterministic attention backward).
- A different seed gave clearly different values (loss 0.984, F1 0.473).

## 8. GPU and storage (measured; details in COMPUTE_BUDGET §1b)

| Component (fold 0) | Examples | Full epoch | Throughput | Peak VRAM |
|---|---|---|---|---|
| Verifier B0 | 1,212 | 12–16 s | 125 ex/s | 3.3 GiB |
| Verifier E2 | 2,118 | 23–34 s | 124 ex/s | 3.4 GiB |
| Ranker B0 | 4,225 | 40–45 s | 160 ex/s | 4.3 GiB |
| Ranker E5 | 2,127 | 31–37 s | 157 ex/s | 4.1 GiB |
| Evaluation per unit | 132 claims | ≈ 90 s | n/a | < 3 GiB |

- GPU utilisation averaged 68–96% during training. Temperature peaked at 80 °C, mean power 109 W.
- **E1 estimate:** 15 units at ≈ 10 min each gives **≈ 2.5 h** (range 2.5–5.5 h). The 100-epoch hard ceiling would be ≈ 26 h.
- **Storage:** ≈ 12.6 GB of kept weights for E1, plus ≈ 2.5 GB transient per component in progress; 499 GB free.
- VRAM peaks at 4.3 of 8 GiB, so the RTX 3070 Ti Laptop GPU has headroom.

## 9. Remaining blockers

| # | Blocker | Who | Blocks |
|---|---|---|---|
| 1 | **Human grouping audit (50 pairs)**, then `confirm-grouping` | A human team member (not the AI) | E1–E5 and everything after |
| 2 | Hard-negative audit (150 items) | Human | E5 |
| 3 | Contradiction audit (100 items) | Human | E4 |
| 4 | PubMedBERT / DeBERTa downloads and licences | Operator | E9, E10 |
| 5 | SciFact-Open download and seal | Operator | C1 |

Only blocker 1 affects E1.

## 10. Operator workflow (PowerShell, from the repository root)

```powershell
Set-Location F:\AI\Ran_Project\PaperSentry
$py = ".\.venv\Scripts\python.exe"
```

**Step 1: human grouping review** (a team member; the only external gate)
1. Open `v3\audits\private\grouping_review.html` in any browser. It works offline and contains claim text, so do not share it outside the team.
2. Answer all 50 pairs: yes / no / unsure. Enter a reviewer ID (initials or role).
3. Click **Download verdicts CSV** and save `grouping_verdicts.csv` into `v3\audits\private\`.

**Step 2: import and confirm** (state-changing; run once)
```powershell
& $py -B v3\run.py review-import --name grouping --file grouping_verdicts.csv --reviewer <ID>
& $py -B v3\run.py audit-summary --name grouping
& $py -B v3\run.py confirm-grouping
& $py -B v3\run.py review-agreement --name grouping --proposal grouping.ai_proposed.csv   # transparency only
& $py -B v3\run.py gates
```
- **Expected:** `review-import` prints the counts and writes `v3\protocol\audits\grouping_provenance.json`. `confirm-grouping` prints the threshold (0.65 unless the rule lowers it) and the rebuilt folds. `gates` shows E1 with no unmet gates.
- **Failure conditions:**
  - `PermissionError … AI proposal`: the wrong file was given.
  - `ValueError … exactly once` or `invalid`: the CSV is incomplete.
  - `FileExistsError`: the sheet already holds verdicts.
  - If the rule lowers τ, the folds change. Check that `gates` passes, and read D-020 if the reserve no longer matches the groups.

**Step 3: preparation** (verified on 2026-12-18; about 3 min)
```powershell
& $py -B v3\run.py prepare-training
```
- **Expected:** `"precision_mode": "bf16"`, `"precision_check_passed": true`, `"folds_final": {"A": true, "B": true}`.
- **Failure conditions:** a model asset fails SHA-256 verification; `precision_mode` is fp32 (allowed, but training is slower, about 1.5–2×).

**Step 4: training dry run** (verified on 2026-12-18; about 4 min; writes only to `v3\.cache\smoke`)
```powershell
& $py -B v3\run.py train --experiment E1 --smoke --max-epochs 2 --folds 0 --seeds 231000814
& $py -B v3\run.py smoke-clean
```
- **Expected:** two verifier epochs and two ranker epochs in the log, then an evaluation summary. Peak VRAM ≤ 4.5 GiB.

**Step 5: E1 training. NOT executed; run only after steps 1–4 succeed:**
```powershell
& $py -B v3\run.py train --experiment E1 --seeds initial
```
- Trains 5 folds × 3 seeds = 15 units (verifier + ranker each), then evaluates each unit.
- Expected wall-clock time ≈ 2.5 h (up to ≈ 5.5 h).
- **Refuses** if any gate is unmet, the preparation is stale, no GPU is visible, or `--max-epochs` is given.

**Monitoring** (in a second window)
```powershell
Get-Content v3\runs\E1\train.log -Wait -Tail 20
nvidia-smi -l 5
& $py -B v3\run.py train-status --experiment E1
```

**Resume after an interruption:** rerun the same E1 command.
- Finished units are skipped; an interrupted component resumes from its last completed epoch.
- A changed configuration, data or precision raises an error instead of mixing runs. Move the affected unit folder aside to retrain it.

**Validate results** (after all 15 units)
```powershell
& $py -B v3\run.py results --experiment E1 --seeds initial
```
- **Expected:** `v3\runs\E1\results_initial.json` with mean ± SD per metric and training diagnostics:
  - stop reasons;
  - selected epochs;
  - selected-after-NLL-minimum counts;
  - train–validation gaps;
  - peak VRAM.
- **Check:** `units = 15` and every component `early_stopping` (an `epoch_ceiling` stop needs explanation). Non-finite losses or gradients stop training with an error, so they cannot pass silently.
- E2–E5 come next (they reuse E1's components for the same folds and seeds). Comparisons use `compare --left E3 --right E1 --metric directional_error_rate`. The 3 primary comparisons are pre-registered in D-033, and the final test set is never touched.

## 11. Exact final PowerShell training command

```powershell
Set-Location F:\AI\Ran_Project\PaperSentry; & ".\.venv\Scripts\python.exe" -B v3\run.py train --experiment E1 --seeds initial
```

**Do not run it until the human grouping audit is imported and confirmed** (§10 steps 1–4). Run before that, it exits with `PermissionError` and trains nothing.
