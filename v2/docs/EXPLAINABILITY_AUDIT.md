# PaperSentry V2: Integrated Gradients audit

**Date:** 2026-12-17; final review 2026-12-18.
**Scope:** the V2 Integrated Gradients (IG) implementation and its failure on run `followup-01`, internal validation claim 22.
**Model:** the frozen V2 verifier, checkpoint `epoch-0004.pt` (SHA-256 `f71c472d…a8972`), run signature `874d4401…`.
**Data:** STANDARD internal validation claims with annotated rationales only.

Nothing was retrained. No weights were changed, and the STANDARD experiment was not touched: its fingerprint `c283c578…e60c1` was recomputed after the work and still matches. No official final-split labels were read. The convergence thresholds are unchanged.

## 1. Verdict

The failure has two causes. One is a **quadrature-method defect**: the gradients, the baseline and the model state were all correct. The other is a **stability-normalisation defect** that would have let non-verified token values through.

- **The integrand has a narrow interior transition.** On the straight path from the all-`[MASK]` reference to the real input, the verifier's path derivative is smooth but sharply peaked. The peak sits at α ≈ 0.57–0.61, is roughly 0.015–0.02 wide, and is 10–31 times the mean absolute derivative. This held on every internal validation claim examined.
- **The original method cannot resolve it in budget.** It doubles the order of a single global Gauss–Legendre rule up to 256 nodes. Each doubling discards every earlier gradient: 496 evaluations are spent and only 256 are used.
- **The corrected method resolves it.** Adaptive composite Gauss–Legendre bisects the panel with the largest estimated error and keeps the same gates. All 12 internal validation claims tested now pass, using 112–368 gradient evaluations. Against an independent 2,048-evaluation reference, the largest relative token-level L1 error is 0.65%, and the top-5 tokens match in all 12 cases.
- **Numerical reliability is established; explanation faithfulness is not.** For these claims, the token values are an accurate numerical computation of the IG integral as defined (Section 8). Nothing here shows that they reveal the model's reasoning or the evidence it relies on. Present them as numerically verified decompositions of one logit along one path.

## 2. Reproducing the reported failure

`audit/scripts/ig_diagnose.py` recomputes the original ladder on the same checkpoint and claim. It reproduces the run's output to every printed digit: an endpoint difference of 3.0264778 and residuals of −0.6027, −1.3427, +0.0123, +0.2450 and −0.0110 at 16, 32, 64, 128 and 256 nodes.

At 256 nodes, completeness passes. The L1 change between resolutions is 0.6076 against a limit of 0.001 + 0.02 × 13.64 = 0.274, so stability fails. Those residuals swing in sign rather than shrinking geometrically. That pattern is the signature of an under-resolved integrand, not of noise.

## 3. The ten checks

| # | Check | Evidence | Verdict |
|---|---|---|---|
| 1 | Evaluation mode | `NeuralPredictor` calls `.eval()` and `explain` calls `.eval()` again. Measured on the restored model: `model.training` is False and 0 modules are in training mode. | Correct |
| 2 | Dropout and stochastic operations | Two forward and backward passes at the same path point: value difference 0.0, maximum gradient difference 0.0. A rerun of the whole ladder matched the run bit for bit. | None active |
| 3 | Embedding baseline | Non-special word embeddings are replaced by `[MASK]`. `[CLS]`, `[SEP]`, position and segment embeddings are shared with the input. This is a standard, well-defined reference for an MLM-pretrained encoder. It is not a neutral one: the reference already scores a target logit of 0.527 on claim 22 (Section 8). | Mathematically valid; interpretive caveat |
| 4 | Padding and attention masks | The batch size is 1, so `padding=True` adds no pads. The tokenizer's `attention_mask` and `token_type_ids` are passed unchanged to every path point. Across 103 internal validation inputs, 0 were truncated at 192 tokens (longest observed: 180). | Correct |
| 5 | Interpolation in embedding space | Points are `baseline + α·(actual − baseline)` on the word-embedding output only. BERT adds position and segment embeddings internally when given `inputs_embeds`, so those stay fixed along the path. Measured delta on special-token rows: L1 = 0.0. | Correct |
| 6 | Target logit and completeness | The same `score` (raw logit of the input's argmax class) gives both the endpoint difference and the gradients. The local check (Section 4) shows f increments agree with integrated gradients to 4.7e-4 per panel. Temperature scaling does not enter, so attributions are in uncalibrated logit units; dividing by T gives the calibrated-logit attributions. | Consistent |
| 7 | Quadrature and precision | Forward and backward run in fp32 with autocast explicitly disabled and TF32 off; accumulation is fp64. fp32 vs fp64 path derivative: −0.6665288 vs −0.6665245, relative error 6e-6. **The quadrature is the defect:** global p-refinement cannot resolve the narrow transition within 256 nodes and discards earlier evaluations. | **Defect fixed** |
| 8 | Batching and gradient accumulation | No batching: one path point per forward pass. `torch.autograd.grad` differentiates with respect to the input point only, so parameter `.grad` buffers are never filled or accumulated. Node sums use float64. | No effect |
| 9 | Stability normalisation | The original gate measured relative L1 change on the 768-dimensional embedding attributions, but the emitted values are per-token sums. Cancellation inside tokens makes the token-level relative change larger: at 256 nodes, claim 108 was 1.5% on dimensions vs 3.1% on tokens, and claim 155 was 1.2% vs 2.8%. Both would have passed and emitted token values that changed by more than the 2% threshold. | **Defect fixed** (the gate is now stricter) |
| 10 | Special tokens | Tokens in `all_special_ids` (`[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[MASK]`) keep their embedding in the reference. Their delta is zero, so their attribution is exactly zero and they are not reported. Completeness is unaffected. Side effect: genuine `[UNK]` word pieces get no attribution (2 tokens in 2 of 103 validation inputs). | Correct; documented limitation |

## 4. Root cause: a narrow interior transition

`audit/scripts/ig_diagnose.py`, `ig_spike.py` and `ig_consistency.py` (outputs in `audit/outputs/`) profile g(α) = ∇f(x(α))·δ.

| Claim | Tokens | f(x) − f(x′) | Peak \|g\| | Peak α | Mean \|g\| | First old-ladder level passing both gates |
|---|---|---|---|---|---|---|
| 22 | 78 | 3.026 | 62.0 | 0.565 | 3.80 | 512 |
| 52 | 40 | 3.675 | 71.8 | 0.600 | 4.58 | 512 |
| 60 | 92 | 5.176 | 183.3 | 0.608 | 5.96 | 512 |
| 61 | 89 | 4.970 | 190.0 | 0.610 | 6.19 | 512 |
| 108 | 59 | 3.222 | 54.7 | 0.575 | 5.20 | 256 (fails token-level stability) |
| 149 | 66 | 1.705 | 68.0 | 0.575 | 5.22 | none up to 1,024 |
| 155 | 45 | 4.040 | 107.7 | 0.613 | 6.67 | 256 (fails token-level stability) |
| 156 | 43 | 3.606 | 59.2 | 0.573 | 4.11 | 512 |

- **The peak is smooth, not a kink.** On a grid of step 5e-5, the largest second difference is 2e-5 to 1e-3 of the peak, and the full width at half maximum is about 0.015–0.02.
- **f and its gradient are consistent.** For claim 22, the increments of f over 200 panels match 8-point Gauss–Legendre integrals of g within 4.7e-4 per panel, and the composite residual is 3.8e-4. The leftover error of the global rule is quadrature error, not an inconsistency between the logit and its gradient.
- **The peak sits where interpolated embeddings are most atypical.** The per-token standard deviation of the pre-LayerNorm embedding bottoms out at α ≈ 0.55–0.56, at about 84% of its endpoint value; LayerNorm divides by that value. This is a correlation, not a full mechanism. It does indicate that the path passes through vectors that correspond to no real token, and that the model switches its output over a short stretch there.
- **Global rules converge slowly here.** A peak of width w at an interior point limits polynomial (Gauss–Legendre) convergence to roughly a factor ρ ≈ 1 + O(w) per node. The 256-node ceiling then sits at the edge of convergence, which is what the oscillating residuals show. Even a 401-point uniform Simpson rule leaves residuals up to 0.038.

## 5. Corrections

### D1. Adaptive composite Gauss–Legendre (quadrature defect)

`v2/src/papersentry_v2_ig/__init__.py` implements `integrate`:

- [0, 1] starts as 2 panels. Each panel keeps an 8-node Gauss–Legendre estimate and the estimate from its two halves.
- The attribution uses the halves.
- Each panel's error is the L1 norm of δ ⊙ (coarse − left − right). Panel errors sum to an upper bound on the change between two successive resolutions, which is the original stability statistic, made conservative by the triangle inequality.
- The panel with the largest error is bisected. Its halves are reused as the children's coarse estimates, so no gradient is discarded.

**Gates, unchanged in value:**
- completeness: |f(x) − f(x′) − Σ attribution| ≤ 0.001 + 0.01·|f(x) − f(x′)|;
- stability: change ≤ 0.001 + 0.02·L1.

**Budget:** 512 gradient evaluations. The old ladder spent 496; no claim needed more than 368.

On failure, the status is `quadrature_limit` and no attribution is returned.

### D2. Token-level stability gate (normalisation defect)

Stability is now required both for the embedding-dimension tensor and for the per-token sums that are emitted (`token_stability_pass`). This only adds a condition.

### Why the fix is a separate package

A V2 run binds the SHA-256 of every `papersentry_v2/*.py` file, and `open_run` refuses any command when one changes. Editing `papersentry_v2/attribution.py` in place would have locked `followup-01` out of `calibrate`, `explain` and `evaluate --exploratory`. Changing `context.py` to exempt it would have changed `context.py`'s own hash.

`papersentry_v2/attribution.py` was therefore restored byte for byte, and the binding was verified intact (`open_run` succeeds, 0 differing hashes). The corrected integrator lives in `papersentry_v2_ig`, which the fingerprint does not cover. This is sound because attribution reads frozen checkpoints and feeds no training, selection, calibration or evaluation output.

`v2/explain.py` opens the run through the same `open_run` integrity check and takes the same run lock. It writes to `explanations/adaptive/validation-<claim>.json` and records the integrator's SHA-256. The operator's original `explanations/validation-22.json` (status `quadrature_limit`) is preserved unchanged as the record of the failure.

The in-run `run.py explain` command still uses the original ladder and still fails on these inputs. Use `v2/explain.py`.

### Wrapper guarantees (final review)

| Property | Implementation | Test |
|---|---|---|
| Validates the original run signature | `main` calls `open_run(folder)` before any computation. It recomputes the manifest digest against the stored signature `874d4401…`, compares all 27 bound source hashes and checks STANDARD inputs. The output records `signature`. | `test_launcher_opens_run_under_lock_and_reports_unverified` (call order); `test_tampered_run_manifest_is_refused` (edited config and edited source hash both raise) |
| Acquires the run lock | `open_run` and `explain_run` run inside `exclusive(v2/.cache/<run-id>.lock)`, the same non-blocking lock every `run.py` command takes. | The launcher test tries to take the lock inside the wrapped call and confirms it is refused because it is held. |
| Records the implementation hash | `implementation.sha256` is the SHA-256 of `v2/src/papersentry_v2_ig/__init__.py` at run time. | `test_wrapper_writes_no_tokens_when_convergence_fails` compares it with the file. |
| Rejects failed convergence without token values | `integrate` returns no attribution unless every gate passes, and `explain` then emits `tokens: []`. `explain_run` raises if a non-converged result ever carries tokens. The JSON is still written so the failure stays on record, and the launcher exits with code 3. | Wrapper failure test (48-evaluation budget, `quadrature_limit`, no tokens in the written file); launcher test (exit code 3) |

## 6. Validation of the correction

`audit/scripts/ig_validate.py` (output `audit/outputs/ig_validate.txt`, which includes each claim's full refinement trajectory) runs 12 internal validation claims with annotated rationales: claim 22, then the next 11 in file order. The reference is an independent uniform composite rule, 256 panels × 8 nodes (2,048 evaluations). Its own completeness residual is at most 0.0020.

| Claim | Evaluations | Panels | Completeness residual | Dimension change / L1 | Token change / L1 | Token L1 error vs reference | Max token error | Top-5 overlap |
|---|---|---|---|---|---|---|---|---|
| 22 | 304 | 10 | 0.0134 | 0.0098 | 0.0171 | 0.46% | 0.0045 | 5/5 |
| 52 | 208 | 7 | 0.0079 | 0.0132 | 0.0165 | 0.21% | 0.0019 | 5/5 |
| 60 | 368 | 12 | −0.0144 | 0.0040 | 0.0034 | 0.26% | 0.0043 | 5/5 |
| 61 | 208 | 7 | −0.0232 | 0.0097 | 0.0090 | 0.60% | 0.0034 | 5/5 |
| 108 | 368 | 12 | −0.0283 | 0.0068 | 0.0152 | 0.65% | 0.0023 | 5/5 |
| 149 | 240 | 8 | 0.0087 | 0.0052 | 0.0179 | 0.21% | 0.0019 | 5/5 |
| 155 | 240 | 8 | 0.0224 | 0.0083 | 0.0173 | 0.43% | 0.0041 | 5/5 |
| 156 | 176 | 6 | 0.0089 | 0.0044 | 0.0081 | 0.32% | 0.0048 | 5/5 |
| 159 | 176 | 6 | 0.0109 | 0.0051 | 0.0041 | 0.29% | 0.0033 | 5/5 |
| 166 | 112 | 4 | −0.0007 | 0.0072 | 0.0138 | 0.16% | 0.0021 | 5/5 |
| 167 | 144 | 5 | −0.0251 | 0.0073 | 0.0191 | 0.55% | 0.0053 | 5/5 |
| 178 | 336 | 11 | −0.0152 | 0.0127 | 0.0088 | 0.34% | 0.0047 | 5/5 |

**Final review (2026-12-18).** I re-ran the script and re-checked every gate from the recorded numbers.
- Tested claim IDs: 22, 52, 60, 61, 108, 149, 155, 156, 159, 166, 167, 178.
- All 12 end in `verified_numerical_convergence` within 512 evaluations.
- At every earlier refinement level, at least one gate failed.
- Largest token-level relative L1 error against the reference: 0.6524% (claim 108).
- Top-5 agreement: 5/5 on all 12.
- Largest reference residual: 0.0020.

The estimated change bounds the true error conservatively. On every claim, the true token error against the reference is below the stability bound.

Completeness residuals of up to 0.028 logit units remain inside the unchanged tolerance; for claim 108 the tolerance is 0.033. They are larger than the reference's residual because the gate stops as soon as the tolerances are met.

**Production launcher on the frozen run:**

| Claim | Status | Evaluations | f(x) − f(x′) | Σ tokens | Tokens emitted |
|---|---|---|---|---|---|
| 22 | verified_numerical_convergence | 304 | 3.0265 | 3.0131 | 75 |
| 52 | verified_numerical_convergence | 208 | 3.6755 | 3.6676 | 37 |
| 60 | verified_numerical_convergence | 368 | 5.1758 | 5.1902 | 88 |

## 7. Tests

`v2/tests/test_explainability.py` adds 12 tests.

**Synthetic tests (3):**
- Separable sigmoids with a transition about 0.01 wide at α = 0.6. The adaptive rule matches the analytic attribution within 2e-3, a global 16-node rule misses by more than 0.05, and the original ladder returns `quadrature_limit`.
- Every gate must pass. Budget exhaustion withholds attributions, and a budget below the first resolution is rejected.
- The run binding is unchanged: `papersentry_v2/attribution.py` is still hashed, `papersentry_v2_ig` is not, and `followup-01` still opens.

**Wrapper tests (4):**
- The launcher calls `open_run` under the held run lock, passes the original signature and returns exit code 3 for an unverified result.
- A tampered manifest is refused, both for an edited config and for an edited source hash (2 tests).
- A forced `quadrature_limit` writes a JSON with `tokens: []`, the run signature and the module hash. It writes to a scratch subfolder that the test deletes.

**Frozen `followup-01` verifier, internal validation claims 22, 52 and 60 (5):**
- Convergence within 512 evaluations, with Σ tokens within the completeness tolerance and no module in training mode (3 tests).
- Bit-identical repeat attributions.
- A 48-evaluation budget yields `quadrature_limit` with no tokens.

The 9 tests that need the run skip when it is absent.

**Final-review results (2026-12-18):**
- V2 suite: 26 passed, 0 skipped (the 14 existing tests are unchanged).
- Root suite: 30 passed.
- `ruff check .`: all checks passed.
- STANDARD fingerprint recomputed: `c283c5785db6102d8ad8a5ebdfc9f850d8f804aad02660946f4c20af295e60c1`, matching.

## 8. Are token-level explanations scientifically reliable?

This section separates two properties that are easy to conflate.

| Property | Question | Status here |
|---|---|---|
| **Numerical reliability** | Do the reported numbers accurately compute the IG integral that was defined (this checkpoint, this logit, this baseline, this path)? | **Established** for the 12 tested claims (evidence below). |
| **Explanation faithfulness** | Do high-attribution tokens reflect what the model actually relies on, or the evidence a human would cite? | **Not established.** No faithfulness test was run. |

Numerical reliability is necessary for faithfulness but does not imply it. **These attributions must not be described as revealing the model's reasoning.**

**Numerically, yes,** for the 12 internal validation claims tested. The values are completeness-verified, stable between resolutions at both dimension and token level, and confirmed against an independent high-resolution reference. They are deterministic on a given machine.

**As explanations of model reasoning, they are not established.** Reasons to report:

1. **They depend on the baseline and the path.** The all-`[MASK]` reference already gives the target logit 0.53 on claim 22. Attributions explain f(x) − f(x′) along a straight path, and another reasonable reference would give different values.
2. **Most of the logit change happens off-manifold.** It concentrates in roughly 2% of the path near α ≈ 0.6, where the interpolated embeddings correspond to no real token. Attribution mass therefore reflects how the model behaves in that region as much as how it responds to real token substitutions.
3. **No faithfulness evaluation was run.** There was no deletion or insertion curve, no comparison with the annotated rationale, and no randomisation sanity check. Numerical convergence says nothing about agreement with human evidence.
4. **The scope is narrow.** Inputs are oracle rationales from internal validation claims; attributions explain the uncalibrated logit of the predicted class; `[UNK]` pieces get no attribution; results come from one checkpoint (validation macro-F1 0.832 at epoch 5, saved as `epoch-0004.pt`).

**Recommended wording for the report:** "Integrated Gradients (all-[MASK] reference, adaptive composite Gauss–Legendre) produced completeness- and stability-verified token attributions for N internal validation claims. These are numerical decompositions of the verifier's logit along one path and were not evaluated for faithfulness." Any claim that fails the gates must be reported as `quadrature_limit` with no token values.

## 9. Exact reproducible commands (project root, PowerShell)

These need the frozen run `v2/runs/followup-01` (manifest signature `874d4401c41bd7fa7bb65f41a1fa3effd50075a034c8f616e5d85e8cf8dceca6`, verifier checkpoint `epoch-0004.pt`) and the existing `.venv`. Nothing is downloaded. Results were produced on CUDA and are deterministic on that machine. On another device, expect agreement within the gate tolerances, not bit for bit.

```powershell
Set-Location F:\AI\Ran_Project\PaperSentry

# 1. Corrected explanation of one internal validation claim (repeat per claim ID).
#    Output: v2\runs\followup-01\explanations\adaptive\validation-22.json
#    Exit code 0 = verified; 3 = quadrature_limit (JSON written with no token values); 1 = integrity or input error.
& .\.venv\Scripts\python.exe -B v2/explain.py --run-id followup-01 --claim-id 22

# 2. The 12-claim validation against the 2,048-evaluation reference (about 3 min on GPU)
& .\.venv\Scripts\python.exe -B v2/audit/scripts/ig_validate.py followup-01 12

# 3. Root-cause evidence
& .\.venv\Scripts\python.exe -B v2/audit/scripts/ig_diagnose.py followup-01      # mode, determinism, precision, path profile, original ladder
& .\.venv\Scripts\python.exe -B v2/audit/scripts/ig_spike.py followup-01         # transition width and embedding std
& .\.venv\Scripts\python.exe -B v2/audit/scripts/ig_consistency.py followup-01 22
& .\.venv\Scripts\python.exe -B v2/audit/scripts/ig_tokens.py followup-01        # truncation and [UNK] counts

# 4. Tests and lint
Set-Location v2; & ..\.venv\Scripts\python.exe -B -m pytest -q --basetemp=.cache/tmp/pytest; Set-Location ..
& .\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests
& .\.venv\Scripts\python.exe -m ruff check .
```

## 10. Scientific limitations (summary)

1. **Faithfulness is untested.** There was no deletion or insertion curve, no rationale-agreement score and no model or label randomisation check. The attributions do not show what the model "reasons" or "relies on".
2. **Baseline and path.** The values depend on the all-`[MASK]` reference (target logit already 0.53 on claim 22) and on the straight-line path. Another reference or path would give different values.
3. **Off-manifold concentration.** Most of the logit change happens in roughly 2% of the path near α ≈ 0.6, where interpolated embeddings correspond to no real token.
4. **Coverage.** Numerical verification covers the 12 listed claims. Any other claim must pass the gates itself, and failures must be reported as `quadrature_limit` with no token values.
5. **Inputs and target.** Inputs are oracle rationales from internal validation, not retrieved evidence; the target is the uncalibrated logit of the predicted class, which may be wrong; there is one checkpoint; `[UNK]` pieces get no attribution.
6. **The in-run `explain` command is superseded.** `run.py explain` keeps the original ladder because the run binding freezes it. Use `v2/explain.py`.

## 11. Files

**Added:**
- `v2/src/papersentry_v2_ig/__init__.py`
- `v2/explain.py`
- `v2/tests/test_explainability.py` (12 tests)
- `v2/audit/scripts/ig_{diagnose,spike,consistency,validate,tokens}.py`
- `v2/audit/outputs/ig_{diagnose_raw,spike,consistency,validate,tokens}.txt` (numbers only; no claim or token text)
- this document

**Changed:** `v2/README.md`.

**Unchanged:**
- every `v2/src/papersentry_v2/*.py` file, verified against the `followup-01` manifest;
- all STANDARD code and artifacts;
- all checkpoints.

**Run outputs written:** `v2/runs/followup-01/explanations/adaptive/validation-{22,52,60}.json`, regenerated after the final-review edit so that they record the committed module hash. Git ignores them and they are not committed, because they contain word pieces of claim text.

**Preserved:** `v2/runs/followup-01/explanations/validation-22.json`, SHA-256 `9ca1e0a5c1c342ee639d462cb42373b1c71197ff26ecaf629b720aa8573aa48c`, status `quadrature_limit`, 0 tokens. Not modified.
