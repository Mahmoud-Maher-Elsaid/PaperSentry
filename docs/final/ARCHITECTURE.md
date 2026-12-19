# FINAL_JRV architecture (Joint Retrieval-aligned Verifier)

```
claim
  ▼ Stage 1: frozen hybrid retrieval (BM25 + off-the-shelf MiniLM, RRF) → top-k abstracts (k ∈ {1,2,3,5})
  ▼ Stage 2: one SciBERT model per (claim, abstract window)
      input  [CLS] claim [SEP] title [SEP] s1 [SEP] … sn [SEP]   (max 512; long abstracts → sentence-aligned windows)
      ├─ label head     h[CLS] → dropout 0.1 → Linear(768→3)  → NEI / SUPPORT / CONTRADICT
      └─ rationale head h[SEP_i] → dropout 0.1 → Linear(768→1) → P(s_i is rationale)
  ▼ Stage 3: temperature T (inner validation), then
      directional label only if argmax ≠ NEI AND p ≥ τ_label AND max_i P(s_i) ≥ τ_rat; else NEI
      rationale = sentences with P ≥ τ_rat (≤ 3, descending)
```

## Why this design
- **The confirmed failure is a mismatch between training and inference.** In E1, about 80% of verifier inputs were non-evidence abstracts, but the verifier abstained on only about 7.9% of them, and about 93% of false positives came from those inputs (V3 E1 audit). Retrieval was not the bottleneck (recall@3 ≈ 0.85).
- **The design follows the MultiVerS recipe** (Wadden et al., Findings of NAACL 2022):
  - the claim is encoded with the full abstract;
  - the label is predicted from the first token, and rationales from sentence separators;
  - the loss is L = L_label + λ·L_rationale;
  - retriever-mined abstracts are labelled NEI.

  It is scaled to fit an 8 GB GPU and the time budget: SciBERT-base instead of Longformer-large, 4–8 negatives per claim resampled every epoch, and negatives mined by **our own** inference retriever.
- **Windows instead of truncation.** The SciFact abstracts in our pairs have P95 = 590 SciBERT tokens, so single-window truncation would lose 12.6% of gold rationale sentences. Sentence-aligned windows avoid this without Longformer's memory cost.
  - **Inference:** the abstract's label comes from the window with the highest P(SUPPORT) + P(CONTRADICT). Each sentence's rationale probability comes from the window that contains it.
  - **Training:** each gold pair contributes every window that holds a rationale sentence; each NEI pair contributes all of its windows.
- **One model replaces two** (ranker + verifier), so each CV unit trains one job.

## The decision rule cannot override NEI
`decide.decide()` returns a directional label only if the calibrated three-way argmax is already SUPPORT or CONTRADICT. A directional class can never win merely by exceeding a low τ_label while NEI is the most probable class (addendum 5; tested in `test_decision_rule`).

## Supervision
| Kind | Source | Label | Certainty | Loss treatment |
|---|---|---|---|---|
| Gold evidence pairs | evidence abstracts of fit claims | SUPPORT / CONTRADICT, annotated rationales | annotated | full weight |
| Annotated NEI | cited abstracts judged evidence-free | NEI, no rationale | annotated (certain) | full weight |
| Retrieval-mined NEI | top-20 of the frozen inference retriever, minus linked abstracts, group-linked abstracts and near-duplicates | NEI | **unjudged** (metric-aligned weak supervision, possible label noise) | label smoothing 0.1, rationale weight 0.5 |

Mining queries use only the fold's fit claims, and the retriever uses no labels. Per epoch, each claim gets n_neg mined pairs: half from the top-ranked abstracts and half drawn at random from the rest of the pool, with a seeded generator.

## Loss
- L = weighted, smoothed cross-entropy + λ · masked BCE on sentences.
- Class weights: w_c = clip(√(N / (3 N_c)), 0.5, 5), from epoch-1 pairs.
- BCE pos_weight: clip(N_neg / N_pos, 1, 10).
- λ = 5 for C1 and C2; λ = 0 for the C0 ablation, which is never eligible as the final model.

## Gates and fallback (fixed before training: `v3/configs/final_jrv.yaml`, `orchestrate.py`)
- **G1:** the selected candidate's tuned inner-validation F1 on fold 0 must exceed E1 + Tier‑2's tuned inner F1 on the same fold and seed.
- **G2:** on the completed folds (at least 3; fewer than 5 is reported as PARTIAL), mean outer F1 must exceed both E1 and E1 + Tier‑2, **and** the paired group-bootstrap 95% CI lower bound of Δ vs E1 + Tier‑2 must be above 0.
- **Tiers:**
  - Tier 1 (FINAL_JRV) requires G1 and G2.
  - Otherwise Tier 2 (E1 + calibrated abstention, no retraining), but only if its pooled outer F1 beats E1.
  - Otherwise Tier 3 (E1 as frozen).
- **Final model for Tier 1:**
  - **Plan A** (if the budget allows): retrain on all 658 development claims for the median CV best epoch. Its temperature and thresholds are tuned on pooled out-of-fold outer predictions, which is an **approximation** for a retrained checkpoint (addendum 12).
  - **Plan B:** the CV unit with the best inner tuned F1, which keeps its own inner calibration (a dedicated calibration partition).
- **Freeze:** `FREEZE_MANIFEST.json` records the tier and plan, the weight and calibration hashes, the config hash, the retrieval index signature, the preprocessing settings, the SHA-256 of all source files, and the git HEAD. It is committed together with the D-040 decision-log entry (`CONFIRMATORY_UNSEAL: scifact-internal-reserve`) before the reserve is opened. The reserve is opened once through `seal.unseal`, and no reopen mechanism exists.
