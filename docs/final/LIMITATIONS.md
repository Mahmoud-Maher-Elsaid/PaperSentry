# Limitations (FINAL_JRV)

1. **Mined negatives are unjudged.** Retrieval-mined NEI pairs follow the official metric but may contain unannotated evidence, as SciFact-Open showed for incompletely judged corpora. They are weak supervision with possible label noise, mitigated by label smoothing 0.1 and a halved rationale weight.
2. **Small data.** There are 658 development claims, and only about 130 per outer fold. The reserve has 117 claims, so differences of a few F1 points are not reliably detectable.
3. **Single seed.** Screening, CV and the final model use seed 231000814 only; seed variance is not measured. E1's spread across seeds (SD ≈ 0.014) gives a rough idea of its size.
4. **Partial CV is possible.** If the budget stops CV early, G2 is computed on the completed folds (at least 3) and labelled PARTIAL. Full cross-validation is not claimed in that case.
5. **Plan A calibration is an approximation.** Temperature and thresholds tuned on pooled out-of-fold predictions are transferred to a newly retrained checkpoint.
6. **Outer folds informed the final choice** through pre-registered gates. They are development evidence, not an unbiased estimate. Only the reserve result is confirmatory.
7. **Closed corpus.** All results use the 5,183-abstract SciFact corpus. Open-domain performance (SciFact-Open) is expected to be lower.
8. **Fold grouping is AI-assisted.** Grouping used AI-assisted adjudication (V3 D-037), not human annotation or human review.
9. **Published results are not comparable.** SciFact and MultiVerS papers use other splits, retrieval and corpora; they are cited, never tabulated next to our numbers.
10. **The scorer is checked against an independent reference implementation**, not the official allenai script, which is unavailable offline.
11. **The E1 + Tier‑2 comparator keeps E1's verifier inputs.** The verifier reads E1's original ranker rationale (top-3 sentences with probability ≥ 0.5, else top-1). τ_rat changes only the rationale gate and the output sentences, not what the verifier reads.
