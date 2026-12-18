# PaperSentry V3: known limitations

These are written before any V3 experiment, so the final report cannot quietly drop them.

## Data and evaluation

1. **The training data is small.** 775 SciFact training claims, 160 of them CONTRADICT. Every SciFact estimate is noisy, and cross-validation reduces selection noise without creating new information.
2. **Dev is spent.** The official SciFact dev set was evaluated by STANDARD and is exploratory forever. V3 dev numbers can describe continuity but cannot support a claim of improvement.
3. **The internal validation set is optimistic.** It has 156 claims, its NEI pairs are easy to construct, and V2 used it for selection. Internal numbers (for example verifier macro-F1 0.832) must not be compared with dev or confirmatory numbers.
4. **The confirmatory set is uncertain.** SciFact-Open's licence is unverified. If it is unusable, the sealed fallback internal reserve is small (117 claims, CI half-width about ±0.08) and was seen in training by V2.
4a. **SciFact-Open is not an independent claim distribution.** Its 279 claims come from the original SciFact test split, written by the same process as the training claims. It measures open-domain generalisation (a far larger corpus), not generalisation to independently written claims.
5. **Evidence annotations are incomplete.**
   - SciFact rationales are minimal sufficient sets, so unmarked sentences can be relevant (unmeasured; audit E0.4).
   - SciFact-Open evidence is pooled from specific systems, so coverage is incomplete: unjudged abstracts are counted as wrong in the main metric, which understates systems that find unpooled evidence. A judged-only sensitivity number is reported alongside.
   - V3 treats unmarked sentences as unlabelled. That removes noisy negatives but also discards supervision, which may lower ranker recall on its own.
6. **Grouping is imperfect.** Lexical, negation-normalised and embedding rules will miss some paraphrases and merge some unrelated claims. The threshold comes from a 50-pair audit, not exhaustive annotation.
7. **Transfer sets are mismatched.** HealthVer's NEUTRAL label and claim style differ from SciFact, and generated refutations (COVID-Fact) carry artefacts. External results measure transfer, not in-domain quality.
8. **Licences.** SciFact is CC BY-NC 2.0 (non-commercial). HealthVer has conflicting licence statements (CC BY 4.0 upstream, CC BY-NC 2.0 on the Hugging Face mirror) and is used under the more restrictive terms: evaluation only, no redistribution. Several other licences are unverified, and anything unverified is excluded. Results may be used for academic, non-commercial purposes only.
9. **PubMed labels are ambiguous.** BACKGROUND and OBJECTIVE are inconsistently assigned by authors, which caps attainable macro-F1. The sealed PubMed slice shares that distribution, and PubMed 20k is not independent of 200k.

## Statistics

10. **Power is limited.** With about 280 confirmatory claims, paired differences below about 0.02–0.03 macro-F1 are not detectable. A non-significant result is not evidence of no effect.
11. **Multiple comparisons.** There are many configurations. Only 3 pre-registered primary comparisons get uncorrected inference; everything else is Holm-corrected or descriptive.
12. **Seed variance.** 3 seeds for initial configurations (5 only for shortlisted finals) and 3 for PubMed estimate run-to-run spread coarsely; some early decisions are made with 3 seeds and may be reversed by noise. BERT fine-tuning on small data is known to have occasional degenerate seeds, and these will be reported, not dropped.

## Models and compute

13. **8 GB of VRAM** rules out fine-tuning large encoders, long-context models at useful batch sizes, and LLMs. Conclusions are limited to base-size encoders.
14. **Laptop thermal throttling** makes runtime measurements device- and session-dependent. They are reported as measured, not as general costs.
15. **Determinism is best-effort,** not guaranteed (`warn_only` deterministic algorithms). Bitwise reproduction across machines is not expected; agreement within seed variance is.
16. **External assets.** PubMedBERT, DeBERTa-v3, SPECTER2 and MedCPT require downloads and licence checks by the operator. None is assumed better than SciBERT without an experiment.

## Explainability

17. **IG is numerically verified but faithfulness is unestablished.** The all-`[MASK]` path is off-manifold, and attributions depend on the baseline and path. Until E0.5 reports, IG outputs are numerical decompositions only. Even after E0.5, faithfulness metrics such as comprehensiveness and sufficiency have known confounds (out-of-distribution deletions). **Attributions will not be described as the model's reasoning.**

## Scope

18. **The SciFact corpus is closed.** On 5,183 abstracts, retrieval is easy (hybrid recall@10 0.94 on dev). Closed-corpus results do not transfer to open-literature use; the SciFact-Open condition is the only open-corpus evidence.
19. **The verified claims are research claims, not real-world ones.** SciFact claims are written by annotators from citation sentences. Real-world health misinformation (Check-COVID, HealthVer) differs in style and difficulty.
20. **No user study.** There is no evidence that PaperSentry outputs help human fact-checkers.

## Trainer (R6)

23. **Component reuse couples E2–E5 to E1.** Reusing E1's ranker (E2–E4) or verifier (E5) keeps comparisons paired and halves compute, but every E2–E5 result inherits the E1 component's seed variance; E6/E8 retrain all components.
24. **bf16 training** was adopted after a corrected numerical check (D-031). Its first form was confounded by dropout, which shows that such checks can mislead; the record is environment-specific and training falls back to fp32 if anything changes.
25. **Retrieved NEI pairs are unjudged** (E2). Some may be unannotated evidence; they are down-weighted (0.35) but not audited. Abstracts linked to any claim in the same Protocol A group are excluded (D-036). In fold 0, 65 of 894 retrieved pairs use an abstract that is gold evidence for some other, ungrouped pool claim; these are kept as plausible NEI for this claim.
26. **E2 is selected and calibrated on V2-style NEI.** Its inner validation, temperature and held-out pair metrics contain no retrieval-realistic NEI, so only the pipeline metric can register its effect, and early stopping is blind to it. Pre-registered as is; noted for interpretation.
27. **E6 is chosen on the same outer folds it is evaluated on** (D-033 composition rule), so E6 − B0 in cross-validation is optimistic. Its CV result is reported as exploratory; the confirmatory evaluation (R8) is the unbiased test.
28. **B0 trains on fewer claims than V2** (about 447 fit claims per fold vs V2's full training split), so B0's absolute numbers are not V2's; comparisons are within V3 only.
29. **B0's random negative draws are distributionally, not bit-for-bit, identical to V2** (per-claim label/weight/source counts match exactly; V3 seeds per claim-abstract rather than one stream per claim).
30. **Hard-negative review page reveals the sampling stratum.** In the frozen hard-negative sheet, the field `gold_rationale_same_abstract` is "(none: other abstract)" for every mined item and non-empty for every unmarked item, so a reviewer can tell the two strata apart. The sheet is frozen; the field is needed to judge relevance, so this is disclosed rather than hidden.
31. **Weights are not bit-reproducible on the GPU.** Measured: the same seed twice gave training losses within 5 × 10⁻⁵ and identical validation and pipeline F1, but different weight hashes (non-deterministic attention backward, #15). Seed-to-seed variation is far larger.

## Human audits

22. **The audits need a human.** The grouping (50 pairs), hard-negative (150 items) and contradiction (100 items) audits were prepared and frozen by code. The verdicts must come from a human annotator, and with one annotator there is no inter-annotator agreement estimate. Their sample sizes give wide intervals (for example 10/100 has a Wilson 95% CI of 5.5–17.4%).

## Preservation constraints that limit design

21. **STANDARD and V2 are frozen.** V3 reimplements its own reference (B0) rather than modifying them, so B0 may differ slightly from V2 because of the protocol and probe changes. Differences are attributed to the protocol, not to V2 defects, unless shown otherwise.
