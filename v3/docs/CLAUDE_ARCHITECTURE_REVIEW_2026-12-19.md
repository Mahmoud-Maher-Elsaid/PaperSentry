# Independent Claude Code architecture review

**Date:** 2026-12-19  
**Input:** `ARCHITECTURE_SELECTION_AUDIT_2026-12-19.md` only  
**Mode:** Claude Code CLI, restricted mode, Read tool only, no shell, write, or web tools, no session persistence. Claude stated it read only the proposal.

## First-pass verdict: REVISE

Claude found five blockers:

1. The primary inner metric and labels for retrieved but unlinked abstracts were not defined precisely.
2. The baseline, paired interval, claim-group resampling, overlapping inner folds, and best-of-three model selection were underspecified.
3. Phase caps did not reconcile with the implied unit time, early-stopping patience, calibration, and explanation work.
4. Several hyperparameters and acceptance values remained open until after E2/E3, risking outcome-informed decisions.
5. Negative mining did not state whose labels it could use or whether the frozen retriever was label-free and fold-safe.

Material concerns included changing negative sampling together with architecture, fitting and evaluating calibration on the same examples, no ranker control for the rationale head, missing ablation coverage for H3/H6, ambiguous rationale negatives, undefined class/non-inferiority criteria, contradictory truncation rules, memory estimates without usable-VRAM measurement, shared GPU caps that let one backbone consume the others' budget, and no cost for re-scoring E2 or Integrated Gradients.

The proposal is being revised against these findings before any implementation or push. No E2/E3 outcome metrics were read for the review or revision.
