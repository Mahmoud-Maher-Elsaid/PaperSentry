# Code map and glossary

PaperSentry grew through four generations of code. The final system, **FINAL_JRV**, is the package
`v3/src/final_jrv/`. It reuses tested building blocks from the earlier generations instead of copying them. Nothing has
been moved or refactored: the earlier packages are frozen (their outputs are fingerprinted), so this page explains the
layout rather than changing it.

The import lists below were extracted with Python's `ast` module from the code at this commit.

## The four generations

| Generation | Package | Status | Role today |
|---|---|---|---|
| STANDARD (v1) | `src/papersentry/` | historical stage; still imported | data schema and preparation, BM25 / dense / hybrid retrieval, model input building, neural helpers, checkpointing, path and lock utilities, the agentic auditor (`agents/workflow.py`) and the STANDARD evaluation used by the agentic supplement |
| V2 | `v2/src/papersentry_v2/`, `v2/src/papersentry_v2_ig/` | historical; frozen tree | input construction and Integrated Gradients helpers |
| V3 | `v3/src/papersentry_v3/` | protocol layer; still imported | sealed reserve and access tiers, claim grouping, folds, the frozen hybrid retriever, the E1 two-model pipeline, calibration helpers |
| FINAL_JRV | `v3/src/final_jrv/` | **final system** | joint verifier, windows, negatives, losses, training, calibration, the decision rule, evaluation, freeze, reserve evaluation, collection, pipeline and explanations |

## What FINAL_JRV imports from earlier generations

| Imported module | Used by (`v3/src/final_jrv/…`) | For |
|---|---|---|
| `papersentry.data.schema` (STANDARD) | `baseline_e1.py`, `data.py`, `decide.py`, `evaluate.py`, `explain.py`, `negatives.py` | the shared claim / abstract record types and labels |
| `papersentry.models.examples` (STANDARD) | `baseline_e1.py`, `pipeline.py` | building the E1 comparator's model inputs |
| `papersentry_v2.inputs` (V2) | `baseline_e1.py`, `pipeline.py` | E1-style input construction |
| `papersentry_v2.attribution` (V2) | `explain.py` | the adaptive Integrated Gradients integrator |
| `papersentry_v3` (V3, package level) | `baseline_e1.py`, `evaluate.py`, `orchestrate.py`, `pipeline.py`, `reserve_eval.py` | E1 baseline and evaluation helpers |
| `papersentry_v3.access` | `freeze.py`, `orchestrate.py`, `pipeline.py`, `reserve_eval.py` | the shared corpus and the access tiers (the reserve is reachable only through `reserve_eval.py`) |
| `papersentry_v3.data` | `e1cal.py`, `negatives.py`, `orchestrate.py` | fold data (fit / inner validation / held-out) |
| `papersentry_v3.retrieval` | `freeze.py`, `pipeline.py`, `reserve_eval.py` | the frozen BM25 + MiniLM hybrid retriever (RRF) |
| `papersentry_v3.seal` | `orchestrate.py` | the sealed-reserve registry |
| `papersentry_v3.paths` | `e1cal.py` | project-contained paths |

`papersentry_v3` itself builds on STANDARD:

- `papersentry.retrieval.index`: BM25, dense and hybrid indices;
- `papersentry.utils.paths`: path containment;
- `papersentry.models.neural`, `papersentry.training.checkpoint`, `papersentry.utils.runtime`;
- `papersentry.data.schema` and `papersentry.data.prepare`;
- `papersentry.evaluation.metrics`.

It also uses `papersentry_v2.inputs` from V2.

## Entry points

| Entry point | Uses |
|---|---|
| `run_final.ps1` → `v3/final_jrv_run.py` → `final_jrv.orchestrate` | the whole FINAL_JRV pipeline; after completion only collect, notebook, report and verify run (D-047) |
| `demo/pages/1_FINAL_JRV.py` | `final_jrv.pipeline` (the frozen system) |
| `demo/app.py` | the earlier STANDARD demo (`papersentry.experiment`) |
| `scripts/build_notebook.py`, `build_agentic_notebook.py`, `build_report.py`, `phase2_docs.py` | build the notebooks, the PDF report, the README, LIMITATIONS and REPRODUCIBILITY from `summary.json` |
| `scripts/phase2_independent_verify.py`, `phase2_consistency.py`, `phase2_ledger.py`, `phase3_ledger.py` | independent recomputation, cross-artifact consistency, frozen-artifact fingerprints |
| `tools/voyage/build_voyage.py`, `verify_voyage.py` | the Interactive Evidence Voyage |

## Historical only (not imported by the final system)

These are kept as records of earlier stages and are not needed to understand FINAL_JRV:

- the V2 command line (`v2/src/papersentry_v2/cli.py`, `workflow.py`, `training.py`, `policy.py`) and V2's own runs;
- V3's experiment runner and review tooling (`papersentry_v3/cli.py`, `runner.py`, `experiments.py`, `ai_review.py`, `review.py`, `scifact_open.py`);
- the STANDARD training engine and classical models.

## Glossary

| Term | Meaning |
|---|---|
| **STANDARD** | The first project stage: PubMed 200k RCT sentence classification, a SciFact ranker and verifier, and the bounded agentic auditor. |
| **V2, V3** | Later project stages. V2 added explainability. V3 added the leakage-controlled protocol (grouping, folds, sealed reserve) and the E1 experiment. |
| **E1** | The V3 two-model pipeline: a SciBERT sentence ranker and a separately trained SciBERT verifier, evaluated as frozen. |
| **E1_CAL** | E1's saved models with FINAL_JRV's calibration and abstention (temperature, k, τ_label, τ_rat) and no retraining. It is the pre-declared comparator, called "E1 + Tier-2" in the protocol. |
| **FINAL_JRV** | The final system: one SciBERT encoder with a label head on [CLS] and a rationale head on each sentence's [SEP] (Joint Retrieval-aligned Verifier). |
| **C1, C2** | FINAL_JRV candidates. Both use rationale-loss weight λ = 5; C1 samples 4 mined negatives per claim and epoch, C2 samples 8. C1 was selected. |
| **C0** | Ablation with λ = 0 (no rationale loss). It cannot output rationales and is never eligible as the final model. |
| **G1, G2** | Pre-registered gates. G1: on fold 0, the selected candidate's tuned inner F1 must beat E1_CAL's. G2: across the outer folds, mean F1 must beat E1 and E1_CAL, and the lower CI bound of ΔF1 against E1_CAL must be above 0. |
| **Tier 1 / 2 / 3** | What gets frozen. Tier 1 is FINAL_JRV, if G1 and G2 pass. Tier 2 is E1_CAL, if it beats E1. Tier 3 is E1 as frozen. |
| **Plan A / Plan B** | How the Tier 1 model is produced. Plan A (used) retrains C1 on all 658 development claims for the median CV best epoch and calibrates on pooled out-of-fold predictions. Plan B would keep the best CV unit with its own calibration. |
| **Sealed reserve** | 117 claims removed before any FINAL_JRV training, with their IDs hashed and registered. They were opened once after the freeze for the confirmatory evaluation. |
| **T0–T3** | Data-access tiers (`v3/EVALUATION_PROTOCOL.md` §1, enforced in `papersentry_v3.access`). T0 is the unlabelled SciFact corpus. T1 is the training pool: 658 claims, which are the 775 STANDARD fit+validation claims minus the 117-claim sealed reserve. T2 is the PubMed training pool minus a sealed slice. T3 is the already-evaluated official splits, accessible only after a logged decision. |
| **D-numbers** | Entries in the append-only decision log `v3/DECISION_LOG.md` (D-001 onward), cited wherever a decision is applied. |
| **Ledger** | SHA-256 fingerprints of every frozen file (`scripts/phase2_ledger.py`). Each phase checks that nothing frozen changed, except the documented exceptions D-050 (run heartbeat) and D-052/D-056 (decision-log line endings). |
