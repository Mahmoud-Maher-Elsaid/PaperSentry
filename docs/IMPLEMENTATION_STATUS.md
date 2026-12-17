# Implementation status

## Delivered

- Local PowerShell environment and setup, three execution profiles, archive extraction and schema checks, dataset manifests, split and leakage audit, CLI, and dependency pins.
- PubMed TF-IDF Logistic Regression, BiLSTM, and SciBERT with matched context and target-only variants.
- BM25, frozen MiniLM, RRF, cross-encoder sentence relevance and document reranking, a classical verifier and SciBERT verifier, and bounded evidence auditing with abstention and traces.
- Frozen evaluation, calibration, selective risk, grouped paired bootstrap, evidence and joint F1, oracle tests, attribution and seeded deletion controls, and artifact-backed plots.
- Thirty-section research notebook, Streamlit app, and gated technical PDF pipeline.

## Executed in the existing environment

- Checked both archive SHA-256 values, three 250-abstract PubMed samples, every SciFact corpus and claim record, the SciFact grouped partition, and SciFact training-pair construction.
- Ruff passed. Pytest ran 24 offline cases and all passed, including CPU checkpoint recovery, notebook cell execution without retraining, local Transformer loading, dense cache round-trip, attribution, and the report guard. The first run caught a Windows validation target dtype mismatch. The training engine now explicitly uses 64-bit class indices.
- PowerShell parsed the local scripts. The hardware doctor found Python 3.11.0, CUDA-enabled PyTorch 2.11.0+cu128, an RTX 3070 Ti Laptop GPU with 8 GiB, and BF16 support. Validation used this existing installation. The setup script pins a separate project-local environment.

## Independent audit (17 December 2026)

An independent review fixed five confirmed defects; see [CLAUDE_INDEPENDENT_AUDIT.md](CLAUDE_INDEPENDENT_AUDIT.md):
- Sentence F1 now follows the SciFact convention and counts only directional abstracts.
- A new `single_budget_matched` control reads 12 abstracts in one pass.
- A document-disjoint SciFact sensitivity subset is reported.
- Each model family has its own epoch budget, so the verifier and BiLSTM are no longer limited to 2 epochs.
- Superseded checkpoints are pruned.

Pytest collects 30 cases and all pass on the user-level Python (not yet in the pinned `.venv`). Ruff passes. Follow [PRE_TRAINING_CHECKLIST.md](PRE_TRAINING_CHECKLIST.md) before STANDARD.

## Operator work

Install local dependencies, fetch the pinned asset snapshots, run SMOKE, prepare and execute STANDARD, and produce and review the executed notebook and PDF. Launch the app against the selected STANDARD checkpoints. Model downloads, GPU runs, measured academic results, rendered PDF review, and interactive app testing remain pending. No final accuracy, F1, latency, explanation image, or PDF has been produced.
