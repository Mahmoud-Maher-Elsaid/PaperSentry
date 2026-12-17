# PaperSentry

**PaperSentry: An Agentic Scientific Evidence Verification Framework with Hybrid Retrieval, Transformer Fine-Tuning, and Cross-Study Contradiction Analysis**

Mahmoud Maher · 231000814 · AASTMT · College of Artificial Intelligence · Natural Language Processing

PaperSentry evaluates rhetorical role classification on PubMed RCT and evidence retrieval and verification on SciFact. The bounded local agent searches counter-evidence, cites corpus documents and sentence indices, and abstains on insufficient evidence or opposing model signals.

| Entry point | Purpose |
|---|---|
| [Execution runbook](docs/EXECUTION_RUNBOOK.md) | Local setup, SMOKE, STANDARD, notebook, PDF and demo |
| [Experimental protocol](docs/EXPERIMENT_PROTOCOL.md) | Held-out populations, labels, model selection and comparisons |
| [Dataset provenance](docs/DATASET_PROVENANCE.md) | Local archives, identity, sources and redistribution |
| [Research notebook](notebooks/PaperSentry_Research.ipynb) | Methods, source excerpts, computed analyses and results |
| [Implementation status](docs/IMPLEMENTATION_STATUS.md) | Actual verification and remaining operator work |

Use PowerShell in the repository directory. Setup is an explicit operator action. It downloads a CUDA wheel and two model snapshots to project-local locations. Training, evaluation and the demo use offline snapshots. Prepared data, selected checkpoints, metrics, predictions and logs are stored by profile. STANDARD uses SciFact official development as the final labeled set and official PubMed test for final sentence classification. SciFact official test has no local gold.

The agent is an academic research prototype. Evidence annotations cover selected abstracts and sentences. A model-predicted conflict requires scientific review. Its outputs are unsuitable for clinical decisions.
