# PaperSentry V3 (research mode: R0–R5 protocol, R6 trainer implemented)

V3 contains protocol tooling and the gated E1–E5 trainer. D-037 finalises the E1 folds through the authorised AI-assisted grouping review, with the private verification files retained in the originating workspace. See [E1 training readiness](docs/E1_FINAL_TRAINING_READINESS.md) for measured smoke checks and the operator command. STANDARD and V2 remain frozen.

| Document | Purpose |
|---|---|
| [RESEARCH_PLAN.md](RESEARCH_PLAN.md) | Phase 1 diagnosis, hypotheses, roadmap with status, timeline |
| [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) | Access tiers, grouping and component audit, folds, SciFact-Open, sealing, metrics, statistics, data-quality rules |
| [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md) | Every planned run with its gate, cost and value |
| [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md) | GPU hours, VRAM, storage |
| [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) | Limitations stated before any experiment |
| [DECISION_LOG.md](DECISION_LOG.md) | Append-only decisions (D-001 onwards) |

## Layout

- `src/papersentry_v3/`: access tiers, seals, grouping, folds, both scorers, supervision, calibration, run recorder, audits, gates, review workflow (`review.py`), experiment registry (`experiments.py`), fold data (`data.py`), trainer (`trainer.py`), evaluation (`evaluate.py`), orchestration (`runs.py`), statistics (`stats.py`), precision check, GPU sampling, CLI.
- `protocol/` (committed; IDs, hashes and counts only): groups, component audit, folds, seals, licences, assets, audit manifests, scorer self-check, dry run.
- `audits/private/` (git-ignored): audit sheets with claim text, where verdicts are entered.
- `.cache/`, `data/`, `runs/` (git-ignored).

## Commands (from the repository root)

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B v3/run.py gates             # readiness per experiment
& $py -B v3/run.py assets            # verify local assets, write the licence ledger
& $py -B v3/run.py validate-ai-grouping
& $py -B v3/run.py fold-check
& $py -B v3/run.py audit-summary
& $py -B v3/run.py train-status --experiment E1
& $py -B v3/run.py prepare-training  # assets, index, bf16 check, preparation record
& $py -B v3/run.py train --experiment E1 --seeds initial        # gated; see docs/E1_FINAL_TRAINING_READINESS.md
& $py -B v3/run.py licence --name scibert --set verified --source "<where read>"
& $py -B v3/run.py scorer-selfcheck
& $py -B v3/run.py dry-run
```

Tests: `cd v3; ..\.venv\Scripts\python.exe -B -m pytest -q`
