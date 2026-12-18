# PaperSentry V3 (research mode: protocol stage, R0–R5)

V3 contains protocol tooling only. **Nothing is trained.** STANDARD (`src/`, `artifacts/`) and V2 (`v2/`) are frozen and untouched.

| Document | Purpose |
|---|---|
| [RESEARCH_PLAN.md](RESEARCH_PLAN.md) | Phase 1 diagnosis, hypotheses, roadmap with status, timeline |
| [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) | Access tiers, grouping and component audit, folds, SciFact-Open, sealing, metrics, statistics, data-quality rules |
| [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md) | Every planned run with its gate, cost and value |
| [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md) | GPU hours, VRAM, storage |
| [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) | Limitations stated before any experiment |
| [DECISION_LOG.md](DECISION_LOG.md) | Append-only decisions (D-001 onwards) |

## Layout

- `src/papersentry_v3/`: access tiers, seals, grouping, folds, both scorers, supervision, calibration, run recorder, audits, gates, CLI.
- `protocol/` (committed; IDs, hashes and counts only): groups, component audit, folds, seals, licences, assets, audit manifests, scorer self-check, dry run.
- `audits/private/` (git-ignored): audit sheets with claim text, where verdicts are entered.
- `.cache/`, `data/`, `runs/` (git-ignored).

## Commands (from the repository root; no command trains a model)

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -B v3/run.py gates             # readiness per experiment
& $py -B v3/run.py assets            # verify local assets, write the licence ledger
& $py -B v3/run.py audit-summary     # after entering verdicts in v3/audits/private/*.csv
& $py -B v3/run.py confirm-grouping  # apply the D-017 rule; finalise folds
& $py -B v3/run.py licence --name scibert --set verified --source "<where read>"
& $py -B v3/run.py scorer-selfcheck
& $py -B v3/run.py dry-run
```

Tests: `cd v3; ..\.venv\Scripts\python.exe -B -m pytest -q`
