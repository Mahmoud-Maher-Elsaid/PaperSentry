# Execution runbook

Complete the gates in [PRE_TRAINING_CHECKLIST.md](PRE_TRAINING_CHECKLIST.md) first. Freeze `src/` before STANDARD `run`, because every source edit changes the experiment signature and invalidates checkpoints. Use PowerShell from the repository root. Scripts keep process caches and outputs local. Run the setup script yourself to install the CUDA wheel and download model snapshots. Run SMOKE first, then STANDARD. Use the same profile for all commands in one run.

```powershell
Set-Location '<PROJECT_ROOT>'   # the folder where you cloned PaperSentry
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
. .\scripts\env.ps1
& $PaperSentryPython -m pytest -q
& $PaperSentryPython -m ruff check .
& $PaperSentryPython -m papersentry --profile smoke prepare
& $PaperSentryPython -m papersentry --profile smoke run
& $PaperSentryPython -m papersentry --profile standard prepare
& $PaperSentryPython -m papersentry --profile standard run
& $PaperSentryPython -m papersentry --profile standard report
& $PaperSentryPython -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 archive/PaperSentry_Research.ipynb
```

The first setup captures installed versions in `.cache/installed-requirements.txt` and seals asset revisions in `models/assets.json`. If script policy blocks dot-sourcing, enable Bypass for the current PowerShell process before running the sequence. `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force`

Rerun the same `run` command after interruption to resume from the last complete epoch. Run `nvidia-smi` before training and monitor free VRAM. If memory is insufficient, reduce batch size and raise gradient accumulation in the profile before starting fresh checkpoint and metrics directories. Preserve the first run directory under an archival name. Each model folder keeps only its `last` and `best` epoch files. Git commands need `-c safe.directory=<PROJECT_ROOT>` until the `.git` ownership is resolved (checklist, Gate 0). Batch size, seed, and manifest changes invalidate an existing checkpoint signature. SMOKE artifacts stay outside the submission profile. The notebook reads STANDARD artifacts by default.

Render and inspect the completed report, then launch the local demo.

```powershell
New-Item -ItemType Directory -Force artifacts/figures/standard/report_render
pdftoppm -r 120 -png reports/PaperSentry_Technical_Report.pdf artifacts/figures/standard/report_render/page
& $PaperSentryPython -m streamlit run demo/app.py
```

Review figures, page breaks, the table of contents, and family-specific error examples. Keep the report, notebook, and supporting result artifacts from the same experiment signature. Run EXTENDED only after the STANDARD notebook, PDF and demo are ready.
