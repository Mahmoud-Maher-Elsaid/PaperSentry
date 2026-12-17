# PaperSentry V2

V2 is an isolated exploratory follow-up. The completed STANDARD corpus selections, code, archive inputs, checkpoints, metrics, predictions, and experiment fingerprint are read-only references. V2 reuses the existing project virtual environment and local model snapshots. V2 writes under v2/runs/<run-id> and v2/.cache. A run manifest binds V2 and reused source hashes, model snapshots, frozen split hashes, and the STANDARD fingerprint.

## Experimental protocol

- **PubMed.** Reapply STANDARD’s split and duplicate-exclusion rules and verify the frozen validation and final abstract IDs. Preserve the original 2,500 eligible training abstracts, then sample more eligible training abstracts with a fixed seed. A capacity plan estimates the largest sample up to 12,000 given the requested budget and measured STANDARD timings.
- **SciFact.** Fit on STANDARD’s frozen internal training claims. Fit temperatures, calibrate confidence gates, and tune stopping rules on the frozen internal validation claims. The official test file has no public gold. Any official development results from V2 are exploratory follow-up on the previously evaluated set. The first exploratory access seals the V2 selection. Validation results used to choose checkpoints or policies are descriptive and can be optimistic.
- **Supervision.** The independent sentence ranker uses annotated rationale sentences as positives. Unmarked sentences from cited abstracts carry a weak negative weight. BM25 mines lexically competitive abstracts exclusively from documents linked to internal training claims. Exclude same-source, same-title and high-overlap candidates. Remaining unjudged hard hits carry low ranking loss weight and receive no directional or NEI verifier target. Cited pairs from evidence-absent claims provide weak NEI examples. Evidence from directional claims uses complete annotated spans and a training-only view with one additional same-abstract sentence where feasible. Class support, effective support, and bounded inverse-square-root loss weights are recorded. The final pair input retains the order and boundaries of the three top-ranked evidence sentences.
- **Optimization.** Three independent SciBERT heads use 0.20 dropout, AdamW with 0.02 decay on weight matrices, gradient norm clipping at 1.0, gradient accumulation, and a half-epoch warmup followed by a 12-epoch cosine schedule with a floor. PubMed uses 0.05 label smoothing for ambiguous rhetorical role boundaries. SciFact keeps hard labels and uses explicit uncertainty weights. AMP uses BF16 when supported and a gradient scaler in FP16. The epoch ceiling is 100 per model. Patience begins at five epochs with a 0.001 macro-F1 improvement threshold. The highest observed validation macro-F1 checkpoint is retained separately from the patience anchor. Logs record train-probe and validation macro-F1 and NLL, generalization gaps, throughput, time, and GPU memory.
- **Agent.** Learn temperatures from internal pair validation. Choose confidence, winning-class margin, sentence-relevance, and early-stop agreement gates from a fixed validation grid. Tie-break on direct polarity errors and work. A directional answer can stop early after a follow-up attempt and sufficient agreeing abstracts. Opposing gated signals cause abstention. NEI covers insufficient evidence or unresolved model disagreement. Document posterior scores are temperature-scaled model scores, and the maximum accepted document score is a claim decision score.
- **Attributions.** Use float64 accumulation on the original predicted logit. Preserve special tokens and mask nonspecial input tokens in the reference. Require logit completeness and stability between resolutions, for the embedding-dimension values and for the reported token values. Failed checks emit diagnostics and no token attribution values. Passing these checks establishes numerical reliability only. It does not establish explanation faithfulness, and the attributions do not reveal the model's reasoning. Use `v2/explain.py` (package `papersentry_v2_ig`, adaptive composite Gauss–Legendre). The in-run `explain` command keeps the original global ladder, which cannot resolve the verifier's narrow path transition; see [docs/EXPLAINABILITY_AUDIT.md](docs/EXPLAINABILITY_AUDIT.md).

## Runtime and budget

STANDARD measured 226.58 and 235.14 GPU training seconds for contextual SciBERT on 2,500 abstracts. Linear scaling to 12,000 gives about 18.5 minutes of GPU work per epoch. The planner budgets about 24 minutes per epoch with a 30% margin for validation, checkpoint writes, and variation. With a 20-minute SciFact allowance, six PubMed epochs budget about 2 h 44 min and twelve about 5 h 08 min. Independent calibration, preparation, and exploratory evaluation add time. These are estimates pending V2 measurements.

STANDARD contextual SciBERT reserved about 3.0 GiB VRAM, while the ranker peaked at about 4.4 GiB. V2 starts with the same batch size of 12 and maximum length of 192. Each SciBERT checkpoint generation is roughly 1.23 GiB based on STANDARD. Three tasks retain at most six generations plus one transient file, so allow at least 12 GiB of additional disk space. The model downloads are already available locally.

The elapsed training budget is cumulative across resumes of the same run. Planning uses the shorter of the requested budget and the time remaining before the cutoff. Training checks a per-phase allocation, the remaining cumulative budget, and an absolute timezone-aware cutoff at batch boundaries. The default is 360 minutes with a 20:00 Cairo cutoff on 18 December 2026. An in-flight GPU operation or checkpoint transaction can finish past a boundary. A partial epoch never replaces a complete checkpoint. Calibration has a separate absolute cutoff. Set earlier cutoffs when more time is needed for submission materials. For a SciFact-only deadline fallback, choose a new run ID and prepare with --scifact-only.

## Operator commands

Use the existing project interpreter. Each command accesses existing snapshots offline.

~~~powershell
Set-Location 'F:\AI\Ran_Project\PaperSentry'
$V2Python = '.\.venv\Scripts\python.exe'
$V2Run = 'followup-01'
& $V2Python -B v2/run.py plan --budget-minutes 360
& $V2Python -B v2/run.py prepare --run-id $V2Run --budget-minutes 360
& $V2Python -B v2/run.py train --run-id $V2Run --budget-minutes 360 --stop-at '2026-12-18T20:00:00+02:00'
& $V2Python -B v2/run.py calibrate --run-id $V2Run --stop-at '2026-12-18T20:30:00+02:00'
& $V2Python -B v2/explain.py --run-id $V2Run --claim-id 22
& $V2Python -B v2/run.py status --run-id $V2Run
~~~

Run the last stage only if exploratory numbers are useful and time allows. The existing STANDARD submission remains valid.

~~~powershell
& $V2Python -B v2/run.py evaluate --run-id $V2Run --exploratory --stop-at '2026-12-18T21:00:00+02:00'
~~~

Resume an interrupted training command with the same run ID, source, and prepared configuration. Selection is frozen by calibration. If some tasks have no complete best checkpoint, finish those tasks before calibration. Record prior exposure for any new run, and resolve model and policy changes using internal validation alone. Exploratory outputs are named explicitly and stay under the V2 run directory.

## Independent audit corrections

- The exploratory document-disjoint subset now excludes documents linked to internal validation claims as well as training claims. This matches STANDARD's definition (124 of 300 claims). The earlier training-only rule admitted 158 claims, including claims whose documents shaped checkpoint choice, temperatures and policy gates. The subset reports agent and single-pass metrics.
- The run manifest no longer hashes `report.py`, `figures.py` and `__main__.py` from the STANDARD package. V2 never imports them, and STANDARD's fingerprint excludes them too. Finishing the STANDARD report or figures therefore cannot block an in-progress V2 run.
- Integrated Gradients uses adaptive composite Gauss–Legendre panels in the separate `papersentry_v2_ig` package, run with `v2/explain.py`. Run manifests hash every `papersentry_v2` source file, so an in-place fix would lock `followup-01` out of every command. Each explanation records the integrator's SHA-256. Outputs go to `explanations/adaptive/`. See [docs/EXPLAINABILITY_AUDIT.md](docs/EXPLAINABILITY_AUDIT.md).
- `v2/runs/` and `v2/.cache/` are ignored. To publish V2 summaries, add small JSON files from a run deliberately with `git add -f`. Never add checkpoints, indexes or prepared data.

## Offline checks executed

Ruff passed and all 26 V2 tests passed in the existing project environment (10 original, 4 audit regressions and 12 explainability regressions; 9 of the 12 need the frozen `followup-01` run and are skipped when it is absent). The read-only check reconstructed the completed STANDARD source and data fingerprint, matched saved prediction hashes, and verified the STANDARD verifier checkpoint before loading it into CPU memory. The SciFact fit preview mined 1,238 unjudged training-pool document candidates, yielding 2,467 low-weight ranking examples. The internal validation preview used zero mined candidates.

A one-instance CPU numerical check used the frozen STANDARD verifier and internal validation claim 306 with its annotated rationale. Completeness and attribution stability both passed at 256 Gauss–Legendre nodes. The signed completeness residual was −0.00766 logit units. This records numerical behavior for one instance. V2 training and exploratory final metrics remain pending.
