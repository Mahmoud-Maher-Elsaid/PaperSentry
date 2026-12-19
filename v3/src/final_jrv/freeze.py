"""Freeze exactly one final system (tier, plan, weights, preprocessing, retrieval, calibration, source hashes).

Tier 1 (G1 and G2 pass): FINAL_JRV. Plan A (budget permitting): retrain on the full development pool for the
median CV best epoch; temperature/thresholds re-tuned on pooled out-of-fold outer predictions -- an APPROXIMATION
for a retrained checkpoint (disclosed). Plan B: the CV unit with the highest inner tuned F1, with its own inner
calibration (dedicated calibration partition).
Tier 2: E1 + calibrated abstention (no retraining). Tier 3: E1 as originally frozen.
The manifest is committed with git, together with the decision-log entry authorising the single confirmatory access.
"""

import statistics
import subprocess
from datetime import UTC, datetime

from final_jrv import budget
from final_jrv.config import CONFIG_FILE, MINI, RESULTS, ROOT, RUNS, V3, load, read_json, sha256_file, write_json

MANIFEST = RESULTS / "FREEZE_MANIFEST.json"
RESERVE_NAME = "scifact-internal-reserve"
GIT = ["git", "-c", f"safe.directory={ROOT.as_posix()}"]
SOURCE_FILES = sorted((V3 / "src" / "final_jrv").glob("*.py")) + [
    V3 / "src" / "papersentry_v3" / n for n in ("scifact_metrics.py", "retrieval.py", "evaluate.py", "trainer.py",
                                               "access.py", "seal.py", "data.py")]


def git(*args) -> str:
    return subprocess.run([*GIT, *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def source_hashes() -> dict:
    return {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in SOURCE_FILES}


def _rel_any(p):
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


def _rel(p):
    return p.relative_to(ROOT).as_posix()


def choose(log) -> dict:
    cfg = load()
    seed = cfg["seed"]
    screening, cv = read_json(RESULTS / "screening.json"), read_json(RESULTS / "cv.json")
    if screening["G1_pass"] and cv.get("G2_pass"):
        sel = screening["selected"]
        units = {f: read_json(RUNS / sel / f"fold-{f}" / f"seed-{seed}" / "report.json") for f in cv["folds_completed"]}
        best_epochs = [u["best_epoch"] for u in units.values()]
        fixed = int(round(statistics.median(best_epochs)))
        prep = read_json(RUNS / "prepare.json")
        smoke = read_json(RESULTS / "smoke.json") if (RESULTS / "smoke.json").exists() else {"samples_per_s": 25.0}
        pairs = int(1.45 * max(u["data_stats"]["pairs_per_epoch"] for u in units.values()))
        proj = fixed * pairs / smoke["samples_per_s"] / 60 + 5
        plan_a = budget.can_afford(proj) and budget.remaining_minutes() - cfg["budget"]["reserve_minutes"] >= max(
            cfg["budget"]["plan_a_min_minutes"], proj)
        log(f"freeze: Tier 1 ({sel}); Plan {'A' if plan_a else 'B'} (Plan A projected {proj:.0f} min, "
            f"remaining {budget.remaining_minutes():.0f} min)")
        if plan_a:
            return {"tier": 1, "plan": "A", "candidate": sel, "fixed_epochs": fixed, "cv_best_epochs": best_epochs,
                    "max_len": prep["max_len"]}
        best = max(units, key=lambda f: (units[f]["calib"]["inner_f1"], -f))
        return {"tier": 1, "plan": "B", "candidate": sel, "fold": best, "max_len": prep["max_len"]}
    e1 = {f: read_json(RUNS / "E1_CAL" / f"fold-{f}" / f"seed-{seed}" / "summary.json") for f in range(5)}
    if cv["tier3_rule_tier2_beats_e1"]:
        best = max(e1, key=lambda f: (e1[f]["e1_tier2_inner_f1"], -f))
        log(f"freeze: Tier 2 (E1 + calibrated abstention), E1 fold-{best} unit (highest tuned inner F1)")
        return {"tier": 2, "plan": "E1+Tier-2", "fold": best}
    best = max(e1, key=lambda f: (e1[f]["e1_frozen_inner_f1"], -f))
    log(f"freeze: Tier 3 (E1 as frozen), E1 fold-{best} unit")
    return {"tier": 3, "plan": "E1 frozen", "fold": best}


def plan_a(choice: dict, log) -> dict:
    """Retrain on all development-pool claims; calibrate on pooled out-of-fold outer scores (approximation)."""
    from papersentry_v3.access import training_pool

    from final_jrv import orchestrate
    from final_jrv.train import calibrate_and_tune, load_scores, run_job

    cfg = load()
    seed = cfg["seed"]
    cand = cfg["candidates"][choice["candidate"]]
    ctx = orchestrate.context()
    folder = RUNS / "FINAL_A"
    rows = training_pool()[:60] if MINI else training_pool()
    rep = run_job(ctx, "FINAL_A", cand, seed, folder, rows, None, orchestrate.device(),
                  fixed_epochs=choice["fixed_epochs"])
    if rep.get("incomplete") or rep["status"].startswith("stopped"):
        raise RuntimeError("Plan A retraining did not finish")
    cv = read_json(RESULTS / "cv.json")
    scores, held = {}, []
    for f in cv["folds_completed"]:
        scores |= load_scores(RUNS / choice["candidate"] / f"fold-{f}" / f"seed-{seed}" / "outer_scores.json")
        held += orchestrate.fold(f).held
    calib = calibrate_and_tune(held, ctx.pools, scores, cand["rationale_lambda"] > 0)
    calib["fitted_on"] = "pooled out-of-fold outer predictions of the CV units (approximation for the retrained model)"
    write_json(folder / "calib.json", calib)
    log(f"freeze: Plan A trained {rep['epochs_run']} epochs; pooled-OOF calibration k={calib['k']} "
        f"tau_label={calib['tau_label']} tau_rat={calib['tau_rat']} T={calib['temperature']:.3f}")
    return {"weights": folder / "best.pt", "calib": folder / "calib.json"}


def freeze(log) -> dict:
    from papersentry_v3.retrieval import index_signature

    if MANIFEST.exists():
        log("freeze: manifest already exists (kept; a system is frozen only once)")
        return read_json(MANIFEST)
    cfg = load()
    seed = cfg["seed"]
    choice = choose(log)
    if choice["tier"] == 1 and choice["plan"] == "A":
        try:
            files = plan_a(choice, log)
        except Exception as exc:  # noqa: BLE001
            log(f"freeze: Plan A failed ({exc}); falling back to Plan B")
            cv = read_json(RESULTS / "cv.json")
            units = {f: read_json(RUNS / choice["candidate"] / f"fold-{f}" / f"seed-{seed}" / "report.json")
                     for f in cv["folds_completed"]}
            best = max(units, key=lambda f: (units[f]["calib"]["inner_f1"], -f))
            choice = {"tier": 1, "plan": "B", "candidate": choice["candidate"], "fold": best,
                      "max_len": choice["max_len"], "plan_a_failure": str(exc)}
    if choice["tier"] == 1 and choice["plan"] == "B":
        unit = RUNS / choice["candidate"] / f"fold-{choice['fold']}" / f"seed-{seed}"
        files = {"weights": unit / "best.pt", "calib": unit / "calib.json"}
    if choice["tier"] in (2, 3):
        e1 = V3 / "runs" / "E1" / f"fold-{choice['fold']}" / f"seed-{seed}"
        files = {"verifier": e1 / "verifier" / "best_weights.pt", "ranker": e1 / "ranker" / "best_weights.pt",
                 "calib": RUNS / "E1_CAL" / f"fold-{choice['fold']}" / f"seed-{seed}" / "calib.json"}
    calib = read_json(files["calib"])
    if choice["tier"] == 3:
        decision = {"temperature": 1.0, "k": 3, "rule": "E1 frozen: argmax verifier, ranker top-3 >= 0.5 else top-1"}
    else:
        decision = {k: calib[k] for k in ("temperature", "k", "tau_label", "tau_rat")}
    # pre-declared comparators evaluated in the same single access (never used for selection)
    e1_ref_fold = choice.get("fold", 0)   # Plan A has no single fold: the fold-0 E1 unit is the declared reference
    manifest = {"experiment": "FINAL_JRV", "frozen_at_utc": datetime.now(UTC).isoformat(), "seed": seed,
                "choice": choice, "decision": decision,
                "files": {k: {"path": _rel_any(v), "sha256": sha256_file(v)} for k, v in files.items()},
                "config": {"path": _rel(CONFIG_FILE), "sha256": sha256_file(CONFIG_FILE)},
                "retrieval": {"index_signature": index_signature(), "pool_depth": cfg["retrieval"]["pool_depth"],
                              "method": "frozen hybrid BM25 + MiniLM (off-the-shelf) reciprocal rank fusion"},
                "preprocessing": {"max_len": read_json(RUNS / "prepare.json")["max_len"],
                                  "input": cfg["input"]},
                "source_sha256": source_hashes(), "git_head_at_freeze": git("rev-parse", "HEAD"),
                "comparators_declared": {"e1_reference_unit": {"fold": e1_ref_fold, "seed": seed},
                                         "systems": ["E1 frozen", "E1 + Tier-2 calibration"]},
                "reserve": {"name": RESERVE_NAME, "opened": False, "rule": "single access; no reopen mechanism"},
                "budget_elapsed_min": budget.elapsed_minutes()}
    write_json(MANIFEST, manifest)
    entry = (f"\n### D-040 · {datetime.now(UTC).date().isoformat()} · FINAL_JRV freeze and single confirmatory access\n\n"
             f"- Frozen system: Tier {choice['tier']} ({choice['plan']}); manifest `results/FINAL_JRV/FREEZE_MANIFEST.json`"
             f" (sha256 {sha256_file(MANIFEST)[:16]}...). Selection used inner validation and outer folds only.\n"
             "- Authorised by the project lead's FINAL_JRV instruction (2026-12-19): evaluate the frozen system once on "
             "the internal reserve. No repeat is authorised; the PubMed sealed slice stays sealed.\n\n"
             f"CONFIRMATORY_UNSEAL: {RESERVE_NAME}\n")
    log_file = RESULTS / "DECISION_LOG_MINI.md" if MINI else V3 / "DECISION_LOG.md"
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(entry)
    if MINI:
        log("freeze: miniature dry run: no git commit, no real decision-log entry")
        return manifest
    try:
        git("add", _rel(MANIFEST), "v3/DECISION_LOG.md")
        git("commit", "-m", "chore(v3): freeze FINAL_JRV system before the single reserve evaluation\n\n"
            "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>", "--", _rel(MANIFEST), "v3/DECISION_LOG.md")
        log(f"freeze: manifest committed ({git('rev-parse', '--short', 'HEAD')})")
    except subprocess.CalledProcessError as exc:
        log(f"freeze: git commit failed ({exc.stderr.strip()[:200]}); reserve evaluation will refuse to run")
    return manifest
