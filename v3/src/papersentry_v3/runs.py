"""Experiment orchestration: preparation record, gated training over folds x seeds, status and results.

Layout: v3/runs/<experiment>/fold-<f>/seed-<s>/{verifier,ranker}/report.json + best_weights.pt,
        .../evaluation.json (metrics, per-claim counts; IDs and labels only),
        .../unit.json (reproducibility record: code, environment, data and preparation identities)
Smoke runs (verification of the code path, never experimental evidence) go to v3/.cache/smoke/; their weights
stay until 'smoke-clean'. Smoke bounds epochs (1-3) only; component reuse in smoke mode may pair components
trained for different epoch caps, which is acceptable for a code-path check and impossible outside smoke.
"""

import importlib.metadata
import json
import logging
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from papersentry.utils.locking import exclusive
from papersentry.utils.paths import local, read_json, sha256, write_json
from papersentry.utils.runtime import hardware
from papersentry_v3 import data, evaluate, experiments, gates, precision, protocol, retrieval, trainer
from papersentry_v3.access import shared_corpus
from papersentry_v3.gpu import GpuSampler
from papersentry_v3.paths import config, contained, digest

LOGGER = logging.getLogger("papersentry_v3.runs")
PREPARATION = "training_preparation.json"


def seeds(spec: str) -> list[int]:
    cfg = config()["seeds"]
    if spec in cfg:
        return list(cfg[spec])
    values = [int(s) for s in spec.split(",")]
    allowed = set(cfg["shortlisted"])
    if not set(values) <= allowed:
        raise ValueError(f"Seeds must come from the pre-registered list {sorted(allowed)}.")
    return values


def unit_dir(experiment: str, fold: int, seed: int, smoke: bool = False) -> Path:
    base = (".cache", "smoke") if smoke else ("runs",)
    return contained(*base, experiment, f"fold-{fold}", f"seed-{seed}")


def _verify_assets() -> dict:
    manifest = read_json(local("models", "assets.json"))
    for key in ("scientific", "dense"):
        for name, value in manifest[key]["files"].items():
            if sha256(local(manifest[key]["path"], name)) != value:
                raise ValueError(f"Model asset {key}/{name} failed SHA-256 verification.")
    return {k: manifest[k]["revision"] for k in ("scientific", "dense")}


def prepare() -> dict:
    """Verify assets, build the frozen retrieval index, check mixed precision, and record the environment."""
    protocol.verify_folds()
    revisions = _verify_assets()
    device = "cuda" if precision.cuda_usable() else "cpu"
    started = time.perf_counter()
    index = retrieval.hybrid(device)
    index_seconds = round(time.perf_counter() - started, 1)
    check = precision.run_check() if device == "cuda" else {"passed": False, "mode": "fp32"}
    folds = {p: read_json(contained("protocol", f"folds_{p}.json")) for p in ("A", "B")}
    record = {"prepared": datetime.now(UTC).isoformat(), "asset_revisions": revisions,
              "hardware": hardware(), "precision_environment": precision.environment(),
              "precision_mode": precision.allowed_mode(), "precision_check_passed": check["passed"],
              "retrieval_index_signature": retrieval.index_signature(),
              "retrieval_index_documents": len(index.dense.ids), "retrieval_index_build_seconds": index_seconds,
              "folds_digest": {p: f["digest"] for p, f in folds.items()},
              "folds_final": {p: f["final"] for p, f in folds.items()}}
    write_json(contained("protocol", PREPARATION), record)
    return record


def _preparation_current() -> list[str]:
    path = contained("protocol", PREPARATION)
    if not path.exists():
        return ["run 'prepare-training' first"]
    record = read_json(path)
    problems = []
    for p in ("A", "B"):
        current = read_json(contained("protocol", f"folds_{p}.json"))
        if record["folds_digest"][p] != current["digest"] or not record["folds_final"][p]:
            problems.append(f"preparation predates the final Protocol {p} folds; re-run 'prepare-training'")
    if record["retrieval_index_signature"] != retrieval.index_signature():
        problems.append("retrieval index signature changed; re-run 'prepare-training'")
    if record["precision_environment"] != precision.environment():
        problems.append("hardware/torch/asset changed since preparation; re-run 'prepare-training'")
    return problems


def blockers(experiment: str) -> list[str]:
    unmet = gates.readiness()["unmet_by_experiment"].get(experiment)
    if unmet is None:
        return [f"{experiment} has no training gate"]
    return [*unmet, *_preparation_current()]


def _sets(job: str, options: dict, fold_data, device) -> dict:
    if job == "verifier":
        retriever = retrieval.hybrid(device.type) if options["nei"] == "retrieval_realistic" else None
        return data.verifier_sets(fold_data, options, retriever)
    return data.ranker_sets(fold_data, options)


def _component(cfg: dict, job: str, fold_data, fold: int, seed: int, folder: Path, device, mode: str,
               sampler, smoke: bool, max_epochs: int | None):
    """Train a component, or reuse another experiment's after proving it is the same component.

    Reuse requires (a) identical component configuration digests and (b) the source report's signature to
    equal the signature this unit would compute now: same hyperparameters, options, seed, precision and the
    exact training/validation data of the CURRENT folds (review finding A2).
    """
    options = cfg["components"][job]
    sets = _sets(job, options, fold_data, device)
    identity = digest({"fold": fold_data.identity,
                       "examples": data.example_identity(sets["train"] + sets["validation"] + sets["train_probe"])})
    if job in cfg["train"]:
        report = trainer.fit(job, sets, options, folder / job, seed, device, mode, sampler, max_epochs, identity)
        report_extra = {"supervision": sets.get("extra") or sets.get("mining") or {}}
        write_json(folder / job / "supervision.json", report_extra)
        return trainer.load(job, folder / job, device), report["signature"]
    source = cfg["reuse"][job]
    source_cfg = experiments.resolve(source)
    if experiments.component_digest(source_cfg, job) != experiments.component_digest(cfg, job):
        raise ValueError(f"{cfg['experiment']} cannot reuse {source}'s {job}: component configurations differ.")
    source_folder = unit_dir(source, fold, seed, smoke) / job
    if not (source_folder / "report.json").exists():
        raise FileNotFoundError(f"{cfg['experiment']} reuses {source}'s {job}; run {source} fold {fold} seed {seed} first.")
    expected = trainer.component_signature(job, options, seed, mode, identity, max_epochs)
    found = read_json(source_folder / "report.json")["signature"]
    if found != expected:
        raise ValueError(f"{cfg['experiment']} cannot reuse {source}'s {job} for fold {fold} seed {seed}: it was "
                         "trained on different data, precision or settings (stale folds?). Retrain "
                         f"{source} for this unit first.")
    return trainer.load(job, source_folder, device), found


def _code_identity() -> dict:
    files = sorted(contained("src", "papersentry_v3").glob("*.py"))
    tree = digest({f.name: sha256(f) for f in files})
    try:
        root = str(local())
        commit = subprocess.run(["git", "-c", f"safe.directory={root.replace(chr(92), '/')}", "rev-parse", "HEAD"],
                                cwd=root, capture_output=True, text=True, timeout=20).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "-c", f"safe.directory={root.replace(chr(92), '/')}", "status",
                                     "--porcelain", "--", "v3/src", "v3/config.json", "src", "v2/src"],
                                    cwd=root, capture_output=True, text=True, timeout=20).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    versions = {}
    for package in ("torch", "transformers", "tokenizers", "numpy", "scikit-learn", "rank-bm25"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"v3_source_tree_sha256": tree, "git_commit": commit, "uncommitted_source_changes": dirty,
            "packages": versions}


def _unit_key(cfg: dict, fold_data, mode: str, smoke: bool, max_epochs: int | None) -> str:
    """Everything that must match for a finished unit to be returned instead of recomputed (review A2)."""
    return digest({"config": cfg["digest"], "fold_identity": digest(fold_data.identity), "precision": mode,
                   "index": retrieval.index_signature(), "smoke": smoke, "max_epochs": max_epochs})


def run_unit(cfg: dict, fold: int, seed: int, device, mode: str, smoke: bool = False,
             max_epochs: int | None = None) -> dict:
    folder = unit_dir(cfg["experiment"], fold, seed, smoke)
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "evaluation.json"
    fold_data = data.fold_data(fold)
    key = _unit_key(cfg, fold_data, mode, smoke, max_epochs)
    if result_path.exists():
        if read_json(result_path).get("unit_key") == key:
            LOGGER.info("%s fold %d seed %d already complete; skipping", cfg["experiment"], fold, seed)
            return read_json(result_path)
        raise ValueError(f"{folder} holds a result for different folds, precision, index or configuration; "
                         "move it aside before re-running (results are never overwritten silently).")
    unit_path = folder / "unit.json"
    if ((unit_path.exists() and read_json(unit_path).get("unit_key") != key)
            or (not unit_path.exists() and any((folder / job).exists() for job in ("verifier", "ranker")))):
        raise ValueError(f"{folder} holds an unfinished unit with stale or missing provenance; move it aside "
                         "before re-running (checkpoints are preserved).")
    started = time.perf_counter()
    preparation = contained("protocol", PREPARATION)
    if not unit_path.exists():
        write_json(unit_path, {
        "experiment": cfg["experiment"], "fold": fold, "seed": seed, "smoke": smoke, "max_epochs": max_epochs,
        "unit_key": key, "config_digest": cfg["digest"], "config": cfg, "precision": mode,
        "fold_identity": digest(fold_data.identity), "data_seed": data.data_seed(fold),
        "retrieval_index_signature": retrieval.index_signature(),
        "preparation_sha256": sha256(preparation) if preparation.exists() else None,
        "precision_environment": precision.environment(), "hardware": hardware(), "code": _code_identity(),
        "environment_variables": {k: os.environ.get(k) for k in
                                  ("CUBLAS_WORKSPACE_CONFIG", "TOKENIZERS_PARALLELISM", "PYTHONHASHSEED")},
        "started": datetime.now(UTC).isoformat()})
    with GpuSampler() as sampler:
        verifier, verifier_sig = _component(cfg, "verifier", fold_data, fold, seed, folder, device, mode, sampler,
                                            smoke, max_epochs)
        ranker, ranker_sig = _component(cfg, "ranker", fold_data, fold, seed, folder, device, mode, sampler,
                                        smoke, max_epochs)
        eval_sets = data.verifier_sets(fold_data, {"nei": "v2", "verified_contradictions": False})
        documents = shared_corpus()
        result = {
            "experiment": cfg["experiment"], "config_digest": cfg["digest"], "unit_key": key, "fold": fold,
            "seed": seed, "smoke": smoke, "precision": mode, "fold_identity": digest(fold_data.identity),
            "component_signatures": {"verifier": verifier_sig, "ranker": ranker_sig},
            "verifier": evaluate.verifier_eval(verifier, eval_sets["validation"], eval_sets["held"]),
            "ranker": evaluate.ranker_eval(ranker, data.rationale_groups(fold_data.held, documents)),
            "pipeline": evaluate.pipeline(verifier, ranker, fold_data.held, documents, retrieval.hybrid(device.type),
                                          cfg["pipeline"]),
            "held_out_claims": len(fold_data.held), "evaluated": datetime.now(UTC).isoformat(),
            "unit_wall_seconds_this_session": round(time.perf_counter() - started, 1), "gpu": sampler.total(),
        }
    write_json(result_path, result)
    del verifier, ranker
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def train(experiment: str, folds: list[int], seed_list: list[int], smoke: bool = False,
          max_epochs: int | None = None) -> dict:
    cfg = experiments.resolve(experiment)
    if smoke:
        if max_epochs is None or not 1 <= max_epochs <= 3:
            raise ValueError("Smoke runs need --max-epochs between 1 and 3.")
    else:
        if max_epochs is not None:
            raise ValueError("--max-epochs is for smoke runs only; experiments use the frozen ceiling.")
        problems = blockers(experiment)
        if problems:
            raise PermissionError(f"{experiment} is not ready: " + "; ".join(problems))
    device = torch.device("cuda" if precision.cuda_usable() else "cpu")
    if device.type != "cuda" and not smoke:
        raise RuntimeError("Experiments require the CUDA GPU.")
    mode = precision.allowed_mode()
    root = contained(".cache", "smoke", experiment) if smoke else contained("runs", experiment)
    root.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(root / "train.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("papersentry_v3").addHandler(handler)
    summary = []
    try:
        with exclusive(root / ".lock"):
            invocation = {"precision": mode, "folds": folds, "seeds": seed_list, "smoke": smoke,
                          "max_epochs": max_epochs, "started": datetime.now(UTC).isoformat()}
            write_json(root / "experiment.json", cfg)
            with (root / "invocations.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(invocation) + "\n")
            for seed in seed_list:
                for fold in folds:
                    LOGGER.info("=== %s fold %d seed %d (%s, %s) ===", experiment, fold, seed, mode,
                                "smoke" if smoke else "experiment")
                    result = run_unit(cfg, fold, seed, device, mode, smoke, max_epochs)
                    summary.append({"fold": fold, "seed": seed, "hybrid_abstract_label_only_f1":
                                    result["pipeline"]["hybrid"]["abstract_label_only"]["f1"]})
    finally:
        logging.getLogger("papersentry_v3").removeHandler(handler)
        handler.close()
    return {"experiment": experiment, "smoke": smoke, "precision": mode, "units": summary}


def status(experiment: str, smoke: bool = False) -> dict:
    root = contained(".cache", "smoke", experiment) if smoke else contained("runs", experiment)
    cfg = experiments.resolve(experiment)
    units = []
    for fold in range(config()["folds"]):
        expected = None
        for seed in config()["seeds"]["shortlisted"]:
            folder = unit_dir(experiment, fold, seed, smoke)
            if not folder.exists():
                continue
            if expected is None:
                expected = digest(data.fold_data(fold).identity)
            unit_file = folder / "unit.json"
            evaluation = folder / "evaluation.json"
            current = (unit_file.exists() and read_json(unit_file).get("fold_identity") == expected
                       and (not evaluation.exists() or read_json(evaluation).get("fold_identity") == expected))
            entry = {"fold": fold, "seed": seed, "evaluated": current and evaluation.exists(), "stale": not current}
            if not current:
                units.append(entry)
                continue
            for job in ("verifier", "ranker"):
                report = folder / job / "report.json"
                if report.exists():
                    r = read_json(report)
                    entry[job] = {"status": r["status"], "selected_epoch": r["selected_epoch"],
                                  "epochs_run": r["epochs_run"], "selected_value": round(r["selected_value"], 4)}
                elif (folder / job / "checkpoints" / "index.json").exists():
                    idx = read_json(folder / job / "checkpoints" / "index.json")
                    entry[job] = {"status": "in_progress_resumable", "last": idx.get("last", {}).get("file")}
                elif job in cfg["train"]:
                    entry[job] = {"status": "not_started"}
                else:
                    entry[job] = {"status": f"reused from {cfg['reuse'][job]}"}
            units.append(entry)
    return {"experiment": experiment, "root": str(root.relative_to(local())), "units": units,
            "complete_units": sum(u["evaluated"] for u in units)}


def remove_smoke() -> int:
    path = contained(".cache", "smoke")
    count = sum(1 for _ in path.rglob("*")) if path.exists() else 0
    shutil.rmtree(path, ignore_errors=True)
    return count
