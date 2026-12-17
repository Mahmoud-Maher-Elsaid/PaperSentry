"""Immutable experiment identities and read-only links to the STANDARD inputs."""

import hashlib
import json
import re
from pathlib import Path

from papersentry.utils.paths import local, read_json, sha256, write_json

V2 = local() / "v2"
RUNS = V2 / "runs"
STANDARD_RESULTS = local("artifacts", "metrics", "standard", "results.json")
STANDARD_SELECTION = local("artifacts", "metrics", "standard", "selection.json")
STANDARD_MANIFEST = local("data", "manifests", "standard.json")
EXPLORATORY = "Exploratory follow-up on the previously evaluated official split; no independent confirmation."
JOBS = ("verifier", "ranker", "pubmed")


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def contained(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts)
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved != path:
        raise ValueError(f"Refusing redirected or escaping V2 path: {path}")
    return resolved


def run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", run_id):
        raise ValueError("Run ID must use lowercase ASCII letters, digits, or hyphens, beginning with a letter.")
    return contained(V2, "runs", run_id)


def config() -> dict:
    result = read_json(contained(V2, "config.json"))
    if not 1 <= result["max_epochs"] <= 100 or result["patience"] < 1 or result["min_delta"] < 0:
        raise ValueError("Invalid V2 epoch or early-stopping configuration.")
    if (min(result["batch"], result["accumulate"]) < 1 or
            not 0.0 <= result["pubmed_label_smoothing"] < 1.0):
        raise ValueError("Invalid batch, accumulation, or smoothing configuration.")
    return result


def baseline() -> tuple[dict, dict, dict]:
    """Check the completed STANDARD reference without mutating it or scoring its predictions."""
    results = read_json(STANDARD_RESULTS)
    selection = read_json(STANDARD_SELECTION)
    manifest = read_json(STANDARD_MANIFEST)
    reference = {
        "fingerprint": results["signature"], "results_sha256": sha256(STANDARD_RESULTS),
        "selection_sha256": sha256(STANDARD_SELECTION), "data_manifest_sha256": sha256(STANDARD_MANIFEST),
    }
    if (results["profile"] != "standard" or results["state"] != "completed"
            or selection["signature"] != reference["fingerprint"]
            or results["selection_sha256"] != reference["selection_sha256"]):
        raise ValueError("STANDARD results and selection fingerprints disagree.")
    return results, manifest, reference


def verified(record: dict) -> Path:
    path = local(record["path"])
    if sha256(path) != record["sha256"]:
        raise ValueError(f"Input hash mismatch: {path}")
    return path


def file_record(path: Path) -> dict:
    return {"path": path.relative_to(local()).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}


# Presentation-only STANDARD modules that V2 never imports. STANDARD's own fingerprint excludes the same files,
# so finishing the STANDARD report or figures must not invalidate an in-progress V2 run.
STANDARD_PRESENTATION = frozenset({"report.py", "figures.py", "__main__.py"})


def source_fingerprints() -> dict:
    reused = [p for p in sorted(local("src", "papersentry").rglob("*.py")) if p.name not in STANDARD_PRESENTATION]
    own = sorted(contained(V2, "src", "papersentry_v2").rglob("*.py"))
    return {p.relative_to(local()).as_posix(): sha256(p) for p in [*reused, *own]}


def seal_input(folder: Path, metadata: dict) -> dict:
    file = contained(folder, "manifest.json")
    complete = metadata | {"signature": digest(metadata)}
    if file.exists() and read_json(file) != complete:
        raise ValueError("V2 run identity is frozen. Choose a new run ID.")
    write_json(file, complete)
    return complete


def open_run(folder: Path) -> dict:
    record = read_json(contained(folder, "manifest.json"))
    signature = record["signature"]
    manifest = {key: value for key, value in record.items() if key != "signature"}
    if digest(manifest) != signature or record["sources"] != source_fingerprints():
        raise ValueError("V2 manifest or implementation changed. Use the original code or a new run ID.")
    _, _, reference = baseline()
    if record["standard"] != reference:
        raise ValueError("STANDARD inputs no longer match the V2 manifest.")
    return record
