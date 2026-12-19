"""FINAL_JRV configuration and locations. Everything stays inside the project; outputs only under FINAL_JRV paths."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import yaml

V3 = Path(__file__).resolve().parents[2]
ROOT = V3.parent
CONFIG_FILE = V3 / "configs" / "final_jrv.yaml"
import os  # noqa: E402

# Miniature dry-run mode (tests only): every output goes under FINAL_JRV_MINI, data are subsampled, the reserve is a
# synthetic fixture, and nothing is committed or written to the real decision log.
MINI = os.environ.get("FINAL_JRV_MINI")
RUNS = Path(MINI) / "runs" if MINI else V3 / "runs" / "FINAL_JRV"          # git-ignored: weights, predictions
RESULTS = Path(MINI) / "results" if MINI else V3 / "results" / "FINAL_JRV"  # small aggregates (no weights)
DOCS = ROOT / "docs" / "final"
STOP_FILE = RUNS / "STOP"
STATUS_FILE = RUNS / "status.txt"
SCIBERT_KEY = "scientific"


@lru_cache(maxsize=1)
def load() -> dict:
    cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    if MINI:
        cfg["train"]["max_epochs"] = 1
        cfg["bootstrap"]["resamples"] = 50
        cfg["calibration"]["tau_label"] = [0.34, 0.6]
        cfg["calibration"]["tau_rat"] = [0.3, 0.5]
        cfg["budget"]["reserve_minutes"] = 0
    return cfg


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scibert_path() -> Path:
    assets = json.loads((ROOT / "models" / "assets.json").read_text(encoding="utf-8"))
    return ROOT / assets[SCIBERT_KEY]["path"]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=float), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def contained(path: Path) -> Path:
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Refusing a path outside the project: {path}")
    return path
