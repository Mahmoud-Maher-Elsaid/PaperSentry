"""V3 containment, configuration and shared input locations (read-only use of STANDARD and V2 files)."""

import hashlib
import json
from pathlib import Path

from papersentry.utils.paths import local, read_json, sha256, write_json

V3 = local("v3")
PROTOCOL = V3 / "protocol"
PRIVATE_AUDITS = V3 / "audits" / "private"
DECISION_LOG = V3 / "DECISION_LOG.md"

# Inputs are read, never written. Tier names follow EVALUATION_PROTOCOL.md §1.
T1_SCIFACT = ("data/processed/standard/scifact_train.jsonl", "data/processed/standard/scifact_validation.jsonl")
CORPUS = "data/raw/scifact/corpus.jsonl"
PUBMED_TRAIN_RAW = "data/raw/pubmed/train.txt"
EXPLORATORY = {
    "scifact_dev": "data/processed/standard/scifact_final.jsonl",
    "pubmed_dev": "data/raw/pubmed/validation.txt",
    "pubmed_test": "data/raw/pubmed/final.txt",
}
PUBMED_USED = ("data/processed/standard/pubmed_train.jsonl", "v2/runs/followup-01/data/pubmed_train.jsonl")


def contained(*parts: str | Path) -> Path:
    target = V3.joinpath(*parts).resolve()
    if not target.is_relative_to(V3):
        raise ValueError(f"Refusing a path outside v3/: {target}")
    return target


def config() -> dict:
    return read_json(V3 / "config.json")


def fingerprint(paths: list[str]) -> dict[str, str]:
    return {path: sha256(local(path)) for path in paths}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def derived_seed(*parts) -> int:
    """A 31-bit seed from a SeedSequence over hashed parts: distinct inputs give unrelated random streams.

    Replaces additive seeds (seed + epoch), under which consecutive pre-registered seeds replayed each other's
    shuffles shifted by one epoch (independent review finding A1).
    """
    import numpy as np

    words = [int.from_bytes(hashlib.sha256(str(p).encode()).digest()[:4], "big") for p in parts]
    return int(np.random.SeedSequence(words).generate_state(1)[0] & 0x7FFFFFFF)


def write_protocol(name: str, value) -> Path:
    path = contained("protocol", name)
    write_json(path, value)
    return path


__all__ = ["V3", "PROTOCOL", "PRIVATE_AUDITS", "DECISION_LOG", "T1_SCIFACT", "CORPUS", "PUBMED_TRAIN_RAW",
           "EXPLORATORY", "PUBMED_USED", "contained", "config", "fingerprint", "digest", "write_protocol",
           "local", "read_json", "sha256", "write_json"]


def approved(keyword: str, name: str, log_text: str | None = None) -> bool:
    """True only if a line consisting solely of ``KEYWORD: name`` is in the decision log.

    Inline mentions (prose, backticks, fenced code blocks, HTML comments) never count as approvals.
    """
    import re

    text = log_text if log_text is not None else (DECISION_LOG.read_text(encoding="utf-8")
                                                  if DECISION_LOG.exists() else "")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$", "", text, flags=re.DOTALL | re.MULTILINE)
    return re.search(rf"^{re.escape(keyword)}: {re.escape(name)}[ \t]*\r?$", text, re.MULTILINE) is not None
