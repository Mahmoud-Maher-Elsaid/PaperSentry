"""Data-access tiers (EVALUATION_PROTOCOL.md §1). Loaders here are the only V3 entry points to labelled data."""


from papersentry.data.schema import LABELS, corpus, pubmed
from papersentry.utils.paths import json_lines
from papersentry_v3.paths import CORPUS, EXPLORATORY, T1_SCIFACT, approved, local
from papersentry_v3.seal import sealed_ids

RESERVE = "scifact-internal-reserve"


class TierError(PermissionError):
    pass


def claim_label(row: dict) -> str:
    labels = {item["label"] for items in row["evidence"].values() for item in items}
    if not labels:
        return "NEI"
    return labels.pop() if len(labels) == 1 else "MIXED"


def t1_all() -> list[dict]:
    """All 775 T1 claims INCLUDING the sealed reserve. Protocol construction only (grouping, sealing, fold
    building); a test restricts callers to access.py and protocol.py."""
    rows = [row for path in T1_SCIFACT for row in json_lines(local(path))]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate claim IDs across the training pool.")
    return rows


def training_pool() -> list[dict]:
    """Training-pool claims available for CV: the sealed internal reserve is always excluded."""
    reserve = sealed_ids(RESERVE)
    if not reserve:
        raise TierError("The internal reserve is not sealed; refusing to expose an unfiltered training pool.")
    return [row for row in t1_all() if row["id"] not in reserve]


def shared_corpus() -> dict[int, dict]:
    """Tier T0: unlabelled abstract text, open to retrieval at any time."""
    return corpus(local(CORPUS))


def exploratory(name: str, *, log_text: str | None = None) -> list[dict]:
    """Tier T3 (already-evaluated final splits). Refused unless the decision log approves this access."""
    if name not in EXPLORATORY:
        raise KeyError(name)
    if not approved("EXPLORATORY_ACCESS", name, log_text):
        raise TierError(f"{name} is exploratory (already evaluated); log 'EXPLORATORY_ACCESS: {name}' first.")
    path = local(EXPLORATORY[name])
    return list(pubmed(path)) if path.suffix == ".txt" else json_lines(path)


__all__ = ["LABELS", "RESERVE", "TierError", "claim_label", "t1_all", "training_pool", "shared_corpus",
           "exploratory"]
