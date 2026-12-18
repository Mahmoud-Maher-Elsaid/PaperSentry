"""Manual audit sheets (private, contain text) and numbers-only manifests and summaries (committable).

Sheets live in v3/audits/private/ (git-ignored). Manifests and summaries live in v3/protocol/audits/ and hold
identifiers, hashes, counts and confidence intervals only.
"""

import csv
import math
import random
from collections import Counter

from papersentry.utils.paths import read_json, sha256, write_json
from papersentry_v3.paths import PRIVATE_AUDITS, contained, digest

SHEETS = {
    "grouping": {"verdict": "human_overlapping", "allowed": ("yes", "no", "unsure"),
                 "question": "Do the two claims express the same or an overlapping proposition (including rewording "
                             "or negation of each other), so that training on one leaks information about the other?"},
    "hard_negatives": {"verdict": "human_relevant", "allowed": ("yes", "no", "unsure"),
                       "question": "Is this sentence relevant evidence (supporting or contradicting) for the claim? "
                                   "Gold rationale text is shown for reference."},
    "contradictions": {"verdict": "human_usable", "allowed": ("yes", "no", "unsure"),
                       "question": "Is the generated claim fluent AND a genuine contradiction of the original, such "
                                   "that the original's evidence would CONTRADICT it? Answer yes only if both hold."},
}


def wilson(successes: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


PUBLIC_FIELDS = {"item_id", "bin", "source", "rule"}


def write_sheet(name: str, items: list[dict], private_rows: list[dict], seed: int) -> dict:
    """Identifiers that could imply labels (claim, document, sentence IDs) go to the private sheet only; the manifest
    keeps item IDs, sampling strata and a digest of the private identifiers, so the sample stays verifiable."""
    spec = SHEETS[name]
    identities = [{k: v for k, v in item.items() if k not in PUBLIC_FIELDS} for item in items]
    private_rows = [{"item_id": row["item_id"], **{f"id_{k}": v for k, v in ident.items()},
                     **{k: v for k, v in row.items() if k != "item_id"}}
                    for row, ident in zip(private_rows, identities, strict=True)]
    items = [{k: v for k, v in item.items() if k in PUBLIC_FIELDS} for item in items]
    sheet = PRIVATE_AUDITS / f"{name}.csv"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = contained("protocol", "audits", f"{name}.json")
    if manifest_path.exists():
        raise FileExistsError(f"Audit {name} already created; its sample is frozen.")
    columns = ["item_id", *[k for k in private_rows[0] if k != "item_id"], spec["verdict"], "notes"]
    with sheet.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in private_rows:
            writer.writerow(row | {spec["verdict"]: "", "notes": ""})
    manifest = {"audit": name, "seed": seed, "items": items, "question": spec["question"],
                "allowed_verdicts": list(spec["allowed"]), "verdict_column": spec["verdict"],
                "sheet": f"v3/audits/private/{name}.csv (git-ignored; contains text)",
                "identities_digest": digest(identities),
                "created_sheet_sha256": sha256(sheet), "status": "awaiting human verdicts"}
    write_json(manifest_path, manifest)
    return manifest


def summarise(name: str) -> dict:
    manifest = read_json(contained("protocol", "audits", f"{name}.json"))
    spec = SHEETS[name]
    with (PRIVATE_AUDITS / f"{name}.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [r["item_id"] for r in rows] != [str(item["item_id"]) for item in manifest["items"]]:
        raise ValueError(f"Audit {name}: sheet items differ from the frozen manifest.")
    identities = [{k[3:]: _number(v) for k, v in r.items() if k.startswith("id_")} for r in rows]
    if digest(identities) != manifest["identities_digest"]:
        raise ValueError(f"Audit {name}: sheet identifiers differ from the frozen manifest.")
    verdicts = [r[spec["verdict"]].strip().lower() for r in rows]
    invalid = [v for v in verdicts if v and v not in spec["allowed"]]
    if invalid:
        raise ValueError(f"Audit {name}: invalid verdicts {sorted(set(invalid))}.")
    counts = Counter(v or "missing" for v in verdicts)
    decided = counts["yes"] + counts["no"]
    summary = {"audit": name, "items": len(rows), "counts": dict(counts), "complete": counts["missing"] == 0,
               "yes_rate_among_decided": round(counts["yes"] / decided, 4) if decided else None,
               "yes_rate_wilson95": wilson(counts["yes"], decided)}
    if name == "grouping":
        summary["by_bin"] = _grouping_bins(manifest, verdicts)
    if name == "hard_negatives":
        summary["by_source"] = _by_field(manifest, verdicts, "source")
    if name == "contradictions":
        summary["by_rule"] = _by_field(manifest, verdicts, "rule")
        summary["usable_item_ids"] = [item["item_id"] for item, v in zip(manifest["items"], verdicts, strict=True)
                                      if v == "yes"]
    write_json(contained("protocol", "audits", f"{name}_summary.json"), summary)
    return summary


def _number(value: str):
    try:
        return int(value)
    except ValueError:
        return float(value)


def _by_field(manifest: dict, verdicts: list[str], field: str) -> dict:
    out = {}
    for item, verdict in zip(manifest["items"], verdicts, strict=True):
        out.setdefault(item[field], Counter())[verdict or "missing"] += 1
    return {k: dict(v) | {"wilson95_yes": wilson(v["yes"], v["yes"] + v["no"])} for k, v in out.items()}


def _grouping_bins(manifest: dict, verdicts: list[str]) -> dict:
    out = {}
    for item, verdict in zip(manifest["items"], verdicts, strict=True):
        out.setdefault(f"{item['bin'][0]:.2f}-{item['bin'][1]:.2f}", Counter())[verdict or "missing"] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


def sample(items: list, n: int, seed: int) -> list:
    return random.Random(seed).sample(items, min(n, len(items)))


def usable_contradictions() -> list[int]:
    """Audit item IDs a human marked usable. Refuses until every generated example has a verdict."""
    path = contained("protocol", "audits", "contradictions_summary.json")
    if not path.exists() or not read_json(path)["complete"]:
        raise PermissionError("Generated contradictions need a completed manual audit before any use.")
    return read_json(path)["usable_item_ids"]
