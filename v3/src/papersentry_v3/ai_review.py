"""D-037: validate and reconcile the two AI passes without editing the human audit."""

import csv
import io
from collections import Counter
from datetime import UTC, datetime

from papersentry.utils.paths import atomic_bytes, read_json, sha256
from papersentry_v3 import audits, review, seal
from papersentry_v3.access import RESERVE
from papersentry_v3.paths import approved, contained

RULE = "D-037"
THRESHOLD = 0.65
APPROVAL = "scifact-grouping-d037"
CODEX = "OpenAI Codex | blinded first-pass AI review"
CLAUDE = "Claude | archived AI proposal"
FINAL = "grouping.ai_assisted_final.csv"
CONFIDENCE = ("low", "medium", "high")
VERDICTS = {"YES", "NO", "UNSURE"}
FROZEN = {
    "manifest_sha256": "afb9ee1ef463bf77f77945a794b0ed42c7bea3f28d1ffe00b3af7f0032580077",
    "official_sha256": "ba826a66a0d62967b62a072e671ba5a8450404c059184b956d484b22d9793498",
    "claude_sha256": "77ea06a570b2786748e7be093c913d24aa189769135e08d06de529000cc9da2b",
    "codex_sha256": "0b7c759d1138422d2952bc60dea8f9a9e257af45946abb489a71b7f82890565a",
}


def _private(name: str):
    return contained("audits", "private", name)


def _read_csv(path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source, strict=True))


def _ordered(rows: list[dict]) -> list[dict]:
    ids = [str(row.get("item_id")) for row in rows]
    if len(ids) != 50 or set(ids) != {str(i) for i in range(50)}:
        raise ValueError("Grouping review must contain each of the 50 canonical IDs exactly once.")
    return sorted(rows, key=lambda row: int(row["item_id"]))


def _reconcile(item: int, codex: str, claude: str) -> str:
    if {codex, claude} - VERDICTS:
        raise ValueError("Invalid AI verdict.")
    return codex if item != 10 and codex == claude else "UNSURE"


def _inputs() -> tuple[list[dict], dict, dict]:
    if not approved("AI_GROUPING_AUTHORIZATION", APPROVAL):
        raise PermissionError("D-037 requires the project lead's logged AI-only authorization.")
    paths = {"manifest_sha256": contained("protocol", "audits", "grouping.json"),
             "official_sha256": _private("grouping.csv"),
             "claude_sha256": _private("grouping.ai_proposed.csv"),
             "codex_sha256": _private("grouping.codex_blind.json")}
    hashes = {key: sha256(path) for key, path in paths.items()}
    if hashes != FROZEN:
        raise ValueError("D-037 frozen manifest, official sheet, or AI first-pass file has changed.")
    official = _ordered(_read_csv(paths["official_sha256"]))
    claude = _ordered(_read_csv(paths["claude_sha256"]))
    blind = read_json(paths["codex_sha256"])
    observed = datetime.fromisoformat(blind["timestamp_utc"])
    if (blind["provenance"] != CODEX or observed.utcoffset() != UTC.utcoffset(observed)
            or observed > datetime.now(UTC)
            or any(blind[key] != hashes[key] for key in ("manifest_sha256", "official_sha256"))):
        raise ValueError("Blinded first-pass provenance does not match the frozen sample.")
    manifest = review._check_frozen("grouping", official)
    if (manifest["created_sheet_sha256"] != hashes["official_sha256"]
            or any(row["human_overlapping"].strip() for row in official)):
        raise ValueError("AI review requires the original unfilled official sheet.")
    reserve = seal.sealed_ids(RESERVE)
    if not reserve:
        raise ValueError("The protected internal reserve is missing.")
    expected, forced = [], []
    matrix = Counter()
    for item, original, proposed, independent in zip(
        manifest["items"], official, claude, _ordered(blind["items"]), strict=True,
    ):
        i = item["item_id"]
        if any(proposed.get(k) != original[k] for k in ("id_left", "id_right", "id_cosine", "left_claim", "right_claim")):
            raise ValueError(f"Claude proposal does not match frozen pair {i}.")
        pair = tuple(int(original[key]) for key in ("id_left", "id_right"))
        if pair[0] == pair[1] or reserve.intersection(pair):
            raise ValueError(f"Audit pair {i} intersects the sealed reserve or repeats a claim.")
        cv = independent["verdict"]
        av = proposed["ai_proposed_verdict"].strip().upper()
        final = _reconcile(i, cv, av)
        matrix[f"{cv}|{av}"] += 1
        confidence = [independent["confidence"], proposed["ai_confidence"].strip().lower()]
        rationale = independent["rationale"].strip()
        if any(c not in CONFIDENCE for c in confidence) or not rationale or len(rationale) > 400:
            raise ValueError(f"Invalid confidence or rationale for audit item {i}.")
        if i == 10:
            rationale = "Project lead fixed UNSURE. " + rationale
        elif cv != av:
            rationale = "AI passes disagree. " + rationale
        if final != "NO":
            forced.append(pair)
        expected.append({"item_id": str(i), "final_ai_verdict": final,
                         "confidence": "low" if final == "UNSURE" else min(confidence, key=CONFIDENCE.index),
                         "rationale": rationale, "codex_verdict": cv, "claude_verdict": av,
                         "reviewer_provenance": f"{CODEX}; {CLAUDE}", "timestamp_utc": blind["timestamp_utc"],
                         "manifest_identities_digest": manifest["identities_digest"], **hashes})
    verdicts = [row["final_ai_verdict"].lower() for row in expected]
    summary = {"rule": RULE, "method": "ai-assisted-only", "human_annotations": False, "complete": True,
               "items": len(expected), "counts": dict(Counter(verdicts)), "threshold": THRESHOLD,
               "bin_counts": audits._grouping_bins(manifest, verdicts), "agreement_table": dict(sorted(matrix.items())),
               "disagreements": sum(n for key, n in matrix.items() if len(set(key.split("|"))) > 1),
               "forced_pair_count": len(forced), "timestamp_utc": blind["timestamp_utc"],
               "manifest_identities_digest": manifest["identities_digest"], **hashes}
    return expected, summary, {"pairs": forced}


def finalise() -> dict:
    """Write a new private CSV only after all original inputs validate."""
    expected, _, _ = _inputs()
    destination = _private(FINAL)
    if not destination.exists():
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(expected[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(expected)
        atomic_bytes(destination, buffer.getvalue().encode("utf-8"))
    return validate()[0]


def validate() -> tuple[dict, list[tuple[int, int]]]:
    """Recompute the adjudication and fail closed if any row or provenance changed."""
    expected, summary, edges = _inputs()
    destination = _private(FINAL)
    if _ordered(_read_csv(destination)) != expected:
        raise ValueError("Final AI audit differs from the validated reconciliation.")
    return summary | {"final_ai_audit_sha256": sha256(destination)}, edges["pairs"]
