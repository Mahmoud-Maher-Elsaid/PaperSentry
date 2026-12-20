"""Phase 3 frozen-artifact ledger (D-053): before / after, written to v3/results/FINAL_JRV/phase3/.

Reuses the Phase 2 ledger (same trees, same hashing) without touching any Phase 2 file.

before: fingerprints every frozen file, checks it against the original BEFORE ledger with the operator-approved
        exceptions (D-050 heartbeat, D-052 decision log), and also records the byte length and SHA-256 of the
        append-only RUN_LOG.md and DECISION_LOG.md.
after:  fingerprints again and requires (1) every frozen fingerprint identical to Phase 3 BEFORE (no file changed,
        missing or added, not even within the documented exceptions), (2) the original-ledger check still accepted,
        and (3) RUN_LOG.md and DECISION_LOG.md Phase 3 BEFORE bytes still an exact prefix (append-only).
        D-058: for DECISION_LOG.md only, (3) is satisfied instead by the operator-approved D-056 exception
        (phase2_ledger.decision_log_d056: git blob and pinned D-058 baseline both exact byte prefixes).

Usage: python scripts/phase3_ledger.py before|after      (exit 0 = accepted, 9 = not accepted)
"""

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_ledger as L  # noqa: E402

OUT = L.ROOT / "v3" / "results" / "FINAL_JRV" / "phase3"
APPEND = ["v3/results/FINAL_JRV/RUN_LOG.md", "v3/DECISION_LOG.md"]


def now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def append_state() -> dict:
    out = {}
    for rel in APPEND:
        b = (L.ROOT / rel).read_bytes()
        out[rel] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
    return out


def against_original(led: dict) -> dict:
    before = json.loads((L.OUT / "FROZEN_LEDGER_BEFORE.json").read_text(encoding="utf-8"))
    return L.evaluate(led, L.compare(before, led))


if __name__ == "__main__":
    mode = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    led = L.ledger()
    orig = against_original(led)
    if mode == "before":
        rec = {"created_utc": now(), "ledger": led, "append_only": append_state(), "against_original": orig}
        (OUT / "LEDGER_BEFORE.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        summary = {"files": led["file_count"], "against_original_accepted": orig["accepted"],
                   "changed_vs_original": orig["changed"]}
        print(json.dumps(summary, indent=1))
        sys.exit(0 if orig["accepted"] else 9)
    before = json.loads((OUT / "LEDGER_BEFORE.json").read_text(encoding="utf-8"))
    b, a = before["ledger"]["files"], led["files"]
    changed = sorted(k for k in b if k in a and a[k] != b[k])
    missing = sorted(k for k in b if k not in a)
    added = sorted(k for k in a if k not in b)
    prefix = {}
    for rel, st in before["append_only"].items():
        prefix[rel] = L.sha(L.ROOT / rel, st["bytes"]) == st["sha256"]
    d056 = L.decision_log_d056()
    if not prefix[L.APPEND_ONLY] and d056["ok"]:
        prefix[L.APPEND_ONLY] = "accepted via D-056 exception (D-058)"
    accepted = not changed and not missing and not added and all(prefix.values()) and orig["accepted"]
    cmp = {"created_utc": now(), "files_compared": len(b), "changed": changed, "missing": missing, "added": added,
           "append_only_prefix_unchanged": prefix, "decision_log_d056": d056, "against_original": orig, "accepted": accepted}
    (OUT / "LEDGER_AFTER.json").write_text(json.dumps({"created_utc": now(), "ledger": led,
                                                       "append_only": append_state()}, indent=1), encoding="utf-8")
    (OUT / "LEDGER_COMPARE.json").write_text(json.dumps(cmp, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in cmp.items() if k != "against_original"} |
                     {"against_original_accepted": orig["accepted"]}, indent=1))
    sys.exit(0 if accepted else 9)
