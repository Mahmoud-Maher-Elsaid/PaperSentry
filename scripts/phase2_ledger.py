"""Frozen-artifact fingerprint ledger for Phase 2 (before / after / compare).

Scope: every file under v3/runs (all experiments and checkpoints), v3/results/FINAL_JRV (except the render folder
final/, the new phase2/ folder, the append-only RUN_LOG.md and logs/, and the placeholder notebook_check.json that
Phase 2 moves aside), v3/protocol (seal, groups, access record), v3/audits, v3/diagnostics, v3/configs, v2, artifacts,
data. The decision log is append-only: its BEFORE bytes must be an exact prefix of the AFTER bytes.

Usage: python scripts/phase2_ledger.py before|after

The first `after` run wrote FROZEN_LEDGER_AFTER.json and FROZEN_LEDGER_COMPARE.json; both are kept unchanged. Later
`after` runs write FROZEN_LEDGER_RECHECK.json and FROZEN_LEDGER_RECHECK_COMPARE.json. A recheck is "accepted" only if
it is identical to BEFORE, or if its only differences are the files in the operator-approved LEDGER_EXCEPTION.json
(D-050) and each such file still has exactly the SHA-256 recorded there. Any other change, a missing or added file,
a broken decision-log prefix, or a changed original ledger file is not accepted.

D-052 (operator-approved): the BEFORE bytes of the decision log were lost when a checkout rewrote its line endings and
git had normalised them. For this one file only, the byte-prefix check is replaced, when LEDGER_EXCEPTION_D052.json
exists, by: (a) the git-recorded versions at the commits listed there, after CRLF->LF normalisation, are each a prefix
of the normalised current file; and (b) the pinned D-052 baseline bytes (length and SHA-256) are an exact byte prefix
of the current file. Both must hold. No other check changes.

D-056/D-058 (operator-approved): a later rewrite removed the CR bytes from the decision log, so the D-052 baseline
(b) can no longer hold byte for byte. When v3/results/FINAL_JRV/phase3/LEDGER_EXCEPTION_D056.json exists, (b) is
satisfied instead by decision_log_d056(): the blob at the commit listed there and the pinned D-058 baseline must both
be exact byte prefixes of the current file. Check (a) is unchanged.
"""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "v3" / "results" / "FINAL_JRV" / "phase2"
TREES = ["v3/runs", "v3/results/FINAL_JRV", "v3/protocol", "v3/audits", "v3/diagnostics", "v3/configs", "v2",
         "artifacts", "data"]
EXCLUDE_PREFIX = ["v3/results/FINAL_JRV/final/", "v3/results/FINAL_JRV/phase2/", "v3/results/FINAL_JRV/logs/",
                  "v3/results/FINAL_JRV/phase3/"]  # phase3/: new Phase 3 outputs only (D-053)
EXCLUDE_FILE = {"v3/results/FINAL_JRV/RUN_LOG.md", "v3/results/FINAL_JRV/notebook_check.json"}
APPEND_ONLY = "v3/DECISION_LOG.md"
EXCEPTION = OUT / "LEDGER_EXCEPTION.json"
EXCEPTION_D052 = OUT / "LEDGER_EXCEPTION_D052.json"
EXCEPTION_D056 = ROOT / "v3" / "results" / "FINAL_JRV" / "phase3" / "LEDGER_EXCEPTION_D056.json"


def git_blob(commit: str, rel: str) -> bytes:
    return subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", "show", f"{commit}:{rel}"], cwd=ROOT,
                          capture_output=True, check=True).stdout


def decision_log_d056() -> dict:
    """D-056/D-058 check: git blob and pinned baseline are both exact byte prefixes; ok False if no exception file."""
    if not EXCEPTION_D056.exists():
        return {"ok": False, "exception_file": None}
    exc = json.loads(EXCEPTION_D056.read_text(encoding="utf-8"))
    cur = (ROOT / APPEND_ONLY).read_bytes()
    blob_ok = cur.startswith(git_blob(exc["git_commit"], APPEND_ONLY))
    base = exc["baseline"]
    base_ok = len(cur) >= base["bytes"] and hashlib.sha256(cur[:base["bytes"]]).hexdigest() == base["sha256"]
    return {"ok": blob_ok and base_ok, "exception_file": EXCEPTION_D056.name,
            "git_blob_byte_prefix": blob_ok, "baseline_byte_prefix_unchanged": base_ok}


def decision_log_d052() -> dict:
    """D-052 content check for the decision log; returns ok False if the exception file is absent."""
    if not EXCEPTION_D052.exists():
        return {"ok": False, "exception_file": None}
    exc = json.loads(EXCEPTION_D052.read_text(encoding="utf-8"))
    cur = (ROOT / APPEND_ONLY).read_bytes()
    norm = cur.replace(b"\r\n", b"\n")
    commits = {c: norm.startswith(git_blob(c, APPEND_ONLY).replace(b"\r\n", b"\n")) for c in exc["git_commits"]}
    base = exc["baseline"]
    base_ok = len(cur) >= base["bytes"] and hashlib.sha256(cur[:base["bytes"]]).hexdigest() == base["sha256"]
    d056 = decision_log_d056() if not base_ok else None
    return {"ok": all(commits.values()) and (base_ok or bool(d056 and d056["ok"])),
            "exception_file": EXCEPTION_D052.name, "git_versions_normalised_prefix": commits,
            "baseline_byte_prefix_unchanged": base_ok, "d056": d056}


def sha(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    left = limit
    with path.open("rb") as f:
        while chunk := f.read(1 << 22 if left is None else min(1 << 22, left)):
            h.update(chunk)
            if left is not None:
                left -= len(chunk)
                if left <= 0:
                    break
    return h.hexdigest()


def files() -> list[str]:
    out = []
    for tree in TREES:
        for p in (ROOT / tree).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(ROOT).as_posix()
                if rel in EXCLUDE_FILE or any(rel.startswith(x) for x in EXCLUDE_PREFIX):
                    continue
                out.append(rel)
    return sorted(out)


def ledger() -> dict:
    names = files()
    with ThreadPoolExecutor(8) as pool:
        digests = list(pool.map(lambda r: sha(ROOT / r), names))
    log = ROOT / APPEND_ONLY
    return {"created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"), "trees": TREES,
            "excluded_prefixes": EXCLUDE_PREFIX, "excluded_files": sorted(EXCLUDE_FILE),
            "files": dict(zip(names, digests, strict=True)), "file_count": len(names),
            "append_only": {APPEND_ONLY: {"bytes": log.stat().st_size, "sha256": sha(log)}}}


def compare(before: dict, after: dict) -> dict:
    b, a = before["files"], after["files"]
    changed = sorted(k for k in b if k in a and a[k] != b[k])
    missing = sorted(k for k in b if k not in a)
    added = sorted(k for k in a if k not in b)
    log = before["append_only"][APPEND_ONLY]
    prefix_ok = sha(ROOT / APPEND_ONLY, log["bytes"]) == log["sha256"]
    return {"identical": not changed and not missing and not added and prefix_ok, "changed": changed,
            "missing": missing, "added": added, "decision_log_prefix_unchanged": prefix_ok,
            "files_compared": len(b)}


def evaluate(led: dict, result: dict) -> dict:
    """Apply the operator-approved exceptions (D-050 heartbeat, D-052 decision log) to a comparison result."""
    exc = json.loads(EXCEPTION.read_text(encoding="utf-8")) if EXCEPTION.exists() else {"files": {}}
    originals_ok = all(sha(OUT / n) == h for n, h in exc.get("original_ledgers_sha256", {}).items())
    d052 = decision_log_d052()
    log_ok = result["decision_log_prefix_unchanged"] or d052["ok"]
    exc_ok = (not result["missing"] and not result["added"] and log_ok
              and set(result["changed"]) <= set(exc["files"])
              and all(led["files"].get(k) == v["after_sha256"] for k, v in exc["files"].items()
                      if k in result["changed"]))
    return result | {"exception_file": "LEDGER_EXCEPTION.json" if EXCEPTION.exists() else None,
                     "changed_files_covered_by_exception": sorted(set(result["changed"]) & set(exc["files"])),
                     "original_ledgers_unchanged": originals_ok, "decision_log_d052": d052,
                     "accepted": originals_ok and (result["identical"] or exc_ok)}


if __name__ == "__main__":
    mode = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "before":
        target = OUT / "FROZEN_LEDGER_BEFORE.json"
        if target.exists():
            sys.exit("BEFORE ledger already exists; it is written once.")
        led = ledger()
        target.write_text(json.dumps(led, indent=1), encoding="utf-8")
        print(f"BEFORE ledger: {led['file_count']} files")
    else:
        led = ledger()
        before = json.loads((OUT / "FROZEN_LEDGER_BEFORE.json").read_text(encoding="utf-8"))
        result = compare(before, led)
        if not (OUT / "FROZEN_LEDGER_AFTER.json").exists():
            (OUT / "FROZEN_LEDGER_AFTER.json").write_text(json.dumps(led, indent=1), encoding="utf-8")
            (OUT / "FROZEN_LEDGER_COMPARE.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
            result["accepted"] = result["identical"]
        else:
            result = evaluate(led, result)
            (OUT / "FROZEN_LEDGER_RECHECK.json").write_text(json.dumps(led, indent=1), encoding="utf-8")
            (OUT / "FROZEN_LEDGER_RECHECK_COMPARE.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps({k: (v if not isinstance(v, list) else v[:20]) for k, v in result.items()}, indent=1))
        sys.exit(0 if result["accepted"] else 9)
