"""Explain an internal validation claim of a frozen V2 run with the audited adaptive integrator.

Usage (from the project root):
    .venv/Scripts/python.exe v2/explain.py --run-id followup-01 --claim-id 22

The run is opened through the same integrity check as every V2 command (manifest digest, bound source
hashes, STANDARD inputs). Output: v2/runs/<run-id>/explanations/adaptive/validation-<claim>.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402, F401, I001  (V2 cache redirection, offline mode and import paths first)

from papersentry.utils.locking import exclusive  # noqa: E402
from papersentry_v2.context import V2, contained, open_run, run_dir  # noqa: E402
from papersentry_v2_ig import explain_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", default="followup-01")
    cli.add_argument("--claim-id", type=int, help="internal validation claim with an annotated rationale")
    args = cli.parse_args(argv)
    folder = run_dir(args.run_id)
    with exclusive(contained(V2, ".cache", f"{args.run_id}.lock")):
        result = explain_run(folder, open_run(folder), args.claim_id)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0 if result["converged"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
