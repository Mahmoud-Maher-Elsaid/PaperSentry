"""PaperSentry V3 protocol tooling (R0-R5). There is deliberately no training command."""

import argparse
import json

from papersentry_v3 import assets, audits, gates, protocol, selfcheck
from papersentry_v3.paths import contained
from papersentry_v3.runner import RunRecorder

COMMANDS = ("assets", "licence", "groups", "reserve", "folds", "seal-pubmed", "audit-sheets", "audit-summary",
            "scorer-selfcheck", "dry-run", "gates", "confirm-grouping")


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=COMMANDS)
    cli.add_argument("--threshold", type=float, help="groups: embedding threshold (default from config)")
    cli.add_argument("--status", help="groups: threshold status text, e.g. 'confirmed by grouping audit'")
    cli.add_argument("--name", help="licence/audit-summary: entry name")
    cli.add_argument("--set", dest="licence_status", help="licence: verified|reported|discrepancy|unverified")
    cli.add_argument("--source", help="licence: where the licence was read")
    cli.add_argument("--licence", help="licence: licence identifier")
    args = cli.parse_args(argv)
    if args.command == "assets":
        result = {"assets": assets.verify(), "licences": assets.write_ledger()}
    elif args.command == "licence":
        result = assets.set_licence(args.name, args.licence_status, args.source or "", args.licence)
    elif args.command == "groups":
        result = protocol.build_groups(args.threshold, args.status)["audit"]
    elif args.command == "reserve":
        entry = protocol.build_reserve()
        result = {k: v for k, v in entry.items() if k != "ids"}
    elif args.command == "folds":
        result = protocol.build_folds()
    elif args.command == "confirm-grouping":
        result = protocol.confirm_grouping()
    elif args.command == "seal-pubmed":
        entry = protocol.seal_pubmed()
        result = {k: v for k, v in entry.items() if k != "ids"}
    elif args.command == "audit-sheets":
        result = protocol.create_audit_sheets()
    elif args.command == "audit-summary":
        names = [args.name] if args.name else list(audits.SHEETS)
        result = {n: audits.summarise(n) for n in names}
    elif args.command == "scorer-selfcheck":
        result = selfcheck.run()
    elif args.command == "dry-run":
        with RunRecorder("dry-run", {"command": "dry-run"}, {}) as record:
            result = protocol.dry_run()
            record.metrics = {"folds": len(result["folds"])}
        contained("protocol", "dry_run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:
        result = gates.readiness()
    print(json.dumps(result, indent=2, default=str))
    return 0
