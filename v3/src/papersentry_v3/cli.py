"""PaperSentry V3 tooling. Protocol (R0-R5), human review workflow, and the gated E1-E5 trainer (R6)."""

import argparse
import json
import logging

from papersentry_v3 import ai_review, assets, audits, gates, protocol, review, selfcheck
from papersentry_v3.paths import contained
from papersentry_v3.runner import RunRecorder

COMMANDS = ("assets", "licence", "groups", "reserve", "folds", "seal-pubmed", "audit-sheets", "audit-summary",
            "scorer-selfcheck", "dry-run", "gates", "confirm-grouping", "review-sheet", "review-import",
            "review-agreement", "prepare-training", "precision-check", "train", "train-status", "results",
            "compare", "smoke-clean", "review-ai-grouping", "validate-ai-grouping", "fold-check")


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=COMMANDS)
    cli.add_argument("--threshold", type=float, help="groups: embedding threshold (default from config)")
    cli.add_argument("--status", help="groups: provisional status text; confirmation happens only via confirm-grouping")
    cli.add_argument("--name", help="licence/audit-summary/review-*: entry or audit name")
    cli.add_argument("--set", dest="licence_status", help="licence: verified|reported|discrepancy|unverified")
    cli.add_argument("--source", help="licence: where the licence was read")
    cli.add_argument("--licence", help="licence: licence identifier")
    cli.add_argument("--file", help="review-import: reviewer CSV inside v3/audits/private/")
    cli.add_argument("--reviewer", help="review-import: reviewer ID (initials or role)")
    cli.add_argument("--proposal", help="review-agreement: AI proposal CSV inside v3/audits/private/")
    cli.add_argument("--ai-assisted", action="store_true", help="confirm-grouping: authorised D-037 alternative")
    cli.add_argument("--experiment", help="train/train-status/results: E1..E5")
    cli.add_argument("--folds", default="0,1,2,3,4", help="train: comma-separated outer folds")
    cli.add_argument("--seeds", default="initial", help="train/results/compare: initial | shortlisted | list")
    cli.add_argument("--smoke", action="store_true", help="train/train-status: code-path check in v3/.cache/smoke")
    cli.add_argument("--max-epochs", type=int, help="train --smoke only: 1-3")
    cli.add_argument("--left", help="compare: experiment")
    cli.add_argument("--right", help="compare: reference experiment")
    cli.add_argument("--metric", default="pipeline:hybrid:abstract_label_only", help="compare: metric")
    args = cli.parse_args(argv)
    if args.ai_assisted and args.command != "confirm-grouping":
        cli.error("--ai-assisted applies only to confirm-grouping.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("transformers", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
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
        result = protocol.confirm_grouping(ai_assisted=args.ai_assisted)
    elif args.command == "review-ai-grouping":
        result = ai_review.finalise()
    elif args.command == "validate-ai-grouping":
        result = ai_review.validate()[0]
    elif args.command == "fold-check":
        result = protocol.verify_folds()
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
    elif args.command == "review-sheet":
        result = review.review_sheet(args.name or "grouping")
    elif args.command == "review-import":
        result = review.import_verdicts(args.name or "grouping", args.file, args.reviewer or "")
    elif args.command == "review-agreement":
        result = review.agreement(args.name or "grouping", args.proposal)
    elif args.command in ("prepare-training", "precision-check", "train", "train-status", "results", "compare",
                          "smoke-clean"):
        from papersentry_v3 import precision, runs, stats

        if args.command == "prepare-training":
            result = runs.prepare()
        elif args.command == "precision-check":
            result = precision.run_check()
        elif args.command == "train":
            folds = [int(f) for f in args.folds.split(",")]
            result = runs.train(args.experiment, folds, runs.seeds(args.seeds), args.smoke, args.max_epochs)
        elif args.command == "train-status":
            result = runs.status(args.experiment, args.smoke) | {"blockers": runs.blockers(args.experiment)}
        elif args.command == "results":
            result = stats.results(args.experiment, args.seeds)
        elif args.command == "compare":
            result = stats.compare(args.left, args.right, args.metric, args.seeds)
        else:
            result = {"removed_smoke_entries": runs.remove_smoke()}
    else:
        result = gates.readiness()
    print(json.dumps(result, indent=2, default=str))
    return 0
