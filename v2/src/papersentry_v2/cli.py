"""V2 command line. All writes target V2 and final metrics require explicit exploratory intent."""

import argparse
import json
import logging

from papersentry.utils.locking import exclusive
from papersentry.utils.paths import read_json
from papersentry_v2.budget import BudgetExpired, usable_minutes
from papersentry_v2.context import V2, baseline, config, contained, open_run, run_dir
from papersentry_v2.inputs import capacity, prepare


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("plan", "prepare", "train", "calibrate", "explain", "evaluate", "status"))
    cli.add_argument("--run-id", default="followup-01")
    cli.add_argument("--budget-minutes", type=float)
    cli.add_argument("--stop-at", help="ISO 8601 cutoff with UTC offset")
    cli.add_argument("--pubmed-abstracts", type=int)
    cli.add_argument("--scifact-only", action="store_true", help="prepare the two SciFact models alone")
    cli.add_argument("--task", choices=("all", "scifact", "pubmed"), default="all")
    cli.add_argument("--claim-id", type=int, help="use this internal validation claim for the explanation")
    cli.add_argument("--exploratory", action="store_true", help="acknowledge prior exposure to the official final split")
    return cli


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "evaluate" and not args.exploratory:
        parser().error("evaluate requires --exploratory because the official final split has been evaluated before")
    cfg = config()
    minutes = args.budget_minutes if args.budget_minutes is not None else cfg["default_budget_minutes"]
    cutoff = args.stop_at or cfg["default_stop_at"]
    try:
        if args.command == "plan":
            results, _, reference = baseline()
            result = capacity(results, cfg, usable_minutes(minutes, cutoff), args.pubmed_abstracts)
            result["standard"] = reference
        else:
            folder = run_dir(args.run_id)
            with exclusive(contained(V2, ".cache", f"{args.run_id}.lock")):
                if args.command != "status":
                    logs = contained(folder, "logs")
                    logs.mkdir(parents=True, exist_ok=True)
                    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                                        handlers=[logging.StreamHandler(), logging.FileHandler(
                                            logs / "operations.log", encoding="utf-8")])
                manifest_file = contained(folder, "manifest.json")
                if args.command == "prepare" and not manifest_file.exists():
                    prepared = prepare(folder, cfg, usable_minutes(minutes, cutoff), args.pubmed_abstracts,
                                       args.scifact_only)
                    result = {"signature": prepared["signature"], "run_id": args.run_id, "plan": prepared["plan"],
                              "scifact_only": prepared["scifact_only"]}
                else:
                    manifest = open_run(folder)
                    if args.command == "prepare":
                        if ((args.pubmed_abstracts is not None and
                             args.pubmed_abstracts != manifest["plan"]["pubmed_abstracts"])
                                or (args.scifact_only and not manifest["scifact_only"])):
                            raise ValueError("Prepared settings are frozen under this run ID.")
                        result = {"signature": manifest["signature"], "plan": manifest["plan"], "already_prepared": True}
                    elif args.command == "status":
                        result = {"signature": manifest["signature"], "standard": manifest["standard"]}
                        for name in ("training_budget.json", "selection.json", "exploratory_started.json",
                                     "exploratory_results.json"):
                            path = contained(folder, name)
                            if path.exists():
                                result[name] = read_json(path)
                    else:
                        from papersentry_v2 import workflow

                        if args.command == "train":
                            result = workflow.train(folder, manifest, minutes, cutoff, args.task)
                        elif args.command == "calibrate":
                            result = workflow.calibrate(folder, manifest, cutoff)
                        elif args.command == "explain":
                            result = workflow.explain_validation(folder, manifest, args.claim_id)
                        else:
                            result = workflow.evaluate_exploratory(folder, manifest, cutoff)
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as err:
        logging.error("%s", err)
        return 75 if isinstance(err, BudgetExpired) else 1
    except KeyboardInterrupt:
        logging.warning("Interrupted. The last complete epoch remains available for resume.")
        return 130
