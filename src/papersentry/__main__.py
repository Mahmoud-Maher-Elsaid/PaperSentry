"""PaperSentry's local experiment command-line interface."""

import argparse
import json
import logging
from sys import exit

from papersentry.utils.paths import local, write_json
from papersentry.utils.runtime import config_for, fetch_assets, hardware


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="standard", choices=("smoke", "standard", "extended"))
    parser.add_argument("command", choices=("assets", "doctor", "prepare", "train", "evaluate", "run",
                                           "figures", "report"))
    args = parser.parse_args()
    folder = local("artifacts", "logs", args.profile)
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(folder / "operations.log", encoding="utf-8")],
    )
    config = config_for(args.profile)
    from papersentry.utils.locking import exclusive

    try:
        with exclusive(local(".cache", "operations.lock")):
            if args.command == "assets":
                print(json.dumps(fetch_assets(), indent=2))
            elif args.command == "doctor":
                result = hardware()
                write_json(folder / "hardware.json", result)
                print(json.dumps(result, indent=2))
            elif args.command == "prepare":
                from papersentry.data.prepare import prepare

                result = prepare(args.profile, config)
                print(json.dumps({"pubmed": result["pubmed_audit"], "scifact": result["scifact_audit"]}, indent=2))
            elif args.command in {"train", "evaluate", "run"}:
                from papersentry.experiment import evaluate, train

                if args.command in {"train", "run"}:
                    train(args.profile, config)
                if args.command in {"evaluate", "run"}:
                    result = evaluate(args.profile, config)
                    print(f"Completed {args.profile.upper()} final evaluation: {result['signature']}")
            elif args.command == "figures":
                from papersentry.evaluation.figures import generate_figures

                print(generate_figures(args.profile))
            else:
                from papersentry.evaluation.report import build_report

                print(build_report(args.profile))
    except KeyboardInterrupt:
        logging.warning("Run interrupted. Rerun the same profile command to resume the last committed epoch.")
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
