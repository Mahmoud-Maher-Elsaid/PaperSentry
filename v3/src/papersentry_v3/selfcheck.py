"""Hand-computed scorer cases (worked out on paper; see tests). The official-script cross-check is separate."""

from datetime import UTC, datetime

from papersentry_v3 import scifact_metrics, scifact_open
from papersentry_v3.paths import write_protocol

ORIGINAL_GOLD = {
    1: {10: [{"label": "SUPPORT", "sentences": [1, 2]}, {"label": "SUPPORT", "sentences": [5]}],
        11: [{"label": "SUPPORT", "sentences": [0]}]},
    2: {20: [{"label": "CONTRADICT", "sentences": [3]}]},
    3: {},
}
ORIGINAL_PRED = {
    1: {10: {"label": "SUPPORT", "sentences": [1, 2, 7]}, 12: {"label": "SUPPORT", "sentences": [0]}},
    2: {20: {"label": "SUPPORT", "sentences": [3]}},
    3: {30: {"label": "CONTRADICT", "sentences": [1]}, 31: {"label": "NEI", "sentences": [2]}},
}
# 4 non-NEI abstracts, 3 gold abstracts, 6 predicted sentences, 5 gold rationale sentences.
ORIGINAL_EXPECTED = {
    "abstract_label_only": (1, 4, 3), "abstract_label_rationale": (1, 4, 3),
    "sentence_selection": (3, 6, 5), "sentence_selection_label": (2, 6, 5),
}
CAP_GOLD = {4: {40: [{"label": "SUPPORT", "sentences": [4]}]}, 5: {50: [{"label": "CONTRADICT", "sentences": [1, 2]}]}}
CAP_PRED = {4: {40: {"label": "SUPPORT", "sentences": [0, 1, 2, 4]}}, 5: {50: {"label": "CONTRADICT", "sentences": [1]}}}
# Rationale beyond the 3-sentence cap and a partially predicted rationale: label-correct, not rationalised.
CAP_EXPECTED = {"abstract_label_only": (2, 2, 2), "abstract_label_rationale": (0, 2, 2),
                "sentence_selection": (1, 5, 3), "sentence_selection_label": (1, 5, 3)}

OPEN_GOLD = {1: {10: "SUPPORT", 11: "CONTRADICT"}, 2: {20: "SUPPORT"}}
OPEN_JUDGED = {1: {10, 11, 12}, 2: {20, 21}}
OPEN_PRED = {1: {10: "SUPPORT", 11: "SUPPORT", 12: "SUPPORT", 13: "CONTRADICT"}, 2: {20: "SUPPORT", 22: "NEI"}}
OPEN_EXPECTED = {"correct": 2, "predicted": 5, "gold": 3, "judged_only_precision": 0.5, "unjudged": 1}


def _matches(result: dict, expected: dict) -> bool:
    return all((result[k]["correct"], result[k]["predicted"], result[k]["gold"]) == v for k, v in expected.items())


def run(write: bool = True) -> dict:
    original = scifact_metrics.evaluate(ORIGINAL_GOLD, ORIGINAL_PRED)
    capped = scifact_metrics.evaluate(CAP_GOLD, CAP_PRED)
    opened = scifact_open.evaluate(OPEN_GOLD, OPEN_JUDGED, OPEN_PRED)
    main = opened["abstract_label_only"]
    checks = {
        "original_counts": _matches(original, ORIGINAL_EXPECTED),
        "original_f1_label_only": abs(original["abstract_label_only"]["f1"] - 2 / 7) < 1e-12,
        "original_f1_selection": abs(original["sentence_selection"]["f1"] - 6 / 11) < 1e-12,
        "rationale_cap_and_partial": _matches(capped, CAP_EXPECTED),
        "open_counts": (main["correct"], main["predicted"], main["gold"]) == (2, 5, 3),
        "open_f1": abs(main["f1"] - 0.5) < 1e-12,
        "open_sensitivity": (opened["sensitivity_judged_only_precision"], opened["unjudged_predictions"]) == (0.5, 1),
    }
    result = {"passed": all(checks.values()), "checks": checks, "checked": datetime.now(UTC).isoformat(),
              "official_script_crosscheck": "pending: operator must place the official evaluator locally (R0)"}
    if write:
        write_protocol("scorer_selfcheck.json", result)
    return result
