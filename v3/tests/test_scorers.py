import pytest
from papersentry_v3 import scifact_metrics, scifact_open, selfcheck


def test_hand_computed_cases_pass():
    result = selfcheck.run(write=False)
    assert result["passed"], result["checks"]


def test_original_scorer_values():
    out = scifact_metrics.evaluate(selfcheck.ORIGINAL_GOLD, selfcheck.ORIGINAL_PRED)
    assert out["abstract_label_only"]["precision"] == pytest.approx(0.25)
    assert out["abstract_label_only"]["recall"] == pytest.approx(1 / 3)
    assert out["sentence_selection_label"]["f1"] == pytest.approx(2 * (1 / 3) * 0.4 / (1 / 3 + 0.4))


def test_nei_predictions_are_ignored_and_sentences_deduplicated():
    gold = {1: {10: [{"label": "SUPPORT", "sentences": [0]}]}}
    out = scifact_metrics.evaluate(gold, {1: {10: {"label": "SUPPORT", "sentences": [0, 0]},
                                              11: {"label": "NEI", "sentences": [1, 2]}}})
    assert out["abstract_label_only"]["predicted"] == 1
    assert out["sentence_selection"]["predicted"] == 1 and out["sentence_selection"]["f1"] == 1.0


def test_original_scorer_rejects_bad_input():
    with pytest.raises(ValueError):
        scifact_metrics.evaluate({}, {1: {}})
    with pytest.raises(ValueError):
        scifact_metrics.evaluate({1: {10: [{"label": "SUPPORT", "sentences": [0]},
                                           {"label": "CONTRADICT", "sentences": [1]}]}},
                                 {1: {10: {"label": "SUPPORT", "sentences": [0]}}})


def test_scifact_open_is_label_only_and_separate():
    out = scifact_open.evaluate(selfcheck.OPEN_GOLD, selfcheck.OPEN_JUDGED, selfcheck.OPEN_PRED)
    assert out["abstract_label_only"]["f1"] == pytest.approx(0.5)
    assert out["unjudged_predictions"] == 1
    assert "rationale" not in out["protocol"].lower().replace("rationale-aware", "")
    assert scifact_open.evaluate.__module__ != scifact_metrics.evaluate.__module__
    with pytest.raises(ValueError, match="judged"):
        scifact_open.evaluate({1: {10: "SUPPORT"}}, {1: set()}, {})
