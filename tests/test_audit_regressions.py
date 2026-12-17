"""Regression tests for defects confirmed by the independent audit (docs/CLAUDE_INDEPENDENT_AUDIT.md)."""

import torch

from papersentry.agents.workflow import Budget, audit
from papersentry.evaluation.metrics import verification, verification_counts
from papersentry.experiment import MATCHED_BUDGET, document_disjoint, training_config
from papersentry.retrieval.evidence import ClaimScorer
from papersentry.retrieval.index import Hit
from papersentry.training.checkpoint import Checkpoints
from papersentry.utils.paths import read_json
from papersentry.utils.runtime import config_for


def _doc(doc_id, label, confidence, indices):
    return {"doc_id": doc_id, "label": label, "confidence": confidence,
            "evidence": [{"index": i} for i in indices]}


def test_sentence_f1_ignores_rationales_of_non_directional_abstracts():
    """A-1: sentences shown for NEI or below-threshold abstracts are not asserted evidence."""
    claim = {"evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]}}
    report = {"threshold": 0.5, "documents": [
        _doc(1, "SUPPORT", 0.9, [0, 3]),        # directional: contributes 1 TP and 1 FP
        _doc(2, "NEI", 0.8, [0, 1, 2]),          # NEI: must not add false positives
        _doc(3, "CONTRADICT", 0.4, [5]),         # below threshold: must not add false positives
    ]}
    counts = verification_counts(claim, report)
    assert counts["sentences"] == (1, 1, 0)
    assert counts["sentences_all_assessed"] == (1, 5, 0)
    # Reading more NEI abstracts must leave the primary sentence metric unchanged.
    bigger = report | {"documents": report["documents"] + [_doc(9, "NEI", 0.99, [0, 1, 2])]}
    assert verification_counts(claim, bigger)["sentences"] == counts["sentences"]


class _Ranker:
    def probabilities(self, rows):
        import numpy as np
        return np.array([[0.4, 0.6] for _ in rows])


class _Verifier:
    def probabilities(self, rows):
        import numpy as np
        return np.array([[0.9, 0.05, 0.05] for _ in rows])


class _Index:
    def search(self, query, k, method):
        return [Hit(doc, 1.0 / doc) for doc in range(1, 31)][:k]


def test_budget_matched_single_pass_reads_the_agent_ceiling():
    """A-2: the matched control assesses as many abstracts as the agent may, in one round."""
    assert MATCHED_BUDGET.max_docs == Budget().max_docs == MATCHED_BUDGET.initial_docs
    docs = {i: {"title": f"Study {i}", "abstract": ["One.", "Two."]} for i in range(1, 31)}
    scorer = ClaimScorer("claim text", docs, _Ranker(), _Verifier())
    matched = audit("claim text", _Index(), scorer, 0.5, MATCHED_BUDGET, agentic=False)
    single = audit("claim text", _Index(), ClaimScorer("claim text", docs, _Ranker(), _Verifier()), 0.5,
                   agentic=False)
    agent = audit("claim text", _Index(), ClaimScorer("claim text", docs, _Ranker(), _Verifier()), 0.5)
    assert single["assessed_documents"] == Budget().initial_docs
    assert matched["assessed_documents"] == Budget().max_docs
    assert agent["assessed_documents"] <= matched["assessed_documents"]
    assert sum(event["action"] == "retrieve" for event in matched["action_trace"]) == 1


def test_document_disjoint_subset_excludes_claims_sharing_training_abstracts():
    """A-3: claim variants citing a training abstract are excluded from the sensitivity subset."""
    def row(cid, cited, evidence=None):
        return {"id": cid, "claim": "c", "cited_doc_ids": cited, "evidence": evidence or {}}

    training = [row(1, [10]), row(2, [20], {"30": [{"sentences": [0], "label": "SUPPORT"}]})]
    final = [row(5, [10]), row(6, [40]), row(7, [41], {"30": [{"sentences": [0], "label": "CONTRADICT"}]}),
             row(8, [50, 51])]
    assert document_disjoint(final, training) == [1, 3]
    assert document_disjoint(final, []) == [0, 1, 2, 3]
    subset = [final[i] for i in document_disjoint(final, training)]
    reports = [{"label": "NEI", "confidence": None, "abstained": True, "conflicting_model_signals": False,
                "assessed_documents": 0, "latency_seconds": 0.0, "threshold": 0.5, "documents": []}] * len(subset)
    assert verification(subset, reports)["n_claims"] == 2


def test_profiles_give_each_family_a_validated_epoch_budget():
    """A-4: STANDARD no longer gives SciFact heads and the BiLSTM only two epochs."""
    standard = config_for("standard")
    assert training_config(standard, "verification")["epochs"] >= 6
    assert training_config(standard, "bilstm")["epochs"] >= 6
    assert training_config(standard, "roles")["epochs"] == standard["epochs_by_kind"]["roles"]
    assert training_config({"epochs": 3}, "ranking")["epochs"] == 3
    for profile in ("smoke", "standard", "extended"):
        config = config_for(profile)
        assert all(training_config(config, kind)["epochs"] >= 1
                   for kind in ("roles", "bilstm", "verification", "ranking"))
        assert config["patience"] >= 1 and config["bootstrap"] >= 1


def test_checkpoints_keep_only_last_and_best_generations(tmp_path):
    """A-5: superseded epoch files are pruned after the index commits; references stay loadable."""
    store = Checkpoints(tmp_path / "ckpt", "sig")
    for epoch, best in ((0, True), (1, False), (2, False)):
        store.save({"epoch": epoch, "model": {"w": torch.tensor([float(epoch)])}}, best=best)
    files = sorted(path.name for path in (tmp_path / "ckpt").glob("epoch-*.pt"))
    assert files == ["epoch-0000.pt", "epoch-0002.pt"]
    index = read_json(tmp_path / "ckpt" / "index.json")
    assert index["best"]["file"] == "epoch-0000.pt" and index["last"]["file"] == "epoch-0002.pt"
    assert store.load("best")["model"]["w"].item() == 0.0
    store.save({"epoch": 3, "model": {"w": torch.tensor([3.0])}}, best=True)
    assert sorted(path.name for path in (tmp_path / "ckpt").glob("epoch-*.pt")) == ["epoch-0003.pt"]


def test_scifact_evaluation_runs_end_to_end_with_stub_models(tmp_path, monkeypatch):
    """Exercise the frozen evaluation path, including the matched control and disjoint subset."""
    import json

    import numpy as np

    import papersentry.experiment as experiment

    corpus = {i: {"doc_id": i, "title": f"Study {i}", "abstract": [f"Sentence {j} of {i}." for j in range(4)],
                  "structured": False} for i in range(1, 41)}

    def claim(cid, text, cited, evidence=None):
        return {"id": cid, "claim": text, "cited_doc_ids": cited, "evidence": evidence or {}}

    support = {"3": [{"sentences": [0, 1], "label": "SUPPORT"}]}
    contradict = {"4": [{"sentences": [2], "label": "CONTRADICT"}]}
    final = [claim(100, "aspirin lowers risk", [3], support), claim(101, "statins raise mortality", [4], contradict),
             claim(102, "vitamin d cures colds", [5]), claim(103, "coffee shortens life", [1])]
    training = [claim(1, "unrelated training claim", [1])]
    files = {"corpus": tmp_path / "corpus.jsonl", "scifact_final": tmp_path / "final.jsonl",
             "scifact_train": tmp_path / "train.jsonl", "scifact_validation": tmp_path / "val.jsonl"}
    for key, rows in (("corpus", corpus.values()), ("scifact_final", final), ("scifact_train", training),
                      ("scifact_validation", [])):
        files[key].write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    class Index:
        def search(self, query, k, method="hybrid"):
            order = list(range(1, 41)) if method != "bm25" else list(range(40, 0, -1))
            return [Hit(doc, 1.0 / rank) for rank, doc in enumerate(order[:k], 1)]

    class Model:
        def __init__(self, classes):
            self.classes = classes

        def probabilities(self, rows):
            rng = np.random.default_rng(len(rows))
            values = rng.random((len(rows), self.classes)) + 0.1
            return values / values.sum(axis=1, keepdims=True)

    monkeypatch.setattr(experiment, "_index", lambda ctx, documents: Index())
    monkeypatch.setattr(experiment, "_model", lambda ctx, selection, name: Model(2 if name == "ranker" else 3))
    monkeypatch.setattr(experiment, "explain", lambda *args, **kwargs: {"stub": True})
    ctx = {"paths": files, "config": {"seed": 7, "bootstrap": 20}, "profile": "smoke",
           "folders": {"predictions": tmp_path / "predictions"}}
    selection = {"models": {"verifier": {"threshold": 0.4}, "classical": {"threshold": 0.4}}}
    result = experiment._scifact_evaluation(ctx, selection)
    assert {"single", "single_budget_matched", "agent", "oracle"} <= result["verification"].keys()
    assert result["verification"]["single_budget_matched"]["mean_assessed_documents"] == MATCHED_BUDGET.max_docs
    assert {"agent_minus_single_budget_matched", "single_budget_matched_minus_single"} <= \
        result["paired_bootstrap"].keys()
    disjoint = result["verification_document_disjoint"]
    assert disjoint["n_claims"] == 3 and disjoint["n_total"] == 4
    assert "sentences_all_assessed" in result["verification"]["agent"]
