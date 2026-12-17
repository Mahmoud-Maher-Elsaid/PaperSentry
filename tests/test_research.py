from types import SimpleNamespace

import numpy as np
import pytest
import torch

from papersentry.agents.workflow import Budget, audit
from papersentry.evaluation.metrics import (
    classification,
    grouped_bootstrap,
    ranking_metrics,
    verification_counts,
)
from papersentry.explainability.attribution import explain
from papersentry.models.classical import LogisticBaseline
from papersentry.models.examples import Example, role_examples
from papersentry.models.neural import Collator, ContextBiLSTM
from papersentry.retrieval.evidence import ClaimScorer
from papersentry.retrieval.index import BM25, Hit, reciprocal_rank_fusion


def test_role_shapes_and_no_context_leakage():
    rows = role_examples([{"pmid": "1", "roles": ["BACKGROUND", "METHODS"], "sentences": ["a", "b"]},
                          {"pmid": "2", "roles": ["RESULTS"], "sentences": ["c"]}])
    assert not rows[1].following and not rows[2].previous
    inputs, labels = Collator("bilstm", 16, True, {"a": 2, "b": 3, "c": 4})(rows)
    net = ContextBiLSTM(5, 5, embedding=4, hidden=3)
    assert net(**inputs).shape == (3, 5)
    assert labels.tolist() == [0, 2, 3]
    ablated, _ = Collator("bilstm", 16, False, {"a": 2, "b": 3, "c": 4})(rows)
    assert not ablated["tokens"][:, 1:].any() and not ablated["position"].any()


def test_train_only_classical_features_and_pair_shape():
    model = LogisticBaseline(paired=True, seed=7, classes=3)
    rows = [Example("alpha trial", 0, "1", "first group"), Example("alpha trial", 1, "2", "second group"),
            Example("alpha trial", 0, "3", "first group"), Example("alpha trial", 1, "4", "second group")]
    model.fit(rows)
    output = model.probabilities([Example("a heldoutmarker", 0, "5", "second group")])
    assert output.shape == (1, 3) and output[0].sum() == pytest.approx(1)
    assert output[0, 1] > output[0, 0]
    assert "heldoutmarker" not in model.vectorizer.vocabulary_


def test_ranking_and_metrics_exact_values():
    index = BM25({3: "oxygen therapy", 1: "vitamin trial", 2: "oxygen trial"})
    assert index.search("oxygen", 2)[0].doc_id == 2
    merged = reciprocal_rank_fusion([[Hit(2, 5), Hit(1, 4)], [Hit(1, 40), Hit(3, 20)]], 3)
    assert [hit.doc_id for hit in merged] == [1, 2, 3]
    scores = ranking_metrics([2, 1, 3], {1, 3}, 2)
    assert scores["precision"] == scores["recall"] == scores["mrr"] == 0.5
    assert scores["ndcg"] == pytest.approx(1 / (1 + np.log2(3)))


def test_calibration_and_paired_bootstrap_values():
    prediction = np.array([[0.8, 0.2], [0.2, 0.8]])
    metrics = classification([0, 1], prediction, ("A", "B"))
    assert metrics["macro_f1"] == 1.0 and metrics["ece_10"] == pytest.approx(0.2)
    assert metrics["brier"] == pytest.approx(0.08)
    assert metrics["confusion"] == [[1, 0], [0, 1]]
    arr = np.array([1.0, 0.1, 0.15, 0.8])
    stats = grouped_bootstrap([4, 4, 6, 7], lambda ids: arr[ids].mean() + 1,
                              lambda ids: arr[ids].mean(), 100, 17)
    assert stats["paired_delta_ci95"] == pytest.approx([1, 1])
    assert stats["units"] == 3 and stats["largest_cluster"] == 2


class StubRanker:
    def probabilities(self, rows):
        return np.array([[0.1, 0.9] if "effect" in row.pair else [0.9, 0.1] for row in rows])


class StubVerifier:
    def probabilities(self, rows):
        return np.array([[0.02, 0.03, 0.95] if "null" in row.pair else [0.02, 0.95, 0.03] for row in rows])


class StubIndex:
    def search(self, query, k, method):
        return [Hit(2, 1.0)] if "contrary" in query else [Hit(1, 1.0)]


def test_agent_checks_counter_evidence_conflicts_and_budgets():
    docs = {1: {"title": "Treatment study", "abstract": ["Unrelated.", "Effect magnitude effect."]},
            2: {"title": "Null effect", "abstract": ["null effect estimate."]}}
    scorer = ClaimScorer("Treatment increases outcome", docs, StubRanker(), StubVerifier(), sentences_per_doc=1)
    assert scorer.rank([1])[1][0].index == 1
    bounded = Budget(initial_docs=1, max_docs=2, max_rounds=3)
    claim = "Treatment increases outcome"
    single = audit(claim, StubIndex(), scorer, 0.6, bounded, agentic=False)
    assert single["label"] == "SUPPORT" and single["assessed_documents"] == 1
    report = audit(claim, StubIndex(), scorer, 0.6, bounded)
    assert report["label"] == "NEI" and report["conflicting_model_signals"]
    assert report["directional_sources"] == {"SUPPORT": [1], "CONTRADICT": [2]}
    assert report["stop_reason"] == "conflicting_model_signals"
    assert report["assessed_documents"] == 2
    assert report["action_trace"][-1]["action"] == "stop"
    empty = audit(claim, StubIndex(), scorer, 0.99, bounded)
    assert empty["abstained"] and empty["confidence"] is None
    assert empty["assessed_documents"] <= 2
    capped = audit(claim, StubIndex(), scorer, 0.6, Budget(initial_docs=1, max_docs=1))
    assert capped["stop_reason"] == "document_budget" and capped["assessed_documents"] == 1
    truth = {"evidence": {"1": [{"sentences": [0, 1], "label": "SUPPORT"}]}}
    scores = verification_counts(truth, single)
    assert scores == {"sentences": (1, 0, 1), "sentences_all_assessed": (1, 0, 1),
                      "document_label": (1, 0, 0), "joint": (0, 1, 1)}


class LinearTokens(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding.from_pretrained(torch.tensor([[0.0], [0.0], [2.0], [4.0]]))

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, **kwargs):
        positive = inputs_embeds.sum(dim=1)
        return SimpleNamespace(logits=torch.cat([-positive, positive], dim=1))


def test_integrated_gradients_completeness_and_size_matched_control():
    tokenizer = SimpleNamespace(all_special_ids=[0, 1], mask_token_id=1,
                                convert_ids_to_tokens=lambda ids: list(map(str, ids)))

    class TokenCollator:
        def __init__(self):
            self.tokenizer = tokenizer

        def __call__(self, rows):
            return {"input_ids": torch.tensor([[0, 2, 3]])}, None

    predictor = SimpleNamespace(model=LinearTokens(), collator=TokenCollator(), device=torch.device("cpu"))
    result = explain(predictor, Example("claim", 0, "1", "pair"), steps=4, seed=5)
    assert result["target_index"] == 1 and result["completeness_residual"] == pytest.approx(0)
    assert result["ig_deletion_logit_drop"] == pytest.approx(4.0)
    assert result["occlusion_deletion_logit_drop"] == pytest.approx(4.0)
    assert result["random_mean_logit_drop"] <= 4.0
