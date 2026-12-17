import pytest
import torch
from papersentry_v2.attribution import integrate
from papersentry_v2.cli import main
from papersentry_v2.context import JOBS, baseline, contained, run_dir
from papersentry_v2.inputs import HardMiner, capacity, imbalance, scifact_supervision
from papersentry_v2.policy import Policy, audit, gate, select_policy


def _doc(title, *sentences):
    return {"title": title, "abstract": list(sentences)}


def _claim(idx, text, docs, evidence):
    return {"id": idx, "claim": text, "cited_doc_ids": docs, "evidence": evidence}


def test_mining_uses_training_documents_and_excludes_ambiguous_copy():
    corpus = {1: _doc("Alpha trial", "alpha shows recovery.", "group details"),
              2: _doc("Alpha trial", "alpha slower recovery."),
              3: _doc("Beta alpha endpoint", "alpha outcome in the other study."),
              4: _doc("Unseen alpha", "alpha unseen"),
              5: _doc("Gamma", "alpha effect is uncertain.")}
    rows = [_claim(1, "alpha recovery", [1], {"1": [{"label": "SUPPORT", "sentences": [0]}]}),
            _claim(2, "beta endpoint", [2], {"2": [{"label": "CONTRADICT", "sentences": [0]}]}),
            _claim(3, "alpha outcome", [3, 5], {})]
    hits, ambiguous = HardMiner(rows, corpus).candidates("alpha recovery", {1}, limit=5)
    assert 2 not in hits and 4 not in hits and ambiguous >= 1
    train = scifact_supervision(rows, corpus, seed=4, training=True)
    valid = scifact_supervision(rows, corpus, seed=5, training=False)
    assert any(row.source == "mined_unjudged_sentence" and row.weight == 0.20 for row in train["ranker"])
    assert all(row.source != "mined_unjudged_sentence" for row in [*train["verifier"], *valid["ranker"]])
    assert any(row.source == "rationale_with_context" for row in train["verifier"])
    assert {example.label for example in valid["verifier"]} == {0, 1, 2}
    assert len(imbalance(train["verifier"], 3)["loss_weights"]) == 3


def _candidate(doc_id, label, relevance=0.90, confidence=0.90):
    probs = dict.fromkeys(("NEI", "SUPPORT", "CONTRADICT"), (1 - confidence) / 2)
    probs[label] = confidence
    return {"doc_id": doc_id, "probabilities": probs, "relevance": relevance, "evidence": [{"index": 0}]}


class Provider:
    def __init__(self, query, first, second):
        self.query = query
        self.first = first
        self.second = second
        self.queries = {}
        self.scores = {}

    def retrieve(self, query, method):
        return self.first if query == self.query else self.second


def test_policy_requires_relevance_margin_and_post_challenge_agreement():
    policy = Policy(0.60, 0.10, 0.40, 2)
    budget = {"initial_docs": 2, "max_docs": 4, "rounds": 3}
    support, second = _candidate(1, "SUPPORT"), _candidate(2, "SUPPORT")
    low = _candidate(3, "CONTRADICT", relevance=0.10)
    assert gate(low, policy)["label"] == "NEI"
    close = {"doc_id": 7, "probabilities": {"NEI": 0.05, "SUPPORT": 0.49, "CONTRADICT": 0.46},
             "relevance": 0.90, "evidence": [{"index": 0}]}
    assert gate(close, Policy(0.40, 0.10, 0.40, 2))["accepted_direction"] is False
    result = audit(Provider("alpha treatment", [support, second], [low]), policy, budget)
    assert len(result["action_trace"]) == 2 and result["stop_reason"] == "agreement_after_follow_up"
    conflict = audit(Provider("alpha treatment", [support], [_candidate(4, "CONTRADICT")]), policy, budget)
    assert conflict["label"] == "NEI" and conflict["confidence"] is None
    assert conflict["stop_reason"] == "opposing_model_signals"
    single = audit(Provider("alpha treatment", [support], [_candidate(4, "CONTRADICT")]), policy, budget, agentic=False)
    assert single["label"] == "SUPPORT" and single["assessed_documents"] == 1


def test_policy_selection_uses_the_supplied_validation_cases():
    rows = [_claim(7, "alpha", [1], {"1": [{"label": "SUPPORT", "sentences": [0]}]}),
            _claim(8, "beta", [2], {"2": [{"label": "CONTRADICT", "sentences": [0]}]}),
            _claim(9, "gamma", [3], {})]
    providers = [Provider("alpha", [_candidate(1, "SUPPORT")], []),
                 Provider("beta", [_candidate(2, "CONTRADICT")], []),
                 Provider("gamma", [_candidate(3, "NEI")], [])]
    budget = {"initial_docs": 2, "max_docs": 4, "rounds": 3}
    policy, diagnostics = select_policy(rows, providers, budget)
    assert isinstance(policy, Policy)
    assert diagnostics["selection_only"] and diagnostics["n_claims"] == 3
    assert diagnostics["selected_validation_metrics"]["macro_f1"] == pytest.approx(1)


def test_adaptive_ig_verifies_nonlinear_completeness_and_withholds_unstable_output():
    baseline = torch.zeros(2, dtype=torch.double)
    actual = torch.tensor([2.0, -3.0], dtype=torch.double)
    def nonlinear(x):
        return (x**3).sum()

    result = integrate(nonlinear, baseline, actual, start=2, maximum=8)
    assert result["converged"]
    torch.testing.assert_close(result["attribution"], actual**3)
    assert abs(result["diagnostics"][-1]["completeness_residual"]) < 1e-10
    unverified = integrate(nonlinear, baseline, actual, start=2, maximum=2)
    assert not unverified["converged"] and unverified["attribution"] is None
    assert unverified["diagnostics"][-1]["completeness_pass"]


def test_explicit_exploratory_gate_and_path_containment(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["evaluate"])
    assert exc.value.code == 2
    with pytest.raises(ValueError, match="Run ID"):
        run_dir("../standard")
    with pytest.raises(ValueError, match="escaping"):
        contained(tmp_path, "..", "standard")
    assert len(JOBS) == 3


def test_runtime_plan_reads_completed_reference_without_writing():
    result, _, reference = baseline()
    planned = capacity(result, {"pubmed_ceiling": 12000}, 360)
    constrained = capacity(result, {"pubmed_ceiling": 12000}, 60)
    assert planned["pubmed_abstracts"] == 12000
    assert constrained["pubmed_abstracts"] < planned["pubmed_abstracts"]
    assert planned["projected_pubmed_epoch_minutes"] > 0
    assert reference["fingerprint"] == result["signature"]
