"""Fold safety of the real training data, experiment registry, V2 parity of B0, evaluation and stats helpers."""

from collections import Counter

import numpy as np
import pytest
from papersentry_v2.inputs import scifact_supervision
from papersentry_v3 import data, evaluate, experiments, runs, stats, supervision
from papersentry_v3.access import RESERVE
from papersentry_v3.seal import sealed_ids


@pytest.fixture(scope="module")
def fold0():
    return data.fold_data(0)


def test_fold_partitions_are_disjoint_and_exclude_the_reserve(fold0):
    held, fit, inner = ({r["id"] for r in s} for s in (fold0.held, fold0.fit, fold0.inner))
    assert not held & fit and not held & inner and not fit & inner
    assert not (held | fit | inner) & sealed_ids(RESERVE) and len(held | fit | inner) == 658
    a = fold0.assignment
    assert not {a[i] for i in inner} & {a[i] for i in fit}
    assert not {a[i] for i in held} & {a[i] for i in fit | inner}


def test_supervision_uses_only_the_right_claims(fold0):
    v = data.verifier_sets(fold0, experiments.B0["verifier"])
    ids = {k: {r["id"] for r in getattr(fold0, k)} for k in ("held", "fit", "inner")}
    assert {int(e.unit) for e in v["train"]} <= ids["fit"] and {int(e.unit) for e in v["train_probe"]} <= ids["fit"]
    assert {int(e.unit) for e in v["validation"]} <= ids["inner"] and {int(e.unit) for e in v["held"]} <= ids["held"]
    assert "rationale_with_context" not in {e.source for e in v["validation"] + v["held"] + v["train_probe"]}
    r = data.ranker_sets(fold0, experiments.B0["ranker"])
    assert {int(e.unit) for e in r["train"]} <= ids["fit"] and {int(e.unit) for e in r["validation"]} <= ids["inner"]
    assert {g["claim_id"] for g in r["held_groups"]} <= ids["held"]
    assert data.example_identity(v["train"]) == data.example_identity(
        data.verifier_sets(fold0, experiments.B0["verifier"])["train"])


def test_exclude_unlabeled_never_trains_on_unlabeled_or_mined(fold0):
    r = data.ranker_sets(fold0, {"policy": "exclude_unlabeled", "selection": "recall_at_3"})
    assert {e.source for e in r["train"]} == {"rationale", "judged_non_rationale"} and r["mining"] == {}


def test_v2_reference_ranker_policy_matches_v2_categories(fold0):
    """Regression (D-030): B0's ranker supervision must reproduce V2's categories and weights."""
    docs = data.shared_corpus()
    rows = fold0.fit[:120]
    v2 = scifact_supervision(rows, docs, 0, training=False)["ranker"]
    v3 = supervision.ranker_rows(supervision.sentence_statuses(rows, docs), "v2_reference", 0)
    assert Counter((e.label, round(e.weight, 2)) for e in v2) == Counter((d["label"], d["weight"]) for d in v3)
    per_claim_v2 = Counter((e.unit, e.label) for e in v2)
    per_claim_v3 = Counter((str(d["claim_id"]), d["label"]) for d in v3)
    assert per_claim_v2 == per_claim_v3


def test_realistic_nei_skips_linked_and_near_duplicate_documents(fold0):
    docs = data.shared_corpus()
    row = next(r for r in fold0.fit if r["evidence"])
    own = sorted(data.linked_documents(row))

    class Retriever:
        def search(self, query, k):
            from papersentry.retrieval.index import Hit

            others = [d for d in sorted(docs) if d not in own][:5]
            return [Hit(d, 1.0) for d in own + others]

    out, counts = data.realistic_nei([row], docs, Retriever())
    retrieved = [e for e in out if e.source == "retrieved_unjudged"]
    assert len(retrieved) == data.RETRIEVED_NEI_PER_CLAIM and all(e.label == 0 for e in out)
    assert all(e.weight == data.RETRIEVED_NEI_WEIGHT for e in retrieved)
    assert not any(docs[d]["abstract"][0][:40] in e.pair for e in retrieved for d in own)


def test_verified_contradictions_need_a_completed_human_audit(fold0, isolated_audits):
    with pytest.raises(PermissionError):
        data.verified_contradictions(fold0.fit, data.shared_corpus())


def test_registry_changes_only_declared_components():
    e1 = experiments.resolve("E1")
    assert e1["components"] == experiments.B0 and e1["hyperparameters"]["max_epochs"] == 100
    assert e1["hyperparameters"]["patience"] == 5 and e1["hyperparameters"]["min_delta"] == 0.001
    for name, spec in experiments.EXPERIMENTS.items():
        cfg = experiments.resolve(name)
        for job, source in spec["reuse"].items():
            assert experiments.component_digest(cfg, job) == experiments.component_digest(experiments.resolve(source), job)
        for job in spec["train"]:
            if name != "E1":
                assert experiments.component_digest(cfg, job) != experiments.component_digest(e1, job)
    with pytest.raises(KeyError):
        experiments.resolve("E1", {"verifier": {"unknown": 1}})
    with pytest.raises(KeyError):
        experiments.resolve("E14")


def test_training_is_gated_and_smoke_is_bounded(monkeypatch):
    """Regression (review A3): the gate test must never be able to start a real run, even once gates pass."""
    monkeypatch.setattr(runs, "blockers", lambda experiment: ["grouping_audit_complete"])
    monkeypatch.setattr(runs, "run_unit", lambda *a, **k: pytest.fail("training must not start"))
    with pytest.raises(PermissionError, match="not ready"):
        runs.train("E1", [0], [231000814])
    with pytest.raises(ValueError, match="(?i)smoke"):
        runs.train("E1", [0], [231000814], smoke=True, max_epochs=10)
    with pytest.raises(ValueError, match="pre-registered"):
        runs.seeds("1,2")
    assert runs.seeds("initial") == [231000814, 231000815, 231000816]
    assert runs.unit_dir("E1", 0, 1, smoke=True).parts[-5:-3] == (".cache", "smoke")


def test_pipeline_rationale_rule():
    assert evaluate._rationale(np.array([0.2, 0.9, 0.6, 0.7]), 3, 0.5) == [1, 3, 2]
    assert evaluate._rationale(np.array([0.2, 0.1, 0.3]), 3, 0.5) == [2]


def _fake_units(claims, correct, seeds=(231000814,), fold_identity="f", ranker="r", verifier="v"):
    per_claim = {c: {m: [correct(i), 1, 1] for m in evaluate.METRICS} for i, c in enumerate(claims)}
    return {(0, s): {"pipeline": {"hybrid": {"per_claim": per_claim}}, "fold_identity": fold_identity,
                     "component_signatures": {"verifier": verifier, "ranker": ranker}} for s in seeds}


@pytest.fixture
def claims():
    from papersentry_v3.paths import contained

    from papersentry.utils.paths import read_json

    return list(read_json(contained("protocol", "folds_A.json"))["fold_of"])[:120]


def test_paired_bootstrap_is_zero_for_identical_runs_and_detects_a_clear_gain(monkeypatch, claims):
    fake = {"E1": _fake_units(claims, lambda i: i % 2), "E3": _fake_units(claims, lambda i: i % 2, verifier="v3"),
            "E2": _fake_units(claims, lambda i: 1, verifier="v2")}
    monkeypatch.setattr(stats, "_units", lambda name, seeds: fake[name])
    monkeypatch.setattr(stats, "write_json", lambda *a, **k: None)
    same = stats.compare("E3", "E1", "pipeline:hybrid:abstract_label_only", "231000814", draws=300)
    assert same["delta"] == 0 and same["delta_ci95"] == [0.0, 0.0] and same["verdict"] == "no reliable difference"
    gain = stats.compare("E2", "E1", "pipeline:hybrid:abstract_label_only", "231000814", draws=300)
    assert gain["delta"] == pytest.approx(0.5) and gain["verdict"] == "improvement"


def test_comparisons_refuse_unpaired_or_stale_units(monkeypatch, claims):
    """Regression (review A2): different fold contents or a different shared component must never be compared."""
    monkeypatch.setattr(stats, "write_json", lambda *a, **k: None)
    fake = {"E1": _fake_units(claims, lambda i: 1), "E2": _fake_units(claims, lambda i: 1, fold_identity="old")}
    monkeypatch.setattr(stats, "_units", lambda name, seeds: fake[name])
    with pytest.raises(ValueError, match="fold contents"):
        stats.compare("E2", "E1", "pipeline:hybrid:abstract_label_only", "231000814", draws=10)
    fake["E2"] = _fake_units(claims, lambda i: 1, ranker="retrained-elsewhere")
    with pytest.raises(ValueError, match="shared ranker"):
        stats.compare("E2", "E1", "pipeline:hybrid:abstract_label_only", "231000814", draws=10)


def test_seed_resampling_widens_the_interval(monkeypatch, claims):
    """Review B: the CI must include seed variance, not only claim sampling."""
    seeds = (231000814, 231000815, 231000816)
    noisy = _fake_units(claims, lambda i: 1, seeds=seeds, verifier="x")
    for k, s in enumerate(seeds):  # left differs from right only on one seed
        noisy[(0, s)] = _fake_units(claims, (lambda i: 1) if k else (lambda i: i % 2), seeds=(s,), verifier="x")[(0, s)]
    fake = {"E2": noisy, "E1": _fake_units(claims, lambda i: 1, seeds=seeds)}
    monkeypatch.setattr(stats, "_units", lambda name, seeds: fake[name])
    monkeypatch.setattr(stats, "write_json", lambda *a, **k: None)
    out = stats.compare("E2", "E1", "pipeline:hybrid:abstract_label_only", "initial", draws=400)
    assert out["delta_ci95"][1] == pytest.approx(0.0) and out["delta_ci95"][0] < -0.2


def test_contradict_recall_is_counted_from_gold_contradictions():
    contradict = stats.LABELS.index("CONTRADICT")
    other = (contradict + 1) % 3
    hit, miss = [0.0] * 3, [0.0] * 3
    hit[contradict], miss[other] = 5.0, 5.0
    units = {(0, 1): {"verifier": {"per_pair": [["1", contradict, hit], ["1", contradict, miss], ["2", other, hit]]}}}
    table = stats._per_claim(units, "contradict_recall")[1]
    assert stats._value("contradict_recall", sum(table.values())) == pytest.approx(0.5)


def test_derived_seeds_do_not_replay_neighbouring_seeds():
    """Regression (review A1): with additive seeds, seed s+1 epoch e equalled seed s epoch e+1."""
    from papersentry_v3.paths import derived_seed

    pre = runs.seeds("shortlisted")
    streams = [derived_seed(s, "epoch", e) for s in pre for e in range(100)]
    assert len(set(streams)) == len(streams)
    assert len({data.data_seed(f) for f in range(5)}) == 5


def test_group_members_gold_evidence_is_never_retrieved_nei(fold0):
    """Regression (review A4): a paraphrase's or negation's gold abstract must not become NEI."""
    docs = data.shared_corpus()
    by_group = {}
    for r in fold0.fit:
        if data.linked_documents(r):
            by_group.setdefault(fold0.assignment[r["id"]], []).append(r)
    a, b = next(v[:2] for v in by_group.values() if len(v) > 1 and data.linked_documents(v[1]) - data.linked_documents(v[0]))
    sibling = sorted(data.linked_documents(b) - data.linked_documents(a))[0]

    class Retriever:
        def search(self, query, k):
            from papersentry.retrieval.index import Hit

            return [Hit(sibling, 1.0)] + [Hit(d, 0.5) for d in sorted(docs)[:6]]

    _, counts = data.realistic_nei([a, b], docs, Retriever(), fold0.assignment)
    out, _ = data.realistic_nei([a, b], docs, Retriever(), fold0.assignment)
    assert counts["group_linked_skipped"] >= 1
    assert not any(e.unit == str(a["id"]) and docs[sibling]["abstract"][0][:40] in e.pair for e in out)


def test_cuda_usable_requires_a_visible_device(monkeypatch):
    """Regression (review A6): is_available() may be True with CUDA_VISIBLE_DEVICES empty."""
    import torch
    from papersentry_v3 import precision

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert not precision.cuda_usable()


def test_reuse_refuses_a_component_trained_on_other_data(monkeypatch, scratch, fold0):
    """Regression (review A2): reuse must prove identity of data, precision and seed, not only configuration."""
    import torch

    from papersentry.utils.paths import write_json

    monkeypatch.setattr(runs, "unit_dir", lambda exp, fold, seed, smoke=False: scratch / exp)
    monkeypatch.setattr(runs, "_sets", lambda job, options, fd, device: {"train": [], "validation": [],
                                                                         "train_probe": []})
    write_json(scratch / "E1" / "ranker" / "report.json", {"signature": "trained-on-old-folds"})
    cfg = experiments.resolve("E2")
    with pytest.raises(ValueError, match="different data"):
        runs._component(cfg, "ranker", fold0, 0, 231000814, scratch / "E2", torch.device("cpu"), "bf16", None,
                        False, None)


def test_finished_units_are_never_silently_reused_or_overwritten(monkeypatch, scratch):
    """Regression (review A2): a result from other folds/precision/index must not be returned as current."""
    import torch

    from papersentry.utils.paths import write_json

    monkeypatch.setattr(runs, "unit_dir", lambda exp, fold, seed, smoke=False: scratch / "unit")
    monkeypatch.setattr(runs.retrieval, "index_signature", lambda: "idx")
    write_json(scratch / "unit" / "evaluation.json", {"unit_key": "stale", "config_digest": "x"})
    with pytest.raises(ValueError, match="move it aside"):
        runs.run_unit(experiments.resolve("E1"), 0, 231000814, torch.device("cpu"), "bf16")
