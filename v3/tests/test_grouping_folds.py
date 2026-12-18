import numpy as np
from papersentry_v3 import folds, grouping


def _rows():
    return [{"id": i, "claim": c, "cited_doc_ids": d, "evidence": {}} for i, c, d in [
        (1, "Aspirin increases bleeding risk in elderly patients.", [100]),
        (2, "Aspirin does not decrease bleeding risk in elderly patients.", [101]),
        (3, "Vitamin D supplementation reduces fracture incidence.", [102]),
        (4, "Statins lower LDL cholesterol in adults.", [100]),
        (5, "Exercise improves sleep quality in adolescents.", [103]),
    ]]


def test_negation_rule_links_negated_rewording():
    rows = _rows()
    edges = grouping.claim_edges(rows, None, None)
    assert (1, 2) in edges["negation"] and (1, 2) not in edges["lexical"]
    assert (1, 4) in edges["documents"]


def test_lower_threshold_only_coarsens_groups():
    rows = _rows()
    sim = np.eye(5)
    sim[2, 4] = sim[4, 2] = 0.7
    sim[3, 4] = sim[4, 3] = 0.6
    high = grouping.build_groups(rows, grouping.claim_edges(rows, sim, 0.65), ("embedding",))["assignment"]
    low = grouping.build_groups(rows, grouping.claim_edges(rows, sim, 0.55), ("embedding",))["assignment"]
    for a in high:
        for b in high:
            if high[a] == high[b]:
                assert low[a] == low[b]


def test_component_audit_flags_giant_component():
    rows = _rows()
    edges = grouping.claim_edges(rows, None, None)
    rules = ("lexical", "negation", "documents")
    groups = grouping.build_groups(rows, edges, rules)["assignment"]
    labels = dict.fromkeys(range(1, 6), "NEI")
    relaxed = grouping.component_audit(rows, groups, edges, rules, labels, 0.7)
    assert relaxed["giant_components"] == [] and relaxed["largest"][0]["size"] == 3
    strict = grouping.component_audit(rows, groups, edges, rules, labels, 0.5)
    assert strict["giant_components"] == [3]


def _synthetic(n_groups=60, seed=0):
    rng = np.random.default_rng(seed)
    assignment, labels, item = {}, {}, 0
    for g in range(n_groups):
        for _ in range(int(rng.integers(1, 4))):
            assignment[item] = g
            labels[item] = ["NEI", "SUPPORT", "CONTRADICT"][int(rng.integers(0, 3))]
            item += 1
    return assignment, labels


def test_folds_use_every_fold_keep_groups_and_balance_labels():
    assignment, labels = _synthetic(120)
    fold_of = folds.stratified_group_folds(assignment, labels, 5, 1)
    report = folds.balance_report(fold_of, labels, assignment, 0.05)
    assert sorted(set(fold_of.values())) == [0, 1, 2, 3, 4]
    assert report["group_integrity_pass"] and report["label_balance_pass"]


def test_reserve_takes_whole_groups():
    assignment, labels = _synthetic(80)
    chosen = set(folds.reserve(assignment, labels, 0.15, 3))
    assert 0.10 * len(labels) <= len(chosen) <= 0.25 * len(labels)
    for item, group in assignment.items():
        assert (item in chosen) == all(i in chosen for i, g in assignment.items() if g == group)
