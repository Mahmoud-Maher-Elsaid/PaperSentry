"""Group-preserving reserve selection and label-stratified group k-fold, with a balance check."""

import random
from collections import Counter, defaultdict


def _members(assignment: dict) -> dict:
    groups = defaultdict(list)
    for item, root in assignment.items():
        groups[root].append(item)
    return {root: sorted(items) for root, items in groups.items()}


def _strata(labels: dict) -> list[str]:
    return sorted(set(labels.values()))


def reserve(assignment: dict, labels: dict, fraction: float, seed: int) -> list:
    """Pick whole groups until ``fraction`` of claims are reserved, tracking the overall label mix."""
    groups = _members(assignment)
    strata = _strata(labels)
    total = Counter(labels.values())
    target = {s: fraction * total[s] for s in strata}
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    chosen, counts = [], Counter()
    for root in order:
        if sum(counts.values()) >= fraction * len(labels):
            break
        add = Counter(labels[i] for i in groups[root])
        if all(counts[s] + add[s] <= target[s] + 2 for s in strata):
            chosen.extend(groups[root])
            counts.update(add)
    return sorted(chosen)


def stratified_group_folds(assignment: dict, labels: dict, k: int, seed: int) -> dict:
    """Assign whole groups to folds, largest first, minimising squared deviation from per-label targets."""
    groups = _members(assignment)
    strata = _strata(labels)
    total = Counter(labels.values())
    target = {s: total[s] / k for s in strata}
    rng = random.Random(seed)
    order = sorted(groups, key=lambda root: (-len(groups[root]), rng.random()))
    counts = [Counter() for _ in range(k)]
    fold_of = {}
    for root in order:
        add = Counter(labels[i] for i in groups[root])

        def cost(f):
            # Increase in squared relative deviation from the per-fold label targets if the group joins fold f.
            delta = sum((((counts[f][s] + add[s]) - target[s]) ** 2 - (counts[f][s] - target[s]) ** 2)
                        / max(target[s], 1) ** 2 for s in strata)
            return delta, sum(counts[f].values()), f

        best = min(range(k), key=cost)
        counts[best].update(add)
        for item in groups[root]:
            fold_of[item] = best
    return fold_of


def balance_report(fold_of: dict, labels: dict, assignment: dict, tolerance: float) -> dict:
    k = max(fold_of.values()) + 1
    strata = _strata(labels)
    overall = Counter(labels.values())
    n = len(labels)
    folds = []
    worst = 0.0
    for f in range(k):
        items = [i for i, g in fold_of.items() if g == f]
        c = Counter(labels[i] for i in items)
        props = {s: c[s] / len(items) for s in strata}
        deviation = {s: round(props[s] - overall[s] / n, 4) for s in strata}
        worst = max(worst, *(abs(v) for v in deviation.values()))
        folds.append({"fold": f, "claims": len(items), "label_counts": dict(c), "deviation": deviation})
    split_groups = sum(len({fold_of[i] for i in items}) > 1 for items in _members(assignment).values())
    sizes = [fold["claims"] for fold in folds]
    return {"folds": folds, "max_label_deviation": round(worst, 4), "tolerance": tolerance,
            "label_balance_pass": worst <= tolerance, "size_range": [min(sizes), max(sizes)],
            "groups_split_across_folds": split_groups, "group_integrity_pass": split_groups == 0}
