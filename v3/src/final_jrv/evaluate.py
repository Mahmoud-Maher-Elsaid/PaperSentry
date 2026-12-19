"""End-to-end evaluation with the repository's SciFact scorer, pair-level diagnostics and group bootstrap CIs.

Evaluation inputs are only the retriever's top-k abstracts; gold abstracts are never injected.
"""

import numpy as np
from papersentry_v3 import scifact_metrics

from final_jrv.data import eval_label, gold_index
from final_jrv.decide import aggregate_abstract
from papersentry.data.schema import LABELS

METRICS = ("abstract_label_only", "abstract_label_rationale", "sentence_selection", "sentence_selection_label")


def gold_for(rows: list[dict]) -> dict:
    return {r["id"]: {int(d): rs for d, rs in r["evidence"].items()} for r in rows}


def decisions(rows, pools, scores, temperature, k, tau_label, tau_rat) -> dict:
    """scores[(claim, doc)] = list of windows (offset, label_logits[3], rationale_probs or None)."""
    return {(r["id"], d): aggregate_abstract(scores[(r["id"], d)], temperature, tau_label, tau_rat)
            for r in rows for d in pools[r["id"]][:k]}


def predict(rows, pools, scores, temperature, k, tau_label, tau_rat, made: dict | None = None) -> dict:
    made = made if made is not None else decisions(rows, pools, scores, temperature, k, tau_label, tau_rat)
    return {r["id"]: {d: {"label": made[(r["id"], d)].label, "sentences": made[(r["id"], d)].sentences}
                      for d in pools[r["id"]][:k]} for r in rows}


def score(rows, predicted) -> dict:
    return scifact_metrics.evaluate(gold_for(rows), predicted)


def per_claim_counts(rows, predicted) -> dict:
    gold = gold_for(rows)
    out = {}
    for r in rows:
        one = scifact_metrics.evaluate({r["id"]: gold[r["id"]]}, {r["id"]: predicted[r["id"]]})
        out[str(r["id"])] = {m: [one[m]["correct"], one[m]["predicted"], one[m]["gold"]] for m in METRICS}
    return out


def retrieval_recall(rows, pools, ks=(1, 3, 5, 10, 20)) -> dict:
    gold = {r["id"]: set(gold_index(r)) for r in rows}
    relevant = sum(len(g) for g in gold.values())
    return {f"recall@{k}": (sum(len(gold[c] & set(pools[c][:k])) for c in gold) / relevant if relevant else 0.0)
            for k in ks}


def abstract_calibration(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> dict:
    """Abstract-level ECE/Brier from the aggregated decision confidence and decision correctness."""
    edges = np.linspace(0, 1, bins + 1)
    ece, rel = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
        rel.append([float(lo), float(hi), int(m.sum()), float(conf[m].mean()) if m.any() else None,
                    float(correct[m].mean()) if m.any() else None])
    return {"ece": float(ece), "brier": float(np.mean((conf - correct) ** 2)) if len(conf) else 0.0, "reliability": rel}


def pair_diagnostics(rows, pools, scores, predicted, temperature, k, bins=15, made: dict | None = None,
                     tau_label: float = 0.34, tau_rat: float | None = 0.5) -> dict:
    made = made if made is not None else decisions(rows, pools, scores, temperature, k, tau_label, tau_rat)
    labels, preds, confs = [], [], []
    nonev_total = nonev_nei = fp_total = fp_nonev = 0
    for r in rows:
        gold = gold_index(r)
        for d in pools[r["id"]][:k]:
            y = eval_label(r, d)
            p = predicted[r["id"]][d]["label"]
            labels.append(y)
            confs.append(made[(r["id"], d)].confidence)
            preds.append(LABELS.index(p))
            if d not in gold:
                nonev_total += 1
                nonev_nei += p == "NEI"
            if p != "NEI" and (d not in gold or gold[d]["label"] != LABELS.index(p)):
                fp_total += 1
                fp_nonev += d not in gold
    y, pr = np.array(labels), np.array(preds)
    confusion = [[int(((y == a) & (pr == b)).sum()) for b in range(3)] for a in range(3)]
    per_class = {}
    for c, name in enumerate(LABELS):
        tp = int(((y == c) & (pr == c)).sum())
        prec = tp / max(1, int((pr == c).sum()))
        rec = tp / max(1, int((y == c).sum()))
        per_class[name] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                           "support": int((y == c).sum())}
    return {"pairs": int(len(y)), "confusion_rows_gold_cols_pred": confusion, "labels": list(LABELS),
            "per_class": per_class, "nei_detection_on_non_evidence": nonev_nei / max(1, nonev_total),
            "non_evidence_pairs": nonev_total, "false_positives": fp_total,
            "false_positive_share_from_non_evidence": fp_nonev / max(1, fp_total),
            "window_label_conflicts": int(sum(x.conflict for x in made.values())),
            **abstract_calibration(np.array(confs), (y == pr).astype(float), bins)}


def full_metrics(rows, pools, scores, calib: dict) -> tuple[dict, dict, dict]:
    made = decisions(rows, pools, scores, calib["temperature"], calib["k"], calib["tau_label"], calib["tau_rat"])
    predicted = predict(rows, pools, scores, 0, calib["k"], 0, 0, made=made)
    result = score(rows, predicted)
    out = {m: result[m] for m in METRICS}
    out["retrieval"] = retrieval_recall(rows, pools)
    out["pairs"] = pair_diagnostics(rows, pools, scores, predicted, calib["temperature"], calib["k"], made=made)
    out["decision_confidence"] = {f"{c}|{d}": round(x.confidence, 6) for (c, d), x in made.items()}
    out["claims"] = len(rows)
    return out, per_claim_counts(rows, predicted), predicted


def _f1(c, p, g):
    prec = c / p if p else 0.0
    rec = c / g if g else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def group_bootstrap(per_claim: dict, assignment: dict, metric="abstract_label_only", resamples=2000, seed=0,
                    other: dict | None = None) -> dict:
    """Resample whole claim groups (Protocol A). With `other`, the paired delta (per_claim minus other)."""
    claims = sorted(per_claim)
    groups: dict = {}
    for c in claims:
        groups.setdefault(assignment.get(int(c), f"claim-{c}"), []).append(c)
    keys = sorted(groups, key=str)
    A = np.array([[sum(per_claim[c][metric][i] for c in groups[g]) for i in range(3)] for g in keys], dtype=float)
    B = (np.array([[sum(other[c][metric][i] for c in groups[g]) for i in range(3)] for g in keys], dtype=float)
         if other is not None else None)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(resamples):
        idx = rng.integers(0, len(keys), len(keys))
        a = A[idx].sum(0)
        value = _f1(*a)
        if B is not None:
            value -= _f1(*B[idx].sum(0))
        stats.append(value)
    point = _f1(*A.sum(0)) - (_f1(*B.sum(0)) if B is not None else 0.0)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"point": float(point), "ci95": [float(lo), float(hi)], "resamples": resamples, "groups": len(keys),
            "claims": len(claims), "unit": "protocol_A_group", "paired": B is not None}
