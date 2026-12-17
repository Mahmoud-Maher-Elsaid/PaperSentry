"""Calibration, retrieval, rationale, and grouped paired uncertainty metrics."""

import math
from collections import defaultdict
from typing import Callable

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from papersentry.data.schema import LABELS, claim_label


def temperature_fit(logits: np.ndarray, truth: list[int]) -> float:
    y = np.asarray(truth, dtype=int)

    def objective(log_temperature):
        probs = softmax(logits / np.exp(log_temperature), axis=1)
        return -np.log(probs[np.arange(len(y)), y].clip(1e-15, 1)).mean()

    return float(np.exp(minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded").x))


def classification(truth: list[int], probs: np.ndarray, labels: tuple[str, ...]) -> dict:
    y = np.asarray(truth, dtype=int)
    p = np.asarray(probs)
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    hit = pred == y
    indices = list(range(len(labels)))
    prec, rec, f1, count = precision_recall_fscore_support(y, pred, labels=indices, zero_division=0)
    bins = np.minimum((10 * conf).astype(int), 9)
    reliability = []
    ece = 0.0
    for b in range(10):
        mask = bins == b
        if mask.any():
            acc, avg = float(hit[mask].mean()), float(conf[mask].mean())
            n = int(mask.sum())
            ece += n / len(y) * abs(acc - avg)
            reliability.append({"bin": b, "n": n, "accuracy": acc, "confidence": avg})
    curve = []
    for threshold in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        keep = conf >= threshold
        curve.append({"threshold": threshold, "coverage": float(keep.mean()),
                      "risk": float(1 - hit[keep].mean()) if keep.any() else None})
    return {
        "accuracy": float(accuracy_score(y, pred)), "macro_precision": float(prec.mean()),
        "macro_recall": float(rec.mean()), "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=count)), "n": len(y),
        "per_class": {label: {"precision": float(a), "recall": float(b), "f1": float(c), "n": int(n)}
                      for label, a, b, c, n in zip(labels, prec, rec, f1, count, strict=True)},
        "confusion": confusion_matrix(y, pred, labels=indices).tolist(),
        "ece_10": ece, "brier": float(np.mean(np.sum((p - np.eye(len(labels))[y])**2, axis=1))),
        "nll": float(-np.log(p[np.arange(len(y)), y].clip(1e-15, 1)).mean()),
        "reliability": reliability, "abstention": curve,
    }


def threshold_fit(truth: list[int], p: np.ndarray) -> float:
    """Optimize directional macro-F1 on validation examples with a fixed threshold grid."""
    predictions = p.argmax(axis=1)
    confidence = p.max(axis=1)
    grid = (0.0, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
    return max(grid, key=lambda t: (
        f1_score(truth, np.where(confidence >= t, predictions, 0),
                 average="macro", labels=[1, 2], zero_division=0), t,
    ))


def ranking_metrics(ranked: list[int], relevant: set[int], k: int) -> dict[str, float]:
    if not relevant or k < 1:
        raise ValueError("Ranking metrics require known relevance and positive K")
    hits = [int(doc in relevant) for doc in ranked[:k]]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "recall": sum(hits) / len(relevant),
        "precision": sum(hits) / k,
        "mrr": next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0),
        "ndcg": sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal,
    }


def _f1_counts(tp: int, fp: int, fn: int) -> dict:
    return {"precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn}


def verification_counts(claim: dict, report: dict) -> dict:
    """Compute pooled rationale counts and rationale-complete model decisions.

    Following the SciFact convention, only abstracts with a directional prediction at or above the
    frozen threshold contribute predicted rationale sentences. Sentences shown for abstracts the
    model labels NEI are not asserted as evidence, so counting them would penalize larger reading
    budgets rather than selection quality. They remain available as a separate diagnostic.
    """
    gold = {(int(doc), idx) for doc, sets in claim["evidence"].items() for item in sets for idx in item["sentences"]}
    directional = [doc for doc in report["documents"]
                   if doc["label"] != "NEI" and doc["confidence"] >= report["threshold"]]
    chosen = {(doc["doc_id"], item["index"]) for doc in directional for item in doc["evidence"]}
    assessed = {(doc["doc_id"], item["index"]) for doc in report["documents"] for item in doc["evidence"]}
    predicted = {(doc["doc_id"], doc["label"]): {item["index"] for item in doc["evidence"]} for doc in directional}
    true_labels = {(int(doc), item["label"]) for doc, sets in claim["evidence"].items() for item in sets}
    joint = sum(
        any(item["label"] == label and set(item["sentences"]) <= indices
            for item in claim["evidence"].get(str(doc), []))
        for (doc, label), indices in predicted.items()
    )
    label_tp = len(predicted.keys() & true_labels)
    return {
        "sentences": (len(gold & chosen), len(chosen - gold), len(gold - chosen)),
        "sentences_all_assessed": (len(gold & assessed), len(assessed - gold), len(gold - assessed)),
        "document_label": (label_tp, len(predicted) - label_tp, len(true_labels) - label_tp),
        "joint": (joint, len(predicted) - joint, len(true_labels) - joint),
    }


def verification(rows: list[dict], reports: list[dict]) -> dict:
    rows_reports = list(zip(rows, reports, strict=True))
    eligible = [(claim_label(row), report["label"]) for row, report in rows_reports if claim_label(row) != "MIXED"]
    eligible_count = len(eligible)
    gold, pred = zip(*eligible) if eligible else ([], [])
    selected = [(claim_label(row), report["label"], report["confidence"]) for row, report in rows_reports
                if claim_label(row) != "MIXED" and report["confidence"] is not None]
    abstention = []
    for threshold in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        retained = [(gold_label, label) for gold_label, label, confidence in selected if confidence >= threshold]
        abstention.append({"threshold": threshold, "coverage": len(retained) / max(1, eligible_count),
                           "risk": sum(a != b for a, b in retained) / len(retained) if retained else None})
    counts = defaultdict(lambda: [0, 0, 0])
    for claim, report in rows_reports:
        for key, values in verification_counts(claim, report).items():
            for i, value in enumerate(values):
                counts[key][i] += value
    return {
        "claim_macro_f1": float(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)),
        "claim_directional_macro_f1": float(f1_score(gold, pred, labels=LABELS[1:], average="macro", zero_division=0)),
        "claim_accuracy": float(accuracy_score(gold, pred)) if eligible else None,
        "claim_confusion": confusion_matrix(gold, pred, labels=LABELS).tolist(),
        "claim_abstention": abstention,
        "n_claims": len(rows), "n_excluded_mixed": len(rows) - eligible_count,
        "coverage": sum(not report["abstained"] for report in reports) / len(rows),
        "conflicting_signals": sum(report["conflicting_model_signals"] for report in reports),
        "mean_assessed_documents": float(np.mean([r["assessed_documents"] for r in reports])),
        "mean_latency_seconds": float(np.mean([r["latency_seconds"] for r in reports])),
    } | {key: _f1_counts(*values) for key, values in counts.items()}


def grouped_bootstrap(groups: list[str | int], left: Callable, right: Callable | None, draws: int, seed: int) -> dict:
    units = defaultdict(list)
    for idx, group in enumerate(groups):
        units[group].append(idx)
    clusters = [np.asarray(indices, dtype=int) for indices in units.values()]
    if len(clusters) < 2:
        return {"units": len(clusters), "draws": 0, "status": "insufficient independent units"}
    if draws < 1:
        raise ValueError("Bootstrap requires at least one draw")
    rng = np.random.default_rng(seed)
    a, difference = [], []
    for _ in range(draws):
        idx = np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))])
        value = float(left(idx))
        a.append(value)
        if right is not None:
            difference.append(value - float(right(idx)))

    def interval(values):
        return [float(x) for x in np.percentile(values, [2.5, 97.5])]

    result = {"units": len(clusters), "draws": draws, "seed": seed, "left_ci95": interval(a),
              "largest_cluster": max(map(len, clusters))}
    if right is not None:
        result["paired_delta_ci95"] = interval(difference)
    return result
