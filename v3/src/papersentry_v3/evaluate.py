"""Outer-fold evaluation (held-out claims only; temperature from the inner slice; original SciFact scorer).

Pipeline (pre-registered in experiments.PIPELINE, DECISION_LOG D-032), identical for every experiment:
  hybrid             top-3 abstracts from frozen hybrid retrieval              (primary condition)
  hybrid_reranked    top-20 hybrid pool reordered by the best ranker sentence   (old reranker, ablation D-016)
  oracle_documents   the claim's cited abstracts                                (decomposition, E0.2 style)
Per abstract: the ranker scores every sentence; predicted rationale = top-3 sentences with probability >= 0.5,
or the single best sentence if none passes; the verifier reads that rationale; NEI predictions are dropped by the
scorer. Per-claim counts are stored so that paired bootstraps can resample claim groups.
"""

import numpy as np
from papersentry_v2.inputs import evidence_span

from papersentry.data.schema import LABELS, linked_documents
from papersentry.models.examples import Example
from papersentry_v3 import calibration, scifact_metrics, trainer

METRICS = ("abstract_label_only", "abstract_label_rationale", "sentence_selection", "sentence_selection_label")


def verifier_eval(verifier, validation: list, held: list) -> dict:
    inner_logits = verifier.logits(validation)
    temperature = calibration.fit_temperature(inner_logits, [r.label for r in validation])
    logits = verifier.logits(held)
    labels = [r.label for r in held]
    report = calibration.report(labels, logits, temperature, LABELS)
    pred = logits.argmax(1)
    s, c = LABELS.index("SUPPORT"), LABELS.index("CONTRADICT")
    directional = [(int(y), int(p)) for y, p in zip(labels, pred, strict=True) if y in (s, c)]
    errors = sum((y == s and p == c) or (y == c and p == s) for y, p in directional)
    per_claim = {}
    for row, y, p in zip(held, labels, pred, strict=True):
        item = per_claim.setdefault(row.unit, {"pairs": 0, "correct": 0, "directional_den": 0, "directional_err": 0})
        item["pairs"] += 1
        item["correct"] += int(y == p)
        if y in (s, c):
            item["directional_den"] += 1
            item["directional_err"] += int((y == s and p == c) or (y == c and p == s))
    return {"temperature": temperature, "pairs": report, "directional_error_rate": errors / max(1, len(directional)),
            "directional_errors": errors, "directional_pairs": len(directional), "per_claim": per_claim,
            "per_pair": [[r.unit, int(y), [round(float(v), 5) for v in row_logits]]
                         for r, y, row_logits in zip(held, labels, logits, strict=True)]}


def ranker_eval(ranker, groups: list[dict]) -> dict:
    ranked = trainer.ranked_groups(ranker, groups)
    overall = trainer.recall_at_k(groups, ranked)
    per_claim = {}
    for g, order in zip(groups, ranked, strict=True):
        top = {i for i, _ in order[:3]}
        item = per_claim.setdefault(str(g["claim_id"]), {"sets": 0, "covered": 0})
        for r in g["rationales"]:
            item["sets"] += 1
            item["covered"] += int(set(r) <= top)
    return overall | {"per_claim": per_claim}


def _rationale(scores: np.ndarray, k: int, threshold: float) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    chosen = [i for i in order if scores[i] >= threshold]
    return chosen or order[:1]


def pipeline(verifier, ranker, held_rows: list[dict], documents: dict, retriever, settings: dict) -> dict:
    k, threshold = settings["rationale_k"], settings["rationale_threshold"]
    pools = {r["id"]: [h.doc_id for h in retriever.search(r["claim"], settings["rerank_pool"])] for r in held_rows}
    needed = {(r["id"], d) for r in held_rows for d in pools[r["id"]]} | {
        (r["id"], d) for r in held_rows for d in linked_documents(r)}
    claims = {r["id"]: r["claim"] for r in held_rows}
    keys = sorted(needed)
    rows = [Example(claims[c], 0, str(c), pair=s) for c, d in keys for s in documents[d]["abstract"]]
    probs = ranker.probabilities(rows)[:, 1]
    scores, cursor = {}, 0
    for c, d in keys:
        n = len(documents[d]["abstract"])
        scores[(c, d)] = probs[cursor:cursor + n]
        cursor += n
    chosen = {key: _rationale(scores[key], k, threshold) for key in keys}
    verdict_rows = [Example(claims[c], 0, str(c), pair=evidence_span(documents[d], chosen[(c, d)])) for c, d in keys]
    verdict_probs = verifier.probabilities(verdict_rows)
    verdicts = {key: LABELS[int(np.argmax(p))] for key, p in zip(keys, verdict_probs, strict=True)}
    conditions = {
        "hybrid": {c: pools[c][:settings["documents"]] for c in claims},
        "hybrid_reranked": {c: sorted(pools[c], key=lambda d: (-float(scores[(c, d)].max()), pools[c].index(d)))
                            [:settings["documents"]] for c in claims},
        "oracle_documents": {c: sorted(linked_documents(r)) for c, r in ((r["id"], r) for r in held_rows)},
    }
    gold = {r["id"]: {int(d): rs for d, rs in r["evidence"].items()} for r in held_rows}
    out = {}
    for name, selected in conditions.items():
        predicted = {c: {d: {"label": verdicts[(c, d)], "sentences": chosen[(c, d)]} for d in docs}
                     for c, docs in selected.items()}
        result = scifact_metrics.evaluate(gold, predicted)
        per_claim = {}
        for c in claims:
            one = scifact_metrics.evaluate({c: gold[c]}, {c: predicted[c]})
            per_claim[str(c)] = {m: [one[m]["correct"], one[m]["predicted"], one[m]["gold"]] for m in METRICS}
        out[name] = {m: result[m] for m in METRICS} | {
            "per_claim": per_claim, "documents": {str(c): docs for c, docs in selected.items()},
            "retrieval_recall": _retrieval_recall(gold, selected)}
    return out


def _retrieval_recall(gold: dict, selected: dict) -> float:
    relevant = sum(len(docs) for docs in gold.values())
    found = sum(len(set(gold[c]) & set(selected[c])) for c in gold)
    return found / relevant if relevant else 0.0
