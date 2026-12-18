"""Original SciFact evaluation (Wadden et al., 2020): abstract-level and sentence-level metrics.

Reimplemented from the published definitions and the allenai scifact-evaluator rules, to be cross-checked
against the official script once the operator places it locally (R0). Inputs use SciFact's format:

  gold[claim_id]        = {doc_id: [{"label": "SUPPORT"|"CONTRADICT", "sentences": [int, ...]}, ...]}
  predicted[claim_id]   = {doc_id: {"label": "SUPPORT"|"CONTRADICT"|"NEI", "sentences": [int, ...]}}

Rules:
* Predictions labelled NEI are ignored everywhere.
* Abstract level: a predicted abstract is label-correct if it is gold evidence for the claim and the label
  matches; it is rationale-correct if, in addition, its first MAX_ABSTRACT_SENTS predicted sentences contain
  every sentence of at least one gold rationale.
* Sentence level: a predicted sentence is correctly selected if it belongs to a gold rationale all of whose
  sentences were predicted for that abstract; selection+label also needs the abstract label to match.
* Precision divides by predicted (non-NEI) abstracts or sentences; recall by gold abstracts or rationale
  sentences.
"""

MAX_ABSTRACT_SENTS = 3


def _prf(correct: int, predicted: int, gold: int) -> dict:
    precision = correct / predicted if predicted else 0.0
    recall = correct / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "correct": correct, "predicted": predicted,
            "gold": gold}


def _gold_label(rationales: list[dict]) -> str:
    labels = {r["label"] for r in rationales}
    if len(labels) != 1:
        raise ValueError("A gold abstract must carry a single label.")
    return labels.pop()


def _key(doc) -> str:
    return str(doc)


def evaluate(gold: dict, predicted: dict) -> dict:
    gold = {str(c): {_key(d): r for d, r in docs.items()} for c, docs in gold.items()}
    predicted = {str(c): {_key(d): p for d, p in docs.items()} for c, docs in predicted.items()}
    unknown = set(predicted) - set(gold)
    if unknown:
        raise ValueError(f"Predictions for claims without gold entries: {sorted(unknown)[:5]}")
    n_gold_abstracts = sum(len(docs) for docs in gold.values())
    n_gold_sentences = sum(len(r["sentences"]) for docs in gold.values() for rs in docs.values() for r in rs)
    counts = dict.fromkeys(("abstracts", "label_only", "rationalized", "sentences", "selection", "selection_label"),
                           0)
    for claim, docs in predicted.items():
        for doc, prediction in docs.items():
            if prediction["label"] == "NEI":
                continue
            sentences = list(dict.fromkeys(prediction.get("sentences", [])))
            counts["abstracts"] += 1
            counts["sentences"] += len(sentences)
            rationales = gold[claim].get(doc)
            if not rationales:
                continue
            label_ok = prediction["label"] == _gold_label(rationales)
            chosen = set(sentences)
            if label_ok:
                counts["label_only"] += 1
                first = set(sentences[:MAX_ABSTRACT_SENTS])
                counts["rationalized"] += any(set(r["sentences"]) <= first for r in rationales)
            for sentence in sentences:
                if any(sentence in r["sentences"] and set(r["sentences"]) <= chosen for r in rationales):
                    counts["selection"] += 1
                    counts["selection_label"] += label_ok
    return {
        "abstract_label_only": _prf(counts["label_only"], counts["abstracts"], n_gold_abstracts),
        "abstract_label_rationale": _prf(counts["rationalized"], counts["abstracts"], n_gold_abstracts),
        "sentence_selection": _prf(counts["selection"], counts["sentences"], n_gold_sentences),
        "sentence_selection_label": _prf(counts["selection_label"], counts["sentences"], n_gold_sentences),
        "protocol": "original SciFact (abstract and sentence level, rationale-aware)",
    }
