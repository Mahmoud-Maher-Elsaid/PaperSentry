"""SciFact-Open evaluation (Wadden et al., 2022): abstract-level, label-only. Kept separate on purpose.

SciFact-Open annotates evidence only for abstracts surfaced by a pool of retrieval systems over a ~500K
abstract corpus, so evidence coverage is incomplete. This module never touches rationale sentences.

  gold[claim_id]     = {doc_id: "SUPPORT" | "CONTRADICT"}   pooled, annotated evidence
  judged[claim_id]   = {doc_id, ...}                         every abstract annotated for the claim (any label)
  predicted[claim_id] = {doc_id: "SUPPORT" | "CONTRADICT" | "NEI"}

Main metric (as in the paper's setting): a predicted non-NEI abstract is correct if it is pooled evidence with
the same label; unjudged predictions count as incorrect. Sensitivity analysis only: precision restricted to
judged abstracts, which bounds how much incomplete pooling could understate precision.
"""


def _prf(correct: int, predicted: int, gold: int) -> dict:
    precision = correct / predicted if predicted else 0.0
    recall = correct / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "correct": correct, "predicted": predicted,
            "gold": gold}


def evaluate(gold: dict, judged: dict, predicted: dict) -> dict:
    gold = {str(c): {str(d): label for d, label in docs.items()} for c, docs in gold.items()}
    judged = {str(c): {str(d) for d in docs} for c, docs in judged.items()}
    for claim, docs in gold.items():
        if not set(docs) <= judged.get(claim, set()):
            raise ValueError(f"Gold evidence for claim {claim} must be judged.")
        if set(docs.values()) - {"SUPPORT", "CONTRADICT"}:
            raise ValueError("Pooled gold labels are SUPPORT or CONTRADICT.")
    correct = predicted_n = judged_predicted = 0
    for claim, docs in predicted.items():
        claim = str(claim)
        for doc, label in docs.items():
            if label == "NEI":
                continue
            predicted_n += 1
            doc = str(doc)
            judged_predicted += doc in judged.get(claim, set())
            correct += gold.get(claim, {}).get(doc) == label
    n_gold = sum(len(docs) for docs in gold.values())
    main = _prf(correct, predicted_n, n_gold)
    return {
        "abstract_label_only": main,
        "sensitivity_judged_only_precision": correct / judged_predicted if judged_predicted else 0.0,
        "unjudged_predictions": predicted_n - judged_predicted,
        "protocol": "SciFact-Open abstract-level label-only (pooled, incomplete evidence)",
        "caveat": "Recall is relative to pooled evidence; unjudged predictions are counted as incorrect.",
    }
