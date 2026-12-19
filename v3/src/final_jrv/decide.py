"""Decision rule shared by training-time validation, evaluation, the notebook and the Streamlit app.

A directional label (SUPPORT/CONTRADICT) is predicted only if
  1. the calibrated argmax over all three classes is not NEI (a directional class can never override NEI), and
  2. its calibrated probability is >= tau_label, and
  3. (rationale-aware models) at least one sentence has P(rationale) >= tau_rat.
Otherwise the pair is NEI. Rationale = sentences with P >= tau_rat in descending probability, at most 3
(SciFact's MAX_ABSTRACT_SENTS). Models without a rationale head (ablation C0) skip condition 3 and emit no rationale.
"""

import numpy as np

from papersentry.data.schema import LABELS

MAX_SENTENCES = 3


def softmax_t(logits, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def decide(probs, rationale_probs, tau_label: float, tau_rat: float | None) -> tuple[str, list[int]]:
    probs = np.asarray(probs, dtype=np.float64)
    top = int(np.argmax(probs))
    if top == 0 or probs[top] < tau_label:
        return "NEI", []
    if tau_rat is None:
        return LABELS[top], []
    r = np.asarray(rationale_probs, dtype=np.float64)
    chosen = [int(i) for i in np.argsort(-r, kind="stable") if r[i] >= tau_rat][:MAX_SENTENCES]
    if not chosen:
        return "NEI", []
    return LABELS[top], chosen
