"""The ONE abstract-level decision function (D-042), shared by early stopping, calibration, threshold search,
CV evaluation, reserve evaluation, the notebook and the Streamlit app.

A window is (offset, label_logits[3], rationale_probs[n_window_sentences] or None). With temperature-scaled
probabilities a window PASSES if its argmax is not NEI, max(P_sup, P_con) >= tau_label and (rationale-aware models)
some sentence has P_rat >= tau_rat. A predicted NEI is never overridden.
* label: the passing window with the highest max(P_sup, P_con); a SUPPORT-vs-CONTRADICT disagreement between passing
  windows is resolved by that probability and counted as a window_label_conflict;
* no passing window -> NEI;
* rationale: sentences with P_rat >= tau_rat from passing windows whose label equals the abstract label, top 3 by
  P_rat, returned in document order with original sentence indices;
* confidence: the winning window's calibrated probability; for NEI, 1 - max over all windows of max(P_sup, P_con).
Models without a rationale head (ablation C0) use tau_rat=None: no rationale condition and no rationale output.
"""

from dataclasses import dataclass

import numpy as np

from papersentry.data.schema import LABELS

MAX_SENTENCES = 3


def softmax_t(logits, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


@dataclass
class Decision:
    label: str
    sentences: list
    confidence: float
    conflict: bool
    sentence_probs: list | None = None   # abstract-indexed P_rat (display only)


def aggregate_abstract(windows: list, temperature: float, tau_label: float, tau_rat: float | None) -> Decision:
    passing, best_directional = [], 0.0
    for offset, logits, rat in windows:
        p = softmax_t(logits, temperature)
        directional = float(max(p[1], p[2]))
        best_directional = max(best_directional, directional)
        top = int(np.argmax(p))
        if top == 0 or directional < tau_label:
            continue
        if tau_rat is not None and (rat is None or not len(rat) or float(np.max(rat)) < tau_rat):
            continue
        passing.append((directional, top, offset, rat))
    sentence_probs = _sentence_probs(windows)
    if not passing:
        return Decision("NEI", [], 1.0 - best_directional, False, sentence_probs)
    winner = max(passing, key=lambda w: (w[0], -w[2]))
    label = winner[1]
    conflict = len({w[1] for w in passing}) > 1
    chosen = []
    if tau_rat is not None:
        candidates = [(float(r), w[2] + i) for w in passing if w[1] == label for i, r in enumerate(w[3])
                      if r >= tau_rat]
        chosen = sorted(i for _, i in sorted(candidates, key=lambda c: (-c[0], c[1]))[:MAX_SENTENCES])
    return Decision(LABELS[label], chosen, winner[0], conflict, sentence_probs)


def _sentence_probs(windows: list) -> list | None:
    if any(w[2] is None for w in windows):
        return None
    total = max(w[0] + len(w[2]) for w in windows)
    out = [0.0] * total
    for offset, _, rat in windows:
        for i, r in enumerate(rat):
            out[offset + i] = float(r)
    return out


def decide(probs, rationale_probs, tau_label: float, tau_rat: float | None) -> tuple[str, list[int]]:
    """Single-window convenience wrapper (probabilities already calibrated): same rule as aggregate_abstract."""
    logits = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1))
    rat = None if rationale_probs is None else np.asarray(rationale_probs, dtype=np.float64)
    d = aggregate_abstract([(0, logits, rat)], 1.0, tau_label, tau_rat)
    return d.label, d.sentences
