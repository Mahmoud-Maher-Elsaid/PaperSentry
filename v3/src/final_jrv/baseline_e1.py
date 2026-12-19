"""E1 reference under the FINAL_JRV evaluation: inference only on saved E1 weights (SHA-256 verified on load).

* E1 (as frozen): top-3 hybrid abstracts, ranker top-3 sentences with p >= 0.5 (else top-1), verifier argmax.
* E1 + Tier-2: the same E1 verifier logits and ranker probabilities, with FINAL_JRV's calibration recipe
  (temperature on inner validation) and the same k / tau_label / tau_rat grid and decision rule (ranker sentence
  probabilities act as the rationale scores). This separates "better thresholds" from "retraining".
Never writes into v3/runs/E1.
"""

import numpy as np
from papersentry_v2.inputs import evidence_span
from papersentry_v3 import evaluate as v3_evaluate
from papersentry_v3 import trainer

from final_jrv.config import V3, load
from final_jrv.evaluate import score
from papersentry.data.schema import LABELS
from papersentry.models.examples import Example

E1_RUNS = V3 / "runs" / "E1"


def e1_scores(fold: int, seed: int, rows: list[dict], pools: dict, documents: dict, device, depth: int) -> dict:
    folder = E1_RUNS / f"fold-{fold}" / f"seed-{seed}"
    verifier = trainer.load("verifier", folder / "verifier", device)
    ranker = trainer.load("ranker", folder / "ranker", device)
    keys = [(r["id"], d) for r in rows for d in pools[r["id"]][:depth]]
    claims = {r["id"]: r["claim"] for r in rows}
    sentence_rows = [Example(claims[c], 0, str(c), pair=s) for c, d in keys for s in documents[d]["abstract"]]
    probs = ranker.probabilities(sentence_rows)[:, 1]
    ranker_probs, cursor = {}, 0
    for c, d in keys:
        n = len(documents[d]["abstract"])
        ranker_probs[(c, d)] = probs[cursor:cursor + n]
        cursor += n
    chosen = {k: v3_evaluate._rationale(ranker_probs[k], 3, 0.5) for k in keys}
    logits = verifier.logits([Example(claims[c], 0, str(c), pair=evidence_span(documents[d], chosen[(c, d)]))
                              for c, d in keys])
    del verifier, ranker
    return {k: (np.asarray(z, dtype=np.float64), np.asarray(ranker_probs[k], dtype=np.float64), chosen[k])
            for k, z in zip(keys, logits, strict=True)}


def e1_frozen_predictions(rows, pools, scores, k: int = 3) -> dict:
    return {r["id"]: {d: {"label": LABELS[int(np.argmax(scores[(r["id"], d)][0]))], "sentences": scores[(r["id"], d)][2]}
                      for d in pools[r["id"]][:k]} for r in rows}


def as_joint_scores(scores: dict) -> dict:
    """E1 as one window per abstract: verifier logits (input = E1's own ranker rationale) and the ranker's sentence
    probabilities as the rationale scores that the tau_rat gate reads (D-043)."""
    return {k: [(0, v[0], v[1])] for k, v in scores.items()}


def save_e1_scores(path, scores: dict) -> None:
    from final_jrv.config import write_json

    write_json(path, [[c, d, [float(x) for x in v[0]], [float(x) for x in v[1]], list(v[2])]
                      for (c, d), v in scores.items()])


def load_e1_scores(path) -> dict:
    from final_jrv.config import read_json

    return {(c, d): (np.array(z), np.array(r), ch) for c, d, z, r, ch in read_json(path)}


def e1_calibration(inner_rows: list[dict], pools: dict, inner_scores: dict) -> dict:
    """E1 + Tier-2 tuning: exactly FINAL_JRV's calibrate_and_tune on the fold's inner-validation predictions only."""
    from final_jrv.train import calibrate_and_tune

    return calibrate_and_tune(inner_rows, pools, as_joint_scores(inner_scores), True)


def stored_hybrid_counts(fold: int, seed: int) -> dict:
    from final_jrv.config import read_json

    return read_json(E1_RUNS / f"fold-{fold}" / f"seed-{seed}" / "evaluation.json")["pipeline"]["hybrid"][
        "abstract_label_only"]


def check_reproduction(fold, seed, held_rows, pools, scores) -> dict:
    """E1 frozen predictions on the held fold must reproduce the stored E1 hybrid counts exactly."""
    got = score(held_rows, e1_frozen_predictions(held_rows, pools, scores))["abstract_label_only"]
    want = stored_hybrid_counts(fold, seed)
    return {"stored": [want["correct"], want["predicted"], want["gold"]],
            "recomputed": [got["correct"], got["predicted"], got["gold"]],
            "exact": (want["correct"], want["predicted"], want["gold"]) == (got["correct"], got["predicted"], got["gold"])}


__all__ = ["e1_scores", "e1_frozen_predictions", "as_joint_scores", "check_reproduction", "load"]
