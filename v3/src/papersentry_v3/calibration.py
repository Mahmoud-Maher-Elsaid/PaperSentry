"""Per-fold temperature scaling fitted on the inner slice only (never on the outer held-out fold)."""

import numpy as np
from scipy.special import softmax

from papersentry.evaluation.metrics import classification, temperature_fit


def fit_temperature(inner_logits: np.ndarray, inner_labels: list[int]) -> float:
    if len(inner_labels) == 0:
        raise ValueError("Temperature needs inner-slice examples.")
    return temperature_fit(np.asarray(inner_logits), list(inner_labels))


def calibrated(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(np.asarray(logits) / temperature, axis=1)


def report(labels: list[int], logits: np.ndarray, temperature: float, names: tuple[str, ...]) -> dict:
    return {"uncalibrated": classification(labels, softmax(np.asarray(logits), axis=1), names),
            "calibrated": classification(labels, calibrated(logits, temperature), names),
            "temperature": temperature}
