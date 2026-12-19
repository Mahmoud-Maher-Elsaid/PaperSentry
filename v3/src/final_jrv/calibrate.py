"""Temperature scaling (LBFGS on NLL) and the k / tau_label / tau_rat grid, fitted on inner validation only."""

import numpy as np
import torch

from final_jrv.decide import softmax_t


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    z = torch.tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.tensor(np.asarray(labels), dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(np.clip(log_t.exp().item(), 0.05, 20.0))


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1))))


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[labels]
    return float(np.mean(((probs - onehot) ** 2).sum(1)))


def reliability(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> list:
    conf, correct = probs.max(1), (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        out.append([float(lo), float(hi), int(m.sum()), float(conf[m].mean()) if m.any() else None,
                    float(correct[m].mean()) if m.any() else None])
    return out


def calibration_report(logits: np.ndarray, labels: np.ndarray, temperature: float, bins: int = 15) -> dict:
    raw, cal = softmax_t(logits, 1.0), softmax_t(logits, temperature)
    return {"temperature": temperature, "pairs": int(len(labels)),
            "before": {"nll": nll(raw, labels), "ece": ece(raw, labels, bins), "brier": brier(raw, labels)},
            "after": {"nll": nll(cal, labels), "ece": ece(cal, labels, bins), "brier": brier(cal, labels)},
            "reliability_after": reliability(cal, labels, bins)}


def grid_search(score_fn, k_grid, tau_label_grid, tau_rat_grid) -> tuple[dict, list]:
    """score_fn(k, tau_label, tau_rat) -> metric dict with abstract_label_only P/R/F1. Tie-break: F1, precision,
    smaller k, larger tau_label, larger tau_rat."""
    rows = []
    for k in k_grid:
        for tl in tau_label_grid:
            for tr in tau_rat_grid:
                m = score_fn(k, tl, tr)["abstract_label_only"]
                rows.append({"k": k, "tau_label": tl, "tau_rat": tr, "f1": m["f1"], "precision": m["precision"],
                             "recall": m["recall"]})
    best = max(rows, key=lambda r: (round(r["f1"], 12), round(r["precision"], 12), -r["k"], r["tau_label"],
                                    -1 if r["tau_rat"] is None else r["tau_rat"]))
    return best, rows
