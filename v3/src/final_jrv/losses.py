"""L = CE_w(label; per-pair label smoothing) + lambda * mean_i BCE_pos_weight(rationale_i), masked to kept sentences."""

import math

import torch
from torch.nn import functional as F


def class_weights(labels: list[int], clip=(0.5, 5.0)) -> list[float]:
    total = len(labels)
    out = []
    for c in range(3):
        n_c = max(1, sum(1 for y in labels if y == c))
        out.append(min(clip[1], max(clip[0], math.sqrt(total / (3 * n_c)))))
    return out


def pos_weight(n_pos: int, n_neg: int, clip=(1.0, 10.0)) -> float:
    return min(clip[1], max(clip[0], n_neg / max(1, n_pos)))


def joint_loss(label_logits, rationale_logits, batch, weights: torch.Tensor, pos_w: float, lam: float) -> tuple:
    logp = F.log_softmax(label_logits.float(), dim=-1)
    y = batch["labels"]
    eps = batch["smoothing"].unsqueeze(-1)
    target = F.one_hot(y, 3).float() * (1 - eps) + eps / 3
    w = weights[y] * batch["label_weight"]
    per_pair = -(target * logp).sum(-1) * w
    label_loss = per_pair.sum() / w.sum().clamp_min(1e-6)
    if lam == 0:
        return label_loss, label_loss.detach(), torch.zeros((), device=label_loss.device)
    mask = batch["sep_mask"].float()
    bce = F.binary_cross_entropy_with_logits(rationale_logits.float(), batch["rationale"], reduction="none",
                                             pos_weight=torch.tensor(pos_w, device=mask.device))
    per_pair_r = (bce * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    rw = batch["rationale_weight"]
    rationale_loss = (per_pair_r * rw).sum() / rw.sum().clamp_min(1e-6)
    return label_loss + lam * rationale_loss, label_loss.detach(), rationale_loss.detach()
