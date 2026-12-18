"""Numerical check before mixed precision is allowed (R6 requirement; DECISION_LOG D-031).

bf16 autocast is used for training only if, on this GPU, torch version and SciBERT asset:
  1. forward logits under bf16 agree with fp32 (max |difference| <= 0.10 and argmax agreement >= 0.95), and
  2. ten identical optimisation steps from the same initial weights and batches give finite bf16 losses whose
     mean relative deviation from the fp32 losses is <= 0.05.
Otherwise training runs in fp32. The record (numbers only) is protocol/precision_check.json.
"""

import copy
import math
import random
from datetime import UTC, datetime

from papersentry.utils.paths import local, read_json
from papersentry_v3.paths import contained, write_protocol

LOGIT_TOLERANCE = 0.10
ARGMAX_AGREEMENT = 0.95
LOSS_TOLERANCE = 0.05
STEPS = 10


def environment() -> dict:
    import torch

    assets = read_json(local("models", "assets.json"))["scientific"]
    gpu = cuda_usable()
    return {"gpu": torch.cuda.get_device_name(0) if gpu else None,
            "torch": torch.__version__, "cuda": torch.version.cuda, "scibert_revision": assets["revision"],
            "bf16_supported": bool(gpu and torch.cuda.is_bf16_supported())}


def cuda_usable() -> bool:
    """is_available() can be True with no visible device (CUDA_VISIBLE_DEVICES empty); review finding A6."""
    import torch

    return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)


def run_check() -> dict:
    import torch

    from papersentry.models.neural import forward
    from papersentry.utils.runtime import seed_all
    from papersentry_v3 import data, trainer

    env = environment()
    result = {"checked": datetime.now(UTC).isoformat(), "environment": env, "tolerances": {
        "logit_max_abs": LOGIT_TOLERANCE, "argmax_agreement": ARGMAX_AGREEMENT, "loss_mean_rel": LOSS_TOLERANCE,
        "steps": STEPS}}
    if not env["bf16_supported"]:
        result |= {"passed": False, "mode": "fp32", "reason": "bf16 not supported on this device"}
        write_protocol("precision_check.json", result)
        return result
    device = torch.device("cuda")
    examples = data.verifier_sets(data.fold_data(0), {"nei": "v2", "verified_contradictions": False})["train"]
    batch = random.Random(0).sample(examples, 48)
    seed_all(231000814)
    model, collator = trainer.model_for("verifier", trainer.hyper())
    model.to(device)
    initial = copy.deepcopy(model.state_dict())
    x, y = collator(batch)
    x = {k: v.to(device) for k, v in x.items()}
    model.eval()
    with torch.inference_mode():
        fp32 = forward(model, x).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bf16 = forward(model, x).float()
    max_diff = float((fp32 - bf16).abs().max())
    agreement = float((fp32.argmax(1) == bf16.argmax(1)).float().mean())

    batches = [collator(batch[i:i + 12]) for i in range(0, 48, 12)]
    reference = loss_trajectory(model, initial, batches, False, device)
    repeat = loss_trajectory(model, initial, batches, False, device)
    mixed = loss_trajectory(model, initial, batches, True, device)
    finite = all(math.isfinite(v) for v in reference + mixed)
    relative = mean_relative(reference, mixed)
    passed = finite and max_diff <= LOGIT_TOLERANCE and agreement >= ARGMAX_AGREEMENT and relative <= LOSS_TOLERANCE
    result |= {"passed": passed, "mode": "bf16" if passed else "fp32", "logit_max_abs_diff": round(max_diff, 5),
               "argmax_agreement": round(agreement, 4), "loss_mean_rel_diff": round(relative, 5),
               "fp32_repeat_mean_rel_diff": round(mean_relative(reference, repeat), 5),
               "fp32_losses": [round(v, 5) for v in reference], "bf16_losses": [round(v, 5) for v in mixed],
               "all_finite": finite, "dropout": "disabled during the trajectory, so only numerics differ"}
    del model
    torch.cuda.empty_cache()
    write_protocol("precision_check.json", result)
    return result


def mean_relative(a: list[float], b: list[float]) -> float:
    return sum(abs(x - y) / max(abs(x), 1e-6) for x, y in zip(a, b, strict=True)) / len(a)


def loss_trajectory(model, initial: dict, batches: list, use_bf16: bool, device) -> list[float]:
    """STEPS optimiser steps from identical weights on identical batches with dropout OFF (eval mode).

    Dropout masks are random and can be drawn differently by fp32 and bf16 attention kernels, which would
    confound a precision comparison (found in the first check: 3.4% loss difference before any update).
    """
    import torch
    from torch.nn import functional as F

    from papersentry.models.neural import forward
    from papersentry.utils.runtime import seed_all

    model.load_state_dict(initial)
    model.eval()
    seed_all(231000814)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.8e-5, weight_decay=0.02)
    losses = []
    for step in range(STEPS):
        bx, by = batches[step % len(batches)]
        bx = {k: v.to(device) for k, v in bx.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            loss = F.cross_entropy(forward(model, bx).float(), by.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def allowed_mode() -> str:
    """bf16 only with a passing record for the current environment; fp32 otherwise."""
    path = contained("protocol", "precision_check.json")
    if not path.exists():
        return "fp32"
    record = read_json(path)
    return "bf16" if record.get("passed") and record.get("environment") == environment() else "fp32"
