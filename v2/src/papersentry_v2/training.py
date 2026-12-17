"""Regularized SciBERT training with durable checkpoint selection and a wall-clock guard."""

import logging
import math
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from papersentry.data.schema import LABELS, ROLES
from papersentry.models.neural import Collator, NeuralPredictor, forward
from papersentry.training.checkpoint import Checkpoints
from papersentry.utils.paths import local, write_json
from papersentry.utils.runtime import seed_all
from papersentry_v2.budget import BudgetExpired, Phase
from papersentry_v2.context import contained, digest
from papersentry_v2.inputs import imbalance

LOGGER = logging.getLogger(__name__)
TASK_LABELS = {"pubmed": ROLES, "verifier": LABELS, "ranker": ("IRRELEVANT", "RELEVANT")}


@dataclass
class EarlyStop:
    patience: int
    min_delta: float
    best: float = -1.0
    anchor: float = -1.0
    stale: int = 0

    def observe(self, score: float) -> bool:
        """Track the true best checkpoint and a separate meaningful-improvement anchor."""
        if not math.isfinite(score):
            raise ValueError("Validation macro-F1 is non-finite.")
        is_best = score > self.best
        if is_best:
            self.best = score
        if score > self.anchor and score - self.anchor >= self.min_delta:
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1
        return is_best

    @property
    def stopped(self) -> bool:
        return self.stale >= self.patience


def lr_factor(step: int, warmup: int, horizon: int, floor: float) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    fraction = min(1.0, (step - warmup) / max(1, horizon - warmup))
    return floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2


def model_for(job: str, cfg: dict, assets: dict):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    path = local(assets["scientific"]["path"])
    labels = TASK_LABELS[job]
    model_config = AutoConfig.from_pretrained(path, num_labels=len(labels), local_files_only=True,
                                              trust_remote_code=False)
    model_config.hidden_dropout_prob = cfg["dropout"]
    model_config.classifier_dropout = cfg["dropout"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, config=model_config, local_files_only=True, trust_remote_code=False,
    )
    kind = {"pubmed": "roles", "verifier": "verification", "ranker": "ranking"}[job]
    return model, Collator(kind, cfg["max_length"], contextual=job == "pubmed", tokenizer=tokenizer)


def checkpoint_for(folder, manifest: dict, job: str) -> Checkpoints:
    return Checkpoints(contained(folder, "checkpoints", job), digest({"run": manifest["signature"], "job": job}))


def predict_logits(predictor: NeuralPredictor, rows: list, phase: Phase | None = None) -> np.ndarray:
    arrays = []
    for start in range(0, len(rows), predictor.batch * 8):
        if phase:
            phase.guard()
        arrays.append(predictor.logits(rows[start:start + predictor.batch * 8]))
    return np.concatenate(arrays)


def _diagnose(predictor, rows, labels, phase) -> tuple[float, float]:
    logits = predict_logits(predictor, rows, phase)
    y = torch.tensor([row.label for row in rows], dtype=torch.long)
    loss = F.cross_entropy(torch.from_numpy(logits), y).item()
    score = f1_score(y.numpy(), logits.argmax(1), labels=range(len(labels)), average="macro", zero_division=0)
    return float(loss), float(score)


def _train_epoch(model, collator, rows, cfg, optimizer, scheduler, scaler, autocast, class_weights,
                 device, epoch, smoothing, phase) -> tuple[float, float]:
    use_cuda = device.type == "cuda"
    seed_all(cfg["seed"] + epoch + 1)
    order = list(range(len(rows)))
    random.Random(cfg["seed"] + epoch + 1).shuffle(order)
    model.train()
    batch = cfg["batch"]
    group_size = batch * cfg["accumulate"]
    total_loss, total_weight = 0.0, 0.0
    started = time.perf_counter()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    for start in range(0, len(order), group_size):
        phase.guard()
        ordered = [rows[i] for i in order[start:start + group_size]]
        weights = [getattr(row, "weight", 1.0) * class_weights[row.label] for row in ordered]
        weight_sum = sum(weights)
        optimizer.zero_grad(set_to_none=True)
        for i in range(0, len(ordered), batch):
            phase.guard()
            x, y = collator(ordered[i:i + batch])
            x = {key: value.to(device) for key, value in x.items()}
            w = torch.tensor(weights[i:i + batch], device=device, dtype=torch.float32)
            with torch.autocast(device.type, dtype=autocast, enabled=use_cuda):
                logits = forward(model, x)
                sample_loss = F.cross_entropy(logits, y.to(device), reduction="none", label_smoothing=smoothing)
                loss = (sample_loss * w).sum()
            loss_value = float(loss.detach().item())
            if not math.isfinite(loss_value):
                raise FloatingPointError("Non-finite training loss.")
            total_loss += loss_value
            scaler.scale(loss / weight_sum).backward()
        total_weight += weight_sum
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"], error_if_nonfinite=not scaler.is_enabled())
        prior_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= prior_scale:
            scheduler.step()
    if use_cuda:
        torch.cuda.synchronize(device)
    return total_loss / total_weight, time.perf_counter() - started


def fit(folder, manifest: dict, job: str, rows: list, val: list, phase: Phase, device: torch.device) -> dict:
    cfg = manifest["config"]
    labels = TASK_LABELS[job]
    cp = checkpoint_for(folder, manifest, job)
    saved = cp.load("last")
    history = saved["history"] if saved else []
    monitor = EarlyStop(**saved["early_stop"]) if saved else EarlyStop(cfg["patience"], cfg["min_delta"])
    audit = imbalance(rows, len(labels)) if job != "pubmed" else {
        "raw_counts": [sum(row.label == i for row in rows) for i in range(len(labels))],
        "loss_weights": [1.0] * len(labels),
    }
    stop = "early_stopping" if monitor.stopped else "epoch_ceiling"
    start_epoch = saved["epoch"] + 1 if saved else 0
    try:
        if not monitor.stopped and start_epoch < cfg["max_epochs"]:
            phase.guard()
            seed_all(cfg["seed"])
            model, collator = model_for(job, cfg, manifest["assets"])
            model.to(device)
            parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
            decay = [p for name, p in parameters if p.ndim > 1 and not name.endswith("bias")]
            no_decay = [p for name, p in parameters if p.ndim <= 1 or name.endswith("bias")]
            optimizer = torch.optim.AdamW(
                [{"params": decay, "weight_decay": cfg["weight_decay"]},
                 {"params": no_decay, "weight_decay": 0.0}],
                lr=cfg["learning_rate"],
            )
            updates = math.ceil(len(rows) / (cfg["batch"] * cfg["accumulate"]))
            schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(
                step, round(updates * cfg["warmup_epochs"]), updates * cfg["cosine_epochs"], cfg["lr_floor"],
            ))
            fp16 = device.type == "cuda" and not torch.cuda.is_bf16_supported()
            autocast = torch.float16 if fp16 else torch.bfloat16
            scaler = torch.amp.GradScaler("cuda", enabled=fp16)
            if saved:
                model.load_state_dict(saved["model"])
                optimizer.load_state_dict(saved["optimizer"])
                schedule.load_state_dict(saved["scheduler"])
                scaler.load_state_dict(saved["scaler"])
                del saved
            probe = random.Random(cfg["seed"]).sample(rows, min(2048, len(rows)))
            smoothing = cfg["pubmed_label_smoothing"] if job == "pubmed" else 0.0
            for epoch in range(start_epoch, cfg["max_epochs"]):
                phase.guard()
                if history and phase.remaining() < median_epoch_seconds(history) * 1.05:
                    raise BudgetExpired("Remaining time is below the observed time for another full epoch.")
                started = time.perf_counter()
                loss, seconds = _train_epoch(model, collator, rows, cfg, optimizer, schedule, scaler,
                                             autocast, audit["loss_weights"], device, epoch, smoothing, phase)
                predictor = NeuralPredictor(model, collator, device, cfg["batch"])
                train_nll, train_f1 = _diagnose(predictor, probe, labels, phase)
                val_nll, val_f1 = _diagnose(predictor, val, labels, phase)
                best = monitor.observe(val_f1)
                row = {
                    "epoch": epoch + 1, "weighted_training_loss": loss, "train_probe_nll": train_nll,
                    "train_probe_macro_f1": train_f1, "validation_nll": val_nll, "validation_macro_f1": val_f1,
                    "train_minus_validation_macro_f1": train_f1 - val_f1, "validation_minus_train_nll": val_nll - train_nll,
                    "training_seconds": seconds, "epoch_seconds": time.perf_counter() - started,
                    "examples_per_second": len(rows) / max(seconds, 1e-12), "lr": schedule.get_last_lr()[0],
                    "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                    "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                }
                history.append(row)
                cp.save({"epoch": epoch, "history": history, "early_stop": asdict(monitor), "model": model.state_dict(),
                         "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
                         "scaler": scaler.state_dict()}, best=best)
                phase.budget.record(force=True)
                LOGGER.info("%s epoch %d train probe F1 %.4f | validation F1 %.4f | gap %+.4f", job,
                            epoch + 1, train_f1, val_f1, train_f1 - val_f1)
                if monitor.stopped:
                    stop = "early_stopping"
                    break
    except BudgetExpired as exc:
        LOGGER.info("%s: %s", job, exc)
        stop = "budget_limited"
    report = {"job": job, "status": stop, "checkpoint": cp.metadata().get("best"), "history": history,
              "training_distribution": audit, "validation_examples": len(val), "training_examples": len(rows)}
    write_json(contained(folder, "training", f"{job}.json"), report)
    return report


def median_epoch_seconds(history: list[dict]) -> float:
    recent = sorted(row["epoch_seconds"] for row in history[-3:])
    return recent[len(recent) // 2]


def restore(folder, manifest: dict, job: str, device: torch.device, temperature: float = 1.0) -> NeuralPredictor:
    """Load the best recorded validation checkpoint, including integrity verification."""
    checkpoint = checkpoint_for(folder, manifest, job)
    state = checkpoint.load("best")
    if state is None:
        raise ValueError(f"No completed V2 validation checkpoint for {job}.")
    model, collator = model_for(job, manifest["config"], manifest["assets"])
    model.load_state_dict(state["model"])
    return NeuralPredictor(model, collator, device, manifest["config"]["batch"], temperature)
