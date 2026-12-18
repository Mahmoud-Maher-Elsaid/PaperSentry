"""V3 component trainer (R6): SciBERT verifier and ranker with early stopping, resumable checkpoints and logging.

Design (DECISION_LOG D-031):
* AdamW (decoupled weight decay on weights only), dropout, gradient clipping, linear warmup then cosine decay.
* Class imbalance: V2's sqrt-inverse effective-frequency loss weights (clipped 0.65-1.65) for B0; E3 uses
  inverse effective frequency (clipped 0.5-3.0). Example weights (augmentation, unjudged negatives) multiply in.
* Every epoch records weighted training loss, validation NLL and macro-F1 (and ranker recall@3), a training
  probe built like validation, the train-validation gaps, learning rate, throughput, peak VRAM and GPU samples.
* Early stopping monitors the pre-registered selection metric (macro-F1, NLL or recall@3) with patience 5 and
  min_delta 0.001: patience counts epochs without a meaningful improvement, while the restored checkpoint is the
  true best epoch. max_epochs (100) is a ceiling only.
* Resume: the last completed epoch is checkpointed atomically (SHA-256 verified) with optimiser, scheduler and
  early-stopping state; epoch-level seeding makes a resumed run follow the same data order. A signature over
  configuration, data identity, seed and precision refuses to resume a changed run.
* After completion the best weights are kept (model state only, SHA-256 recorded) and resumable checkpoints are
  deleted, because they hold optimiser state (about 1.3 GB each).
"""

import logging
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from papersentry.data.schema import LABELS
from papersentry.models.examples import Example
from papersentry.models.neural import Collator, NeuralPredictor, forward
from papersentry.training.checkpoint import Checkpoints
from papersentry.utils.paths import local, read_json, sha256, write_json
from papersentry.utils.runtime import seed_all
from papersentry_v3.experiments import BASE
from papersentry_v3.paths import derived_seed, digest

LOGGER = logging.getLogger("papersentry_v3.trainer")
TASK_LABELS = {"verifier": LABELS, "ranker": ("IRRELEVANT", "RELEVANT")}
INFERENCE_BATCH = 64


def hyper() -> dict:
    return dict(BASE)


def model_for(job: str, h: dict):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    path = local(read_json(local("models", "assets.json"))["scientific"]["path"])
    model_config = AutoConfig.from_pretrained(path, num_labels=len(TASK_LABELS[job]), local_files_only=True,
                                              trust_remote_code=False)
    model_config.hidden_dropout_prob = h["dropout"]
    model_config.classifier_dropout = h["dropout"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(path, config=model_config, local_files_only=True,
                                                               trust_remote_code=False)
    return model, Collator("verification" if job == "verifier" else "ranking", h["max_length"], contextual=False,
                           tokenizer=tokenizer)


@dataclass
class Monitor:
    """Early stopping on one metric. 'best' is the true optimum; 'anchor' tracks meaningful improvement."""

    mode: str
    patience: int
    min_delta: float
    best: float | None = None
    anchor: float | None = None
    stale: int = 0
    best_epoch: int = 0

    def observe(self, score: float, epoch: int) -> bool:
        if not math.isfinite(score):
            raise ValueError("Selection metric is non-finite.")
        sign = 1.0 if self.mode == "max" else -1.0
        is_best = self.best is None or sign * score > sign * self.best
        if is_best:
            self.best, self.best_epoch = score, epoch
        if self.anchor is None or sign * (score - self.anchor) >= self.min_delta - 1e-12:
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1
        return is_best

    @property
    def stopped(self) -> bool:
        return self.stale >= self.patience


def class_weights(rows: list, classes: int, kind: str) -> dict:
    effective = [sum(r.weight for r in rows if r.label == c) for c in range(classes)]
    raw = [sum(1 for r in rows if r.label == c) for c in range(classes)]
    if any(e <= 0 for e in effective):
        raise ValueError("Training requires examples from every class.")
    average = sum(effective) / classes
    if kind == "sqrt_balanced":
        weights = [max(0.65, min(1.65, math.sqrt(average / e))) for e in effective]
    elif kind == "inverse_balanced":
        weights = [max(0.5, min(3.0, average / e)) for e in effective]
    else:
        raise ValueError(f"Unknown loss weighting {kind}.")
    return {"kind": kind, "raw_counts": raw, "effective_counts": [round(e, 3) for e in effective],
            "loss_weights": weights}


def lr_factor(step: int, warmup: int, horizon: int, floor: float) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    fraction = min(1.0, (step - warmup) / max(1, horizon - warmup))
    return floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2


def predictor(model, collator, device) -> NeuralPredictor:
    return NeuralPredictor(model, collator, device, INFERENCE_BATCH)


def diagnose(pred: NeuralPredictor, rows: list, classes: int) -> dict:
    logits = pred.logits(rows)
    y = np.array([r.label for r in rows])
    nll = float(F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y)).item())
    f1 = float(f1_score(y, logits.argmax(1), labels=list(range(classes)), average="macro", zero_division=0))
    return {"nll": nll, "macro_f1": f1}


def ranked_groups(pred: NeuralPredictor, groups: list[dict]) -> list[list[tuple[int, float]]]:
    rows = [Example(g["claim"], 0, str(g["claim_id"]), pair=s) for g in groups for s in g["sentences"]]
    if not rows:
        return []
    probs = pred.probabilities(rows)[:, 1]
    out, cursor = [], 0
    for g in groups:
        scores = probs[cursor:cursor + len(g["sentences"])]
        cursor += len(g["sentences"])
        out.append(sorted(((i, float(p)) for i, p in enumerate(scores)), key=lambda t: (-t[1], t[0])))
    return out


def recall_at_k(groups: list[dict], ranked: list[list[tuple[int, float]]], k: int = 3) -> dict:
    """Rationale sets fully inside the top-k sentences (SciFact's rationale rule); unlabeled sentences are inert."""
    covered = total = gold_hits = gold_total = 0
    for g, order in zip(groups, ranked, strict=True):
        top = {i for i, _ in order[:k]}
        for rationale in g["rationales"]:
            total += 1
            covered += set(rationale) <= top
        gold = {i for r in g["rationales"] for i in r}
        gold_total += len(gold)
        gold_hits += len(gold & top)
    return {"rationale_recall_at_k": covered / total if total else 0.0,
            "sentence_recall_at_k": gold_hits / gold_total if gold_total else 0.0, "k": k, "rationale_sets": total}


def _atomic_save(state, path: Path) -> str:
    with NamedTemporaryFile(dir=path.parent, prefix=".weights-", delete=False) as handle:
        temporary = Path(handle.name)
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    value = sha256(temporary)
    temporary.replace(path)
    return value


def overfit_summary(history: list[dict], selected_epoch: int) -> dict:
    nll = [h["validation_nll"] for h in history]
    min_epoch = int(np.argmin(nll)) + 1
    onset = None
    for i in range(2, len(history)):
        rising = nll[i] > min(nll[:i]) and nll[i - 1] > min(nll[:i - 1])
        if rising and history[i]["train_probe_nll"] < history[i - 2]["train_probe_nll"]:
            onset = i  # epoch number of the first of two consecutive epochs above the running NLL minimum
            break
    chosen = history[selected_epoch - 1]
    return {"selected_epoch": selected_epoch, "min_validation_nll_epoch": min_epoch,
            "validation_nll_at_selected_minus_min": round(chosen["validation_nll"] - min(nll), 5),
            "train_minus_validation_macro_f1_at_selected": round(chosen["train_minus_validation_macro_f1"], 5),
            "validation_minus_train_nll_at_selected": round(chosen["validation_minus_train_nll"], 5),
            "overfitting_onset_epoch": onset,
            "flag_selected_after_nll_minimum": selected_epoch > min_epoch}


def _epoch(model, collator, rows, h, optimizer, schedule, weights, device, seed, epoch, use_bf16) -> dict:
    epoch_seed = derived_seed(seed, "epoch", epoch)
    seed_all(epoch_seed)
    order = list(range(len(rows)))
    random.Random(epoch_seed).shuffle(order)
    model.train()
    group = h["batch"] * h["accumulate"]
    total_loss = total_weight = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for start in range(0, len(order), group):
        chunk = [rows[i] for i in order[start:start + group]]
        w_all = [r.weight * weights[r.label] for r in chunk]
        w_sum = sum(w_all)
        optimizer.zero_grad(set_to_none=True)
        for i in range(0, len(chunk), h["batch"]):
            x, y = collator(chunk[i:i + h["batch"]])
            x = {k: v.to(device) for k, v in x.items()}
            w = torch.tensor(w_all[i:i + h["batch"]], device=device, dtype=torch.float32)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                logits = forward(model, x)
            loss = (F.cross_entropy(logits.float(), y.to(device), reduction="none") * w).sum()
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}.")
            total_loss += value
            (loss / w_sum).backward()
        total_weight += w_sum
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), h["clip_norm"], error_if_nonfinite=True)
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient norm.")
        optimizer.step()
        schedule.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return {"weighted_training_loss": total_loss / total_weight, "training_seconds": seconds,
            "examples_per_second": len(rows) / max(seconds, 1e-9),
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}


def component_signature(job: str, options: dict, seed: int, precision: str, data_identity: str,
                        max_epochs: int | None = None) -> str:
    """Identity of one trained component: job, hyperparameters, options, seed, precision and exact data."""
    h = hyper()
    if max_epochs is not None:
        h["max_epochs"] = max_epochs
    return digest({"job": job, "hyperparameters": h, "options": options, "seed": seed, "precision": precision,
                   "data": data_identity})


def fit(job: str, sets: dict, options: dict, folder: Path, seed: int, device: torch.device, precision: str,
        sampler=None, max_epochs: int | None = None, data_identity: str = "") -> dict:
    """Train one component, or return its report if it already completed. Resumes an interrupted run."""
    h = hyper()
    if max_epochs is not None:
        h["max_epochs"] = max_epochs
    report_path = folder / "report.json"
    classes = len(TASK_LABELS[job])
    selection = options["selection"]
    signature = component_signature(job, options, seed, precision, data_identity, max_epochs)
    if report_path.exists():
        report = read_json(report_path)
        if report["signature"] != signature:
            raise ValueError(f"{folder}: completed report has a different configuration; refusing to mix runs.")
        return report
    weighting = class_weights(sets["train"], classes, options.get("loss", "sqrt_balanced"))
    cp = Checkpoints(folder / "checkpoints", signature)
    saved = cp.load("last")
    history = saved["history"] if saved else []
    monitor = Monitor(**saved["monitor"]) if saved else Monitor(
        "min" if selection == "nll" else "max", h["patience"], h["min_delta"])
    start_epoch = saved["epoch"] + 1 if saved else 0
    seed_all(seed)
    model, collator = model_for(job, h)
    model.to(device)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": [p for n, p in named if p.ndim > 1 and not n.endswith("bias")], "weight_decay": h["weight_decay"]},
         {"params": [p for n, p in named if p.ndim <= 1 or n.endswith("bias")], "weight_decay": 0.0}],
        lr=h["learning_rate"])
    updates = math.ceil(len(sets["train"]) / (h["batch"] * h["accumulate"]))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_factor(
        step, round(updates * h["warmup_epochs"]), updates * h["cosine_epochs"], h["lr_floor"]))
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["scheduler"])
        LOGGER.info("%s: resuming after completed epoch %d", folder, start_epoch)
        del saved
    use_bf16 = precision == "bf16"
    run_started = time.perf_counter()
    stop = "early_stopping" if monitor.stopped else "epoch_ceiling"
    for epoch in range(start_epoch, h["max_epochs"]):
        if monitor.stopped:
            break
        started = time.perf_counter()
        row = {"epoch": epoch + 1, **_epoch(model, collator, sets["train"], h, optimizer, schedule,
                                             weighting["loss_weights"], device, seed, epoch, use_bf16)}
        pred = predictor(model, collator, device)
        train_probe, validation = diagnose(pred, sets["train_probe"], classes), diagnose(pred, sets["validation"], classes)
        row |= {"train_probe_nll": train_probe["nll"], "train_probe_macro_f1": train_probe["macro_f1"],
                "validation_nll": validation["nll"], "validation_macro_f1": validation["macro_f1"],
                "train_minus_validation_macro_f1": train_probe["macro_f1"] - validation["macro_f1"],
                "validation_minus_train_nll": validation["nll"] - train_probe["nll"],
                "lr": schedule.get_last_lr()[0]}
        if job == "ranker":
            row["validation_recall_at_3"] = recall_at_k(sets["validation_groups"], ranked_groups(
                pred, sets["validation_groups"]))["rationale_recall_at_k"]
            row["train_probe_recall_at_3"] = recall_at_k(sets["train_probe_groups"], ranked_groups(
                pred, sets["train_probe_groups"]))["rationale_recall_at_k"]
        model.train()
        score = {"macro_f1": row["validation_macro_f1"], "nll": row["validation_nll"],
                 "recall_at_3": row.get("validation_recall_at_3")}[selection]
        best = monitor.observe(score, epoch + 1)
        row |= {"selection_value": score, "is_best": best, "stale": monitor.stale,
                "epoch_seconds": time.perf_counter() - started, "gpu": sampler.window() if sampler else {}}
        history.append(row)
        cp.save({"epoch": epoch, "history": history, "monitor": asdict(monitor), "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict()}, best=best)
        LOGGER.info("%s %s epoch %d | loss %.4f | val NLL %.4f F1 %.4f%s | probe F1 %.4f | sel %.4f%s | %.0f ex/s | "
                    "peak %.2f GiB", folder.parent.name + "/" + folder.parent.parent.name, job, epoch + 1,
                    row["weighted_training_loss"], row["validation_nll"], row["validation_macro_f1"],
                    f" R@3 {row['validation_recall_at_3']:.4f}" if job == "ranker" else "",
                    row["train_probe_macro_f1"], score, " *best*" if best else f" (stale {monitor.stale})",
                    row["examples_per_second"], (row["peak_reserved_gpu_bytes"] or 0) / 2**30)
        if monitor.stopped:
            stop = "early_stopping"
            break
    best_state = cp.load("best")
    if best_state is None:
        raise ValueError(f"{folder}: no validation checkpoint was produced.")
    model.load_state_dict(best_state["model"])
    weights_sha = _atomic_save(model.state_dict(), folder / "best_weights.pt")
    del best_state
    report = {"job": job, "signature": signature, "status": stop, "selection_metric": selection,
              "selected_epoch": monitor.best_epoch, "selected_value": monitor.best, "epochs_run": len(history),
              "max_epochs": h["max_epochs"], "patience": h["patience"], "min_delta": h["min_delta"],
              "precision": precision, "hyperparameters": h, "options": options, "class_weighting": weighting,
              "training_examples": len(sets["train"]), "validation_examples": len(sets["validation"]),
              "train_probe_examples": len(sets["train_probe"]), "diagnostics": overfit_summary(history, monitor.best_epoch),
              "history": history, "best_weights": {"file": "best_weights.pt", "sha256": weights_sha},
              "wall_seconds_this_session": round(time.perf_counter() - run_started, 1), "seed": seed,
              "data_identity": data_identity}
    write_json(report_path, report)
    shutil.rmtree(folder / "checkpoints", ignore_errors=True)
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def load(job: str, folder: Path, device: torch.device) -> NeuralPredictor:
    report = read_json(folder / "report.json")
    path = folder / report["best_weights"]["file"]
    if sha256(path) != report["best_weights"]["sha256"]:
        raise ValueError(f"{path} failed SHA-256 verification.")
    model, collator = model_for(job, report["hyperparameters"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return predictor(model, collator, device)
