"""Deterministic-per-epoch AMP training and validation checkpoint selection."""

import logging
import math
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from papersentry.models.neural import ContextBiLSTM, NeuralPredictor, forward
from papersentry.utils.paths import write_json
from papersentry.utils.runtime import seed_all

LOGGER = logging.getLogger(__name__)


def fit(model, collate, train, val, config, checkpoint, device, classes, learning_rate):
    """Resume from the last committed epoch and return the best validation model."""
    if not train or not val:
        raise ValueError("Training and validation examples are required")
    model.to(device)
    batch_size = config["batch"]
    accumulate = config["accumulate"]
    steps = math.ceil(math.ceil(len(train) / batch_size) / accumulate)
    total_steps = steps * config["epochs"]
    warmup = min(max(1, total_steps // 10), max(0, total_steps - 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    use_cuda = device.type == "cuda"
    # Keep packed recurrent kernels in FP32 across cuDNN versions.
    use_amp = use_cuda and not isinstance(model, ContextBiLSTM)
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    start = 0
    best = -1.0
    stale = 0
    history = []
    state = checkpoint.load("last")
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best, stale, history = state["epoch"] + 1, state["best_score"], state["stale"], state["history"]
        del state
        LOGGER.info("Resuming from completed epoch %s", start)
    for epoch in range(start, config["epochs"]):
        if stale >= config["patience"]:
            break
        epoch_seed = config["seed"] + epoch
        seed_all(epoch_seed)
        generator = torch.Generator().manual_seed(epoch_seed)
        loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collate)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        loss_sum = 0.0
        started = time.perf_counter()
        try:
            for step, (inputs, y) in enumerate(loader):
                first = step // accumulate * accumulate * batch_size
                group_count = min(len(train) - first, accumulate * batch_size)
                x = {key: value.to(device) for key, value in inputs.items()}
                y = y.to(device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    loss = F.cross_entropy(forward(model, x), y, reduction="sum")
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in epoch {epoch + 1}, step {step + 1}")
                loss_sum += loss.detach().item()
                scaler.scale(loss / group_count).backward()
                if (step + 1) % accumulate == 0 or step + 1 == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    prior_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prior_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
        except KeyboardInterrupt:
            LOGGER.warning("Interrupted during epoch %s. The previous committed checkpoint is resumable.", epoch + 1)
            raise
        if use_cuda:
            torch.cuda.synchronize(device)
        duration = time.perf_counter() - started
        predictor = NeuralPredictor(model, collate, device, batch_size)
        logits = predictor.logits(val)
        labels = np.array([row.label for row in val], dtype=np.int64)
        validation_loss = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels)).item()
        score = f1_score(labels, logits.argmax(1), labels=list(range(classes)), average="macro", zero_division=0)
        improved = score > best
        best = max(float(score), best)
        stale = 0 if improved else stale + 1
        row = {
            "epoch": epoch + 1, "train_loss": loss_sum / len(train), "validation_loss": validation_loss,
            "validation_macro_f1": float(score), "training_seconds": duration,
            "examples_per_second": len(train) / max(duration, 1e-9), "learning_rate": scheduler.get_last_lr()[0],
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device) if use_cuda else None,
            "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(device) if use_cuda else None,
            "amp": str(amp_dtype) if use_amp else "disabled",
        }
        history.append(row)
        checkpoint.save({
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "history": history,
            "best_score": best, "stale": stale,
        }, best=improved)
        write_json(checkpoint.directory / "history.json", history)
        LOGGER.info("%s epoch %s | loss %.4f | val macro-F1 %.4f | %.1f examples/s",
                    checkpoint.directory.name, epoch + 1, row["train_loss"], score, row["examples_per_second"])
    best_state = checkpoint.load("best")
    if best_state is None:
        raise ValueError("No validation checkpoint was produced")
    model.load_state_dict(best_state["model"])
    return NeuralPredictor(model, collate, device, batch_size), history
