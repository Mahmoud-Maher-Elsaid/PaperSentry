"""One FINAL_JRV training job: seeded, resumable (last.pt), early stopping on inner end-to-end F1, budget-aware.

Selection, early stopping, temperature and thresholds use the fold's inner-validation claims only.
"""

import csv
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from final_jrv import budget
from final_jrv.calibrate import calibration_report, fit_temperature, grid_search
from final_jrv.config import digest, load, read_json, sha256_file, write_json
from final_jrv.data import Encoder, Pair, fixed_pairs, gold_index
from final_jrv.evaluate import decisions, pair_diagnostics, predict, score
from final_jrv.losses import class_weights, joint_loss, pos_weight
from final_jrv.model import JointVerifier, collate
from final_jrv.negatives import mined_pools, sample_epoch

INFER_BATCH = 64


class StoppedByBudget(Exception):
    pass


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


RULES = {1: "gold window with rationale", 2: "gold window without rationale", 3: "annotated NEI window",
         4: "mined NEI window"}


def window_items(p: Pair, windows: list, cfg: dict) -> list:
    """Window-level supervision (D-041). Item: (Encoded, label, rationale targets, smoothing, rationale weight,
    label weight, rule).
    1 gold window holding >= 1 rationale sentence -> abstract label, rationale targets from the annotation;
    2 gold window holding none -> NEI, smoothing 0.1, label and rationale weight 0.5 (not judged on its own);
    3 every window of an annotated NEI abstract -> NEI, full weight, no smoothing;
    4 every window of a mined negative -> NEI, smoothing 0.1, rationale weight 0.5."""
    neg = cfg["negatives"]
    eps, rw = neg["label_smoothing"], neg["rationale_weight"]
    rationale = set(p.rationale)
    out = []
    for e in windows:
        window = range(e.offset, e.offset + e.kept)
        targets = [1.0 if i in rationale else 0.0 for i in window]
        if p.kind == "gold":
            if rationale & set(window):
                out.append((e, p.label, targets, 0.0, 1.0, 1.0, 1))
            else:
                out.append((e, 0, targets, eps, 0.5, 0.5, 2))
        elif p.kind == "judged_nei":
            out.append((e, 0, targets, 0.0, 1.0, 1.0, 3))
        else:
            out.append((e, 0, targets, eps, rw, 1.0, 4))
    return out


def make_items(pairs: list[Pair], encoded: dict, cfg: dict) -> list:
    """Negatives are sampled per abstract; every window of a sampled abstract is included."""
    return [item for p in pairs for item in window_items(p, encoded[(p.claim_id, p.doc)], cfg)]


def bucket_batches(items: list, micro: int, rng: random.Random) -> list:
    order = list(range(len(items)))
    rng.shuffle(order)
    size = 50 * micro
    batches = []
    for start in range(0, len(order), size):
        chunk = sorted(order[start:start + size], key=lambda i: len(items[i][0].input_ids))
        batches += [chunk[i:i + micro] for i in range(0, len(chunk), micro)]
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def infer(model, encoded: dict, keys: list, device, pad_id: int, use_bf16: bool) -> dict:
    """keys: (claim, doc) -> list of windows (offset, label_logits np[3], rationale_probs np[window sentences]).
    Models without a rationale head return zeros for rationale_probs (never used: their tau_rat is None)."""
    model.eval()
    flat = [(k, e) for k in keys for e in encoded[k]]
    order = sorted(flat, key=lambda ke: len(ke[1].input_ids))
    windows: dict = {}
    for i in range(0, len(order), INFER_BATCH):
        chunk = order[i:i + INFER_BATCH]
        batch = collate([(e, 0, [], 0.0, 1.0, 1.0, 0) for _, e in chunk], pad_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=device.type == "cuda"):
            label_logits, rat_logits = model(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"],
                                             batch["sep_index"], batch["sep_mask"])
        label_logits = label_logits.float().cpu().numpy()
        rat = torch.sigmoid(rat_logits.float()).cpu().numpy()
        for j, (k, e) in enumerate(chunk):
            probs = rat[j, :e.kept] if model.rationale_head is not None else np.zeros(e.kept)
            windows.setdefault(k, []).append((e.offset, label_logits[j], probs))
    return {k: sorted(windows[k], key=lambda w: w[0]) for k in keys}


class Context:
    """Fold-level data shared by jobs: rows, frozen retrieval pools, documents and the encoder cache."""

    def __init__(self, documents: dict, pools: dict, assignment: dict, tokenizer, max_len: int):
        cfg = load()
        self.documents, self.pools, self.assignment = documents, pools, assignment
        self.tokenizer = tokenizer
        self.encoder = Encoder(tokenizer, max_len, cfg["input"]["claim_max_tokens"], cfg["input"]["title_max_tokens"])
        self.encoded: dict = {}
        self.claims: dict = {}
        self.cache_file = token_cache_file(max_len)
        if self.cache_file.exists():
            import pickle

            self.encoder.cache = pickle.loads(self.cache_file.read_bytes())

    def save_token_cache(self) -> None:
        import pickle

        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_file.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self.encoder.cache))
        os.replace(tmp, self.cache_file)

    def encode(self, claim_id: int, claim: str, doc: int):
        key = (claim_id, doc)
        if key not in self.encoded:
            d = self.documents[doc]
            self.encoded[key] = self.encoder.windows(claim, d["title"], d["abstract"])
        return self.encoded[key]

    def eval_keys(self, rows: list[dict], depth: int) -> list:
        keys = []
        for r in rows:
            self.claims[r["id"]] = r["claim"]
            for d in self.pools[r["id"]][:depth]:
                self.encode(r["id"], r["claim"], d)
                keys.append((r["id"], d))
        return keys


def token_cache_file(max_len: int) -> Path:
    """Pre-tokenized text cache (.cache/e4_tokens), keyed by the tokenizer files, max_len and input config."""
    from final_jrv.config import ROOT, scibert_path

    cfg = load()
    key = digest({"vocab": sha256_file(scibert_path() / "vocab.txt"), "max_len": max_len, "input": cfg["input"]})
    return ROOT / ".cache" / "e4_tokens" / f"{key[:24]}.pkl"


def window_label_arrays(rows, pools, scores, depth: int) -> tuple:
    """Window logits and window labels (D-041 rules, no smoothing) for the top-depth retrieved abstracts."""
    from final_jrv.data import window_label

    logits, labels = [], []
    for r in rows:
        gold = gold_index(r)
        for d in pools[r["id"]][:depth]:
            for offset, z, rat in scores[(r["id"], d)]:
                logits.append(z)
                labels.append(window_label(gold, d, offset, len(rat)))
    return np.array(logits), np.array(labels)


def default_metrics(rows, pools, scores, has_rat: bool, k: int = 3) -> dict:
    made = decisions(rows, pools, scores, 1.0, k, 0.34, 0.5 if has_rat else None)
    predicted = predict(rows, pools, scores, 1.0, k, 0, 0, made=made)
    result = score(rows, predicted)
    diag = pair_diagnostics(rows, pools, scores, predicted, 1.0, k, made=made)
    logits, labels = window_label_arrays(rows, pools, scores, k)
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return {"f1": result["abstract_label_only"]["f1"], "precision": result["abstract_label_only"]["precision"],
            "recall": result["abstract_label_only"]["recall"],
            "rationale_f1": result["sentence_selection"]["f1"] if has_rat else None,
            "val_nll": float(-logp[np.arange(len(labels)), labels].mean()),
            "nei_detection": diag["nei_detection_on_non_evidence"],
            "f1_support": diag["per_class"]["SUPPORT"]["f1"], "f1_contradict": diag["per_class"]["CONTRADICT"]["f1"],
            "f1_nei": diag["per_class"]["NEI"]["f1"], "window_label_conflicts": diag["window_label_conflicts"]}


def calibrate_and_tune(rows, pools, scores, has_rat: bool) -> dict:
    """Inner validation only: T by NLL on window labels; k / tau_label / tau_rat by end-to-end abstract label-only F1
    through aggregate_abstract; abstract-level ECE/Brier before and after temperature at the tuned settings."""
    cfg = load()
    depth = max(cfg["retrieval"]["k_grid"])
    logits, labels = window_label_arrays(rows, pools, scores, depth)
    temperature = fit_temperature(logits, labels)
    window_report = calibration_report(logits, labels, temperature, cfg["calibration"]["ece_bins"])
    tau_rat_grid = cfg["calibration"]["tau_rat"] if has_rat else [None]

    def fn(k, tl, tr):
        return score(rows, predict(rows, pools, scores, temperature, k, tl, tr))

    best, grid = grid_search(fn, cfg["retrieval"]["k_grid"], cfg["calibration"]["tau_label"], tau_rat_grid)
    abstract = {}
    for name, t in (("before", 1.0), ("after", temperature)):
        made = decisions(rows, pools, scores, t, best["k"], best["tau_label"], best["tau_rat"])
        diag = pair_diagnostics(rows, pools, scores, predict(rows, pools, scores, 0, best["k"], 0, 0, made=made),
                                t, best["k"], made=made)
        abstract[name] = {"ece": diag["ece"], "brier": diag["brier"], "reliability": diag["reliability"]}
    return {"temperature": temperature, "k": best["k"], "tau_label": best["tau_label"], "tau_rat": best["tau_rat"],
            "inner_f1": best["f1"], "inner_precision": best["precision"], "inner_recall": best["recall"],
            "calibration": {"window_level": window_report, "abstract_level": abstract,
                            "reliability_after": abstract["after"]["reliability"]},
            "grid": grid, "fitted_on": "inner_validation", "claims": len(rows)}


def run_job(ctx: Context, name: str, candidate: dict, seed: int, folder: Path, fit_rows: list[dict],
            inner_rows: list[dict] | None, device, fixed_epochs: int | None = None,
            samples_per_s_hint: float | None = None) -> dict:
    """Train one job. Returns the job report; best.pt / calib.json / curves.csv are written under `folder`."""
    cfg = load()
    tcfg = cfg["train"]
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "report.json"
    if done.exists():
        return read_json(done)
    has_rat = candidate["rationale_lambda"] > 0
    lam = candidate["rationale_lambda"]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    identity = {"name": name, "candidate": candidate, "seed": seed, "fit": sorted(r["id"] for r in fit_rows),
                "inner": sorted(r["id"] for r in inner_rows) if inner_rows else None, "fixed_epochs": fixed_epochs,
                "config": {k: cfg[k] for k in ("train", "negatives", "input", "retrieval")},
                "max_len": ctx.encoder.max_len, "precision": "bf16" if use_bf16 else "fp16"}
    config_hash = digest(identity)
    write_json(folder / "identity.json", identity | {"config_hash": config_hash})

    # data: fixed pairs (gold + annotated NEI) and mined pools (fit claims only)
    fixed = fixed_pairs(fit_rows)
    pools, mining = mined_pools(fit_rows, ctx.documents, ctx.pools, ctx.assignment, cfg["negatives"]["depth"])
    for r in fit_rows:
        ctx.claims[r["id"]] = r["claim"]
    for p in fixed:
        ctx.encode(p.claim_id, ctx.claims[p.claim_id], p.doc)
    for c, docs in pools.items():
        for d in docs:
            ctx.encode(c, ctx.claims[c], d)
    gold_pairs = [p for p in fixed if p.kind == "gold"]
    total_gold = sum(len(p.rationale) for p in gold_pairs)
    covered = sum(1 for p in gold_pairs for i in p.rationale
                  if any(e.offset <= i < e.offset + e.kept for e in ctx.encoded[(p.claim_id, p.doc)]))
    dropped_gold = total_gold - covered
    n_pos = covered
    n_sent = sum(e.kept for p in gold_pairs for e in ctx.encoded[(p.claim_id, p.doc)])
    multi_window = sum(len(w) > 1 for w in ctx.encoded.values())
    pw = pos_weight(n_pos, n_sent - n_pos, tuple(tcfg["pos_weight_clip"]))
    epoch1 = fixed + sample_epoch(pools, candidate["n_neg"], seed, 1)
    items1 = make_items(epoch1, ctx.encoded, cfg)
    cw = class_weights([it[1] for it in items1], tuple(tcfg["class_weight_clip"]))
    sampled_abstracts = {(p.claim_id, p.doc) for p in epoch1}
    data_stats = {"fixed_pairs": len(fixed), "gold_pairs": len(gold_pairs),
                  "judged_nei_pairs": sum(p.kind == "judged_nei" for p in fixed), "mining": mining,
                  "mined_per_epoch": len(epoch1) - len(fixed), "pairs_per_epoch": len(epoch1),
                  "gold_rationale_sentences": total_gold, "gold_rationale_sentences_dropped_by_truncation": dropped_gold,
                  "encoded_pairs": len(ctx.encoded), "multi_window_pairs": multi_window,
                  "epoch1_abstracts_needing_multiple_windows": sum(len(ctx.encoded[k]) > 1 for k in sampled_abstracts),
                  "epoch1_windows_by_rule": {f"{r} {RULES[r]}": sum(it[6] == r for it in items1) for r in RULES},
                  "epoch1_window_label_counts_NEI_SUP_CON": [sum(it[1] == c for it in items1) for c in range(3)],
                  "zero_gold_rationale_sentences_lost": dropped_gold == 0,
                  "class_weights_NEI_SUP_CON": cw, "rationale_pos_weight": pw,
                  "epoch1_label_counts": [sum(p.label == c for p in epoch1) for c in range(3)]}
    write_json(folder / "data_stats.json", data_stats)
    ctx.save_token_cache()

    inner_keys = ctx.eval_keys(inner_rows, max(cfg["retrieval"]["k_grid"])) if inner_rows else []

    micro, accum = batch_setting()
    attempt_fallback = False
    while True:
        try:
            result = _train(ctx, name, candidate, seed, folder, fixed, pools, inner_rows, inner_keys, device,
                            fixed_epochs, has_rat, lam, cw, pw, micro, accum, use_bf16, config_hash, data_stats)
            break
        except torch.cuda.OutOfMemoryError:
            if attempt_fallback:
                raise
            attempt_fallback = True
            torch.cuda.empty_cache()
            micro, accum = tcfg["fallback_micro_batch"], tcfg["fallback_accumulate"]
            for f in ("last.pt", "best.pt", "curves.csv"):
                (folder / f).unlink(missing_ok=True)
    return result


def _train(ctx, name, candidate, seed, folder, fixed, pools, inner_rows, inner_keys, device, fixed_epochs, has_rat,
           lam, cw, pw, micro, accum, use_bf16, config_hash, data_stats) -> dict:
    cfg = load()
    tcfg = cfg["train"]
    seed_everything(seed)
    model = JointVerifier(__import__("final_jrv.config", fromlist=["scibert_path"]).scibert_path(), tcfg["dropout"],
                          rationale_head=has_rat).to(device)
    head_ids = {id(p) for p in model.head_parameters()}
    enc_decay, enc_no_decay = [], []
    for n, p in model.named_parameters():
        if id(p) in head_ids:
            continue
        (enc_no_decay if ("bias" in n or "LayerNorm" in n) else enc_decay).append(p)
    optimizer = torch.optim.AdamW([
        {"params": enc_decay, "lr": tcfg["lr_encoder"], "weight_decay": tcfg["weight_decay"]},
        {"params": enc_no_decay, "lr": tcfg["lr_encoder"], "weight_decay": 0.0},
        {"params": model.head_parameters(), "lr": tcfg["lr_heads"], "weight_decay": tcfg["weight_decay"]}])
    pairs_per_epoch = len(make_items(fixed + sample_epoch(pools, candidate["n_neg"], seed, 1), ctx.encoded, cfg))
    steps_per_epoch = math.ceil(math.ceil(pairs_per_epoch / micro) / accum)
    horizon = tcfg["schedule_epochs"] * steps_per_epoch
    warmup = max(1, int(tcfg["warmup_fraction"] * horizon))
    floor = tcfg["lr_floor"]

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(floor, 1 - (1 - floor) * min(1.0, (step - warmup) / max(1, horizon - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not use_bf16)
    weights = torch.tensor(cw, device=device)
    state = {"epoch": 0, "step": 0, "best": None, "best_epoch": None, "stale": 0, "history": []}
    last = folder / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["config_hash"] == config_hash and saved["micro"] == micro:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["schedule"])
            scaler.load_state_dict(saved["scaler"])
            set_rng_state(saved["rng"])
            state = saved["state"]
            print(f"[{name}] resumed after epoch {state['epoch']} (step {state['step']})", flush=True)
    max_epochs = fixed_epochs or tcfg["max_epochs"]
    pad = ctx.tokenizer.pad_token_id
    curves = folder / "curves.csv"
    stopped_reason = None
    while state["epoch"] < max_epochs:
        epoch = state["epoch"] + 1
        pairs = fixed + sample_epoch(pools, candidate["n_neg"], seed, epoch)
        items = make_items(pairs, ctx.encoded, cfg)
        batches = bucket_batches(items, micro, random.Random(f"{seed}:batches:{epoch}"))
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0, seen, losses, lab_losses, rat_losses, norms = time.time(), 0, [], [], [], []
        optimizer.zero_grad(set_to_none=True)
        for b, idx in enumerate(batches):
            batch = collate([items[i] for i in idx], pad, device)
            with torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16,
                                enabled=device.type == "cuda"):
                ll, rl = model(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"],
                               batch["sep_index"], batch["sep_mask"])
            loss, l_lab, l_rat = joint_loss(ll, rl, batch, weights, pw, lam)
            scaler.scale(loss / accum).backward()
            losses.append(float(loss.detach()))
            lab_losses.append(float(l_lab))
            rat_losses.append(float(l_rat))
            seen += len(idx)
            if (b + 1) % accum == 0 or b + 1 == len(batches):
                scaler.unscale_(optimizer)
                norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["clip_norm"])))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                schedule.step()
                state["step"] += 1
                if state["step"] % tcfg["check_every_steps"] == 0:
                    budget.status(stage=name, epoch=epoch, step=state["step"], loss=round(np.mean(losses), 4),
                                  best_f1=state["best"])
                    if budget.stop_requested():
                        stopped_reason = "STOP file"
                    elif budget.hard_deadline_reached():
                        stopped_reason = "budget"
                    if stopped_reason:
                        break
        if stopped_reason:
            print(f"[{name}] stopped during epoch {epoch} ({stopped_reason}); last.pt holds epoch {state['epoch']}",
                  flush=True)
            break
        train_seconds = time.time() - t0
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_label_loss": float(np.mean(lab_losses)),
               "train_rationale_loss": float(np.mean(rat_losses)), "grad_norm": float(np.mean(norms)),
               "lr_encoder": optimizer.param_groups[0]["lr"], "samples_per_s": seen / train_seconds,
               "train_seconds": train_seconds,
               "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0.0}
        improved = False
        if inner_rows:
            v0 = time.time()
            scores = infer(model, ctx.encoded, inner_keys, device, pad, use_bf16)
            row |= default_metrics(inner_rows, ctx.pools, scores, has_rat)
            row["val_seconds"] = time.time() - v0
            if state["best"] is None or row["f1"] > state["best"] + tcfg["min_delta"]:
                state["best"], state["best_epoch"], state["stale"], improved = row["f1"], epoch, 0, True
            else:
                state["stale"] += 1
            hist = state["history"] + [row]
            if len(hist) >= 4:
                tl = [h["train_loss"] for h in hist[-4:]]
                vf = [h["f1"] for h in hist[-4:]]
                row["overfit_flag"] = all(a > b for a, b in zip(tl, tl[1:])) and all(a > b for a, b in zip(vf, vf[1:]))
        else:
            improved = True
            state["best_epoch"] = epoch
        state["history"].append(row)
        state["epoch"] = epoch
        if improved:
            atomic_save(model.state_dict(), folder / "best.pt")
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "schedule": schedule.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state(),
                     "state": state, "config_hash": config_hash, "micro": micro}, last)
        new = not curves.exists()
        with curves.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=sorted(row), extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"[{name}] epoch {epoch} | loss {row['train_loss']:.4f} | "
              + (f"val F1 {row['f1']:.4f} NLL {row['val_nll']:.4f} NEI-det {row['nei_detection']:.3f} | "
                 if inner_rows else "")
              + f"{row['samples_per_s']:.1f} ex/s | peak {row['peak_gpu_gib']:.2f} GiB"
              + (" *best*" if improved and inner_rows else ""), flush=True)
        budget.status(stage=name, epoch=epoch, step=state["step"], val_f1=row.get("f1"), best_f1=state["best"])
        if inner_rows and state["stale"] >= tcfg["patience"]:
            break
    if not (folder / "best.pt").exists():
        raise StoppedByBudget(f"{name}: no completed epoch")
    status = "stopped_by_" + stopped_reason.replace(" ", "_") if stopped_reason else (
        "fixed_epochs" if fixed_epochs else "early_stopping" if state["stale"] >= tcfg["patience"] else "max_epochs")
    if stopped_reason == "STOP file":
        return {"status": status, "incomplete": True}
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    model.to(device)
    report = {"name": name, "candidate": candidate, "seed": seed, "status": status, "epochs_run": state["epoch"],
              "best_epoch": state["best_epoch"], "best_default_inner_f1": state["best"], "history": state["history"],
              "micro_batch": micro, "accumulate": accum, "precision": "bf16" if use_bf16 else "fp16",
              "best_sha256": sha256_file(folder / "best.pt"), "config_hash": config_hash, "data_stats": data_stats,
              "peak_gpu_gib": max(h["peak_gpu_gib"] for h in state["history"])}
    if inner_rows:
        scores = infer(model, ctx.encoded, inner_keys, device, pad, use_bf16)
        calib = calibrate_and_tune(inner_rows, ctx.pools, scores, has_rat)
        write_json(folder / "calib.json", calib)
        report["calib"] = {k: calib[k] for k in ("temperature", "k", "tau_label", "tau_rat", "inner_f1",
                                                  "inner_precision", "inner_recall")}
        _save_scores(folder / "inner_scores.json", scores)
    write_json(folder / "report.json", report)
    (folder / "last.pt").unlink(missing_ok=True)   # keep best.pt only (weights are git-ignored)
    return report


def batch_setting() -> tuple[int, int]:
    """Micro-batch decided once by the validate stage's memory probe (runs/FINAL_JRV/batch.json); default 8 x 2."""
    from final_jrv.config import RUNS

    path = RUNS / "batch.json"
    if path.exists():
        b = read_json(path)
        return b["micro_batch"], b["accumulate"]
    tcfg = load()["train"]
    return tcfg["micro_batch"], tcfg["accumulate"]


def _save_scores(path: Path, scores: dict) -> None:
    write_json(path, [[c, d, [[int(o), [float(x) for x in z], [round(float(x), 6) for x in r]] for o, z, r in w]]
                      for (c, d), w in scores.items()])


def load_scores(path: Path) -> dict:
    return {(c, d): [(o, np.array(z), np.array(r)) for o, z, r in w] for c, d, w in read_json(path)}


def load_model(folder: Path, device, has_rat: bool) -> JointVerifier:
    from final_jrv.config import scibert_path

    model = JointVerifier(scibert_path(), load()["train"]["dropout"], rationale_head=has_rat)
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval()


__all__ = ["Context", "run_job", "infer", "load_model", "load_scores", "calibrate_and_tune", "asdict"]
