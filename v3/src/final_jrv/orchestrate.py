"""FINAL_JRV stages: validate, prepare, smoke, screen, cv, freeze, evaluate (reserve, once), collect.

Gate and fallback logic is fixed in configs/final_jrv.yaml and here, before any FINAL_JRV result exists.
"""

import argparse
import json
import platform
import shutil
import statistics
import sys
import time
from datetime import UTC, datetime

import numpy as np

from final_jrv import budget
from final_jrv.config import RESULTS, ROOT, RUNS, V3, load, read_json, scibert_path, sha256_file, write_json

SEED_DEFAULT = None
RUN_LOG = RESULTS / "RUN_LOG.md"


def log(message: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    line = f"- {stamp} (elapsed {budget.elapsed_minutes():.1f} min): {message}"
    print(line, flush=True)
    with RUN_LOG.open("a", encoding="utf-8") as handle:
        if handle.tell() == 0:
            handle.write("# FINAL_JRV run log\n\nEvery run, skip, failure and gate decision is appended here.\n\n")
        handle.write(line + "\n")


def device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fold(f: int):
    from papersentry_v3.data import fold_data

    return fold_data(f, load()["protocol"])


def documents():
    from papersentry_v3.access import shared_corpus

    return shared_corpus()


def retriever():
    from papersentry_v3 import retrieval

    return retrieval.hybrid(device().type)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(scibert_path()), local_files_only=True)


def pools() -> dict:
    return {int(k): v for k, v in read_json(RUNS / "pools.json").items()}


def prepared() -> dict:
    return read_json(RUNS / "prepare.json")


def context():
    from final_jrv.train import Context

    groups = read_json(V3 / "protocol" / "groups.json")
    assignment = {int(k): v for k, v in groups[load()["protocol"]]["assignment"].items()}
    return Context(documents(), pools(), assignment, tokenizer(), prepared()["max_len"])


# ------------------------------------------------------------------------------------------------ validate
def stage_validate() -> dict:
    import torch
    from papersentry_v3 import gates, protocol, seal
    from papersentry_v3.access import RESERVE

    cfg = load()
    out = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    problems = []
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out |= {"gpu": torch.cuda.get_device_name(0), "gpu_free_gib": free / 2 ** 30, "gpu_total_gib": total / 2 ** 30,
                "bf16": torch.cuda.is_bf16_supported()}
    else:
        problems.append("CUDA not available")
    assets = json.loads((ROOT / "models" / "assets.json").read_text(encoding="utf-8"))["scientific"]
    for name, want in assets["files"].items():
        path = scibert_path() / name
        if not path.exists() or sha256_file(path) != want:
            problems.append(f"SciBERT asset {name} missing or hash mismatch")
    out["scibert_path"] = str(scibert_path().relative_to(ROOT))
    conditions = gates.conditions()
    core = {c: conditions[c] for c in gates.CORE}
    out["core_gates"] = core
    problems += [f"gate {c} unmet" for c, ok in core.items() if not ok]
    try:
        out["folds_verified"] = sorted(protocol.verify_folds())
    except Exception as exc:  # noqa: BLE001
        problems.append(f"fold verification failed: {exc}")
    out["reserve_sealed"] = bool(seal.registry().get(RESERVE))
    out["reserve_ids"] = len(seal.sealed_ids(RESERVE))
    marker = V3 / "protocol" / "access" / f"{RESERVE}.json"
    out["reserve_access_marker_exists"] = marker.exists()
    if not out["reserve_sealed"]:
        problems.append("internal reserve not sealed")
    free_disk = shutil.disk_usage(ROOT).free / 2 ** 30
    out["disk_free_gib"] = free_disk
    if free_disk < 10:
        problems.append("less than 10 GiB free disk")
    out["budget"] = {"elapsed_min": budget.elapsed_minutes(), "remaining_min": budget.remaining_minutes()}
    out["protocol"] = cfg["protocol"]
    out["problems"] = problems
    write_json(RESULTS / "validate.json", out)
    for p in problems:
        log(f"VALIDATE FAILED: {p}")
    if problems:
        sys.exit(2)
    log("validate passed")
    return out


# ------------------------------------------------------------------------------------------------ prepare
def stage_prepare() -> dict:
    from papersentry_v3.access import training_pool

    from final_jrv.data import Encoder

    if (RUNS / "prepare.json").exists():
        log("prepare: already done (kept)")
        return prepared()
    cfg = load()
    rows = training_pool()
    docs = documents()
    ret = retriever()
    t0 = time.time()
    pool = {r["id"]: [h.doc_id for h in ret.search(r["claim"], cfg["retrieval"]["pool_depth"])] for r in rows}
    write_json(RUNS / "pools.json", {str(k): v for k, v in pool.items()})
    tok = tokenizer()
    enc = Encoder(tok, 10 ** 6, cfg["input"]["claim_max_tokens"], cfg["input"]["title_max_tokens"])
    lengths, rationale_end = [], []
    for r in rows:
        candidates = set(pool[r["id"]][:max(cfg["retrieval"]["k_grid"])]) | {int(d) for d in r["evidence"]} | set(
            r["cited_doc_ids"])
        for d in sorted(candidates):
            e = enc.encode(r["claim"], docs[d]["title"], docs[d]["abstract"])
            lengths.append(len(e.input_ids))
            for rs in r["evidence"].get(str(d), []):
                for i in rs["sentences"]:
                    rationale_end.append(e.sep_index[i] + 1)
    q = {f"p{p}": float(np.percentile(lengths, p)) for p in (50, 90, 95, 99)}
    p95 = q["p95"]
    max_len = int(min(cfg["input"]["max_len_cap"], 32 * int(np.ceil(p95 / 32))))
    stats = {"pairs": len(lengths), **q, "max": int(max(lengths)), "max_len": max_len,
             "rationale_sentences": len(rationale_end),
             "rationale_truncated_at_384": float(np.mean(np.array(rationale_end) > 384)),
             "rationale_truncated_at_512": float(np.mean(np.array(rationale_end) > 512)),
             f"rationale_truncated_at_{max_len}": float(np.mean(np.array(rationale_end) > max_len)),
             "share_pairs_over_max_len": float(np.mean(np.array(lengths) > max_len)),
             "retrieval_seconds": time.time() - t0, "pool_claims": len(pool)}
    write_json(RUNS / "prepare.json", stats)
    write_json(RESULTS / "data_stats.json", stats)
    log(f"prepare: pools for {len(pool)} pool claims; token P95 {p95:.0f} -> max_len {max_len}")
    return stats


# ------------------------------------------------------------------------------------------------ helpers
def projected_minutes(pairs_per_epoch: int) -> float:
    smoke = read_json(RESULTS / "smoke.json") if (RESULTS / "smoke.json").exists() else {}
    sps = smoke.get("samples_per_s", 25.0)
    val = smoke.get("inner_val_seconds_full_estimate", 30.0)
    epochs = e1_median_epochs() + 3
    return budget.projected_job_minutes(pairs_per_epoch, sps, val, epochs)


def e1_median_epochs() -> float:
    epochs = []
    for path in (V3 / "runs" / "E1").glob("fold-*/seed-*/verifier/report.json"):
        rep = read_json(path)
        n = rep.get("epochs_run") or len(rep.get("history", []))
        if n:
            epochs.append(n)
    return float(statistics.median(epochs)) if epochs else 10.0


def estimate_pairs(fd, ctx, candidate) -> int:
    from final_jrv.data import fixed_pairs

    return len(fixed_pairs(fd.fit)) + candidate["n_neg"] * len(fd.fit)


def unit_dir(name: str, f: int, seed: int):
    return RUNS / name / f"fold-{f}" / f"seed-{seed}"


def outer_eval(ctx, model_dir, has_rat, rows, dev) -> tuple[dict, dict, dict]:
    from final_jrv.evaluate import full_metrics
    from final_jrv.train import _save_scores, infer, load_model

    cfg = load()
    model = load_model(model_dir, dev, has_rat)
    keys = ctx.eval_keys(rows, max(cfg["retrieval"]["k_grid"]))
    use_bf16 = dev.type == "cuda"
    scores = infer(model, ctx.encoded, keys, dev, ctx.tokenizer.pad_token_id, use_bf16)
    _save_scores(model_dir / "outer_scores.json", scores)
    calib = read_json(model_dir / "calib.json")
    metrics, per_claim, predicted = full_metrics(rows, ctx.pools, scores, calib)
    write_predictions(model_dir / "predictions_outer.jsonl", predicted, scores, calib)
    del model
    return metrics, per_claim, scores


def write_predictions(path, predicted, scores, calib) -> None:
    from final_jrv.decide import softmax_t

    with path.open("w", encoding="utf-8") as handle:
        for c, docs in predicted.items():
            for d, p in docs.items():
                probs = softmax_t(scores[(c, d)][0], calib["temperature"])
                handle.write(json.dumps({"claim_id": c, "doc_id": d, "label": p["label"], "sentences": p["sentences"],
                                         "probs_nei_sup_con": [round(float(x), 6) for x in probs]}) + "\n")


def e1_unit(ctx, f: int, seed: int, fd, dev) -> dict:
    """E1 frozen and E1+Tier-2 on this fold (inner-tuned), cached in runs/FINAL_JRV/E1_ref."""
    from final_jrv.baseline_e1 import as_joint_scores, check_reproduction, e1_frozen_predictions, e1_scores
    from final_jrv.evaluate import full_metrics, per_claim_counts, score
    from final_jrv.train import calibrate_and_tune

    folder = unit_dir("E1_ref", f, seed)
    done = folder / "summary.json"
    if done.exists():
        return read_json(done)
    folder.mkdir(parents=True, exist_ok=True)
    depth = max(load()["retrieval"]["k_grid"])
    inner = e1_scores(f, seed, fd.inner, ctx.pools, ctx.documents, dev, depth)
    held = e1_scores(f, seed, fd.held, ctx.pools, ctx.documents, dev, depth)
    repro = check_reproduction(f, seed, fd.held, ctx.pools, held)
    calib = calibrate_and_tune(fd.inner, ctx.pools, as_joint_scores(inner), True)
    write_json(folder / "calib.json", calib)
    frozen_inner = score(fd.inner, e1_frozen_predictions(fd.inner, ctx.pools, inner))["abstract_label_only"]
    frozen_pred = e1_frozen_predictions(fd.held, ctx.pools, held)
    write_json(folder / "predictions_e1_frozen_outer.json",
               {str(c): {str(d): p for d, p in docs.items()} for c, docs in frozen_pred.items()})
    frozen_outer = score(fd.held, frozen_pred)
    t2_metrics, t2_per_claim, _ = full_metrics(fd.held, ctx.pools, as_joint_scores(held), calib)
    frozen_full, _, _ = full_metrics(fd.held, ctx.pools, as_joint_scores(held),
                                     {"temperature": 1.0, "k": 3, "tau_label": 0.34, "tau_rat": 0.0})
    summary = {"fold": f, "seed": seed, "reproduction": repro,
               "e1_frozen_inner_f1": frozen_inner["f1"], "e1_tier2_inner_f1": calib["inner_f1"],
               "e1_tier2_calib": {k: calib[k] for k in ("temperature", "k", "tau_label", "tau_rat")},
               "e1_frozen_outer": {m: frozen_outer[m] for m in ("abstract_label_only", "abstract_label_rationale",
                                                                "sentence_selection", "sentence_selection_label")},
               "e1_frozen_outer_pairs_approx": frozen_full["pairs"],
               "e1_tier2_outer": t2_metrics,
               "per_claim_e1_frozen": per_claim_counts(fd.held, frozen_pred), "per_claim_e1_tier2": t2_per_claim}
    write_json(done, summary)
    log(f"E1 reference fold {f}: reproduction exact={repro['exact']}; frozen inner F1 {frozen_inner['f1']:.4f}, "
        f"tier-2 inner F1 {calib['inner_f1']:.4f}; outer frozen {frozen_outer['abstract_label_only']['f1']:.4f}, "
        f"tier-2 {t2_metrics['abstract_label_only']['f1']:.4f}")
    return summary


# ------------------------------------------------------------------------------------------------ smoke
def stage_smoke() -> dict:
    from final_jrv.train import run_job

    cfg = load()
    seed = cfg["seed"]
    ctx = context()
    fd = fold(0)
    dev = device()
    folder = RUNS / "smoke" / f"run-{int(time.time())}"
    fit = fd.fit[:40]
    inner = fd.inner[:20]
    t0 = time.time()
    rep = run_job(ctx, "smoke", cfg["candidates"]["C1"], seed, folder, fit, inner, dev, fixed_epochs=1)
    hist = rep["history"][0]
    full_inner = len(fd.inner)
    out = {"pairs_trained": rep["data_stats"]["pairs_per_epoch"], "samples_per_s": hist["samples_per_s"],
           "peak_gpu_gib": hist["peak_gpu_gib"], "inner_val_seconds_20_claims": hist["val_seconds"],
           "inner_val_seconds_full_estimate": hist["val_seconds"] * full_inner / len(inner),
           "wall_seconds": time.time() - t0, "max_len": ctx.encoder.max_len, "micro_batch": rep["micro_batch"],
           "default_inner_f1_after_1_epoch_20_claims": hist["f1"], "note": "smoke only, not a result"}
    write_json(RESULTS / "smoke.json", out)
    log(f"smoke: {out['samples_per_s']:.1f} ex/s, peak {out['peak_gpu_gib']:.2f} GiB, wall {out['wall_seconds']:.0f}s")
    return out


# ------------------------------------------------------------------------------------------------ screen
def stage_screen() -> dict:
    from final_jrv.train import run_job

    cfg = load()
    seed = cfg["seed"]
    ctx = context()
    fd = fold(0)
    dev = device()
    results = {}
    for name in cfg["screen_order"]:
        cand = cfg["candidates"][name]
        folder = unit_dir(name, 0, seed)
        if not (folder / "report.json").exists():
            proj = projected_minutes(estimate_pairs(fd, ctx, cand))
            if not budget.can_afford(proj):
                log(f"screen: skipped {name} (projected {proj:.0f} min does not fit the budget)")
                continue
            log(f"screen: training {name} fold 0 (projected {proj:.0f} min)")
        rep = run_job(ctx, name, cand, seed, folder, fd.fit, fd.inner, dev)
        if rep.get("incomplete"):
            log(f"screen: {name} stopped by STOP file; rerun with -Resume")
            sys.exit(3)
        results[name] = rep["calib"] | {"best_epoch": rep["best_epoch"], "epochs_run": rep["epochs_run"],
                                        "status": rep["status"], "peak_gpu_gib": rep["peak_gpu_gib"]}
        log(f"screen: {name} tuned inner F1 {rep['calib']['inner_f1']:.4f} (best epoch {rep['best_epoch']}, "
            f"{rep['status']})")
    e1 = e1_unit(ctx, 0, seed, fd, dev)
    if not results:
        selected = None
    elif "C1" in results and "C2" in results:
        diff = results["C2"]["inner_f1"] - results["C1"]["inner_f1"]
        selected = "C2" if diff >= 0.005 else "C1"
    else:
        selected = next(iter(results))
    g1 = bool(selected) and results[selected]["inner_f1"] > e1["e1_tier2_inner_f1"]
    out = {"candidates": results, "selected": selected, "e1_tier2_inner_f1": e1["e1_tier2_inner_f1"],
           "e1_frozen_inner_f1": e1["e1_frozen_inner_f1"], "G1_pass": g1, "fold": 0, "seed": seed,
           "rule": "selected tuned inner F1 > E1 tuned (Tier-2) inner F1 on fold 0; C1 vs C2 tie (<0.005) -> C1"}
    write_json(RESULTS / "screening.json", out)
    log(f"G1 {'PASS' if g1 else 'FAIL'}: selected {selected} vs E1+Tier-2 inner F1 {e1['e1_tier2_inner_f1']:.4f}")
    return out


# ------------------------------------------------------------------------------------------------ cv
def stage_cv() -> dict:
    from final_jrv.evaluate import group_bootstrap
    from final_jrv.train import run_job

    cfg = load()
    seed = cfg["seed"]
    screening = read_json(RESULTS / "screening.json")
    ctx = context()
    dev = device()
    selected = screening["selected"] if screening["G1_pass"] else None
    units, e1_units = {}, {}
    for f in range(5):
        fd = fold(f)
        e1_units[f] = e1_unit(ctx, f, seed, fd, dev)
        if selected is None:
            continue
        cand = cfg["candidates"][selected]
        folder = unit_dir(selected, f, seed)
        if not (folder / "report.json").exists():
            proj = projected_minutes(estimate_pairs(fd, ctx, cand))
            if not budget.can_afford(proj):
                log(f"cv: skipped {selected} fold {f} (projected {proj:.0f} min does not fit the budget)")
                continue
            log(f"cv: training {selected} fold {f} (projected {proj:.0f} min)")
        rep = run_job(ctx, selected, cand, seed, folder, fd.fit, fd.inner, dev)
        if rep.get("incomplete"):
            log(f"cv: {selected} fold {f} stopped by STOP file; rerun with -Resume")
            sys.exit(3)
        if not (folder / "metrics_outer.json").exists():
            metrics, per_claim, _ = outer_eval(ctx, folder, cand["rationale_lambda"] > 0, fd.held, dev)
            write_json(folder / "metrics_outer.json", metrics | {"per_claim": per_claim})
            write_json(folder / "metrics_inner.json", read_json(folder / "calib.json") | {"grid": None})
        units[f] = read_json(folder / "metrics_outer.json") | {"report": read_json(folder / "report.json")}
        log(f"cv: {selected} fold {f} outer F1 {units[f]['abstract_label_only']['f1']:.4f}")
    done = sorted(units)
    out = {"selected": selected, "seed": seed, "folds_completed": done, "e1_reproduction_exact":
           {f: e1_units[f]["reproduction"]["exact"] for f in e1_units}}

    def pool(per_claims):
        merged = {}
        for pc in per_claims:
            merged.update(pc)
        return merged

    groups = read_json(V3 / "protocol" / "groups.json")
    assignment = {int(k): v for k, v in groups[cfg["protocol"]]["assignment"].items()}
    bs = cfg["bootstrap"]
    all_folds = list(range(5))
    e1_pc = pool([e1_units[f]["per_claim_e1_frozen"] for f in all_folds])
    t2_pc = pool([e1_units[f]["per_claim_e1_tier2"] for f in all_folds])
    out["all_folds"] = {"e1_frozen": group_bootstrap(e1_pc, assignment, resamples=bs["resamples"], seed=bs["seed"]),
                        "e1_tier2": group_bootstrap(t2_pc, assignment, resamples=bs["resamples"], seed=bs["seed"]),
                        "delta_tier2_minus_e1": group_bootstrap(t2_pc, assignment, resamples=bs["resamples"],
                                                                seed=bs["seed"], other=e1_pc)}
    tier2_beats_e1 = out["all_folds"]["e1_tier2"]["point"] > out["all_folds"]["e1_frozen"]["point"]
    out["tier3_rule_tier2_beats_e1"] = tier2_beats_e1
    out["per_fold"] = {f: {"e1_frozen_f1": e1_units[f]["e1_frozen_outer"]["abstract_label_only"]["f1"],
                           "e1_tier2_f1": e1_units[f]["e1_tier2_outer"]["abstract_label_only"]["f1"],
                           "jrv_f1": units[f]["abstract_label_only"]["f1"] if f in units else None}
                       for f in all_folds}
    if selected and len(done) >= cfg["gates"]["g2_min_folds"]:
        jrv_pc = pool([units[f]["per_claim"] for f in done])
        e1_d = pool([e1_units[f]["per_claim_e1_frozen"] for f in done])
        t2_d = pool([e1_units[f]["per_claim_e1_tier2"] for f in done])
        kw = {"resamples": bs["resamples"], "seed": bs["seed"]}
        comp = {"jrv": group_bootstrap(jrv_pc, assignment, **kw), "e1_frozen": group_bootstrap(e1_d, assignment, **kw),
                "e1_tier2": group_bootstrap(t2_d, assignment, **kw),
                "delta_vs_e1": group_bootstrap(jrv_pc, assignment, other=e1_d, **kw),
                "delta_vs_e1_tier2": group_bootstrap(jrv_pc, assignment, other=t2_d, **kw)}
        means = {"jrv": float(np.mean([units[f]["abstract_label_only"]["f1"] for f in done])),
                 "e1_frozen": float(np.mean([e1_units[f]["e1_frozen_outer"]["abstract_label_only"]["f1"] for f in done])),
                 "e1_tier2": float(np.mean([e1_units[f]["e1_tier2_outer"]["abstract_label_only"]["f1"] for f in done]))}
        g2 = (means["jrv"] > means["e1_frozen"] and means["jrv"] > means["e1_tier2"]
              and comp["delta_vs_e1_tier2"]["ci95"][0] > 0)
        out |= {"completed_fold_comparison": comp, "mean_outer_f1": means, "G2_pass": g2,
                "G2_partial": len(done) < 5}
        log(f"G2 {'PASS' if g2 else 'FAIL'}{' (PARTIAL CV)' if len(done) < 5 else ''}: mean outer F1 JRV "
            f"{means['jrv']:.4f} vs E1 {means['e1_frozen']:.4f} vs E1+Tier-2 {means['e1_tier2']:.4f}; "
            f"delta vs Tier-2 CI {comp['delta_vs_e1_tier2']['ci95']}")
    else:
        out |= {"G2_pass": False, "G2_partial": True,
                "G2_note": "not evaluable: G1 failed or fewer than g2_min_folds completed folds"}
        log("G2 not evaluable (G1 failed or too few completed folds)")
    write_json(RESULTS / "cv.json", out)
    # optional ablation C0 on fold 0 (never eligible as final)
    for name in cfg["ablation_after_cv"]:
        folder = unit_dir(name, 0, seed)
        fd = fold(0)
        cand = cfg["candidates"][name]
        if not (folder / "report.json").exists():
            proj = projected_minutes(estimate_pairs(fd, ctx, cand))
            if not budget.can_afford(proj + 30):
                log(f"ablation {name}: skipped (projected {proj:.0f} min; keeping budget for freeze/reserve)")
                continue
            log(f"ablation {name}: training fold 0")
        rep = run_job(ctx, name, cand, seed, folder, fd.fit, fd.inner, dev)
        if rep.get("incomplete"):
            continue
        write_json(RESULTS / f"ablation_{name}.json", rep["calib"] | {"best_epoch": rep["best_epoch"],
                                                                      "status": rep["status"]})
        log(f"ablation {name}: tuned inner F1 {rep['calib']['inner_f1']:.4f}")
    return out


# ------------------------------------------------------------------------------------------------ freeze / evaluate
def stage_freeze() -> dict:
    from final_jrv import freeze

    return freeze.freeze(log)


def stage_evaluate() -> dict:
    from final_jrv import reserve_eval

    return reserve_eval.run(log)


def stage_collect() -> dict:
    from final_jrv import collect

    return collect.collect(log)


def stage_notebook() -> dict:
    import subprocess

    nb = ROOT / "notebooks" / "PaperSentry_Final.ipynb"
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "build_notebook.py")], check=True, cwd=ROOT)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=1800", str(nb)], check=True, cwd=ROOT / "notebooks")
    out = check_notebook(nb)
    log(f"notebook: executed; errors {out['errors']}, figures {out['images']}")
    if out["errors"]:
        sys.exit(4)
    return out


def check_notebook(nb) -> dict:
    cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
    errors = sum(o.get("output_type") == "error" for c in cells if c["cell_type"] == "code" for o in c.get("outputs", []))
    images = sum("image/png" in o.get("data", {}) for c in cells if c["cell_type"] == "code" for o in c.get("outputs", []))
    unexecuted = sum(c["cell_type"] == "code" and c.get("execution_count") is None for c in cells)
    out = {"errors": errors, "images": images, "unexecuted_code_cells": unexecuted, "cells": len(cells)}
    write_json(RESULTS / "notebook_check.json", out)
    return out


def stage_report() -> dict:
    import subprocess

    subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "build_report.py")], check=True, cwd=ROOT)
    pages = ROOT / ".tmp" / "report_pages"
    shutil.rmtree(pages, ignore_errors=True)
    pages.mkdir(parents=True)
    tool = shutil.which("pdftoppm")
    if tool:
        subprocess.run([tool, "-r", "60", "-png", str(ROOT / "PaperSentry_Final_Report.pdf"), str(pages / "page")],
                       check=True)
    n = len(list(pages.glob("*.png")))
    log(f"report: PaperSentry_Final_Report.pdf built; {n} page images in .tmp/report_pages for visual review")
    return {"pages": n}


def stage_verify() -> dict:
    import subprocess

    out = {}
    test = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "tests/final_jrv",
                           f"--basetemp={ROOT / '.tmp' / 'pytest' / 'final_jrv'}"], cwd=V3, capture_output=True, text=True)
    out["pytest_tail"] = test.stdout.strip().splitlines()[-1:] if test.stdout else []
    out["pytest_ok"] = test.returncode == 0
    marker = V3 / "protocol" / "access" / "scifact-internal-reserve.json"
    accesses = read_json(marker)["accesses"] if marker.exists() else []
    manifest = RESULTS / "FREEZE_MANIFEST.json"
    out["reserve_accesses"] = len(accesses)
    out["reserve_opened_once_after_freeze"] = bool(
        manifest.exists() and len(accesses) == 1 and accesses[0] > read_json(manifest)["frozen_at_utc"])
    required = ["PaperSentry_Final_Report.pdf", "notebooks/PaperSentry_Final.ipynb", "run_final.ps1",
                "v3/results/FINAL_JRV/final/summary.json", "v3/results/FINAL_JRV/FREEZE_MANIFEST.json",
                "v3/results/FINAL_JRV/reserve/metrics.json", "docs/final/ARCHITECTURE.md", "docs/final/REPO_STATE.md",
                "docs/final/TESTING_REPORT.md", "docs/final/LIMITATIONS.md", "docs/final/SUBMISSION_CHECKLIST.md",
                "docs/final/DATASET_PROVENANCE.md"]
    out["missing_files"] = [r for r in required if not (ROOT / r).exists()]
    nb = ROOT / "notebooks" / "PaperSentry_Final.ipynb"
    out["notebook"] = check_notebook(nb) if nb.exists() else None
    write_json(RESULTS / "verify.json", out)
    log(f"verify: pytest ok={out['pytest_ok']}, reserve accesses={out['reserve_accesses']}, "
        f"opened once after freeze={out['reserve_opened_once_after_freeze']}, missing={out['missing_files']}")
    if not out["pytest_ok"] or out["missing_files"]:
        sys.exit(5)
    return out


STAGES = {"validate": stage_validate, "prepare": stage_prepare, "smoke": stage_smoke, "screen": stage_screen,
          "cv": stage_cv, "freeze": stage_freeze, "evaluate": stage_evaluate, "collect": stage_collect,
          "notebook": stage_notebook, "report": stage_report, "verify": stage_verify}
PIPELINE = ["validate", "prepare", "screen", "cv", "freeze", "evaluate", "collect"]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="final_jrv")
    parser.add_argument("stage", choices=[*STAGES, "train-all"])
    args = parser.parse_args(argv)
    RUNS.mkdir(parents=True, exist_ok=True)
    stages = PIPELINE if args.stage == "train-all" else [args.stage]
    for name in stages:
        budget.status(stage=name, state="starting")
        log(f"stage {name}: start")
        try:
            STAGES[name]()
        except KeyboardInterrupt:
            log(f"stage {name}: interrupted (Ctrl+C); completed epochs are in last.pt; rerun with -Resume")
            sys.exit(130)
        log(f"stage {name}: done")
    budget.status(stage=stages[-1], state="done")


if __name__ == "__main__":
    main()
