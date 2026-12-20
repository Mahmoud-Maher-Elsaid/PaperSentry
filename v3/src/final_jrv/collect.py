"""Results bundle (D-048): results/FINAL_JRV/final/summary.json and its figures.

summary.json is built only from verified files: phase2/INDEPENDENT_VERIFICATION.json (every headline metric, recomputed
independently and matched against the recorded run outputs), plus run artifacts that carry no recomputed metric
(training curves, screening/ablation records, calibration grids, data statistics, the freeze manifest). It carries a
run_id = SHA-256 prefix of the verification file, which every deliverable embeds. Nothing is typed in by hand.
"""

import csv
import hashlib
import subprocess
from datetime import UTC, datetime

import numpy as np

from final_jrv.config import MINI, RESULTS, ROOT, RUNS, load, read_json, write_json

FINAL = RESULTS / "final"
FIG = FINAL / "figures"
VERIFY = RESULTS / "phase2" / "INDEPENDENT_VERIFICATION.json"
# Reference palette (dataviz skill, validated categorical slots 1-3 in fixed order) and its blue sequential ramp.
COLORS = {"E1": "#257de0", "E1_CAL": "#f47230", "FINAL_JRV": "#00b894"}
SCREEN_COLORS = {"C1": "#00b894", "C2": "#257de0", "C0": "#f47230", "E1_CAL": "#9a9a9a"}
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, MUTED = "#191919", "#666666"
LABELS = ["NEI", "SUPPORT", "CONTRADICT"]


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_id() -> str:
    """Stable id of the verified results: SHA-256 of the verification content without its creation time."""
    import json

    iv = read_json(VERIFY)
    iv.pop("created_utc", None)
    return hashlib.sha256(json.dumps(iv, sort_keys=True).encode()).hexdigest()[:16]


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.dpi": 150, "savefig.bbox": "tight", "svg.fonttype": "none"})


def _save(plt, fig, name, figures, caption):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    figures.append({"file": f"figures/{name}.png", "caption": caption})


def _confusion(plt, matrix, title, name, figures, caption):
    from matplotlib.colors import LinearSegmentedColormap

    m = np.array(matrix, dtype=float)
    norm = m / np.maximum(1, m.sum(1, keepdims=True))
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.grid(False)
    ax.imshow(norm, cmap=LinearSegmentedColormap.from_list("seq", SEQ), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(m[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(3), LABELS, fontsize=7)
    ax.set_yticks(range(3), LABELS, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold (non-evidence = NEI)")
    ax.set_title(title, fontsize=9, color=TEXT)
    _save(plt, fig, name, figures, caption)


def _curves(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _freeze_commit() -> str | None:
    if MINI:
        return None
    try:
        out = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", "log", "--format=%h", "-1", "--",
                              "v3/results/FINAL_JRV/FREEZE_MANIFEST.json"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


def build_summary() -> dict:
    cfg = load()
    seed = cfg["seed"]
    iv = read_json(VERIFY)
    if iv["summary"]["blocking_mismatches"]:
        raise SystemExit("Independent verification has blocking mismatches; summary.json is not written.")
    manifest = read_json(RESULTS / "FREEZE_MANIFEST.json")
    scoring = read_json(RESULTS / "reserve" / "scoring_record.json")
    scr = read_json(RESULTS / "screening.json")
    abl = read_json(RESULTS / "ablation_C0.json") if (RESULTS / "ablation_C0.json").exists() else None
    sel = scr["selected"]
    fa = read_json(RUNS / "FINAL_A" / "report.json") if (RUNS / "FINAL_A" / "report.json").exists() else None
    fa_cal = read_json(RUNS / "FINAL_A" / "calib.json") if (RUNS / "FINAL_A" / "calib.json").exists() else None
    units = {}
    for f in iv["cv"]["folds"]:
        r = read_json(RUNS / sel / f"fold-{f}" / f"seed-{seed}" / "report.json")
        c = read_json(RUNS / sel / f"fold-{f}" / f"seed-{seed}" / "calib.json")
        units[str(f)] = {"status": r["status"], "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
                         "peak_gpu_gib": r.get("peak_gpu_gib"),
                         "calibration": {k: c[k] for k in ("temperature", "k", "tau_label", "tau_rat", "inner_f1")},
                         "abstract_ece_brier_inner": c["calibration"]["abstract_level"]}
    e1cal_calib = {str(f): read_json(RUNS / "E1_CAL" / f"fold-{f}" / f"seed-{seed}" / "calib.json")
                   for f in iv["cv"]["folds"]}
    cv, res = iv["cv"], iv["reserve"]
    s = {
        "run_id": _run_id(),
        "generated_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "sources": {"independent_verification_sha256": _sha(VERIFY),
                    "freeze_manifest_sha256": _sha(RESULTS / "FREEZE_MANIFEST.json"),
                    "reserve_predictions_sha256": read_json(RESULTS / "reserve" / "predictions_record.json")[
                        "predictions_sha256"],
                    "reserve_scored_utc": scoring[-1]["utc"]},
        "project": {"title": "PaperSentry: Retrieval-Aligned Joint Verification of Scientific Claims",
                    "student": "Mahmoud Maher", "registration": "231000814", "course": "Natural Language Processing"},
        "experiment": "FINAL_JRV", "seed": seed, "single_seed": True, "protocol": cfg["protocol"],
        "final_model": {"candidate": manifest["choice"]["candidate"], "tier": manifest["choice"]["tier"],
                        "plan": manifest["choice"]["plan"], "fixed_epochs": manifest["choice"].get("fixed_epochs"),
                        "cv_best_epochs": manifest["choice"].get("cv_best_epochs"), "decision": manifest["decision"],
                        "weights": manifest["files"]["weights"], "calibration_file": manifest["files"]["calib"],
                        "frozen_at_utc": manifest["frozen_at_utc"], "freeze_commit": _freeze_commit(),
                        "calibration_fitted_on": (fa_cal or {}).get("fitted_on"),
                        "plan_a_abstract_ece_brier": (fa_cal or {}).get("calibration", {}).get("abstract_level")},
        "gates": iv["gates"] | {"G1_rule": scr["rule"]},
        "reserve": {"claims": res["claims"], "FINAL_JRV": res["FINAL_JRV"], "FINAL_JRV_ci95": res["FINAL_JRV_ci95"],
                    "FINAL_JRV_pairs": res["FINAL_JRV_pairs"],
                    "comparators": res["comparators_scored_in_the_same_single_pass"],
                    "delta_FINAL_JRV_minus_E1_CAL": res["delta_FINAL_JRV_minus_E1_CAL"],
                    "delta_FINAL_JRV_minus_E1": res["delta_FINAL_JRV_minus_E1"], "retrieval": res["retrieval"],
                    "retrieval_note": res["retrieval_note"],
                    "comparator_note": "E1 and E1_CAL were declared as comparators in the committed freeze manifest "
                                       "and scored in the same single reserve pass from the same hash-recorded "
                                       "predictions file; no reserve prediction was made afterwards."},
        "cv": {"folds": cv["folds"], "mean_outer_f1": cv["mean_outer_f1"], "pooled": cv["pooled"],
               "pooled_totals": cv["pooled_totals"],
               "per_fold_f1": {str(f): {n: v[n]["abstract_label_only"]["f1"] for n in v}
                               for f, v in cv["per_fold"].items()},
               "pairs_FINAL_JRV": cv["pairs_FINAL_JRV"], "pairs_E1_CAL": cv["pairs_E1_CAL"],
               "retrieval": cv["retrieval"]},
        "temperatures": iv["temperatures"],
        "screening": {"fold": scr["fold"], "selected": sel, "candidates": scr["candidates"],
                      "E1_CAL_inner_f1": scr["e1_tier2_inner_f1"], "E1_inner_f1": scr["e1_frozen_inner_f1"],
                      "C0_ablation": abl, "C0_status": "ran (ablation only; not eligible for selection)" if abl
                      else "skipped"},
        "training": {"cv_units": units, "plan_a": {k: fa[k] for k in ("status", "epochs_run", "peak_gpu_gib",
                                                                       "micro_batch", "precision")} if fa else None,
                     "e1_cal_calibration": {f: {k: c[k] for k in ("temperature", "k", "tau_label", "tau_rat")}
                                            for f, c in e1cal_calib.items()}},
        "data_stats_plan_a": fa["data_stats"] if fa else None,
        "context": _context(),
        "verification": {"summary": iv["summary"], "official_scorer": iv["official_scorer"],
                         "decision_rule_reapplied": iv["decision_rule_reapplied_to_saved_scores"],
                         "sources_changed_after_freeze": iv["sources_changed_after_freeze"]},
    }
    t = s["temperatures"]
    s["findings"] = {
        "final_jrv_temperature_at_limit": [k for k, v in t.items() if v["at_limit"] and not k.startswith("E1_CAL")],
        "e1_cal_temperature_at_limit": [k for k, v in t.items() if v["at_limit"] and k.startswith("E1_CAL")],
        "reserve_below_cv_mean": res["FINAL_JRV"]["abstract_label_only"]["f1"] < cv["mean_outer_f1"]["FINAL_JRV"],
        "reserve_final_minus_e1_cal_ci_includes_zero": res["delta_FINAL_JRV_minus_E1_CAL"]["ci95"][0] <= 0
        <= res["delta_FINAL_JRV_minus_E1_CAL"]["ci95"][1],
        "c0_inner_f1_above_selected": bool(abl and abl["inner_f1"] > scr["candidates"][sel]["inner_f1"]),
    }
    s["headline"] = headline(s)
    return s


def _context() -> dict:
    """Earlier-stage figures quoted in the documentation, copied from their result files (with the source named)."""
    from final_jrv.config import V3

    out = {}
    prep = RESULTS / "data_stats.json"
    if prep.exists():
        d = read_json(prep)
        out["tokenisation"] = {"source": "v3/results/FINAL_JRV/data_stats.json",
                               **{k: d[k] for k in ("p50", "p90", "p95", "p99", "max", "rationale_truncated_at_384",
                                                    "rationale_truncated_at_512", "share_pairs_over_max_len")}}
    audit = V3 / "docs" / "E1_results_audit_stats.json"
    if audit.exists():
        a = read_json(audit)
        out["e1_audit"] = {"source": "v3/docs/E1_results_audit_stats.json",
                           "nei_rate_on_retrieved_non_evidence_mean": a["nei_rate"]["retrieved_non_evidence_docs"]["mean"],
                           "oracle_documents_label_only_f1_mean":
                               a["pipeline"]["oracle_documents"]["abstract_label_only"]["f1"]["mean"]}
    std = ROOT / "artifacts" / "metrics" / "standard" / "results.json"
    if std.exists():   # earlier STANDARD stage (different test set and task definitions); copied, never recomputed
        r = read_json(std)
        v, pb = r["scifact"]["verification"], r["scifact"]["paired_bootstrap"]
        keep = ("claim_macro_f1", "claim_accuracy", "coverage", "mean_assessed_documents", "conflicting_signals",
                "n_claims")
        out["standard_agent"] = {
            "source": "artifacts/metrics/standard/results.json (STANDARD stage; SciFact official dev as its test set)",
            "conditions": {k: {m: v[k][m] for m in keep} for k in ("single", "single_budget_matched", "agent",
                                                                   "without_reranking", "classical")},
            "paired": {k: {"point_delta": pb[k]["point_delta"], "ci95": pb[k]["paired_delta_ci95"],
                           "units": pb[k]["units"]}
                       for k in ("agent_minus_single", "agent_minus_single_budget_matched",
                                 "single_budget_matched_minus_single")}}
        pm = r["pubmed"]["models"]
        out["standard_pubmed"] = {
            "source": "artifacts/metrics/standard/results.json (PubMed 200k RCT sentence-role classification)",
            "models": {k: {"accuracy": x["accuracy"], "macro_f1": x["macro_f1"], "n": x["n"]} for k, x in pm.items()},
            "context_effect_scibert": {"point_delta": r["pubmed"]["paired_bootstrap"][
                "scibert_context_minus_scibert_target"]["point_delta"], "ci95": r["pubmed"]["paired_bootstrap"][
                "scibert_context_minus_scibert_target"]["paired_delta_ci95"]}}
    return out


def headline(s: dict) -> dict:
    """Named headline values: the only numbers README, notebook, PDF and the app may print (checked by verify)."""
    r, rc = s["reserve"]["FINAL_JRV"]["abstract_label_only"], s["reserve"]["FINAL_JRV_ci95"]["abstract_label_only"]
    cvp, cvm = s["cv"]["pooled"], s["cv"]["mean_outer_f1"]
    h = {"reserve_precision": r["precision"], "reserve_recall": r["recall"], "reserve_f1": r["f1"],
         "reserve_f1_ci_lo": rc["ci95"][0], "reserve_f1_ci_hi": rc["ci95"][1],
         "reserve_label_rationale_f1": s["reserve"]["FINAL_JRV"]["abstract_label_rationale"]["f1"],
         "reserve_e1_cal_f1": s["reserve"]["comparators"]["E1_CAL"]["totals"]["abstract_label_only"]["f1"],
         "reserve_e1_f1": s["reserve"]["comparators"]["E1"]["totals"]["abstract_label_only"]["f1"],
         "reserve_delta_vs_e1_cal": s["reserve"]["delta_FINAL_JRV_minus_E1_CAL"]["point"],
         "reserve_delta_vs_e1_cal_ci_lo": s["reserve"]["delta_FINAL_JRV_minus_E1_CAL"]["ci95"][0],
         "reserve_delta_vs_e1_cal_ci_hi": s["reserve"]["delta_FINAL_JRV_minus_E1_CAL"]["ci95"][1],
         "reserve_nei_detection": s["reserve"]["FINAL_JRV_pairs"]["nei_detection_on_non_evidence"],
         "reserve_ece": s["reserve"]["FINAL_JRV_pairs"]["ece"], "reserve_brier": s["reserve"]["FINAL_JRV_pairs"]["brier"]}
    for name, key in (("FINAL_JRV", "final_jrv"), ("E1_CAL", "e1_cal"), ("E1", "e1")):
        b = cvp[name]["abstract_label_only"]
        h[f"cv_mean_f1_{key}"] = cvm[name]
        h[f"cv_pooled_f1_{key}"] = b["point"]
        h[f"cv_pooled_f1_{key}_ci_lo"], h[f"cv_pooled_f1_{key}_ci_hi"] = b["ci95"]
        tot = s["cv"]["pooled_totals"][name]["abstract_label_only"]
        h[f"cv_pooled_precision_{key}"], h[f"cv_pooled_recall_{key}"] = tot["precision"], tot["recall"]
    d = cvp["delta_FINAL_JRV_minus_E1_CAL"]
    h["cv_delta_vs_e1_cal"], (h["cv_delta_vs_e1_cal_ci_lo"], h["cv_delta_vs_e1_cal_ci_hi"]) = d["point"], d["ci95"]
    # D-053: paired deltas against E1 as frozen (recorded and independently verified; previously omitted)
    d = cvp["delta_FINAL_JRV_minus_E1"]
    h["cv_delta_vs_e1"], (h["cv_delta_vs_e1_ci_lo"], h["cv_delta_vs_e1_ci_hi"]) = d["point"], d["ci95"]
    d = s["reserve"]["delta_FINAL_JRV_minus_E1"]
    h["reserve_delta_vs_e1"], (h["reserve_delta_vs_e1_ci_lo"], h["reserve_delta_vs_e1_ci_hi"]) = d["point"], d["ci95"]
    h["cv_nei_detection_final_jrv"] = s["cv"]["pairs_FINAL_JRV"]["nei_detection_on_non_evidence"]
    h["cv_nei_detection_e1_cal"] = s["cv"]["pairs_E1_CAL"]["nei_detection_on_non_evidence"]
    h["g1_selected_inner_f1"] = s["gates"]["G1"]["selected_inner_f1"]
    h["g1_e1_cal_inner_f1"] = s["gates"]["G1"]["E1_CAL_inner_f1"]
    h["plan_a_temperature"] = s["final_model"]["decision"]["temperature"]
    return h


def figures_for(s: dict, plt) -> list:
    cfg = load()
    seed, sel = s["seed"], s["screening"]["selected"]
    figs = []
    # 1-2 confusion matrices
    _confusion(plt, s["cv"]["pairs_FINAL_JRV"]["confusion_rows_gold_cols_pred"], "FINAL_JRV, CV outer folds pooled",
               "confusion_cv", figs, "FINAL_JRV confusion matrix over retrieved top-k pairs, outer folds pooled "
               "(development evidence).")
    _confusion(plt, s["reserve"]["FINAL_JRV_pairs"]["confusion_rows_gold_cols_pred"], "FINAL_JRV, sealed reserve",
               "confusion_reserve", figs, "Frozen FINAL_JRV confusion matrix on the sealed reserve (top-k pairs).")
    # 3 learning curves
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    shades = ["#00b894", "#257de0", "#f47230", "#7b61d1", "#d23d8f"]
    for i, f in enumerate(s["cv"]["folds"]):
        hist = _curves(RUNS / sel / f"fold-{f}" / f"seed-{seed}" / "curves.csv")
        ep = [int(h["epoch"]) for h in hist]
        ax[0].plot(ep, [float(h["train_loss"]) for h in hist], lw=1.6, color=shades[i % 5], label=f"fold {f}")
        ax[1].plot(ep, [float(h["f1"]) for h in hist], lw=1.6, color=shades[i % 5], label=f"fold {f}")
    plan_a = RUNS / "FINAL_A" / "curves.csv"
    if plan_a.exists():
        hist = _curves(plan_a)
        ax[0].plot([int(h["epoch"]) for h in hist], [float(h["train_loss"]) for h in hist], lw=2, color=TEXT,
                   ls="--", label="Plan A (full pool)")
    ax[0].set_title("Training loss (joint objective)", fontsize=9)
    ax[1].set_title("Inner-validation F1 (default rule)", fontsize=9)
    for a in ax:
        a.set_xlabel("Epoch")
    ax[0].legend(frameon=False, fontsize=6.5)
    _save(plt, fig, "learning_curves", figs, "Training loss for every CV unit and the Plan A retrain (left) and "
          "inner-validation end-to-end F1 per epoch (right). Plan A has no validation split.")
    # 4 P/R/F1 comparison: CV (three systems) and reserve (separate panel)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.35, 1]})
    names = ["E1", "E1_CAL", "FINAL_JRV"]
    w = 0.26
    for i, n in enumerate(names):
        t = s["cv"]["pooled_totals"][n]["abstract_label_only"]
        vals = [t["precision"], t["recall"], t["f1"]]
        xs = np.arange(3) + (i - 1) * w
        ax[0].bar(xs, vals, w - 0.03, color=COLORS[n], label=n)
        ax[0].text(xs[2], vals[2] + 0.015, f"{vals[2]:.3f}", ha="center", fontsize=6.5, color=TEXT)
        if n == "FINAL_JRV":
            r = s["reserve"]["FINAL_JRV"]["abstract_label_only"]
        else:
            r = s["reserve"]["comparators"][n]["totals"]["abstract_label_only"]
        rv = [r["precision"], r["recall"], r["f1"]]
        ax[1].bar(xs, rv, w - 0.03, color=COLORS[n], alpha=1.0 if n == "FINAL_JRV" else 0.55)
        ax[1].text(xs[2], rv[2] + 0.015, f"{rv[2]:.3f}", ha="center", fontsize=6.5, color=TEXT)
    for a, title in ((ax[0], f"CV outer folds pooled ({len(s['cv']['folds'])} folds) - development"),
                     (ax[1], f"Sealed reserve ({s['reserve']['claims']} claims) - confirmatory")):
        a.set_xticks(range(3), ["Precision", "Recall", "F1"])
        a.set_ylim(0, 1)
        a.set_title(title, fontsize=8.5)
    ax[0].legend(frameon=False, fontsize=7, loc="upper left", ncol=3)
    _save(plt, fig, "prf_comparison", figs, "Abstract label-only precision, recall and F1. Left: CV (development "
          "evidence, used for model selection). Right: the single reserve pass; FINAL_JRV is the frozen system, E1 "
          "and E1_CAL (lighter) are the pre-declared comparators scored in the same pass.")
    # 5 per-class F1
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    groups = [("FINAL_JRV CV", s["cv"]["pairs_FINAL_JRV"]["per_class"], COLORS["FINAL_JRV"], 1.0),
              ("E1_CAL CV", s["cv"]["pairs_E1_CAL"]["per_class"], COLORS["E1_CAL"], 1.0),
              ("FINAL_JRV reserve", s["reserve"]["FINAL_JRV_pairs"]["per_class"], COLORS["FINAL_JRV"], 0.5)]
    for i, (lab, pc, col, alpha) in enumerate(groups):
        xs = np.arange(3) + (i - 1) * w
        vals = [pc[c]["f1"] for c in LABELS]
        ax.bar(xs, vals, w - 0.03, color=col, alpha=alpha, label=lab, hatch="//" if "reserve" in lab else None,
               edgecolor="#ffffff")
    ax.set_xticks(range(3), LABELS)
    ax.set_ylim(0, 1)
    ax.set_title("Per-class F1 over retrieved top-k pairs", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    _save(plt, fig, "per_class_f1", figs, "Per-class F1 over retrieved top-k pairs (non-evidence pairs count as "
          "gold NEI).")
    # 6 NEI detection
    fig, ax = plt.subplots(figsize=(5.0, 2.2))
    items = [("E1_CAL (CV)", s["cv"]["pairs_E1_CAL"]["nei_detection_on_non_evidence"], COLORS["E1_CAL"]),
             ("FINAL_JRV (CV)", s["cv"]["pairs_FINAL_JRV"]["nei_detection_on_non_evidence"], COLORS["FINAL_JRV"]),
             ("FINAL_JRV (reserve)", s["reserve"]["FINAL_JRV_pairs"]["nei_detection_on_non_evidence"],
              COLORS["FINAL_JRV"])]
    for i, (lab, v, col) in enumerate(items):
        ax.barh(i, v, color=col, height=0.55, alpha=0.55 if "reserve" in lab else 1.0)
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(items)), [x[0] for x in items])
    ax.set_xlim(0, 1.1)
    ax.set_title("NEI predicted on retrieved non-evidence abstracts", fontsize=9)
    _save(plt, fig, "nei_detection", figs, "Share of retrieved non-evidence abstracts that the system labels NEI.")
    # 7 reliability diagrams (Plan A pooled out-of-fold; reserve)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.0))
    fa_cal = read_json(RUNS / "FINAL_A" / "calib.json")
    rm = read_json(RESULTS / "reserve" / "metrics.json")
    for a, rel, title in ((ax[0], fa_cal["calibration"]["abstract_level"]["after"]["reliability"],
                           "Pooled out-of-fold (Plan A calibration)"),
                          (ax[1], rm["final"]["pairs"]["reliability"], "Sealed reserve")):
        xs = [b[3] for b in rel if b[2] > 0]
        ys = [b[4] for b in rel if b[2] > 0]
        a.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        a.plot(xs, ys, color=COLORS["FINAL_JRV"], lw=2, marker="o", ms=4)
        a.set_xlabel("Mean confidence")
        a.set_title(title, fontsize=8.5)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1.02)
    ax[0].set_ylabel("Accuracy")
    _save(plt, fig, "reliability", figs, "Abstract-level reliability after temperature scaling (15 bins; empty bins "
          "omitted).")
    # 8 threshold grid (Plan A pooled OOF grid at the chosen tau_rat)
    from matplotlib.colors import LinearSegmentedColormap

    tr = fa_cal["tau_rat"]
    ks, tls = cfg["retrieval"]["k_grid"], cfg["calibration"]["tau_label"]
    grid = np.full((len(ks), len(tls)), np.nan)
    for g in fa_cal["grid"]:
        if g["tau_rat"] == tr and g["k"] in ks and g["tau_label"] in tls:
            grid[ks.index(g["k"]), tls.index(g["tau_label"])] = g["f1"]
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    ax.grid(False)
    im = ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("seq", SEQ), aspect="auto")
    ax.set_xticks(range(len(tls)), [f"{t:.2f}" for t in tls], fontsize=6.5)
    ax.set_yticks(range(len(ks)), ks)
    ax.set_xlabel("tau_label")
    ax.set_ylabel("k abstracts")
    ax.set_title(f"Pooled out-of-fold F1 over the threshold grid (tau_rat = {tr})", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03)
    _save(plt, fig, "threshold_grid", figs, "End-to-end F1 of the Plan A calibration grid on pooled out-of-fold "
          "predictions at the selected tau_rat.")
    # 9 Recall@k
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    cvr = s["cv"]["retrieval"]
    kk = [int(k.split("@")[1]) for k in cvr]
    ax.plot(kk, list(cvr.values()), marker="o", color=COLORS["E1"], lw=2, label="CV claims (658)")
    rr = {int(k.split("@")[1]): v for k, v in s["reserve"]["retrieval"].items() if v is not None}
    ax.plot(list(rr), list(rr.values()), marker="s", color=COLORS["FINAL_JRV"], lw=2, label="Reserve claims")
    ax.set_xscale("log")
    ax.set_xticks(kk, [str(k) for k in kk])
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("k")
    ax.set_ylabel("Recall@k (gold abstracts)")
    ax.set_title("Frozen hybrid retrieval (BM25 + MiniLM, RRF)", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    _save(plt, fig, "recall_at_k", figs, "Retrieval recall of gold evidence abstracts. Reserve recall@10 was not "
          "recorded (R1 kept the top-5 per claim).")
    # 10 screening
    fig, ax = plt.subplots(figsize=(4.8, 2.4))
    sc = s["screening"]
    bars = [(c, v["inner_f1"]) for c, v in sc["candidates"].items()]
    if sc["C0_ablation"]:
        bars.append(("C0", sc["C0_ablation"]["inner_f1"]))
    bars.append(("E1_CAL", sc["E1_CAL_inner_f1"]))
    for i, (n, v) in enumerate(bars):
        ax.bar(i, v, 0.6, color=SCREEN_COLORS.get(n, MUTED))
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7, color=TEXT)
    ax.set_xticks(range(len(bars)), [("C0 (ablation)" if n == "C0" else n) for n, _ in bars])
    ax.set_ylim(0, 1)
    ax.set_title(f"Fold-{sc['fold']} tuned inner-validation F1 (screening, G1)", fontsize=9)
    _save(plt, fig, "screening", figs, "Screening on fold 0: tuned inner-validation F1 of the candidates, the C0 "
          "ablation (no rationale loss; not eligible for selection) and the E1_CAL gate bar.")
    return figs


def collect(log) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    s = build_summary()
    s["figures"] = figures_for(s, plt)
    FINAL.mkdir(parents=True, exist_ok=True)
    with (FINAL / "comparison_table.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["split", "system", "metric", "precision", "recall", "f1", "correct", "predicted", "gold"])
        for n, tot in s["cv"]["pooled_totals"].items():
            for m, v in tot.items():
                w.writerow(["cv_pooled", n, m, *(f"{v[k]:.4f}" for k in ("precision", "recall", "f1")), v["correct"],
                            v["predicted"], v["gold"]])
        for m, v in s["reserve"]["FINAL_JRV"].items():
            w.writerow(["reserve", "FINAL_JRV", m, *(f"{v[k]:.4f}" for k in ("precision", "recall", "f1")),
                        v["correct"], v["predicted"], v["gold"]])
        for n, c in s["reserve"]["comparators"].items():
            for m, v in c["totals"].items():
                w.writerow(["reserve", n, m, *(f"{v[k]:.4f}" for k in ("precision", "recall", "f1")), v["correct"],
                            v["predicted"], v["gold"]])
    write_json(FINAL / "summary.json", s)
    update_readme(read_json(FINAL / "summary.json"))
    log(f"collect: summary.json (run_id {s['run_id']}) with {len(s['figures'])} figures from verified files")
    return s


BEGIN, END = "<!-- FINAL_JRV:BEGIN (generated from v3/results/FINAL_JRV/final/summary.json) -->", "<!-- FINAL_JRV:END -->"


def readme_block(s: dict) -> str:
    """README results section, generated only from summary.json (verify checks the README contains it verbatim)."""
    h = s["headline"]
    fm = s["final_model"]
    lines = [BEGIN, f"<!-- run_id: {s['run_id']} -->", "", "## Final results", "",
             f"**Confirmatory: sealed internal reserve** ({s['reserve']['claims']} claims, single access). Frozen "
             f"FINAL_JRV (candidate {fm['candidate']}, Tier {fm['tier']}, Plan {fm['plan']}), end-to-end abstract "
             "label-only:", "",
             "| System | Precision | Recall | F1 | F1 95% CI |", "|---|---|---|---|---|",
             f"| FINAL_JRV (frozen) | {h['reserve_precision']:.4f} | {h['reserve_recall']:.4f} | {h['reserve_f1']:.4f} | "
             f"{h['reserve_f1_ci_lo']:.4f}–{h['reserve_f1_ci_hi']:.4f} |"]
    for n in ("E1_CAL", "E1"):
        c = s["reserve"]["comparators"][n]
        t, ci = c["totals"]["abstract_label_only"], c["ci95"]["abstract_label_only"]["ci95"]
        lines.append(f"| {n} (pre-declared comparator) | {t['precision']:.4f} | {t['recall']:.4f} | {t['f1']:.4f} | "
                     f"{ci[0]:.4f}–{ci[1]:.4f} |")
    lines += ["", f"On the reserve, FINAL_JRV minus E1_CAL is {h['reserve_delta_vs_e1_cal']:.4f} F1 (paired 95% CI "
                  f"{h['reserve_delta_vs_e1_cal_ci_lo']:.4f} to {h['reserve_delta_vs_e1_cal_ci_hi']:.4f}); the "
                  "comparators were declared in the freeze manifest and scored in the same single pass. "
                  "**FINAL_JRV's cross-validation advantage over E1_CAL did not replicate on the reserve.** Against E1 "
                  f"as frozen, the paired ΔF1 is {h['reserve_delta_vs_e1']:.4f} on the reserve (95% CI "
                  f"{h['reserve_delta_vs_e1_ci_lo']:.4f} to {h['reserve_delta_vs_e1_ci_hi']:.4f}) and "
                  f"{h['cv_delta_vs_e1']:.4f} in CV (CI {h['cv_delta_vs_e1_ci_lo']:.4f} to "
                  f"{h['cv_delta_vs_e1_ci_hi']:.4f}); both intervals exclude zero. E1_CAL, which adds calibrated "
                  "abstention to the same E1 models, scored at least as high on the reserve, so this gain over E1 is not "
                  "attributed to the FINAL_JRV architecture.", "",
              f"**Development evidence: nested grouped 5-fold CV** (outer folds, seed {s['seed']}; used for model "
              "selection, so some optimism is expected):", "",
              "| System | Mean outer F1 | Pooled F1 | Pooled 95% CI |", "|---|---|---|---|"]
    for n, key in (("FINAL_JRV", "final_jrv"), ("E1_CAL", "e1_cal"), ("E1", "e1")):
        lines.append(f"| {n} | {h[f'cv_mean_f1_{key}']:.4f} | {h[f'cv_pooled_f1_{key}']:.4f} | "
                     f"{h[f'cv_pooled_f1_{key}_ci_lo']:.4f}–{h[f'cv_pooled_f1_{key}_ci_hi']:.4f} |")
    lines += ["", f"Gates: G1 {'passed' if s['gates']['G1']['pass'] else 'failed'}, G2 "
                  f"{'passed' if s['gates']['G2']['pass'] else 'failed'} (CV ΔF1 vs E1_CAL "
                  f"{h['cv_delta_vs_e1_cal']:.4f}, 95% CI {h['cv_delta_vs_e1_cal_ci_lo']:.4f} to "
                  f"{h['cv_delta_vs_e1_cal_ci_hi']:.4f}). Every number above was recomputed by an independent script "
              f"({s['verification']['summary']['MATCH']}/{s['verification']['summary']['checks']} checks MATCH). "
              "Single training seed. Official allenai scorer: not available offline.", END]
    return "\n".join(lines)


def update_readme(s: dict) -> None:
    if MINI:
        return
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    block = readme_block(s)
    if BEGIN in text and END in text:
        text = text[:text.index(BEGIN)] + block + text[text.index(END) + len(END):]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")
