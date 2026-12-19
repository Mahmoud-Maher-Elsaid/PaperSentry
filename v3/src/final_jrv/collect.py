"""Results bundle: results/FINAL_JRV/final/summary.json (every number quoted anywhere), comparison table, figures.

Reads only artifact files written by the stages; missing stages are recorded as missing, never filled in.
"""

import csv

import numpy as np

from final_jrv.config import RESULTS, RUNS, V3, load, read_json, write_json

FINAL = RESULTS / "final"
FIG = FINAL / "figures"
# Reference palette (dataviz skill, validated): categorical slots 1-3, fixed order; blue sequential ramp.
SYSTEM_COLORS = {"E1 (frozen)": "#257de0", "E1 + Tier-2 calibration": "#f47230", "FINAL_JRV": "#00b894"}
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, MUTED = "#191919", "#666666"


def _maybe(path):
    return read_json(path) if path.exists() else None


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.dpi": 150, "savefig.bbox": "tight"})


def _save(fig, name, figures):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"{name}.{ext}")
    figures.append(f"figures/{name}.png")


def _confusion(plt, matrix, title, name, figures):
    from matplotlib.colors import LinearSegmentedColormap

    m = np.array(matrix, dtype=float)
    norm = m / np.maximum(1, m.sum(1, keepdims=True))
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.grid(False)
    ax.imshow(norm, cmap=LinearSegmentedColormap.from_list("seq", SEQ), vmin=0, vmax=1)
    labels = ["NEI", "SUPPORT", "CONTRADICT"]
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(m[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(3), labels, fontsize=7)
    ax.set_yticks(range(3), labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold (metric-aligned)")
    ax.set_title(title, fontsize=9, color=TEXT)
    _save(fig, name, figures)
    plt.close(fig)


def collect(log) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    cfg = load()
    seed = cfg["seed"]
    figures = []
    s = {"experiment": "FINAL_JRV", "seed": seed, "single_seed": True, "protocol": cfg["protocol"],
         "budget": _maybe(RESULTS / "BUDGET.json"), "data_stats": _maybe(RESULTS / "data_stats.json"),
         "smoke": _maybe(RESULTS / "smoke.json"), "screening": _maybe(RESULTS / "screening.json"),
         "cv": _maybe(RESULTS / "cv.json"), "ablation_C0": _maybe(RESULTS / "ablation_C0.json"),
         "freeze": _maybe(RESULTS / "FREEZE_MANIFEST.json"), "reserve": _maybe(RESULTS / "reserve" / "metrics.json")}
    # E1 historical context: mean over all 15 E1 units (V3 E1 audit aggregate)
    audit = _maybe(V3 / "docs" / "E1_results_audit_stats.json")
    s["e1_audit_context"] = audit.get("pipeline", audit) if isinstance(audit, dict) else None
    # per-fold units
    e1_units, jrv_units = {}, {}
    selected = (s["screening"] or {}).get("selected")
    for f in range(5):
        e = _maybe(RUNS / "E1_CAL" / f"fold-{f}" / f"seed-{seed}" / "summary.json")
        if e:
            e1_units[f] = {k: e[k] for k in ("reproduction", "e1_frozen_inner_f1", "e1_tier2_inner_f1",
                                             "e1_tier2_calib")} | {
                "e1_frozen_outer": e["e1_frozen_outer"],
                "e1_tier2_outer": {k: v for k, v in e["e1_tier2_outer"].items() if k not in ("pairs", "decision_confidence")},
                "e1_tier2_outer_pairs": {k: v for k, v in e["e1_tier2_outer"]["pairs"].items() if k != "reliability"},
                "e1_frozen_outer_pairs": {k: v for k, v in e["e1_frozen_outer_pairs_approx"].items()
                                          if k != "reliability"}}
        if selected:
            m = _maybe(RUNS / selected / f"fold-{f}" / f"seed-{seed}" / "metrics_outer.json")
            r = _maybe(RUNS / selected / f"fold-{f}" / f"seed-{seed}" / "report.json")
            if m and r:
                jrv_units[f] = {k: v for k, v in m.items() if k not in ("per_claim", "decision_confidence")} | {
                    "report": {k: r[k] for k in ("status", "epochs_run", "best_epoch", "best_default_inner_f1",
                                                 "calib", "peak_gpu_gib", "data_stats")}}
                jrv_units[f]["pairs"] = {k: v for k, v in m["pairs"].items() if k != "reliability"}
    s["e1_units"], s["jrv_units"] = e1_units, jrv_units

    # comparison table (outer folds, seed above): pooled counts over folds completed by every system
    rows = []
    common = sorted(set(e1_units) & set(jrv_units)) if jrv_units else sorted(e1_units)

    def pooled(get):
        c = p = g = 0
        for f in common:
            x = get(f)
            c, p, g = c + x["correct"], p + x["predicted"], g + x["gold"]
        prec, rec = (c / p if p else 0.0), (c / g if g else 0.0)
        return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                "correct": c, "predicted": p, "gold": g}

    systems = {"E1 (frozen)": lambda f, m: e1_units[f]["e1_frozen_outer"][m],
               "E1 + Tier-2 calibration": lambda f, m: e1_units[f]["e1_tier2_outer"][m]}
    if jrv_units:
        systems["FINAL_JRV"] = lambda f, m: jrv_units[f][m]
    table = {}
    for name, get in systems.items():
        table[name] = {m: pooled(lambda f, m=m: get(f, m)) for m in ("abstract_label_only", "abstract_label_rationale",
                                                                    "sentence_selection", "sentence_selection_label")}
        for m, v in table[name].items():
            rows.append([name, m, len(common), f"{v['precision']:.4f}", f"{v['recall']:.4f}", f"{v['f1']:.4f}",
                         v["correct"], v["predicted"], v["gold"]])
    s["comparison_pooled_outer"] = {"folds": common, "systems": table}
    FINAL.mkdir(parents=True, exist_ok=True)
    with (FINAL / "comparison_table.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["system", "metric", "folds", "precision", "recall", "f1", "correct", "predicted", "gold"])
        w.writerows(rows)
    # NEI detection on non-evidence inputs (outer folds, pooled mean over folds)
    nei = {"E1 (frozen)": [e1_units[f]["e1_frozen_outer_pairs"]["nei_detection_on_non_evidence"] for f in common],
           "E1 + Tier-2 calibration": [e1_units[f]["e1_tier2_outer_pairs"]["nei_detection_on_non_evidence"]
                                       for f in common]}
    if jrv_units:
        nei["FINAL_JRV"] = [jrv_units[f]["pairs"]["nei_detection_on_non_evidence"] for f in common]
    s["nei_detection_outer_mean"] = {k: float(np.mean(v)) if v else None for k, v in nei.items()}

    # ---------------- figures
    if table:
        fig, ax = plt.subplots(figsize=(5.6, 2.8))
        names = list(table)
        width = 0.8 / len(names)
        for i, name in enumerate(names):
            vals = [table[name]["abstract_label_only"][k] for k in ("precision", "recall", "f1")]
            xs = np.arange(3) + (i - (len(names) - 1) / 2) * width
            ax.bar(xs, vals, width - 0.02, color=SYSTEM_COLORS[name], label=name)
            for x, v in zip(xs, vals, strict=True):
                ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5, color=TEXT)
        ax.set_xticks(range(3), ["Precision", "Recall", "F1"])
        ax.set_ylim(0, 1)
        ax.set_title(f"Abstract label-only, outer folds pooled ({len(common)} folds, seed {seed})", fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=len(names))
        _save(fig, "prf_comparison", figures)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(4.6, 2.4))
        vals = [s["nei_detection_outer_mean"][k] or 0 for k in nei]
        ax.barh(list(nei), vals, color=[SYSTEM_COLORS[k] for k in nei], height=0.5)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=7, color=TEXT)
        ax.set_xlim(0, 1)
        ax.set_title("NEI on retrieved non-evidence abstracts (outer folds, mean)", fontsize=9)
        _save(fig, "nei_detection", figures)
        plt.close(fig)
    if jrv_units:
        fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
        for f in sorted(jrv_units):
            path = RUNS / selected / f"fold-{f}" / f"seed-{seed}" / "curves.csv"
            with path.open(encoding="utf-8") as handle:
                hist = list(csv.DictReader(handle))
            ep = [int(h["epoch"]) for h in hist]
            ax[0].plot(ep, [float(h["train_loss"]) for h in hist], lw=1.5, label=f"fold {f}")
            ax[1].plot(ep, [float(h["f1"]) for h in hist], lw=1.5, label=f"fold {f}")
        ax[0].set_title("Training loss (joint)", fontsize=9)
        ax[1].set_title("Inner-validation end-to-end F1 (default rule)", fontsize=9)
        for a in ax:
            a.set_xlabel("Epoch")
        ax[1].legend(frameon=False, fontsize=6.5)
        _save(fig, "learning_curves", figures)
        plt.close(fig)
        total = np.sum([jrv_units[f]["pairs"]["confusion_rows_gold_cols_pred"] for f in common], axis=0)
        _confusion(plt, total, "FINAL_JRV, outer folds (top-k pairs)", "confusion_jrv_outer", figures)
        calib = read_json(RUNS / selected / "fold-0" / f"seed-{seed}" / "calib.json")
        if calib.get("grid"):
            best_tr = calib["tau_rat"]
            ks, tls = cfg["retrieval"]["k_grid"], cfg["calibration"]["tau_label"]
            grid = np.full((len(ks), len(tls)), np.nan)
            for g in calib["grid"]:
                if g["tau_rat"] == best_tr:
                    grid[ks.index(g["k"]), tls.index(g["tau_label"])] = g["f1"]
            from matplotlib.colors import LinearSegmentedColormap

            fig, ax = plt.subplots(figsize=(6.0, 2.2))
            ax.grid(False)
            im = ax.imshow(grid, cmap=LinearSegmentedColormap.from_list("seq", SEQ), aspect="auto")
            ax.set_xticks(range(len(tls)), [f"{t:.2f}" for t in tls], fontsize=6.5)
            ax.set_yticks(range(len(ks)), ks)
            ax.set_xlabel("tau_label")
            ax.set_ylabel("k abstracts")
            ax.set_title(f"Inner-validation F1 grid, fold 0 (tau_rat = {best_tr})", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.03)
            _save(fig, "threshold_grid_fold0", figures)
            plt.close(fig)
            rel = calib["calibration"]["reliability_after"]
            fig, ax = plt.subplots(figsize=(3.2, 3.0))
            xs = [b[3] for b in rel if b[2] > 0]
            ys = [b[4] for b in rel if b[2] > 0]
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
            ax.plot(xs, ys, color=SYSTEM_COLORS["FINAL_JRV"], lw=2, marker="o", ms=4)
            ax.set_xlabel("Mean confidence")
            ax.set_ylabel("Accuracy")
            ax.set_title("Reliability after temperature, fold-0 inner", fontsize=9)
            _save(fig, "reliability_fold0_inner", figures)
            plt.close(fig)
    if s["reserve"]:
        _confusion(plt, s["reserve"]["final"]["pairs"]["confusion_rows_gold_cols_pred"],
                   "Frozen system, internal reserve", "confusion_reserve", figures)
    s["figures"] = figures
    write_json(FINAL / "summary.json", s)
    update_readme(read_json(FINAL / "summary.json"))
    log(f"collect: summary.json with {len(figures)} figures; JRV folds {sorted(jrv_units)}; E1 folds {sorted(e1_units)}")
    return s


BEGIN, END = "<!-- FINAL_JRV:BEGIN (generated from v3/results/FINAL_JRV/final/summary.json) -->", "<!-- FINAL_JRV:END -->"


def readme_block(s: dict) -> str:
    """README results section, generated only from summary.json (verify checks the README contains it verbatim)."""
    lines = [BEGIN, "## FINAL_JRV results", ""]
    res = s.get("reserve")
    if res:
        r, c = res["final"]["abstract_label_only"], res["final_ci"]["abstract_label_only"]["ci95"]
        lines += [f"Confirmatory (sealed internal reserve, single access, {res['claims']} claims): frozen system Tier "
                  f"{res['tier']} ({res['plan']}), abstract label-only F1 {r['f1']:.4f} (95% group-bootstrap CI "
                  f"{c[0]:.4f}-{c[1]:.4f}), precision {r['precision']:.4f}, recall {r['recall']:.4f}.", ""]
    comp = s.get("comparison_pooled_outer") or {}
    if comp.get("systems"):
        lines += [f"Development evidence (outer folds {comp['folds']}, seed {s['seed']}, pooled):", "",
                  "| System | P | R | F1 |", "|---|---|---|---|"]
        for name, m in comp["systems"].items():
            v = m["abstract_label_only"]
            lines.append(f"| {name} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} |")
        lines.append("")
    lines += ["Cross-validation numbers are development evidence; only the reserve result is confirmatory. "
              "Single training seed. See `PaperSentry_Final_Report.pdf` and `docs/final/`.", END]
    return "\n".join(lines)


def update_readme(s: dict) -> None:
    from final_jrv.config import MINI, ROOT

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
