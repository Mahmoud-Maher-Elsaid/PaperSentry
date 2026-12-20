"""Build PaperSentry_Interactive_Evidence_Voyage.html (one self-contained, offline file).

    .\\.venv\\Scripts\\python.exe tools\\voyage\\build_voyage.py

Reads the verified artifacts (never the reserve labels or reserve predictions), registers every number with its
source path, SHA-256 and JSON pointer, extracts code snippets verbatim (file + line numbers) with ast, embeds the
original figures (base64, with their source hash), resolves the narrative tokens in content.py, and inlines
template/index.html + style.css + app.js + data into one HTML file at the project root (copy in docs/final/).
Also writes tools/voyage/voyage_data.json (metric registry, sources, figures, snippets: no demo payloads).
"""

import ast
import base64
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "v2" / "src", ROOT / "v3" / "src", HERE):
    sys.path.insert(0, str(p))
import content as C  # noqa: E402

RES = "v3/results/FINAL_JRV"
RUNS = "v3/runs/FINAL_JRV"
SEED = "seed-231000814"
OUT_HTML = ROOT / "PaperSentry_Interactive_Evidence_Voyage.html"
OUT_COPY = ROOT / "docs" / "final" / "PaperSentry_Interactive_Evidence_Voyage.html"
OUT_DATA = HERE / "voyage_data.json"
SRC = {
    "R": "artifacts/metrics/standard/results.json",
    "SCI": "artifacts/predictions/standard/scifact.jsonl",
    "S": f"{RES}/final/summary.json",
    "CFG": "v3/configs/final_jrv.yaml",
    "MAN": f"{RES}/FREEZE_MANIFEST.json",
    "RI": "tools/voyage/recorded_inference.json",
    "AR": f"{RES}/phase3/AUDIT_RECOMPUTE.json",
    "IV": f"{RES}/phase2/INDEPENDENT_VERIFICATION.json",
    "RM": f"{RES}/reserve/metrics.json",
    "VAL": f"{RES}/validate.json",
    "E1V": f"{RES}/E1_CAL/validity.json",
    "SCR": f"{RES}/screening.json",
    "C0": f"{RES}/ablation_C0.json",
    "CV": f"{RES}/cv.json",
    "IDX": "src/papersentry/retrieval/index.py",
    "WF": "src/papersentry/agents/workflow.py",
}
_cache: dict = {}
sources: dict = {}
metrics: dict = {}


def path(rel: str) -> Path:
    return ROOT / rel


def sha(rel: str) -> str:
    if rel not in sources:
        sources[rel] = {"path": rel, "sha256": hashlib.sha256(path(rel).read_bytes()).hexdigest(),
                        "in_git": not rel.startswith(RUNS)}
    return sources[rel]["sha256"]


def load(rel: str):
    if rel not in _cache:
        if rel.endswith(".yaml"):
            _cache[rel] = yaml.safe_load(path(rel).read_text(encoding="utf-8"))
        else:
            _cache[rel] = json.loads(path(rel).read_text(encoding="utf-8"))
    sha(rel)
    return _cache[rel]


def follow(obj, ptr):
    for k in ptr:
        obj = obj[k]
    return obj


def ast_default(rel: str, target: str, name: str):
    """Default value of argument `name` of function/method `target`, or class attribute `name` of class `target`."""
    tree = ast.parse(path(rel).read_text(encoding="utf-8"))
    parts = target.split(".")
    nodes = tree.body
    node = None
    for part in parts:
        node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        nodes = node.body
    if isinstance(node, ast.ClassDef):
        for n in node.body:
            if isinstance(n, ast.AnnAssign) and n.target.id == name:
                return ast.literal_eval(n.value)
    args = node.args
    pos = args.args[len(args.args) - len(args.defaults):]
    for a, d in zip(pos, args.defaults):
        if a.arg == name:
            return ast.literal_eval(d)
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        if a.arg == name:
            return ast.literal_eval(d)
    raise KeyError(f"{target}.{name}")


def M(key: str, src: str, ptr: list, fmt: str = "f4", op: str | None = None, label: str | None = None):
    rel = SRC.get(src, src)
    if op == "ast":
        value = ast_default(rel, ptr[0], ptr[1])
        sha(rel)
    else:
        value = follow(load(rel), ptr)
        if op == "len":
            value = len(value)
    metrics[key] = {"v": value, "src": rel, "ptr": ptr, "op": op, "fmt": fmt, "label": label or key}
    return value


def register_metrics():
    pm = ["tfidf", "bilstm_target", "bilstm_context", "scibert_target", "scibert_context"]
    for m in pm:
        for k in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "weighted_f1", "ece_10"):
            M(f"pub.{m}.{k}", "R", ["pubmed", "models", m, k], "pct2")
        M(f"pub.{m}.parameters", "R", ["pubmed", "models", m, "parameters"], "int")
        M(f"pub.{m}.n", "R", ["pubmed", "models", m, "n"], "int")
        for c in load(SRC["R"])["pubmed"]["models"][m]["per_class"]:
            M(f"pub.{m}.f1.{c}", "R", ["pubmed", "models", m, "per_class", c, "f1"], "f4")
    for short, name in (("bilstm_ctx", "bilstm_context_minus_bilstm_target"),
                        ("scibert_ctx", "scibert_context_minus_scibert_target"),
                        ("vs_tfidf", "scibert_context_minus_tfidf"), ("vs_bilstm", "scibert_context_minus_bilstm_context")):
        base = ["pubmed", "paired_bootstrap", name]
        M(f"pub.delta.{short}.point", "R", base + ["point_delta"])
        M(f"pub.delta.{short}.lo", "R", base + ["paired_delta_ci95", 0])
        M(f"pub.delta.{short}.hi", "R", base + ["paired_delta_ci95", 1])
    pa = ["data", "pubmed_audit"]
    M("pub.data.train_abstracts", "R", pa + ["train", "abstracts"], "int")
    M("pub.data.train_selected", "R", pa + ["train", "selected_abstracts"], "int")
    M("pub.data.final_abstracts", "R", pa + ["final", "abstracts"], "int")
    M("pub.data.final_sentences", "R", pa + ["final", "sentences"], "int")
    M("pub.data.val_sentences", "R", pa + ["validation", "sentences"], "int")
    sa = ["data", "scifact_audit"]
    M("sf.data.corpus", "R", sa + ["corpus_documents"], "int")
    for k in ("train", "dev", "test"):
        M(f"sf.data.official_{k}", "R", sa + ["official_counts", k], "int")
    M("sf.data.removed_cross", "R", sa + ["removed_cross_final_claim_ids"], "int", op="len")
    M("sf.data.pool", "AR", ["leakage", "training_pool"], "int")
    M("sf.data.reserve", "AR", ["leakage", "reserve_ids"], "int")
    M("sf.data.groups", "AR", ["leakage", "groups"], "int")
    M("sf.data.folds", "CV", ["folds_completed"], "int", op="len")
    facts = {"vocab": "vocab_size", "hidden": "hidden_size", "layers": "num_hidden_layers",
             "heads": "num_attention_heads", "head_dim": "head_dim", "params_total": "parameters_total",
             "params_enc": "parameters_encoder", "params_label": "parameters_label_head",
             "params_rat": "parameters_rationale_head", "intermediate": "intermediate_size"}
    for k, v in facts.items():
        M(f"model.{k}", "RI", ["model_facts", v], "int")
    M("model.max_len", "MAN", ["preprocessing", "max_len"], "int")
    for k in ("covered", "lost", "evidence_abstracts"):
        M(f"win.{k}", "AR", ["windowing", k], "int")
    M("win.multi", "AR", ["windowing", "multi_window"], "int")
    cfg = [("claim_max", ["input", "claim_max_tokens"], "int"), ("title_max", ["input", "title_max_tokens"], "int"),
           ("neg_depth", ["negatives", "depth"], "int"), ("smoothing", ["negatives", "label_smoothing"], "raw"),
           ("rat_weight", ["negatives", "rationale_weight"], "raw"),
           ("c1_neg", ["candidates", "C1", "n_neg"], "int"), ("c2_neg", ["candidates", "C2", "n_neg"], "int"),
           ("c1_lambda", ["candidates", "C1", "rationale_lambda"], "raw"),
           ("lr_enc", ["train", "lr_encoder"], "sci"), ("lr_heads", ["train", "lr_heads"], "sci"),
           ("wd", ["train", "weight_decay"], "raw"), ("warmup", ["train", "warmup_fraction"], "pct0"),
           ("lr_floor", ["train", "lr_floor"], "raw"), ("dropout", ["train", "dropout"], "raw"),
           ("clip", ["train", "clip_norm"], "raw"), ("mb", ["train", "micro_batch"], "int"),
           ("acc", ["train", "accumulate"], "int"), ("patience", ["train", "patience"], "int"),
           ("min_delta", ["train", "min_delta"], "raw"), ("max_epochs", ["train", "max_epochs"], "int"),
           ("cw_lo", ["train", "class_weight_clip", 0], "raw"), ("cw_hi", ["train", "class_weight_clip", 1], "raw"),
           ("pw_lo", ["train", "pos_weight_clip", 0], "raw"), ("pw_hi", ["train", "pos_weight_clip", 1], "raw"),
           ("boot", ["bootstrap", "resamples"], "int"), ("seed", ["seed"], "raw"),
           ("ece_bins", ["calibration", "ece_bins"], "int")]
    for k, ptr, fmt in cfg:
        M(f"cfg.{k}", "CFG", ptr, fmt)
    M("run.mb", "VAL", ["batch", "micro_batch"], "int")
    M("run.acc", "VAL", ["batch", "accumulate"], "int")
    M("bm25.k1", "IDX", ["BM25.__init__", "k1"], "raw", op="ast")
    M("bm25.b", "IDX", ["BM25.__init__", "b"], "raw", op="ast")
    M("rrf.k", "IDX", ["reciprocal_rank_fusion", "constant"], "raw", op="ast")
    M("ret.std.n", "R", ["scifact", "retrieval", "hybrid", "n_queries"], "int")
    for m in ("bm25", "dense", "hybrid", "hybrid_reranked"):
        for k in ("1", "5", "10", "20"):
            M(f"ret.std.{m}.r{k}", "R", ["scifact", "retrieval", m, "at_k", k, "recall"], "pct1")
    for k in ("1", "3", "5", "10", "20"):
        M(f"ret.cv.r{k}", "S", ["cv", "retrieval", f"recall@{k}"], "pct1")
    for k in ("1", "3", "5"):
        M(f"ret.res.r{k}", "S", ["reserve", "retrieval", f"recall@{k}"], "pct1")
    for k in ("k", "tau_label", "tau_rat", "temperature"):
        M(f"dec.{'T' if k == 'temperature' else k}", "MAN", ["decision", k], "int" if k == "k" else "raw")
    metrics["dec.T"]["fmt"] = "f4"
    M("fa.fixed_epochs", "MAN", ["choice", "fixed_epochs"], "int")
    M("fa.cv_best_epochs", "MAN", ["choice", "cv_best_epochs"], "raw")
    M("e1cal.T_fold0", "E1V", ["checks", 0, "calib", "temperature"], "raw")
    h = ["headline"]
    for key, hk in (("jrv.cv.mean_f1", "cv_mean_f1_final_jrv"), ("e1cal.cv.mean_f1", "cv_mean_f1_e1_cal"),
                    ("e1.cv.mean_f1", "cv_mean_f1_e1"), ("jrv.cv.pooled_f1", "cv_pooled_f1_final_jrv"),
                    ("jrv.cv.pooled_lo", "cv_pooled_f1_final_jrv_ci_lo"), ("jrv.cv.pooled_hi", "cv_pooled_f1_final_jrv_ci_hi"),
                    ("e1cal.cv.pooled_f1", "cv_pooled_f1_e1_cal"), ("e1cal.cv.pooled_lo", "cv_pooled_f1_e1_cal_ci_lo"),
                    ("e1cal.cv.pooled_hi", "cv_pooled_f1_e1_cal_ci_hi"), ("e1.cv.pooled_f1", "cv_pooled_f1_e1"),
                    ("e1.cv.pooled_lo", "cv_pooled_f1_e1_ci_lo"), ("e1.cv.pooled_hi", "cv_pooled_f1_e1_ci_hi"),
                    ("cv.d_e1cal.point", "cv_delta_vs_e1_cal"), ("cv.d_e1cal.lo", "cv_delta_vs_e1_cal_ci_lo"),
                    ("cv.d_e1cal.hi", "cv_delta_vs_e1_cal_ci_hi"), ("cv.d_e1.point", "cv_delta_vs_e1"),
                    ("cv.d_e1.lo", "cv_delta_vs_e1_ci_lo"), ("cv.d_e1.hi", "cv_delta_vs_e1_ci_hi"),
                    ("jrv.res.precision", "reserve_precision"), ("jrv.res.recall", "reserve_recall"),
                    ("jrv.res.f1", "reserve_f1"), ("jrv.res.ci_lo", "reserve_f1_ci_lo"), ("jrv.res.ci_hi", "reserve_f1_ci_hi"),
                    ("jrv.res.lr_f1", "reserve_label_rationale_f1"), ("e1cal.res.f1", "reserve_e1_cal_f1"),
                    ("e1.res.f1", "reserve_e1_f1"), ("res.d_e1cal.point", "reserve_delta_vs_e1_cal"),
                    ("res.d_e1cal.lo", "reserve_delta_vs_e1_cal_ci_lo"), ("res.d_e1cal.hi", "reserve_delta_vs_e1_cal_ci_hi"),
                    ("res.d_e1.point", "reserve_delta_vs_e1"), ("res.d_e1.lo", "reserve_delta_vs_e1_ci_lo"),
                    ("res.d_e1.hi", "reserve_delta_vs_e1_ci_hi"), ("res.ece", "reserve_ece"), ("res.brier", "reserve_brier"),
                    ("res.nei", "reserve_nei_detection"), ("cv.nei_jrv", "cv_nei_detection_final_jrv"),
                    ("cv.nei_e1cal", "cv_nei_detection_e1_cal"), ("g1.selected", "g1_selected_inner_f1"),
                    ("g1.e1cal", "g1_e1_cal_inner_f1")):
        M(key, "S", h + [hk], "pct1" if "nei" in key else "f4")
    M("res.claims", "S", ["reserve", "claims"], "int")
    for n, k in (("FINAL_JRV", "jrv"), ("E1_CAL", "e1cal"), ("E1", "e1")):
        for f in range(5):
            M(f"{k}.cv.fold{f}", "S", ["cv", "per_fold_f1", n, f], "f4") if isinstance(
                load(SRC["S"])["cv"]["per_fold_f1"].get(n), list) else None
    for k in ("precision", "recall"):
        for n, kk in (("E1_CAL", "e1cal"), ("E1", "e1")):
            M(f"{kk}.res.{k}", "RM", ["comparators", "e1_tier2" if n == "E1_CAL" else "e1_frozen",
                                      "abstract_label_only", k], "f4")
    for k, src in (("lo", 0), ("hi", 1)):
        M(f"e1cal.res.ci_{k}", "S", ["reserve", "comparators", "E1_CAL", "ci95", "abstract_label_only", "ci95", src])
        M(f"e1.res.ci_{k}", "S", ["reserve", "comparators", "E1", "ci95", "abstract_label_only", "ci95", src])
    for c in ("single", "single_budget_matched", "agent", "without_reranking", "classical", "oracle"):
        for k in ("claim_macro_f1", "claim_accuracy", "coverage"):
            M(f"agent.{c}.{k}", "R", ["scifact", "verification", c, k], "pct2")
        M(f"agent.{c}.docs", "R", ["scifact", "verification", c, "mean_assessed_documents"], "raw")
    M("agent.n", "R", ["scifact", "verification", "agent", "n_claims"], "int")
    for short, name in (("bm", "agent_minus_single_budget_matched"), ("single", "agent_minus_single"),
                        ("bm_single", "single_budget_matched_minus_single"), ("oracle", "oracle_minus_single")):
        base = ["scifact", "paired_bootstrap", name]
        M(f"agent.d.{short}.point", "R", base + ["point_delta"])
        M(f"agent.d.{short}.lo", "R", base + ["paired_delta_ci95", 0])
        M(f"agent.d.{short}.hi", "R", base + ["paired_delta_ci95", 1])
    M("agent.budget.initial", "WF", ["Budget", "initial_docs"], "int", op="ast")
    M("agent.budget.max_docs", "WF", ["Budget", "max_docs"], "int", op="ast")
    M("agent.budget.pool", "WF", ["Budget", "candidate_pool"], "int", op="ast")
    M("agent.budget.max_rounds", "WF", ["Budget", "max_rounds"], "int", op="ast")
    M("agent.threshold", "R", ["training", "verifier", "threshold"], "raw")
    M("agent.stop.budget", "AR", ["agent", "trace", "stop_reasons", "document_budget"], "int")
    M("agent.stop.conflict", "AR", ["agent", "trace", "stop_reasons", "conflicting_model_signals"], "int")
    M("agent.answered", "AR", ["agent", "trace", "answered"], "int")
    M("agent.abstained", "AR", ["agent", "trace", "abstained"], "int")
    M("ig.steps", "R", ["scifact", "attributions", 0, "explanation", "integration_steps"], "int")
    M("iv.match", "IV", ["summary", "MATCH"], "int")
    M("iv.checks", "IV", ["summary", "checks"], "int")
    M("p3.ok", "AR", ["summary", "ok"], "int")
    M("p3.checks", "AR", ["summary", "checks"], "int")
    M("scr.C1", "SCR", ["candidates", "C1", "inner_f1"])
    M("scr.C2", "SCR", ["candidates", "C2", "inner_f1"])
    M("scr.C0", "C0", ["inner_f1"])
    M("scr.e1", "SCR", ["e1_frozen_inner_f1"])
    M("scr.e1cal", "SCR", ["e1_tier2_inner_f1"])
    M("cpu.max_logit_diff", "RI", ["cpu_reproduction", "max_abs_logit_diff"], "f4")
    M("cpu.argmax", "RI", ["cpu_reproduction", "argmax_agreement"], "raw")


# ------------------------------------------------------------------------------------------------- formatting
def fmt(v, f: str) -> str:
    if f == "int":
        return f"{int(v):,}"
    if f == "pct0":
        return f"{v * 100:.0f}%"
    if f == "pct1":
        return f"{v * 100:.1f}%"
    if f == "pct2":
        return f"{v * 100:.2f}%"
    if f == "sci":
        m, e = f"{v:.1e}".split("e")
        return f"{m.rstrip('0').rstrip('.')} × 10<sup>{int(e)}</sup>"
    if f in ("f2", "f3", "f4"):
        return f"{v:.{f[1]}f}".replace("-", "−")
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v)


TOKEN = re.compile(r"\{\{([a-zA-Z0-9_.]+)(?::([a-z0-9]+))?\}\}")


def resolve(text: str) -> str:
    def rep(m):
        key, f = m.group(1), m.group(2)
        if key not in metrics:
            raise KeyError(f"Unknown metric token {key!r}")
        f = f or metrics[key]["fmt"]
        return (f'<span class="num" data-k="{key}" data-f="{f}" tabindex="0">{fmt(metrics[key]["v"], f)}'
                f'<span class="badge rec" aria-hidden="true">R</span></span>')
    return TOKEN.sub(rep, text)


# ------------------------------------------------------------------------------------------------- snippets
SNIPPETS = {
    "aggregate": ("v3/src/final_jrv/decide.py", "aggregate_abstract"),
    "forward": ("v3/src/final_jrv/model.py", "JointVerifier.forward"),
    "loss": ("v3/src/final_jrv/losses.py", "joint_loss"),
    "encode": ("v3/src/final_jrv/data.py", "Encoder.encode"),
    "windows": ("v3/src/final_jrv/data.py", "Encoder.windows"),
    "bm25": ("src/papersentry/retrieval/index.py", "BM25"),
    "rrf": ("src/papersentry/retrieval/index.py", "reciprocal_rank_fusion"),
    "temperature": ("v3/src/final_jrv/calibrate.py", "fit_temperature"),
    "mined": ("v3/src/final_jrv/negatives.py", "mined_pools"),
    "counter_query": ("src/papersentry/agents/workflow.py", "counter_query"),
    "decision": ("src/papersentry/agents/workflow.py", "decision"),
    "budget": ("src/papersentry/agents/workflow.py", "Budget"),
    "ig": ("src/papersentry/explainability/attribution.py", "explain"),
    "tfidf": ("src/papersentry/models/classical.py", "LogisticBaseline.__init__"),
    "bilstm": ("src/papersentry/models/neural.py", "ContextBiLSTM"),
}


def snippet(rel: str, target: str) -> dict:
    text = path(rel).read_text(encoding="utf-8")
    tree = ast.parse(text)
    nodes, node = tree.body, None
    for part in target.split("."):
        node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        nodes = node.body
    start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
    lines = text.splitlines()[start - 1:node.end_lineno]
    sha(rel)
    return {"file": rel, "start": start, "end": node.end_lineno, "code": "\n".join(lines), "target": target}


# ------------------------------------------------------------------------------------------------- figures
FIGURES = {
    "std_dataset": ("artifacts/figures/standard/dataset.png", "STANDARD stage: dataset overview (original figure)."),
    "std_pubmed_confusion": ("artifacts/figures/standard/pubmed_confusion.png",
                             "STANDARD stage: PubMed confusion matrices (original figure)."),
    "std_training": ("artifacts/figures/standard/training.png", "STANDARD stage: training curves (original figure)."),
    "std_retrieval": ("artifacts/figures/standard/retrieval.png", "STANDARD stage: retrieval comparison (original figure)."),
    "std_calibration": ("artifacts/figures/standard/calibration.png", "STANDARD stage: calibration (original figure)."),
    "std_scifact_confusion": ("artifacts/figures/standard/scifact_confusion.png",
                              "STANDARD stage: SciFact claim-level confusion (original figure)."),
    "std_attribution": ("artifacts/figures/standard/attribution.png",
                        "STANDARD stage: Integrated Gradients attributions (original figure)."),
    "std_architecture": ("artifacts/figures/standard/architecture.png", "STANDARD stage: architecture (original figure)."),
}


def figure_set():
    out = {}
    for k, (rel, cap) in FIGURES.items():
        out[k] = {"src": rel, "sha256": sha(rel), "caption": cap, "mime": "image/png",
                  "data": base64.b64encode(path(rel).read_bytes()).decode()}
    for f in load(SRC["S"])["figures"]:
        stem = Path(f["file"]).stem
        rel = f"{RES}/final/figures/{stem}.png"
        key = {"confusion_cv": "fj_conf_cv", "confusion_reserve": "fj_conf_reserve", "learning_curves": "fj_learning",
               "nei_detection": "fj_nei", "per_class_f1": "fj_per_class", "prf_comparison": "fj_prf",
               "recall_at_k": "fj_recall", "reliability": "fj_reliability", "screening": "fj_screening",
               "threshold_grid": "fj_threshold", "architecture": "fj_architecture"}.get(stem, f"fj_{stem}")
        out[key] = {"src": rel, "sha256": sha(rel), "caption": "FINAL_JRV (original figure): " + f["caption"],
                    "mime": "image/png", "data": base64.b64encode(path(rel).read_bytes()).decode()}
    return out


# ------------------------------------------------------------------------------------------------- demo payloads
def gold_map(row):
    out = {}
    for doc, rats in row["evidence"].items():
        out[int(doc)] = {"label": rats[0]["label"], "sentences": sorted({s for r in rats for s in r["sentences"]})}
    return out


def cv_payload(pool, docs):
    """Saved outer-fold window scores (top-k per fold) for the threshold slider and claim journeys."""
    cv = load(SRC["CV"])
    folds_json = load("v3/protocol/folds_A.json")
    fold_of = {int(k): v for k, v in folds_json["fold_of"].items()}
    out, journeys_src = [], {}
    for f in cv["folds_completed"]:
        unit = f"{RUNS}/{cv['selected']}/fold-{f}/{SEED}"
        calib = load(f"{unit}/calib.json")
        rec = load(f"{unit}/metrics_outer.json")["abstract_label_only"]
        scores = load(f"{unit}/outer_scores.json")
        held = sorted(c for c, ff in fold_of.items() if ff == f)
        gold_total = sum(len(pool[c]["evidence"]) for c in held)
        seen: dict = {}
        entries = []
        for c, d, wins in scores:
            seen[c] = seen.get(c, 0) + 1
            if seen[c] > calib["k"]:
                continue
            g = gold_map(pool[c]).get(int(d))
            entries.append([c, d, [[w[0], *[round(x, 6) for x in w[1]], round(max(w[2]) if w[2] else 0.0, 6)]
                                   for w in wins], g["label"][0] if g else None])
        out.append({"fold": f, "k": calib["k"], "T": calib["temperature"], "tau_label": calib["tau_label"],
                    "tau_rat": calib["tau_rat"], "gold": gold_total, "entries": entries,
                    "recorded": {"f1": rec["f1"], "precision": rec["precision"], "recall": rec["recall"],
                                 "correct": rec["correct"], "predicted": rec["predicted"]},
                    "src": f"{unit}/outer_scores.json", "sha256": sha(f"{unit}/outer_scores.json"),
                    "calib_src": f"{unit}/calib.json"})
        journeys_src[f] = (unit, calib, scores, held)
    return out, journeys_src, fold_of


def journeys(pool, docs, jsrc):
    """Three fold-0 claims by fixed rule: lowest-id correct SUPPORT, lowest-id correct CONTRADICT, lowest-id error."""
    unit, calib, scores, held = jsrc[0]
    preds = {}
    for line in path(f"{unit}/predictions_outer.jsonl").read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        preds.setdefault(x["claim_id"], {})[x["doc_id"]] = x
    sha(f"{unit}/predictions_outer.jsonl")
    pools = load(f"{RUNS}/pools.json")
    by_claim: dict = {}
    for c, d, w in scores:
        by_claim.setdefault(c, []).append((d, w))
    picks, want = [], {"correct SUPPORT": None, "correct CONTRADICT": None, "error": None}
    for c in sorted(held):
        g = gold_map(pool[c])
        p = preds.get(c, {})
        directional = {d: x for d, x in p.items() if x["label"] != "NEI"}
        correct = [d for d, x in directional.items() if g.get(d, {}).get("label") == x["label"]]
        wrong = [d for d, x in directional.items() if g.get(d, {}).get("label") != x["label"]] or (
            [d for d in g if d not in directional])
        if correct and want["correct SUPPORT"] is None and directional[correct[0]]["label"] == "SUPPORT" and not wrong:
            want["correct SUPPORT"] = c
        elif correct and want["correct CONTRADICT"] is None and directional[correct[0]]["label"] == "CONTRADICT":
            want["correct CONTRADICT"] = c
        elif not correct and wrong and want["error"] is None and g:
            want["error"] = c
    for kind, c in want.items():
        if c is None:
            continue
        g = gold_map(pool[c])
        items = []
        for rank, (d, wins) in enumerate(by_claim[c][:calib["k"]], 1):
            dd = docs[int(d)]
            items.append({"rank": rank, "doc_id": d, "title": dd["title"], "sentences": dd["abstract"],
                          "windows": [{"offset": w[0], "logits": w[1], "rat": w[2]} for w in wins],
                          "pred": preds[c].get(d), "gold": g.get(int(d))})
        picks.append({"kind": kind, "claim_id": c, "claim": pool[c]["claim"], "fold": 0,
                      "pool_top20": pools[str(c)][:20], "gold_docs": {str(k): v for k, v in g.items()},
                      "gold_retrieved": [d for d in g if d in pools[str(c)][:calib["k"]]],
                      "k": calib["k"], "T": calib["temperature"], "tau_label": calib["tau_label"],
                      "tau_rat": calib["tau_rat"], "items": items})
    return picks


def agent_traces(docs):
    rows = [json.loads(x) for x in path(SRC["SCI"]).read_text(encoding="utf-8").splitlines() if x.strip()]
    sha(SRC["SCI"])
    chosen, rules = [], []
    def pick(rule, fn):
        for r in rows:
            if fn(r) and r["claim_id"] not in [c["claim_id"] for c in chosen]:
                chosen.append(r)
                rules.append(rule)
                return
    a = lambda r: r["conditions"]["agent"]  # noqa: E731
    pick("lowest-id claim answered correctly (directional) after 3 rounds",
         lambda r: a(r)["label"] != "NEI" and a(r)["label"] == r["gold_label"]
         and sum(s["action"] == "retrieve" for s in a(r)["action_trace"]) == 3)
    pick("lowest-id claim with a counter-evidence follow-up",
         lambda r: any(s["action"] == "plan_follow_up" and "contradictory" in s.get("reason", "")
                       for s in a(r)["action_trace"]))
    pick("lowest-id claim stopped on conflicting model signals",
         lambda r: a(r)["stop_reason"] == "conflicting_model_signals")
    out = []
    for rule, r in zip(rules, chosen):
        ag = a(r)
        ids = {d for s in ag["action_trace"] for d in (s.get("document_ids") or [])} | {
            int(x["doc_id"]) for s in ag["action_trace"] for x in (s.get("documents") or [])}
        out.append({"rule": rule, "claim_id": r["claim_id"], "claim": ag["claim"], "gold": r["gold_label"],
                    "label": ag["label"], "confidence": ag["confidence"], "stop_reason": ag["stop_reason"],
                    "assessed": ag["assessed_documents"], "abstained": ag["abstained"],
                    "single": r["conditions"]["single"]["label"],
                    "budget_matched": r["conditions"]["single_budget_matched"]["label"],
                    "trace": ag["action_trace"], "titles": {str(d): docs[int(d)]["title"] for d in ids if int(d) in docs}})
    return out


def attribution_payload():
    out = []
    for i, x in enumerate(load(SRC["R"])["scifact"]["attributions"]):
        e = x["explanation"]
        out.append({"claim_id": x["claim_id"], "gold": x["gold_label"], "prediction": x["prediction"],
                    "doc_id": x["doc_id"], "evidence_indices": x["evidence_indices"],
                    "target_logit": e["target_logit"], "baseline_logit": e["baseline_logit"],
                    "residual": e["completeness_residual"], "steps": e["integration_steps"],
                    "baseline": e["baseline"], "ig_drop": e["ig_deletion_logit_drop"],
                    "occ_drop": e["occlusion_deletion_logit_drop"], "random_drop": e["random_mean_logit_drop"],
                    "tokens": [[t["token"], t["segment"], round(t["integrated_gradients"], 5),
                                round(t["occlusion"], 5)] for t in e["tokens"]],
                    "src": SRC["R"], "ptr": ["scifact", "attributions", i]})
    return out


def rrf_payload(docs):
    """One STANDARD dev claim (rule: lowest claim id whose gold abstract is in both top-20 lists)."""
    rows = [json.loads(x) for x in path(SRC["SCI"]).read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in rows:
        gold = [int(d) for d in r["gold_evidence"]]
        b, dn = r["retrieval"]["bm25"]["ids"], r["retrieval"]["dense"]["ids"]
        if gold and all(g in b[:20] and g in dn[:20] for g in gold) and b.index(gold[0]) != dn.index(gold[0]):
            ids = set(b[:20]) | set(dn[:20])
            return {"claim_id": r["claim_id"], "claim": r["conditions"]["single"]["claim"], "gold": gold,
                    "bm25": b[:20], "dense": dn[:20], "hybrid": r["retrieval"].get("hybrid", {}).get("ids", [])[:20],
                    "titles": {str(d): docs[int(d)]["title"] for d in ids},
                    "rule": "lowest-id STANDARD dev claim whose gold abstract is in both top-20 lists at different ranks",
                    "src": SRC["SCI"]}
    return None


def curves_payload():
    units = []
    for cand, folds in (("C1", range(5)), ("C2", [0]), ("C0", [0])):
        for f in folds:
            rel = f"{RUNS}/{cand}/fold-{f}/{SEED}/report.json"
            if not path(rel).exists():
                continue
            r = load(rel)
            units.append({"name": f"{cand} fold {f}", "best_epoch": r["best_epoch"], "status": r["status"],
                          "src": rel, "history": [{k: h.get(k) for k in ("epoch", "train_loss", "train_label_loss",
                                                                         "train_rationale_loss", "f1", "val_nll")}
                                                  for h in r["history"]]})
    r = load(f"{RUNS}/FINAL_A/report.json")
    units.append({"name": "FINAL_A (Plan A, fixed epochs)", "best_epoch": r["best_epoch"], "status": r["status"],
                  "src": f"{RUNS}/FINAL_A/report.json",
                  "history": [{k: h.get(k) for k in ("epoch", "train_loss", "train_label_loss", "train_rationale_loss",
                                                     "f1", "val_nll")} for h in r["history"]]})
    pub = {}
    for m, v in load(SRC["R"])["training"].items():
        if m in ("bilstm_context", "bilstm_target", "scibert_context", "scibert_target", "verifier", "ranker"):
            pub[m] = [{k: h.get(k) for k in ("epoch", "train_loss", "validation_loss", "validation_macro_f1")}
                      for h in v["history"]]
    return {"final_jrv": units, "standard": pub, "standard_src": SRC["R"]}


def confusions():
    r = load(SRC["R"])["pubmed"]["models"]
    s = load(SRC["S"])["cv"]
    rm = load(SRC["RM"])["final"]["pairs"]
    out = {"pubmed": {m: {"labels": list(v["per_class"]), "matrix": v["confusion"], "src": SRC["R"],
                          "ptr": ["pubmed", "models", m, "confusion"]} for m, v in r.items()},
           "scifact_cv_final_jrv": {"labels": ["NEI", "SUPPORT", "CONTRADICT"],
                                    "matrix": s["pairs_FINAL_JRV"]["confusion_rows_gold_cols_pred"], "src": SRC["S"],
                                    "ptr": ["cv", "pairs_FINAL_JRV", "confusion_rows_gold_cols_pred"]},
           "scifact_cv_e1_cal": {"labels": ["NEI", "SUPPORT", "CONTRADICT"],
                                 "matrix": s["pairs_E1_CAL"]["confusion_rows_gold_cols_pred"], "src": SRC["S"],
                                 "ptr": ["cv", "pairs_E1_CAL", "confusion_rows_gold_cols_pred"]},
           "scifact_reserve_final_jrv": {"labels": ["NEI", "SUPPORT", "CONTRADICT"],
                                         "matrix": rm["confusion_rows_gold_cols_pred"], "src": SRC["RM"],
                                         "ptr": ["final", "pairs", "confusion_rows_gold_cols_pred"]}}
    return out


def eda_payload():
    d = load(SRC["R"])["data"]
    return {"pubmed": {k: d["pubmed_audit"][k]["role_counts"] for k in ("train", "validation", "final")},
            "scifact": d["scifact_audit"]["label_counts"], "src": SRC["R"]}


def main():
    register_metrics()
    from papersentry_v3.access import shared_corpus, training_pool

    pool = {r["id"]: r for r in training_pool()}
    docs = shared_corpus()
    cvdata, jsrc, _ = cv_payload(pool, docs)
    stations = []
    for i, s in enumerate(C.STATIONS, 1):
        st = {k: v for k, v in s.items()}
        st["n"] = i
        for k in ("narrative", "math", "why", "title"):
            if k in st:
                st[k] = resolve(st[k])
        st["snippets"] = s.get("snippets", [])
        st["figures"] = s.get("figures", [])
        stations.append(st)
    nodes = []
    for n in C.NODES:
        nn = dict(n)
        nn["role"] = resolve(nn["role"])
        nodes.append(nn)
    snippets = {k: snippet(*v) for k, v in SNIPPETS.items()}
    ri = load(SRC["RI"])
    data = {
        "meta": {"project": "PaperSentry", "student": "Mahmoud Maher", "registration": "231000814",
                 "course": "Natural Language Processing", "run_id": load(SRC["S"])["run_id"],
                 "built_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                 "summary_sha256": sha(SRC["S"])},
        "metrics": metrics, "sources": sources, "stations": stations, "nodes": nodes,
        "edges": [{"from": a, "to": b, "label": lab} for a, b, lab in C.EDGES], 
        "snippets": snippets,
        "figures": figure_set(),
        "demo": {"threshold": cvdata, "journeys": journeys(pool, docs, jsrc), "traces": agent_traces(docs),
                 "ig": attribution_payload(), "rrf": rrf_payload(docs), "curves": curves_payload(),
                 "confusions": confusions(), "eda": eda_payload(),
                 "tokenizer": ri["tokenizer"], "windowing": ri["windowing"], "attention": ri["attention"],
                 "embedding": ri["embedding"], "final_a_windows": ri["final_a_windows_on_window_demo"],
                 "cpu": ri["cpu_reproduction"], "facts": ri["model_facts"], "ri_src": SRC["RI"]},
    }
    tpl = HERE / "template"
    html = (tpl / "index.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("/*__CSS__*/", (tpl / "style.css").read_text(encoding="utf-8"))
    html = html.replace("/*__DATA__*/", payload)
    html = html.replace("/*__JS__*/", (tpl / "app.js").read_text(encoding="utf-8"))
    OUT_HTML.write_text(html, encoding="utf-8", newline="\n")
    OUT_COPY.write_text(html, encoding="utf-8", newline="\n")
    registry = {"built_utc": data["meta"]["built_utc"], "html": OUT_HTML.name,
                "html_sha256": hashlib.sha256(OUT_HTML.read_bytes()).hexdigest(), "bytes": OUT_HTML.stat().st_size,
                "metrics": metrics, "sources": sources,
                "figures": {k: {kk: vv for kk, vv in v.items() if kk != "data"} for k, v in data["figures"].items()},
                "snippets": {k: {kk: vv for kk, vv in v.items() if kk != "code"} for k, v in snippets.items()},
                "demo_sources": {"threshold": [{"fold": f["fold"], "src": f["src"], "sha256": f["sha256"]}
                                               for f in cvdata], "recorded_inference": SRC["RI"]}}
    OUT_DATA.write_text(json.dumps(registry, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"wrote {OUT_HTML.name}: {OUT_HTML.stat().st_size / 1e6:.2f} MB, {len(stations)} stations, "
          f"{len(nodes)} nodes, {len(metrics)} metrics, {len(data['figures'])} figures")


if __name__ == "__main__":
    main()
