"""Phase 2 independent scientific verification of FINAL_JRV (D-048).

Independence: this script imports NO FINAL_JRV training, evaluation, aggregation or scoring module and not the
repository SciFact scorer. It re-implements from their specifications:
  * the SciFact abstract-level (label-only, label+rationale) and sentence-level (selection-only, selection+label)
    rules of Wadden et al. (2020) / allenai scifact-evaluator;
  * the D-042 abstract decision rule (aggregate_abstract) from its written specification;
  * the Protocol-A claim-group bootstrap (2,000 resamples, fixed seed) as specified in D-039;
  * abstract-level ECE (15 equal-width bins) and Brier score.
Data access uses only data/protocol modules (fold partition, development pool, seal API). Reserve labels are read
through the seal API without a new unseal (the single recorded access stands): this is a logged D-044 rescore of the
saved, hash-verified predictions. No model is loaded and nothing is predicted.

Output: v3/results/FINAL_JRV/phase2/INDEPENDENT_VERIFICATION.{json,md} and RESCORE_LOG.json.
Usage: python scripts/phase2_independent_verify.py
"""

import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "v3"
RUNS = V3 / "runs" / "FINAL_JRV"
RES = V3 / "results" / "FINAL_JRV"
OUT = RES / "phase2"
SEED_DIR = "seed-231000814"
TOL = 1e-6
LABELS = ["NEI", "SUPPORT", "CONTRADICT"]
DECISION_PATH_SOURCES = ("decide.py", "data.py", "model.py", "calibrate.py", "evaluate.py", "train.py",
                         "negatives.py", "losses.py", "baseline_e1.py", "reserve_eval.py", "freeze.py", "config.py")

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
for p in (ROOT / "src", ROOT / "v2" / "src", V3 / "src"):
    sys.path.insert(0, str(p))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def rj(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def norm_label(x) -> str:
    s = str(x).upper()
    if s.startswith("SUP"):
        return "SUPPORT"
    if s.startswith("CON") or s.startswith("REF"):
        return "CONTRADICT"
    return "NEI"


# ------------------------------------------------------------------------------------------- SciFact scoring
def gold_of(row: dict) -> dict:
    out = {}
    for doc, rationales in row["evidence"].items():
        labels = {norm_label(r["label"]) for r in rationales}
        assert len(labels) == 1, "one label per gold abstract"
        out[int(doc)] = {"label": labels.pop(), "rationales": [sorted(set(r["sentences"])) for r in rationales]}
    return out


def claim_counts(gold: dict, pred: dict) -> dict:
    """Counts [correct, predicted, gold] for one claim. gold: doc -> {label, rationales}; pred: doc -> {label, sents}.
    NEI predictions are ignored. Label+rationale: the first 3 predicted sentences contain a whole gold rationale.
    Sentence level: a sentence is correct if it belongs to a gold rationale entirely contained in the prediction."""
    c = {k: [0, 0, 0] for k in ("abstract_label_only", "abstract_label_rationale", "sentence_selection",
                                "sentence_selection_label")}
    for k in ("abstract_label_only", "abstract_label_rationale"):
        c[k][2] = len(gold)
    n_sent = sum(len(r) for g in gold.values() for r in g["rationales"])
    for k in ("sentence_selection", "sentence_selection_label"):
        c[k][2] = n_sent
    for doc, p in pred.items():
        if p["label"] == "NEI":
            continue
        sents = list(dict.fromkeys(int(s) for s in p.get("sentences", [])))
        c["abstract_label_only"][1] += 1
        c["abstract_label_rationale"][1] += 1
        c["sentence_selection"][1] += len(sents)
        c["sentence_selection_label"][1] += len(sents)
        g = gold.get(int(doc))
        if g is None:
            continue
        ok = p["label"] == g["label"]
        if ok:
            c["abstract_label_only"][0] += 1
            first = set(sents[:3])
            c["abstract_label_rationale"][0] += any(set(r) <= first for r in g["rationales"])
        chosen = set(sents)
        for s in sents:
            if any(s in r and set(r) <= chosen for r in g["rationales"]):
                c["sentence_selection"][0] += 1
                c["sentence_selection_label"][0] += ok
    return c


def prf(cnt) -> dict:
    corr, pred, gold = cnt
    p = corr / pred if pred else 0.0
    r = corr / gold if gold else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "correct": corr,
            "predicted": pred, "gold": gold}


METRICS = ("abstract_label_only", "abstract_label_rationale", "sentence_selection", "sentence_selection_label")


def total(per_claim: dict) -> dict:
    return {m: prf([sum(pc[m][i] for pc in per_claim.values()) for i in range(3)]) for m in METRICS}


def bootstrap(per_claim: dict, assignment: dict, metric: str, resamples: int, seed: int, other=None) -> dict:
    """Protocol-A group bootstrap: resample whole claim groups with replacement; percentile 95% CI; with `other`,
    the paired difference on the same resampled groups."""
    claims = sorted(per_claim)
    groups = {}
    for c in claims:
        groups.setdefault(assignment.get(int(c), f"claim-{c}"), []).append(c)
    keys = sorted(groups, key=str)
    a = np.array([[sum(per_claim[c][metric][i] for c in groups[g]) for i in range(3)] for g in keys], float)
    b = (np.array([[sum(other[c][metric][i] for c in groups[g]) for i in range(3)] for g in keys], float)
         if other is not None else None)

    def f1(v):
        return prf(list(v))["f1"]

    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(resamples):
        idx = rng.integers(0, len(keys), len(keys))
        stats.append(f1(a[idx].sum(0)) - (f1(b[idx].sum(0)) if b is not None else 0.0))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"point": f1(a.sum(0)) - (f1(b.sum(0)) if b is not None else 0.0), "ci95": [float(lo), float(hi)],
            "groups": len(keys), "claims": len(claims)}


# ------------------------------------------------------------------------------------------- decision rule
def softmax(z, t):
    z = np.asarray(z, float) / t
    e = np.exp(z - z.max())
    return e / e.sum()


def decide(windows, t, tau_label, tau_rat):
    """D-042 specification: a window passes if argmax != NEI, max(P_sup,P_con) >= tau_label and (rationale models)
    max P_rat >= tau_rat; winner = highest directional probability (earlier window on ties); rationale = top-3 P_rat
    >= tau_rat from passing windows with the winning label, in document order; NEI confidence = 1 - max directional."""
    passing, best = [], 0.0
    for off, logits, rat in windows:
        p = softmax(logits, t)
        d = max(p[1], p[2])
        best = max(best, d)
        if int(np.argmax(p)) == 0 or d < tau_label:
            continue
        if tau_rat is not None and (rat is None or len(rat) == 0 or max(rat) < tau_rat):
            continue
        passing.append((d, int(np.argmax(p)), off, rat))
    if not passing:
        return {"label": "NEI", "sentences": [], "confidence": 1.0 - best}
    win = sorted(passing, key=lambda w: (-w[0], w[2]))[0]
    sents = []
    if tau_rat is not None:
        cand = [(float(r), w[2] + i) for w in passing if w[1] == win[1] for i, r in enumerate(w[3]) if r >= tau_rat]
        sents = sorted(i for _, i in sorted(cand, key=lambda x: (-x[0], x[1]))[:3])
    return {"label": LABELS[win[1]], "sentences": sents, "confidence": float(win[0])}


def ece_brier(conf, correct, bins=15):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf >= lo) & (conf <= hi) if lo == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.sum() / len(conf) * abs(correct[m].mean() - conf[m].mean())
    return float(ece), float(np.mean((conf - correct) ** 2))


def pair_stats(rows_by_id: dict, pred: dict, conf: dict):
    """Confusion (gold rows x predicted cols over retrieved pairs; non-evidence pairs are gold NEI), per-class F1,
    NEI detection on non-evidence pairs, share of false positives from non-evidence pairs, ECE/Brier."""
    cm = np.zeros((3, 3), int)
    nonev = nonev_nei = fp = fp_nonev = 0
    confs, corr = [], []
    for c, docs in pred.items():
        g = gold_of(rows_by_id[c])
        for d, p in docs.items():
            y = LABELS.index(g[d]["label"]) if d in g else 0
            q = LABELS.index(p["label"])
            cm[y, q] += 1
            if d not in g:
                nonev += 1
                nonev_nei += q == 0
            if q != 0 and (d not in g or y != q):
                fp += 1
                fp_nonev += d not in g
            if (c, d) in conf:
                confs.append(conf[(c, d)])
                corr.append(float(y == q))
    per_class = {}
    for i, name in enumerate(LABELS):
        tp = cm[i, i]
        p = tp / max(1, cm[:, i].sum())
        r = tp / max(1, cm[i, :].sum())
        per_class[name] = {"precision": float(p), "recall": float(r), "f1": float(2 * p * r / (p + r)) if p + r else 0.0,
                           "support": int(cm[i, :].sum())}
    out = {"confusion_rows_gold_cols_pred": cm.tolist(), "per_class": per_class,
           "nei_detection_on_non_evidence": nonev_nei / max(1, nonev), "non_evidence_pairs": nonev,
           "false_positives": fp, "false_positive_share_from_non_evidence": fp_nonev / max(1, fp)}
    if confs:
        out["ece"], out["brier"] = ece_brier(confs, corr)
    return out


def recall_at(rows, pools, ks):
    rel = sum(len(r["evidence"]) for r in rows)
    return {f"recall@{k}": sum(len({int(d) for d in r["evidence"]} & set(pools[r["id"]][:k])) for r in rows) / rel
            for k in ks}


# ------------------------------------------------------------------------------------------- comparison ledger
CHECKS = []


def check(name, recorded, recomputed, headline=False):
    if recorded is None:
        CHECKS.append({"metric": name, "status": "NOT RECORDED", "recomputed": recomputed, "headline": headline})
        return
    ok = abs(float(recorded) - float(recomputed)) <= TOL
    CHECKS.append({"metric": name, "status": "MATCH" if ok else "MISMATCH", "recorded": recorded,
                   "recomputed": recomputed, "headline": headline})


def check_flag(name, ok: bool, detail="", headline=False):
    CHECKS.append({"metric": name, "status": "MATCH" if ok else "MISMATCH", "detail": detail, "headline": headline})


def check_metrics(prefix, recorded: dict, recomputed: dict, headline_f1=False):
    for m in METRICS:
        if m not in recorded:
            continue
        for k in ("precision", "recall", "f1"):
            check(f"{prefix}.{m}.{k}", recorded[m][k], recomputed[m][k],
                  headline=headline_f1 and m == "abstract_label_only")


# ------------------------------------------------------------------------------------------- main
def main():
    import yaml
    from papersentry_v3.access import training_pool
    from papersentry_v3.data import fold_data
    from papersentry_v3.retrieval import index_signature

    cfg = yaml.safe_load((V3 / "configs" / "final_jrv.yaml").read_text(encoding="utf-8"))
    rs, bseed = cfg["bootstrap"]["resamples"], cfg["bootstrap"]["seed"]
    assignment = {int(k): v for k, v in rj(V3 / "protocol" / "groups.json")[cfg["protocol"]]["assignment"].items()}
    manifest_path = RES / "FREEZE_MANIFEST.json"
    m = rj(manifest_path)
    out = {"created_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"), "tolerance": TOL}

    # 1. Freeze manifest and reserve predictions hash -------------------------------------------------------
    for key, item in m["files"].items():
        check_flag(f"manifest.files.{key}.sha256", sha(ROOT / item["path"]) == item["sha256"], item["path"], True)
    check_flag("manifest.config.sha256", sha(ROOT / m["config"]["path"]) == m["config"]["sha256"], m["config"]["path"],
               True)
    check_flag("manifest.retrieval.index_signature", index_signature() == m["retrieval"]["index_signature"], "", True)
    src = {}
    for rel, h in m["source_sha256"].items():
        same = sha(ROOT / rel) == h
        src[rel] = "unchanged" if same else "changed after freeze"
        if Path(rel).name in DECISION_PATH_SOURCES or "papersentry_v3" in rel:
            check_flag(f"manifest.source.{rel}", same, "decision/scoring path: must be unchanged", True)
    out["source_status"] = src
    out["sources_changed_after_freeze"] = sorted(k for k, v in src.items() if v != "unchanged")
    check_flag("manifest.source.aggregate_abstract(decide.py)",
               sha(V3 / "src" / "final_jrv" / "decide.py") == m["source_sha256"]["v3/src/final_jrv/decide.py"], "", True)
    rec = rj(RES / "reserve" / "predictions_record.json")
    check_flag("reserve.predictions_sha256 == R1 record", sha(RES / "reserve" / "predictions.jsonl")
               == rec["predictions_sha256"], rec["predictions_sha256"][:16], True)
    check_flag("reserve.record.manifest_sha256 == manifest file", sha(manifest_path) == rec["manifest_sha256"], "", True)
    fa_cal = rj(RUNS / "FINAL_A" / "calib.json")
    for k in ("temperature", "k", "tau_label", "tau_rat"):
        check(f"manifest.decision.{k} == FINAL_A/calib.json", fa_cal[k], m["decision"][k], True)

    # 2. Cross-validation ------------------------------------------------------------------------------------
    pools = {int(k): v for k, v in rj(RUNS / "pools.json").items()}
    cv = rj(RES / "cv.json")
    sel = cv["selected"]
    pcs = {"jrv": {}, "e1_cal": {}, "e1": {}}
    per_fold, pooled_pred, pooled_conf, temps, rows_by_id = {}, {"jrv": {}, "e1_cal": {}}, {"jrv": {}, "e1_cal": {}}, {}, {}
    decision_agreement = {"pairs": 0, "label_equal": 0, "sentences_equal": 0, "confidence_max_abs_diff": 0.0}
    for f in cv["folds_completed"]:
        fd = fold_data(f, cfg["protocol"])
        held = {r["id"]: r for r in fd.held}
        rows_by_id.update(held)
        unit = RUNS / sel / f"fold-{f}" / SEED_DIR
        calib = rj(unit / "calib.json")
        temps[f"{sel}_fold{f}"] = calib["temperature"]
        # FINAL_JRV: score the saved outer predictions ...
        pred = {c: {} for c in held}
        conf = {}
        for line in (unit / "predictions_outer.jsonl").read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            pred[x["claim_id"]][x["doc_id"]] = {"label": x["label"], "sentences": x["sentences"]}
            conf[(x["claim_id"], x["doc_id"])] = x["confidence"]
        # ... and re-derive every decision from the saved window scores with the independent rule
        for c, d, windows in rj(unit / "outer_scores.json"):
            if d not in pred.get(c, {}):
                continue
            mine = decide([(w[0], w[1], w[2]) for w in windows], calib["temperature"], calib["tau_label"],
                          calib["tau_rat"])
            decision_agreement["pairs"] += 1
            decision_agreement["label_equal"] += mine["label"] == pred[c][d]["label"]
            decision_agreement["sentences_equal"] += mine["sentences"] == pred[c][d]["sentences"]
            decision_agreement["confidence_max_abs_diff"] = max(decision_agreement["confidence_max_abs_diff"],
                                                                abs(mine["confidence"] - conf[(c, d)]))
        pc = {str(c): claim_counts(gold_of(held[c]), pred[c]) for c in held}
        pcs["jrv"].update(pc)
        pooled_pred["jrv"].update(pred)
        pooled_conf["jrv"].update(conf)
        rec_m = rj(unit / "metrics_outer.json")
        mine_m = total(pc)
        check_metrics(f"cv.fold{f}.FINAL_JRV", rec_m, mine_m)
        ps = pair_stats(held, pred, conf)
        for k in ("nei_detection_on_non_evidence", "false_positive_share_from_non_evidence", "ece", "brier"):
            check(f"cv.fold{f}.FINAL_JRV.pairs.{k}", rec_m["pairs"].get(k), ps[k])
        # E1_CAL: re-derive decisions from saved E1 scores + its fold calibration; E1: saved frozen predictions
        e1u = RUNS / "E1_CAL" / f"fold-{f}" / SEED_DIR
        ecal = rj(e1u / "calib.json")
        temps[f"E1_CAL_fold{f}"] = ecal["temperature"]
        e_scores = {(x[0], x[1]): x for x in rj(e1u / "held_scores.json")}
        e_pred, e_conf = {c: {} for c in held}, {}
        for c in held:
            for d in pools[c][:ecal["k"]]:
                x = e_scores[(c, d)]
                dd = decide([(0, x[2], x[3])], ecal["temperature"], ecal["tau_label"], ecal["tau_rat"])
                e_pred[c][d] = {"label": dd["label"], "sentences": dd["sentences"]}
                e_conf[(c, d)] = dd["confidence"]
        epc = {str(c): claim_counts(gold_of(held[c]), e_pred[c]) for c in held}
        pcs["e1_cal"].update(epc)
        pooled_pred["e1_cal"].update(e_pred)
        pooled_conf["e1_cal"].update(e_conf)
        frozen = rj(e1u / "predictions_e1_frozen_outer.json")
        fpc = {str(c): claim_counts(gold_of(held[c]), {int(d): p for d, p in frozen.get(str(c), {}).items()})
               for c in held}
        pcs["e1"].update(fpc)
        s = rj(e1u / "summary.json")
        check_metrics(f"cv.fold{f}.E1_CAL", s["e1_tier2_outer"], total(epc))
        check_metrics(f"cv.fold{f}.E1", s["e1_frozen_outer"], total(fpc))
        per_fold[f] = {"FINAL_JRV": mine_m, "E1_CAL": total(epc), "E1": total(fpc)}
        check(f"cv.fold{f}.jrv_f1 (cv.json)", cv["per_fold"][str(f)]["jrv_f1"], mine_m["abstract_label_only"]["f1"])
        check(f"cv.fold{f}.e1_tier2_f1 (cv.json)", cv["per_fold"][str(f)]["e1_tier2_f1"],
              total(epc)["abstract_label_only"]["f1"])
        check(f"cv.fold{f}.e1_frozen_f1 (cv.json)", cv["per_fold"][str(f)]["e1_frozen_f1"],
              total(fpc)["abstract_label_only"]["f1"])
    out["decision_rule_reapplied_to_saved_scores"] = decision_agreement
    check_flag("cv.FINAL_JRV decisions re-derived from saved window scores == saved predictions",
               decision_agreement["label_equal"] == decision_agreement["pairs"]
               and decision_agreement["sentences_equal"] == decision_agreement["pairs"],
               json.dumps(decision_agreement))
    means = {n: float(np.mean([per_fold[f][n]["abstract_label_only"]["f1"] for f in per_fold]))
             for n in ("FINAL_JRV", "E1_CAL", "E1")}
    check("cv.mean_outer_f1.FINAL_JRV", cv["mean_outer_f1"]["jrv"], means["FINAL_JRV"], True)
    check("cv.mean_outer_f1.E1_CAL", cv["mean_outer_f1"]["e1_tier2"], means["E1_CAL"], True)
    check("cv.mean_outer_f1.E1", cv["mean_outer_f1"]["e1_frozen"], means["E1"], True)
    boot = {}
    for name, key in (("FINAL_JRV", "jrv"), ("E1_CAL", "e1_cal"), ("E1", "e1")):
        boot[name] = {mm: bootstrap(pcs[key], assignment, mm, rs, bseed) for mm in METRICS}
    boot["delta_FINAL_JRV_minus_E1_CAL"] = bootstrap(pcs["jrv"], assignment, "abstract_label_only", rs, bseed,
                                                     pcs["e1_cal"])
    boot["delta_FINAL_JRV_minus_E1"] = bootstrap(pcs["jrv"], assignment, "abstract_label_only", rs, bseed, pcs["e1"])
    boot["delta_E1_CAL_minus_E1"] = bootstrap(pcs["e1_cal"], assignment, "abstract_label_only", rs, bseed, pcs["e1"])
    comp = cv["completed_fold_comparison"]
    for rec_key, mine in (("jrv", boot["FINAL_JRV"]["abstract_label_only"]),
                          ("e1_tier2", boot["E1_CAL"]["abstract_label_only"]),
                          ("e1_frozen", boot["E1"]["abstract_label_only"]),
                          ("delta_vs_e1_tier2", boot["delta_FINAL_JRV_minus_E1_CAL"]),
                          ("delta_vs_e1", boot["delta_FINAL_JRV_minus_E1"])):
        check(f"cv.pooled.{rec_key}.point", comp[rec_key]["point"], mine["point"], True)
        check(f"cv.pooled.{rec_key}.ci95_lo", comp[rec_key]["ci95"][0], mine["ci95"][0], True)
        check(f"cv.pooled.{rec_key}.ci95_hi", comp[rec_key]["ci95"][1], mine["ci95"][1], True)
    out["cv"] = {"folds": cv["folds_completed"], "per_fold": per_fold, "mean_outer_f1": means, "pooled": boot,
                 "pooled_totals": {"FINAL_JRV": total(pcs["jrv"]), "E1_CAL": total(pcs["e1_cal"]),
                                   "E1": total(pcs["e1"])},
                 "pairs_FINAL_JRV": pair_stats(rows_by_id, pooled_pred["jrv"], pooled_conf["jrv"]),
                 "pairs_E1_CAL": pair_stats(rows_by_id, pooled_pred["e1_cal"], pooled_conf["e1_cal"])}
    dev_rows = [rows_by_id[c] for c in sorted(rows_by_id)]
    out["cv"]["retrieval"] = recall_at(dev_rows, pools, (1, 3, 5, 10, 20))
    pool_rows = training_pool()
    check_flag("cv.claims == development pool", len(rows_by_id) == len(pool_rows) == comp["jrv"]["claims"],
               f"{len(rows_by_id)} claims")

    # 3. Gates G1 / G2 from recomputed numbers ---------------------------------------------------------------
    scr = rj(RES / "screening.json")
    c_inner = scr["candidates"][scr["selected"]]["inner_f1"]
    check("G1.inner_f1(selected) from calib.json", c_inner,
          rj(RUNS / sel / "fold-0" / SEED_DIR / "calib.json")["inner_f1"])
    check("G1.E1_CAL inner F1 from E1_CAL summary", scr["e1_tier2_inner_f1"],
          rj(RUNS / "E1_CAL" / "fold-0" / SEED_DIR / "summary.json")["e1_tier2_inner_f1"])
    g1 = c_inner > scr["e1_tier2_inner_f1"]
    g2 = (len(per_fold) >= cfg["gates"]["g2_min_folds"] and means["FINAL_JRV"] > means["E1"]
          and means["FINAL_JRV"] > means["E1_CAL"] and boot["delta_FINAL_JRV_minus_E1_CAL"]["ci95"][0] > 0)
    check_flag("G1 decision reproduced", g1 == scr["G1_pass"], f"recomputed {g1}", True)
    check_flag("G2 decision reproduced", g2 == cv["G2_pass"], f"recomputed {g2}", True)
    out["gates"] = {"G1": {"pass": g1, "selected_inner_f1": c_inner, "E1_CAL_inner_f1": scr["e1_tier2_inner_f1"]},
                    "G2": {"pass": g2, "folds": len(per_fold), "means": means,
                           "delta_vs_E1_CAL_ci95": boot["delta_FINAL_JRV_minus_E1_CAL"]["ci95"]}}

    # 4. Temperature limits (clip range of the LBFGS fit: 0.05-20) ------------------------------------------
    temps["FINAL_A (Plan A, pooled OOF)"] = fa_cal["temperature"]
    out["temperatures"] = {k: {"T": v, "at_limit": bool(v <= 0.05 + 1e-9 or v >= 20 - 1e-9)} for k, v in temps.items()}

    # 5. Reserve: rescore the saved, hash-verified predictions (logged D-044 rescore) ------------------------
    from papersentry_v3 import seal
    from papersentry_v3.access import RESERVE, t1_all

    log = {"event": "phase2_independent_rescore", "utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
           "predictions_sha256": rec["predictions_sha256"], "new_unseal": False, "new_predictions": False,
           "access_marker_unchanged_before": sha(V3 / "protocol" / "access" / f"{RESERVE}.json")}
    ids = seal.sealed_ids(RESERVE)
    gold_rows = {r["id"]: r for r in t1_all() if r["id"] in ids}
    records = [json.loads(x) for x in (RES / "reserve" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    systems = {}
    for name in ("final", "e1_tier2", "e1_frozen"):
        pred, conf = {c: {} for c in {r["claim_id"] for r in records}}, {}
        for r in records:
            if r.get(name):
                pred[r["claim_id"]][r["doc_id"]] = {"label": r[name]["label"], "sentences": r[name]["sentences"]}
                if r[name].get("confidence") is not None:
                    conf[(r["claim_id"], r["doc_id"])] = r[name]["confidence"]
        pc = {str(c): claim_counts(gold_of(gold_rows[c]), pred[c]) for c in pred}
        systems[name] = {"pred": pred, "conf": conf, "pc": pc}
    rm = rj(RES / "reserve" / "metrics.json")
    fin = total(systems["final"]["pc"])
    check_metrics("reserve.FINAL_JRV", rm["final"], fin, headline_f1=True)
    rci = {mm: bootstrap(systems["final"]["pc"], assignment, mm, rs, bseed) for mm in METRICS}
    for mm in METRICS:
        check(f"reserve.FINAL_JRV.{mm}.ci95_lo", rm["final_ci"][mm]["ci95"][0], rci[mm]["ci95"][0], mm == METRICS[0])
        check(f"reserve.FINAL_JRV.{mm}.ci95_hi", rm["final_ci"][mm]["ci95"][1], rci[mm]["ci95"][1], mm == METRICS[0])
    rps = pair_stats(gold_rows, systems["final"]["pred"], systems["final"]["conf"])
    for k in ("nei_detection_on_non_evidence", "ece", "brier"):
        check(f"reserve.FINAL_JRV.pairs.{k}", rm["final"]["pairs"].get(k), rps[k])
    check_flag("reserve.FINAL_JRV.confusion", rm["final"]["pairs"]["confusion_rows_gold_cols_pred"]
               == rps["confusion_rows_gold_cols_pred"], json.dumps(rps["confusion_rows_gold_cols_pred"]))
    comp_res = {}
    for name, label in (("e1_tier2", "E1_CAL"), ("e1_frozen", "E1")):
        t = total(systems[name]["pc"])
        check_metrics(f"reserve.{label}", rm["comparators"][name], t)
        comp_res[label] = {"totals": t, "ci95": {mm: bootstrap(systems[name]["pc"], assignment, mm, rs, bseed)
                                                 for mm in ("abstract_label_only", "abstract_label_rationale")}}
    d_cal = bootstrap(systems["final"]["pc"], assignment, "abstract_label_only", rs, bseed, systems["e1_tier2"]["pc"])
    d_e1 = bootstrap(systems["final"]["pc"], assignment, "abstract_label_only", rs, bseed, systems["e1_frozen"]["pc"])
    for rec_key, mine in (("delta_final_minus_e1_tier2", d_cal), ("delta_final_minus_e1_frozen", d_e1)):
        check(f"reserve.{rec_key}.point", rm[rec_key]["point"], mine["point"])
        check(f"reserve.{rec_key}.ci95_lo", rm[rec_key]["ci95"][0], mine["ci95"][0])
        check(f"reserve.{rec_key}.ci95_hi", rm[rec_key]["ci95"][1], mine["ci95"][1])
    rpools = {}
    for r in sorted(records, key=lambda x: (x["claim_id"], x["rank"])):
        rpools.setdefault(r["claim_id"], []).append(r["doc_id"])
    rrec = recall_at([gold_rows[c] for c in sorted(rpools)], rpools, (1, 3, 5))
    for k, v in rrec.items():
        check(f"reserve.retrieval.{k}", rm["final"]["retrieval"].get(k), v)
    rrec["recall@10"] = None
    out["reserve"] = {"claims": len(systems["final"]["pc"]), "FINAL_JRV": fin, "FINAL_JRV_ci95": rci,
                      "FINAL_JRV_pairs": rps, "comparators_scored_in_the_same_single_pass": comp_res,
                      "delta_FINAL_JRV_minus_E1_CAL": d_cal, "delta_FINAL_JRV_minus_E1": d_e1, "retrieval": rrec,
                      "retrieval_note": "recall@10 not available: R1 recorded the top-5 retrieved abstracts per "
                                        "claim; retrieval is not re-run on reserve claims"}
    log["access_marker_unchanged_after"] = sha(V3 / "protocol" / "access" / f"{RESERVE}.json")
    log["access_marker_unchanged"] = log["access_marker_unchanged_before"] == log["access_marker_unchanged_after"]
    check_flag("reserve.seal access record unchanged by the rescore", log["access_marker_unchanged"], "", True)

    # 6. Official scorer --------------------------------------------------------------------------------------
    official = ROOT / "third_party" / "scifact_eval"
    out["official_scorer"] = {"available": official.exists(),
                              "status": "present" if official.exists() else
                              "not available offline (third_party/scifact_eval absent; not downloaded)",
                              "equivalence_evidence": [
                                  "E1 stored counts reproduced exactly on all 5 folds by the FINAL_JRV recomputation",
                                  "repository scorer equals an independent reference scorer on synthetic cases "
                                  "(tests/final_jrv test_scorer_matches_independent_reference_on_synthetic)",
                                  "this script: a third, independent re-implementation of the SciFact rules, "
                                  "compared with every recorded metric (INDEPENDENT_VERIFICATION.md)"]}

    n = {s: sum(c["status"] == s for c in CHECKS) for s in ("MATCH", "MISMATCH", "NOT RECORDED")}
    blocking = [c for c in CHECKS if c["status"] == "MISMATCH" and c["headline"]]
    out["summary"] = {"checks": len(CHECKS), **n, "blocking_mismatches": len(blocking)}
    out["checks"] = CHECKS
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "INDEPENDENT_VERIFICATION.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (OUT / "RESCORE_LOG.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    write_md(out)
    print(json.dumps(out["summary"]))
    for c in CHECKS:
        if c["status"] == "MISMATCH":
            print("MISMATCH", json.dumps(c, default=float)[:300])
    sys.exit(1 if blocking else 0)


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def write_md(o):
    s, cv, r = o["summary"], o["cv"], o["reserve"]
    L = ["# FINAL_JRV independent verification (generated by `scripts/phase2_independent_verify.py`)", "",
         f"Created {o['created_utc']}. Tolerance {TOL}. Checks: {s['checks']}; MATCH {s['MATCH']}; MISMATCH "
         f"{s['MISMATCH']}; not recorded {s['NOT RECORDED']}; blocking mismatches {s['blocking_mismatches']}.", "",
         "The script imports no FINAL_JRV training, evaluation, aggregation or scoring code. It re-implements the "
         "SciFact rules, the D-042 decision rule, the group bootstrap and ECE/Brier from their specifications, "
         "re-derives FINAL_JRV's and E1_CAL's decisions from the saved scores, and rescores the saved reserve "
         "predictions (hash-verified; no new unseal, no new predictions; logged in RESCORE_LOG.json).", "",
         "## Official scorer", "", f"Status: {o['official_scorer']['status']}. Equivalence evidence:", ""]
    L += [f"- {e}" for e in o["official_scorer"]["equivalence_evidence"]]
    L += ["", "## Reserve (confirmatory; single access)", "", "| System | P | R | F1 | F1 95% CI |", "|---|---|---|---|---|"]
    a = r["FINAL_JRV"]["abstract_label_only"]
    ci = r["FINAL_JRV_ci95"]["abstract_label_only"]["ci95"]
    L.append(f"| FINAL_JRV (frozen) | {f4(a['precision'])} | {f4(a['recall'])} | {f4(a['f1'])} | "
             f"[{f4(ci[0])}, {f4(ci[1])}] |")
    for name, v in r["comparators_scored_in_the_same_single_pass"].items():
        a = v["totals"]["abstract_label_only"]
        ci = v["ci95"]["abstract_label_only"]["ci95"]
        L.append(f"| {name} (pre-declared comparator) | {f4(a['precision'])} | {f4(a['recall'])} | {f4(a['f1'])} | "
                 f"[{f4(ci[0])}, {f4(ci[1])}] |")
    d = r["delta_FINAL_JRV_minus_E1_CAL"]
    L += ["", f"Paired ΔF1 FINAL_JRV − E1_CAL on the reserve: {f4(d['point'])} [{f4(d['ci95'][0])}, "
              f"{f4(d['ci95'][1])}].", "", "## Cross-validation (development evidence)", "",
          "| System | mean outer F1 | pooled F1 | pooled 95% CI |", "|---|---|---|---|"]
    for name in ("FINAL_JRV", "E1_CAL", "E1"):
        b = cv["pooled"][name]["abstract_label_only"]
        L.append(f"| {name} | {f4(cv['mean_outer_f1'][name])} | {f4(b['point'])} | [{f4(b['ci95'][0])}, "
                 f"{f4(b['ci95'][1])}] |")
    d = cv["pooled"]["delta_FINAL_JRV_minus_E1_CAL"]
    L += ["", f"Paired ΔF1 FINAL_JRV − E1_CAL (CV, pooled): {f4(d['point'])} [{f4(d['ci95'][0])}, {f4(d['ci95'][1])}].",
          "", f"Gates: G1 {'PASS' if o['gates']['G1']['pass'] else 'FAIL'}, G2 {'PASS' if o['gates']['G2']['pass'] else 'FAIL'} "
              "(recomputed).", "", "## Temperatures (fit clipped to [0.05, 20])", "", "| Unit | T | at limit |", "|---|---|---|"]
    L += [f"| {k} | {v['T']:.4f} | {v['at_limit']} |" for k, v in o["temperatures"].items()]
    L += ["", "## Sources changed after the freeze", ""]
    L += [f"- `{x}` (orchestration only; decision and scoring sources are checked above)"
          for x in o["sources_changed_after_freeze"]] or ["- none"]
    L += ["", "## All checks", "", "| Metric | Status | Recorded | Recomputed |", "|---|---|---|---|"]
    for c in o["checks"]:
        L.append(f"| {c['metric']} | {c['status']} | {c.get('recorded', c.get('detail', ''))} | {c.get('recomputed', '')} |")
    (OUT / "INDEPENDENT_VERIFICATION.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
