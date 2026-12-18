"""Aggregate v3/runs/E1_audit/unit_*.json into v3/docs/E1_results_audit_stats.json (counts and rates only).

Estimates follow D-033: per seed, pool the 5 outer folds (each pool claim held out once), then mean +- SD
over the 3 seeds. No claim IDs, document IDs or text are written.
"""

import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "v3" / "runs" / "E1_audit"
OUT = ROOT / "v3" / "docs" / "E1_results_audit_stats.json"
SEEDS = (231000814, 231000815, 231000816)


def f1(c, p, g):
    pr, rc = (c / p if p else 0.0), (c / g if g else 0.0)
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def ms(values):
    a = np.asarray(values, dtype=float)
    return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0,
            "per_seed": [round(float(x), 4) for x in a]}


def main():
    units = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted(glob.glob(str(AUDIT / "unit_*.json")))]
    by_seed = {s: [u for u in units if u["seed"] == s] for s in SEEDS}
    assert all(len(v) == 5 for v in by_seed.values()), "expected 5 folds per seed"
    index = json.loads((AUDIT / "audit_index.json").read_text(encoding="utf-8"))
    out = {"units": len(units), "estimator": "pooled over 5 outer folds per seed; mean +- SD over 3 seeds (D-033)"}

    out["integrity"] = {k: sum(u["integrity"][k] for u in units) for k in units[0]["integrity"] if k != "smoke"}
    out["integrity"]["smoke_units"] = sum(u["integrity"]["smoke"] for u in units)
    out["scorer_agreement_units"] = {c: sum(u["scorer_agreement"][c] for u in units) for c in units[0]["scorer_agreement"]}
    exact = 0
    total = 0
    for u in units:
        for cond, metrics in u["reproduction"].items():
            for m, v in metrics.items():
                if m == "documents_identical":
                    exact += v
                    total += 1
                else:
                    exact += v["stored"] == v["recomputed"]
                    total += 1
    out["reproduction_exact_checks"] = [exact, total]

    def pooled(getter):
        vals = {"precision": [], "recall": [], "f1": []}
        for s in SEEDS:
            c = p = g = 0
            for u in by_seed[s]:
                ci, pi, gi = getter(u)[:3]
                c, p, g = c + ci, p + pi, g + gi
            pr, rc, f = f1(c, p, g)
            vals["precision"].append(pr)
            vals["recall"].append(rc)
            vals["f1"].append(f)
        return {k: ms(v) for k, v in vals.items()}

    out["pipeline"] = {}
    for cond in ("hybrid", "hybrid_reranked", "oracle_documents"):
        out["pipeline"][cond] = {m: pooled(lambda u, c=cond, m=m: u["reproduction"][c][m]["recomputed"])
                                 for m in ("abstract_label_only", "abstract_label_rationale", "sentence_selection",
                                           "sentence_selection_label")}
    out["oracle_evidence_label_only"] = pooled(lambda u: u["oracle_evidence"])
    out["oracle_evidence_docs_with_ranker_rationale_label_only"] = pooled(
        lambda u: u["oracle_evidence_docs_ranker_rationale"])

    out["retrieval"] = {}
    for key in units[0]["retrieval"]:
        per_seed = []
        for s in SEEDS:
            hit = sum(u["retrieval"][key][0] for u in by_seed[s])
            n = sum(u["retrieval"][key][1] for u in by_seed[s])
            per_seed.append(hit / n)
        out["retrieval"][key] = ms(per_seed)
    out["retrieval"]["note"] = "retrieval is seed-independent; SD is 0 by construction"

    for name in ("false_positives", "false_negatives"):
        per_seed = {s: Counter() for s in SEEDS}
        for s in SEEDS:
            for u in by_seed[s]:
                per_seed[s].update(u[name])
        keys = sorted(set().union(*per_seed.values()))
        totals = {s: sum(per_seed[s].values()) for s in SEEDS}
        out[name] = {k: {"count_mean": round(float(np.mean([per_seed[s][k] for s in SEEDS])), 1),
                         "share": ms([per_seed[s][k] / totals[s] for s in SEEDS])} for k in keys}
        out[name]["total_mean"] = round(float(np.mean(list(totals.values()))), 1)

    out["per_class_abstract_hybrid"] = {}
    for lab in ("SUPPORT", "CONTRADICT"):
        out["per_class_abstract_hybrid"][lab] = pooled(lambda u, lab=lab: u["per_class_abstract"][lab])

    conf = {s: Counter() for s in SEEDS}
    for s in SEEDS:
        for u in by_seed[s]:
            conf[s].update(u["confusion_gold_by_pred"])
    out["confusion_gold_by_pred_hybrid_mean_counts"] = {
        k: round(float(np.mean([conf[s][k] for s in SEEDS])), 1) for k in sorted(set().union(*conf.values()))}

    out["nei_rate"] = {}
    for key in ("retrieved_non_evidence_docs", "gold_evidence_docs_oracle"):
        out["nei_rate"][key] = ms([sum(u["nei_rate"][key][0] for u in by_seed[s]) /
                                   sum(u["nei_rate"][key][1] for u in by_seed[s]) for s in SEEDS])
    out["nei_rate"]["mean_calibrated_max_prob_on_non_evidence"] = round(float(np.mean(
        [u["nei_rate"]["mean_calibrated_max_prob_on_non_evidence"] for u in units])), 4)

    curve = []
    for i, row in enumerate(units[0]["abstention_curve_hybrid"]):
        t = row[0]
        per_seed = []
        for s in SEEDS:
            c = sum(u["abstention_curve_hybrid"][i][1] for u in by_seed[s])
            p = sum(u["abstention_curve_hybrid"][i][2] for u in by_seed[s])
            g = sum(u["abstention_curve_hybrid"][i][3] for u in by_seed[s])
            per_seed.append(f1(c, p, g))
        a = np.asarray(per_seed)
        curve.append({"threshold": t, "precision": round(float(a[:, 0].mean()), 4),
                      "recall": round(float(a[:, 1].mean()), 4), "f1": round(float(a[:, 2].mean()), 4)})
    out["abstention_curve_hybrid_DESCRIPTIVE_ONLY"] = curve

    # counterfactual decompositions on the primary condition (from the error taxonomy; descriptive)
    cf = []
    for s in SEEDS:
        fp = Counter()
        fn = Counter()
        for u in by_seed[s]:
            fp.update(u["false_positives"])
            fn.update(u["false_negatives"])
        tp = sum(u["reproduction"]["hybrid"]["abstract_label_only"]["recomputed"][0] for u in by_seed[s])
        gold = sum(u["reproduction"]["hybrid"]["abstract_label_only"]["recomputed"][2] for u in by_seed[s])
        on_gold = tp + fp["evidence_doc_wrong_label"]
        cf.append({"observed": f1(tp, tp + sum(fp.values()), gold)[2],
                   "no_predictions_on_non_evidence_docs": f1(tp, on_gold, gold)[2],
                   "plus_correct_labels_on_retrieved_evidence_docs": f1(
                       gold - fn["not_retrieved_top3"], gold - fn["not_retrieved_top3"], gold)[2]})
    out["counterfactual_hybrid_label_only_f1"] = {k: ms([c[k] for c in cf]) for k in cf[0]}
    out["leakage"] = index["leakage"]
    out["data_construction"] = index["data_construction"]
    out["sealed_json_sha256"] = index["sealed_json_sha256"]
    out["held_claims_per_seed"] = sum(u["held_claims"] for u in by_seed[SEEDS[0]])
    out["held_claims_with_evidence_per_seed"] = sum(u["held_claims_with_evidence"] for u in by_seed[SEEDS[0]])
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
