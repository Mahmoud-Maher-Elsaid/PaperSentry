"""Phase 1 diagnostic summary for PaperSentry V3 planning (read-only, numbers only).

Reads the frozen V2 run records and the STANDARD aggregate results that already exist. It reads no
claim text, no per-example final-split labels and no checkpoints, and writes nothing except stdout.

Usage (project root): .venv/Scripts/python.exe -B v3/diagnostics/phase1_summary.py > v3/diagnostics/phase1_summary.txt
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "v2" / "runs" / "followup-01"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    out = {}
    for job in ("verifier", "ranker", "pubmed"):
        record = load(RUN / "training" / f"{job}.json")
        history = record["history"]
        best = max(history, key=lambda h: h["validation_macro_f1"])
        out[job] = {
            "status": record["status"], "checkpoint": record["checkpoint"]["file"], "epochs_run": len(history),
            "best_epoch_1_based": best["epoch"],
            "min_validation_nll_epoch": min(history, key=lambda h: h["validation_nll"])["epoch"],
            "curve": [{k: round(h[k], 4) for k in ("epoch", "train_probe_macro_f1", "validation_macro_f1",
                                                   "train_probe_nll", "validation_nll")} for h in history],
            "epoch_seconds": round(sum(h["epoch_seconds"] for h in history) / len(history), 1),
            "peak_reserved_gib": round(max(h["peak_reserved_gpu_bytes"] for h in history) / 2**30, 2),
        }
    selection = load(RUN / "selection.json")
    out["validation_diagnostics"] = {
        job: {k: selection["validation_diagnostics"][job][state][k]
              for state in ("uncalibrated",) for k in ("macro_f1", "confusion", "n", "nll", "ece_10")}
        | {"calibrated_ece_10": selection["validation_diagnostics"][job]["calibrated"]["ece_10"],
           "per_class_f1": {c: round(v["f1"], 4) for c, v in
                            selection["validation_diagnostics"][job]["uncalibrated"]["per_class"].items()}}
        for job in ("verifier", "ranker", "pubmed")}
    out["temperatures"] = selection["temperatures"]
    out["policy_selection"] = selection["policy_selection"]["selected_validation_metrics"] | {
        "grid_size": selection["policy_selection"]["grid_size"], "n_claims": selection["policy_selection"]["n_claims"]}
    out["scifact_supervision"] = load(RUN / "training" / "scifact-data.json")
    out["budget_charged_minutes"] = round(load(RUN / "training_budget.json")["charged_seconds"] / 60, 1)

    standard = load(ROOT / "artifacts" / "metrics" / "standard" / "results.json")["scifact"]
    retrieval = {name: {k: round(standard["retrieval"][name]["at_k"][k]["recall"], 4) for k in ("1", "5", "10", "20")}
                 for name in standard["retrieval"]}
    verification = {name: {"claim_macro_f1": round(v["claim_macro_f1"], 4), "coverage": round(v["coverage"], 4),
                           "confusion_gold_rows_NEI_SUP_CON": v["claim_confusion"],
                           "sentence_f1": round(v["sentences"]["f1"], 4),
                           "document_label_f1": round(v["document_label"]["f1"], 4)}
                    for name, v in standard["verification"].items()}
    out["standard_exploratory_dev"] = {
        "note": "Official SciFact dev, already evaluated by STANDARD; exploratory only.",
        "retrieval_recall_at_k": retrieval, "verification": verification,
        "agent_vs_controls": {k: {"point_delta": round(v["point_delta"], 4),
                                  "ci95": [round(x, 4) for x in v["paired_delta_ci95"]]}
                              for k, v in standard["paired_bootstrap"].items()},
        "gold_pair_verifier_confusion": standard["supervised_pair_metrics"]["verifier"]["confusion"],
        "gold_pair_verifier_macro_f1": round(standard["supervised_pair_metrics"]["verifier"]["macro_f1"], 4),
        "document_disjoint_single_macro_f1":
            round(standard["verification_document_disjoint"]["verification"]["single"]["claim_macro_f1"], 4),
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
