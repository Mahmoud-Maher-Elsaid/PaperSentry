"""Phase 2 Streamlit checks (a) and (c); check (b), the headless HTTP start, is run by the shell and recorded here.

(a) Reference decisions for 3 development claims are computed through the evaluation / reserve code path
    (train.infer + evaluate.decisions with the frozen T, k, tau_label, tau_rat, exactly as R1 predicted). The app is
    driven with streamlit.testing.v1.AppTest, and its displayed label, confidence and rationale per retrieved
    abstract must equal the reference.
(c) The pipeline is run on CPU only and must give the same labels and rationales as the reference.
Writes v3/results/FINAL_JRV/phase2/APP_CHECKS.json. No reserve claim is used.
Usage: python scripts/phase2_app_checks.py [--http-result <json string>]
"""

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "v3" / "results" / "FINAL_JRV" / "phase2" / "APP_CHECKS.json"
APP = ROOT / "demo" / "pages" / "1_FINAL_JRV.py"
NAMES = {"Supported": "SUPPORT", "Contradicted": "CONTRADICT", "Not enough information": "NEI"}


def setup():
    import runpy

    runpy.run_path(str(ROOT / "v3" / "final_jrv_run.py"), run_name="not_main")


def dev_claims(n=3):
    from papersentry_v3.data import fold_data

    return [{"id": r["id"], "claim": r["claim"]} for r in fold_data(0, "A").held if r["evidence"]][:n]


def reference(rows):
    import torch

    from final_jrv import orchestrate
    from final_jrv.config import read_json
    from final_jrv.evaluate import decisions
    from final_jrv.train import Context, infer, load_model

    m = read_json(ROOT / "v3" / "results" / "FINAL_JRV" / "FREEZE_MANIFEST.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ret = orchestrate.retriever()
    pools = {r["id"]: [h.doc_id for h in ret.search(r["claim"], m["retrieval"]["pool_depth"])] for r in rows}
    ctx = Context(orchestrate.documents(), pools, {}, orchestrate.tokenizer(), m["preprocessing"]["max_len"])
    model = load_model((ROOT / m["files"]["weights"]["path"]).parent, dev, True)
    scores = infer(model, ctx.encoded, ctx.eval_keys(rows, 5), dev, ctx.tokenizer.pad_token_id, dev.type == "cuda")
    d = m["decision"]
    made = decisions(rows, pools, scores, d["temperature"], d["k"], d["tau_label"], d["tau_rat"])
    return {r["id"]: [{"doc_id": doc, "label": made[(r["id"], doc)].label, "rationale": made[(r["id"], doc)].sentences,
                       "confidence": made[(r["id"], doc)].confidence} for doc in pools[r["id"]][:d["k"]]]
            for r in rows}


def app_decisions(rows):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    sidebar = " ".join(m.value for m in at.sidebar.markdown)
    notice = any("not medical advice" in w.value.lower() for w in at.warning)
    out = {}
    for r in rows:
        at.text_area[0].input(r["claim"])
        at.button[0].click()
        at.run()
        assert not at.exception, at.exception
        docs = []
        for e in at.expander:
            m = re.match(r"#(\d+) · (.+?) \((\d+)%\) · ", e.label)
            body = " ".join(x.value for x in e.markdown)
            rationale = [int(i) - 1 for i in re.findall(r"\*\*▶ \[(\d+)", body)]
            caption = " ".join(x.value for x in e.caption)
            doc = int(re.search(r"doc ID (\d+)", caption).group(1))
            docs.append({"rank": int(m.group(1)), "doc_id": doc, "label": NAMES[m.group(2)],
                         "confidence_pct": int(m.group(3)), "rationale": rationale})
        out[r["id"]] = docs
    return out, sidebar, notice


def main():
    setup()
    rows = dev_claims()
    ref = reference(rows)
    result = {"claims": [r["id"] for r in rows], "app_entry": str(APP.relative_to(ROOT)).replace("\\", "/")}
    shown, sidebar, notice = app_decisions(rows)
    agree = []
    for r in rows:
        a, b = shown[r["id"]], ref[r["id"]]
        agree.append(len(a) == len(b) and all(x["doc_id"] == y["doc_id"] and x["label"] == y["label"]
                                              and x["rationale"] == y["rationale"]
                                              and x["confidence_pct"] == round(100 * y["confidence"])
                                              for x, y in zip(a, b, strict=True)))
    summary = json.loads((ROOT / "v3/results/FINAL_JRV/final/summary.json").read_text(encoding="utf-8"))
    h = summary["headline"]
    panel_numbers = [f"{h[k]:.4f}" for k in ("reserve_precision", "reserve_recall", "reserve_f1", "reserve_f1_ci_lo",
                                             "reserve_f1_ci_hi", "reserve_e1_cal_f1", "reserve_e1_f1",
                                             "cv_mean_f1_final_jrv")]
    result["a_apptest"] = {"decisions_equal_reference": all(agree), "per_claim": agree,
                           "reference_path": "train.infer + evaluate.decisions (as reserve R1)",
                           "limitations_panel_numbers_from_summary": all(n in sidebar for n in panel_numbers),
                           "not_medical_advice_notice": notice}
    # (c) CPU-only pipeline
    from final_jrv.pipeline import Pipeline

    cpu = Pipeline("cpu")
    cpu_ok = []
    for r in rows:
        out = cpu.verify(r["claim"])
        cpu_ok.append([(d["doc_id"], d["label"], d["rationale"]) for d in out]
                      == [(x["doc_id"], x["label"], x["rationale"]) for x in ref[r["id"]]])
    result["c_cpu_only"] = {"device": str(cpu.device), "labels_and_rationales_equal_reference": all(cpu_ok),
                            "per_claim": cpu_ok}
    if len(sys.argv) > 2 and sys.argv[1] == "--http-result":
        result["b_headless_http"] = json.loads(sys.argv[2])
    elif OUT.exists():
        result["b_headless_http"] = json.loads(OUT.read_text(encoding="utf-8")).get("b_headless_http")
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    ok = result["a_apptest"]["decisions_equal_reference"] and result["c_cpu_only"]["labels_and_rationales_equal_reference"]
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    os.environ.setdefault("FINAL_JRV_IG_MAX", "512")
    main()
