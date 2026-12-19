"""FINAL_JRV page: the frozen system from FREEZE_MANIFEST.json, via the same pipeline code as evaluation."""

import json
import sys
import threading
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for rel in ("src", "v2/src", "v3/src"):
    if str(ROOT / rel) not in sys.path:
        sys.path.insert(0, str(ROOT / rel))

st.set_page_config(page_title="PaperSentry | FINAL_JRV", layout="wide")
LABEL_NAMES = {"SUPPORT": "Supported", "CONTRADICT": "Contradicted", "NEI": "Not enough information"}
SUMMARY = ROOT / "v3" / "results" / "FINAL_JRV" / "final" / "summary.json"
MANIFEST = ROOT / "v3" / "results" / "FINAL_JRV" / "FREEZE_MANIFEST.json"


@st.cache_resource(show_spinner=False)
def pipeline():
    from final_jrv.pipeline import Pipeline

    return Pipeline(), threading.Lock()


st.title("PaperSentry · FINAL_JRV")
st.caption("Retrieval-aligned joint verification · AASTMT · Mahmoud Maher (231000814)")
st.warning("Research prototype. Predictions are not medical advice. The corpus is limited to the 5,183 SciFact "
           "abstracts; relevant studies outside it are never found, and unjudged abstracts may hide evidence.")
with st.sidebar:
    st.header("Frozen system")
    if MANIFEST.exists():
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        st.write(f"Tier {m['choice']['tier']} · {m['choice']['plan']}")
        st.json(m["decision"], expanded=False)
    else:
        st.error("No freeze manifest yet: run `run_final.ps1 -Stage all` first.")
    if SUMMARY.exists():
        res = json.loads(SUMMARY.read_text(encoding="utf-8")).get("reserve")
        if res:
            r = res["final"]["abstract_label_only"]
            lo, hi = res["final_ci"]["abstract_label_only"]["ci95"]
            st.subheader("Sealed-reserve result (single access)")
            st.write(f"Abstract label-only F1 {r['f1']:.3f} (95% CI {lo:.3f}–{hi:.3f}), precision {r['precision']:.3f}, "
                     f"recall {r['recall']:.3f}, {res['claims']} claims.")
    st.subheader("Known limitations")
    st.write("Single training seed; small evaluation sets; closed corpus; mined training negatives are unjudged.")

with st.form("claim"):
    claim = st.text_area("Scientific claim", max_chars=2000, height=100)
    explain = st.checkbox("Integrated Gradients for the top directional decision (slower)")
    go = st.form_submit_button("Verify", type="primary")
if go and claim.strip() and MANIFEST.exists():
    pipe, lock = pipeline()
    with st.spinner("Retrieving and verifying…"), lock:
        docs = pipe.verify(claim.strip())
    for d in docs:
        title = f"#{d['rank']} · {LABEL_NAMES[d['label']]} ({d['confidence']:.0%}) · {d['title']}"
        with st.expander(title, expanded=d["rank"] == 1):
            st.caption(f"SciFact corpus doc ID {d['doc_id']} · retrieval score {d['retrieval_score']:.4f} · "
                       f"P(NEI/SUP/CON) = " + " / ".join(f"{v:.2f}" for v in d["probabilities"].values()))
            st.link_button("Search this title on PubMed",
                           "https://pubmed.ncbi.nlm.nih.gov/?term=" + d["title"].replace(" ", "+"))
            probs = d["sentence_probabilities"]
            for i, sentence in enumerate(d["abstract"]):
                score = f" · P(rationale) {probs[i]:.2f}" if probs is not None else ""
                if i in d["rationale"]:
                    st.markdown(f"**▶ [{i + 1}{score}] {sentence}**")
                else:
                    st.markdown(f"<span style='color:#666666'>[{i + 1}{score}] {sentence}</span>",
                                unsafe_allow_html=True)
    top = next((d for d in docs if d["label"] != "NEI"), None)
    if explain and top:
        with st.spinner("Integrated Gradients…"):
            ig = pipe.explain(claim.strip(), top["doc_id"], top["label"])
        if ig is None:
            st.info("Token attributions are available for the joint verifier (Tier 1) only.")
        elif not ig["converged"]:
            st.info(f"Attribution withheld: quadrature did not pass its checks ({ig['status']}).")
        else:
            pairs = sorted(zip(ig["tokens"], ig["attribution"], strict=True), key=lambda t: -abs(t[1]))[:20]
            st.subheader(f"Top tokens for {top['label']}")
            st.table({"token": [t for t, _ in pairs], "attribution": [round(a, 4) for _, a in pairs]})
elif go and not MANIFEST.exists():
    st.error("The frozen system is not available yet.")
