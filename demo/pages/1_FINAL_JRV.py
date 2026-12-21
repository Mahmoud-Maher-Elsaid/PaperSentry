"""FINAL_JRV page: the frozen system from FREEZE_MANIFEST.json, via the same pipeline code as evaluation."""

import json
import os
import sys
import threading
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for rel in ("src", "v2/src", "v3/src", "demo"):
    if str(ROOT / rel) not in sys.path:
        sys.path.insert(0, str(ROOT / rel))

st.set_page_config(page_title="PaperSentry | FINAL_JRV", layout="wide")
os.environ.setdefault("FINAL_JRV_IG_MAX", "512")
LABEL_NAMES = {"SUPPORT": "Supported", "CONTRADICT": "Contradicted", "NEI": "Not enough information"}
SUMMARY = ROOT / "v3" / "results" / "FINAL_JRV" / "final" / "summary.json"
MANIFEST = ROOT / "v3" / "results" / "FINAL_JRV" / "FREEZE_MANIFEST.json"


README_FRESH_CLONE = "https://github.com/Mahmoud-Maher-Elsaid/PaperSentry#what-runs-from-a-fresh-clone"


def missing_frozen_files() -> list[str]:
    """Files named in the freeze manifest that are not present (the checkpoint and calibration are not in git).

    A presence pre-check for the demo only; the pipeline still verifies every file's SHA-256 at start-up."""
    if not MANIFEST.exists():
        return []
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    return [item["path"] for item in files.values() if not (ROOT / item["path"]).exists()]


@st.cache_resource(show_spinner=False)
def pipeline():
    from final_jrv.pipeline import Pipeline

    return Pipeline(), threading.Lock()


@st.cache_resource(show_spinner=False)
def public_pipeline():
    """Public-bundle mode (D-062): the same Pipeline code with files from the verified public bundle."""
    import public_bundle

    return public_bundle.public_pipeline(), threading.Lock()


def download_section(pub: dict) -> None:
    """Offer the verified download when the local frozen run files are absent."""
    import public_bundle

    st.info(f"The local frozen run files are not in this copy of the repository (they are git-ignored). The same "
            f"frozen model is published on the Hugging Face Hub as `{pub.get('repo_id')}` at the pinned revision "
            f"`{str(pub.get('revision'))[:12]}`. Download it with the official SciFact corpus and the MiniLM retriever "
            f"(about {pub['bytes'] / 1e6:.0f} MB; every file is checked against the SHA-256 in "
            "`models/PUBLIC_MODEL_MANIFEST.json`). Model licence: CC BY-NC 4.0 (non-commercial). "
            f"See [What runs from a fresh clone]({README_FRESH_CLONE}).")
    st.code("python scripts/download_model.py\npython scripts/download_scifact.py", language="bash")
    with st.expander("Files not yet present or not verified"):
        st.write("\n".join(f"* {p}" for p in pub["problems"]))
    if st.button(f"Download model and data (~{pub['bytes'] / 1e6:.0f} MB)"):
        with st.status("Downloading and verifying…", expanded=True) as box:
            try:
                public_bundle.download_model(log=box.write)
                public_bundle.download_scifact(log=box.write)
            except Exception as error:  # noqa: BLE001 - shown to the user, nothing is used unverified
                box.update(label="Download failed; nothing unverified is used", state="error")
                st.error(str(error))
                return
            box.update(label="Downloaded and verified", state="complete")
        st.rerun()


st.title("PaperSentry · FINAL_JRV")
st.caption("Retrieval-aligned joint verification · AASTMT · Mahmoud Maher (231000814)")
st.caption("Data: SciFact claims (Wadden et al., 2020; github.com/allenai/scifact; CC BY 4.0 per the upstream "
           "LICENSE.md, CC BY-NC 2.0 per the original release and the Hugging Face card) and SciFact corpus abstracts "
           "from S2ORC / Semantic Scholar (Lo et al., 2020; ODC-By 1.0). Shown for non-commercial academic use, which "
           "is consistent with either licence statement; see THIRD_PARTY_NOTICES.md.")
st.warning("Research prototype over a limited corpus. This is not medical advice. The corpus is limited to the 5,183 "
           "SciFact abstracts; relevant studies outside it are never found, and unjudged abstracts may hide evidence.")
def limitations_panel(summary: dict) -> list[str]:
    """Lines of the limitations panel: every number comes from summary.json (verified results)."""
    h = summary["headline"]
    return [
        f"Sealed reserve (single access, {summary['reserve']['claims']} claims), abstract label-only: precision "
        f"{h['reserve_precision']:.4f}, recall {h['reserve_recall']:.4f}, F1 {h['reserve_f1']:.4f} "
        f"(95% CI {h['reserve_f1_ci_lo']:.4f}–{h['reserve_f1_ci_hi']:.4f}).",
        f"Pre-declared comparators in the same pass: E1_CAL F1 {h['reserve_e1_cal_f1']:.4f}, E1 F1 "
        f"{h['reserve_e1_f1']:.4f}. FINAL_JRV did not beat E1_CAL on the reserve (paired ΔF1 "
        f"{h['reserve_delta_vs_e1_cal']:.4f}, CI {h['reserve_delta_vs_e1_cal_ci_lo']:.4f} to "
        f"{h['reserve_delta_vs_e1_cal_ci_hi']:.4f}): the cross-validation advantage over E1_CAL did not "
        f"replicate on the reserve. Against E1 as frozen the paired ΔF1 is {h['reserve_delta_vs_e1']:.4f} "
        f"(CI {h['reserve_delta_vs_e1_ci_lo']:.4f} to {h['reserve_delta_vs_e1_ci_hi']:.4f}), excluding zero; "
        "E1_CAL gains as much, so this is credited to calibrated abstention, not to the joint architecture.",
        f"Cross-validation (development evidence, used for model selection): mean outer F1 "
        f"{h['cv_mean_f1_final_jrv']:.4f} (E1_CAL {h['cv_mean_f1_e1_cal']:.4f}, E1 {h['cv_mean_f1_e1']:.4f}).",
        "Single training seed; small evaluation sets; closed 5,183-abstract corpus.",
        "Training negatives mined by retrieval are unjudged and may hide evidence (label noise).",
        "Rationale selection is weaker than the earlier dedicated sentence ranker.",
    ]


with st.sidebar:
    st.header("Frozen system")
    if MANIFEST.exists():
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        st.write(f"FINAL_JRV {m['choice']['candidate']} · Tier {m['choice']['tier']} · Plan {m['choice']['plan']}")
        st.json(m["decision"], expanded=False)
    else:
        st.error("No freeze manifest found.")
    if SUMMARY.exists():
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        st.subheader("Verified results and limitations")
        for line in limitations_panel(summary):
            st.write("• " + line)
        st.caption(f"Results bundle run_id {summary['run_id']}")
with st.form("claim"):
    claim = st.text_area("Scientific claim", max_chars=2000, height=100)
    explain = st.checkbox("Integrated Gradients for the top directional decision (slower)")
    go = st.form_submit_button("Verify", type="primary")
missing = missing_frozen_files()
public = None
if MANIFEST.exists() and missing:
    import public_bundle

    public = public_bundle.status()
    if public["available"]:
        st.info(f"Mode: verified public bundle · `{public['repo_id']}` @ `{public['revision'][:12]}` · every file "
                "SHA-256-checked against models/PUBLIC_MODEL_MANIFEST.json (the local frozen run files are absent)")
    else:
        download_section(public)
elif MANIFEST.exists():
    st.caption("Mode: local frozen files (SHA-256 verified against FREEZE_MANIFEST.json at start-up)")
if go and claim.strip() and MANIFEST.exists() and missing and not public["available"]:
    st.error("The frozen FINAL_JRV system cannot run yet in this copy of the repository: these files from the freeze "
             "manifest are missing:\n\n" + "\n".join(f"* `{path}`" for path in missing) + "\n\nUse the verified "
             "download above (or the two commands shown), or see "
             f"[What runs from a fresh clone]({README_FRESH_CLONE}) in the README. The verified results remain "
             "available in the sidebar, the executed notebook, the PDF report and the voyage.")
elif go and claim.strip() and MANIFEST.exists():
    pipe, lock = public_pipeline() if missing else pipeline()
    if missing:
        st.caption(f"Public bundle {pipe.public['model']['repo_id']} @ {pipe.public['model']['revision'][:12]} · "
                   f"model.safetensors SHA-256 {pipe.manifest['files']['weights']['sha256'][:12]}… verified · "
                   f"device {pipe.device}")
    else:
        st.caption(f"Checkpoint {pipe.manifest['files']['weights']['path']} · SHA-256 verified at start-up against "
                   f"the freeze manifest · device {pipe.device}")
    with st.spinner("Retrieving and verifying…"), lock:
        docs = pipe.verify(claim.strip())
    for d in docs:
        title = f"#{d['rank']} · {LABEL_NAMES[d['label']]} ({d['confidence']:.0%}) · {d['title']}"
        with st.expander(title, expanded=d["rank"] == 1):
            st.caption(f"Source: SciFact corpus doc ID {d['doc_id']} (the corpus provides no PMID or DOI) · retrieval "
                       f"score {d['retrieval_score']:.4f} · windows {d['windows']} · "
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
