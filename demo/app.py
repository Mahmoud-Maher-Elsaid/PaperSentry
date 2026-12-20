"""Streamlit interface for the frozen PaperSentry evidence auditor."""

import json
import threading

import streamlit as st

from papersentry.data.schema import LABELS
from papersentry.experiment import demo_runtime
from papersentry.utils.runtime import config_for

st.set_page_config(page_title="PaperSentry | Evidence audit", layout="wide")
LABEL_NAMES = dict(zip(LABELS, ("Insufficient Evidence", "Supported", "Contradicted"), strict=True))


@st.cache_resource(show_spinner=False)
def engine(profile: str):
    _, verify = demo_runtime(profile, config_for(profile))
    return verify, threading.Lock()


def evidence_card(doc: dict, expanded: bool = False) -> None:
    label = LABEL_NAMES[doc["label"]]
    title = f"{doc['title']} · {label} ({doc['confidence']:.0%})"
    with st.expander(title, expanded=expanded):
        st.caption(f"SciFact corpus ID {doc['doc_id']} · Initial retrieval score {doc['retrieval_score']:.4f}")
        st.link_button("Find source by title", doc["source"])
        for item in doc["evidence"]:
            with st.container(border=True):
                st.caption(f"Sentence {item['index'] + 1} · relevance {item['score']:.0%}")
                st.markdown("**Selected evidence**")
                st.write(item["text"])


st.title("PaperSentry")
st.caption("Scientific evidence verification · AASTMT · Mahmoud Maher")
st.caption("Data: SciFact claims (Wadden et al., 2020; github.com/allenai/scifact; CC BY 4.0 per the upstream "
           "LICENSE.md, CC BY-NC 2.0 per the original release and the Hugging Face card) and SciFact corpus abstracts "
           "from S2ORC / Semantic Scholar (Lo et al., 2020; ODC-By 1.0). Shown for non-commercial academic use, which "
           "is consistent with either licence statement; see THIRD_PARTY_NOTICES.md.")
with st.sidebar:
    st.header("Audit settings")
    profile = st.radio("Experiment profile", ("standard", "smoke", "extended"), format_func=str.upper)
    strategy = st.radio("Retrieval strategy", ("Bounded follow-up", "Single pass"))
    st.divider()
    st.subheader("Model limitations")
    st.write("The system searches the fixed SciFact abstract collection. It can miss relevant studies, and "
             "selected sentences may omit qualifiers. Reported confidence is a model score.")
    st.write("Opposing predictions require review of each study’s population, intervention, outcome, and design. "
             "This research prototype is unsuitable for clinical decision-making.")

with st.form("claim_form"):
    claim = st.text_area("Scientific claim", max_chars=4000, height=115)
    submitted = st.form_submit_button("Audit evidence", type="primary")
if submitted:
    st.session_state.pop("evidence_audit", None)
    if not claim.strip():
        st.error("Enter a scientific claim to begin.")
    else:
        try:
            with st.spinner("Retrieving abstracts and checking evidence…"):
                verify, guard = engine(profile)
                with guard:
                    result = verify(claim, agentic=strategy == "Bounded follow-up")
                st.session_state["evidence_audit"] = (profile, result)
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
            st.caption("Run the selected profile’s prepare and run commands before starting the demo.")

saved = st.session_state.get("evidence_audit")
if saved and saved[0] == profile:
    report = saved[1]
    label = LABEL_NAMES[report["label"]]
    st.divider()
    columns = st.columns((2, 1, 1, 1))
    columns[0].metric("Claim decision", label)
    confidence = report["confidence"]
    columns[1].metric("Decision confidence", f"{confidence:.0%}" if confidence is not None else "Abstained")
    columns[2].metric("Abstracts assessed", report["assessed_documents"])
    columns[3].metric("Audit time", f"{report['latency_seconds']:.2f}s")
    st.caption(f"Directional confidence threshold {report['threshold']:.0%} · {profile.upper()} · "
               f"Experiment {report['experiment_signature'][:12]}")
    if report["conflicting_model_signals"]:
        st.warning("The models found opposing signals across abstracts. The agent abstained.")
    results, conflicts, trace = st.tabs(("Ranked documents", "Conflicting signals", "Action timeline"))
    with results:
        for i, doc in enumerate(report["documents"]):
            turn = next((event["round"] for event in report["action_trace"] if event["action"] == "verify"
                         and str(doc["doc_id"]) in event["predictions"]), None)
            st.caption(f"Rank {i + 1} · retrieval round {turn}")
            evidence_card(doc, expanded=(i == 0))
    with conflicts:
        if report["conflicting_model_signals"]:
            for side, column in zip(("SUPPORT", "CONTRADICT"), st.columns(2), strict=True):
                with column:
                    st.subheader(LABEL_NAMES[side])
                    for doc in report["documents"]:
                        if doc["doc_id"] in report["directional_sources"][side]:
                            evidence_card(doc, expanded=True)
        else:
            st.info("The assessed abstracts did not yield opposing directional model signals above threshold.")
    with trace:
        for event in report["action_trace"]:
            name = event["action"].replace("_", " ").capitalize()
            with st.expander(f"{event['step']} · {name}"):
                st.json({key: value for key, value in event.items() if key not in {"step", "action"}}, expanded=1)
    st.download_button("Export evidence report", json.dumps(report, ensure_ascii=False, indent=2),
                       file_name="papersentry-evidence-report.json", mime="application/json")
