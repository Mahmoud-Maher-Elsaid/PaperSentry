"""Build notebooks/PaperSentry_Agentic_Supplement.ipynb (nbformat): the STANDARD agentic evidence audit.

Reuses the existing STANDARD workflow (src/papersentry/agents/workflow.py) and its frozen models through
papersentry.experiment.demo_runtime. Nothing is trained. Evaluation numbers are printed by code from the saved
STANDARD results (artifacts/metrics/standard/results.json and artifacts/predictions/standard/scifact.jsonl), in cells
tagged `check-standard`; markdown carries no hard-coded metric values. The STANDARD test claims are SciFact official
dev claims, which are disjoint from the FINAL_JRV development pool and its sealed reserve (asserted below).
"""

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "PaperSentry_Agentic_Supplement.ipynb"
cells = []


def md(text):
    if re.search(r"\b0\.\d{3,}", text):
        raise ValueError("Markdown must not hard-code metric values: " + text[:80])
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text, tags=()):
    cell = nbf.v4.new_code_cell(text.strip())
    if tags:
        cell["metadata"]["tags"] = list(tags)
    cells.append(cell)


md("""
# PaperSentry: agentic evidence auditing (supplementary notebook)

**Student:** Mahmoud Maher · **Registration no.:** 231000814 · **Course:** Natural Language Processing

This notebook supplements the final notebook (`PaperSentry_Final.ipynb`, Section 23). It documents and runs the
**agentic evidence auditor** from the earlier STANDARD stage of PaperSentry, using its existing, frozen models (no
training). It shows:
* autonomous decisions;
* multi-step retrieval and counter-evidence search with adaptive follow-up queries;
* tool use and confidence-based abstention, with full action traces;
* the **saved** evaluation of the agent against single-pass baselines, including a budget-matched single pass.

**Two tasks, kept separate.**

| | SciFact claim verification | PubMed 200k RCT sentence classification |
|---|---|---|
| Input | a scientific claim + a 5,183-abstract corpus | one sentence of an RCT abstract (with or without its context) |
| Output | SUPPORT / CONTRADICT / NEI with cited evidence | rhetorical role (BACKGROUND, OBJECTIVE, METHODS, RESULTS, CONCLUSIONS) |
| Where | Sections 1–8 (agent, STANDARD models); final system FINAL_JRV in the final notebook | Section 9 |
| Metric | claim-level macro F1 | sentence accuracy and macro F1 |

The numbers of the two tasks are **not comparable** with each other. The STANDARD agent numbers are also not
comparable with FINAL_JRV's numbers, because they use a different test set (SciFact official dev) and a different
claim-level metric.

**Data and licences.** The SciFact claims and abstracts shown in this notebook's outputs come from SciFact
(Wadden et al., 2020, EMNLP; https://github.com/allenai/scifact). The upstream `LICENSE.md` (since 2023-09-28) gives
the claims CC BY 4.0 and the corpus abstracts ODC-By 1.0 (the abstracts are part of S2ORC / Semantic Scholar,
Lo et al., 2020, ACL); the original 2020 release and the Hugging Face card give CC BY-NC 2.0. They are reproduced
for non-commercial academic use with attribution, which is consistent with either statement. PubMed 200k RCT (Dernoncourt and Lee, 2017, IJCNLP;
https://github.com/Franck-Dernoncourt/pubmed-rct) is used only through aggregate metrics; no PubMed RCT text is
reproduced. Details: `docs/final/DATASET_PROVENANCE.md` and `THIRD_PARTY_NOTICES.md`.
""")
code("""
import json, os, sys, hashlib, inspect, logging, warnings
from pathlib import Path
from collections import Counter
ROOT = Path.cwd().resolve()
while not (ROOT / "run_final.ps1").exists():
    ROOT = ROOT.parent
for rel in ("src", "v2/src", "v3/src"):
    sys.path.insert(0, str(ROOT / rel))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
import pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 70)
RES = json.loads((ROOT / "artifacts/metrics/standard/results.json").read_text(encoding="utf-8"))
PRED = [json.loads(l) for l in (ROOT / "artifacts/predictions/standard/scifact.jsonl").read_text(encoding="utf-8").splitlines()]
S = json.loads((ROOT / "v3/results/FINAL_JRV/final/summary.json").read_text(encoding="utf-8"))
print("results bundle run_id:", S["run_id"])
print("saved STANDARD results:", "artifacts/metrics/standard/results.json", "| profile", RES["profile"], "| state", RES["state"])
print("saved STANDARD predictions:", len(PRED), "claims")
# the copy in summary.json must equal the saved STANDARD results
ctx = S["context"]["standard_agent"]
assert all(ctx["conditions"][k][m] == RES["scifact"]["verification"][k][m] for k in ctx["conditions"] for m in ctx["conditions"][k])
assert S["context"]["standard_pubmed"]["models"]["scibert_context"]["macro_f1"] == RES["pubmed"]["models"]["scibert_context"]["macro_f1"]
# leakage guard: the STANDARD test claims are not FINAL_JRV development or sealed-reserve claims
from papersentry_v3 import seal
from papersentry_v3.access import RESERVE
reserve_ids = seal.sealed_ids(RESERVE)          # IDs only; no reserve labels are read
assert not {r["claim_id"] for r in PRED} & set(reserve_ids)
print("STANDARD test claims overlapping the sealed reserve:", 0)
""")

md("""
## 1. What makes the auditor agentic

The auditor is a bounded, tool-using policy (`audit` in `src/papersentry/agents/workflow.py`). It is not a fixed
pipeline: after each round it inspects the evidence it has verified so far and **decides** what to do next.

| Capability | Where in the code |
|---|---|
| Autonomous decision-making | after every round `audit` calls `decision(...)` and picks one action: stop on opposing confident signals, stop on the document budget, or plan a follow-up round |
| Multi-step evidence retrieval | up to `Budget.max_rounds` rounds of `retrieve → rerank → select_evidence → verify`; already-assessed abstracts are never re-read |
| Counter-evidence search | `counter_query`: after a provisional SUPPORT it searches for *null or contrary findings*; after CONTRADICT, for *supporting or replication* evidence |
| Adaptive follow-up queries | the follow-up query depends on the current provisional label and round (keyword query, alternate retrieval policy, or counter-query) |
| Tool use | `index.search` (BM25, dense MiniLM, or hybrid fusion), `scorer.rerank` (fine-tuned SciBERT sentence ranker), `scorer.verify` (fine-tuned SciBERT verifier) |
| Confidence-based abstention | `decision` counts only directional predictions with confidence ≥ the verifier's validation-tuned threshold; otherwise the verdict is NEI (abstain) |
| Action traces | every step is appended to `action_trace` with its inputs (query, reason, retrieval policy) and outputs (document IDs, evidence indices, labels, confidences) |

The exact source code used below:
""")
code("""
from papersentry.agents import workflow
from papersentry.agents.workflow import Budget, audit, counter_query, decision
print("workflow.py sha256:", hashlib.sha256((ROOT / "src/papersentry/agents/workflow.py").read_bytes()).hexdigest()[:16])
for obj in (Budget, counter_query, decision, audit):
    print(inspect.getsource(obj))
""")

md("""
## 2. Loading the existing STANDARD models (no training)

`demo_runtime("standard")` loads the frozen STANDARD hybrid index (BM25 + MiniLM), the selected SciBERT sentence
ranker and the SciBERT verifier from their hash-checked checkpoints, together with the verifier threshold chosen on
validation data. Transformers may log that a classifier head was "newly initialized": the model is built first and
the saved checkpoint weights are then loaded over it. Section 3 confirms this by reproducing the saved action traces
exactly.
""")
code("""
import transformers
transformers.utils.logging.set_verbosity_error()     # hides the head-initialisation notice (see text above)
from papersentry.experiment import demo_runtime, MATCHED_BUDGET
from papersentry.utils.runtime import config_for
selection, verify_claim = demo_runtime("standard", config_for("standard"))
threshold = selection["models"]["verifier"]["threshold"]
print("verifier abstention threshold (validation-tuned):", round(threshold, 4))
print("agent budget:", Budget())
print("budget-matched single pass:", MATCHED_BUDGET)
""")

md("""
## 3. Live agent runs with action traces

The three demonstration claims are chosen by a fixed rule from the STANDARD test set (SciFact official dev):
1. the first claim on which the agent's verdict differs from the single pass;
2. the first claim on which the agent stopped on opposing confident model signals;
3. the first claim on which the agent abstained after its follow-up rounds.

Each claim is audited **live** by the agent and by the single pass. The live trace is compared with the trace saved
in the original evaluation. The gold label comes from the saved STANDARD predictions.
""")
code("""
def first(pred):
    return next((r for r in PRED if pred(r)), None)

picks = {
    "verdict differs from single pass": first(lambda r: r["conditions"]["agent"]["label"] != r["conditions"]["single"]["label"]),
    "opposing confident signals": first(lambda r: r["conditions"]["agent"]["conflicting_model_signals"]),
    "abstained after follow-up": first(lambda r: r["conditions"]["agent"]["abstained"]
                                       and sum(a["action"] == "plan_follow_up" for a in r["conditions"]["agent"]["action_trace"]) >= 1),
}

def trace_table(report):
    rows = []
    for a in report["action_trace"]:
        detail = ""
        if a["action"] == "analyze_claim":
            detail = "keywords: " + ", ".join(a["keywords"][:10])
        elif a["action"] == "plan":
            detail = f"method={a['method']}, rerank={a['reranking']}, threshold={a['threshold']:.4f}, agentic={a['agentic']}"
        elif a["action"] == "retrieve":
            detail = f"[{a['method']}] {a['reason']}: '{a['query'][:70]}' -> {[d['doc_id'] for d in a['documents']][:6]}"
        elif a["action"] == "rerank":
            detail = f"order {a['document_ids'][:6]}"
        elif a["action"] == "select_evidence":
            detail = "; ".join(f"{d}: sentences {v}" for d, v in list(a["evidence"].items())[:5])
        elif a["action"] == "verify":
            detail = "; ".join(f"{d}: {p['label']} ({p['confidence']:.2f})" for d, p in a["predictions"].items())
        elif a["action"] == "plan_follow_up":
            detail = f"round {a['round']}: {a['reason']} -> '{a['query'][:70]}'"
        elif a["action"] == "stop":
            detail = f"reason={a['reason']}, decision={a['decision']}"
        rows.append((a["step"], a["action"], a.get("round", ""), detail))
    return pd.DataFrame(rows, columns=["step", "action", "round", "details"]).set_index("step")

def key(trace):
    return [(a["action"], a.get("query"), a.get("document_ids"), a.get("predictions"), a.get("reason")) for a in trace]

live_matches = []
for why, row in picks.items():
    if row is None:
        print(f"no saved claim matches: {why}"); continue
    saved = row["conditions"]["agent"]
    agent = verify_claim(saved["claim"], agentic=True)
    single = verify_claim(saved["claim"], agentic=False)
    same = key(agent["action_trace"]) == key(saved["action_trace"])
    live_matches.append(same)
    print("=" * 110)
    print(f"[{why}] claim {row['claim_id']}: {saved['claim']}")
    print(f"gold (saved): {row['gold_label']} | single pass (live): {single['label']} | agent (live): {agent['label']}"
          f" | agent confidence: {agent['confidence'] if agent['confidence'] is None else round(agent['confidence'], 2)}"
          f" | abstained: {agent['abstained']} | stop: {agent['stop_reason']}")
    print(f"abstracts assessed: agent {agent['assessed_documents']}, single pass {single['assessed_documents']} | "
          f"live trace identical to the saved trace: {same}")
    print("directional sources:", agent["directional_sources"])
    display(trace_table(agent))
print("live traces identical to saved traces:", sum(live_matches), "of", len(live_matches))
""")

md("""
## 4. Agent behaviour over the whole STANDARD test set (saved traces)

The counts below are computed from the action traces saved in the original evaluation, one per claim. No model is
re-run here.
""")
code("""
agent = [r["conditions"]["agent"] for r in PRED]
follow = Counter(a["reason"] for rep in agent for a in rep["action_trace"] if a["action"] == "plan_follow_up")
rounds = Counter(sum(a["action"] == "retrieve" for a in rep["action_trace"]) for rep in agent)
print("claims:", len(agent))
print("stop reasons:", dict(Counter(rep["stop_reason"] for rep in agent)))
print("retrieval rounds per claim:", dict(sorted(rounds.items())))
print("follow-up query types:", dict(follow))
print("verdicts:", dict(Counter(rep["label"] for rep in agent)), "| abstentions (NEI):", sum(rep["abstained"] for rep in agent))
changed = [r for r in PRED if r["conditions"]["agent"]["label"] != r["conditions"]["single"]["label"]]
fixed = sum(r["conditions"]["agent"]["label"] == r["gold_label"] for r in changed)
broke = sum(r["conditions"]["single"]["label"] == r["gold_label"] for r in changed)
print(f"verdict changed by the follow-up rounds: {len(changed)} claims; "
      f"agent right and single pass wrong: {fixed}; single pass right and agent wrong: {broke}; both wrong: {len(changed) - fixed - broke}")
""", tags=("check-standard",))

md("""
## 5. Saved evaluation: agent against single-pass baselines

These are the results saved by the STANDARD evaluation on the 300-claim STANDARD test set (SciFact official dev). The
**budget-matched single pass** reads as many abstracts in one pass as the agent's ceiling (`MATCHED_BUDGET`). It
separates the effect of the agent's planning from the effect of simply reading more abstracts.
""")
code("""
v = RES["scifact"]["verification"]
names = {"classical": "classical baseline (single pass)", "without_reranking": "single pass, no reranking",
         "single": "single pass (5 abstracts)", "single_budget_matched": "single pass, budget-matched",
         "agent": "agent (up to 3 rounds)", "oracle": "oracle documents (diagnostic, not a system)"}
table = pd.DataFrame({names[k]: {"claim macro F1": v[k]["claim_macro_f1"], "claim accuracy": v[k]["claim_accuracy"],
                                 "coverage (non-NEI)": v[k]["coverage"], "abstracts assessed (mean)": v[k]["mean_assessed_documents"],
                                 "opposing signals": v[k]["conflicting_signals"], "claims": v[k]["n_claims"]}
                      for k in names}).T
print(table.round(4).to_string())
""", tags=("check-standard",))
code("""
pb = RES["scifact"]["paired_bootstrap"]
rows = []
for k, label in (("agent_minus_single", "agent − single pass"),
                 ("agent_minus_single_budget_matched", "agent − budget-matched single pass"),
                 ("single_budget_matched_minus_single", "budget-matched − single pass")):
    lo, hi = pb[k]["paired_delta_ci95"]
    verdict = "CI includes 0: no supported difference" if lo <= 0 <= hi else ("CI above 0" if lo > 0 else "CI below 0")
    rows.append((label, round(pb[k]["point_delta"], 4), round(lo, 4), round(hi, 4), pb[k]["units"], verdict))
paired = pd.DataFrame(rows, columns=["comparison (claim macro F1)", "Δ", "95% CI low", "95% CI high", "claim groups", "reading"])
print(paired.to_string(index=False))
print("paired group bootstrap:", pb["agent_minus_single"]["draws"], "draws, seed", pb["agent_minus_single"]["seed"])
""", tags=("check-standard",))
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
order = ["classical", "without_reranking", "single", "single_budget_matched", "agent"]
colors = ["#999999", "#56B4E9", "#0072B2", "#E69F00", "#009E73"]   # Okabe–Ito (colour-blind safe)
ax[0].barh([names[k] for k in order], [v[k]["claim_macro_f1"] for k in order], color=colors)
ax[0].set_xlabel("claim macro F1 (saved STANDARD evaluation)"); ax[0].set_xlim(0, 1)
ax[0].set_title("Agent and single-pass baselines")
for i, k in enumerate(order):
    ax[0].text(v[k]["claim_macro_f1"] + 0.01, i, f"{v[k]['claim_macro_f1']:.3f}", va="center", fontsize=8)
ys = range(len(paired))
ax[1].errorbar(paired["Δ"], ys, xerr=[paired["Δ"] - paired["95% CI low"], paired["95% CI high"] - paired["Δ"]],
               fmt="o", color="#0072B2", capsize=4)
ax[1].axvline(0, color="#555555", lw=1, ls="--")
ax[1].set_yticks(list(ys)); ax[1].set_yticklabels(paired["comparison (claim macro F1)"]); ax[1].invert_yaxis()
ax[1].set_xlabel("paired Δ claim macro F1 (95% CI)"); ax[1].set_title("Paired differences")
plt.tight_layout(); plt.show()
""")

md("""
## 6. Confidence-based abstention

A directional label (SUPPORT or CONTRADICT) counts only if the verifier's calibrated confidence reaches the
validation-tuned threshold. A claim with no qualifying abstract gets NEI: the auditor abstains instead of guessing.
If confident SUPPORT and CONTRADICT signals appear together, the agent stops early and reports both sets of sources,
so that a reader can compare the studies.
""")
code("""
conf = [rep["confidence"] for rep in agent if rep["confidence"] is not None]
print(f"threshold {threshold:.4f} | agent answered {len(conf)} of {len(agent)} claims, abstained on {len(agent) - len(conf)}")
fig, ax = plt.subplots(figsize=(6.5, 2.8))
ax.hist(conf, bins=20, color="#009E73")
ax.axvline(threshold, color="#D55E00", ls="--", label="abstention threshold")
ax.set_xlabel("confidence of the agent's directional verdict"); ax.set_ylabel("claims"); ax.legend()
ax.set_title("Agent verdict confidence (saved traces; abstentions have none)")
plt.tight_layout(); plt.show()
""", tags=("check-standard",))

md("""
## 7. Interpretation

* **The agent is fully functional and traceable.** It plans follow-up rounds, searches for counter-evidence, uses
  three tools, abstains below the confidence threshold and records every action. The live runs above reproduce
  the saved traces.
* **No performance gain can be claimed.** In the saved evaluation the agent's claim macro F1 is slightly higher than
  both single passes, but the paired 95% confidence intervals include zero, against the single pass and against the
  budget-matched single pass (Section 5). The data do not support a claim that the agent improves verification.
* **Reading more abstracts alone does not help.** The budget-matched single pass is not better than the 5-abstract
  single pass (its CI also includes zero).
* **Follow-up rounds rarely change the verdict.** Section 4 counts how often the agent's verdict differs from the
  single pass, and how many of those changes were corrections and how many were new errors.
* **The agent's value is auditability.** It provides explicit counter-evidence search, cited sources, stated stop
  reasons and abstention. These matter for a human reviewer, but they are not an accuracy gain.
* **Verification is the bottleneck.** The oracle-documents diagnostic (gold abstracts given) is far higher than
  every system. This is consistent with the later finding that the verifier's handling of retrieved non-evidence
  abstracts is the main weakness, which motivated FINAL_JRV (final notebook).
""")

md("""
## 8. Relation to the final system

FINAL_JRV, the frozen final system, replaces the STANDARD ranker and verifier with one joint model, evaluated under a
leakage-controlled protocol with a sealed reserve (final notebook and report). The agent policy above is
model-agnostic: its tools are `index.search`, `scorer.rerank` and `scorer.verify`. It was evaluated with the STANDARD
models only; it was **not** re-evaluated with FINAL_JRV, so no agent+FINAL_JRV result exists or is claimed.
""")

md("""
## 9. PubMed 200k RCT sentence classification (separate task)

The earlier STANDARD stage also trained sentence-role classifiers on PubMed 200k RCT. This is **sentence
classification**, not claim verification: each RCT abstract sentence is labelled BACKGROUND, OBJECTIVE, METHODS,
RESULTS or CONCLUSIONS. "Context" models also see the neighbouring sentences; "target" models see only the sentence.

**Training data.** These PubMed models were trained on a fixed 2,500-abstract subset of the PubMed 200k RCT
training split, which is 1.3% of its 190,654 training abstracts (`configs/profiles.json:3`, applied in
`src/papersentry/data/prepare.py:197`), and evaluated on the full test split of 29,493 sentences. Published results
trained on the full split are therefore not directly comparable.
""")
code("""
pm = RES["pubmed"]["models"]
best = pm["scibert_context"]
print(f"SciBERT (with context): accuracy {best['accuracy']:.4f}, macro F1 {best['macro_f1']:.4f} on {best['n']:,} test sentences")
print(pd.DataFrame({k: {"accuracy": x["accuracy"], "macro F1": x["macro_f1"], "weighted F1": x["weighted_f1"], "sentences": x["n"]}
                    for k, x in pm.items()}).T.round(4).to_string())
for k, label in (("scibert_context_minus_scibert_target", "SciBERT: context − target"),
                 ("bilstm_context_minus_bilstm_target", "BiLSTM: context − target")):
    c = RES["pubmed"]["paired_bootstrap"][k]
    print(f"{label}: Δ macro F1 {c['point_delta']:.4f} (paired 95% CI {c['paired_delta_ci95'][0]:.4f} to {c['paired_delta_ci95'][1]:.4f})")
""", tags=("check-standard",))
md("""
These PubMed numbers measure a different task on a different dataset. They are not comparable with any SciFact
claim-verification number in this notebook or in the final report.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "papersentry-venv", "display_name": "PaperSentry (project venv)",
                                "language": "python"}
nb["metadata"]["language_info"] = {"name": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT.relative_to(ROOT)} ({len(cells)} cells)")
