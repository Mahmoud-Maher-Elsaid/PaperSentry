"""Build notebooks/PaperSentry_Final.ipynb reproducibly (nbformat).

Markdown carries no hard-coded metric values. Every number in the executed notebook is printed by code from
v3/results/FINAL_JRV/final/summary.json (cells tagged `check-summary`, verified against summary.json after execution)
or, for the two context cells tagged `source:<file>`, from that named result file. Figures are drawn in the notebook
from the saved artifacts.
"""

import os
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("FINAL_JRV_NOTEBOOK", ROOT / "notebooks" / "PaperSentry_Final.ipynb"))
INLINE = ["data.py", "negatives.py", "model.py", "losses.py", "train.py", "calibrate.py", "decide.py", "evaluate.py"]

cells = []


def md(text):
    if re.search(r"\b0\.\d{3,}", text):
        raise ValueError("Markdown must not hard-code metric values: " + text[:80])
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text, tags=("check-summary",)):
    cell = nbf.v4.new_code_cell(text.strip())
    if tags:
        cell["metadata"]["tags"] = list(tags)
    cells.append(cell)


# ----------------------------------------------------------------------------------------------------- 1 title
md("""
# PaperSentry: Retrieval-Aligned Joint Verification of Scientific Claims

**Student:** Mahmoud Maher · **Registration no.:** 231000814 · **Course:** Natural Language Processing

**Final system:** FINAL_JRV (joint retrieval-aligned verifier). Every number below is printed by code from
`v3/results/FINAL_JRV/final/summary.json`, which is built only from independently verified result files
(Section 21); none is typed by hand. Cross-validation (CV) results are **development evidence** that was used for
model selection; the single sealed-reserve evaluation (Section 16b) is the **confirmatory** result.
""")
code("""
RUN_TRAINING = False   # True runs a reduced but real training job with the package code inlined below

import json, os, sys, hashlib, datetime, warnings, logging
from pathlib import Path
ROOT = Path.cwd().resolve()
while not (ROOT / "run_final.ps1").exists():
    ROOT = ROOT.parent
for rel in ("src", "v2/src", "v3/src"):
    sys.path.insert(0, str(ROOT / rel))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 140)
RESULTS = Path(os.environ.get("FINAL_JRV_RESULTS", ROOT / "v3/results/FINAL_JRV"))
RUNS = Path(os.environ.get("FINAL_JRV_RUNS", ROOT / "v3/runs/FINAL_JRV"))
NOTEBOOK = Path(os.environ.get("FINAL_JRV_NOTEBOOK", ROOT / "notebooks/PaperSentry_Final.ipynb"))
S = json.loads((RESULTS / "final/summary.json").read_text(encoding="utf-8"))
H = S["headline"]
COL = {"E1": "#257de0", "E1_CAL": "#f47230", "FINAL_JRV": "#00b894"}
LABELS = ["NEI", "SUPPORT", "CONTRADICT"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "figure.dpi": 110})
def f(x, d=4):
    return "n/a" if x is None else f"{x:.{d}f}"
print("summary run_id:", S["run_id"], "| generated:", S["generated_utc"])
print("project:", S["project"]["title"], "|", S["project"]["student"], S["project"]["registration"])
print("notebook executed:", datetime.date.today().isoformat())
""")

# ----------------------------------------------------------------------------------------------------- 2-4
md("""
## 2. Research motivation
Scientific claims spread faster than experts can check them. An automatic verifier must (1) find the abstracts that
bear on a claim, (2) decide whether each **supports** or **contradicts** it, or gives **not enough information**
(NEI), and (3) point to the sentences that justify the decision. The earlier PaperSentry pipeline (V3 E1) used two
separately trained SciBERT models: a sentence ranker and a verifier. A read-only audit of E1 found that its verifier
almost never answered NEI on the irrelevant abstracts that retrieval returns. Those abstracts produced most of its
false positives: the model had never been trained on the inputs it sees at test time. FINAL_JRV attacks exactly this
mismatch.

## 3. Problem definition
Given a claim *c* and a closed corpus of abstracts, the system outputs, for each of the top-*k* retrieved abstracts
*a*, a label *y* ∈ {SUPPORT, CONTRADICT, NEI} and a rationale *R* ⊆ sentences(*a*) with |R| ≤ 3. It has three stages:
**retrieval** (rank the corpus), **rationale selection** (pick evidence sentences) and **label prediction**.
Scoring follows the original SciFact task (Wadden et al., 2020):

* **Abstract level, label-only:** a predicted (non-NEI) abstract is correct if it is gold evidence for the claim and
  the label matches. *Label + rationale* additionally requires the predicted sentences to contain a complete gold
  rationale.
* **Sentence level:** a predicted sentence is correct if it belongs to a gold rationale that is fully predicted
  (*selection*), and, for *selection + label*, the abstract label is also correct.
* Precision divides by predicted items, recall by gold items, and F1 is their harmonic mean. A non-NEI label on any
  abstract outside the gold evidence set is a false positive, so abstention (NEI) is part of the task.

## 4. Datasets and provenance
Sources, versions, licences and checksums are recorded in `docs/final/DATASET_PROVENANCE.md`.

* **SciFact** (Wadden et al., EMNLP 2020; https://github.com/allenai/scifact): expert-written
  claims over a corpus of 5,183 PubMed abstracts with sentence-level rationales. PaperSentry uses the claims of the
  original train and dev releases, minus a **sealed internal reserve**, as its development pool. The official
  SciFact test labels are never used. **Licence:** the upstream `LICENSE.md` (since 2023-09-28) gives the claims
  CC BY 4.0 and the corpus abstracts ODC-By 1.0; the original 2020 release and the Hugging Face card give
  CC BY-NC 2.0. This notebook's non-commercial academic use is consistent with either. Abstract sentences printed below
  come from the SciFact corpus, derived from S2ORC / Semantic Scholar (Lo et al., 2020, ACL; ODC-By 1.0). See
  `THIRD_PARTY_NOTICES.md` and `docs/final/LICENCES_CORRECTION.md`.
* **PubMed 200k RCT** (Dernoncourt & Lee, IJCNLP 2017; https://github.com/Franck-Dernoncourt/pubmed-rct): sentence role
  classification, used by the earlier STANDARD stage. Its metrics are a different task and are reported separately
  (Section 22). No licence was found upstream; its text is not reproduced.
""")

# ----------------------------------------------------------------------------------------------------- 5 loading
md("## 5. Dataset loading and validation\nThe development pool is loaded through the access layer, which excludes the "
   "sealed reserve by construction. The checks below cover schema, label consistency, and split disjointness by claim "
   "and by group in all five folds. The reserve is represented **only by its claim IDs**; no reserve text or label is "
   "read here.")
code("""
from papersentry_v3.access import training_pool, shared_corpus, claim_label, RESERVE
from papersentry_v3.data import fold_data
from papersentry_v3 import seal
pool, corpus = training_pool(), shared_corpus()
reserve_ids = seal.sealed_ids(RESERVE)
print("development-pool claims:", len(pool), "| corpus abstracts:", len(corpus), "| reserve IDs (sealed):", len(reserve_ids))
schema_ok = all({"id", "claim", "evidence"} <= set(r) for r in pool)
labels_ok = all(len({x["label"] for x in rs}) == 1 for r in pool for rs in r["evidence"].values())
docs_ok = all(int(d) in corpus for r in pool for d in r["evidence"])
sents_ok = all(max(x["sentences"]) < len(corpus[int(d)]["abstract"]) for r in pool for d, rs in r["evidence"].items() for x in rs)
print("schema:", schema_ok, "| one label per gold abstract:", labels_ok, "| evidence docs in corpus:", docs_ok,
      "| rationale indices valid:", sents_ok)
groups = {int(k): v for k, v in json.loads((ROOT / "v3/protocol/groups.json").read_text())["A"]["assignment"].items()}
for k in range(5):
    fd = fold_data(k, "A")
    ids = [{r["id"] for r in x} for x in (fd.fit, fd.inner, fd.held)]
    g = [{groups.get(i, f"c{i}") for i in s} for s in ids]
    disjoint = not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    gdisjoint = not (g[0] & g[1] or g[0] & g[2] or g[1] & g[2])
    no_reserve = not (set().union(*ids) & reserve_ids)
    print(f"fold {k}: fit {len(ids[0])}, inner {len(ids[1])}, outer {len(ids[2])} | claim-disjoint {disjoint} | "
          f"group-disjoint {gdisjoint} | no reserve ID {no_reserve}")
    assert disjoint and gdisjoint and no_reserve
""", tags=())

# ----------------------------------------------------------------------------------------------------- 6 EDA
md("## 6. Exploratory data analysis")
code("""
lab = pd.Series([claim_label(r) for r in pool]).value_counts()
sent_counts = pd.Series([len(d["abstract"]) for d in corpus.values()])
evid_per_claim = pd.Series([len(r["evidence"]) for r in pool]).value_counts().sort_index()
fig, ax = plt.subplots(1, 3, figsize=(11, 2.8))
ax[0].hist(sent_counts, bins=30, color="#257de0"); ax[0].set_title("Sentences per corpus abstract"); ax[0].set_xlabel("sentences")
ax[1].bar(lab.index, lab.values, color="#257de0"); ax[1].set_title("Claim-level label, development pool")
ax[2].bar(evid_per_claim.index.astype(str), evid_per_claim.values, color="#257de0"); ax[2].set_title("Gold evidence abstracts per claim")
plt.tight_layout(); plt.show()
print(lab.to_string())
print("median sentences per abstract:", int(sent_counts.median()), "| max:", int(sent_counts.max()))
""", tags=())

# ----------------------------------------------------------------------------------------------------- 7 tokenisation
md("""
## 7. Preprocessing and tokenisation
Input to the verifier is `[CLS] claim [SEP] title [SEP] s1 [SEP] s2 [SEP] … sn [SEP]`, built with the local SciBERT
(scivocab, uncased) tokenizer, with the claim capped at 64 tokens and the title at 48. One 512-token window would cut
off a sizeable share of gold rationale sentences (measured below). Long abstracts are therefore split into
**consecutive whole-sentence windows** that each repeat the claim and title. No sentence is split, and no gold
rationale sentence is lost.
""")
code("""
ds = json.loads((RESULTS / "data_stats.json").read_text())
print("tokens per (claim, abstract) input: P50", int(ds["p50"]), "| P90", round(ds["p90"]), "| P95", round(ds["p95"]),
      "| P99", round(ds["p99"]), "| max", ds["max"])
print("gold rationale sentences beyond a single window: at 384 tokens", f"{ds['rationale_truncated_at_384']:.1%}",
      "| at 512 tokens", f"{ds['rationale_truncated_at_512']:.1%}")
dsa = S["data_stats_plan_a"]
print("with sentence windows (Plan A training data): gold rationale sentences", dsa["gold_rationale_sentences"],
      "| dropped:", dsa["gold_rationale_sentences_dropped_by_truncation"], "| zero lost:", dsa["zero_gold_rationale_sentences_lost"])
from transformers import AutoTokenizer
from final_jrv.config import scibert_path
from final_jrv.data import Encoder
tok = AutoTokenizer.from_pretrained(scibert_path())
enc = Encoder(tok, 512)
lens, nwin = [], []
for r in pool[:300]:
    for d in list(r["evidence"])[:1]:
        doc = corpus[int(d)]
        ws = enc.windows(r["claim"], doc["title"], doc["abstract"])
        nwin.append(len(ws)); lens += [len(w.input_ids) for w in ws]
fig, ax = plt.subplots(1, 2, figsize=(9, 2.6))
ax[0].hist(lens, bins=30, color="#257de0"); ax[0].set_title("Window length (tokens), 300 gold pairs"); ax[0].axvline(512, color="#666", ls="--")
vc = pd.Series(nwin).value_counts().sort_index(); ax[1].bar(vc.index.astype(str), vc.values, color="#257de0"); ax[1].set_title("Windows per abstract")
plt.tight_layout(); plt.show()
""", tags=())

# ----------------------------------------------------------------------------------------------------- 8 labels
md("""
## 8. Label distributions and window supervision (D-041)
Each training window is labelled by one of four rules:
1. A window of a gold abstract that holds a gold rationale sentence takes the abstract's label.
2. A window of a gold abstract without a rationale sentence becomes NEI, with label smoothing 0.1 and weight 0.5.
3. Every window of an annotated NEI abstract becomes NEI at full weight.
4. Every window of a retrieval-mined negative becomes NEI, with smoothing 0.1 and rationale weight 0.5.

The counts below come from the Plan A training job (full development pool, first epoch).
""")
code("""
by_rule = pd.Series(dsa["epoch1_windows_by_rule"])
fig, ax = plt.subplots(1, 2, figsize=(10, 2.6))
ax[0].barh(by_rule.index, by_rule.values, color="#257de0"); ax[0].set_title("Training windows by rule (epoch 1)")
ax[1].bar(LABELS, dsa["epoch1_window_label_counts_NEI_SUP_CON"], color=["#9a9a9a", COL["FINAL_JRV"], COL["E1_CAL"]])
ax[1].set_title("Window labels (epoch 1)")
plt.tight_layout(); plt.show()
print({"gold pairs": dsa["gold_pairs"], "annotated NEI pairs": dsa["judged_nei_pairs"], "mined NEI per epoch": dsa["mined_per_epoch"],
       "abstracts needing >1 window (epoch 1)": dsa["epoch1_abstracts_needing_multiple_windows"]})
print("mining exclusions:", dsa["mining"])
""", tags=())

# ----------------------------------------------------------------------------------------------------- 9 architecture
md("## 9. Architecture\nThe pipeline (top) and the joint verifier (bottom), drawn from code.")
code("""
from matplotlib.patches import FancyBboxPatch
def box(ax, x, y, w, h, text, fc="#cce3fd", ec="#257de0"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)
def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))
fig, ax = plt.subplots(figsize=(11, 2.0)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
steps = [("Claim", 0.0), ("Frozen hybrid retrieval\\nBM25 + MiniLM, RRF\\ntop-k of 5,183", 0.15),
         ("Sentence windows\\n[CLS] claim [SEP] title\\n[SEP] s_i [SEP] ...", 0.36), ("Joint SciBERT verifier\\nper window", 0.57),
         ("aggregate_abstract\\nT, k, tau_label, tau_rat", 0.76), ("label + rationale\\n+ confidence", 0.93)]
for i, (t, x) in enumerate(steps):
    box(ax, x, 0.25, 0.12 if i in (0, 5) else 0.17, 0.5, t, fc="#e8f8f3" if i == 3 else "#cce3fd", ec=COL["FINAL_JRV"] if i == 3 else "#257de0")
for a, b in ((0.12, 0.15), (0.32, 0.36), (0.53, 0.57), (0.74, 0.76), (0.93 - 0.0, 0.93)):
    arrow(ax, a, 0.5, b, 0.5)
ax.set_title("PaperSentry FINAL_JRV pipeline", fontsize=9); plt.show()
fig, ax = plt.subplots(figsize=(11, 2.6)); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
toks = ["[CLS]", "claim", "[SEP]", "title", "[SEP]", "s1", "[SEP]", "s2", "[SEP]", "s3", "[SEP]"]
for i, t in enumerate(toks):
    box(ax, 0.02 + i * 0.085, 0.02, 0.075, 0.16, t, fc="#f2f2f2", ec="#999")
box(ax, 0.02, 0.33, 0.925, 0.2, "SciBERT encoder (scivocab, 12 layers), shared by both heads", fc="#e8f8f3", ec=COL["FINAL_JRV"])
for i in range(len(toks)):
    arrow(ax, 0.057 + i * 0.085, 0.18, 0.057 + i * 0.085, 0.33)
box(ax, 0.0, 0.7, 0.2, 0.22, "Label head on [CLS]\\nsoftmax: NEI / SUP / CON\\nweighted, smoothed CE")
box(ax, 0.42, 0.7, 0.36, 0.22, "Rationale head on each sentence's closing [SEP]\\nsigmoid P(rationale), BCE with pos_weight")
arrow(ax, 0.057, 0.53, 0.1, 0.7)
for i in (6, 8, 10):
    arrow(ax, 0.057 + i * 0.085, 0.53, 0.6, 0.7)
ax.text(0.82, 0.8, "L = L_label + lambda * L_rationale\\n(lambda = 5 for C1)", fontsize=8, va="center")
ax.set_title("Joint verifier: one encoder, two heads", fontsize=9); plt.show()
""", tags=())

# ----------------------------------------------------------------------------------------------------- 10 source
md("""
## 10. Model implementation (package source, inlined)
The following cells hold the exact source of the package modules for data and windowing (`data.py`), negative mining
(`negatives.py`), the model (`model.py`), losses (`losses.py`), the training loop with early stopping and
checkpointing (`train.py`), calibration (`calibrate.py`), the abstract decision rule `aggregate_abstract`
(`decide.py`) and evaluation (`evaluate.py`). Running them defines the same functions the pipeline uses. A check
cell then proves that they are byte-identical to the package files.
""")
for name in INLINE:
    rel = f"v3/src/final_jrv/{name}"
    cells.append(nbf.v4.new_code_cell(f"# INLINED SOURCE: {rel}\n" + (ROOT / rel).read_text(encoding="utf-8")))
code("""
for cell_name in %r:
    rel = f"v3/src/final_jrv/{cell_name}"
    body = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code" and "".join(c["source"]).startswith("# INLINED SOURCE: " + rel)]
    inline = "".join(body[0]["source"]).split("\\n", 1)[1]
    assert hashlib.sha256(inline.encode()).hexdigest() == hashlib.sha256((ROOT / rel).read_text(encoding="utf-8").encode()).hexdigest(), rel
print("inlined sources are byte-identical to the package files:", %r)
""" % (INLINE, INLINE), tags=())

# ----------------------------------------------------------------------------------------------------- 11 config
md("""
## 11. Training configuration and class imbalance
The optimiser is AdamW (weight decay 0.01, none on bias or LayerNorm), with learning rate 2e-5 for the encoder and
1e-4 for the heads. The schedule warms up linearly over 6% of a 12-epoch schedule, then decays linearly to 10%.
Training uses micro-batch 16 (set by the memory probe, effective batch 16), bf16 autocast, gradient clipping at 1.0
and dropout 0.1. Early stopping monitors inner-validation end-to-end label-only F1 under the default rule (k = 3,
τ_rat = 0.5), with patience 3 and minimum improvement 2e-3, and restores the best epoch.

Two weightings handle class imbalance. Label class weights are w_c = clip(√(N / (3·N_c)), 0.5, 5), computed from the
first epoch's window labels. The rationale BCE uses pos_weight = clip(N_neg / N_pos, 1, 10).
""")
code("""
import yaml
cfg = yaml.safe_load((ROOT / "v3/configs/final_jrv.yaml").read_text())
print(json.dumps({k: cfg[k] for k in ("train", "candidates", "negatives", "gates")}, indent=1)[:1800])
print("class weights NEI/SUP/CON (Plan A):", [round(x, 3) for x in dsa["class_weights_NEI_SUP_CON"]],
      "| rationale pos_weight:", round(dsa["rationale_pos_weight"], 3))
fm = S["final_model"]
print("final model:", fm["candidate"], "| Tier", fm["tier"], "| Plan", fm["plan"], "| fixed epochs", fm["fixed_epochs"],
      "(median of CV best epochs", fm["cv_best_epochs"], ")")""", tags=())
code("""
if RUN_TRAINING:
    import runpy
    runpy.run_path(str(ROOT / "v3/final_jrv_run.py"), run_name="not_main")
    from final_jrv import orchestrate
    from final_jrv.train import run_job
    ctx, fd = orchestrate.context(), orchestrate.fold(0)
    rep = run_job(ctx, "notebook", cfg["candidates"]["C1"], cfg["seed"], ROOT / ".tmp/notebook_run",
                  fd.fit, fd.inner, orchestrate.device(), fixed_epochs=2)
    print(pd.DataFrame(rep["history"])[["epoch", "train_loss", "f1", "val_nll", "nei_detection"]])
else:
    print("RUN_TRAINING is False: the frozen checkpoint and saved results are used")
""", tags=())

# ----------------------------------------------------------------------------------------------------- 12 methodology
md("""
## 12. Evaluation methodology
* **Nested grouped cross-validation (Protocol A).** There are 5 outer folds. Claims linked by paraphrase, negation or
  shared evidence form groups, and a group never crosses a split. Inside each outer-training split, a group-disjoint
  inner-validation slice is used for early stopping, the temperature, the thresholds and *k*. Outer-fold labels are
  used only to score.
* **Gates (fixed before training).**
  * G1: on fold 0, the selected candidate's tuned inner F1 must exceed that of E1_CAL, the saved E1 models with the
    same calibration grid.
  * G2: on at least 3 outer folds, mean F1 must beat both E1 and E1_CAL, and the lower CI bound of the paired ΔF1
    versus E1_CAL must be above 0.
  * If a gate fails, the fallback ladder applies: Tier 2 (E1_CAL), then Tier 3 (E1).
* **Freeze.** Plan A retrains the selected candidate on the full pool for the median best epoch. It is calibrated on
  pooled out-of-fold predictions, which is an approximation for the retrained model. The checkpoint, configuration,
  calibration, retriever signature and source hashes go into a committed manifest, together with the declared
  comparators.
* **Sealed reserve, crash-safe (D-044).**
  * R1 unseals once, reads claim text only, predicts, writes and hashes the predictions, and commits the hash.
  * R2 reads the labels and scores.
  * Rescoring the same hash-verified file is allowed and is logged; re-predicting is refused.
* **Uncertainty.** 95% CIs come from a bootstrap over claim groups (2,000 resamples, fixed seed). Paired ΔF1 uses the
  same resampled groups. Training used a single seed, so seed variance is not measured.
""")

# ----------------------------------------------------------------------------------------------------- 13 retrieval
md("## 13. Retrieval evaluation\nRecall@k of gold evidence abstracts under the frozen, label-free hybrid retriever.")
code("""
r_cv, r_res = S["cv"]["retrieval"], S["reserve"]["retrieval"]
print("CV claims:     ", {k: f(v) for k, v in r_cv.items()})
print("reserve claims:", {k: f(v) for k, v in r_res.items() if v is not None}, "|", S["reserve"]["retrieval_note"])
ks = [int(k.split("@")[1]) for k in r_cv]
fig, ax = plt.subplots(figsize=(5, 2.6))
ax.plot(ks, list(r_cv.values()), marker="o", color=COL["E1"], label="CV claims")
rk = {int(k.split("@")[1]): v for k, v in r_res.items() if v is not None}
ax.plot(list(rk), list(rk.values()), marker="s", color=COL["FINAL_JRV"], label="reserve claims")
ax.set_xscale("log"); ax.set_xticks(ks, [str(k) for k in ks]); ax.set_ylim(0.5, 1); ax.set_xlabel("k"); ax.set_ylabel("Recall@k")
ax.legend(frameon=False); plt.show()
""")

# ----------------------------------------------------------------------------------------------------- 14-16 CV
md("## 14. Evidence-selection evaluation (sentence level, CV pooled)")
code("""
tot = S["cv"]["pooled_totals"]
rows = []
for n in ("E1", "E1_CAL", "FINAL_JRV"):
    for m in ("sentence_selection", "sentence_selection_label"):
        v = tot[n][m]; rows.append({"system": n, "metric": m, "P": f(v["precision"]), "R": f(v["recall"]), "F1": f(v["f1"])})
print(pd.DataFrame(rows).to_string(index=False))
""")
md("## 15. Verification evaluation (pair level over retrieved top-k abstracts, CV pooled)\nNon-evidence abstracts "
   "count as gold NEI. The classification report gives per-class precision, recall and F1.")
code("""
for n, key in (("FINAL_JRV", "pairs_FINAL_JRV"), ("E1_CAL", "pairs_E1_CAL")):
    p = S["cv"][key]
    print(n, "| NEI on non-evidence:", f"{p['nei_detection_on_non_evidence']:.1%}",
          "| share of false positives from non-evidence:", f"{p['false_positive_share_from_non_evidence']:.1%}",
          "| abstract-level ECE", f(p["ece"]), "Brier", f(p["brier"]))
    print(pd.DataFrame(p["per_class"]).T.map(lambda x: f(x) if isinstance(x, float) else x).to_string(), "\\n")
""")
md("## 16a. End-to-end evaluation on cross-validation (development evidence)")
code("""
rows = []
for n, key in (("FINAL_JRV", "final_jrv"), ("E1_CAL", "e1_cal"), ("E1", "e1")):
    rows.append({"system": n, "mean outer F1": f(H[f"cv_mean_f1_{key}"]), "pooled P": f(H[f"cv_pooled_precision_{key}"]),
                 "pooled R": f(H[f"cv_pooled_recall_{key}"]), "pooled F1": f(H[f"cv_pooled_f1_{key}"]),
                 "95% CI": f"[{f(H[f'cv_pooled_f1_{key}_ci_lo'])}, {f(H[f'cv_pooled_f1_{key}_ci_hi'])}]",
                 "label+rationale F1": f(S["cv"]["pooled_totals"][n]["abstract_label_rationale"]["f1"])})
print(pd.DataFrame(rows).to_string(index=False))
print("\\nper-fold outer F1:"); print(pd.DataFrame(S["cv"]["per_fold_f1"]).T.map(f).to_string())
print("\\npaired ΔF1 FINAL_JRV - E1_CAL:", f(H["cv_delta_vs_e1_cal"]), f"[{f(H['cv_delta_vs_e1_cal_ci_lo'])}, {f(H['cv_delta_vs_e1_cal_ci_hi'])}]")
g = S["gates"]
print("G1:", "PASS" if g["G1"]["pass"] else "FAIL", "| selected inner F1", f(H["g1_selected_inner_f1"]), "vs E1_CAL", f(H["g1_e1_cal_inner_f1"]))
print("G2:", "PASS" if g["G2"]["pass"] else "FAIL", "| folds", g["G2"]["folds"])
""")
md("""
## 16b. Confirmatory result: sealed internal reserve (single access)
The frozen FINAL_JRV system was evaluated once on the sealed reserve. E1 and E1_CAL were declared as comparators in
the committed freeze manifest before the seal was opened. They were scored in the same single pass, from the same
hash-recorded predictions file, and no reserve prediction was made afterwards.
""")
code("""
res = S["reserve"]
print("claims:", res["claims"], "| frozen system: FINAL_JRV", fm["candidate"], "Tier", fm["tier"], "Plan", fm["plan"])
rows = []
for m in ("abstract_label_only", "abstract_label_rationale", "sentence_selection", "sentence_selection_label"):
    v, ci = res["FINAL_JRV"][m], res["FINAL_JRV_ci95"][m]["ci95"]
    rows.append({"metric": m, "P": f(v["precision"]), "R": f(v["recall"]), "F1": f(v["f1"]), "F1 95% CI": f"[{f(ci[0])}, {f(ci[1])}]"})
print(pd.DataFrame(rows).to_string(index=False))
print("\\npre-declared comparators, same pass (abstract label-only):")
for n in ("E1_CAL", "E1"):
    v, ci = res["comparators"][n]["totals"]["abstract_label_only"], res["comparators"][n]["ci95"]["abstract_label_only"]["ci95"]
    print(f"  {n:7s} P {f(v['precision'])} R {f(v['recall'])} F1 {f(v['f1'])} CI [{f(ci[0])}, {f(ci[1])}]")
print("paired ΔF1 FINAL_JRV - E1_CAL on the reserve:", f(H["reserve_delta_vs_e1_cal"]),
      f"[{f(H['reserve_delta_vs_e1_cal_ci_lo'])}, {f(H['reserve_delta_vs_e1_cal_ci_hi'])}]")
print("paired ΔF1 FINAL_JRV - E1 on the reserve:", f(H["reserve_delta_vs_e1"]),
      f"[{f(H['reserve_delta_vs_e1_ci_lo'])}, {f(H['reserve_delta_vs_e1_ci_hi'])}]",
      "| in CV:", f(H["cv_delta_vs_e1"]), f"[{f(H['cv_delta_vs_e1_ci_lo'])}, {f(H['cv_delta_vs_e1_ci_hi'])}]")
p = res["FINAL_JRV_pairs"]
print("NEI on non-evidence:", f"{p['nei_detection_on_non_evidence']:.1%}", "| false positives from non-evidence:",
      f"{p['false_positive_share_from_non_evidence']:.1%}", "| ECE", f(p["ece"]), "| Brier", f(p["brier"]))
print("per-class F1:", {c: f(v["f1"]) for c, v in p["per_class"].items()})
""")
md("""
**Interpretation (stated neutrally).** The reserve F1 of FINAL_JRV is lower than its mean outer-fold F1. The
outer-fold results were used for model selection (gates, candidate and epochs), so they are development evidence, and
some optimism in them is expected. The cause of the gap has not been measured, and none is claimed. On the reserve,
FINAL_JRV's F1 is below E1_CAL's, and the 95% CI of the paired difference includes zero. The reserve therefore does
not confirm the CV advantage of FINAL_JRV over E1_CAL: **FINAL_JRV's cross-validation advantage over E1_CAL did not
replicate on the reserve.** Both systems scored higher F1 than E1 as frozen. For FINAL_JRV the paired ΔF1 against E1
has a 95% CI above zero on the reserve and in CV (printed by the cell above); E1_CAL gains as much, so the gain is
credited to calibrated abstention rather than to the joint architecture. The reserve has 117
claims, so the intervals are wide. On CV, FINAL_JRV's advantage holds only for the label decision. At the sentence
level, and for label + rationale, E1_CAL scores higher (Sections 14 and 16a): E1's dedicated sentence ranker selects
rationales better than the joint model's rationale head under the chosen threshold.
""")

# ----------------------------------------------------------------------------------------------------- 17 figures
md("## 17. Confusion matrices, P/R/F1 comparisons and training curves")
code("""
def confusion(ax, m, title):
    m = np.array(m, float); norm = m / np.maximum(1, m.sum(1, keepdims=True))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{int(m[i, j])}\\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else "black")
    ax.set_xticks(range(3), LABELS, fontsize=7); ax.set_yticks(range(3), LABELS, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("gold"); ax.set_title(title, fontsize=9)
fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
confusion(ax[0], S["cv"]["pairs_FINAL_JRV"]["confusion_rows_gold_cols_pred"], "FINAL_JRV, CV pooled")
confusion(ax[1], res["FINAL_JRV_pairs"]["confusion_rows_gold_cols_pred"], "FINAL_JRV, sealed reserve")
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(1, 2, figsize=(10, 3), gridspec_kw={"width_ratios": [1.3, 1]})
w = 0.26
for i, n in enumerate(("E1", "E1_CAL", "FINAL_JRV")):
    xs = np.arange(3) + (i - 1) * w
    t = S["cv"]["pooled_totals"][n]["abstract_label_only"]
    ax[0].bar(xs, [t["precision"], t["recall"], t["f1"]], w - 0.03, color=COL[n], label=n)
    r = res["FINAL_JRV"]["abstract_label_only"] if n == "FINAL_JRV" else res["comparators"][n]["totals"]["abstract_label_only"]
    ax[1].bar(xs, [r["precision"], r["recall"], r["f1"]], w - 0.03, color=COL[n], alpha=1 if n == "FINAL_JRV" else 0.55)
for a, t in ((ax[0], "CV pooled (development)"), (ax[1], "Sealed reserve (confirmatory)")):
    a.set_xticks(range(3), ["Precision", "Recall", "F1"]); a.set_ylim(0, 1); a.set_title(t, fontsize=9)
ax[0].legend(frameon=False, fontsize=7, ncol=3); plt.tight_layout(); plt.show()
import csv
fig, ax = plt.subplots(1, 3, figsize=(12, 2.8))
sel = S["screening"]["selected"]
for k in S["cv"]["folds"]:
    hist = list(csv.DictReader((RUNS / f"{sel}/fold-{k}/seed-{S['seed']}/curves.csv").open(encoding="utf-8")))
    ep = [int(h["epoch"]) for h in hist]
    ax[0].plot(ep, [float(h["train_loss"]) for h in hist], label=f"fold {k}")
    ax[1].plot(ep, [float(h["val_nll"]) for h in hist], label=f"fold {k}")
    ax[2].plot(ep, [float(h["f1"]) for h in hist], label=f"fold {k}")
pa = list(csv.DictReader((RUNS / "FINAL_A/curves.csv").open(encoding="utf-8")))
ax[0].plot([int(h["epoch"]) for h in pa], [float(h["train_loss"]) for h in pa], "k--", label="Plan A")
for a, t in zip(ax, ("training loss (joint)", "inner-validation NLL (windows)", "inner-validation F1 (default rule)")):
    a.set_title(t, fontsize=9); a.set_xlabel("epoch")
ax[0].legend(frameon=False, fontsize=7); plt.tight_layout(); plt.show()
for k, u in S["training"]["cv_units"].items():
    print(f"fold {k}: status {u['status']}, epochs {u['epochs_run']}, best epoch {u['best_epoch']}, peak GPU {u['peak_gpu_gib']:.2f} GiB")
""", tags=())
md("### Calibration and the threshold grid")
code("""
print("temperatures (fit range 0.05-20):")
for k, v in S["temperatures"].items():
    print(f"  {k:30s} T = {v['T']:.4f}  at limit: {v['at_limit']}")
print("FINAL_JRV temperature at a limit:", S["findings"]["final_jrv_temperature_at_limit"] or "none",
      "| E1_CAL at the limit on:", len(S["findings"]["e1_cal_temperature_at_limit"]), "folds")
pa_cal = S["final_model"]["plan_a_abstract_ece_brier"]
print("Plan A pooled out-of-fold abstract-level ECE before/after T:", f(pa_cal["before"]["ece"]), "/", f(pa_cal["after"]["ece"]),
      "| Brier", f(pa_cal["before"]["brier"]), "/", f(pa_cal["after"]["brier"]))
print("reserve abstract-level ECE", f(H["reserve_ece"]), "| Brier", f(H["reserve_brier"]))
fa_cal = json.loads((RUNS / "FINAL_A/calib.json").read_text())
grid = pd.DataFrame([g for g in fa_cal["grid"] if g["tau_rat"] == fa_cal["tau_rat"]]).pivot(index="k", columns="tau_label", values="f1")
fig, ax = plt.subplots(1, 2, figsize=(12, 2.8), gridspec_kw={"width_ratios": [2, 1]})
im = ax[0].imshow(grid.values, cmap="Blues", aspect="auto"); ax[0].grid(False)
ax[0].set_xticks(range(grid.shape[1]), [f"{c:.2f}" for c in grid.columns], fontsize=7); ax[0].set_yticks(range(grid.shape[0]), grid.index)
ax[0].set_xlabel("tau_label"); ax[0].set_ylabel("k"); ax[0].set_title(f"pooled OOF F1 grid (tau_rat = {fa_cal['tau_rat']})", fontsize=9)
fig.colorbar(im, ax=ax[0], fraction=0.03)
rel = [b for b in fa_cal["calibration"]["abstract_level"]["after"]["reliability"] if b[2] > 0]
ax[1].plot([0, 1], [0, 1], "--", color="#888"); ax[1].plot([b[3] for b in rel], [b[4] for b in rel], "o-", color=COL["FINAL_JRV"])
ax[1].set_xlabel("mean confidence"); ax[1].set_ylabel("accuracy"); ax[1].set_title("reliability, pooled OOF", fontsize=9)
plt.tight_layout(); plt.show()
""")

# ----------------------------------------------------------------------------------------------------- 18 errors
md("## 18. Error analysis (development predictions only)\nReal outer-fold predictions of FINAL_JRV: remaining "
   "false positives on non-evidence abstracts, CONTRADICT errors, and missed evidence. No reserve claim is shown.")
code("""
errors = {"NEI false positive (non-evidence abstract labelled)": [], "CONTRADICT error": [], "missed evidence (gold abstract predicted NEI)": []}
for k in S["cv"]["folds"]:
    rows = {r["id"]: r for r in fold_data(k, "A").held}
    for line in (RUNS / f"{sel}/fold-{k}/seed-{S['seed']}/predictions_outer.jsonl").read_text(encoding="utf-8").splitlines():
        p = json.loads(line); r = rows[p["claim_id"]]
        gold = {int(d): rs[0]["label"] for d, rs in r["evidence"].items()}
        g = gold.get(p["doc_id"])
        if p["label"] != "NEI" and g is None:
            errors["NEI false positive (non-evidence abstract labelled)"].append((r, p, "NEI"))
        elif g == "CONTRADICT" and p["label"] != "CONTRADICT":
            errors["CONTRADICT error"].append((r, p, g))
        elif g is not None and p["label"] == "NEI":
            errors["missed evidence (gold abstract predicted NEI)"].append((r, p, g))
for kind, items in errors.items():
    print(f"\\n== {kind}: {len(items)} pairs; three examples")
    for r, p, g in items[:3]:
        doc = corpus[p["doc_id"]]
        print(f"- claim: {r['claim'][:160]}\\n  abstract: {doc['title'][:120]}\\n  predicted {p['label']} (confidence {p['confidence']:.2f}),"
              f" gold {g}; rationale {[doc['abstract'][i][:80] for i in p['sentences']][:1]}")
""", tags=())

# ----------------------------------------------------------------------------------------------------- 19 IG
md("""
## 19. Explainability
Integrated Gradients (Sundararajan et al., 2017) is computed on the label logit of the window that decided the
abstract. It uses adaptive Gauss–Legendre quadrature with completeness and stability checks, reused from V2, and
attributions are shown only when the quadrature converged. The rationale head's sentence probabilities are shown
next to them. Three development claims are scored live with the frozen checkpoint, whose hash is verified on load.
""")
code("""
import runpy
os.environ["FINAL_JRV_IG_MAX"] = "512"   # quadrature cap; attributions are withheld unless completeness and stability pass
runpy.run_path(str(ROOT / "v3/final_jrv_run.py"), run_name="not_main")
from final_jrv.pipeline import Pipeline
pipe = Pipeline()
print("checkpoint verified:", pipe.manifest["files"]["weights"]["path"], "| device:", pipe.device)
print("selection rule: the first development claims (fold-0 outer, with evidence) whose IG converged; at most 6 tried")
shown, tried = 0, 0
for r in [r for r in fold_data(0, "A").held if r["evidence"]]:
    if shown == 3 or tried == 6:
        break
    tried += 1
    out = pipe.verify(r["claim"])
    top = next((d for d in out if d["label"] != "NEI"), None)
    print("\\nclaim:", r["claim"][:150])
    for d in out:
        print(f"  rank {d['rank']} doc {d['doc_id']}: {d['label']} (confidence {d['confidence']:.2f}), rationale {d['rationale']}")
    if top is None:
        print("  all retrieved abstracts NEI: nothing to attribute"); continue
    doc = corpus[top["doc_id"]]
    probs = top["sentence_probabilities"] or []
    for i in top["rationale"]:
        print(f"  rationale sentence {i} (P = {probs[i]:.2f}): {doc['abstract'][i][:140]}")
    ig = pipe.explain(r["claim"], top["doc_id"], top["label"])
    last = ig["diagnostics"][-1]
    print("  IG status:", ig["status"], "| steps", last["steps"], "| completeness residual", round(last["completeness_residual"], 4))
    if not ig["attribution"]:
        continue
    shown += 1
    toks = [(t, a) for t, a in zip(ig["tokens"], ig["attribution"]) if t not in ("[CLS]", "[SEP]", "[PAD]")]
    top_toks = sorted(toks, key=lambda t: -abs(t[1]))[:14]
    fig, ax = plt.subplots(figsize=(8, 1.9))
    ax.bar(range(len(top_toks)), [a for _, a in top_toks], color=[COL["FINAL_JRV"] if a > 0 else COL["E1_CAL"] for _, a in top_toks])
    ax.set_xticks(range(len(top_toks)), [t for t, _ in top_toks], rotation=45, fontsize=7)
    ax.set_title(f"IG attributions toward {top['label']} (14 largest |attribution|; green raises, orange lowers the logit)", fontsize=8)
    plt.show()
print(f"\\nIG converged for {shown} of {tried} claims tried")
""", tags=())

# ----------------------------------------------------------------------------------------------------- 20 ablation
md("""
## 20. Ablation and controlled comparison
* **E1 → E1_CAL** isolates the effect of calibration and abstention alone: same models, new temperature, k and
  thresholds.
* **E1_CAL → FINAL_JRV** isolates the effect of retraining one joint model with window supervision and
  retrieval-mined negatives.
* **C1 vs C2** varies the number of mined negatives (4 vs 8 per claim). **C0** removes the rationale loss (λ = 0). C0
  is an ablation only and was never eligible for selection.
""")
code("""
print("CV mean outer F1: E1", f(H["cv_mean_f1_e1"]), "-> E1_CAL", f(H["cv_mean_f1_e1_cal"]), "-> FINAL_JRV", f(H["cv_mean_f1_final_jrv"]))
print("reserve F1:       E1", f(H["reserve_e1_f1"]), "-> E1_CAL", f(H["reserve_e1_cal_f1"]), "-> FINAL_JRV", f(H["reserve_f1"]))
sc = S["screening"]
bars = {c: v["inner_f1"] for c, v in sc["candidates"].items()}
if sc["C0_ablation"]:
    bars["C0 (ablation)"] = sc["C0_ablation"]["inner_f1"]
bars["E1_CAL"] = sc["E1_CAL_inner_f1"]
print("fold-0 tuned inner F1:", {k: f(v) for k, v in bars.items()}, "| C0 status:", sc["C0_status"])
print("C0 inner F1 above the selected candidate:", S["findings"]["c0_inner_f1_above_selected"])
fig, ax = plt.subplots(figsize=(5.5, 2.4))
ax.bar(list(bars), list(bars.values()), color=[COL["FINAL_JRV"], COL["E1"], COL["E1_CAL"], "#9a9a9a"][:len(bars)])
ax.set_ylim(0, 1); ax.set_title("fold-0 tuned inner-validation F1 (screening)", fontsize=9); plt.show()
""")
md("""
The C0 ablation, which has no rationale loss, reached a higher fold-0 inner F1 than the selected C1. It was trained
only on fold 0 and only as an ablation, so it is not evidence that removing the rationale head would generalise
better. C0 cannot output rationales, and those are required by the task.
""")
md("> **Oracle diagnostic — not a trained-model result.** The E1 audit estimated what E1 would score if its "
   "predictions on non-evidence abstracts were removed (an upper bound, not a model). Read from "
   "`v3/docs/E1_results_audit_stats.json`.")
code("""
audit = json.loads((ROOT / "v3/docs/E1_results_audit_stats.json").read_text())
o = audit["pipeline"]["oracle_documents"]["abstract_label_only"]["f1"]
print("Oracle diagnostic (E1 with non-evidence predictions removed), abstract label-only F1, mean over E1 seeds:", o["mean"], "sd", o["sd"])
""", tags=("source:v3/docs/E1_results_audit_stats.json",))

# ----------------------------------------------------------------------------------------------------- 21 verification
md("## 21. Independent verification\n`scripts/phase2_independent_verify.py` recomputes every recorded metric. It imports "
   "none of the training, evaluation, aggregation or scoring code; it re-implements the SciFact rules, the decision "
   "rule, the bootstrap and ECE from their specifications.")
code("""
iv = json.loads((RESULTS / "phase2/INDEPENDENT_VERIFICATION.json").read_text())
vs = S["verification"]["summary"]
print("checks:", vs["checks"], "| MATCH:", vs["MATCH"], "| MISMATCH:", vs["MISMATCH"], "| blocking:", vs["blocking_mismatches"])
print("decisions re-derived from saved window scores:", S["verification"]["decision_rule_reapplied"])
print("official allenai scorer:", S["verification"]["official_scorer"]["status"])
for e in S["verification"]["official_scorer"]["equivalence_evidence"]:
    print(" -", e)
print("sources changed after the freeze (orchestration only):", S["verification"]["sources_changed_after_freeze"])
heads = [c for c in iv["checks"] if c["headline"]]
print(pd.DataFrame(heads)[["metric", "status"]].groupby("status").size().to_string())
""", tags=())

# ----------------------------------------------------------------------------------------------------- 22 limits
md("""
## 22. PubMed 200k RCT sentence classification (separate task, STANDARD stage)

**This is a different task from SciFact claim verification.** PubMed 200k RCT is *sentence classification*: each
sentence of a randomised-controlled-trial abstract gets its rhetorical role (BACKGROUND, OBJECTIVE, METHODS,
RESULTS, CONCLUSIONS). "Context" models also read the neighbouring sentences. Its accuracy and macro F1 are not
comparable with any claim-verification F1 in this notebook. The highlighted result below is the best PubMed
classifier, SciBERT with context, printed from the saved STANDARD results.

**Training data.** These PubMed models were trained on a fixed 2,500-abstract subset of the PubMed 200k RCT
training split, which is 1.3% of its 190,654 training abstracts (`configs/profiles.json:3`, applied in
`src/papersentry/data/prepare.py:197`), and evaluated on the full test split of 29,493 sentences. Published results
trained on the full split are therefore not directly comparable.
""")
code("""
std = S["context"]["standard_pubmed"]
best = std["models"]["scibert_context"]
print("source:", std["source"])
print(f"HIGHLIGHT  SciBERT (with context): accuracy {best['accuracy']:.4f} | macro F1 {best['macro_f1']:.4f} | "
      f"{best['n']:,} test sentences")
lo, hi = std["context_effect_scibert"]["ci95"]
print(f"context effect (SciBERT context − target): Δ macro F1 {std['context_effect_scibert']['point_delta']:.4f} "
      f"(paired 95% CI {lo:.4f} to {hi:.4f})")
print(pd.DataFrame({k: {"accuracy": v["accuracy"], "macro F1": v["macro_f1"], "n": v["n"]}
                    for k, v in std["models"].items()}).T.round(4).to_string())
""")

# ----------------------------------------------------------------------------------------------------- 23 agent
md("""
## 23. Agentic evidence auditing (STANDARD stage; executed supplementary notebook)

PaperSentry includes a bounded, tool-using **agentic evidence auditor** (`src/papersentry/agents/workflow.py`).
It analyses the claim, retrieves and reranks abstracts, verifies them, and then decides for itself whether to stop
or to plan a follow-up round: a keyword query, an alternate retrieval policy, or a **counter-evidence query** (null
or contrary findings after a provisional SUPPORT; replication after a CONTRADICT). It abstains (NEI) below a
validation-tuned confidence threshold, stops early on opposing confident signals, and records a full action trace.

The executed supplementary notebook
**[PaperSentry_Agentic_Supplement.ipynb](PaperSentry_Agentic_Supplement.ipynb)** (HTML:
`PaperSentry_Agentic_Supplement.html`) contains:
* the source code of the agent;
* live agent runs with the existing STANDARD models, whose traces reproduce the saved ones;
* behaviour statistics from the saved traces;
* the saved evaluation against a single pass and a **budget-matched** single pass.

The headline comparison, printed from the saved STANDARD results (SciFact official dev, 300 claims; not comparable
with FINAL_JRV's numbers), follows.
""")
code("""
ag = S["context"]["standard_agent"]
print("source:", ag["source"])
for k, label in (("single", "single pass (5 abstracts)"), ("single_budget_matched", "budget-matched single pass"),
                 ("agent", "agent (up to 3 rounds)")):
    c = ag["conditions"][k]
    print(f"{label:28s} claim macro F1 {c['claim_macro_f1']:.4f} | abstracts assessed {c['mean_assessed_documents']:.2f}")
for k, label in (("agent_minus_single", "agent − single pass"),
                 ("agent_minus_single_budget_matched", "agent − budget-matched single pass")):
    d = ag["paired"][k]; lo, hi = d["ci95"]
    print(f"{label}: Δ {d['point_delta']:.4f} (paired 95% CI {lo:.4f} to {hi:.4f}) -> "
          + ("CI includes 0: no supported improvement" if lo <= 0 <= hi else "CI excludes 0"))
""")
md("""
**Reading.** The agent works as designed and makes every decision traceable. In the saved evaluation its claim
macro F1 is slightly higher than both single passes, but the paired confidence intervals include zero. **The data
therefore do not support a claim that the agent improves verification performance.** Its demonstrated value is
auditability: explicit counter-evidence search, cited sources, stated stop reasons and abstention. The agent was
evaluated with the STANDARD models only, not with FINAL_JRV.
""")
md("""
## Limitations
* **Reserve vs CV.** The CV results guided model selection, so they are optimistic development evidence. On the
  reserve, FINAL_JRV did not beat E1_CAL; the paired CI includes zero.
* **Rationale selection.** On CV, FINAL_JRV's sentence-level and label+rationale F1 are below E1_CAL's; its gain is
  in the label decision, especially abstention on irrelevant abstracts.
* **Retrieval-mined negatives** are metric-aligned supervision. They are unjudged and may hide unannotated evidence
  (label noise), so they are not certain ground truth.
* **E1_CAL's temperature** hit its upper limit on every fold, so its gain comes from k and the ranker gate, not from
  the label threshold. FINAL_JRV's temperature stayed within range (Section 17).
* **Small data and one seed.** 658 development claims and a 117-claim reserve give wide intervals, and seed variance
  is not measured.
* **Plan A calibration** was fitted on pooled out-of-fold predictions of the CV units, an approximation for the
  retrained model.
* **Not directly comparable.** Published SciFact and MultiVerS numbers use different corpora, retrieval and splits.
* **Closed corpus.** The 5,183-abstract SciFact corpus is closed; SciFact-Open showed large drops in open settings.
* **AI-assisted audits.** The grouping and the audits were AI-assisted, not human annotation.
* **Official scorer.** The allenai scorer was not available offline. Equivalence rests on the evidence in Section 21.

## Conclusions
Retraining one SciBERT model jointly for labels and rationales, on the windows and retrieved negatives it meets at
inference, raised NEI detection on irrelevant abstracts and passed both pre-registered gates on cross-validation,
although its rationale selection is weaker than E1's dedicated ranker. The
single reserve evaluation shows a higher F1 than E1 as frozen (paired 95% CI above zero, printed in the reserve
section). FINAL_JRV's cross-validation advantage over E1_CAL did not replicate on the reserve. E1_CAL
applies the same calibration and abstention machinery to the old models. Calibration and abstention therefore account
for much of the improvement over E1. All numbers are in the tables above and in the report.

## References
Wadden et al. (2020) *Fact or Fiction: Verifying Scientific Claims*, EMNLP. · Wadden et al. (2022) *MultiVerS: Improving
scientific claim verification with weak supervision and full-document context*, Findings of NAACL. · Wadden et al.
(2022) *SciFact-Open: Towards open-domain scientific claim verification*, Findings of EMNLP. · Pradeep et al. (2021)
*Scientific Claim Verification with VerT5erini*, LOUHI. · Li et al. (2021) *A Paragraph-level Multi-task Learning Model
for Scientific Fact-Verification*, SDU@AAAI. · Zhang et al. (2021) *Abstract, Rationale, Stance: A Joint Model for
Scientific Claim Verification* (ARSJoint), EMNLP. · Beltagy et al. (2019) *SciBERT*, EMNLP. · Robertson & Zaragoza
(2009) *The Probabilistic Relevance Framework: BM25 and Beyond*. · Cormack et al. (2009) *Reciprocal Rank Fusion*,
SIGIR. · Dernoncourt & Lee (2017) *PubMed 200k RCT*, IJCNLP. · Sundararajan et al. (2017) *Axiomatic Attribution for
Deep Networks*, ICML. · Guo et al. (2017) *On Calibration of Modern Neural Networks*, ICML.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "papersentry-venv", "display_name": "PaperSentry (project venv)",
                                  "language": "python"}, "language_info": {"name": "python"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT.name} with {len(cells)} cells", file=sys.stderr)
