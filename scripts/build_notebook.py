"""Build notebooks/PaperSentry_Final.ipynb reproducibly (nbformat). Markdown carries no hard-coded metric values:
every number in the executed notebook is printed by code from v3/results/FINAL_JRV/final/summary.json."""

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


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# PaperSentry: Retrieval-Aligned Joint Verification of Scientific Claims

**Student:** Mahmoud Maher · **Registration no.:** 231000814 · **Course:** Natural Language Processing (AASTMT)

**Experiment:** FINAL_JRV (Joint Retrieval-aligned Verifier). Every number shown below is read from the result files
the pipeline wrote (`v3/results/FINAL_JRV/final/summary.json`); none is typed by hand. Cross-validation numbers are
**development evidence**; only the single sealed-reserve evaluation is confirmatory.
""")
md("## 0. Execution mode\n`RUN_TRAINING = False` loads the frozen checkpoint and saved results. `True` runs a reduced "
   "but real training job (fold 0, first seed, two epochs) with exactly the package code shown below.")
code("""
RUN_TRAINING = False

import json, os, sys, hashlib
from pathlib import Path
ROOT = Path.cwd().resolve()
while not (ROOT / "run_final.ps1").exists():
    ROOT = ROOT.parent
for rel in ("src", "v2/src", "v3/src", "v3/diagnostics"):
    sys.path.insert(0, str(ROOT / rel))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown
RESULTS = Path(os.environ.get("FINAL_JRV_RESULTS", ROOT / "v3/results/FINAL_JRV"))
RUNS = Path(os.environ.get("FINAL_JRV_RUNS", ROOT / "v3/runs/FINAL_JRV"))
NOTEBOOK = Path(os.environ.get("FINAL_JRV_NOTEBOOK", ROOT / "notebooks/PaperSentry_Final.ipynb"))
SUMMARY = json.loads((RESULTS / "final/summary.json").read_text(encoding="utf-8"))
FIG = RESULTS / "final"
def show(name):
    path = FIG / name
    if path.exists():
        display(Image(filename=str(path)))
    else:
        print("figure not produced:", name)
def f(x, d=4):
    return "n/a" if x is None else f"{x:.{d}f}"
print("experiment:", SUMMARY["experiment"], "| seed:", SUMMARY["seed"], "| protocol:", SUMMARY["protocol"])
""")
md("""
## 1. Motivation
Scientific claims circulate faster than they can be checked. A verification system must find the relevant abstracts,
decide whether each one **supports** or **contradicts** the claim (or gives **not enough information**, NEI), and point
to the rationale sentences. The earlier PaperSentry pipeline (V3 E1) verified claims with two separate SciBERT models
(a sentence ranker and a verifier). Its read-only audit found that the verifier almost never answered NEI on the
irrelevant abstracts that retrieval returns, which produced most false positives.

## 2. Problem definition
Given a claim *c* and a closed corpus of abstracts, output for each retrieved abstract *a* a label
*y* ∈ {SUPPORT, CONTRADICT, NEI} and a rationale *R* ⊆ sentences(*a*). Scoring follows the original SciFact
definitions (Wadden et al., 2020): abstract-level label-only and label+rationale F1, and sentence-level selection
F1. Any non-NEI prediction on an abstract outside the gold evidence set is a false positive.
""")
md("""
## 3. Datasets and provenance
* **SciFact** (Wadden et al., EMNLP 2020; https://github.com/allenai/scifact; licence CC BY-NC 2.0, non-commercial
  research): 1,409 expert-written claims over a corpus of 5,183 abstracts. V3 uses the 775 claims of the original
  train and dev releases that STANDARD trained on, minus a **sealed internal reserve of 117 claims**, giving a 658-claim
  development pool. The official SciFact test labels are never used.
* **PubMed 200k RCT** (Dernoncourt & Lee, IJCNLP 2017; https://github.com/Franck-Dernoncourt/pubmed-rct): sentence
  role classification used by the earlier STANDARD stage. Its metrics are reported in a separate section and are
  **never mixed** with claim-verification metrics.
""")
code("""
from papersentry_v3.access import training_pool, shared_corpus, claim_label
pool, corpus = training_pool(), shared_corpus()     # the sealed reserve is excluded by construction
print("development-pool claims:", len(pool), "| corpus abstracts:", len(corpus))
labels = pd.Series([claim_label(r) for r in pool]).value_counts()
print(labels.to_string())
""")
md("## 4. Loading and validation\nFold files are checked against the grouping digest, and the reserve is verified to be "
   "sealed and unopened before training (`run_final.ps1 -Stage validate`).")
code("""
validate = json.loads((RESULTS / "validate.json").read_text())
print({k: validate[k] for k in ("gpu", "torch", "folds_verified", "reserve_sealed", "reserve_ids")})
print("core gates:", all(validate["core_gates"].values()))
""")
md("## 5. Exploratory data analysis")
code("""
lengths = pd.Series([len(d["abstract"]) for d in corpus.values()])
fig, ax = plt.subplots(1, 2, figsize=(8, 2.6))
ax[0].hist(lengths, bins=30, color="#257de0"); ax[0].set_title("Sentences per abstract")
labels.plot.bar(ax=ax[1], color="#257de0"); ax[1].set_title("Claim-level label (development pool)")
plt.tight_layout(); plt.show()
ds = SUMMARY["data_stats"]
print("tokens per (claim, abstract) input: P50", ds["p50"], "P90", round(ds["p90"]), "P95", round(ds["p95"]),
      "P99", round(ds["p99"]), "max", ds["max"])
print("share of gold rationale sentences beyond 384 / 512 tokens in a single window:",
      f(ds["rationale_truncated_at_384"], 3), "/", f(ds["rationale_truncated_at_512"], 3))
""")
md("""
## 6. Preprocessing and tokenisation
Input: `[CLS] claim [SEP] title [SEP] s1 [SEP] s2 [SEP] … [SEP]` with the local SciBERT (scivocab, uncased) tokenizer,
max length 512. Because a single 512-token window would cut a sizeable share of gold rationale sentences (Section 5),
long abstracts are split into **consecutive sentence-aligned windows** that each repeat the claim and title; no
sentence is split or lost. At inference the abstract label comes from the window with the highest directional
probability, and every sentence's rationale probability comes from the window that contains it.

## 7. Label distributions
Training pairs per fold: gold evidence pairs (SUPPORT/CONTRADICT), annotated NEI pairs, and retrieval-mined NEI
pairs (Section 12). Counts come from the training job's data statistics.
""")
code("""
units = SUMMARY["jrv_units"]
if units:
    rows = {f"fold {k}": v["report"]["data_stats"] for k, v in units.items()}
    print(pd.DataFrame({k: {"gold pairs": v["gold_pairs"], "annotated NEI": v["judged_nei_pairs"],
                            "mined NEI / epoch": v["mined_per_epoch"], "NEI,SUP,CON epoch 1": v["epoch1_label_counts"],
                            "multi-window pairs": v["multi_window_pairs"]} for k, v in rows.items()}).T.to_string())
else:
    print("FINAL_JRV units not available")
""")
md("""
## 8. Architecture
```
claim ──► Stage 1: frozen hybrid retrieval (BM25 + MiniLM, reciprocal rank fusion) ──► top-k abstracts
          Stage 2: one SciBERT encoder per (claim, abstract window)
                   ├─ label head on [CLS]            → SUPPORT / CONTRADICT / NEI
                   └─ rationale head on each [SEP]   → P(sentence is rationale)
          Stage 3: temperature scaling + abstention rule (k, τ_label, τ_rat tuned on inner validation)
```
This follows the multitask design of MultiVerS (Wadden et al., Findings of NAACL 2022) at a scale that fits an 8 GB
GPU: SciBERT-base instead of Longformer-large, few negatives per claim resampled every epoch, and negatives mined by
**our own** inference retriever so that training sees the inference distribution.
""")
code("""
fig, ax = plt.subplots(figsize=(9, 2.2)); ax.axis("off")
boxes = [("Claim", 0.02), ("Hybrid retrieval\\n(BM25 + MiniLM, RRF)\\nfrozen", 0.17), ("SciBERT encoder\\nclaim+title+sentences", 0.40),
         ("Label head [CLS]\\nRationale head [SEP]", 0.62), ("Temperature +\\nabstention rule", 0.83)]
for text, x in boxes:
    ax.text(x, 0.5, text, ha="left", va="center", fontsize=8, bbox=dict(boxstyle="round", fc="#cce3fd", ec="#257de0"))
for x0, x1 in ((0.08, 0.16), (0.33, 0.39), (0.58, 0.61), (0.79, 0.82)):
    ax.annotate("", xy=(x1, 0.5), xytext=(x0, 0.5), arrowprops=dict(arrowstyle="->", color="#666666"))
plt.show()
""")
md("## 9. Model implementation (package source, inlined)\nThe next cells contain the exact source of the package "
   "modules used for training and evaluation. A check cell proves that they are byte-identical to the files.")
for name in INLINE:
    rel = f"v3/src/final_jrv/{name}"
    cells.append(nbf.v4.new_code_cell(f"# INLINED SOURCE: {rel}\n" + (ROOT / rel).read_text(encoding="utf-8")))
code("""
import inspect
for cell_name in %r:
    rel = f"v3/src/final_jrv/{cell_name}"
    body = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
            if c["cell_type"] == "code" and "".join(c["source"]).startswith("# INLINED SOURCE: " + rel)]
    inline = "".join(body[0]["source"]).split("\\n", 1)[1]
    assert hashlib.sha256(inline.encode()).hexdigest() == hashlib.sha256((ROOT / rel).read_text(encoding="utf-8").encode()).hexdigest(), rel
print("inlined sources are identical to the package files")
""" % INLINE)
md("""
## 10. Training configuration
AdamW (weight decay 1e-2, none on bias/LayerNorm), learning rate 2e-5 for the encoder and 1e-4 for the heads, linear
warm-up over 6% of a 12-epoch schedule then linear decay to 10%, micro-batch 8 with 2-step accumulation (automatic
fallback 4×4 on out-of-memory), bf16 autocast, gradient clipping at 1.0, dropout 0.1, early stopping on
inner-validation end-to-end label-only F1 (patience 3, minimum improvement 2e-3), restore best. Seeds are fixed before training.
""")
code("""
import yaml
cfg = yaml.safe_load((ROOT / "v3/configs/final_jrv.yaml").read_text())
print(json.dumps({k: cfg[k] for k in ("train", "candidates", "negatives", "gates")}, indent=1)[:2500])
""")
md("""
## 11. Class imbalance
Class weights *w_c* = clip(√(N / (3·N_c)), 0.5, 5) from the first epoch's sampled pairs; rationale BCE uses
pos_weight = clip(N_neg / N_pos, 1, 10) over gold evidence sentences.

## 12. Negative sampling and supervision policy
1. **Gold evidence pairs** — label from the annotation; rationale targets from annotated sentences.
2. **Annotated NEI pairs** — cited abstracts that annotators judged to contain no evidence (certain negatives).
3. **Retrieval-mined NEI pairs** — top-20 abstracts of the frozen inference retriever, excluding the claim's linked
   abstracts, abstracts linked to any claim in the same Protocol-A group, and near-duplicates. These are **unjudged**:
   they are NEI under the official metric but may hide unannotated evidence (as SciFact-Open showed). This is
   metric-aligned weak supervision with possible label noise, mitigated by label smoothing 0.1 and a halved rationale
   weight. The retriever is label-free (BM25 + off-the-shelf MiniLM), so mining for a fold cannot leak its
   inner-validation, outer-test or reserve labels.
4. Each epoch samples *n_neg* mined pairs per claim: half the top-ranked (the ones that reach the verifier), half at
   random from the rest of the pool.

## 13. Training loop, 14. early stopping, 15. checkpoint management
The loop (inlined `train.py`) resamples negatives per epoch, buckets by length, accumulates gradients, checks the
STOP file and the wall-clock budget every 50 optimiser steps, evaluates inner validation end to end after every
epoch, and writes `last.pt` atomically (model, optimiser, scheduler, scaler, RNG states, early-stopping state) and a
separate `best.pt`. Resuming restores all of them.
""")
code("""
if RUN_TRAINING:
    import runpy
    runpy.run_path(str(ROOT / "v3/final_jrv_run.py"), run_name="not_main")
    from final_jrv import orchestrate
    from final_jrv.train import run_job
    ctx, fd = orchestrate.context(), orchestrate.fold(0)
    rep = run_job(ctx, "notebook", cfg["candidates"]["C1"], cfg["seed"], RUNS / "notebook_run",
                  fd.fit, fd.inner, orchestrate.device(), fixed_epochs=2)
    print(pd.DataFrame(rep["history"])[["epoch", "train_loss", "f1", "val_nll", "nei_detection"]])
else:
    print("RUN_TRAINING is False: using the frozen checkpoint and saved results")
""")
md("""
## 16. Evaluation methodology
* **Nested grouped cross-validation (Protocol A):** 5 outer folds; claims linked by paraphrase, negation or shared
  evidence form groups that never cross a split. Inside each outer-training split a group-disjoint inner-validation
  slice is used for early stopping, temperature, thresholds and *k*.
* **Outer folds** are development evidence: they informed the GO/NO-GO gates (fixed before training) and the final
  choice.
* **Sealed internal reserve (117 claims):** opened once, after the freeze manifest was committed.
* **Confidence intervals:** paired bootstrap over **claim groups** (2,000 resamples), so dependent claims stay together.
* Single training seed: seed variance is not measured (limitation).
""")
md("## 17. Retrieval evaluation")
code("""
rows = {f"fold {k}": v["retrieval"] for k, v in SUMMARY["jrv_units"].items()}
print(pd.DataFrame(rows).T.round(3).to_string() if rows else "no FINAL_JRV units")
""")
md("## 18. Evidence selection, 19. verification, 20. end-to-end evaluation (outer folds, pooled)")
code("""
comp = SUMMARY["comparison_pooled_outer"]
print("folds:", comp["folds"])
table = []
for system, metrics in comp["systems"].items():
    for metric, v in metrics.items():
        table.append({"system": system, "metric": metric, "P": round(v["precision"], 4), "R": round(v["recall"], 4),
                      "F1": round(v["f1"], 4), "correct/pred/gold": f'{v["correct"]}/{v["predicted"]}/{v["gold"]}'})
print(pd.DataFrame(table).to_string(index=False))
cv = SUMMARY["cv"] or {}
if cv.get("completed_fold_comparison"):
    c = cv["completed_fold_comparison"]
    print("\\npaired group bootstrap, delta vs E1:", f(c["delta_vs_e1"]["point"]), c["delta_vs_e1"]["ci95"])
    print("paired group bootstrap, delta vs E1+Tier-2:", f(c["delta_vs_e1_tier2"]["point"]), c["delta_vs_e1_tier2"]["ci95"])
    print("G2:", cv["G2_pass"], "| partial CV:", cv["G2_partial"])
show("figures/prf_comparison.png")
""")
md("## 21. Confusion matrices and 22. classification reports (pair level, top-k retrieved abstracts)")
code("""
show("figures/confusion_jrv_outer.png")
for k, v in SUMMARY["jrv_units"].items():
    print(f"fold {k}:", {c: round(x["f1"], 3) for c, x in v["pairs"]["per_class"].items()},
          "| NEI detection on non-evidence:", f(v["pairs"]["nei_detection_on_non_evidence"], 3))
""")
md("## 23. Comparisons: E1, E1 + Tier-2 calibration, FINAL_JRV\n*E1 + Tier-2* applies FINAL_JRV's calibration and "
   "abstention grid to the saved E1 models, isolating the effect of better thresholds from the effect of retraining "
   "with aligned negatives.")
code("""
show("figures/nei_detection.png")
print({k: f(v, 3) for k, v in SUMMARY["nei_detection_outer_mean"].items()})
scr = SUMMARY["screening"] or {}
print("screening (fold 0, inner validation):", {k: round(v["inner_f1"], 4) for k, v in scr.get("candidates", {}).items()},
      "| E1+Tier-2:", f(scr.get("e1_tier2_inner_f1")), "| selected:", scr.get("selected"), "| G1:", scr.get("G1_pass"))
""")
md("## 24. Training and validation curves")
code('show("figures/learning_curves.png"); show("figures/threshold_grid_fold0.png"); show("figures/reliability_fold0_inner.png")')
md("## Confirmatory result: sealed internal reserve (single access)")
code("""
res = SUMMARY["reserve"]
if res:
    fm = res["final"]
    print("frozen system: Tier", res["tier"], res["plan"], "| claims:", res["claims"])
    for m in ("abstract_label_only", "abstract_label_rationale", "sentence_selection", "sentence_selection_label"):
        print(f"{m:28s} P {f(fm[m]['precision'])} R {f(fm[m]['recall'])} F1 {f(fm[m]['f1'])} CI95 {res['final_ci'][m]['ci95']}")
    print("delta vs E1 frozen:", f(res["delta_final_minus_e1_frozen"]["point"]), res["delta_final_minus_e1_frozen"]["ci95"])
    print("delta vs E1+Tier-2:", f(res["delta_final_minus_e1_tier2"]["point"]), res["delta_final_minus_e1_tier2"]["ci95"])
    show("figures/confusion_reserve.png")
else:
    print("reserve not evaluated")
""")
md("## 25. Error analysis\nReal outer-fold predictions of the selected FINAL_JRV units: remaining false positives on "
   "non-evidence abstracts and CONTRADICT failures (development data only; reserve examples are not inspected).")
code("""
sel = (SUMMARY["screening"] or {}).get("selected")
errors = []
if sel:
    from papersentry_v3.data import fold_data
    for k in SUMMARY["jrv_units"]:
        rows = {r["id"]: r for r in fold_data(int(k), "A").held}
        path = RUNS / f"{sel}/fold-{k}/seed-{SUMMARY['seed']}/predictions_outer.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            p = json.loads(line); r = rows[p["claim_id"]]
            gold = {int(d): rs[0]["label"] for d, rs in r["evidence"].items()}
            kind = None
            if p["label"] != "NEI" and p["doc_id"] not in gold: kind = "false positive on non-evidence"
            elif gold.get(p["doc_id"]) == "CONTRADICT" and p["label"] != "CONTRADICT": kind = "CONTRADICT missed"
            if kind: errors.append((kind, r["claim"], corpus[p["doc_id"]]["title"], p["label"], gold.get(p["doc_id"], "NEI"),
                                    p["confidence"]))
    for kind in ("false positive on non-evidence", "CONTRADICT missed"):
        sub = [e for e in errors if e[0] == kind][:3]
        print(f"\\n== {kind}: {sum(e[0] == kind for e in errors)} cases; examples:")
        for e in sub:
            print(f"- claim: {e[1][:150]}\\n  abstract: {e[2][:110]}\\n  predicted {e[3]} (conf {e[5]:.2f}), gold {e[4]}")
""")
md("## 26. Explainability\nIntegrated Gradients (adaptive Gauss–Legendre quadrature with completeness and stability "
   "checks, reused from V2) on the label logit, plus the rationale head's sentence probabilities, for a development "
   "claim. Attributions are shown only if the quadrature converged.")
code("""
manifest_path = RESULTS / "FREEZE_MANIFEST.json"
if manifest_path.exists() and json.loads(manifest_path.read_text())["choice"]["tier"] == 1:
    import runpy
    runpy.run_path(str(ROOT / "v3/final_jrv_run.py"), run_name="not_main")
    from final_jrv.pipeline import Pipeline
    from papersentry_v3.data import fold_data
    pipe = Pipeline()
    example = next(r for r in fold_data(0, "A").held if r["evidence"])
    out = pipe.verify(example["claim"])
    for d in out:
        print(d["rank"], d["doc_id"], d["label"], round(d["confidence"], 3), "rationale:", d["rationale"])
    top = next((d for d in out if d["label"] != "NEI"), None)
    if top:
        ig = pipe.explain(example["claim"], top["doc_id"], top["label"])
        print("IG status:", ig["status"])
        if ig["attribution"]:
            pairs = sorted(zip(ig["tokens"], ig["attribution"]), key=lambda t: -abs(t[1]))[:15]
            print([(t, round(a, 3)) for t, a in pairs])
else:
    print("explanations use the joint verifier; the frozen system is not Tier 1 (see Section 27)")
""")
md("## 27. Ablation\nC0 (label loss only) versus C1/C2 on fold 0 isolates the multitask rationale objective; E1 versus "
   "E1 + Tier-2 versus FINAL_JRV isolates thresholds versus retraining. C0 is an ablation and is never eligible as "
   "the final model.")
code("""
rows = dict((k, v["inner_f1"]) for k, v in ((SUMMARY["screening"] or {}).get("candidates") or {}).items())
if SUMMARY["ablation_C0"]: rows["C0 (ablation)"] = SUMMARY["ablation_C0"]["inner_f1"]
print({k: round(v, 4) for k, v in rows.items()})
""")
md("### Oracle diagnostic (not a trained-model result)\nThe V3 E1 audit estimated what E1 would score if every "
   "prediction on a non-evidence abstract were removed. This is an upper-bound thought experiment, not a model.")
code("""
ctx = SUMMARY.get("e1_audit_context") or {}
print(json.dumps(ctx, indent=1)[:800] if ctx else "E1 audit statistics not found")
""")
md("## PubMed RCT sentence classification (separate task, STANDARD stage)\nThese are sentence-role classification "
   "metrics on PubMed RCT and are not comparable with claim-verification F1.")
code("""
pub = json.loads((ROOT / "artifacts/metrics/standard/results.json").read_text())["pubmed"]["models"]
print(pd.DataFrame({k: {"accuracy": v["accuracy"], "macro F1": v["macro_f1"], "n": v["n"]} for k, v in pub.items()}).T.round(4))
""")
md("""
## 28. Limitations
* Retrieval-mined negatives are unjudged; some may contain unannotated evidence (label noise).
* Small data: 658 development claims, 117 reserve claims; differences of a few F1 points are not reliably detectable.
* Single training seed; seed variance not measured.
* Published SciFact or MultiVerS numbers use other splits, retrieval and corpora and are **not directly comparable**.
* Closed SciFact corpus: SciFact-Open showed large drops when the corpus grows.
* Grouping for fold construction was AI-assisted (V3 D-037), not human-annotated.

## 29. Conclusions
See the final report for the interpretation of the results above, the tier that was delivered, and why.

## 30. References
Wadden et al. (2020) *Fact or Fiction: Verifying Scientific Claims*, EMNLP. · Wadden et al. (2022) *MultiVerS:
Improving scientific claim verification with weak supervision and full-document context*, Findings of NAACL. ·
Wadden et al. (2022) *SciFact-Open: Towards open-domain scientific claim verification*, Findings of EMNLP. ·
Pradeep et al. (2021) *Scientific Claim Verification with VerT5erini*, LOUHI. · Li et al. (2021) *A Paragraph-level
Multi-task Learning Model for Scientific Fact-Verification*, SDU@AAAI. · Zhang et al. (2021) *Abstract, Rationale,
Stance: A Joint Model for Scientific Claim Verification*, EMNLP. · Beltagy et al. (2019) *SciBERT*, EMNLP. ·
Dernoncourt & Lee (2017) *PubMed 200k RCT*, IJCNLP. · Sundararajan et al. (2017) *Axiomatic Attribution for Deep
Networks*, ICML. · Guo et al. (2017) *On Calibration of Modern Neural Networks*, ICML.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT.name} with {len(cells)} cells", file=sys.stderr)
