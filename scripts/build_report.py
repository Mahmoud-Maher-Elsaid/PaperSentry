"""Build PaperSentry_Final_Report.pdf from v3/results/FINAL_JRV/final/summary.json (reportlab, as STANDARD's report).

Every number is read from summary.json; sentences that interpret results are generated from the same values.
No claim or abstract text is included (dataset text is not redistributed).
"""

import json
import os
import shutil
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = Path(os.environ.get("FINAL_JRV_RESULTS", ROOT / "v3" / "results" / "FINAL_JRV")) / "final"
OUT = Path(os.environ.get("FINAL_JRV_REPORT", ROOT / "PaperSentry_Final_Report.pdf"))


def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def ci(c):
    return "n/a" if not c else f"[{c[0]:.3f}, {c[1]:.3f}]"


def build() -> Path:
    from matplotlib import get_data_path
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.platypus.tableofcontents import TableOfContents

    s = json.loads((FINAL / "summary.json").read_text(encoding="utf-8"))
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    for name, suffix in (("Sans", ""), ("SansBold", "-Bold"), ("SansItalic", "-Oblique"), ("Mono", "")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / (f"DejaVuSans{suffix}.ttf" if name != "Mono"
                                                          else "DejaVuSansMono.ttf"))))
    navy, teal = colors.HexColor("#17324b"), colors.HexColor("#167e77")
    st = getSampleStyleSheet()
    for k in ("Normal", "BodyText"):
        st[k].fontName, st[k].fontSize, st[k].leading, st[k].textColor = "Sans", 9.5, 13.5, navy
    st["Normal"].spaceAfter = 6
    for k in ("Title", "Heading1", "Heading2"):
        st[k].fontName = "SansBold"
        st[k].textColor = navy if k != "Heading2" else teal
        st[k].keepWithNext = 1
    mono = ParagraphStyle("Mono", parent=st["Normal"], fontName="Mono", fontSize=7.5, leading=9.5)
    cell = ParagraphStyle("Cell", parent=st["Normal"], fontSize=7.5, leading=9.5, spaceAfter=0)
    head = ParagraphStyle("Head", parent=cell, textColor=colors.white, fontName="SansBold")
    box = ParagraphStyle("Box", parent=st["Normal"], backColor=colors.HexColor("#fff4e5"), borderPadding=6,
                         borderColor=colors.HexColor("#f47230"), borderWidth=0.8)

    class Doc(SimpleDocTemplate):
        def afterFlowable(self, flow):
            if isinstance(flow, Paragraph) and flow.style.name == "Heading1":
                text = flow.getPlainText()
                key = "h" + str(abs(hash(text)))
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(text, key, level=0)
                self.notify("TOCEntry", (0, text, self.page, key))

    story = []

    def p(text, style="Normal"):
        story.append(Paragraph(text, st[style] if isinstance(style, str) else style))

    def t(text):
        p(escape(text))

    def h1(text):
        p(escape(text), "Heading1")

    def h2(text):
        p(escape(text), "Heading2")

    def grid(headings, rows, widths=None):
        data = [[Paragraph(escape(str(c)), head) for c in headings]] + [
            [Paragraph(escape(str(c)), cell) for c in r] for r in rows]
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), navy),
                                   ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef5f5")]),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.25,
                                                                         colors.HexColor("#c9d6d6"))]))
        story.append(table)
        story.append(Spacer(1, 6))

    def figure(name, width_mm=150, caption=None):
        path = FINAL / name
        if not path.exists():
            t(f"[figure not produced: {name}]")
            return
        from reportlab.lib.utils import ImageReader

        w, hgt = ImageReader(str(path)).getSize()
        width = width_mm * mm
        story.append(Image(str(path), width=width, height=width * hgt / w))
        if caption:
            p(f"<i>{escape(caption)}</i>")

    res, cv, scr = s.get("reserve"), s.get("cv") or {}, s.get("screening") or {}
    comp = s.get("comparison_pooled_outer") or {"systems": {}, "folds": []}
    freeze = s.get("freeze") or {}
    tier = (freeze.get("choice") or {}).get("tier")
    # ------------------------------------------------------------------ cover
    story.append(Spacer(1, 40 * mm))
    p("PaperSentry: Retrieval-Aligned Joint Verification of Scientific Claims", "Title")
    story.append(Spacer(1, 10 * mm))
    for line in ("Final project report · Natural Language Processing", "Student: Mahmoud Maher",
                 "Registration number: 231000814", "Arab Academy for Science, Technology and Maritime Transport",
                 "Experiment identifier: FINAL_JRV (V3 protocol)"):
        t(line)
    story.append(PageBreak())
    p("Contents", "Heading2")
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("TOC", parent=st["Normal"], fontSize=9, leading=12)]
    story.append(toc)
    story.append(PageBreak())
    # ------------------------------------------------------------------ abstract
    h1("Abstract")
    sysm = comp["systems"]
    jrv = sysm.get("FINAL_JRV", {}).get("abstract_label_only")
    e1 = sysm.get("E1 (frozen)", {}).get("abstract_label_only")
    t2 = sysm.get("E1 + Tier-2 calibration", {}).get("abstract_label_only")
    text = ("We study end-to-end scientific claim verification on SciFact under a leakage-controlled protocol. A read-only "
            "audit of our earlier two-model pipeline (E1) showed that its verifier rarely predicted NOT ENOUGH INFO on the "
            "irrelevant abstracts returned by retrieval, which caused most false positives. FINAL_JRV replaces the "
            "ranker and verifier with one SciBERT model that reads the claim with the whole abstract and predicts the "
            "label and the rationale sentences jointly, trained with negatives mined by the same retriever used at "
            "inference, followed by calibrated abstention. ")
    if jrv and e1 and t2:
        text += (f"On pooled outer folds ({len(comp['folds'])} folds, one seed) abstract-level label-only F1 was "
                 f"{f(jrv['f1'])} for FINAL_JRV, {f(e1['f1'])} for E1 and {f(t2['f1'])} for E1 with the same calibration. ")
    elif e1 and t2:
        text += f"On pooled outer folds E1 scored {f(e1['f1'])} and E1 with calibrated abstention {f(t2['f1'])}. "
    if res:
        r = res["final"]["abstract_label_only"]
        text += (f"The frozen system (Tier {res['tier']}, {res['plan']}) scored {f(r['f1'])} "
                 f"(95% group-bootstrap CI {ci(res['final_ci']['abstract_label_only']['ci95'])}) on the sealed "
                 f"117-claim internal reserve, evaluated once.")
    t(text)
    # ------------------------------------------------------------------ intro + literature
    h1("1. Introduction")
    t("Claim verification combines retrieval, evidence selection and stance classification. Errors compound across "
      "stages: in E1, about four in five abstracts reaching the verifier were not evidence, so the verifier's ability "
      "to abstain determined the end-to-end score. This report describes the joint retrieval-aligned verifier, the "
      "protocol used to select and confirm it, and the results, including negative ones.")
    h1("2. Literature review")
    for ref in (
        "SciFact and VeriSci (Wadden et al., 2020, EMNLP): the dataset, the abstract- and sentence-level metrics, and a "
        "pipeline baseline (TF-IDF retrieval, RoBERTa rationale selection and label prediction).",
        "ParagraphJoint (Li et al., 2021, SDU@AAAI): one encoder over the paragraph with joint rationale and stance "
        "prediction.",
        "ARSJoint (Zhang et al., 2021, EMNLP): joint abstract retrieval, rationale selection and stance prediction with "
        "rationale regularisation.",
        "VerT5erini (Pradeep et al., 2021, LOUHI): T5-based retrieval, rationale selection and labelling.",
        "MultiVerS (Wadden et al., 2022, Findings of NAACL): Longformer over claim plus full abstract, label from the "
        "first token, rationales from sentence separators, and retriever-mined negatives labelled NEI.",
        "SciFact-Open (Wadden et al., 2022, Findings of EMNLP): a 500k-abstract corpus showing large drops for systems "
        "tuned on the closed SciFact corpus and incomplete annotation of unjudged abstracts."):
        t("• " + ref)
    t("Published numbers use other splits, corpora and retrieval and are not directly comparable with ours; none "
      "appears in our result tables.")
    h1("3. Dataset provenance")
    t("SciFact (allenai/scifact, CC BY-NC 2.0, non-commercial research): V3 uses the 775 claims STANDARD trained on, "
      "split into a 658-claim development pool and a sealed 117-claim internal reserve. The official test labels are "
      "never used. PubMed 200k RCT (Dernoncourt and Lee, 2017) was used only by the earlier STANDARD sentence "
      "classification stage; its metrics are reported separately in Section 11.")
    # ------------------------------------------------------------------ method
    h1("4. Methodology")
    figure("figures/architecture.png", 165, "Figure 1. FINAL_JRV architecture.")
    t("Stage 1 is the frozen STANDARD hybrid retriever (BM25 and an off-the-shelf MiniLM bi-encoder fused by "
      "reciprocal rank). Stage 2 encodes [CLS] claim [SEP] title [SEP] s1 [SEP] ... sn [SEP] with SciBERT; a label head "
      "reads [CLS] and a rationale head reads each sentence's closing [SEP]. Abstracts longer than 512 tokens are split "
      "into consecutive sentence-aligned windows, so no sentence is lost. Stage 3 applies temperature scaling and an "
      "abstention rule: a directional label is output only if the calibrated argmax is not NEI, its probability is at "
      "least tau_label and some sentence has rationale probability at least tau_rat. k, tau_label and tau_rat are tuned "
      "on inner validation.")
    h2("Supervision")
    t("Training pairs are gold evidence pairs; annotated NEI pairs (cited abstracts judged evidence-free); and "
      "retrieval-mined NEI pairs from the top-20 of the inference retriever, excluding linked abstracts, abstracts "
      "linked to the claim's group and near-duplicates. Mined pairs are unjudged weak supervision aligned with the "
      "official metric; they receive label smoothing 0.1 and half rationale weight. Each epoch resamples them.")
    h1("5. Mathematical foundations")
    for line in (
        "BM25: score(q,d) = Σ_t IDF(t) · tf(t,d)(k1+1) / (tf(t,d) + k1(1 − b + b|d|/avgdl)).",
        "Reciprocal rank fusion: RRF(d) = Σ_r 1 / (k_rrf + rank_r(d)).",
        "Weighted, smoothed cross-entropy: L_label = Σ_i w_{y_i} · (−Σ_c q_ic log p_ic) / Σ_i w_{y_i}, with "
        "q_ic = (1−ε)·1[c=y_i] + ε/3 and w_c = clip(√(N/(3N_c)), 0.5, 5).",
        "Rationale loss: L_rat = mean_i ρ_i · mean_s BCE(z_is, r_is; pos_weight), pos_weight = clip(N_neg/N_pos, 1, 10).",
        "Joint objective: L = L_label + λ · L_rat (λ = 5 for C1/C2, 0 for the C0 ablation).",
        "Temperature scaling: p = softmax(z/T), T = argmin NLL on inner validation (LBFGS).",
        "ECE = Σ_b (|B_b|/n) · |acc(B_b) − conf(B_b)| over 15 bins; Brier = mean ||p − onehot(y)||².",
        "F1 = 2PR/(P+R) with SciFact abstract-level counts (NEI predictions ignored).",
        "Paired group bootstrap: resample Protocol-A claim groups with replacement 2,000 times; CI = 2.5th and 97.5th "
        "percentiles of F1(system) − F1(reference)."):
        p(escape(line), mono)
    h1("6. Training strategy and experimental protocol")
    t("AdamW (encoder 2e-5, heads 1e-4, weight decay 1e-2), linear warm-up over 6% of a 12-epoch schedule then decay "
      "to 10%, effective batch 16, bf16, clipping 1.0, early stopping on inner end-to-end F1 (patience 3). Protocol A "
      "nested grouped 5-fold CV keeps dependent claims in one split; each outer-training split holds out a "
      "group-disjoint inner-validation slice for early stopping, calibration and thresholds. Gates were fixed before "
      "training: G1 requires the screened candidate to beat E1 with the same calibration on fold-0 inner validation; "
      "G2 requires higher mean outer F1 than E1 and E1+Tier-2 and a paired group-bootstrap CI lower bound above zero "
      "against E1+Tier-2. Failing gates trigger the fallback ladder (Tier 2: E1 with calibrated abstention; Tier 3: "
      "E1 as frozen). The final system was frozen in a committed manifest before the reserve was opened once.")
    # ------------------------------------------------------------------ results
    h1("7. Results")
    h2("7.1 Confirmatory: sealed internal reserve (single access)")
    if res:
        rows = [[m.replace("_", " "), f(res["final"][m]["precision"]), f(res["final"][m]["recall"]),
                 f(res["final"][m]["f1"]), ci(res["final_ci"][m]["ci95"])]
                for m in ("abstract_label_only", "abstract_label_rationale", "sentence_selection",
                          "sentence_selection_label")]
        grid(["Metric", "P", "R", "F1", "95% CI (groups)"], rows, [55 * mm, 22 * mm, 22 * mm, 22 * mm, 40 * mm])
        dd, dt = res["delta_final_minus_e1_frozen"], res["delta_final_minus_e1_tier2"]
        t(f"Frozen system: Tier {res['tier']} ({res['plan']}), {res['claims']} claims. Paired difference versus E1: "
          f"{f(dd['point'])} {ci(dd['ci95'])}; versus E1 + Tier-2: {f(dt['point'])} {ci(dt['ci95'])}. NEI on "
          f"non-evidence inputs: {f(res['final']['pairs']['nei_detection_on_non_evidence'])}; ECE "
          f"{f(res['final']['pairs']['ece'])}.")
        figure("figures/confusion_reserve.png", 70)
    else:
        t("The reserve was not evaluated.")
    h2("7.2 Development evidence: outer folds")
    rows = []
    for name, metrics in sysm.items():
        for m in ("abstract_label_only", "abstract_label_rationale", "sentence_selection"):
            v = metrics[m]
            rows.append([name, m.replace("_", " "), f(v["precision"]), f(v["recall"]), f(v["f1"]),
                         f"{v['correct']}/{v['predicted']}/{v['gold']}"])
    grid(["System", "Metric", "P", "R", "F1", "correct/pred/gold"], rows,
         [42 * mm, 42 * mm, 16 * mm, 16 * mm, 16 * mm, 32 * mm])
    t(f"Folds pooled: {comp['folds']} (seed {s['seed']}; single seed).")
    if cv.get("completed_fold_comparison"):
        c = cv["completed_fold_comparison"]
        t(f"Paired group-bootstrap delta FINAL_JRV − E1: {f(c['delta_vs_e1']['point'])} {ci(c['delta_vs_e1']['ci95'])}; "
          f"FINAL_JRV − (E1 + Tier-2): {f(c['delta_vs_e1_tier2']['point'])} {ci(c['delta_vs_e1_tier2']['ci95'])}. "
          f"G2 {'passed' if cv['G2_pass'] else 'failed'}{' (partial CV)' if cv['G2_partial'] else ''}.")
    t(f"Screening (fold 0, inner validation): G1 {'passed' if scr.get('G1_pass') else 'failed'}; selected candidate "
      f"{scr.get('selected')}.")
    figure("figures/prf_comparison.png", 140)
    figure("figures/nei_detection.png", 110)
    h1("8. Model comparisons and ablation")
    rows = [[k, f(v["inner_f1"]), str(v.get("best_epoch")), str(v.get("status"))]
            for k, v in (scr.get("candidates") or {}).items()]
    if s.get("ablation_C0"):
        rows.append(["C0 (ablation, label loss only)", f(s["ablation_C0"]["inner_f1"]),
                     str(s["ablation_C0"].get("best_epoch")), str(s["ablation_C0"].get("status"))])
    rows.append(["E1 + Tier-2 (same fold)", f(scr.get("e1_tier2_inner_f1")), "-", "inference only"])
    rows.append(["E1 frozen (same fold)", f(scr.get("e1_frozen_inner_f1")), "-", "inference only"])
    grid(["Candidate (fold 0, tuned inner F1)", "F1", "best epoch", "status"], rows)
    h1("9. Confusion matrices and learning curves")
    figure("figures/confusion_jrv_outer.png", 75)
    figure("figures/learning_curves.png", 160)
    figure("figures/threshold_grid_fold0.png", 150)
    figure("figures/reliability_fold0_inner.png", 70)
    h1("10. Error analysis and explainability")
    units = s.get("jrv_units") or {}
    if units:
        fp = sum(u["pairs"]["false_positives"] for u in units.values())
        share = [u["pairs"]["false_positive_share_from_non_evidence"] for u in units.values()]
        t(f"Across the FINAL_JRV outer units, {fp} non-NEI predictions were false positives; on average "
          f"{f(sum(share) / len(share))} of them came from non-evidence abstracts. Per-class pair-level F1 "
          "(fold means): " + ", ".join(
              f"{c} {f(sum(u['pairs']['per_class'][c]['f1'] for u in units.values()) / len(units))}"
              for c in ("NEI", "SUPPORT", "CONTRADICT")) + ".")
    t("Explanations combine the rationale head's sentence probabilities with Integrated Gradients on the label logit "
      "(adaptive Gauss-Legendre quadrature, shown only when completeness and stability checks pass). Examples are in "
      "the notebook and the Streamlit app; dataset text is not reproduced in this report.")
    p(escape("Oracle diagnostic (not a trained-model result): the V3 E1 audit's counterfactual that removes every "
             "prediction on a non-evidence abstract is an upper-bound thought experiment, not a model, and is not "
             "compared with the results above."), box)
    h1("11. PubMed RCT sentence classification (separate task)")
    t("STANDARD-stage sentence-role classification; not comparable with claim verification F1.")
    try:
        pub = json.loads((ROOT / "artifacts/metrics/standard/results.json").read_text())["pubmed"]["models"]
        grid(["Model", "Accuracy", "Macro F1", "n"],
             [[k, f(v["accuracy"]), f(v["macro_f1"]), v["n"]] for k, v in pub.items()])
    except (OSError, KeyError):
        t("STANDARD results not found.")
    h1("12. Reproducibility")
    for line in ("powershell -ExecutionPolicy Bypass -File .\\run_final.ps1 -Stage validate",
                 "powershell -ExecutionPolicy Bypass -File .\\run_final.ps1 -Stage all",
                 "powershell -ExecutionPolicy Bypass -File .\\run_final.ps1 -Status   (progress)",
                 "powershell -ExecutionPolicy Bypass -File .\\run_final.ps1 -Stop     (graceful stop)",
                 "powershell -ExecutionPolicy Bypass -File .\\run_final.ps1 -Stage all -Resume"):
        p(escape(line), mono)
    if freeze:
        t(f"Freeze manifest: Tier {tier}, plan {freeze['choice'].get('plan')}, git head at freeze "
          f"{freeze.get('git_head_at_freeze', '')[:12]}, frozen at {freeze.get('frozen_at_utc', '')[:19]} UTC.")
    h1("13. Limitations")
    for line in ("Retrieval-mined negatives are unjudged; some may contain unannotated evidence (label noise).",
                 "Small data (658 development and 117 reserve claims): differences of a few F1 points are not "
                 "reliably detectable.",
                 "A single training seed was used; seed variance is not measured.",
                 "Plan A calibration (if used) transfers pooled out-of-fold thresholds to a retrained checkpoint, an "
                 "approximation.",
                 "Closed-corpus evaluation; SciFact-Open showed sizeable drops on a large corpus.",
                 "Fold grouping was AI-assisted (V3 decision D-037), not human-annotated.",
                 "Published SciFact or MultiVerS results are not directly comparable."):
        t("• " + line)
    h1("14. Conclusion")
    if tier == 1:
        t("The joint retrieval-aligned verifier passed both pre-registered gates and was delivered as the final system.")
    elif tier == 2:
        t("FINAL_JRV did not pass the pre-registered gates; the delivered system is E1 with calibrated abstention "
          "(Tier 2). The FINAL_JRV results above are reported as an experiment.")
    elif tier == 3:
        t("Neither FINAL_JRV nor calibrated abstention passed its rule; E1 as originally frozen is delivered (Tier 3).")
    else:
        t("No system has been frozen yet.")
    h1("References")
    for ref in (
        "Beltagy, I., Lo, K., Cohan, A. (2019). SciBERT: A Pretrained Language Model for Scientific Text. EMNLP-IJCNLP.",
        "Dernoncourt, F., Lee, J. Y. (2017). PubMed 200k RCT: a Dataset for Sequential Sentence Classification in "
        "Medical Abstracts. IJCNLP.",
        "Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML.",
        "Li, X., Burns, G., Peng, N. (2021). A Paragraph-level Multi-task Learning Model for Scientific "
        "Fact-Verification. SDU@AAAI.",
        "Pradeep, R., Ma, X., Nogueira, R., Lin, J. (2021). Scientific Claim Verification with VerT5erini. LOUHI.",
        "Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.",
        "Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., Hajishirzi, H. (2020). Fact or Fiction: "
        "Verifying Scientific Claims. EMNLP.",
        "Wadden, D., Lo, K., Wang, L. L., Cohan, A., Beltagy, I., Hajishirzi, H. (2022). MultiVerS: Improving "
        "scientific claim verification with weak supervision and full-document context. Findings of NAACL.",
        "Wadden, D., Lo, K., Kuehl, B., Cohan, A., Beltagy, I., Wang, L. L., Hajishirzi, H. (2022). SciFact-Open: "
        "Towards open-domain scientific claim verification. Findings of EMNLP.",
        "Zhang, Z., Li, J., Fukumoto, F., Ye, Y. (2021). Abstract, Rationale, Stance: A Joint Model for Scientific "
        "Claim Verification. EMNLP."):
        t(ref)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Sans", 7.5)
        canvas.setFillColor(colors.HexColor("#526779"))
        canvas.drawString(18 * mm, 10 * mm, "PaperSentry FINAL_JRV · Mahmoud Maher · 231000814")
        canvas.drawRightString(192 * mm, 10 * mm, f"{doc.page}")
        canvas.restoreState()

    doc = Doc(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
              title="PaperSentry FINAL_JRV report", author="Mahmoud Maher")
    doc.multiBuild(story, onLaterPages=footer, onFirstPage=footer)
    if OUT.parent == ROOT:
        (ROOT / "docs" / "final").mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT, ROOT / "docs" / "final" / OUT.name)
    return OUT


def architecture_figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 2.0))
    ax.axis("off")
    boxes = [("Claim", 0.01), ("Hybrid retrieval\nBM25 + MiniLM, RRF\n(frozen, top-k)", 0.12),
             ("SciBERT encoder\nclaim + title + sentences\n(sentence-aligned windows)", 0.36),
             ("Label head on [CLS]\nRationale head on [SEP]", 0.62), ("Temperature +\nabstention rule", 0.85)]
    for text, x in boxes:
        ax.text(x, 0.5, text, ha="left", va="center", fontsize=8,
                bbox={"boxstyle": "round", "fc": "#cce3fd", "ec": "#257de0"})
    for x0, x1 in ((0.07, 0.115), (0.31, 0.355), (0.585, 0.615), (0.82, 0.845)):
        ax.annotate("", xy=(x1, 0.5), xytext=(x0, 0.5), arrowprops={"arrowstyle": "->", "color": "#666666"})
    (FINAL / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(FINAL / "figures" / "architecture.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture_figure()
    print(build(), file=sys.stderr)
