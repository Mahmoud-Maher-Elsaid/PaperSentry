"""Build PaperSentry_Final_Report.pdf from v3/results/FINAL_JRV/final/summary.json and its figures (reportlab).

Every number is read from summary.json (built from independently verified files); metrics are printed at 4 decimals
so they can be checked against summary.json. No claim or abstract text is included (dataset text is not
redistributed). The run_id of summary.json is embedded in every page footer and in the PDF metadata.
"""

import json
import os
import shutil
import sys
from datetime import date
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = Path(os.environ.get("FINAL_JRV_RESULTS", ROOT / "v3" / "results" / "FINAL_JRV")) / "final"
OUT = Path(os.environ.get("FINAL_JRV_REPORT", ROOT / "PaperSentry_Final_Report.pdf"))
# D-060: PubMed training subset (configs/profiles.json "standard" pub_train; raw training split size), disclosed in 15.2
PUBMED_TRAIN_SUBSET = 2500
PUBMED_TRAIN_TOTAL = 190654


def f(x, d=4):
    return "n/a" if x is None else f"{x:.{d}f}"


def ci(c):
    return "n/a" if not c else f"[{c[0]:.4f}, {c[1]:.4f}]"


def pct(x):
    return f"{100 * x:.1f}%"


REFERENCES = [
    "Beltagy, I., Lo, K., Cohan, A. (2019). SciBERT: A Pretrained Language Model for Scientific Text. EMNLP-IJCNLP. "
    "https://aclanthology.org/D19-1371/",
    "Cormack, G. V., Clarke, C. L. A., Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and "
    "Individual Rank Learning Methods. SIGIR.",
    "Dernoncourt, F., Lee, J. Y. (2017). PubMed 200k RCT: a Dataset for Sequential Sentence Classification in Medical "
    "Abstracts. IJCNLP. https://aclanthology.org/I17-2052/",
    "Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.",
    "Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML.",
    "Li, X., Burns, G., Peng, N. (2021). A Paragraph-level Multi-task Learning Model for Scientific Fact-Verification "
    "(ParagraphJoint). SDU@AAAI. https://arxiv.org/abs/2012.14500",
    "Lo, K., Wang, L. L., Neumann, M., Kinney, R., Weld, D. S. (2020). S2ORC: The Semantic Scholar Open Research Corpus. "
    "ACL. https://aclanthology.org/2020.acl-main.447/",
    "Pradeep, R., Ma, X., Nogueira, R., Lin, J. (2021). Scientific Claim Verification with VerT5erini. LOUHI. "
    "https://aclanthology.org/2021.louhi-1.11/",
    "Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and "
    "Trends in Information Retrieval 3(4).",
    "Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML. "
    "https://arxiv.org/abs/1703.01365",
    "Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., Hajishirzi, H. (2020). Fact or Fiction: "
    "Verifying Scientific Claims (SciFact, VeriSci). EMNLP. https://aclanthology.org/2020.emnlp-main.609/",
    "Wadden, D., Lo, K., Wang, L. L., Cohan, A., Beltagy, I., Hajishirzi, H. (2022). MultiVerS: Improving Scientific "
    "Claim Verification with Weak Supervision and Full-Document Context. Findings of NAACL. "
    "https://aclanthology.org/2022.findings-naacl.6/",
    "Wadden, D., Lo, K., Kuehl, B., Cohan, A., Beltagy, I., Wang, L. L., Hajishirzi, H. (2022). SciFact-Open: Towards "
    "Open-Domain Scientific Claim Verification. Findings of EMNLP. https://aclanthology.org/2022.findings-emnlp.347/",
    "Zhang, Z., Li, J., Fukumoto, F., Ye, Y. (2021). Abstract, Rationale, Stance: A Joint Model for Scientific Claim "
    "Verification (ARSJoint). EMNLP. https://aclanthology.org/2021.emnlp-main.290/",
]


def build() -> Path:
    from matplotlib import get_data_path
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        CondPageBreak,
        Image,
        KeepTogether,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    from reportlab.platypus.tableofcontents import TableOfContents

    s = json.loads((FINAL / "summary.json").read_text(encoding="utf-8"))
    H = s["headline"]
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
    st["Heading1"].fontSize, st["Heading2"].fontSize = 14, 11
    mono = ParagraphStyle("Mono", parent=st["Normal"], fontName="Mono", fontSize=8, leading=10.5,
                          backColor=colors.HexColor("#f4f6f8"), borderPadding=4)
    cell = ParagraphStyle("Cell", parent=st["Normal"], fontSize=7.8, leading=9.8, spaceAfter=0)
    head = ParagraphStyle("Head", parent=cell, textColor=colors.white, fontName="SansBold")
    box = ParagraphStyle("Box", parent=st["Normal"], backColor=colors.HexColor("#fff4e5"), borderPadding=6,
                         borderColor=colors.HexColor("#f47230"), borderWidth=0.8, spaceBefore=6, spaceAfter=10)
    keybox = ParagraphStyle("Key", parent=box, backColor=colors.HexColor("#e8f8f3"),
                            borderColor=colors.HexColor("#00b894"))
    caption = ParagraphStyle("Caption", parent=st["Normal"], fontName="SansItalic", fontSize=8, leading=10.5)

    class Doc(SimpleDocTemplate):
        def beforeDocument(self):
            # D-060: metadata is title, author and subject only; the date is the report date (as on the title page)
            # at day precision, with no time or time zone, and the creator field carries no tool or machine name.
            day = date.today().strftime("%Y%m%d")
            self.canv._doc.info._dateFormatter = lambda *_: f"D:{day}"
            self.canv.setCreator("")
            self.canv.setKeywords("")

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

    def t(text, style="Normal"):
        p(escape(text), style)

    def h1(text):
        story.append(CondPageBreak(60 * mm))
        p(escape(text), "Heading1")

    def h2(text):
        p(escape(text), "Heading2")

    def bullets(items):
        for it in items:
            p("• " + escape(it))

    def eq(text):
        story.append(Paragraph(escape(text), mono))
        story.append(Spacer(1, 4))

    def grid(headings, rows, widths=None):
        data = [[Paragraph(escape(str(c)), head) for c in headings]] + [
            [Paragraph(escape(str(c)), cell) for c in r] for r in rows]
        table = Table(data, colWidths=[w * mm for w in widths] if widths else None, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), navy),
                                   ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef5f5")]),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9d6d6"))]))
        story.append(table)
        story.append(Spacer(1, 8))

    def figure(name, width_mm=150, cap=None):
        path = FINAL / name
        if not path.exists():
            raise SystemExit(f"figure missing: {name}")
        from reportlab.lib.utils import ImageReader

        w, hgt = ImageReader(str(path)).getSize()
        width = width_mm * mm
        height = width * hgt / w
        if height > 200 * mm:
            height, width = 200 * mm, 200 * mm * w / hgt
        parts = [Image(str(path), width=width, height=height)]
        if cap:
            parts.append(Paragraph(escape(cap), caption))
        story.append(KeepTogether(parts))
        story.append(Spacer(1, 6))

    fm, res, cv, scr = s["final_model"], s["reserve"], s["cv"], s["screening"]
    capt = {x["file"]: x["caption"] for x in s["figures"]}
    vs = s["verification"]["summary"]
    # ------------------------------------------------------------------ cover
    story.append(Spacer(1, 38 * mm))
    p("PaperSentry: Retrieval-Aligned Joint Verification of Scientific Claims", "Title")
    story.append(Spacer(1, 12 * mm))
    for line in ("Final project report", f"Course: {s['project']['course']}", f"Student: {s['project']['student']}",
                 f"Registration number: {s['project']['registration']}", f"Date: {date.today().isoformat()}",
                 f"Final system: FINAL_JRV (candidate {fm['candidate']}, Tier {fm['tier']}, Plan {fm['plan']})",
                 f"Results bundle run_id: {s['run_id']}"):
        t(line)
    story.append(PageBreak())
    p("Contents", "Heading2")
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("TOC", parent=st["Normal"], fontSize=9, leading=12)]
    story.append(toc)
    story.append(PageBreak())

    # ------------------------------------------------------------------ abstract
    h1("Abstract")
    t("PaperSentry verifies scientific claims against a closed corpus of PubMed abstracts (SciFact). It retrieves "
      "abstracts, labels each as SUPPORT, CONTRADICT or NOT ENOUGH INFO (NEI), and selects rationale sentences. An "
      "audit of our earlier two-model pipeline (E1) showed that its verifier almost never answered NEI on the "
      "irrelevant abstracts returned by retrieval. FINAL_JRV replaces the ranker and verifier with one SciBERT model "
      "with a label head and a rationale head. It is trained on sentence-aligned windows of whole abstracts, with "
      "negatives mined by the same retriever it uses at inference, and followed by calibrated abstention. "
      f"On nested grouped cross-validation (development evidence, one seed), mean outer-fold end-to-end abstract "
      f"label-only F1 was {f(H['cv_mean_f1_final_jrv'])} for FINAL_JRV, {f(H['cv_mean_f1_e1_cal'])} for E1_CAL (the "
      f"old models with the same calibration and abstention) and {f(H['cv_mean_f1_e1'])} for E1 as frozen. Both "
      f"pre-registered gates passed. On the sealed internal reserve ({res['claims']} claims, single access), the "
      f"frozen FINAL_JRV reached precision {f(H['reserve_precision'])}, recall {f(H['reserve_recall'])} and F1 "
      f"{f(H['reserve_f1'])} (95% CI {f(H['reserve_f1_ci_lo'])}–{f(H['reserve_f1_ci_hi'])}). The pre-declared "
      f"comparators, scored in the same pass, reached F1 {f(H['reserve_e1_cal_f1'])} (E1_CAL) and "
      f"{f(H['reserve_e1_f1'])} (E1). FINAL_JRV's reserve F1 is higher than E1's as frozen (paired ΔF1 {f(H['reserve_delta_vs_e1'])}, 95% CI {f(H['reserve_delta_vs_e1_ci_lo'])}–{f(H['reserve_delta_vs_e1_ci_hi'])}, excluding zero; E1_CAL gains as much, so the gain is credited to calibrated abstention). "
      "FINAL_JRV's cross-validation advantage over E1_CAL did not replicate on the reserve. Every number was recomputed by an independent script "
      f"({vs['MATCH']} of {vs['checks']} checks matched).")

    # ------------------------------------------------------------------ introduction
    h1("1. Introduction")
    t("Automatic claim verification helps readers and reviewers check statements against the literature. The task "
      "has three stages: retrieval of candidate abstracts, rationale (evidence sentence) selection, and label "
      "prediction. Because every non-NEI label on an abstract outside the gold evidence set is a false positive, a "
      "practical verifier must abstain on the many irrelevant abstracts that retrieval returns. Our earlier pipeline "
      "(V3 E1) trained a sentence ranker and a verifier separately, with negatives that did not resemble the "
      "inference distribution. Its verifier labelled most retrieved non-evidence abstracts, which produced most of "
      "its false positives. This report presents FINAL_JRV, a joint verifier trained on exactly the inputs it "
      "receives at inference, and evaluates it under a leakage-controlled protocol with a sealed confirmatory set.")
    h2("Contributions")
    bullets(["A joint SciBERT verifier (label head on [CLS], rationale head on each sentence's [SEP]) that reads whole "
             "abstracts through sentence-aligned windows, so no gold rationale sentence is lost.",
             "Retrieval-aligned negative sampling: NEI training examples are mined from the frozen inference "
             "retriever, with group-aware exclusions.",
             "A single abstract-level decision function with temperature scaling and abstention thresholds tuned "
             "only on inner validation.",
             "A pre-registered protocol (gates, tiers, freeze manifest, crash-safe single-access reserve) and an "
             "independent re-computation of every reported number."])

    # ------------------------------------------------------------------ literature
    h1("2. Literature review")
    t("SciFact (Wadden et al., 2020) introduced the task, the corpus of 5,183 abstracts and the abstract- and "
      "sentence-level metrics used here. Its baseline VeriSci is a pipeline: TF-IDF retrieval, a RoBERTa rationale "
      "selector and a separate label predictor. ParagraphJoint (Li et al., 2021) encodes the claim with the whole "
      "abstract and learns rationale selection and stance jointly with multi-task learning. ARSJoint (Zhang et al., "
      "2021) adds abstract retrieval to the joint model and regularises rationale attention. VerT5erini (Pradeep et "
      "al., 2021) uses T5 for retrieval re-ranking, sentence selection and label prediction. MultiVerS (Wadden et "
      "al., 2022) uses a Longformer over the full document with a shared label and rationale objective, and adds weak "
      "supervision. SciFact-Open (Wadden et al., 2022) showed that performance drops sharply when the corpus becomes "
      "open-domain, and that many unannotated abstracts contain evidence. That caveat applies to our retrieval-mined "
      "negatives. FINAL_JRV follows the multi-task design of ParagraphJoint and MultiVerS at a scale that fits an "
      "8 GB GPU (SciBERT-base, Beltagy et al., 2019). Its specific change is to train on negatives drawn from its "
      "own inference retriever. Published numbers of these systems use other corpora, retrieval set-ups and splits, "
      "so they are not directly comparable with ours.")

    # ------------------------------------------------------------------ data
    h1("3. Dataset provenance")
    grid(["Dataset", "Source", "Licence", "Use here"],
         [["SciFact", "allenai/scifact (Wadden et al., 2020); abstracts from S2ORC (Lo et al., 2020)",
           "two statements: upstream LICENSE.md (since 2023): claims CC BY 4.0, abstracts ODC-By 1.0; original "
           "2020 release and Hugging Face card: CC BY-NC 2.0",
           "claims of the original train + dev releases; corpus of 5,183 abstracts; official test labels never used"],
          ["PubMed 200k RCT", "Franck-Dernoncourt/pubmed-rct (Dernoncourt & Lee, 2017)", "no licence found upstream",
           "earlier STANDARD stage (sentence roles); not used for claim verification"]], [26, 44, 50, 50])
    ds = s["data_stats_plan_a"]
    n_dev = cv["pooled"]["FINAL_JRV"]["abstract_label_only"]["claims"]
    t(f"The development pool has {n_dev} claims "
      f"after removing a sealed internal reserve of {res['claims']} claims, whose IDs, hashes and single-access "
      "record are kept by the seal API. PaperSentry's non-commercial academic use is consistent with either SciFact "
      "licence statement (details in THIRD_PARTY_NOTICES.md and docs/final/LICENCES_CORRECTION.md). Checksums and "
      "versions are listed in docs/final/DATASET_PROVENANCE.md. No "
      f"dataset text is redistributed in this report. Plan A training data: {ds['gold_pairs']} gold evidence pairs, "
      f"{ds['judged_nei_pairs']} annotated NEI pairs and {ds['mined_per_epoch']} mined negatives per epoch; "
      f"{ds['gold_rationale_sentences']} gold rationale sentences, of which "
      f"{ds['gold_rationale_sentences_dropped_by_truncation']} were lost to windowing.")

    # ------------------------------------------------------------------ methodology
    h1("4. Methodology")
    h2("4.1 Retrieval")
    t("A frozen hybrid retriever ranks the corpus with BM25 and an off-the-shelf MiniLM sentence encoder, and fuses "
      "the two rankings by reciprocal rank fusion (RRF). It is label-free, so mining negatives with it cannot leak "
      "labels. The top 20 abstracts per claim form the candidate pool, and the decision rule keeps the top k.")
    h2("4.2 Joint verifier")
    t("One SciBERT (scivocab, uncased) encoder reads [CLS] claim [SEP] title [SEP] s1 [SEP] … sn [SEP]. A label head "
      "on [CLS] predicts NEI / SUPPORT / CONTRADICT, and a rationale head on the [SEP] closing each sentence predicts "
      "whether that sentence is evidence. The model is trained with L = L_label + λ·L_rationale (λ = 5 for the "
      "selected candidate C1).")
    h2("4.3 Window supervision")
    t("Abstracts longer than 512 tokens are split into consecutive whole-sentence windows that each repeat the claim "
      "and title. Window labels follow four rules:")
    bullets(["(1) a window of a gold abstract that holds a gold rationale sentence takes the abstract's label;",
             "(2) a gold window without one becomes NEI with smoothing 0.1 and weight 0.5;",
             "(3) every window of an annotated NEI abstract is NEI at full weight;",
             "(4) every window of a mined negative is NEI with smoothing 0.1 and rationale weight 0.5."])
    h2("4.4 Negative sampling policy")
    t("Negatives are mined from the top-20 pool of each training claim. Excluded are the claim's own evidence "
      "abstracts, abstracts linked to any claim in the same group, and near-duplicates. Each epoch samples n_neg "
      "abstracts per claim (4 for C1): half from the top ranks and half at random. These negatives are unjudged: "
      "they are NEI under the official metric, but some may hide unannotated evidence. They are therefore "
      "metric-aligned supervision with possible label noise, not certain ground truth, which is why they get label "
      "smoothing and a reduced rationale weight.")
    h2("4.5 Aggregation and calibration")
    t("aggregate_abstract is the only function that turns window outputs into an abstract decision. After "
      "temperature scaling, a window passes if its argmax is not NEI, max(P_sup, P_con) ≥ τ_label, and some sentence "
      "has P_rat ≥ τ_rat. The abstract takes the label of the passing window with the highest directional "
      "probability. If no window passes, it is NEI. The rationale is the top three sentences (P_rat ≥ τ_rat) of the "
      "passing windows with that label. The temperature is fitted by NLL on inner-validation window labels, and k, "
      "τ_label and τ_rat are chosen on inner validation by end-to-end F1. The frozen system uses "
      f"T = {f(fm['decision']['temperature'])}, k = {fm['decision']['k']}, τ_label = {fm['decision']['tau_label']} "
      f"and τ_rat = {fm['decision']['tau_rat']}.")

    # ------------------------------------------------------------------ maths
    h1("5. Mathematical foundations")
    h2("BM25 and reciprocal rank fusion")
    eq("BM25(q, d) = Σ_t∈q IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))")
    eq("RRF(d) = Σ_r∈{BM25, MiniLM} 1 / (60 + rank_r(d))")
    h2("Label loss: weighted, smoothed cross-entropy")
    eq("ỹ = (1 − ε)·onehot(y) + ε/3;   L_label = − w_y · m · Σ_c ỹ_c · log softmax(z)_c")
    t("Here w_c = clip(√(N / (3·N_c)), 0.5, 5) is the class weight, ε is the smoothing (0 or 0.1) and m is the "
      "window weight from D-041 (0.5 or 1).")
    h2("Rationale loss: BCE with pos_weight")
    eq("L_rat = − (1/n) Σ_i r · [ π · s_i · log σ(u_i) + (1 − s_i) · log(1 − σ(u_i)) ]")
    t("Here π = clip(N_neg / N_pos, 1, 10) is the pos_weight, s_i are the gold sentence targets and r is the rationale "
      "weight (0.5 for mined windows). The joint loss is L = L_label + λ · L_rat.")
    h2("Temperature scaling and calibration error")
    eq("p = softmax(z / T),   T* = argmin_T Σ_windows − log p_y(T)   (T clipped to [0.05, 20])")
    eq("ECE = Σ_b (|B_b| / N) · | acc(B_b) − conf(B_b) |   (15 equal-width bins);   Brier = (1/N) Σ (conf − correct)²")
    h2("F1 and the claim-group bootstrap")
    eq("P = correct / predicted,   R = correct / gold,   F1 = 2PR / (P + R)")
    t("Uncertainty comes from resampling whole claim groups (Protocol A) with replacement: 2,000 resamples with a "
      "fixed seed, using the 2.5th and 97.5th percentiles of F1 recomputed from pooled counts. A paired ΔF1 uses the "
      "same resampled groups for both systems. Groups keep paraphrased, negated and evidence-sharing claims "
      "together, so the intervals are not overconfident.")

    # ------------------------------------------------------------------ architecture
    h1("6. Architecture")
    figure("figures/architecture.png", 165, "Top: the FINAL_JRV pipeline. Bottom: the joint verifier (one encoder, "
           "label head on [CLS], rationale head on every sentence's closing [SEP]).")

    # ------------------------------------------------------------------ training
    h1("7. Training strategy")
    tr = s["training"]
    t("The optimiser is AdamW (weight decay 0.01), with learning rates 2e-5 for the encoder and 1e-4 for the heads, "
      "6% warm-up of a 12-epoch linear schedule decaying to 10%, bf16 autocast and gradient clipping at 1.0. "
      f"Micro-batch {tr['plan_a']['micro_batch']} was chosen by a 20-step memory probe. Early stopping monitors "
      "inner-validation end-to-end F1 under the default rule (k = 3, τ_rat = 0.5), with patience 3 and minimum "
      "improvement 2e-3. Checkpoints (last and best) are written atomically, and resume restores the optimiser, "
      "scheduler, scaler and RNG states. Class weights (NEI/SUP/CON) in the Plan A run were "
      f"{', '.join(f(x, 3) for x in ds['class_weights_NEI_SUP_CON'])}, and the rationale pos_weight was "
      f"{f(ds['rationale_pos_weight'], 3)}.")
    grid(["CV unit", "status", "epochs", "best epoch", "T", "k", "τ_label", "τ_rat", "inner F1"],
         [[f"fold {k}", u["status"], u["epochs_run"], u["best_epoch"], f(u["calibration"]["temperature"]),
           u["calibration"]["k"], u["calibration"]["tau_label"], u["calibration"]["tau_rat"],
           f(u["calibration"]["inner_f1"])] for k, u in tr["cv_units"].items()],
         [17, 27, 17, 19, 18, 10, 19, 17, 20])
    t(f"Plan A retrained C1 on all {cv['pooled']['FINAL_JRV']['abstract_label_only']['claims']} development claims for {fm['fixed_epochs']} epochs (the median of the CV "
      f"best epochs {fm['cv_best_epochs']}). It was calibrated on pooled out-of-fold predictions of the CV units, "
      "an approximation for the retrained model.")

    # ------------------------------------------------------------------ protocol
    h1("8. Experimental protocol")
    bullets(["Nested grouped 5-fold cross-validation (Protocol A). Groups never cross fit, inner-validation and outer "
             "splits. Outer labels are used only for scoring.",
             f"G1 (fold 0): the selected candidate's tuned inner F1 must exceed E1_CAL's. Result: "
             f"{f(H['g1_selected_inner_f1'])} vs {f(H['g1_e1_cal_inner_f1'])}, "
             f"{'PASS' if s['gates']['G1']['pass'] else 'FAIL'}.",
             f"G2 (≥ 3 folds): mean outer F1 must beat E1 and E1_CAL, and the lower bound of the paired ΔF1 CI versus "
             f"E1_CAL must be above 0. Result: ΔF1 {f(H['cv_delta_vs_e1_cal'])}, CI "
             f"[{f(H['cv_delta_vs_e1_cal_ci_lo'])}, {f(H['cv_delta_vs_e1_cal_ci_hi'])}], "
             f"{'PASS' if s['gates']['G2']['pass'] else 'FAIL'}.",
             "Tiers: Tier 1 is FINAL_JRV if both gates pass. Tier 2 is E1_CAL if it beats E1. Tier 3 is E1 as frozen. "
             "Gates and tiers were fixed before training and never relaxed.",
             "Freeze: checkpoint, configuration, calibration, retriever signature, source hashes and the declared "
             f"comparators (E1, E1_CAL) were committed in a manifest at {fm['frozen_at_utc'][:19]}Z "
             f"(commit {fm['freeze_commit']}).",
             "Crash-safe sealed reserve. R1 unsealed once, kept only claim IDs and text, predicted, wrote the "
             "predictions with fsync and committed their SHA-256. R2 then read the labels and scored. Rescoring a "
             "hash-verified file is allowed and logged; re-predicting is refused."])

    # ------------------------------------------------------------------ results
    h1("9. Results")
    h2("9.1 Confirmatory: sealed internal reserve (single access)")
    rows = []
    for m in ("abstract_label_only", "abstract_label_rationale", "sentence_selection", "sentence_selection_label"):
        v, c = res["FINAL_JRV"][m], res["FINAL_JRV_ci95"][m]["ci95"]
        rows.append([m.replace("_", " "), f(v["precision"]), f(v["recall"]), f(v["f1"]), ci(c)])
    grid(["FINAL_JRV metric", "Precision", "Recall", "F1", "F1 95% CI"], rows, [52, 24, 24, 22, 42])
    rows = []
    for n in ("E1_CAL", "E1"):
        v, c = res["comparators"][n]["totals"]["abstract_label_only"], res["comparators"][n]["ci95"]["abstract_label_only"]
        rows.append([f"{n} (pre-declared comparator)", f(v["precision"]), f(v["recall"]), f(v["f1"]), ci(c["ci95"])])
    grid(["System (abstract label-only)", "Precision", "Recall", "F1", "F1 95% CI"], rows, [52, 24, 24, 22, 42])
    p_ = res["FINAL_JRV_pairs"]
    p(escape(f"Paired ΔF1 FINAL_JRV − E1_CAL on the reserve: {f(H['reserve_delta_vs_e1_cal'])} (95% CI "
             f"{f(H['reserve_delta_vs_e1_cal_ci_lo'])} to {f(H['reserve_delta_vs_e1_cal_ci_hi'])}). FINAL_JRV labelled "
             f"{pct(p_['nei_detection_on_non_evidence'])} of the retrieved non-evidence abstracts NEI; "
             f"{pct(p_['false_positive_share_from_non_evidence'])} of its false positives came from non-evidence "
             f"abstracts. Abstract-level ECE {f(p_['ece'])}, Brier {f(p_['brier'])}. Retrieval recall@1/3/5 on "
             f"reserve claims: {f(res['retrieval']['recall@1'])} / {f(res['retrieval']['recall@3'])} / "
             f"{f(res['retrieval']['recall@5'])} (recall@10 was not recorded)."), keybox)
    t("E1 and E1_CAL were declared as comparators in the committed freeze manifest before the reserve was opened. "
      "They were scored in the same single pass from the same hash-recorded predictions file, and no reserve "
      "prediction was made afterwards.")
    h2("9.2 Development evidence: nested cross-validation")
    rows = []
    for n, key in (("FINAL_JRV", "final_jrv"), ("E1_CAL", "e1_cal"), ("E1", "e1")):
        rows.append([n, f(H[f"cv_mean_f1_{key}"]), f(H[f"cv_pooled_precision_{key}"]), f(H[f"cv_pooled_recall_{key}"]),
                     f(H[f"cv_pooled_f1_{key}"]), f"[{f(H[f'cv_pooled_f1_{key}_ci_lo'])}, {f(H[f'cv_pooled_f1_{key}_ci_hi'])}]"])
    grid(["System", "Mean outer F1", "Pooled P", "Pooled R", "Pooled F1", "Pooled 95% CI"], rows, [26, 26, 24, 24, 24, 40])
    grid(["Fold", "E1", "E1_CAL", "FINAL_JRV"],
         [[k, f(v["E1"]), f(v["E1_CAL"]), f(v["FINAL_JRV"])] for k, v in cv["per_fold_f1"].items()], [20, 30, 30, 30])
    rows = []
    for n in ("FINAL_JRV", "E1_CAL", "E1"):
        tt = cv["pooled_totals"][n]
        rows.append([n, f(tt["abstract_label_rationale"]["f1"]), f(tt["sentence_selection"]["f1"]),
                     f(tt["sentence_selection_label"]["f1"])])
    grid(["System (CV pooled)", "Label+rationale F1", "Sentence selection F1", "Selection+label F1"], rows,
         [36, 40, 44, 44])
    t("Interpretation. The reserve F1 of FINAL_JRV is lower than its mean outer-fold F1. The outer-fold results "
      "guided model selection (gates, candidate, epochs), so they are development evidence and some optimism in them "
      "is expected; the cause of the gap was not measured and none is claimed. On CV, FINAL_JRV beat E1_CAL on "
      "label-only F1, but on the reserve its F1 is below E1_CAL's and the paired CI includes zero. The reserve "
      "therefore does not confirm that advantage: FINAL_JRV's cross-validation advantage over E1_CAL did not "
      "replicate on the reserve. Both systems scored higher F1 than E1 as frozen, on CV and on the reserve; these "
      f"have paired 95% CIs above zero for FINAL_JRV (reserve ΔF1 {f(H['reserve_delta_vs_e1'])}, CI {f(H['reserve_delta_vs_e1_ci_lo'])}–{f(H['reserve_delta_vs_e1_ci_hi'])}; "
      f"CV ΔF1 {f(H['cv_delta_vs_e1'])}, CI {f(H['cv_delta_vs_e1_ci_lo'])}–{f(H['cv_delta_vs_e1_ci_hi'])}), but E1_CAL gains as much. On CV the paired ΔF1 against E1_CAL has a 95% CI above zero. FINAL_JRV's gain lies in the label decision, above all abstention on irrelevant abstracts. Its "
      "rationale selection (sentence-level and label+rationale F1) is weaker than that of E1's dedicated ranker.")

    # ------------------------------------------------------------------ comparisons and figures
    h1("10. Model comparisons")
    figure("figures/prf_comparison.png", 165, capt["figures/prf_comparison.png"])
    figure("figures/nei_detection.png", 120, capt["figures/nei_detection.png"])
    figure("figures/per_class_f1.png", 130, s["figures"][4]["caption"])
    t("E1 → E1_CAL isolates calibration and abstention: the same models with a new temperature, k and thresholds. "
      "E1_CAL → FINAL_JRV isolates retraining one joint model with window supervision and retrieval-mined negatives. "
      "E1_CAL's fitted temperature reached the upper limit 20 on every fold, so its label threshold was effectively "
      "inactive and its gain came from k and the ranker gate. FINAL_JRV's temperature "
      f"{'stayed inside the fit range on every fold and in the Plan A calibration' if not s['findings']['final_jrv_temperature_at_limit'] else 'hit a limit on ' + ', '.join(s['findings']['final_jrv_temperature_at_limit'])}"
      f" (Plan A T = {f(H['plan_a_temperature'])}).")
    sc_rows = [[c, f(v["inner_f1"]), v["best_epoch"], v["epochs_run"]] for c, v in scr["candidates"].items()]
    if scr["C0_ablation"]:
        sc_rows.append(["C0 (ablation, λ = 0)", f(scr["C0_ablation"]["inner_f1"]), scr["C0_ablation"]["best_epoch"],
                        "-"])
    sc_rows.append(["E1_CAL (gate bar)", f(scr["E1_CAL_inner_f1"]), "-", "-"])
    grid(["Screening, fold 0", "Tuned inner F1", "Best epoch", "Epochs"], sc_rows, [50, 34, 28, 24])
    figure("figures/screening.png", 115, capt["figures/screening.png"])
    t(f"C0 status: {scr['C0_status']}. C0 reached a higher fold-0 inner F1 than the selected C1. It ran on one fold "
      "only, as an ablation that cannot output rationales, so it is not evidence that removing the rationale head "
      "would generalise better.")

    h1("11. Confusion matrices")
    figure("figures/confusion_cv.png", 95, capt["figures/confusion_cv.png"])
    figure("figures/confusion_reserve.png", 95, capt["figures/confusion_reserve.png"])

    h1("12. Learning curves and calibration")
    figure("figures/learning_curves.png", 165, capt["figures/learning_curves.png"])
    pa = fm["plan_a_abstract_ece_brier"]
    t(f"Plan A pooled out-of-fold abstract-level ECE was {f(pa['before']['ece'])} before and {f(pa['after']['ece'])} "
      f"after temperature scaling (Brier {f(pa['before']['brier'])} / {f(pa['after']['brier'])}). On the reserve, "
      f"ECE was {f(H['reserve_ece'])} and Brier {f(H['reserve_brier'])}.")
    figure("figures/reliability.png", 140, capt["figures/reliability.png"])
    figure("figures/threshold_grid.png", 160, capt["figures/threshold_grid.png"])
    figure("figures/recall_at_k.png", 115, capt["figures/recall_at_k.png"])

    # ------------------------------------------------------------------ error analysis / XAI
    h1("13. Error analysis")
    pc = cv["pairs_FINAL_JRV"]
    cmx = pc["confusion_rows_gold_cols_pred"]
    t(f"Over the CV outer folds, FINAL_JRV labelled {pct(pc['nei_detection_on_non_evidence'])} of retrieved "
      f"non-evidence abstracts NEI, compared with {pct(cv['pairs_E1_CAL']['nei_detection_on_non_evidence'])} for "
      f"E1_CAL. Even so, {pct(pc['false_positive_share_from_non_evidence'])} of its {pc['false_positives']} false "
      "positives come from non-evidence abstracts. The development examples in the notebook are topically close "
      "abstracts that share entities and outcome terms with the claim. Whether some of them contain unannotated "
      "evidence was not measured. "
      f"CONTRADICT is the weakest class (per-class F1 {f(pc['per_class']['CONTRADICT']['f1'])} on CV and "
      f"{f(res['FINAL_JRV_pairs']['per_class']['CONTRADICT']['f1'])} on the reserve). Of the "
      f"{sum(cmx[2])} gold CONTRADICT pairs on CV, {cmx[2][0]} were predicted NEI and {cmx[2][1]} SUPPORT. "
      f"Missed evidence has two measured sources: gold abstracts outside the retrieved top k (recall@3 "
      f"{f(cv['retrieval']['recall@3'])} on CV), and retrieved gold abstracts labelled NEI ({cmx[1][0]} SUPPORT and "
      f"{cmx[2][0]} CONTRADICT pairs on CV). Concrete development examples are listed in Section 18 of the executed "
      "notebook; no reserve claim is inspected.")
    h1("14. Explainability")
    t("Integrated Gradients (Sundararajan et al., 2017) is computed on the label logit of the window that decided "
      "the abstract, with a [PAD]-embedding baseline that keeps [CLS] and [SEP]. It uses adaptive Gauss–Legendre "
      "quadrature, and attributions are shown only if completeness (sum of attributions equals the logit "
      "difference) and stability (attributions change little when the number of steps doubles) both pass. The "
      "notebook (Section 19) shows rationale probabilities and IG attributions for development claims, computed "
      "live from the frozen checkpoint. The Streamlit demo shows the same outputs and reports the quadrature status "
      "when an attribution is withheld.")

    # ------------------------------------------------------------------ agent and PubMed (STANDARD stage)
    ag, pm = s["context"]["standard_agent"], s["context"]["standard_pubmed"]
    h1("15. Agentic evidence auditing and PubMed classification (earlier STANDARD stage)")
    h2("15.1 Agentic evidence auditor")
    t("PaperSentry includes a bounded, tool-using agentic auditor (src/papersentry/agents/workflow.py), built and "
      "evaluated in the earlier STANDARD stage with the STANDARD ranker and verifier. After each round of retrieve, "
      "rerank, select evidence and verify, it decides by itself whether to stop or to plan a follow-up round. A "
      "follow-up is a keyword query, an alternate retrieval policy, or a counter-evidence query: null or contrary "
      "findings after a provisional SUPPORT, replication evidence after a CONTRADICT. Its tools are hybrid "
      "retrieval (BM25, dense MiniLM, fusion), the SciBERT sentence ranker and the SciBERT verifier. It abstains "
      "(NEI) when no directional prediction reaches the validation-tuned confidence threshold, stops early on "
      "opposing confident signals, and records every action in a trace. The executed supplementary notebook "
      "(notebooks/PaperSentry_Agentic_Supplement.ipynb) runs it live with the existing models (the traces reproduce "
      "the saved ones) and reports the saved evaluation on the 300-claim STANDARD test set (SciFact official dev). "
      "That test set differs from FINAL_JRV's, so these numbers are not comparable with Sections 9–10.")
    c, d = ag["conditions"], ag["paired"]
    grid(["Condition (saved STANDARD evaluation)", "Claim macro F1", "Coverage", "Abstracts assessed"],
         [[n, f(c[k]["claim_macro_f1"]), f(c[k]["coverage"]), f"{c[k]['mean_assessed_documents']:.2f}"]
          for k, n in (("single", "Single pass"), ("single_budget_matched", "Budget-matched single pass"),
                       ("agent", "Agent (up to 3 rounds)"))], [62, 34, 30, 40])
    dl = d["agent_minus_single"]["ci95"]
    dm = d["agent_minus_single_budget_matched"]["ci95"]
    t(f"Agent − single pass: Δ {f(d['agent_minus_single']['point_delta'])} (paired 95% CI {f(dl[0])} to "
      f"{f(dl[1])}). Agent − budget-matched single pass: Δ {f(d['agent_minus_single_budget_matched']['point_delta'])} "
      f"(paired 95% CI {f(dm[0])} to {f(dm[1])}). Both intervals include zero, so no performance improvement from "
      "the agent is claimed. Its demonstrated value is auditability: counter-evidence search, cited sources, stop "
      "reasons and abstention. It was not re-evaluated with FINAL_JRV.")
    h2("15.2 PubMed 200k RCT sentence classification (separate task)")
    best = pm["models"]["scibert_context"]
    ce = pm["context_effect_scibert"]
    t("This is sentence classification, not claim verification: each sentence of a randomised-controlled-trial "
      "abstract is labelled with its rhetorical role (BACKGROUND, OBJECTIVE, METHODS, RESULTS, CONCLUSIONS). "
      f"The best model, SciBERT with context, reached accuracy {f(best['accuracy'])} and macro F1 "
      f"{f(best['macro_f1'])} on {best['n']:,} test sentences. Context against target-only SciBERT gives Δ macro F1 "
      f"{f(ce['point_delta'])} (paired 95% CI {f(ce['ci95'][0])} to {f(ce['ci95'][1])}). These numbers are not "
      "comparable with any claim-verification F1 in this report. "
      f"The models were trained on a fixed {PUBMED_TRAIN_SUBSET:,}-abstract subset of the PubMed 200k RCT training "
      f"split ({100 * PUBMED_TRAIN_SUBSET / PUBMED_TRAIN_TOTAL:.1f}% of its {PUBMED_TRAIN_TOTAL:,} training abstracts; "
      "configs/profiles.json:3, applied in src/papersentry/data/prepare.py:197) and evaluated on the full test split "
      f"of {best['n']:,} sentences, so they are not directly comparable with results trained on the full split.")

    # ------------------------------------------------------------------ verification
    h1("16. Independent verification and official-scorer status")
    off = s["verification"]["official_scorer"]
    t(f"scripts/phase2_independent_verify.py imports none of the training, evaluation, aggregation or scoring code. "
      "It re-implements the SciFact abstract- and sentence-level rules, the decision rule, the claim-group bootstrap "
      "and ECE/Brier from their specifications. It re-derives every FINAL_JRV and E1_CAL decision from the saved "
      "scores, rescores the saved, hash-verified reserve predictions without a new unseal, verifies the freeze "
      f"manifest hashes and confirms G1 and G2. Result: {vs['checks']} checks, {vs['MATCH']} MATCH, "
      f"{vs['MISMATCH']} MISMATCH (tolerance 1e-6). Re-applying the decision rule to the saved window scores "
      f"reproduced all {s['verification']['decision_rule_reapplied']['pairs']} saved CV decisions. The official "
      f"allenai/scifact evaluation script was {off['status']}. Equivalence evidence:")
    bullets(off["equivalence_evidence"])

    # ------------------------------------------------------------------ reproducibility
    h1("17. Reproducibility")
    t("All commands run from the project root on Windows PowerShell with the project-local virtual environment "
      "(.venv). Every cache, Jupyter directory and temporary file stays inside the project. The commands below were "
      "run successfully for this submission:")
    for c in (r"powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage verify",
              r"powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage notebook",
              r"powershell -ExecutionPolicy Bypass -File .\run_final.ps1 -Stage report",
              r".\.venv\Scripts\python.exe scripts\phase2_independent_verify.py",
              r".\.venv\Scripts\python.exe scripts\phase2_ledger.py after",
              r".\.venv\Scripts\python.exe -m streamlit run demo\pages\1_FINAL_JRV.py --server.headless true"):
        eq(c)
    t(f"Single training seed {s['seed']}. Training, freeze and reserve stages are locked after completion (D-047). "
      "Fingerprints of every frozen artifact are compared before and after this phase "
      "(v3/results/FINAL_JRV/phase2/FROZEN_LEDGER_*.json).")

    # ------------------------------------------------------------------ limitations
    h1("18. Limitations")
    bullets([
        "The reserve F1 is lower than the CV mean. CV guided model selection, so its numbers are optimistic "
        "development evidence. On the reserve, FINAL_JRV did not beat E1_CAL (the paired CI includes zero).",
        "The comparisons with E1 and E1_CAL rest on CV and on one 117-claim reserve pass with wide intervals.",
        "Retrieval-mined negatives are unjudged, metric-aligned supervision with possible label noise, not certain "
        "ground truth.",
        "E1_CAL's temperature hit its upper limit (20) on every fold, so its gain came from k and the ranker gate, not "
        "from the label threshold. FINAL_JRV's temperature stayed within range.",
        "Rationale selection by the joint model is weaker than E1's dedicated ranker on CV.",
        "Single training seed: seed variance is not measured.",
        "The Plan A calibration was fitted on pooled out-of-fold predictions of the CV units, an approximation for "
        "the retrained model.",
        "Closed SciFact corpus. Published SciFact and MultiVerS numbers use different corpora, retrieval and splits, "
        "and are not directly comparable.",
        "The fold grouping and the audits were AI-assisted, not human annotation.",
        "The official allenai scorer was not available offline. Equivalence rests on the evidence in Section 16.",
        "The demo is a research prototype over a limited corpus and is not medical advice.",
        f"The PubMed models (Section 15.2) were trained on {PUBMED_TRAIN_SUBSET:,} of the {PUBMED_TRAIN_TOTAL:,} "
        "training abstracts.",
        "The reserve timeline rests on the freeze manifest, the seal access record, the predictions record and git "
        "commit timestamps; the timestamps are set by the author's machine and are not independently attested.",
        "The registration number is published intentionally and was used as the single random seed."])
    p("<b>Oracle diagnostic — not a trained-model result.</b> The E1 audit estimated an upper bound for E1 with its "
      "predictions on non-evidence abstracts removed. It is a thought experiment, not a model, and is shown only in "
      "the notebook with its source file.", box)

    # ------------------------------------------------------------------ conclusion
    h1("19. Conclusion")
    t("FINAL_JRV replaced a two-model pipeline with one joint verifier trained on the windows and retrieved negatives "
      "it meets at inference. It raised NEI detection on irrelevant abstracts and passed both pre-registered gates on "
      "cross-validation. On the single confirmatory reserve evaluation it scored a higher F1 than the earlier "
      "system as frozen (paired 95% CI above zero), and its cross-validation "
      "advantage over the same old models with calibrated abstention (E1_CAL) did not replicate on the reserve. "
      "Calibration "
      "and abstention therefore explain much of the gain over E1. The joint model's contribution beyond them is not "
      "established on held-out data, and its rationale selection is weaker. Promising next steps are more seeds and "
      "a larger confirmatory set, a stronger rationale head or a ranker-assisted rationale gate, and human "
      "judgement of the mined negatives.")

    h1("References")
    for ref in REFERENCES:
        t(ref)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Sans", 7.5)
        canvas.setFillColor(colors.HexColor("#526779"))
        canvas.drawString(18 * mm, 10 * mm, f"PaperSentry FINAL_JRV · Mahmoud Maher · 231000814 · run_id {s['run_id']}")
        canvas.drawRightString(192 * mm, 10 * mm, f"{doc.page}")
        canvas.restoreState()

    doc = Doc(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
              title="PaperSentry: Retrieval-Aligned Joint Verification of Scientific Claims", author="Mahmoud Maher",
              subject=f"FINAL_JRV results; summary run_id {s['run_id']}")
    doc.multiBuild(story, onLaterPages=footer, onFirstPage=footer)
    if OUT.parent == ROOT:
        (ROOT / "docs" / "final").mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT, ROOT / "docs" / "final" / OUT.name)
    return OUT


def architecture_figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, axes = plt.subplots(2, 1, figsize=(10, 4.4), gridspec_kw={"height_ratios": [1, 1.3]})

    def box(ax, x, y, w, h, text, fc="#cce3fd", ec="#257de0"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5)

    def arrow(ax, x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "color": "#444", "lw": 1.1})

    ax = axes[0]
    ax.axis("off")
    ax.set_xlim(-0.02, 1)   # D-060: room for the round-pad of boxes at x = 0 (was clipped)
    ax.set_ylim(0, 1)
    steps = [("Claim", 0.0, 0.07), ("Hybrid retrieval\nBM25 + MiniLM, RRF\n(frozen, top-k)", 0.10, 0.16),
             ("Sentence windows\nclaim + title +\nwhole sentences", 0.29, 0.15),
             ("Joint SciBERT\nverifier", 0.47, 0.12), ("aggregate_abstract\nT, k, τ_label, τ_rat", 0.62, 0.16),
             ("label,\nrationale,\nconfidence", 0.81, 0.12)]
    for i, (txt, x, w) in enumerate(steps):
        box(ax, x, 0.2, w, 0.6, txt, fc="#e8f8f3" if i == 3 else "#cce3fd", ec="#00b894" if i == 3 else "#257de0")
    for i in range(len(steps) - 1):
        arrow(ax, steps[i][1] + steps[i][2], 0.5, steps[i + 1][1], 0.5)
    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(-0.02, 1)   # D-060: room for the round-pad of boxes at x = 0 (was clipped)
    ax.set_ylim(0, 1)
    toks = ["[CLS]", "claim", "[SEP]", "title", "[SEP]", "s1", "[SEP]", "s2", "[SEP]", "…", "[SEP]"]
    for i, tk in enumerate(toks):
        box(ax, 0.02 + i * 0.087, 0.02, 0.075, 0.15, tk, fc="#f2f2f2", ec="#999999")
        arrow(ax, 0.057 + i * 0.087, 0.17, 0.057 + i * 0.087, 0.33)
    box(ax, 0.02, 0.33, 0.95, 0.2, "SciBERT encoder (scivocab, 12 layers), shared", fc="#e8f8f3", ec="#00b894")
    box(ax, 0.0, 0.72, 0.24, 0.24, "Label head on [CLS]\nNEI / SUPPORT / CONTRADICT\nweighted smoothed CE")
    box(ax, 0.40, 0.72, 0.36, 0.24, "Rationale head on each sentence's [SEP]\nP(rationale), BCE with pos_weight")
    arrow(ax, 0.057, 0.53, 0.12, 0.72)
    for i in (6, 8, 10):
        arrow(ax, 0.057 + i * 0.087, 0.53, 0.58, 0.72)
    ax.text(0.79, 0.84, "L = L_label + λ·L_rationale", fontsize=8, va="center")
    (FINAL / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(FINAL / "figures" / "architecture.png", dpi=170, bbox_inches="tight")
    fig.savefig(FINAL / "figures" / "architecture.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture_figure()
    print(build(), file=sys.stderr)
