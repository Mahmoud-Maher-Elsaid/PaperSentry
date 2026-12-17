"""Artifact-backed academic PDF with a generated table of contents."""

from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

from papersentry.evaluation.figures import generate_figures
from papersentry.experiment import verified_results
from papersentry.utils.paths import json_lines, local, sha256

TITLE = (
    "PaperSentry: An Agentic Scientific Evidence Verification Framework with Hybrid Retrieval, "
    "Transformer Fine-Tuning, and Cross-Study Contradiction Analysis"
)


def build_report(profile: str) -> Path:
    """Build the submission PDF only from a verified completed STANDARD or EXTENDED run."""
    if profile == "smoke":
        raise ValueError("The submission PDF requires a completed STANDARD or EXTENDED experiment.")
    result, result_path = verified_results(profile)
    figures = generate_figures(profile)

    from matplotlib import get_data_path
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.platypus.tableofcontents import TableOfContents

    navy, teal, gray = map(colors.HexColor, ("#17324b", "#167e77", "#526779"))
    styles = getSampleStyleSheet()
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    for name, suffix in (("PaperSans", ""), ("PaperSansBold", "-Bold"), ("PaperSansItalic", "-Oblique")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / f"DejaVuSans{suffix}.ttf")))
    styles["Normal"].fontName = "PaperSans"
    styles["Italic"].fontName = "PaperSansItalic"
    for kind in ("Title", "Heading1", "Heading2"):
        styles[kind].fontName = "PaperSansBold"
    styles["Normal"].fontSize = 9.5
    styles["Normal"].leading = 14
    styles["Normal"].spaceAfter = 7
    styles["Normal"].textColor = navy
    styles["Title"].fontSize = 24
    styles["Title"].leading = 30
    styles["Title"].textColor = navy
    styles["Heading1"].textColor = navy
    styles["Heading1"].spaceBefore = 12
    styles["Heading2"].textColor = teal
    cell_style = ParagraphStyle("TableCell", parent=styles["Normal"], fontSize=8, leading=10)
    head_style = ParagraphStyle("TableHeading", parent=cell_style, textColor=colors.white, fontName="PaperSansBold")

    class AcademicReport(SimpleDocTemplate):
        def afterFlowable(self, flowable):
            if isinstance(flowable, Paragraph) and flowable.style.name == "Heading1":
                title = flowable.getPlainText()
                key = title.lower().replace(" ", "-")
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(title, key, level=0)
                self.notify("TOCEntry", (0, title, self.page, key))

    story = []

    def p(text, style="Normal"):
        story.append(Paragraph(escape(str(text)), styles[style]))

    def section(text):
        p(text, "Heading1")

    def grid(headings, rows, widths=None):
        contents = [[Paragraph(escape(str(cell)), head_style) for cell in headings]]
        contents.extend([[Paragraph(escape(str(cell)), cell_style) for cell in row] for row in rows])
        table = Table(contents, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy), ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#eef5f5")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, teal),
        ]))
        story.extend([table, Spacer(1, 12)])

    def figure(key, caption):
        if key in figures:
            img = Image(str(figures[key]))
            scale = min(166 * mm / img.imageWidth, 96 * mm / img.imageHeight)
            img.drawWidth = img.imageWidth * scale
            img.drawHeight = img.imageHeight * scale
            story.append(img)
            p(caption, "Italic")

    def number(value):
        return "Unavailable" if value is None else f"{value:.3f}"

    p("AASTMT  |  COLLEGE OF ARTIFICIAL INTELLIGENCE", "Heading2")
    story.append(Spacer(1, 34 * mm))
    p(TITLE, "Title")
    story.append(Spacer(1, 17 * mm))
    p("Mahmoud Maher", "Heading2")
    p("Registration ID 231000814")
    p("Natural Language Processing")
    p(f"Technical research report  |  {profile.upper()} executed profile")
    p("Submission deadline 18 December 2026, 22:00 Cairo time")
    story.append(PageBreak())
    p("Table of contents", "Title")
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("Contents", fontName="PaperSans", fontSize=10, leading=18, textColor=navy)]
    story.extend([toc, PageBreak()])

    section("Abstract and research questions")
    p("PaperSentry pairs scientific sentence classification with a local scientific evidence audit. "
      "The system retrieves abstracts, identifies candidate evidence, verifies the claim against selected sentences, "
      "and searches for counter-evidence under a fixed budget. All numeric results derive from the frozen profile.")
    for q in (
        "RQ1. Does adjacent sentence context improve PubMed rhetorical role classification at fixed training data?",
        "RQ2. Do dense retrieval, rank fusion and cross-encoder reranking improve SciFact evidence document retrieval?",
        "RQ3. How much does evidence selection affect verification under oracle and retrieved conditions?",
        "RQ4. How does a bounded follow-up change evidence quality, abstention, and latency?",
        "RQ5. Do attributed tokens show larger deletion effects than seeded random token controls?",
    ):
        p(q)
    figure("architecture", "Figure 1. Scientific sentence model study and the bounded evidence audit.")

    section("Data, provenance and leakage")
    data = result["data"]
    grid(("Archive", "SHA-256"), [(name, row["sha256"]) for name, row in data["archives"].items()], [105, 365])
    pub = data["pubmed_audit"]
    grid(("PubMed split", "Source abstracts", "Selected", "Exact exclusions", "Near flags"), [
        (split, row["abstracts"], row["selected_abstracts"], row.get("excluded_cross_split_exact", 0),
         row.get("cross_split_sketch_matches", 0)) for split, row in pub.items()], [90, 100, 90, 100, 90])
    sci = data["scifact_audit"]
    p(f"SciFact contains {sci['corpus_documents']:,} abstracts. Official claim counts are "
      f"{sci['official_counts']['train']} train, {sci['official_counts']['dev']} development, and "
      f"{sci['official_counts']['test']} test. The test archive contains claim text and IDs. "
      "Official development supplies the labeled project final evaluation. An independent validation partition "
      "comes from official training with related claim and document groups kept together.")
    p(f"Internal fit/validation document overlap is {sci['internal_document_overlap']}. "
      f"Fit and final share {sci['fit_final_shared_documents']} linked corpus documents. The collection is "
      "transductive. A capped bottom-shingle sketch estimates cross-partition resemblance for PubMed. "
      "Exact matches and detected cross-split near matches are excluded by fixed holdout priority.")
    figure("dataset", "Figure 2. Prepared splits and SciFact label distribution.")

    section("Mathematical and experimental methods")
    p("TF-IDF Logistic Regression estimates p(y|x) = softmax(Wx + b). The paired baseline concatenates the two "
      "TF-IDF vectors, their elementwise product, and absolute difference. TF-IDF and the BiLSTM vocabulary are fitted "
      "on training inputs. The shared BiLSTM encoder concatenates forward/backward states per sentence, followed by "
      "target/neighbor concatenation, relative position, dropout, and a classification head.")
    p("SciBERT accepts the target with optional neighboring text, or a claim paired with a sentence or evidence span. "
      "Separate SciBERT heads optimize cross-entropy for role classification, sentence relevance and verification. "
      "Temperature T fits validation log likelihood, yielding normalize(exp(logit / T)).")
    p("BM25 sums IDF(t) * tf(t,d)(k1+1) / [tf(t,d)+k1(1-b+b|d|/avgdl)] over query tokens. "
      "Dense retrieval uses cosine between normalized masked-mean MiniLM vectors. RRF scores each document as the "
      "sum of 1/(60 + rank) over lists. Candidate abstracts are reranked by maximum sentence relevance.")
    p("Each gold SciFact rationale consists of a direction and a complete sentence set. Empty annotations yield "
      "NEI at claim level. Conflicting documented directions yield MIXED. Three-way claim metrics omit MIXED and "
      "include it in the evidence and document evaluation. Joint matching requires the same document and direction "
      "and inclusion of a complete annotated rationale.")
    p("The follow-up policy expands a common first pass, using query terms, counter-evidence cues, and bounded "
      "iterations. Competing high-confidence model signals from distinct abstracts trigger abstention. "
      "The action log retains the query, rankings, sentence selection, verification, and stopping reason.")

    section("Training and computational efficiency")
    runtime = result["hardware"]
    gpus = ", ".join(f"{gpu['name']} ({gpu['vram_bytes'] / 1024**3:.1f} GiB)" for gpu in runtime["gpus"]) or "CPU"
    p(f"Runtime Python {runtime['python']}, PyTorch {runtime['torch_version']}. Hardware {gpus}. "
      f"Batch size {result['config']['batch']}, gradient accumulation {result['config']['accumulate']}, "
      f"seed {result['config']['seed']}. AdamW, clipping, scheduled learning rates, AMP when available, "
      "and validation macro F1 govern the resumable neural training.")
    grid(("Model", "Parameters", "Train seconds", "Example/s", "Peak GPU MiB", "Val. F1"), [
        (name, f"{item['parameters']:,}", number(item["training_seconds"]),
         number(max((e["examples_per_second"] for e in item["history"]), default=None)),
         number(max((e["peak_allocated_gpu_bytes"] / 1024**2 for e in item["history"]
                     if e["peak_allocated_gpu_bytes"] is not None), default=None)),
         number(item["validation_macro_f1"]))
        for name, item in result["training"].items()
    ], [110, 75, 75, 70, 75, 65])
    figure("training", "Figure 3. Recorded training cross-entropy and validation macro F1 by epoch.")

    section("Scientific sentence classification")
    grid(("Model", "Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1", "ECE", "ms/item"), [
        (name, *(number(metrics[key]) for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                                                 "weighted_f1", "ece_10", "inference_ms_per_sentence")))
        for name, metrics in result["pubmed"]["models"].items()
    ], [105, 50, 50, 50, 55, 60, 45, 55])
    figure("pubmed_confusion", "Figure 4. Raw counts on the PubMed final set.")
    figure("calibration", "Figure 5. Reliability and selective-risk curves on the final set.")

    section("Document retrieval and verification")
    grid(("Retrieval", "Recall@10", "Precision@10", "MRR@10", "nDCG@10", "Mean ms"), [
        (name, *(number(metrics["at_k"].get("10", {}).get(key)) for key in ("recall", "precision", "mrr", "ndcg")),
         number(metrics["mean_latency_seconds"] * 1000))
        for name, metrics in result["scifact"]["retrieval"].items()
    ], [115, 70, 80, 65, 70, 70])
    figure("retrieval", "Figure 6. Search on the same corpus and evidence-bearing queries.")
    grid(("Condition", "Claim F1", "Sentence F1", "Doc label F1", "Joint F1", "Coverage", "Mean ms"), [
        (name, number(row["claim_macro_f1"]), number(row["sentences"]["f1"]), number(row["document_label"]["f1"]),
         number(row["joint"]["f1"]), number(row["coverage"]), number(row["mean_latency_seconds"] * 1000))
        for name, row in result["scifact"]["verification"].items()
    ], [103, 60, 70, 75, 55, 55, 52])
    p("Sentence F1 counts rationale sentences only for abstracts given a directional label at or above the "
      "frozen threshold, following the SciFact convention. single_budget_matched reads as many abstracts as the "
      "agent's ceiling in one pass, which separates the follow-up policy from the larger reading budget.")
    disjoint = result["scifact"].get("verification_document_disjoint", {})
    if disjoint.get("verification"):
        p(f"Sensitivity subset: {disjoint['n_claims']} of {disjoint['n_total']} final claims cite no corpus "
          "document that appears in any training or validation claim. Official SciFact train and development "
          "contain claim variants citing the same abstract, so this subset bounds that transductive effect.")
        grid(("Condition (document-disjoint)", "Claim F1", "Sentence F1", "Joint F1", "Coverage"), [
            (name, number(row["claim_macro_f1"]), number(row["sentences"]["f1"]), number(row["joint"]["f1"]),
             number(row["coverage"])) for name, row in disjoint["verification"].items()
        ], [150, 75, 80, 75, 70])
    p("Final pair diagnostics compare the classifiers on gold evidence and deterministic weak negatives. "
      "The relevance classifier uses matched gold and sampled sentence pairs.")
    grid(("Pair model", "N", "Accuracy", "Macro F1", "ECE", "Brier", "NLL"), [
        (name, row["n"], *(number(row[key]) for key in ("accuracy", "macro_f1", "ece_10", "brier", "nll")))
        for name, row in result["scifact"]["supervised_pair_metrics"].items()
    ], [112, 58, 60, 65, 60, 60, 55])
    figure("scifact_confusion", "Figure 7. Agent claim-level decisions on eligible SciFact claims.")

    section("Statistical analysis and ablations")
    p("Paired percentile bootstrap draws resample whole PubMed abstracts or SciFact claim components connected "
      "by claim similarity and source document. Common draws hold sampling variation constant within each comparison. "
      "Intervals condition on the fitted models, selected corpus, and annotation protocol.")
    for block in (result["pubmed"]["paired_bootstrap"], result["scifact"]["paired_bootstrap"],
                  result["scifact"]["retrieval_paired_bootstrap"]):
        grid(("Paired comparison", "Metric", "Delta", "95% delta interval", "Units"), [
            (name.replace("_minus_", " - "), row["metric"], number(row["point_delta"]),
             " to ".join(map(number, row.get("paired_delta_ci95", []))) or "Unavailable", row["units"])
            for name, row in block.items()
        ], [187, 83, 52, 102, 46])

    section("Agent trace and error analysis")
    stored = json_lines(local("artifacts", "predictions", profile, "scifact.jsonl"))
    chosen = next((row for row in stored if row["conditions"]["agent"]["conflicting_model_signals"]), stored[0])
    agent = chosen["conditions"]["agent"]
    p(f"Claim {chosen['claim_id']}, gold {chosen['gold_label']}, agent decision {agent['label']}. {agent['claim']}")
    p(f"The agent assessed {agent['assessed_documents']} documents and stopped with {agent['stop_reason']}.")
    grid(("Step", "Action", "Recorded detail"), [
        (row["step"], row["action"],
         row.get("reason") or row.get("query") or str(row.get("document_ids", "")) or row.get("decision", ""))
        for row in agent["action_trace"]
    ], [42, 122, 306])
    for direction, sources in agent["directional_sources"].items():
        candidates = [doc for doc in agent["documents"] if doc["doc_id"] in sources]
        for doc in candidates[:1]:
            p(f"{direction} model signal, SciFact corpus ID {doc['doc_id']}. {doc['title']}")
            p(" ".join(f"[{item['index']}] {item['text']}" for item in doc["evidence"])[:900])
    errors = result["scifact"]["error_cases"]
    p(f"The agent disagreed with {result['scifact']['total_agent_errors']} eligible gold labels. "
      "Examples distinguish missing evidence documents from direction or abstention errors.")
    if errors:
        grid(("Claim", "Gold", "Single", "Agent", "Gold docs", "Hybrid top five"), [
            (case["claim_id"], case["gold"], case["single"], case["agent"], case["gold_document_ids"],
             case["retrieved_doc_ids"]) for case in errors[:8]
        ], [42, 70, 70, 70, 81, 137])

    section("Explainability and faithfulness")
    p("Integrated Gradients approximates the logit path integral between mask and input embeddings. "
      "Token occlusion masks one token at a time. The faithfulness analysis compares the predicted logit drop "
      "after top-token deletion with equally sized seeded random deletion. Reference rationales are retained with "
      "the selected evidence so the three types of evidence can be inspected independently.")
    if result["scifact"]["attributions"]:
        grid(("Claim", "Model direction", "IG drop", "Occlusion drop", "Random mean", "Completeness residual"), [
            (item["claim_id"], item["prediction"], *(number(item["explanation"][key]) for key in
              ("ig_deletion_logit_drop", "occlusion_deletion_logit_drop", "random_mean_logit_drop",
               "completeness_residual"))) for item in result["scifact"]["attributions"]
        ], [52, 88, 60, 78, 77, 115])
    figure("attribution", "Figure 8. Largest absolute signed token attributions for one recorded instance.")

    section("Limitations and conclusion")
    p("The SciFact corpus is a fixed collection with sparse annotations and reused studies. Weak negatives can include "
      "unannotated relevant material, and oracle outcomes depend on the intervention definition. "
      "Chunking and truncation can remove qualifiers. Outcomes depend on one fitted seed and the underlying benchmark. "
      "Token deletion uses a potentially off-distribution baseline. Opposing model predictions warrant checking "
      "study populations, exposures, endpoints, designs, and uncertainty before interpreting a scientific conflict. "
      "This research prototype is unsuitable for clinical decision-making.")
    p(f"The run produced auditable predictions for {result['scifact']['verification']['agent']['n_claims']} SciFact "
      f"claims. Agent and single-pass macro F1 were {number(result['scifact']['verification']['agent']['claim_macro_f1'])} "
      f"and {number(result['scifact']['verification']['single']['claim_macro_f1'])}. The paired intervals and "
      "coverage and latency tables provide the basis for interpreting these comparisons.")
    p(f"Results SHA-256 {sha256(result_path)}")
    p(f"Experiment signature {result['signature']}")

    section("Bibliography")
    for line in local("docs", "REFERENCES.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("- "):
            p(line[2:])

    output = local("reports", "PaperSentry_Technical_Report.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)

    def page(canvas, doc):
        canvas.setTitle(TITLE)
        canvas.setAuthor("Mahmoud Maher")
        canvas.setStrokeColor(teal)
        canvas.line(21 * mm, 18 * mm, 189 * mm, 18 * mm)
        canvas.setFillColor(gray)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(21 * mm, 12 * mm, "PaperSentry  |  AASTMT")
        canvas.drawRightString(189 * mm, 12 * mm, str(doc.page))

    with NamedTemporaryFile(dir=output.parent, prefix=".papersentry-", suffix=".pdf", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        doc = AcademicReport(str(temporary), pagesize=A4, leftMargin=21 * mm, rightMargin=21 * mm,
                             topMargin=21 * mm, bottomMargin=23 * mm, title=TITLE, author="Mahmoud Maher")
        doc.multiBuild(story, onFirstPage=page, onLaterPages=page)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
