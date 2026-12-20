"""Narrative content of the Interactive Evidence Voyage.

Every number is written as a token {{metric.key}} or {{metric.key:fmt}} that build_voyage.py resolves from the metric
registry (each metric carries its source file, SHA-256 and JSON pointer). A token for an unknown key stops the build.
Formats: f4 (0.4804), f3, f2, pct1 (48.0%), pct2 (48.04%), int (29,493), raw.
Maths is written with the helpers below so it renders as on paper (stacked fractions, real sub/superscripts).
"""


def frac(n: str, d: str) -> str:
    return f'<span class="frac"><span class="fn">{n}</span><span class="fd">{d}</span></span>'


def sub(x: str) -> str:
    return f"<sub>{x}</sub>"


def sup(x: str) -> str:
    return f"<sup>{x}</sup>"


def big(sym: str, lo: str = "", hi: str = "") -> str:
    return (f'<span class="bigop"><span class="bo-hi">{hi}</span><span class="bo-sym">{sym}</span>'
            f'<span class="bo-lo">{lo}</span></span>')


def sqrt(x: str) -> str:
    return f'<span class="sqrt"><span class="sqrt-sign">√</span><span class="sqrt-body">{x}</span></span>'


def eq(body: str, label: str = "") -> str:
    tag = f'<span class="eq-label">{label}</span>' if label else ""
    return f'<div class="eq" role="math">{body}{tag}</div>'


# ------------------------------------------------------------------------------------------------- stations
# track: data | pubmed | retrieval | jrv | calib | agent | eval
STATIONS = [
    dict(id="motivation", track="data", title="Why check scientific claims automatically?",
         scene="thread", explorer="proj",
         narrative=(
             "<p>Claims about medicine travel faster than the papers behind them. PaperSentry asks a narrow, testable "
             "question: <em>given a scientific claim, which abstracts in a fixed corpus support it, which contradict "
             "it, and which sentences are the evidence?</em> If the evidence is missing, the system should say so "
             "(NOT ENOUGH INFO) instead of guessing.</p>"
             "<p>The project has two NLP tasks that are reported <strong>separately</strong> and never merged into one "
             "score: (1) <strong>PubMed 200k RCT</strong> sentence-role classification, where every sentence of a "
             "trial abstract is labelled BACKGROUND, OBJECTIVE, METHODS, RESULTS or CONCLUSIONS; and (2) "
             "<strong>SciFact</strong> claim verification with rationale sentences. A bounded, tool-using "
             "<strong>agent</strong> from the earlier STANDARD stage audits claims with follow-up and counter-"
             "evidence searches. The final SciFact model, <strong>FINAL_JRV</strong>, is a separate, frozen joint "
             "verifier.</p>"),
         keys=["pub.scibert_context.accuracy", "pub.scibert_context.macro_f1", "jrv.cv.mean_f1", "jrv.res.f1",
               "agent.agent.claim_macro_f1"],
         why=("Two tasks with different label sets, units (sentence vs claim–abstract pair) and metrics cannot be "
              "averaged meaningfully, so every number in this voyage names its task, unit and metric."),
         alt="An ink thread runs from a claim card through four stations: data, models, verification and evaluation."),
    dict(id="datasets", track="data", title="Two datasets, two questions", scene="datasets", explorer="data",
         narrative=(
             "<p><strong>PubMed 200k RCT</strong> (Dernoncourt &amp; Lee, 2017) contains about 200,000 abstracts of "
             "randomised controlled trials, already split into train, validation and test, with one role label per "
             "sentence. The STANDARD profile trained on a fixed sample of {{pub.data.train_selected:int}} of the "
             "{{pub.data.train_abstracts:int}} training abstracts (a compute budget choice, disclosed as a "
             "limitation) and evaluated on all {{pub.data.final_abstracts:int}} test abstracts "
             "({{pub.data.final_sentences:int}} sentences).</p>"
             "<p><strong>SciFact</strong> (Wadden et al., 2020) contains expert-written claims, a corpus of "
             "{{sf.data.corpus:int}} abstracts and gold rationale sentences. Official splits: "
             "{{sf.data.official_train:int}} train, {{sf.data.official_dev:int}} dev, {{sf.data.official_test:int}} "
             "test (test labels are not public). The STANDARD stage evaluated on the {{sf.data.official_dev:int}} "
             "dev claims. FINAL_JRV used the official training claims: {{sf.data.removed_cross:int}} were removed "
             "because they share abstracts with the STANDARD evaluation claims, {{sf.data.reserve:int}} were sealed "
             "as an internal reserve, and {{sf.data.pool:int}} remained for grouped cross-validation.</p>"
             "<p>Licences. SciFact has two licence statements: the upstream LICENSE.md (since 2023-09-28) gives "
             "the claims CC BY 4.0 and the corpus abstracts ODC-By 1.0, while the original 2020 release and the "
             "Hugging Face card give CC BY-NC 2.0. This non-commercial academic use is consistent with either. The "
             "few development claims and abstract sentences shown here come from SciFact (Wadden et al., 2020); "
             "the abstracts are part of S2ORC / Semantic Scholar (Lo et al., 2020, ODC-By 1.0). No licence was "
             "found for PubMed 200k RCT, so no PubMed text appears in this file. Raw data is not committed to git; "
             "see THIRD_PARTY_NOTICES.md.</p>"),
         keys=["pub.data.final_sentences", "sf.data.corpus", "sf.data.pool", "sf.data.reserve"],
         why=("Sealing a reserve before any FINAL_JRV training gives one honest, single-use test; the official "
              "test labels are not public, and the official dev claims were already used by the STANDARD stage."),
         alt="Two stacks of papers: a large PubMed stack with five coloured sentence roles and a SciFact stack with "
             "claim cards pointing to abstracts.", figures=["std_dataset"]),
    dict(id="eda", track="data", title="Loading, validation and label distributions", scene="bars", explorer="data",
         demo="eda",
         narrative=(
             "<p>Archives are hashed (SHA-256) before extraction, and every record is validated against a schema "
             "(fields, label sets, sentence indices inside the abstract). The bars below are counts read from the "
             "saved data audit. PubMed is dominated by METHODS and RESULTS sentences; BACKGROUND and OBJECTIVE are "
             "small and easily confused with each other, which is visible later in the confusion matrices.</p>"
             "<p>For SciFact, NOT ENOUGH INFO is a full third class: a claim can cite abstracts that do not settle "
             "it. Class imbalance is handled by clipped class weights during training, not by resampling the "
             "test data.</p>"),
         keys=["pub.data.final_sentences", "pub.data.val_sentences", "sf.data.official_dev"],
         why="Counting before modelling tells us which metric to trust: with imbalanced classes, accuracy alone "
             "hides failures on small classes, so macro-F1 is reported alongside it.",
         alt="Bar charts of sentence-role counts and claim-label counts."),
    dict(id="splits", track="data", title="Grouped splits, leakage control and the sealed reserve", scene="seal",
         explorer="split",
         narrative=(
             "<p>SciFact contains families of near-duplicate claims (paraphrases and negations of the same "
             "finding). If one family member is in training and another in testing, the score is inflated. "
             "PaperSentry therefore groups dependent claims ({{sf.data.groups:int}} Protocol A groups over the "
             "{{sf.data.pool:int}}-claim pool) and assigns whole groups to one of {{sf.data.folds:int}} outer folds. "
             "The phase-3 audit re-checked this from the ID files: every group sits in exactly one fold, the pool "
             "and the reserve share no claim, and no STANDARD evaluation claim is in the reserve.</p>"
             "<p>The {{sf.data.reserve:int}}-claim reserve was sealed before FINAL_JRV existed. It was opened "
             "<strong>once</strong>, after the system was frozen (commit 67ab1da) and the hash of its predictions "
             "was committed (fc7f17d). For PubMed, the three processed splits share no abstract (PMID overlap 0).</p>"
             "<p>Retrieval negatives are mined from the same frozen retriever used at inference; abstracts linked "
             "to any claim of the same group are never used as negatives, and near-duplicates (Jaccard ≥ 0.60 or "
             "identical title) are excluded.</p>"),
         keys=["sf.data.groups", "sf.data.folds", "sf.data.reserve"],
         math=eq(f"J(A, B) = {frac('|A ∩ B|', '|A ∪ B|')} ≥ 0.60 ⇒ near-duplicate", "(1)"),
         why="Grouped, nested cross-validation estimates generalisation to new claim families; a sealed single-use "
             "reserve protects against tuning on the test set.",
         alt="Claim families as clusters, each placed whole into one fold; a sealed envelope holds the reserve."),
    dict(id="tokens", track="jrv", title="WordPiece tokens, masks and whole-sentence windows", scene="tokens",
         explorer="windows", demo="tokenizer",
         narrative=(
             "<p>SciBERT uses a WordPiece vocabulary of {{model.vocab:int}} pieces built from scientific text. "
             "Rare words split into pieces; continuation pieces start with <code>##</code>. The input is "
             "<code>[CLS] claim [SEP] title [SEP] s₁ [SEP] s₂ [SEP] …</code>: every sentence ends with its own "
             "[SEP], whose hidden state later scores that sentence as a rationale. Padding positions get attention "
             "mask 0 so they are ignored.</p>"
             "<p>Abstracts can exceed the {{model.max_len:int}}-token limit. Plain truncation would silently drop "
             "late sentences, which may be the evidence. FINAL_JRV instead splits an abstract into whole-sentence "
             "windows that each repeat the claim (≤ {{cfg.claim_max:int}} tokens) and title "
             "(≤ {{cfg.title_max:int}} tokens). Over all {{win.evidence_abstracts:int}} evidence abstracts of the "
             "development pool, {{win.covered:int}} gold rationale sentences fall inside a window and "
             "{{win.lost:int}} are lost ({{win.multi:int}} abstracts need more than one window).</p>"),
         keys=["model.vocab", "model.max_len", "win.covered", "win.lost", "win.multi"],
         why="Sentence-aligned windows keep each rationale sentence whole and give every sentence exactly one "
             "[SEP] position, which makes the rationale head simple and the decision traceable to sentences.",
         alt="A claim and abstract broken into WordPiece tiles, then grouped into windows of whole sentences.",
         snippets=["encode", "windows"]),
    dict(id="tfidf", track="pubmed", title="TF-IDF features and a linear classifier", scene="tfidf",
         explorer="pm_tfidf", demo="tfidf",
         narrative=(
             "<p>The classical baseline represents each sentence by TF-IDF weights of word unigrams and bigrams "
             "(minimum document frequency 2, at most 80,000 features, sublinear term frequency) and fits a "
             "multinomial logistic regression (scikit-learn defaults: smoothed IDF and L2-normalised rows). It has {{pub.tfidf.parameters:int}} parameters and reaches accuracy "
             "{{pub.tfidf.accuracy:pct2}} and macro-F1 {{pub.tfidf.macro_f1:pct2}} on the PubMed test set.</p>"
             "<p>It sees each sentence in isolation: “we randomly assigned 120 patients” is easy (METHODS), but "
             "“this was well tolerated” could be RESULTS or CONCLUSIONS depending on where it sits.</p>"),
         math=(eq(f"w(t, d) = (1 + ln tf{sub('t,d')}) · ( ln {frac('1 + N', '1 + df' + sub('t'))} + 1 ),  "
                  f"x{sub('d')} = {frac('w(·, d)', '‖w(·, d)‖' + sub('2'))}", "(2)")
               + eq(f"cos(u, v) = {frac('u · v', '‖u‖ ‖v‖')}", "(3)")),
         keys=["pub.tfidf.accuracy", "pub.tfidf.macro_f1", "pub.tfidf.parameters"],
         why="A transparent, fast baseline shows how much of the task is lexical; every neural model must beat it "
             "to justify its cost.",
         alt="Sentences turned into sparse weight vectors and compared by angle.", snippets=["tfidf"]),
    dict(id="bilstm", track="pubmed", title="BiLSTM with sentence context", scene="bilstm", explorer="pm_bilstm",
         demo="seqvsattn",
         narrative=(
             "<p>The BiLSTM reads words left-to-right and right-to-left (embedding 96, hidden 64 per direction) and "
             "encodes the target sentence <em>and</em> its previous and next sentences with shared weights, plus the "
             "relative position of the sentence in the abstract. Context lifts macro-F1 from "
             "{{pub.bilstm_target.macro_f1:pct2}} (target sentence only) to {{pub.bilstm_context.macro_f1:pct2}}; "
             "the paired bootstrap difference is {{pub.delta.bilstm_ctx.point:f4}} (95% CI "
             "{{pub.delta.bilstm_ctx.lo:f4}} to {{pub.delta.bilstm_ctx.hi:f4}}).</p>"),
         math=eq(f"h{sub('t')} = [ LSTM{sup('→')}(x{sub('1..t')}) ; LSTM{sup('←')}(x{sub('t..n')}) ]", "(4)"),
         keys=["pub.bilstm_context.macro_f1", "pub.bilstm_target.macro_f1", "pub.bilstm_context.parameters"],
         why="The role of a sentence depends on its neighbours; testing the same architecture with and without "
             "context isolates the value of context with a paired comparison.",
         alt="Three sentences read by forward and backward arrows, joined into one vector.", snippets=["bilstm"]),
    dict(id="scibert", track="pubmed", title="SciBERT: embeddings, self-attention, fine-tuning", scene="attention",
         explorer="enc", demo="attention",
         narrative=(
             "<p>SciBERT is BERT-base pretrained on scientific papers: {{model.layers:int}} Transformer layers, "
             "hidden size {{model.hidden:int}}, {{model.heads:int}} attention heads of size {{model.head_dim:int}}, "
             "{{model.params_total:int}} parameters in the FINAL_JRV model. Each token is a learned embedding; each "
             "layer lets every token attend to every other token, so context is available in one step rather than "
             "being passed along a chain as in an LSTM.</p>"
             "<p>For PubMed, SciBERT-Context receives the target sentence and, as a second segment, "
             "“previous [SEP] next” (with [EMPTY] at abstract boundaries). It is fine-tuned end-to-end.</p>"),
         math=(eq(f"Attention(Q, K, V) = softmax({frac('Q K' + sup('⊤'), sqrt('d' + sub('k')))}) V", "(5)")
               + eq(f"head{sub('i')} = Attention(X W{sub('i')}{sup('Q')}, X W{sub('i')}{sup('K')}, "
                    f"X W{sub('i')}{sup('V')}),  MultiHead = [head{sub('1')}; …; head{sub('h')}] W{sup('O')}", "(6)")),
         keys=["model.layers", "model.hidden", "model.heads", "model.params_total"],
         why="Pretraining on scientific text gives a vocabulary and representations that fit biomedical language; "
             "fine-tuning adapts them with little labelled data.",
         alt="A grid of tokens with arcs of different thickness showing attention weights.", snippets=["forward"]),
    dict(id="pubmed_results", track="pubmed", title="PubMed sentence classification results", scene="board",
         explorer="pm_out", demo="pubmed_board",
         narrative=(
             "<p>On {{pub.scibert_context.n:int}} PubMed test sentences, <strong>SciBERT-Context</strong> reaches "
             "accuracy {{pub.scibert_context.accuracy:pct2}} and macro-F1 {{pub.scibert_context.macro_f1:pct2}}. "
             "Context helps SciBERT too: macro-F1 difference {{pub.delta.scibert_ctx.point:f4}} (95% CI "
             "{{pub.delta.scibert_ctx.lo:f4}} to {{pub.delta.scibert_ctx.hi:f4}}) against the same model without "
             "context. Against TF-IDF the difference is {{pub.delta.vs_tfidf.point:f4}} (CI "
             "{{pub.delta.vs_tfidf.lo:f4}} to {{pub.delta.vs_tfidf.hi:f4}}), and against the BiLSTM with context "
             "{{pub.delta.vs_bilstm.point:f4}} (CI {{pub.delta.vs_bilstm.lo:f4}} to "
             "{{pub.delta.vs_bilstm.hi:f4}}). Bootstrap units are whole abstracts.</p>"
             "<p>The largest remaining error is BACKGROUND vs OBJECTIVE: both describe motivation, and authors "
             "use them inconsistently.</p>"
             "<p class='task-note'>These are <strong>PubMed sentence-classification</strong> results. They are not "
             "SciFact claim-verification results.</p>"
             "<p class='task-note'><strong>Training data:</strong> the PubMed models were trained on a fixed "
             "2,500-abstract subset of the training split (1.3% of its 190,654 training abstracts; "
             "configs/profiles.json, applied in src/papersentry/data/prepare.py) and evaluated on the full test "
             "split of {{pub.scibert_context.n:int}} sentences, so they are not directly comparable with results "
             "trained on the full split.</p>"),
         keys=["pub.scibert_context.accuracy", "pub.scibert_context.macro_f1", "pub.scibert_context.n"],
         why="Paired bootstrap over abstracts compares models on the same sentences and respects the dependence "
             "between sentences of one abstract.",
         alt="A results board with five PubMed models and a confusion matrix.",
         figures=["std_pubmed_confusion", "std_training"]),
    dict(id="retrieval", track="retrieval", title="BM25 and dense retrieval", scene="retrieval", explorer="ret_bm25",
         demo="bm25",
         narrative=(
             "<p>Before verifying, the system must find candidate abstracts among {{sf.data.corpus:int}}. "
             "<strong>BM25</strong> scores word overlap, rewarding rare terms and normalising for abstract length "
             "(k₁ = {{bm25.k1:raw}}, b = {{bm25.b:raw}}). <strong>Dense retrieval</strong> embeds claim and abstract "
             "with an off-the-shelf MiniLM sentence encoder (mean pooling, L2-normalised) and ranks by cosine "
             "similarity, which catches paraphrases that share few words.</p>"
             "<p>On the STANDARD evaluation queries (n = {{ret.std.n:int}}), Recall@5 is {{ret.std.bm25.r5:pct1}} "
             "for BM25 and {{ret.std.dense.r5:pct1}} for dense retrieval.</p>"),
         math=eq(f"BM25(q, d) = {big('Σ', 't ∈ q')} IDF(t) · "
                 f"{frac('f(t, d) · (k' + sub('1') + ' + 1)', 'f(t, d) + k' + sub('1') + ' · (1 − b + b · ' + frac('|d|', 'avgdl') + ')')}",
                 "(7)") + eq(f"IDF(t) = ln(1 + {frac('N − n(t) + 0.5', 'n(t) + 0.5')})", "(8)"),
         keys=["bm25.k1", "bm25.b", "ret.std.bm25.r5", "ret.std.dense.r5"],
         why="Lexical and dense retrievers fail on different claims; combining them is cheap and more robust than "
             "either alone. The retriever was not trained on evaluation claims (MiniLM is used off the shelf).",
         alt="A claim sends two search beams into a library: one matching words, one matching meaning.",
         snippets=["bm25"], figures=["std_retrieval"]),
    dict(id="rrf", track="retrieval", title="Reciprocal Rank Fusion and Recall@k", scene="rrf", explorer="ret_rrf",
         demo="rrf",
         narrative=(
             "<p>RRF merges ranked lists without calibrating their scores: each list contributes "
             "1 / (k + rank), with k = {{rrf.k:raw}}. Documents ranked well by both retrievers rise to the top. "
             "The hybrid list reaches Recall@5 {{ret.std.hybrid.r5:pct1}} on STANDARD queries. Inside FINAL_JRV's "
             "cross-validation, the gold abstract is in the top 1 / 3 / 5 for {{ret.cv.r1:pct1}} / "
             "{{ret.cv.r3:pct1}} / {{ret.cv.r5:pct1}} of gold evidence (pooled outer folds).</p>"
             "<p>Recall@k bounds everything downstream: a gold abstract that is not retrieved cannot be "
             "verified.</p>"),
         math=eq(f"RRF(d) = {big('Σ', 'r ∈ R')} {frac('1', 'k + rank' + sub('r') + '(d)')}", "(9)")
              + eq(f"Recall@k = {frac('|gold ∩ top-k|', '|gold|')}", "(10)"),
         keys=["rrf.k", "ret.std.hybrid.r5", "ret.cv.r1", "ret.cv.r3", "ret.cv.r5"],
         why="RRF needs no score calibration and no training, so it cannot leak evaluation labels into retrieval.",
         alt="Two ranked lists woven into one fused list.", snippets=["rrf"], figures=["fj_recall"]),
    dict(id="negatives", track="retrieval", title="Retrieval-aware negatives and class imbalance", scene="negatives",
         explorer="neg",
         narrative=(
             "<p>At inference, FINAL_JRV must say NOT ENOUGH INFO for most retrieved abstracts. So it is trained on "
             "the same kind of negatives: abstracts from the top-{{cfg.neg_depth:int}} of the frozen hybrid "
             "retriever that are not gold evidence. The selected candidate C1 samples {{cfg.c1_neg:int}} mined "
             "negatives per claim and epoch (C2 used {{cfg.c2_neg:int}}).</p>"
             "<p><strong>Label-noise caveat.</strong> A mined abstract is <em>unjudged</em>: SciFact annotators did "
             "not read it, so it could occasionally contain real evidence. Mined negatives therefore get label "
             "smoothing {{cfg.smoothing:raw}} and a reduced rationale-loss weight {{cfg.rat_weight:raw}}; abstracts "
             "linked to any claim in the same group are never mined. Class weights are clipped to "
             "[{{cfg.cw_lo:raw}}, {{cfg.cw_hi:raw}}] and the rationale positive weight to "
             "[{{cfg.pw_lo:raw}}, {{cfg.pw_hi:raw}}].</p>"),
         math=eq(f"y{sub('smooth')} = (1 − ε) · onehot(y) + {frac('ε', '3')},  ε = "
                 "{{cfg.smoothing:raw}} for mined NEI", "(11)"),
         keys=["cfg.neg_depth", "cfg.c1_neg", "cfg.smoothing"],
         why="Training on the negatives the model will actually meet raised NEI detection on irrelevant abstracts; "
             "smoothing limits the damage of the few mislabelled mined negatives.",
         alt="Retrieved abstracts sorted into gold evidence and mined negatives with a caution label.",
         snippets=["mined"]),
    dict(id="jrv", track="jrv", title="FINAL_JRV: one encoder, two heads", scene="jrv", explorer="jrv_model",
         demo="journey",
         narrative=(
             "<p>FINAL_JRV (Joint Retrieval-aligned Verifier) feeds each window through one SciBERT encoder. A "
             "<strong>label head</strong> on the [CLS] state predicts NEI / SUPPORT / CONTRADICT for the window; a "
             "<strong>rationale head</strong> on every sentence's closing [SEP] state predicts whether that "
             "sentence is evidence. The heads add {{model.params_label:int}} and {{model.params_rat:int}} "
             "parameters to the {{model.params_enc:int}}-parameter encoder.</p>"
             "<p><code>aggregate_abstract</code> turns windows into one abstract decision: a window passes if its "
             "top class is not NEI, its directional probability reaches τ<sub>label</sub> and some sentence reaches "
             "τ<sub>rat</sub>. The passing window with the highest directional probability decides; no passing "
             "window means NEI. Rationales are the top 3 sentences above τ<sub>rat</sub> from passing windows with "
             "the winning label. The claim journeys below replay saved cross-validation outputs.</p>"),
         math=(eq(f"p = softmax({frac('W' + sub('label') + ' h' + sub('[CLS]') + ' + b', 'T')}),  "
                  f"P{sub('rat')}(s) = σ(w{sub('rat')}{sup('⊤')} h{sub('[SEP]' + sub('s'))} + c)", "(12)")
               + eq(f"pass(w) ⇔ argmax p ≠ NEI ∧ max(p{sub('SUP')}, p{sub('CON')}) ≥ τ{sub('label')} "
                    f"∧ max{sub('s')} P{sub('rat')}(s) ≥ τ{sub('rat')}", "(13)")),
         keys=["model.params_enc", "dec.k", "dec.tau_label", "dec.tau_rat", "dec.T"],
         why="One model for label and rationale shares evidence between the two tasks and removes the mismatch "
             "between a separately trained ranker and verifier; windows let it read whole abstracts.",
         alt="A window enters a stack of 12 layers; one arrow leaves from [CLS] to three label bars, others leave "
             "from each [SEP] to sentence highlight bars.", snippets=["forward", "aggregate"]),
    dict(id="training", track="jrv", title="Loss, optimisation and early stopping", scene="curves",
         explorer="loss", demo="curves",
         narrative=(
             "<p>The loss is a class-weighted, smoothed cross-entropy for the label plus λ times a masked binary "
             "cross-entropy over sentence [SEP] states (λ = {{cfg.c1_lambda:raw}} for C1). AdamW uses learning "
             "rate {{cfg.lr_enc:sci}} for the encoder and {{cfg.lr_heads:sci}} for the heads, weight decay "
             "{{cfg.wd:raw}}, {{cfg.warmup:pct0}} warm-up, a schedule floor of {{cfg.lr_floor:raw}}, dropout "
             "{{cfg.dropout:raw}} and gradient clipping at {{cfg.clip:raw}}. The configured micro-batch was "
             "{{cfg.mb:int}}×{{cfg.acc:int}}; a recorded memory probe allowed {{run.mb:int}}×{{run.acc:int}} (the "
             "same effective batch of 16) in bf16.</p>"
             "<p>Training checks inner-validation end-to-end F1 every epoch and stops after {{cfg.patience:int}} "
             "epochs without an improvement of at least {{cfg.min_delta:raw}}; the best checkpoint is restored. CV "
             "best epochs were {{fa.cv_best_epochs:raw}}, so the final retrain on the whole pool (Plan A) ran a "
             "fixed {{fa.fixed_epochs:int}} epochs, with no validation set left to stop on.</p>"),
         math=eq(f"L = {frac(big('Σ', 'i') + ' w' + sub('y' + sub('i')) + ' CE(p' + sub('i') + ', y' + sub('i') + sup('smooth') + ')', big('Σ', 'i') + ' w' + sub('y' + sub('i')))}"
                 f" + λ · {frac(big('Σ', 'i') + ' ρ' + sub('i') + ' BCE' + sub('pos_w') + '(rationale' + sub('i') + ')', big('Σ', 'i') + ' ρ' + sub('i'))}",
                 "(14)"),
         keys=["cfg.c1_lambda", "cfg.lr_enc", "cfg.patience", "fa.fixed_epochs"],
         why="Early stopping on the same end-to-end metric used for the decision avoids optimising a proxy; using "
             "the median CV best epoch for the final retrain is a pre-registered, data-free choice.",
         alt="Learning curves: training loss falling and validation F1 rising then flattening, with the restored "
             "best epoch marked.", snippets=["loss"], figures=["fj_learning"]),
    dict(id="calibration", track="calib", title="Calibration, thresholds and abstention", scene="reliability",
         explorer="calib", demo="threshold",
         narrative=(
             "<p>Temperature scaling divides logits by one scalar T fitted by minimising negative log-likelihood; "
             "it changes confidence, not the ranking of classes. Then k (abstracts per claim), τ<sub>label</sub> "
             "and τ<sub>rat</sub> are chosen by grid search on <em>inner</em> validation only. The frozen Plan A "
             "decision is k = {{dec.k:int}}, τ<sub>label</sub> = {{dec.tau_label:raw}}, τ<sub>rat</sub> = "
             "{{dec.tau_rat:raw}}, T = {{dec.T:f4}}.</p>"
             "<p>For the comparator E1_CAL (the earlier E1 models with the same calibration and abstention), the "
             "fitted temperature reached the upper limit of its search range, T = {{e1cal.T_fold0:raw}}, in every "
             "fold: its logits were extremely over-confident, and the calibrated model behaves almost like a pure "
             "thresholding rule. This is recorded in the E1_CAL validity file.</p>"
             "<p>The slider re-applies the decision rule to saved outer-fold window scores. It is an "
             "<strong>exploration on development predictions</strong>; the frozen thresholds were chosen on inner "
             "validation only.</p>"),
         math=eq(f"T* = argmin{sub('T')} − {big('Σ', 'i')} log softmax({frac('z' + sub('i'), 'T')}){sub('y' + sub('i'))}",
                 "(15)") + eq(f"ECE = {big('Σ', 'b=1', 'B')} {frac('|B' + sub('b') + '|', 'n')} "
                              f"| acc(B{sub('b')}) − conf(B{sub('b')}) |", "(16)"),
         keys=["dec.T", "dec.tau_label", "dec.tau_rat", "e1cal.T_fold0"],
         why="Abstaining when unsure turns many false positives into NEI. On SciFact this matters more than the "
             "architecture: E1_CAL shows how much calibration alone buys.",
         alt="A reliability diagram with bars close to the diagonal after temperature scaling.",
         snippets=["temperature"], figures=["fj_reliability", "fj_threshold", "std_calibration"]),
    dict(id="output", track="jrv", title="The verdict: SUPPORT, CONTRADICT or NOT ENOUGH INFO", scene="verdict",
         explorer="out", demo="journey2",
         narrative=(
             "<p>For each claim the system returns, per retrieved abstract, a label with a calibrated confidence and "
             "up to three rationale sentences. Confusion over retrieved pairs (outer folds pooled) shows the "
             "pattern: NEI detection on non-evidence abstracts is {{cv.nei_jrv:pct1}} for FINAL_JRV versus "
             "{{cv.nei_e1cal:pct1}} for E1_CAL; CONTRADICT is the hardest class, often predicted as NEI or "
             "SUPPORT.</p>"),
         keys=["cv.nei_jrv", "cv.nei_e1cal"],
         why="Returning rationale sentences lets a reader check the verdict in seconds; returning NEI instead of "
             "a guess is the safe failure mode for a fact-checking aid.",
         alt="Three verdict cards with glyphs: check for SUPPORT, cross for CONTRADICT, dash for NEI.",
         figures=["fj_conf_cv", "fj_nei"]),
    dict(id="agent", track="agent", title="The STANDARD agent: decide, search again, look for counter-evidence",
         scene="agent", explorer="agent", demo="trace",
         narrative=(
             "<p>The agent is part of the <strong>earlier STANDARD stage</strong> and uses the STANDARD models "
             "(hybrid retrieval, a SciBERT reranker and a SciBERT verifier); it was not run with FINAL_JRV. After "
             "each retrieve → rerank → select evidence → verify round it decides by itself whether to stop or plan a "
             "follow-up. After a SUPPORT signal it searches for null or contrary findings; after CONTRADICT it "
             "searches for supporting or replication evidence; otherwise it re-queries with keywords or an "
             "alternate retrieval policy. It is bounded: {{agent.budget.initial:int}} documents first, at most "
             "{{agent.budget.max_docs:int}} documents and {{agent.budget.max_rounds:int}} rounds. It abstains (NEI) "
             "unless a verifier confidence reaches {{agent.threshold:raw}}, and stops early on conflicting "
             "signals.</p>"
             "<p>Saved evaluation on {{agent.n:int}} SciFact dev claims: claim macro-F1 "
             "{{agent.agent.claim_macro_f1:pct2}} for the agent, {{agent.single_budget_matched.claim_macro_f1:pct2}} "
             "for a budget-matched single pass (12 abstracts, no follow-ups) and {{agent.single.claim_macro_f1:pct2}} "
             "for the plain single pass. Paired differences: agent − budget-matched "
             "{{agent.d.bm.point:f4}} (95% CI {{agent.d.bm.lo:f4}} to {{agent.d.bm.hi:f4}}); agent − single "
             "{{agent.d.single.point:f4}} (CI {{agent.d.single.lo:f4}} to {{agent.d.single.hi:f4}}). "
             "<strong>Both intervals include zero: no statistically significant improvement from the agent was "
             "shown.</strong> Stop reasons: {{agent.stop.budget:int}} document budget, "
             "{{agent.stop.conflict:int}} conflicting signals; it answered {{agent.answered:int}} claims and "
             "abstained on {{agent.abstained:int}}.</p>"),
         math=eq(f"stop ⇔ docs ≥ {{{{agent.budget.max_docs:int}}}} ∨ round = {{{{agent.budget.max_rounds:int}}}} "
                 f"∨ (SUPPORT ∧ CONTRADICT signals ≥ threshold)", "(17)"),
         keys=["agent.agent.claim_macro_f1", "agent.single_budget_matched.claim_macro_f1",
               "agent.single.claim_macro_f1", "agent.d.bm.point"],
         why="A budget-matched baseline is the fair comparison: it reads as many abstracts as the agent without "
             "planning, so any gain must come from the decisions, not from reading more.",
         alt="A loop between a controller and four tools, with a budget gauge filling up and exits labelled stop "
             "and abstain.", snippets=["counter_query", "decision", "budget"]),
    dict(id="ig", track="eval", title="Integrated Gradients and rationale highlighting", scene="ig", explorer="ig",
         demo="ig",
         narrative=(
             "<p>Integrated Gradients attributes a prediction to input tokens by integrating gradients along a "
             "straight path from a baseline (here: non-special tokens masked) to the real input. The saved "
             "STANDARD attributions use {{ig.steps:int}} integration steps. A useful sanity check is "
             "completeness: attributions should sum to f(x) − f(baseline). The saved examples report the "
             "completeness residual; a large residual means the integral has <strong>not converged</strong> with "
             "this many steps, so token scores are indicative only. The V2 code added adaptive quadrature for this "
             "reason. A deletion test compares removing the top-attributed tokens with removing random tokens.</p>"
             "<p>These attributions come from the STANDARD verifier, not from FINAL_JRV.</p>"),
         math=eq(f"IG{sub('i')}(x) = (x{sub('i')} − x′{sub('i')}) · "
                 f"{big('∫', 'α=0', '1')} {frac('∂ f(x′ + α (x − x′))', '∂ x' + sub('i'))} dα", "(18)")
              + eq(f"{big('Σ', 'i')} IG{sub('i')}(x) = f(x) − f(x′)  (completeness)", "(19)"),
         keys=["ig.steps"],
         why="Attributions help a reader see which words drove a decision, but only if the method is checked; "
             "reporting the residual and a random-deletion control keeps the explanation honest.",
         alt="Claim and evidence text with token backgrounds shaded by attribution strength.",
         snippets=["ig"], figures=["std_attribution"]),
    dict(id="evaluation", track="eval", title="Evaluation: CV, the reserve and what replicated", scene="board",
         explorer="eval", demo="results",
         narrative=(
             "<p>SciFact metrics follow the official definitions: <em>abstract label-only</em> counts a predicted "
             "abstract as correct if it is gold evidence with the right label; <em>label + rationale</em> also "
             "needs the first three predicted sentences to contain a whole gold rationale; precision divides by "
             "predicted non-NEI abstracts and recall by gold evidence abstracts.</p>"
             "<p><strong>Cross-validation</strong> (development evidence; used for selection, so optimistic): mean "
             "outer F1 {{jrv.cv.mean_f1:f4}} for FINAL_JRV, {{e1cal.cv.mean_f1:f4}} for E1_CAL and "
             "{{e1.cv.mean_f1:f4}} for E1. Paired ΔF1 FINAL_JRV − E1_CAL {{cv.d_e1cal.point:f4}} (95% CI "
             "{{cv.d_e1cal.lo:f4}} to {{cv.d_e1cal.hi:f4}}); both pre-registered gates passed.</p>"
             "<p><strong>Sealed reserve</strong> ({{res.claims:int}} claims, opened once): FINAL_JRV precision "
             "{{jrv.res.precision:f4}}, recall {{jrv.res.recall:f4}}, F1 {{jrv.res.f1:f4}} (95% CI "
             "{{jrv.res.ci_lo:f4}} to {{jrv.res.ci_hi:f4}}); E1_CAL {{e1cal.res.f1:f4}}; E1 {{e1.res.f1:f4}}. "
             "Paired ΔF1 FINAL_JRV − E1_CAL {{res.d_e1cal.point:f4}} (CI {{res.d_e1cal.lo:f4}} to "
             "{{res.d_e1cal.hi:f4}}). <strong>FINAL_JRV's cross-validation advantage over E1_CAL did not replicate "
             "on the reserve.</strong> Against E1 as frozen, ΔF1 is {{res.d_e1.point:f4}} (CI {{res.d_e1.lo:f4}} to "
             "{{res.d_e1.hi:f4}}), excluding zero; because E1_CAL gains as much, the gain is credited to calibrated "
             "abstention, not to the joint architecture.</p>"),
         math=eq(f"P = {frac('correct', 'predicted non-NEI')},  R = {frac('correct', 'gold evidence')},  "
                 f"F1 = {frac('2 P R', 'P + R')}", "(20)"),
         keys=["jrv.cv.mean_f1", "jrv.res.f1", "e1cal.res.f1", "res.d_e1cal.point"],
         why="Group-bootstrap confidence intervals resample whole claim groups ({{cfg.boot:int}} resamples), so "
             "dependent claims do not shrink the intervals artificially.",
         alt="A results board with CV and reserve panels side by side and confidence-interval whiskers.",
         figures=["fj_prf", "fj_conf_reserve", "fj_per_class", "fj_screening", "std_scifact_confusion"]),
    dict(id="findings", track="eval", title="Findings, limitations and reproducibility", scene="thread_end",
         explorer="proj",
         narrative=(
             "<ul><li><strong>PubMed:</strong> sentence context helps both BiLSTM and SciBERT (paired CIs exclude "
             "zero); SciBERT-Context is best ({{pub.scibert_context.macro_f1:pct2}} macro-F1).</li>"
             "<li><strong>SciFact:</strong> FINAL_JRV passed its CV gates but did not beat E1_CAL on the reserve; "
             "calibration and abstention explain most of the gain over E1. Its rationale selection is weaker than "
             "E1's dedicated ranker.</li>"
             "<li><strong>Agent:</strong> a real, bounded, tool-using loop with saved traces; no significant "
             "improvement over the budget-matched single pass.</li></ul>"
             "<p><strong>Limitations:</strong> one seed; PubMed trained on a {{pub.data.train_selected:int}}-"
             "abstract sample; the reserve has only {{res.claims:int}} claims, so intervals are wide; mined "
             "negatives are unjudged; the official SciFact scorer was not available offline (the scorer was "
             "re-implemented and cross-checked); IG did not converge on the saved examples; the agent was "
             "evaluated only with STANDARD models.</p>"
             "<p><strong>Reproducibility:</strong> frozen manifest with SHA-256 of weights, config and sources; "
             "independent verification {{iv.match:int}} / {{iv.checks:int}} checks matched; phase-3 "
             "recomputation {{p3.ok:int}} / {{p3.checks:int}} checks matched.</p>"),
         keys=["iv.match", "p3.ok"],
         why="Stating what did not work is part of the result; the reserve exists exactly to catch an advantage "
             "that does not replicate.",
         alt="The ink thread ends at a closed notebook with a checklist."),
]

# ------------------------------------------------------------------------------------------------- explorer
# x, y in map units (map is 2400 x 1400). level 1 = stage, 2 = component, 3 = function.
NODES = [
    # PubMed track (top band)
    dict(id="pm_in", label="PubMed abstract", track="pubmed", level=1, x=80, y=150, w=200, h=70, stage="pubmed",
         phases=["train", "evaluate", "use"], role="An RCT abstract with sentence order preserved.",
         io=["in: abstract text", "out: ordered sentences (n ≈ 12)"], station="datasets"),
    dict(id="pm_seg", label="Sentence segmentation", track="pubmed", level=1, x=340, y=150, w=220, h=70,
         stage="data", phases=["train", "evaluate", "use"], role="Sentences are given by the dataset; each gets its "
         "previous and next sentence and a relative position.", io=["out: (prev, target, next, position)"],
         station="eda"),
    dict(id="pm_tfidf", label="TF-IDF + logistic regression", track="pubmed", level=1, x=640, y=60, w=280, h=70,
         stage="pubmed", phases=["train", "evaluate"], role="Sparse unigram+bigram features, linear classifier.",
         io=["in: sentence", "out: 5 role probabilities"], snippet="tfidf", station="tfidf",
         metrics=["pub.tfidf.accuracy", "pub.tfidf.macro_f1"]),
    dict(id="pm_bilstm", label="BiLSTM with context", track="pubmed", level=1, x=640, y=160, w=280, h=70,
         stage="pubmed", phases=["train", "evaluate"], role="Shared BiLSTM over target, previous and next "
         "sentence plus position.", io=["in: 3 × word ids", "out: logits [5]"], snippet="bilstm", station="bilstm",
         metrics=["pub.bilstm_context.accuracy", "pub.bilstm_context.macro_f1"]),
    dict(id="pm_scibert", label="SciBERT-Context", track="pubmed", level=1, x=640, y=260, w=280, h=70,
         stage="pubmed", phases=["train", "evaluate", "use"], role="SciBERT on (target, “prev [SEP] next”).",
         io=["in: input_ids [B, L ≤ 192]", "out: logits [B, 5]"], station="scibert",
         metrics=["pub.scibert_context.accuracy", "pub.scibert_context.macro_f1"]),
    dict(id="pm_out", label="5 sentence roles", track="pubmed", level=1, x=1000, y=160, w=220, h=70,
         stage="eval", phases=["evaluate", "use"], role="BACKGROUND · OBJECTIVE · METHODS · RESULTS · CONCLUSIONS",
         io=["out: role + calibrated probability"], station="pubmed_results",
         metrics=["pub.scibert_context.accuracy", "pub.scibert_context.macro_f1"]),
    # SciFact track (middle band)
    dict(id="claim", label="Claim", track="scifact", level=1, x=80, y=560, w=160, h=70, stage="data",
         phases=["train", "calibrate", "evaluate", "use"], role="A short scientific statement.",
         io=["out: claim text (≤ 64 tokens used)"], station="datasets"),
    dict(id="ret_bm25", label="BM25", track="scifact", level=1, x=300, y=500, w=150, h=60, stage="retrieval",
         phases=["train", "calibrate", "evaluate", "use"], role="Lexical ranking over the corpus.",
         io=["in: claim", "out: ranked doc ids"], snippet="bm25", station="retrieval",
         metrics=["bm25.k1", "bm25.b"]),
    dict(id="ret_dense", label="MiniLM dense", track="scifact", level=1, x=300, y=620, w=150, h=60,
         stage="retrieval", phases=["train", "calibrate", "evaluate", "use"],
         role="Off-the-shelf sentence embeddings, cosine search.", io=["in: claim", "out: ranked doc ids"],
         station="retrieval"),
    dict(id="ret_rrf", label="RRF fusion", track="scifact", level=1, x=510, y=560, w=150, h=70, stage="retrieval",
         phases=["train", "calibrate", "evaluate", "use"], role="1 / (60 + rank) summed over both lists.",
         io=["out: top-20 pool → top-k abstracts"], snippet="rrf", station="rrf", metrics=["rrf.k", "ret.cv.r3"]),
    dict(id="windows", label="Sentence windows", track="scifact", level=1, x=720, y=560, w=180, h=70, stage="jrv",
         phases=["train", "calibrate", "evaluate", "use"], role="Whole-sentence windows ≤ 512 tokens repeating "
         "claim and title.", io=["out: input_ids [W, L ≤ 512], sep_index [W, n_sent]"], snippet="encode",
         station="tokens", metrics=["win.lost", "win.multi"]),
    dict(id="jrv_model", label="FINAL_JRV verifier", track="scifact", level=1, x=960, y=520, w=420, h=150,
         stage="jrv", phases=["train", "calibrate", "evaluate", "use"], role="Joint SciBERT verifier.",
         io=["in: [W, L, ] ids", "out: label logits [W, 3], rationale logits [W, n_sent]"], snippet="forward",
         station="jrv", metrics=["model.params_total"]),
    dict(id="enc", label="SciBERT encoder (12 layers)", track="scifact", level=2, parent="jrv_model", x=975,
         y=545, w=190, h=100, stage="jrv", phases=["train", "calibrate", "evaluate", "use"],
         role="12 Transformer layers, hidden 768, 12 heads.", io=["out: hidden states [W, L, 768]"],
         station="scibert", metrics=["model.layers", "model.heads", "model.hidden"]),
    dict(id="head_label", label="[CLS] label head", track="scifact", level=2, parent="jrv_model", x=1185, y=540,
         w=180, h=50, stage="jrv", phases=["train", "calibrate", "evaluate", "use"],
         role="Linear 768 → 3 on the [CLS] state.", io=["out: label logits [W, 3]"], station="jrv",
         metrics=["model.params_label"]),
    dict(id="head_rat", label="[SEP] rationale head", track="scifact", level=2, parent="jrv_model", x=1185, y=600,
         w=180, h=50, stage="rationale", phases=["train", "calibrate", "evaluate", "use"],
         role="Linear 768 → 1 on every sentence's closing [SEP].", io=["out: rationale logits [W, n_sent]"],
         station="jrv", metrics=["model.params_rat"]),
    dict(id="fn_attn", label="self-attention (×12 heads)", track="scifact", level=3, parent="enc", x=985, y=595,
         w=170, h=40, stage="jrv", phases=["train", "evaluate", "use"],
         role="softmax(QKᵀ/√64)V per head.", io=["[W, 12, L, L] attention weights"], station="scibert"),
    dict(id="calib", label="Temperature + gates", track="scifact", level=1, x=1450, y=560, w=200, h=70,
         stage="calib", phases=["calibrate", "evaluate", "use"], role="Divide logits by T; apply τ_label, τ_rat.",
         io=["in: logits", "out: calibrated probabilities"], snippet="temperature", station="calibration",
         metrics=["dec.T", "dec.tau_label", "dec.tau_rat"]),
    dict(id="agg", label="aggregate_abstract", track="scifact", level=1, x=1710, y=560, w=210, h=70,
         stage="jrv", phases=["calibrate", "evaluate", "use"], role="The one abstract-level decision function.",
         io=["in: windows", "out: label, ≤ 3 rationale sentences, confidence"], snippet="aggregate",
         station="jrv"),
    dict(id="out", label="SUPPORT / CONTRADICT / NEI", track="scifact", level=1, x=1980, y=560, w=240, h=70,
         stage="eval", phases=["evaluate", "use"], role="Per retrieved abstract: label, confidence, rationales.",
         io=["out: verdict + rationale sentence indices"], station="output", metrics=["cv.nei_jrv"]),
    dict(id="neg", label="Mined negatives (training only)", track="scifact", level=1, x=720, y=760, w=240,
         h=60, stage="retrieval", phases=["train"], role="Unjudged top-20 non-evidence abstracts, smoothed.",
         io=["out: NEI pairs, ε = 0.1"], snippet="mined", station="negatives", metrics=["cfg.c1_neg"]),
    dict(id="loss", label="Joint loss + AdamW", track="scifact", level=1, x=1020, y=760, w=220, h=60,
         stage="jrv", phases=["train"], role="Weighted CE + λ·BCE; early stopping on inner F1.",
         io=["in: logits, targets", "out: gradients"], snippet="loss", station="training",
         metrics=["cfg.c1_lambda"]),
    dict(id="baselines", label="E1 / E1_CAL comparators", track="scifact", level=1, x=1450, y=760, w=240, h=60,
         stage="eval", phases=["evaluate"], role="Earlier verifier + ranker; E1_CAL adds calibration/abstention.",
         io=["out: comparator predictions"], station="calibration", metrics=["e1cal.res.f1", "e1.res.f1"]),
    dict(id="eval", label="Evaluation + bootstrap", track="scifact", level=1, x=1980, y=760, w=240, h=60,
         stage="eval", phases=["evaluate"], role="Official SciFact metrics, group bootstrap CIs.",
         io=["out: P, R, F1, CIs, paired Δ"], station="evaluation", metrics=["jrv.res.f1", "res.d_e1cal.point"]),
    dict(id="split", label="Grouped folds + sealed reserve", track="scifact", level=1, x=80, y=760, w=260, h=60,
         stage="data", phases=["train", "calibrate", "evaluate"], role="Groups never cross folds; reserve opened "
         "once.", io=["out: 5 outer folds, inner splits"], station="splits", metrics=["sf.data.groups"]),
    dict(id="ig", label="Integrated Gradients", track="scifact", level=1, x=1710, y=760, w=210, h=60,
         stage="eval", phases=["use"], role="Token attributions (STANDARD verifier).",
         io=["out: per-token attribution"], snippet="ig", station="ig"),
    # Agent loop (bottom band)
    dict(id="agent", label="STANDARD agent controller", track="agent", level=1, x=700, y=1060, w=300, h=90,
         stage="agent", phases=["evaluate", "use"], role="Decides stop / follow-up after each round.",
         io=["in: claim", "out: verdict or abstention + action trace"], snippet="decision", station="agent",
         metrics=["agent.agent.claim_macro_f1"]),
    dict(id="tool_ret", label="tool: hybrid retrieval", track="agent", level=1, x=300, y=990, w=230, h=56,
         stage="retrieval", phases=["evaluate", "use"], role="BM25 + MiniLM + RRF.", io=["out: candidates"],
         station="retrieval"),
    dict(id="tool_ver", label="tool: rerank + verify", track="agent", level=1, x=300, y=1100, w=230, h=56,
         stage="agent", phases=["evaluate", "use"], role="SciBERT reranker and STANDARD verifier.",
         io=["out: per-doc label + confidence"], station="agent"),
    dict(id="tool_counter", label="tool: counter-evidence query", track="agent", level=1, x=1150, y=990, w=260,
         h=56, stage="agent", phases=["evaluate", "use"], role="After SUPPORT: null / contrary findings; after "
         "CONTRADICT: replication.", io=["out: follow-up query"], snippet="counter_query", station="agent"),
    dict(id="tool_follow", label="tool: follow-up query", track="agent", level=1, x=1150, y=1100, w=260, h=56,
         stage="agent", phases=["evaluate", "use"], role="Keywords or alternate retrieval policy.",
         io=["out: follow-up query"], station="agent"),
    dict(id="budget", label="budget gauge 5 → 12 docs, ≤ 3 rounds", track="agent", level=1, x=700, y=1200, w=300,
         h=56, stage="agent", phases=["evaluate", "use"], role="Hard bounds on documents and rounds.",
         io=["out: stop when exhausted"], snippet="budget", station="agent",
         metrics=["agent.budget.max_docs", "agent.budget.max_rounds"]),
    dict(id="abstain", label="stop / abstain exits", track="agent", level=1, x=1500, y=1060, w=230, h=70,
         stage="eval", phases=["evaluate", "use"], role="NEI unless confidence ≥ threshold; stop on conflict.",
         io=["out: label or NEI"], station="agent", metrics=["agent.abstained", "agent.answered"]),
    dict(id="proj", label="PaperSentry", track="shared", level=0, x=40, y=20, w=0, h=0, stage="data", phases=[],
         role="Whole project.", io=[], station="motivation"),
    dict(id="data", label="Datasets", track="shared", level=0, x=40, y=20, w=0, h=0, stage="data", phases=[],
         role="PubMed 200k RCT and SciFact.", io=[], station="datasets"),
]

EDGES = [
    ("pm_in", "pm_seg", "abstract → sentences"), ("pm_seg", "pm_tfidf", "sentence → sparse x ∈ ℝ^80k"),
    ("pm_seg", "pm_bilstm", "(prev, target, next) word ids"), ("pm_seg", "pm_scibert", "input_ids [B, L ≤ 192]"),
    ("pm_tfidf", "pm_out", "probs [5]"), ("pm_bilstm", "pm_out", "logits [5]"), ("pm_scibert", "pm_out", "logits [5]"),
    ("claim", "ret_bm25", "claim text"), ("claim", "ret_dense", "claim text"),
    ("ret_bm25", "ret_rrf", "ranks"), ("ret_dense", "ret_rrf", "ranks"),
    ("ret_rrf", "windows", "top-k abstracts"), ("windows", "jrv_model", "claim + window → input_ids [k·W, L ≤ 512]"),
    ("jrv_model", "calib", "label logits [k·W, 3] · rationale logits [k·W, n_sent]"),
    ("calib", "agg", "calibrated p, P_rat"), ("agg", "out", "label + ≤ 3 sentences"),
    ("ret_rrf", "neg", "top-20 non-gold"), ("neg", "loss", "NEI pairs"), ("loss", "jrv_model", "gradients"),
    ("out", "eval", "predictions"), ("baselines", "eval", "comparator predictions"), ("split", "neg", "group mask"),
    ("out", "ig", "decided window"),
    ("agent", "tool_ret", "query"), ("tool_ret", "tool_ver", "12 candidates"), ("tool_ver", "agent", "labels + conf."),
    ("agent", "tool_counter", "after SUPPORT/CONTRADICT"), ("agent", "tool_follow", "after NEI"),
    ("tool_counter", "tool_ret", "follow-up query"), ("tool_follow", "tool_ret", "follow-up query"),
    ("agent", "budget", "docs used"), ("agent", "abstain", "decision"),
]
