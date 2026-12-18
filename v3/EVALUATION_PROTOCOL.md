# PaperSentry V3: evaluation protocol

**Status:**
- **Implemented and sealed:** grouping, folds, internal reserve and the PubMed slice (R1–R2, 2026-12-18).
- **Pending:**
  - **Folds:** final after validated grouping confirmation (§2.4 and D-037).
  - **SciFact-Open:** not yet downloaded or licensed (§5).

**Rule:** every number reported as *confirmatory* comes from data no PaperSentry version has used for training, selection, calibration, threshold setting, error analysis or design decisions. It is computed **once**, after the final configuration is frozen in the decision log.

**Enforcement:** the code in `v3/src/papersentry_v3/` (`access.py`, `seal.py`, `gates.py`) enforces this, and `v3/tests/` tests it.

## 1. Data access tiers

| Tier | Data | Allowed use | Forbidden use | Enforced by |
|---|---|---|---|---|
| **T0: shared corpus (unlabelled)** | Abstract text of the SciFact corpus (5,183); the SciFact-Open corpus (about 500K) once verified | Indexing, retrieval, unsupervised encoding | Using which documents are evidence for non-training claims | `access.shared_corpus()` |
| **T1: training pool** | 658 SciFact training claims = 775 STANDARD fit+validation claims minus the 117-claim sealed reserve | Training, CV selection, calibration, thresholds, error analysis | none | `access.training_pool()` excludes the reserve |
| **T2: PubMed training pool** | PubMed RCT training abstracts minus the 5,000-abstract sealed slice | Training, CV selection | none | the sealed slice's IDs (`seal.sealed_ids`) |
| **T3: exploratory** | Official SciFact dev (300); PubMed RCT dev and test (2,500 + 2,500), all already evaluated by STANDARD | Reporting for continuity, only after a logged `EXPLORATORY_ACCESS: <name>` decision | Selection, tuning, thresholds, early stopping, design decisions | `access.exploratory()` refuses without the log line |
| **T4: confirmatory (sealed)** | SciFact-Open (§5) *or* the internal reserve (§6); the PubMed sealed slice (§7); external transfer sets (§8) | One evaluation of the frozen final system | Everything else, including quick looks and per-example inspection | `seal.unseal()`: needs `CONFIRMATORY_UNSEAL: <name>`, writes an access marker, and refuses repeats unless `CONFIRMATORY_REPEAT: <name>` is logged |

**Approval lines.** An approval counts only as a line in `DECISION_LOG.md` that consists solely of `KEYWORD: name` (for example a line reading exactly `EXPLORATORY_ACCESS: scifact_dev`). Mentions inside prose or backticks, as in this document, are never approvals (`paths.approved`; tested).

**Hidden labels.** The SciFact test split's labels are hidden. This project holds only `id` and `claim` for those 300 claims, and V3 never requests the labels.

**Retrieval vs labels.** Retrieval may search the whole T0 corpus at any time. Supervision, including hard-negative mining, uses **only labels of claims in the current training fold**.

V3's miner (`supervision.mined_sentences`) builds its BM25 index from training-fold-linked abstracts only. It logs how many mined abstracts are also linked to held-out claims; that is possible in Protocol A, where documents may repeat. In the dry run this was 24–43 mined abstracts per fold.

## 2. Claim grouping and connected-component audit

### 2.1 Rules

Claims are connected by union-find (`grouping.py`) when any rule fires:

1. **lexical:** STANDARD's `similar_claim` near-duplicate rule, unchanged.
2. **negation:** the same rule after removing negation cues, do-support ("does/do/did") and numbers, and after mapping polarity pairs (increase/decrease, higher/lower, promotes/inhibits, …) to a shared token.
3. **embedding:** cosine ≥ τ between frozen MiniLM claim embeddings (the STANDARD dense asset, inference only).
4. **documents (Protocol B only):** the claims share any cited or evidence document.

Protocol A uses rules 1–3. Protocol B uses rules 1–4, so A-groups always refine B-groups (tested).

### 2.2 Threshold choice is leakage-safe by construction

Lowering τ only adds edges, so groups at a lower τ are unions of groups at a higher τ (tested). V3 therefore builds with a **conservative τ = 0.65**, which merges more than strictly needed. Over-merging can only cost fold balance; under-merging leaks.

At τ = 0.65 the edges are: lexical 41, negation 23, embedding 370 and documents 336.

### 2.3 Component audit (before folds; `protocol/component_audit.json`)

| | Claims | Groups | Singletons | Largest | Size histogram | Giant (> 25%) |
|---|---|---|---|---|---|---|
| Protocol A | 775 | 501 | 302 | 8 (1.0%) | 1:302, 2:151, 3:30, 4:13, 5:3, 6:1, 8:1 | none |
| Protocol B | 775 | 451 | 239 | 8 (1.0%) | 1:239, 2:148, 3:34, 4:17, 5:10, 6:2, 8:1 | none |

109 A-groups and 118 B-groups contain claims with different labels. That is expected and is the reason for grouping: a claim and its negation (SUPPORT vs CONTRADICT) must not be split. No component needed balance relaxation.

### 2.4 Manual grouping audit (pre-registered rule, D-017)

**D-037 amendment for this release.** The project lead authorised an AI-only alternative before E1 training. The original human workflow below remains available. The AI workflow validates the original 50-pair manifest, unfilled sheet, archived Claude proposal, blinded Codex pass, and reconciled private CSV. Item 10 and every disagreement are UNSURE. YES and UNSURE add pair-specific must-links to both protocols, including below 0.65. NO leaves existing automated edges intact. The primary cosine threshold remains 0.65 regardless of AI voting patterns. Recomputed folds must pass split integrity checks against the unchanged reserve. AI outputs measure agreement between these two passes and carry no human-annotation status.

**Sample.** 50 claim pairs, 10 per cosine bin: [0.55, 0.60), [0.60, 0.65), [0.65, 0.75), [0.75, 0.85) and [0.85, 1.0]. Pairs already merged lexically, and any pair involving a sealed reserve claim, are excluded.

**Question.** Do the two claims express the same or an overlapping proposition, such that training on one leaks information about the other?

**Files.**
- The sheet, which contains text: `v3/audits/private/grouping.csv` (git-ignored).
- The manifest, IDs only: `v3/protocol/audits/grouping.json`.

**Rule** (`python v3/run.py confirm-grouping`): if at least 3 decided pairs in a below-threshold bin are judged overlapping, τ is lowered to the lowest such bin's lower edge, and groups and folds are rebuilt. Otherwise τ = 0.65 is confirmed. Folds become `final: true` only through this command.

If lowering τ merges a reserve claim with pool claims, those pool claims are **excluded** from the pool. The seal is never edited.

## 3. Protocol A: claim-group-disjoint 5-fold CV (primary selection protocol)

**Folds** (`protocol/folds_A.json`, claim IDs only):

| Fold | Claims | NEI | SUPPORT | CONTRADICT |
|---|---|---|---|---|
| 0 | 132 | 49 | 56 | 27 |
| 1 | 132 | 49 | 56 | 27 |
| 2 | 132 | 49 | 56 | 27 |
| 3 | 131 | 48 | 55 | 28 |
| 4 | 131 | 48 | 56 | 27 |

**Balance check.** Largest label-proportion deviation is 0.71 points against a ±3-point tolerance. 0 groups are split.

**Inner slice.** For each outer fold, a group-disjoint 15% inner slice of the training folds (79–81 claims) is used for early stopping, calibration and the validation probe. The outer fold is never used for any of these (`supervision.inner_split`).

**Probes.** Both are built exactly like validation, with gold pairs, NEI pairs, no augmentation and no mining (`supervision.probes`):
- a **fit probe** on a sample of fit claims (437–490 pairs);
- the **inner validation** set (123–140 pairs).

This fixes the V2 train-probe comparability problem (Plan §9).

**Selection rule.** Mean of the primary metric over outer folds × seeds, tie-broken by NLL.

## 4. Protocol B: document-disjoint 5-fold CV (generalisation check)

**Folds** (`protocol/folds_B.json`): 131–132 claims per fold, largest deviation 0.73 points, 0 groups split. No held-out claim shares a cited or evidence document with a training claim. **Never used for selection.** Reported for every finalist.

## 5. SciFact-Open (preferred confirmatory set; not yet available)

**Provenance.** SciFact-Open's **279 claims originate from the original SciFact test split.** This project holds only the `id` and `claim` text of that split, and its labels have never been accessed. That makes SciFact-Open untouched by every PaperSentry version.

**What it tests and what it does not.**

| Axis | Tested by SciFact-Open? | Why |
|---|---|---|
| **Open-domain generalisation:** retrieval and verification against a much larger corpus (about 500K abstracts) with many more distractors | **Yes**, its main purpose | The corpus is roughly 100× larger than SciFact's 5,183 abstracts |
| **Independent claim generalisation:** claims from a different source, process or style | **No** | Claims come from the same SciFact construction process (citation sentences rewritten by the same annotation protocol, including negations), so they share the training distribution |
| **Unseen-document generalisation** | Partly | Original test claims cite SciFact-corpus abstracts, which can overlap with training documents; overlap will be measured after download, without labels |

Independent-claim generalisation is addressed only by the external transfer sets (§8).

**Annotation method.** Evidence was annotated for abstracts **pooled** from the top retrievals of several systems over the large corpus, together with the original SciFact evidence. Exact pool composition and depth are to be confirmed from the paper and files at download. Consequences:
- evidence coverage is **incomplete**: unpooled abstracts are unjudged, not negative;
- systems that find evidence the pool missed are penalised.

**Scoring** (`scifact_open.py`, separate from the original scorer):
- abstract-level, **label-only** precision, recall and F1 over (claim, abstract, label);
- unjudged predictions count as incorrect (the main metric);
- reported alongside as a sensitivity analysis, never as the main result:
  - judged-only precision;
  - the number of unjudged predictions.

Rationale sentences are never scored on SciFact-Open.

**Licence: unverified.** It is blocked until the operator reads the repository licence (R0). Original SciFact is CC BY-NC 2.0.

**Seal procedure (at R0).**
1. The operator places the files in `v3/data/external/scifact_open/` (git-ignored).
2. `run.py assets` hashes them.
3. A seal entry `scifact-open` is registered (hashes and counts only) **before any V3 training**.
4. D-020 then decides whether the internal reserve is released back into the pool (§6).

## 6. Internal reserve (fallback confirmatory set; sealed now)

Because SciFact-Open is not yet available, the protocol sealed a fallback **before any V3 experiment** (`protocol/sealed.json`, entry `scifact-internal-reserve`):
- 117 claims (NEI 44, SUPPORT 49, CONTRADICT 24), drawn as whole Protocol-B groups, so it is disjoint from the pool under both A and B;
- claim IDs and aggregate counts only; no labels stored.

**Weaknesses, to be reported if it is used:**
- it is small, with a CI half-width of about ±0.08;
- V2 trained on these claims;
- Phase 1 planning saw aggregate internal-validation numbers that include some of them.

It must be labelled "internal held-out, not external".

**Release rule (D-020).** If SciFact-Open is sealed and licensed before the first V3 training run, the reserve may be released into the training pool by a logged decision, and folds rebuilt. After any V3 training has run, the reserve stays sealed.

## 7. PubMed sealed slice (sealed now)

5,000 PubMed RCT training-file abstracts, sealed as `pubmed-sealed-slice` (PMIDs only):
- **Excluded first:** the 12,000 abstracts STANDARD and V2 used (STANDARD's 2,500 are a subset of V2's 12,000);
- **Also excluded:** 13,784 abstracts sharing any exact normalised sentence with a used abstract or with PubMed dev/test;
- **Drawn from:** the remaining 164,870, with seed 231000814.

PubMed RCT dev and test are T3 (exploratory). PubMed 20k is a subset of 200k and is **not** independent.

## 8. External transfer sets (secondary; zero-shot; never used for selection)

| Dataset | Domain and evidence | Labels | Licence status | Rules |
|---|---|---|---|---|
| **HealthVer** (Sarrouti et al., 2021) | COVID-19 health claims vs scientific article snippets; 14,330 pairs | SUPPORTS / REFUTES / NEUTRAL | **Discrepancy:** the upstream repository states CC BY 4.0, the Hugging Face mirror's metadata says CC BY-NC 2.0 | Treated as **CC BY-NC 2.0 until clarified**: evaluation only, no training, no redistribution of data or derived per-example outputs (only aggregates), attribution, files under git-ignored `v3/data/external/`. Re-examined only if upstream confirms in writing which applies (decision-log entry required). |
| **Check-COVID** (2023) | News claims vs scientific abstracts | Support / refute / NEI | MIT (authors' statement; file to be archived) | Evaluation only |
| COVID-Fact | Reddit claims; generated refutations | SUPPORT / REFUTE | Unverified | **Excluded** |
| Climate-FEVER | Wikipedia evidence | 4 labels | Unverified; domain mismatch | **Excluded** |
| CSAbstruct | CS abstracts, sentence roles | 5 roles | Unverified | **Excluded** |

Label mappings for HealthVer and Check-COVID are fixed in the decision log before evaluation. NEUTRAL does not equal SciFact NEI, so it is reported separately and not merged silently.

## 9. One untouched final evaluation protocol

There is exactly **one** confirmatory protocol, **FINAL-1**, run once after the final configuration is frozen:

1. **SciFact confirmatory**
   - **If available:** SciFact-Open, open corpus, scored only with §5.
   - **Otherwise:** the internal reserve, closed corpus, scored only with the original SciFact scorer (§10).
2. **The PubMed sealed slice.**
3. **Zero-shot transfer on HealthVer and Check-COVID,** licences permitting.
4. **Exploratory dev** (T3), only if `EXPLORATORY_ACCESS` is logged, reported last and labelled.

The original SciFact scorer and the SciFact-Open scorer are **never** combined into one number. Each set is reported with its own protocol.

## 10. Metrics

**Original SciFact** (`scifact_metrics.py`; reserve and CV folds):
- abstract-level label-only F1;
- abstract-level label+rationale F1 (first 3 predicted sentences must cover a gold rationale);
- sentence-level selection F1;
- sentence-level selection+label F1.

It is checked against hand-computed cases (`selfcheck.py`; result in `protocol/scorer_selfcheck.json`). **Cross-check against the official script is pending** until the operator places it locally (R0).

**SciFact-Open:** §5 only.

**Continuity:** claim-level macro-F1 (STANDARD definition).

**Secondary:**
- per-class precision, recall and F1;
- directional-error rate, (SUPPORT↔CONTRADICT errors) / claims with evidence;
- document recall@k and MRR;
- rationale recall@3;
- ECE, NLL and Brier;
- AURC;
- latency, peak VRAM and GPU-seconds.

**PubMed:** macro-F1, accuracy, per-class F1 and the BACKGROUND/OBJECTIVE confusion rate.

## 11. Statistics and seeds

**Seeds:**
- **3 seeds** for every initial configuration;
- **5 seeds** only for shortlisted final configurations and their reference.

Seed lists are in `v3/config.json`.

**Comparisons:**
- All comparisons are **paired**: the same folds, claims and seeds, with a grouped paired bootstrap over claim groups (10,000 draws, fixed seed).
- Per seed, the out-of-fold predictions of all 5 folds are pooled (each pool claim is held out exactly once); seed mean ± SD is reported. The paired bootstrap recomputes each metric from summed counts per seed and averages over seeds (D-033; this replaces "seed-averaged probabilities", which cannot apply when sentence selection differs per seed).

**Pre-registration:**
- At most 3 primary comparisons are recorded in the decision log before they run.
- Holm correction applies to secondary comparisons.
- Practical significance needs the CI to exclude 0 **and** an effect of at least +0.02.

**Power.** With about 117–280 confirmatory claims, paired differences below about 0.02–0.05 are not reliably detectable.

## 12. Data-quality rules

1. **Unmarked sentences are unlabelled, not irrelevant.** SciFact rationales are minimal sufficient sets. `supervision.sentence_statuses` labels each sentence as one of:
   - `rationale`;
   - `judged_non_rationale` (cited abstract annotated as containing no evidence);
   - `unlabeled` (unmarked sentence in an evidence abstract);
   - `mined_unjudged`.

   Only `rationale` and `judged_non_rationale` are used by default. The B0 reference recipe alone opts into V2's behaviour (unlabeled and mined as low-weight negatives) so that V2 can be reproduced under V3.

   In the dry run, `unlabeled` was 2,391–2,608 sentences per fold, about 54% of evidence-abstract sentences.
2. **Hard-negative audit.** 150 frozen items (100 unmarked cited sentences, 50 mined sentences) in `audits/private/hard_negatives.csv`. The summary reports the "actually relevant" rate with a Wilson 95% CI per source. **E5 is gated on completion.**
3. **Generated contradictions need manual verification.** 100 frozen rule-based candidates (53 negate-auxiliary, 47 antonym) in `audits/private/contradictions.csv`. `audits.usable_contradictions()` refuses to return anything until every item has a verdict, and returns only items marked usable. **E4 is gated on completion.**

## 13. What may be tuned, on what

| Decision | Data allowed |
|---|---|
| Architecture, loss, augmentation | Protocol A outer-fold means (T1) |
| Hyperparameters (small fixed grids) | Inner slices (T1) |
| Early stopping, temperature, abstention thresholds | Inner slices (T1) |
| Agent policy | **Frozen** until the core pipeline improves (D-018) |
| Grouping threshold | Manual audit on T1 claim pairs (§2.4) |
| Final configuration | Protocol A, checked on Protocol B, frozen in the decision log |
| Anything | **Never** T3 or T4 |

## 14. Reporting order

1. FINAL-1 confirmatory, single access, with CIs and each set under its own protocol.
2. Protocol A and B CV means ± SD with paired bootstrap.
3. Exploratory dev (if approved), labelled.
4. Every run attempted, including failed and null ones.
