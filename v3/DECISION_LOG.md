# PaperSentry V3: decision log

**Format:** ID, date, decision, reason, alternatives considered, and status. Entries are append-only. A reversed decision gets a new entry that references the old one; old entries are never edited except to change their status.

**Statuses:**
- **Adopted:** in force.
- **Proposed:** waiting for operator or supervisor approval.
- **Pending:** waiting for evidence.
- **Superseded.**

---

### D-001 · 2026-12-18 · Switch from deadline mode to research-quality mode
- **Decision:** start an isolated V3 under `v3/`. STANDARD and V2 stay frozen and preserved.
- **Reason:** the user prioritises defensible results over the 18 December deadline.
- **Alternative:** keep improving V2 in place. Rejected because V2's run binding and selection history would mix protocols.
- **Status:** adopted (user instruction).

### D-002 · 2026-12-18 · Official SciFact dev is permanently exploratory
- **Reason:** STANDARD already evaluated it, and V2's design was informed by STANDARD's dev results.
- **Alternative:** use dev for selection. Rejected: it would inflate the final estimate.
- **Status:** adopted.

### D-003 · 2026-12-18 · Primary selection protocol is claim-group-disjoint 5-fold CV on the 775-claim training pool; document-disjoint CV is a mandatory check, never used for selection
- **Reason:** the 156-claim internal validation set is too small and too easy for selection (RC4). CV uses all training claims for both training and estimation.
- **Alternatives:**
  - keep the single validation split: rejected (noise);
  - select on Protocol B: rejected, because it is less representative of the familiar-literature use case and would make B no longer an independent check.
- **Status:** adopted.

### D-004 · 2026-12-18 · Confirmatory evaluation is sealed before any V3 model selection, and accessed once
- **Reason:** without an untouched set, no V3 improvement claim is defensible.
- **Primary candidate:** SciFact-Open (test-split claims, labels never accessed here). **Fallback:** a 15% group-disjoint internal held-out set sealed now.
- **Status:** proposed. Needs operator licence and provenance verification (R0).

### D-005 · 2026-12-18 · Retrieval may use the whole corpus; supervision uses only training-fold labels
- **Reason:** this keeps retrieval realistic without leaking held-out labels through hard-negative filters. It fixes V2's global "other-claim documents" filter (RC3 note).
- **Status:** adopted.

### D-006 · 2026-12-18 · Implement the official SciFact metrics before any model work
- **Reason:** current claim-level metrics are not comparable to the literature (RC8).
- **Status:** adopted.

### D-007 · 2026-12-18 · Prioritise verifier supervision (RC1), polarity (RC2) and ranking objective (RC3) over encoder swaps
- **Reason:** the evidence points to supervision and objective mismatch, not representation capacity:
  - the oracle-to-pipeline gap is 0.71 to 0.50;
  - polarity errors persist with gold evidence;
  - the ranker degrades from epoch 1.

  Encoder swaps (PubMedBERT, DeBERTa) remain in Tier 2 because they are cheap, but they are not presumed to help.
- **Status:** adopted, pending Tier 0 confirmation (E0.2 oracle substitution).

### D-008 · 2026-12-18 · Agent work is deferred until the components are fixed
- **Reason:** the agent is not significantly better than budget-matched single pass (Δ +0.009, CI [−0.003, 0.025]), and 295 of 300 runs stop on budget. More rounds cannot help while components mislabel retrieved text.
- **Status:** adopted.

### D-009 · 2026-12-18 · PubMed work is low priority
- **Reason:**
  - accuracy is 0.918 and macro-F1 0.871 on internal validation;
  - 46% of the errors are BACKGROUND/OBJECTIVE ambiguity;
  - each run costs about 20 minutes per epoch.

  Expected gain per GPU hour is the lowest in the plan.
- **Status:** adopted.

### D-010 · 2026-12-18 · Seeds: 5 for SciFact, 3 for PubMed; minimum meaningful effect +0.02 with a CI excluding 0; at most 3 pre-registered primary comparisons, Holm for the rest
- **Reason:** SciFact runs take minutes, so 5 seeds are affordable. PubMed takes hours. The +0.02 threshold reflects the detectable effect size at about 280 claims.
- **Status:** adopted. The comparisons themselves are recorded in D-0xx before E2 runs.

### D-011 · 2026-12-18 · Integrated Gradients is reported as numerically verified only, until the faithfulness evaluation (E0.5) reports
- **Status:** adopted.

### D-012 · 2026-12-18 · Unverified licences mean exclusion, not assumption
- **Affects:** COVID-Fact, Climate-FEVER and CSAbstruct, until checked. HealthVer is used only if the original repository licence is confirmed.
- **Status:** adopted.

### D-013 · 2026-12-18 · No training until R0–R3 gates pass
- **Gates:**
  - licences verified;
  - groups and folds built and committed;
  - confirmatory set sealed;
  - official scorer tested.
- **Status:** adopted.

### D-014 · 2026-12-18 · Submission timing
- **Context:** the existing STANDARD submission (with V2 as documented exploratory follow-up) is valid for the 18 December 2026, 22:00 Cairo deadline. V3 cannot produce results before it.
- **Decision:** whether to submit now and continue V3, or to delay, is the user's.
- **Status:** proposed. Awaiting user decision.

---

## Implementation stage (R0–R5)

### D-015 · 2026-12-18 · User approval: proceed with R0–R5 only
- **Decision:** the user reviewed the Phase 1 audit and approved R0–R5 (protocol, sealing, scorers, runner, audits). No training, no changes to STANDARD or V2, no access to hidden final labels; all files under `v3/`.
- **Effect on D-014:** the user accepts delaying in favour of research quality.
- **Status:** adopted.

### D-016 · 2026-12-18 · The old cross-encoder document reranker is an ablation, not a default
- **Reason:** Phase 1 (RC5) measured recall@5 falling from 0.909 to 0.862 when it was applied on dev. Assuming it helps is unsupported.
- **Decision:** the default V3 pipeline is hybrid retrieval without the reranker. The reranker appears only as an ablation arm (E0.3, E8).
- **Status:** adopted.

### D-017 · 2026-12-18 · Embedding grouping threshold τ = 0.65 (conservative), with a pre-registered audit rule
- **Measurements (775 T1 claims):**

  | τ | Protocol A groups | Protocol B groups | Largest group |
  |---|---|---|---|
  | 0.9 | 629 | 470 | 8 |
  | 0.65 | 501 | 451 | 8 (1.0%) |
  | 0.6 | 462 | 430 | 12 |

  No giant component at any of these.
- **Reason:** lower τ only merges groups, which is always leakage-safe. τ = 0.65 merges well past the near-duplicate range (≥ 0.85) without destroying balance.
- **Rule** (`run.py confirm-grouping`): a 50-pair audit is frozen in 5 cosine bins. If ≥ 3 decided pairs in a below-threshold bin ([0.55, 0.60) or [0.60, 0.65)) are judged overlapping, τ is lowered to that bin's lower edge and groups and folds are rebuilt. Folds become `final` only through this rule.
- **Implementation detail:** the negation rule also removes do-support ("does/do/did"), so "X does not reduce Y" matches "X reduces Y". This added 2 negation edges (21 → 23).
- **Status:** adopted. Confirmation pending human verdicts.

### D-018 · 2026-12-18 · Agent optimisation frozen
- **Reason:** RC6. The agent gained +0.009 (CI [−0.003, 0.025]) and 295/300 runs stopped on budget. Optimising it before the core pipeline improves wastes compute.
- **Decision:** E14 is frozen, and `gates.py` reports it as FROZEN. The agent may run only as a fixed-policy reference. Unfreezing requires a logged decision after the primary comparison E6 − B0 reports.
- **Status:** adopted.

### D-019 · 2026-12-18 · Seeds: 3 for initial experiments, 5 for shortlisted finals; all comparisons paired
- **Supersedes:** the seed part of D-010. The effect threshold, primary-comparison limit and Holm correction in D-010 are unchanged.
- **Seeds:** 231000814–231000816 initially; 231000817–231000818 added for shortlisted configurations and the reference they are compared to.
- **Comparisons:** paired over identical folds, claims and seeds, using a grouped paired bootstrap.
- **Status:** adopted.

### D-020 · 2026-12-18 · Internal reserve sealed now as the fallback confirmatory set; release rule
- **Decision:** 117 claims (15% of claims, drawn as whole Protocol-B groups at τ = 0.65; seed 231000814) are sealed as `scifact-internal-reserve` before any V3 experiment.
- **Release:** if SciFact-Open is sealed and its licence verified **before the first V3 training run**, the reserve may be released into the pool by a logged entry and folds rebuilt. Once any V3 training has run, it stays sealed.
- **If the grouping audit lowers τ:** pool claims merged with reserve claims are excluded from the pool. The seal is never edited.
- **Status:** adopted.

### D-021 · 2026-12-18 · Per-experiment training gates
- **Refines:** D-013. Implemented in `gates.py` (`run.py gates`).
- **Core gates (E1–E3):**
  - final, balanced, intact Protocol A and B folds;
  - completed grouping audit;
  - a sealed confirmatory set;
  - passing scorer self-check;
  - SciFact, SciBERT and MiniLM licences recorded as usable;
  - SciBERT asset hash verified.
- **Additional gates:**
  - E4: contradiction audit;
  - E5: hard-negative audit;
  - E9/E10: asset and licence;
  - P1: PubMed seal and licence;
  - C1: SciFact-Open sealed and licensed.
- **Status:** adopted.

### D-022 · 2026-12-18 · SciFact-Open: provenance, scope and a separate label-only scorer
- **Facts:**
  - SciFact-Open's 279 claims come from the original SciFact **test** split. Their labels have never been accessed by this project, so the set is untouched.
  - Its evidence was annotated by **pooling** retrievals from several systems over about 500K abstracts, so coverage is incomplete.
- **Decision:**
  - It tests **open-domain generalisation**, not **independent-claim generalisation**, because the claims share SciFact's construction process. The latter is assessed only with external transfer sets.
  - It is scored by `scifact_open.py`: abstract-level label-only, unjudged predictions counted as wrong, judged-only precision as sensitivity. This is kept separate from the original SciFact scorer, and the two are never combined.
  - Licence unverified, so blocked until R0.
- **Status:** adopted.

### D-023 · 2026-12-18 · HealthVer licence discrepancy: conservative rules
- **Facts:** the upstream repository states CC BY 4.0. The Hugging Face mirror's metadata says CC BY-NC 2.0.
- **Decision** (refines D-012): until upstream clarifies in writing, apply the more restrictive terms:
  - non-commercial;
  - evaluation only, no training;
  - no redistribution of data or derived per-example outputs (only aggregate metrics are published);
  - attribution;
  - files kept in git-ignored `v3/data/external/`.

  Recorded in `protocol/licences.json` with status `discrepancy`.
- **Status:** adopted.

### D-024 · 2026-12-18 · Unmarked sentences are unlabelled; hard-negative audit gates E5
- **Decision:** sentences that are not rationales, in abstracts that contain evidence, get status `unlabeled`, not negative. Only `rationale` and `judged_non_rationale` (cited abstracts with no evidence) supervise the ranker by default. V2's behaviour (`v2_reference`) is kept only for the B0 reference.
- **Audit:** 150 frozen items (100 unmarked cited, 50 mined) estimate the relevant-"negative" rate with Wilson CIs.
- **Status:** adopted. Audit pending human verdicts.

### D-025 · 2026-12-18 · Generated contradictions require manual verification
- **Decision:** rule-based contradictions (negate-auxiliary, antonym) are candidates only. 100 are frozen for audit (53 and 47). `audits.usable_contradictions()` returns nothing until every item has a verdict, and then only items judged usable. E4 is gated on this.
- **Status:** adopted.

### D-026 · 2026-12-18 · E0.1 (re-scoring STANDARD on SciFact dev) deferred
- **Reason:** dev labels are final-evaluation labels under the current restriction. Re-scoring requires a logged `EXPLORATORY_ACCESS: scifact_dev` decision by the user, and the official-script cross-check (R0).
- **Status:** deferred.

### D-027 · 2026-12-18 · PubMed sealed slice
- **Decision:** 5,000 PMIDs drawn (seed 231000814) from the PubMed RCT training file after excluding:
  - the 12,000 abstracts STANDARD and V2 used;
  - 13,784 abstracts sharing an exact normalised sentence with a used abstract or with PubMed dev/test.

  The pool after filtering was 164,870. Sealed as `pubmed-sealed-slice` (IDs only).
- **Status:** adopted.

### D-028 · 2026-12-18 · Fixes from the independent R0–R5 audit
- **Context:** an independent read-only audit confirmed:
  - all user requirements are met;
  - fold, reserve and seal integrity reproduces bit for bit;
  - no claim text, sentences, credentials or weights are in the committable files.

  It found no correctness bug in the scorers, union-find or fold algorithm, but reported guard weaknesses.
- **Fixed:**
  1. `training_pool()` now fails closed if the reserve seal is missing. Previously it silently returned all 775 claims.
  2. Audit sheets never show reserve claims; the grouping audit sample was regenerated from pool claims only. Only `access.py` and `protocol.py` may call `t1_all()` (tested).
  3. Committed audit manifests no longer carry claim, document or sentence IDs, which implied training labels (all-SUPPORT contradiction sources; evidence pairs). The IDs live in the private sheets, and the manifest keeps a digest that detects swaps. Per-component label counts were removed from `component_audit.json`.
  4. Approval lines inside fenced code blocks or HTML comments no longer count.
  5. HealthVer and Check-COVID are evaluation-only in code (`assets.training_allowed` is False). FINAL-1's transfer step has gate C2.
  6. Fold files record whether the reserve was drawn from the current groups.
- **Accepted:** `seal_pubmed` reads PubMed dev/test sentence text (not labels) solely to exclude overlapping abstracts (D-027). The exclusion of the PubMed sealed slice from training loaders will be enforced when the PubMed loader is written (P1).
- **Status:** adopted. All three audit samples were regenerated before any verdict was entered, so no frozen sample was replaced after use.
