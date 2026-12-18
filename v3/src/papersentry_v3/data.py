"""Per-fold training data for E1-E5, resolved from fold-safe descriptors (supervision.py) into model examples.

Fold safety (tested):
* only training-pool claims are used (the sealed reserve is excluded by access.training_pool);
* outer held-out claims never contribute supervision, mining queries or selection data;
* the inner slice (early stopping, calibration, probes) is group-disjoint from the fit claims;
* data construction is seeded per fold (config seed + fold), so all training seeds and all experiments
  see identical data for a fold: seed variance measures training stochasticity only.
"""

import csv
import random
from dataclasses import dataclass

from papersentry_v2.inputs import WeightedExample, evidence_span

from papersentry.data.schema import LABELS, linked_documents, words
from papersentry.retrieval.index import BM25
from papersentry.utils.paths import read_json
from papersentry_v3 import audits, supervision
from papersentry_v3 import protocol as split_protocol
from papersentry_v3.access import claim_label, shared_corpus, training_pool
from papersentry_v3.paths import PRIVATE_AUDITS, config, contained, derived_seed, digest

INNER_FRACTION = 0.15
RETRIEVED_NEI_PER_CLAIM = 2
RETRIEVED_NEI_WEIGHT = 0.35   # unjudged: may hide unannotated evidence, so weighted below judged NEI (0.65)
JUDGED_NEI_WEIGHT = 0.65      # same weight V2 gives judged evidence-absent pairs


@dataclass
class FoldData:
    fold: int
    held: list[dict]
    fit: list[dict]
    inner: list[dict]
    assignment: dict
    folds_digest: str = ""

    @property
    def identity(self) -> dict:
        return {"fold": self.fold, "folds_digest": self.folds_digest, "held": sorted(r["id"] for r in self.held),
                "fit": sorted(r["id"] for r in self.fit), "inner": sorted(r["id"] for r in self.inner)}


def fold_data(fold: int, protocol: str = "A") -> FoldData:
    cfg = config()
    folds = read_json(contained("protocol", f"folds_{protocol}.json"))
    groups = read_json(contained("protocol", "groups.json"))
    if (folds["groups_digest"] != groups["digest"] or folds["digest"] != split_protocol.fold_digest(folds)):
        raise ValueError("Fold file does not match the current groups.")
    fold_of = {int(k): v for k, v in folds["fold_of"].items()}
    if not 0 <= fold < folds["folds"]:
        raise ValueError(f"Fold must be in 0..{folds['folds'] - 1}.")
    pool = {r["id"]: r for r in training_pool()}
    if set(fold_of) - set(pool):
        raise ValueError("Fold file lists claims outside the training pool.")
    assignment = {int(k): v for k, v in groups[protocol]["assignment"].items()}
    held = [pool[i] for i, f in sorted(fold_of.items()) if f == fold]
    train = [pool[i] for i, f in sorted(fold_of.items()) if f != fold]
    labels = {r["id"]: claim_label(r) for r in train}
    fit, inner = supervision.inner_split(train, assignment, labels, INNER_FRACTION, cfg["seed"] + fold)
    return FoldData(fold, held, fit, inner, assignment, folds["digest"])


def data_seed(fold: int) -> int:
    """Per-fold data-construction seed, hashed so neighbouring folds never share random streams (review A1)."""
    return derived_seed(config()["seed"], "data", fold)


def _example(claim: str, unit: int, label: int, pair: str, weight: float, source: str) -> WeightedExample:
    return WeightedExample(claim, label, str(unit), pair=pair, weight=weight, source=source)


def _pairs_to_examples(pairs, rows, documents) -> list[WeightedExample]:
    claims = {r["id"]: r["claim"] for r in rows}
    return [_example(claims[p.claim_id], p.claim_id, p.label, evidence_span(documents[p.doc], list(p.sentences)),
                     p.weight, p.source) for p in pairs]


def _bm25_sentences(claim: str, abstract: list[str], k: int = 3) -> list[int]:
    index = BM25(dict(enumerate(abstract)))
    return sorted(hit.doc_id for hit in index.search(claim, min(k, len(abstract))))


def _near_duplicate(doc: int, own: set[int], documents: dict) -> bool:
    title = tuple(words(documents[doc]["title"]))
    tokens = set(words(" ".join([documents[doc]["title"], *documents[doc]["abstract"]])))
    for ref in own:
        ref_tokens = set(words(" ".join([documents[ref]["title"], *documents[ref]["abstract"]])))
        if title == tuple(words(documents[ref]["title"])) or len(tokens & ref_tokens) / max(1, len(tokens | ref_tokens)) >= 0.60:
            return True
    return False


def realistic_nei(rows: list[dict], documents: dict, retriever,
                  assignment: dict | None = None) -> tuple[list[WeightedExample], dict]:
    """E2 (RC1): NEI pairs for claims WITH evidence, which V2 never constructs.

    judged:    cited abstracts that carry no evidence for an evidence claim (annotated NEI), BM25 top-3 sentences
    retrieved: top hybrid hits over the full corpus that are not linked to the claim and not near-duplicates of
               its linked abstracts (unjudged, lower weight), BM25 top-3 sentences.
               Abstracts linked to ANY claim of the same Protocol A group are excluded too: a paraphrase's or
               negation's gold evidence must never be labelled NEI (independent review finding A4).
    """
    out, counts = [], {"judged": 0, "retrieved": 0, "near_duplicates_skipped": 0, "group_linked_skipped": 0}
    group_docs: dict = {}
    if assignment is not None:
        for row in rows:
            group_docs.setdefault(assignment[row["id"]], set()).update(linked_documents(row))
    for row in rows:
        own = linked_documents(row)
        family = group_docs.get(assignment[row["id"]], set()) if assignment is not None else set()
        if row["evidence"]:
            for doc in sorted(own):
                if str(doc) not in row["evidence"]:
                    out.append(_example(row["claim"], row["id"], 0, evidence_span(
                        documents[doc], _bm25_sentences(row["claim"], documents[doc]["abstract"])),
                        JUDGED_NEI_WEIGHT, "cited_judged_absent"))
                    counts["judged"] += 1
        taken = 0
        for hit in retriever.search(row["claim"], 12):
            if hit.doc_id in own:
                continue
            if hit.doc_id in family:
                counts["group_linked_skipped"] += 1
                continue
            if _near_duplicate(hit.doc_id, own, documents):
                counts["near_duplicates_skipped"] += 1
                continue
            out.append(_example(row["claim"], row["id"], 0, evidence_span(
                documents[hit.doc_id], _bm25_sentences(row["claim"], documents[hit.doc_id]["abstract"])),
                RETRIEVED_NEI_WEIGHT, "retrieved_unjudged"))
            counts["retrieved"] += 1
            taken += 1
            if taken == RETRIEVED_NEI_PER_CLAIM:
                break
    return out, counts


def verified_contradictions(rows: list[dict], documents: dict) -> tuple[list[WeightedExample], dict]:
    """E4 (RC2): human-approved generated contradictions, paired with the original claim's SUPPORT rationales.

    Only items a human marked usable (audits.usable_contradictions refuses until the audit is complete) and
    only for claims in this fold's fit set.
    """
    usable = set(audits.usable_contradictions())
    with (PRIVATE_AUDITS / "contradictions.csv").open(encoding="utf-8", newline="") as handle:
        sheet = {int(r["item_id"]): r for r in csv.DictReader(handle)}
    fit = {r["id"]: r for r in rows}
    out, used = [], 0
    for item in sorted(usable):
        claim_id = int(sheet[item]["id_claim_id"])
        if claim_id not in fit:
            continue
        used += 1
        for doc, rationales in sorted(fit[claim_id]["evidence"].items()):
            for r in rationales:
                if r["label"] == "SUPPORT":
                    out.append(_example(sheet[item]["generated_claim"], claim_id, LABELS.index("CONTRADICT"),
                                        evidence_span(documents[int(doc)], r["sentences"]), 1.0,
                                        "verified_contradiction"))
    return out, {"usable_items": len(usable), "items_in_fit": used, "pairs": len(out)}


def verifier_sets(data: FoldData, options: dict, retriever=None) -> dict:
    documents = shared_corpus()
    seed = data_seed(data.fold)
    train = _pairs_to_examples(supervision.verifier_pairs(data.fit, documents, augment=True, seed=seed),
                               data.fit, documents)
    extra = {}
    if options["nei"] == "retrieval_realistic":
        examples, extra["realistic_nei"] = realistic_nei(data.fit, documents, retriever, data.assignment)
        train += examples
    if options["verified_contradictions"]:
        examples, extra["verified_contradictions"] = verified_contradictions(data.fit, documents)
        train += examples
    probe = supervision.probes(data.fit, data.inner, documents, seed)
    return {"train": train,
            "validation": _pairs_to_examples(probe["inner_validation"], data.inner, documents),
            "train_probe": _pairs_to_examples(probe["fit_probe"], data.fit, documents),
            "held": _pairs_to_examples(supervision.verifier_pairs(data.held, documents, augment=False, seed=seed),
                                       data.held, documents),
            "extra": extra}


def _ranker_examples(rows_desc: list[dict], rows: list[dict], documents: dict) -> list[WeightedExample]:
    claims = {r["id"]: r["claim"] for r in rows}
    return [_example(claims[d["claim_id"]], d["claim_id"], d["label"], documents[d["doc"]]["abstract"][d["index"]],
                     d["weight"], d["status"]) for d in rows_desc]


def rationale_groups(rows: list[dict], documents: dict) -> list[dict]:
    """Evidence abstracts for recall@3: every sentence of the abstract plus the gold rationale sets."""
    out = []
    for row in rows:
        for doc, rationales in sorted(row["evidence"].items()):
            abstract = documents[int(doc)]["abstract"]
            out.append({"claim_id": row["id"], "claim": row["claim"], "doc": int(doc), "sentences": abstract,
                        "rationales": [sorted(r["sentences"]) for r in rationales]})
    return out


def ranker_sets(data: FoldData, options: dict) -> dict:
    documents = shared_corpus()
    seed = data_seed(data.fold)
    statuses = supervision.sentence_statuses(data.fit, documents)
    mining = {}
    if options["policy"] == "v2_reference":
        mined = supervision.mined_sentences(data.fit, documents, data.held)
        statuses += mined["sentences"]
        mining = mined["counts"]
    train_desc = supervision.ranker_rows(statuses, options["policy"], seed)
    val_desc = supervision.ranker_rows(supervision.sentence_statuses(data.inner, documents), options["policy"], seed)
    probe_rows = random.Random(seed).sample(data.fit, min(300, len(data.fit)))
    probe_desc = supervision.ranker_rows(supervision.sentence_statuses(probe_rows, documents), options["policy"], seed)
    return {"train": _ranker_examples(train_desc, data.fit, documents),
            "validation": _ranker_examples(val_desc, data.inner, documents),
            "train_probe": _ranker_examples(probe_desc, data.fit, documents),
            "validation_groups": rationale_groups(data.inner, documents),
            "train_probe_groups": rationale_groups(probe_rows, documents),
            "held_groups": rationale_groups(data.held, documents),
            "mining": mining}


def example_identity(examples: list[WeightedExample]) -> str:
    return digest([[e.unit, e.label, round(e.weight, 6), e.source, e.text, e.pair] for e in examples])
