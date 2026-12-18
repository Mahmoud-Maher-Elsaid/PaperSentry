"""Fold-safe SciFact supervision descriptors (IDs and indices only; text is resolved at training time).

Sentence statuses (DECISION_LOG D-024):
  rationale              annotated rationale sentence                                   -> positive
  judged_non_rationale   sentence of a cited abstract annotated as containing no evidence -> negative
  unlabeled              unmarked sentence of an evidence abstract (rationales are minimal, not exhaustive)
  mined_unjudged         BM25 hit from another training-linked abstract (never annotated for this claim)

``unlabeled`` and ``mined_unjudged`` are never negatives by default. Only the B0 reference recipe opts into
V2's behaviour (both as low-weight negatives) so that V3 can reproduce V2 under the V3 protocol.
"""

import random
from collections import Counter
from dataclasses import asdict, dataclass

from papersentry_v2.inputs import HardMiner

from papersentry.data.schema import LABELS, linked_documents

RANKER_POLICIES = ("exclude_unlabeled", "v2_reference")


@dataclass(frozen=True)
class Sentence:
    claim_id: int
    doc: int
    index: int
    status: str


@dataclass(frozen=True)
class Pair:
    claim_id: int
    doc: int
    sentences: tuple[int, ...]
    label: int
    weight: float
    source: str


def sentence_statuses(rows: list[dict], documents: dict[int, dict]) -> list[Sentence]:
    out = []
    for row in rows:
        for doc in sorted(linked_documents(row)):
            gold = row["evidence"].get(str(doc), [])
            marked = {i for item in gold for i in item["sentences"]}
            for i in range(len(documents[doc]["abstract"])):
                status = "rationale" if i in marked else ("unlabeled" if gold else "judged_non_rationale")
                out.append(Sentence(row["id"], doc, i, status))
    return out


def mined_sentences(train_rows: list[dict], documents: dict[int, dict], held_out_rows: list[dict]) -> dict:
    """Mine with an index built from training-fold links only; log hits that are linked to held-out claims."""
    from papersentry.retrieval.index import BM25

    miner = HardMiner(train_rows, documents)
    held_out_docs = set().union(*(linked_documents(r) for r in held_out_rows)) if held_out_rows else set()
    found, counts = [], Counter()
    for row in train_rows:
        candidates, ambiguous = miner.candidates(row["claim"], linked_documents(row))
        counts["near_duplicate_skipped"] += ambiguous
        for doc in candidates:
            counts["mined_documents"] += 1
            counts["mined_documents_linked_to_held_out"] += doc in held_out_docs
            index = BM25(dict(enumerate(documents[doc]["abstract"])))
            for hit in index.search(row["claim"], min(2, len(documents[doc]["abstract"]))):
                if hit.score > 0:
                    found.append(Sentence(row["id"], doc, hit.doc_id, "mined_unjudged"))
    return {"sentences": found, "counts": dict(counts)}


def ranker_rows(sentences: list[Sentence], policy: str, seed: int) -> list[dict]:
    """Ranker supervision rows.

    exclude_unlabeled (V3 default, D-024): rationale -> positive (1.0); judged_non_rationale -> negative (1.0);
        unlabeled and mined sentences are never used.
    v2_reference (B0 only; mirrors papersentry_v2.inputs.scifact_supervision, D-030): rationale -> positive;
        per evidence abstract 4 sampled unmarked sentences -> negative (0.45); for claims without any evidence,
        4 sampled sentences per cited abstract -> negative (0.45); cited abstracts without evidence of a claim
        that has evidence elsewhere contribute no negatives; mined sentences -> negative (0.20).
    """
    if policy not in RANKER_POLICIES:
        raise ValueError(f"Unknown ranker policy {policy}.")
    rows, by_doc = [], {}
    for s in sentences:
        by_doc.setdefault((s.claim_id, s.doc), []).append(s)
    has_evidence = {s.claim_id for s in sentences if s.status == "rationale"}
    for (claim_id, _), items in sorted(by_doc.items()):
        rng = random.Random(seed + claim_id)
        statuses = {s.status for s in items}
        for s in items:
            if s.status == "rationale":
                rows.append(asdict(s) | {"label": 1, "weight": 1.0})
            elif s.status == "judged_non_rationale" and policy == "exclude_unlabeled":
                rows.append(asdict(s) | {"label": 0, "weight": 1.0})
            elif s.status == "mined_unjudged" and policy == "v2_reference":
                rows.append(asdict(s) | {"label": 0, "weight": 0.20})
        if policy == "v2_reference":
            if "rationale" in statuses:
                pool = [s for s in items if s.status == "unlabeled"]
            elif claim_id not in has_evidence and "judged_non_rationale" in statuses:
                pool = [s for s in items if s.status == "judged_non_rationale"]
            else:
                pool = []
            for s in rng.sample(pool, min(4, len(pool))):
                rows.append(asdict(s) | {"label": 0, "weight": 0.45})
    return rows


def verifier_pairs(rows: list[dict], documents: dict[int, dict], *, augment: bool, seed: int) -> list[Pair]:
    """Gold directional pairs and V2-style NEI pairs; augmentation only for training folds, never probes."""
    from papersentry.retrieval.index import BM25

    pairs = []
    for row in rows:
        rng = random.Random(seed + row["id"])
        for doc in sorted(linked_documents(row)):
            abstract = documents[doc]["abstract"]
            gold = row["evidence"].get(str(doc), [])
            marked = {i for item in gold for i in item["sentences"]}
            unmarked = sorted(set(range(len(abstract))) - marked)
            for item in gold:
                indices = tuple(item["sentences"])
                pairs.append(Pair(row["id"], doc, indices, LABELS.index(item["label"]), 1.0, "gold"))
                if augment and len(indices) < 3 and unmarked:
                    pairs.append(Pair(row["id"], doc, (*indices, rng.choice(unmarked)),
                                      LABELS.index(item["label"]), 0.55, "rationale_with_context"))
            if not row["evidence"] and unmarked:
                lexical = BM25({i: abstract[i] for i in unmarked})
                picked = tuple(hit.doc_id for hit in lexical.search(row["claim"], min(3, len(unmarked))))
                pairs.append(Pair(row["id"], doc, picked, 0, 0.65, "cited_evidence_absent"))
    return pairs


def inner_split(rows: list[dict], assignment: dict, labels: dict, fraction: float, seed: int) -> tuple[list, list]:
    """Group-disjoint inner slice of the training folds for early stopping, calibration and the probe."""
    from papersentry_v3.folds import reserve

    ids = {row["id"] for row in rows}
    chosen = set(reserve({i: assignment[i] for i in ids}, {i: labels[i] for i in ids}, fraction, seed))
    return [r for r in rows if r["id"] not in chosen], [r for r in rows if r["id"] in chosen]


def probes(fit_rows: list[dict], inner_rows: list[dict], documents: dict[int, dict], seed: int,
           sample: int = 300) -> dict:
    """Both probes are built exactly like validation: gold pairs and NEI pairs, no augmentation, no mining."""
    fit_sample = random.Random(seed).sample(fit_rows, min(sample, len(fit_rows)))
    return {"fit_probe": verifier_pairs(fit_sample, documents, augment=False, seed=seed),
            "inner_validation": verifier_pairs(inner_rows, documents, augment=False, seed=seed)}
