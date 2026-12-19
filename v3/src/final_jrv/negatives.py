"""Fold-safe retrieval-mined NEI pools and the per-epoch sampler.

The retriever is the frozen STANDARD hybrid (BM25 + off-the-shelf MiniLM, RRF): it uses no labels and was never
fine-tuned, so mining for fold f cannot see fold f's inner-validation, outer-test or reserve labels. Mining queries
use only the fold's fit claims. Mined pairs are UNJUDGED: they are NEI under the official metric (any non-NEI
prediction on a non-gold abstract is a false positive) but may hide unannotated evidence, so they get label
smoothing and a lower rationale weight. Annotated NEI (cited, judged evidence-absent) pairs are kept separate.
Abstracts linked to any claim of the same Protocol A group, and near-duplicates of linked abstracts, are excluded
(the V3 E2 realistic_nei rule, independent review finding A4).
"""

import random

from papersentry_v3.data import _near_duplicate

from final_jrv.data import LABEL_INDEX, Pair
from papersentry.data.schema import linked_documents


def mined_pools(rows: list[dict], documents: dict, pools: dict, assignment: dict, depth: int = 20) -> tuple[dict, dict]:
    family: dict = {}
    for row in rows:
        family.setdefault(assignment[row["id"]], set()).update(linked_documents(row))
    out, counts = {}, {"candidates": 0, "linked": 0, "group_linked": 0, "near_duplicate": 0, "kept": 0}
    for row in rows:
        own = linked_documents(row)
        kept = []
        for doc in pools[row["id"]][:depth]:
            counts["candidates"] += 1
            if doc in own:
                counts["linked"] += 1
            elif doc in family[assignment[row["id"]]]:
                counts["group_linked"] += 1
            elif _near_duplicate(doc, own, documents):
                counts["near_duplicate"] += 1
            else:
                kept.append(doc)
        counts["kept"] += len(kept)
        out[row["id"]] = kept
    return out, counts


def sample_epoch(pools: dict, n_neg: int, seed: int, epoch: int) -> list[Pair]:
    """Half the top-ranked mined abstracts (those that reach the verifier at inference), half random from the rest."""
    rng = random.Random(f"{seed}:{epoch}")
    pairs = []
    for claim_id in sorted(pools):
        pool = pools[claim_id]
        top_n = (n_neg + 1) // 2
        chosen = pool[:top_n]
        rest = pool[top_n:]
        chosen = chosen + rng.sample(rest, min(n_neg - len(chosen), len(rest)))
        pairs += [Pair(claim_id, doc, LABEL_INDEX["NEI"], "mined_nei", []) for doc in chosen]
    return pairs
