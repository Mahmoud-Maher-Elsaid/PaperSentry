from collections import Counter

from papersentry_v3 import supervision


def _data():
    documents = {
        1: {"title": "Alpha trial", "abstract": ["alpha lowers risk", "methods text", "alpha outcome detail"]},
        2: {"title": "Beta cohort", "abstract": ["beta raises risk", "beta background"]},
        3: {"title": "Alpha follow-up", "abstract": ["alpha risk lowered again", "unrelated"]},
        9: {"title": "Held out", "abstract": ["alpha risk held-out evidence", "other"]},
    }
    rows = [
        {"id": 1, "claim": "alpha lowers risk", "cited_doc_ids": [1, 2],
         "evidence": {"1": [{"label": "SUPPORT", "sentences": [0]}]}},
        {"id": 2, "claim": "beta raises risk", "cited_doc_ids": [2], "evidence": {}},
        {"id": 3, "claim": "alpha risk follow up", "cited_doc_ids": [3],
         "evidence": {"3": [{"label": "CONTRADICT", "sentences": [0]}]}},
    ]
    held = [{"id": 4, "claim": "alpha risk", "cited_doc_ids": [9], "evidence": {"9": [{"label": "SUPPORT",
                                                                                        "sentences": [0]}]}}]
    return rows, held, documents


def test_statuses_distinguish_unlabeled_from_judged_negatives():
    rows, _, documents = _data()
    statuses = {(s.claim_id, s.doc, s.index): s.status for s in supervision.sentence_statuses(rows, documents)}
    assert statuses[(1, 1, 0)] == "rationale"
    assert statuses[(1, 1, 1)] == "unlabeled"
    assert statuses[(1, 2, 0)] == "judged_non_rationale"
    assert statuses[(2, 2, 1)] == "judged_non_rationale"


def test_unlabeled_and_mined_are_not_negatives_by_default():
    rows, held, documents = _data()
    sentences = supervision.sentence_statuses(rows, documents)
    sentences += supervision.mined_sentences(rows, documents, held)["sentences"]
    default = supervision.ranker_rows(sentences, "exclude_unlabeled", 0)
    assert {r["status"] for r in default} == {"rationale", "judged_non_rationale"}
    reference = supervision.ranker_rows(sentences, "v2_reference", 0)
    assert Counter(r["status"] for r in reference)["unlabeled"] > 0


def test_mining_index_uses_training_fold_links_only():
    rows, held, documents = _data()
    mined = supervision.mined_sentences(rows, documents, held)
    assert all(s.doc != 9 for s in mined["sentences"])
    assert mined["counts"]["mined_documents_linked_to_held_out"] == 0


def test_probes_match_validation_construction():
    rows, _, documents = _data()
    probes = supervision.probes(rows[:2], rows[2:], documents, 0)
    sources = {p.source for pairs in probes.values() for p in pairs}
    assert "rationale_with_context" not in sources
    augmented = supervision.verifier_pairs(rows, documents, augment=True, seed=0)
    assert "rationale_with_context" in {p.source for p in augmented}
