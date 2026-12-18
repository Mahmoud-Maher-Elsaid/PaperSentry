"""Integrity of the committed protocol artefacts against the real training pool (no text, no labels stored)."""

import json
from collections import defaultdict

import pytest
from papersentry_v3 import seal
from papersentry_v3.access import RESERVE, t1_all, training_pool
from papersentry_v3.paths import PROTOCOL, contained, read_json

from papersentry.utils.paths import json_lines, local


@pytest.fixture(scope="module")
def protocol():
    return {name: read_json(contained("protocol", f"{name}.json")) for name in ("groups", "folds_A", "folds_B")}


def _members(assignment):
    out = defaultdict(set)
    for item, root in assignment.items():
        out[root].add(int(item))
    return out


def test_folds_cover_the_pool_once_and_exclude_the_reserve(protocol):
    reserve = seal.sealed_ids(RESERVE)
    pool = {row["id"] for row in training_pool()}
    assert len(reserve) >= 100 and not reserve & pool
    assert pool | reserve == {row["id"] for row in t1_all()}
    for name in ("folds_A", "folds_B"):
        ids = {int(i) for i in protocol[name]["fold_of"]} | set(protocol[name]["excluded_reserve_overlap"])
        assert ids == pool
        assert protocol[name]["balance"]["label_balance_pass"] and protocol[name]["balance"]["group_integrity_pass"]
        assert protocol[name]["groups_digest"] == protocol["groups"]["digest"]


def test_groups_are_never_split(protocol):
    reserve = seal.sealed_ids(RESERVE)
    for name, groups in (("folds_A", "A"), ("folds_B", "B")):
        fold_of = {int(k): v for k, v in protocol[name]["fold_of"].items()}
        for members in _members(protocol["groups"][groups]["assignment"]).values():
            assert len({fold_of[i] for i in members if i in fold_of}) <= 1
            assert members <= reserve or not members & reserve


def test_a_groups_refine_b_groups(protocol):
    b = {int(k): v for k, v in protocol["groups"]["B"]["assignment"].items()}
    for members in _members(protocol["groups"]["A"]["assignment"]).values():
        assert len({b[i] for i in members}) == 1


def test_pubmed_seal_is_disjoint_from_previously_used_abstracts():
    entry = seal.registry()["pubmed-sealed-slice"]
    used = set()
    for path in ("data/processed/standard/pubmed_train.jsonl", "v2/runs/followup-01/data/pubmed_train.jsonl"):
        used |= {row["pmid"] for row in json_lines(local(path))}
    assert entry["count"] == len(set(entry["ids"])) == 5000 and not set(entry["ids"]) & used


def test_committed_protocol_files_hold_no_claim_text_or_labels():
    claims = [row["claim"] for row in t1_all()]
    for path in PROTOCOL.rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        assert not any(claim in text for claim in claims), path
        assert '"evidence"' not in text and '"sentences"' not in text, path
        if path.parent.name == "audits":
            assert '"claim_id"' not in text and '"left"' not in text and '"doc"' not in text, path
        assert isinstance(data, dict)
    audit = read_json(contained("protocol", "component_audit.json"))
    assert all("label_counts" not in c for k in "AB" for c in audit[k]["largest"])
