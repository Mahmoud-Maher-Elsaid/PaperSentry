import shutil
from pathlib import Path

import pytest
from papersentry_v3 import audits, seal
from papersentry_v3.paths import contained


@pytest.fixture
def scratch():
    """A throw-away area inside v3/.cache, so tests never touch committed protocol files."""
    path = contained(".cache", "test-scratch")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def isolated_seal(scratch, monkeypatch):
    monkeypatch.setattr(seal, "REGISTRY", ".cache/test-scratch/sealed.json")
    monkeypatch.setattr(seal, "ACCESS", ".cache/test-scratch/access")
    return scratch


@pytest.fixture
def isolated_audits(scratch, monkeypatch):
    monkeypatch.setattr(audits, "PRIVATE_AUDITS", scratch / "private")
    monkeypatch.setattr(audits, "contained", lambda *parts: scratch.joinpath(*parts[1:]) if parts[0] == "protocol"
                        else contained(*parts))
    return scratch


# D-060: tests that need unpublished local data (datasets, model snapshots, the project venv) are skipped with the
# reason "requires local data: <path>" when that data is absent, e.g. in a fresh public clone. With the data present
# nothing changes: the marks are no-ops, and no test body or expected value is altered.
_ROOT = Path(__file__).resolve().parents[2]
_SCIFACT = ("data/processed/standard/scifact_train.jsonl", "data/processed/standard/scifact_validation.jsonl",
            "data/raw/scifact/corpus.jsonl")
_MODELS = ("models/assets.json",)
_PUBMED = ("data/processed/standard/pubmed_train.jsonl", "v2/runs/followup-01/data/pubmed_train.jsonl")
_VENV = (".venv",)
LOCAL_DATA = {
    "test_final_jrv.py": {
        **{name: _SCIFACT + _MODELS for name in (
            "test_sep_indices_and_windows", "test_rationale_targets_align_with_windows", "test_resume_after_stop",
            "test_tiny_overfit", "test_window_labelling_rules", "test_no_gold_rationale_lost_on_development_data",
            "test_miniature_dry_run_all_stages")},
        **{name: _SCIFACT for name in (
            "test_mined_negatives_never_gold_and_fold_safe", "test_judged_and_mined_negatives_are_distinct",
            "test_split_disjointness_all_folds", "test_e1_cal_poisoned_outer_labels")},
        "test_kernelspec_is_project_local_and_uses_venv": _VENV,
    },
    "test_ai_grouping.py": {name: _SCIFACT for name in (
        "test_fold_fingerprint_tampering_is_detected", "test_incomplete_stale_unit_keeps_original_metadata_and_checkpoint",
        "test_aggregation_refuses_even_consistently_stale_results")},
    "test_protocol_artifacts.py": {
        "test_folds_cover_the_pool_once_and_exclude_the_reserve": _SCIFACT,
        "test_committed_protocol_files_hold_no_claim_text_or_labels": _SCIFACT,
        "test_pubmed_seal_is_disjoint_from_previously_used_abstracts": _PUBMED,
    },
    "test_training_data.py": {name: _SCIFACT for name in (
        "test_fold_partitions_are_disjoint_and_exclude_the_reserve", "test_supervision_uses_only_the_right_claims",
        "test_exclude_unlabeled_never_trains_on_unlabeled_or_mined", "test_v2_reference_ranker_policy_matches_v2_categories",
        "test_realistic_nei_skips_linked_and_near_duplicate_documents",
        "test_verified_contradictions_need_a_completed_human_audit", "test_group_members_gold_evidence_is_never_retrieved_nei",
        "test_reuse_refuses_a_component_trained_on_other_data", "test_finished_units_are_never_silently_reused_or_overwritten")},
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        needs = LOCAL_DATA.get(item.path.name, {}).get(item.originalname)
        missing = [rel for rel in needs or () if not (_ROOT / rel).exists()]
        if missing:
            item.add_marker(pytest.mark.skip(reason="requires local data: " + ", ".join(missing)))
