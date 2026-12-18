import copy
import csv

import pytest
import torch
from papersentry_v3 import ai_review, experiments, protocol, runs, stats, trainer
from papersentry_v3.paths import contained, read_json, sha256, write_json


def test_reconciliation_conservatively_handles_all_disagreements_and_item_10():
    assert ai_review._reconcile(1, "YES", "NO") == "UNSURE"
    assert ai_review._reconcile(1, "NO", "UNSURE") == "UNSURE"
    assert ai_review._reconcile(10, "YES", "YES") == "UNSURE"
    assert ai_review._reconcile(1, "YES", "YES") == "YES"
    assert ai_review._reconcile(1, "NO", "NO") == "NO"
    with pytest.raises(ValueError, match="Invalid AI verdict"):
        ai_review._reconcile(1, "YES", "MISSING")
    with pytest.raises(ValueError, match="exactly once"):
        ai_review._ordered([{"item_id": i} for i in range(49)] + [{"item_id": 0}])


def test_failed_ai_validation_precedes_any_fold_generation(monkeypatch):
    def fail_validation():
        raise ValueError("test invalid audit")

    monkeypatch.setattr(ai_review, "validate", fail_validation)
    monkeypatch.setattr(protocol, "_calculate_groups", lambda *a: pytest.fail("must validate before grouping"))
    with pytest.raises(ValueError, match="test invalid audit"):
        protocol.confirm_grouping(ai_assisted=True)


def test_private_final_csv_is_verified_against_the_complete_reconciliation(monkeypatch, scratch):
    final = scratch / "final.csv"
    monkeypatch.setattr(ai_review, "_private", lambda name: final)
    expected = [{"item_id": str(i), "final_ai_verdict": "UNSURE"} for i in range(50)]
    monkeypatch.setattr(ai_review, "_inputs", lambda: (expected, {"complete": True}, {"pairs": [(2, 3)]}))
    summary = ai_review.finalise()
    assert summary["final_ai_audit_sha256"] == sha256(final)
    assert ai_review.validate()[1] == [(2, 3)]
    with final.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[10]["final_ai_verdict"] = "YES"
    with final.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="differs"):
        ai_review.validate()
    with pytest.raises(ValueError, match="differs"):
        ai_review.finalise()


def test_fold_fingerprint_tampering_is_detected(monkeypatch):
    monkeypatch.setattr(protocol, "_check_confirmation", lambda record: None)
    groups = read_json(contained("protocol", "groups.json"))
    records = {name: read_json(contained("protocol", f"folds_{name}.json")) for name in ("A", "B")}
    invalid = copy.deepcopy(records)
    target = next(iter(invalid["A"]["fold_of"]))
    invalid["A"]["fold_of"][target] = (invalid["A"]["fold_of"][target] + 1) % invalid["A"]["folds"]
    with pytest.raises(ValueError, match="stale fold identity"):
        protocol.verify_folds(groups, invalid)


def test_incomplete_stale_unit_keeps_original_metadata_and_checkpoint(monkeypatch, scratch):
    unit = scratch / "prior-unit"
    monkeypatch.setattr(runs, "unit_dir", lambda *a: unit)
    monkeypatch.setattr(runs.retrieval, "index_signature", lambda: "index")
    metadata = unit / "unit.json"
    checkpoint = unit / "verifier" / "checkpoints" / "index.json"
    write_json(metadata, {"unit_key": "previous", "fold_identity": "previous"})
    write_json(checkpoint, {"signature": "previous"})
    snapshot = sha256(metadata), sha256(checkpoint)
    with pytest.raises(ValueError, match="stale"):
        runs.run_unit(experiments.resolve("E1"), 0, 231000814, torch.device("cpu"), "fp32")
    assert snapshot == (sha256(metadata), sha256(checkpoint))


def test_aggregation_refuses_even_consistently_stale_results(monkeypatch, scratch):
    monkeypatch.setattr(stats.protocol, "verify_folds", lambda: {})
    monkeypatch.setattr(stats, "unit_dir", lambda *a: scratch)
    write_json(scratch / "evaluation.json", {"fold_identity": "previous", "config_digest":
               experiments.resolve("E1")["digest"], "smoke": False})
    with pytest.raises(ValueError, match="stale fold"):
        stats._units("E1", [231000814])


def test_best_weight_hash_failure_is_checked_before_model_construction(monkeypatch, scratch):
    path = scratch / "weights.pt"
    path.write_bytes(b"original")
    write_json(scratch / "report.json", {"best_weights": {"file": path.name, "sha256": sha256(path)}})
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        trainer.load("verifier", scratch, torch.device("cpu"))
