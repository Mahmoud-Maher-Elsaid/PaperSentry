import pytest
from papersentry_v3 import access, audits, contradictions, gates, seal
from papersentry_v3.paths import approved
from papersentry_v3.runner import RunRecorder


def test_seal_requires_logged_unseal_and_records_repeats(isolated_seal):
    seal.register("demo-set", {"kind": "ids", "ids": [1, 2, 3], "count": 3})
    assert seal.sealed_ids("demo-set") == {1, 2, 3}
    with pytest.raises(seal.SealError):
        seal.register("demo-set", {"kind": "ids", "ids": [1, 2], "count": 2})
    with pytest.raises(seal.SealError):
        seal.unseal("demo-set", confirmatory=True, log_text="nothing logged")
    with pytest.raises(seal.SealError):
        seal.unseal("demo-set", confirmatory=False, log_text="CONFIRMATORY_UNSEAL: demo-set")
    seal.unseal("demo-set", confirmatory=True, log_text="CONFIRMATORY_UNSEAL: demo-set")
    with pytest.raises(seal.SealError, match="already opened"):
        seal.unseal("demo-set", confirmatory=True, log_text="CONFIRMATORY_UNSEAL: demo-set")
    seal.unseal("demo-set", confirmatory=True, log_text="CONFIRMATORY_UNSEAL: demo-set\nCONFIRMATORY_REPEAT: demo-set")


def test_exploratory_dev_is_refused_without_logged_approval():
    with pytest.raises(access.TierError):
        access.exploratory("scifact_dev", log_text="no approval here")
    with pytest.raises(access.TierError):
        access.exploratory("scifact_dev")  # the real decision log does not approve dev access


def test_generated_contradictions_need_a_completed_audit(isolated_audits):
    with pytest.raises(PermissionError):
        audits.usable_contradictions()


def test_contradiction_rules_are_transparent():
    out = dict(contradictions.candidates("Smoking is associated with higher lung cancer risk."))
    assert out["negate_auxiliary"] == "Smoking is not associated with higher lung cancer risk."
    assert out["antonym"] == "Smoking is associated with lower lung cancer risk."
    assert "negate_auxiliary" not in dict(contradictions.candidates("Smoking is not harmless."))


def test_audit_summary_detects_tampered_sheet(isolated_audits):
    audits.write_sheet("hard_negatives", [{"item_id": 0, "source": "unmarked_cited"},
                                          {"item_id": 1, "source": "mined_unjudged"}],
                       [{"item_id": 0, "claim": "c", "sentence": "s"}, {"item_id": 1, "claim": "c", "sentence": "t"}],
                       seed=1)
    sheet = isolated_audits / "private" / "hard_negatives.csv"
    text = sheet.read_text(encoding="utf-8").splitlines()
    sheet.write_text("\n".join([text[0], text[1].replace(",,", ",yes,", 1), text[2].replace(",,", ",no,", 1)]) + "\n",
                     encoding="utf-8")
    summary = audits.summarise("hard_negatives")
    assert summary["complete"] and summary["counts"] == {"yes": 1, "no": 1}
    assert summary["yes_rate_wilson95"] == audits.wilson(1, 2)
    sheet.write_text(text[0] + "\n" + text[2] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen manifest"):
        audits.summarise("hard_negatives")


def test_wilson_interval():
    low, high = audits.wilson(10, 100)
    assert low == pytest.approx(0.0552, abs=1e-4) and high == pytest.approx(0.1744, abs=1e-4)


def test_agent_optimisation_is_frozen_and_training_is_gated():
    ready = gates.readiness()
    assert ready["unmet_by_experiment"]["E14"][0].startswith("FROZEN")
    assert set(gates.CORE) <= set(gates.REQUIREMENTS["E1"])


def test_run_record_is_written_even_on_failure():
    with pytest.raises(RuntimeError):
        with RunRecorder("test-failure-record", {"x": 1}, {}) as record:
            raise RuntimeError("boom")
    from papersentry.utils.paths import read_json

    data = read_json(record.path)
    assert data["status"] == "failed" and "boom" in data["error"] and data["config_digest"]
    import shutil

    shutil.rmtree(record.path.parent)


def test_inline_mentions_are_not_approvals():
    prose = "Re-scoring requires a logged `EXPLORATORY_ACCESS: scifact_dev` decision.\nCONFIRMATORY_UNSEAL: x-y later"
    assert not approved("EXPLORATORY_ACCESS", "scifact_dev", prose)
    assert not approved("CONFIRMATORY_UNSEAL", "x", prose)
    assert approved("EXPLORATORY_ACCESS", "scifact_dev", "note\nEXPLORATORY_ACCESS: scifact_dev\r\nmore")
    assert not approved("EXPLORATORY_ACCESS", "scifact_dev", "EXPLORATORY_ACCESS: scifact_dev_extra")


def test_training_pool_fails_closed_without_reserve_seal(monkeypatch):
    monkeypatch.setattr(access, "sealed_ids", lambda name: set())
    with pytest.raises(access.TierError):
        access.training_pool()


def test_only_protocol_code_reads_the_unfiltered_pool():
    from pathlib import Path

    src = Path(access.__file__).parent
    callers = {p.name for p in src.glob("*.py") if "t1_all(" in p.read_text(encoding="utf-8")}
    assert callers <= {"access.py", "protocol.py"}


def test_approvals_in_code_blocks_or_comments_do_not_count():
    fenced = "```\nEXPLORATORY_ACCESS: scifact_dev\n```\n<!--\nCONFIRMATORY_UNSEAL: demo\n-->"
    assert not approved("EXPLORATORY_ACCESS", "scifact_dev", fenced)
    assert not approved("CONFIRMATORY_UNSEAL", "demo", fenced)
    assert approved("CONFIRMATORY_UNSEAL", "demo", fenced + "\nCONFIRMATORY_UNSEAL: demo\n")


def test_evaluation_only_datasets_never_train():
    from papersentry_v3 import assets

    assert not assets.training_allowed("healthver") and not assets.training_allowed("check-covid")
    assert assets.ledger()["healthver"]["status"] == "discrepancy"


def test_audit_manifest_detects_swapped_identifiers(isolated_audits):
    audits.write_sheet("contradictions", [{"item_id": 0, "claim_id": 5, "rule": "antonym"}],
                       [{"item_id": 0, "original_claim": "a", "generated_claim": "b"}], seed=1)
    manifest = (isolated_audits / "audits" / "contradictions.json").read_text(encoding="utf-8")
    assert "claim_id" not in manifest
    sheet = isolated_audits / "private" / "contradictions.csv"
    sheet.write_text(sheet.read_text(encoding="utf-8").replace("\n0,5,", "\n0,6,"), encoding="utf-8")
    with pytest.raises(ValueError, match="identifiers"):
        audits.summarise("contradictions")
