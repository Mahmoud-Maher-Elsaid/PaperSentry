"""Per-experiment readiness gates (DECISION_LOG D-013, D-021). Returns unmet conditions; empty means ready."""

from papersentry.utils.paths import read_json
from papersentry_v3 import assets, seal
from papersentry_v3.access import RESERVE
from papersentry_v3.paths import contained


def _json(*parts):
    path = contained(*parts)
    return read_json(path) if path.exists() else None


def _audit_complete(name: str) -> bool:
    summary = _json("protocol", "audits", f"{name}_summary.json")
    return bool(summary and summary["complete"])


def _asset_ok(name: str) -> bool:
    record = _json("protocol", "assets.json")
    return bool(record and record["assets"].get(name, {}).get("status", "").startswith("present"))


def conditions() -> dict[str, bool]:
    folds = {p: _json("protocol", f"folds_{p}.json") for p in ("A", "B")}
    selfcheck = _json("protocol", "scorer_selfcheck.json")
    return {
        "folds_A_final_and_balanced": bool(folds["A"] and folds["A"]["final"]
                                           and folds["A"]["balance"]["label_balance_pass"]
                                           and folds["A"]["balance"]["group_integrity_pass"]),
        "folds_B_final_and_intact": bool(folds["B"] and folds["B"]["final"]
                                         and folds["B"]["balance"]["group_integrity_pass"]),
        "grouping_audit_complete": _audit_complete("grouping"),
        "confirmatory_sealed": bool(seal.registry().get("scifact-open") or seal.registry().get(RESERVE)),
        "scorer_selfcheck_passed": bool(selfcheck and selfcheck["passed"]),
        "licence_scifact": assets.usable("scifact"),
        "licence_scibert": assets.usable("scibert"),
        "licence_minilm": assets.usable("minilm"),
        "asset_scibert": _asset_ok("scibert"),
        "hard_negative_audit_complete": _audit_complete("hard_negatives"),
        "contradiction_audit_complete": _audit_complete("contradictions"),
        "pubmed_sealed": bool(seal.registry().get("pubmed-sealed-slice")),
        "licence_pubmed_rct": assets.usable("pubmed-rct"),
        "asset_and_licence_pubmedbert": _asset_ok("pubmedbert") and assets.usable("pubmedbert"),
        "asset_and_licence_deberta": _asset_ok("deberta-v3-base") and assets.usable("deberta-v3-base"),
        "healthver_and_checkcovid_evaluation_only": not (assets.training_allowed("healthver")
                                                         or assets.training_allowed("check-covid")),
        "asset_healthver": _asset_ok("healthver"),
        "scifact_open_sealed_and_licensed": bool(seal.registry().get("scifact-open")) and assets.usable("scifact-open"),
    }


CORE = ("folds_A_final_and_balanced", "folds_B_final_and_intact", "grouping_audit_complete", "confirmatory_sealed",
        "scorer_selfcheck_passed", "licence_scifact", "licence_scibert", "licence_minilm", "asset_scibert")
REQUIREMENTS = {
    "E1": CORE, "E2": CORE, "E3": CORE,
    "E4": (*CORE, "contradiction_audit_complete"),
    "E5": (*CORE, "hard_negative_audit_complete"),
    "E9": (*CORE, "asset_and_licence_pubmedbert"),
    "E10": (*CORE, "asset_and_licence_deberta"),
    "P1": ("pubmed_sealed", "licence_pubmed_rct", "licence_scibert", "asset_scibert"),
    "C1": ("scifact_open_sealed_and_licensed",),
    "C2": ("asset_healthver", "healthver_and_checkcovid_evaluation_only"),
}
FROZEN = {"E14": "agent optimisation frozen until the core pipeline improves (DECISION_LOG D-008, D-018)"}


def readiness() -> dict:
    met = conditions()
    out = {name: [c for c in needs if not met[c]] for name, needs in REQUIREMENTS.items()}
    out |= {name: [f"FROZEN: {reason}"] for name, reason in FROZEN.items()}
    return {"conditions": met, "unmet_by_experiment": out}
