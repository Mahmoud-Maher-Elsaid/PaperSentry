"""Train and calibrate on frozen fit/selection splits, with isolated exploratory reuse."""

import logging
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score

from papersentry.data.prepare import component_ids
from papersentry.data.schema import LABELS, ROLES, claim_label, corpus, linked_documents
from papersentry.evaluation.metrics import classification, grouped_bootstrap, temperature_fit, verification
from papersentry.models.examples import Example, role_examples
from papersentry.utils.paths import json_lines, read_json, sha256, write_json, write_lines
from papersentry.utils.runtime import hardware
from papersentry_v2 import attribution
from papersentry_v2.budget import BudgetExpired, TrainingBudget, deadline
from papersentry_v2.context import EXPLORATORY, JOBS, baseline, contained, verified
from papersentry_v2.inputs import evidence_span, existing_assets, scifact_supervision
from papersentry_v2.policy import Candidates, Policy, audit, build_index, select_policy
from papersentry_v2.training import TASK_LABELS, checkpoint_for, fit, restore

LOGGER = logging.getLogger(__name__)
# Same subset as STANDARD's verification_document_disjoint: validation claims also shaped V2 (checkpoint choice,
# temperatures and policy gates), so their documents count as seen.
DISJOINT_DEFINITION = "final claims whose cited and evidence documents occur in no training or validation claim"


def document_disjoint(final_rows: list[dict], seen_rows: list[dict]) -> list[int]:
    seen = set().union(*(linked_documents(row) for row in seen_rows))
    return [i for i, row in enumerate(final_rows) if not linked_documents(row) & seen]


def _rows(manifest: dict, name: str) -> list[dict]:
    return json_lines(verified(manifest["files"][name]))


def _corpus(manifest: dict) -> dict[int, dict]:
    return corpus(verified(manifest["files"]["corpus"]))


def _scifact(manifest: dict, train_only: bool = False) -> tuple[dict, list[dict], dict]:
    documents = _corpus(manifest)
    rows = _rows(manifest, "scifact_train" if train_only else "scifact_validation")
    examples = scifact_supervision(rows, documents, manifest["config"]["seed"] + int(not train_only),
                                   training=train_only)
    return documents, rows, examples


def _jobs(manifest: dict) -> tuple[str, ...]:
    return JOBS[:2] if manifest["scifact_only"] else JOBS


def _best(folder, manifest) -> dict:
    return {job: checkpoint_for(folder, manifest, job).metadata().get("best") for job in _jobs(manifest)}


def _guard_cutoff(text: str):
    stop = deadline(text)

    def guard() -> None:
        if datetime.now(UTC) >= stop:
            raise BudgetExpired("The wall-clock cutoff was reached.")

    return guard


def _training_unlocked(folder):
    if contained(folder, "exploratory_started.json").exists():
        raise ValueError("This run has accessed the official final split. Keep it frozen.")


def train(folder, manifest: dict, minutes: float, stop_at: str, task: str = "all") -> dict:
    _training_unlocked(folder)
    if contained(folder, "selection.json").exists():
        raise ValueError("V2 policy and checkpoints have been frozen. Use a separate run ID to fit again.")
    jobs = [job for job in _jobs(manifest) if task == "all" or (job == "pubmed") == (task == "pubmed")]
    if not jobs:
        raise ValueError("Requested task was not prepared for this V2 run.")
    budget = TrainingBudget(contained(folder, "training_budget.json"), minutes, stop_at)
    summaries = {}
    try:
        budget.guard()
        budget.record(force=True)
        existing_assets(manifest)
        if not torch.cuda.is_available():
            raise RuntimeError("The V2 operator training command requires the existing CUDA environment.")
        device = torch.device("cuda")
        write_json(contained(folder, "hardware.json"), hardware())
        training = validation = None
        if any(job != "pubmed" for job in jobs):
            documents, train_rows, training = _scifact(manifest, train_only=True)
            val_rows = _rows(manifest, "scifact_validation")
            validation = scifact_supervision(val_rows, documents, manifest["config"]["seed"] + 1, training=False)
            write_json(contained(folder, "training", "scifact-data.json"), {
                "fit_claim_labels": dict(Counter(map(claim_label, train_rows))),
                "validation_claim_labels": dict(Counter(map(claim_label, val_rows))),
                "mining": training["mining"],
                "fit_supervision_sources": {job: dict(Counter(row.source for row in training[job]))
                                            for job in JOBS[:2]},
            })
        initial_remaining = budget.remaining()
        if initial_remaining <= 0:
            raise BudgetExpired("Budget expired before fitting.")
        share = {"verifier": 0.12, "ranker": 0.18}
        for job in jobs:
            if budget.remaining() <= 0:
                break
            if job == "pubmed":
                train_rows = role_examples(_rows(manifest, "pubmed_train"))
                sel_rows = role_examples(_rows(manifest, "pubmed_validation"))
            else:
                train_rows, sel_rows = training[job], validation[job]
            phase = budget.phase(initial_remaining * share[job] if "pubmed" in jobs and job in share else None)
            summaries[job] = fit(folder, manifest, job, train_rows, sel_rows, phase, device)
    finally:
        budget.record(force=True)
    return {"jobs": {job: {key: val for key, val in state.items() if key != "history"}
                     | {"completed_epochs": len(state["history"])} for job, state in summaries.items()},
            "elapsed_training_seconds": budget.spent, "remaining_training_seconds": max(0.0, budget.remaining()),
            "checkpoint_coverage": {job: bool(ref) for job, ref in _best(folder, manifest).items()}}


def _selection(folder, manifest) -> dict:
    selection = read_json(contained(folder, "selection.json"))
    if selection["signature"] != manifest["signature"] or selection["checkpoints"] != _best(folder, manifest):
        raise ValueError("Frozen V2 policy and best checkpoint references disagree.")
    return selection


def calibrate(folder, manifest: dict, stop_at: str) -> dict:
    _training_unlocked(folder)
    output = contained(folder, "selection.json")
    if output.exists():
        return _selection(folder, manifest)
    guard = _guard_cutoff(stop_at)
    guard()
    existing_assets(manifest)
    best = _best(folder, manifest)
    if any(not ref for ref in best.values()):
        raise ValueError("Complete at least one validation-scored epoch for every prepared task.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    documents, rows, examples = _scifact(manifest)
    models, temperatures, diagnostics = {}, {}, {}
    for job in best:
        guard()
        model = restore(folder, manifest, job, device)
        val = role_examples(_rows(manifest, "pubmed_validation")) if job == "pubmed" else examples[job]
        # Microbatch the calibration pass so the absolute cutoff remains observable.
        raw = []
        for start in range(0, len(val), model.batch * 8):
            guard()
            raw.append(model.logits(val[start:start + model.batch * 8]))
        raw = np.concatenate(raw)
        y = [example.label for example in val]
        temperature = temperature_fit(raw, y)
        temperatures[job] = temperature
        diagnostics[job] = {
            "uncalibrated": classification(y, softmax(raw, axis=1), TASK_LABELS[job]),
            "calibrated": classification(y, softmax(raw / temperature, axis=1), TASK_LABELS[job]),
        }
        model.temperature = temperature
        if job != "pubmed":
            models[job] = model
        del model
    index = build_index(folder, manifest, documents, device, guard)
    budget = manifest["config"]["agent_budget"]
    providers = [Candidates(row["claim"], documents, index, models["ranker"], models["verifier"], budget, guard)
                 for row in rows]
    policy, metrics = select_policy(rows, providers, budget, guard)
    chosen = {"signature": manifest["signature"], "calibration_split": "STANDARD internal validation",
              "validation_diagnostics": diagnostics, "temperatures": temperatures, "policy": asdict(policy),
              "policy_selection": metrics, "checkpoints": best}
    write_json(output, chosen)
    return chosen


def explain_validation(folder, manifest: dict, claim_id: int | None) -> dict:
    selected = _selection(folder, manifest)
    existing_assets(manifest)
    rows = _rows(manifest, "scifact_validation")
    choices = [row for row in rows if row["evidence"] and (claim_id is None or row["id"] == claim_id)]
    if not choices:
        raise ValueError("Choose an internal validation claim with an annotated rationale.")
    row = choices[0]
    documents = _corpus(manifest)
    doc_id = min(map(int, row["evidence"]))
    indices = row["evidence"][str(doc_id)][0]["sentences"]
    model = restore(folder, manifest, "verifier", torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                    selected["temperatures"]["verifier"])
    example = Example(row["claim"], 0, str(row["id"]), pair=evidence_span(documents[doc_id], indices))
    result = attribution.explain(model, example) | {
        "claim_id": row["id"], "document_id": doc_id, "sentence_indices": indices,
        "split": "internal validation, oracle rationale supplied", "signature": manifest["signature"],
        "checkpoint": selected["checkpoints"]["verifier"],
    }
    write_json(contained(folder, "explanations", f"validation-{row['id']}.json"), result)
    return result


def _macro(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def evaluate_exploratory(folder, manifest: dict, stop_at: str) -> dict:
    """Evaluate frozen checkpoints on the reused final populations in a dedicated output tree."""
    selection = _selection(folder, manifest)
    output = contained(folder, "exploratory_results.json")
    if output.exists():
        result = read_json(output)
        if (result["signature"] != manifest["signature"] or result["selection_sha256"] !=
                sha256(contained(folder, "selection.json"))):
            raise ValueError("Existing exploratory results do not match selection.")
        for name, expected in result["predictions"].items():
            if sha256(contained(folder, "predictions", name)) != expected:
                raise ValueError(f"Exploratory prediction file has changed: {name}")
        return result
    guard = _guard_cutoff(stop_at)
    guard()
    existing_assets(manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lock = {"signature": manifest["signature"], "selection_sha256": sha256(contained(folder, "selection.json")),
            "classification": EXPLORATORY}
    marker = contained(folder, "exploratory_started.json")
    if marker.exists() and read_json(marker) != lock:
        raise ValueError("The exploratory access marker belongs to a different model selection.")
    write_json(marker, lock)
    result = lock | {"official_test_gold_available": False, "standard": manifest["standard"]}
    if "pubmed" in selection["checkpoints"]:
        roles = role_examples(_rows(manifest, "pubmed_final"))
        predictor = restore(folder, manifest, "pubmed", device, selection["temperatures"]["pubmed"])
        output_parts = []
        for start in range(0, len(roles), predictor.batch * 8):
            guard()
            output_parts.append(predictor.probabilities(roles[start:start + predictor.batch * 8]))
        probabilities = np.concatenate(output_parts)
        result["pubmed"] = classification([row.label for row in roles], probabilities, ROLES)
        write_lines(contained(folder, "predictions", "exploratory_pubmed.jsonl"), [
            {"pmid": row.unit, "label": ROLES[row.label], "predicted_label": ROLES[int(p.argmax())],
             "probabilities": p.tolist()} for row, p in zip(roles, probabilities, strict=True)
        ])
        del predictor
    claims = _rows(manifest, "scifact_final")
    documents = _corpus(manifest)
    index = build_index(folder, manifest, documents, device, guard)
    rank = restore(folder, manifest, "ranker", device, selection["temperatures"]["ranker"])
    verifier = restore(folder, manifest, "verifier", device, selection["temperatures"]["verifier"])
    policy, budget = Policy(**selection["policy"]), manifest["config"]["agent_budget"]
    agent, single = [], []
    for claim in claims:
        guard()
        for adaptive, storage in ((False, single), (True, agent)):
            provider = Candidates(claim["claim"], documents, index, rank, verifier, budget, guard)
            storage.append(audit(provider, policy, budget, agentic=adaptive))
    fresh = document_disjoint(claims, _rows(manifest, "scifact_train") + _rows(manifest, "scifact_validation"))
    comparison = None
    completed, _, _ = baseline()
    v1_record = completed.get("predictions", {}).get("scifact.jsonl")
    if v1_record:
        path = verified({"path": "artifacts/predictions/standard/scifact.jsonl", "sha256": v1_record})
        original = {row["claim_id"]: row["conditions"]["agent"]["label"] for row in json_lines(path)}
        indices = [i for i, row in enumerate(claims) if claim_label(row) != "MIXED"]
        y = np.array([claim_label(claims[i]) for i in indices])
        a = np.array([agent[i]["label"] for i in indices])
        b = np.array([original[claims[i]["id"]] for i in indices])
        group = component_ids(claims)
        comparison = grouped_bootstrap(
            [group[claims[i]["id"]] for i in indices], lambda idx: _macro(y[idx], a[idx]),
            lambda idx: _macro(y[idx], b[idx]), 500, manifest["config"]["seed"],
        ) | {"point_delta_claim_macro_f1": float(_macro(y, a) - _macro(y, b)), "interpretation": EXPLORATORY}
    result["scifact"] = {
        "agent": verification(claims, agent), "single_pass": verification(claims, single),
        "document_disjoint_sensitivity": {
            "definition": DISJOINT_DEFINITION, "n_claims": len(fresh), "n_total": len(claims),
            "agent": verification([claims[i] for i in fresh], [agent[i] for i in fresh]),
            "single_pass": verification([claims[i] for i in fresh], [single[i] for i in fresh]),
        } if fresh else None,
        "paired_vs_standard_agent": comparison,
    }
    write_lines(contained(folder, "predictions", "exploratory_scifact.jsonl"), [
        {"claim_id": row["id"], "gold_label": claim_label(row), "agent": a, "single_pass": s}
        for row, a, s in zip(claims, agent, single, strict=True)
    ])
    result["predictions"] = {
        name: sha256(contained(folder, "predictions", name))
        for name in ("exploratory_pubmed.jsonl", "exploratory_scifact.jsonl")
        if contained(folder, "predictions", name).exists()
    }
    write_json(output, result)
    return result
