"""Train-only fitting, locked model selection, and final experiment orchestration."""

import hashlib
import json
import logging
import time
from collections import defaultdict
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

from papersentry.agents.workflow import Budget, audit, decision
from papersentry.data.prepare import component_ids, verified_manifest
from papersentry.data.schema import LABELS, ROLES, claim_label, corpus, linked_documents, words
from papersentry.evaluation.metrics import (
    classification,
    grouped_bootstrap,
    ranking_metrics,
    temperature_fit,
    threshold_fit,
    verification,
)
from papersentry.explainability.attribution import explain
from papersentry.models.classical import LogisticBaseline
from papersentry.models.examples import Example, evidence_text, role_examples, scifact_examples
from papersentry.models.neural import NeuralPredictor, build_model, device_for, vocabulary
from papersentry.retrieval.evidence import ClaimScorer, DocumentEvidence, SentenceHit
from papersentry.retrieval.index import BM25, DenseIndex, HybridIndex
from papersentry.training.checkpoint import Checkpoints
from papersentry.training.engine import fit
from papersentry.utils.paths import (
    atomic_bytes,
    json_lines,
    local,
    read_json,
    sha256,
    write_json,
    write_lines,
)
from papersentry.utils.runtime import assets, hardware, seed_all

LOGGER = logging.getLogger(__name__)
ROLE_MODELS = ("tfidf", "bilstm_context", "bilstm_target", "scibert_context", "scibert_target")
PAIR_MODELS = ("classical", "verifier", "ranker")
# Single pass that may read as many abstracts as the agent's ceiling. It separates the effect of the
# adaptive follow-up policy from the effect of simply assessing more documents.
MATCHED_BUDGET = Budget(initial_docs=Budget().max_docs, max_docs=Budget().max_docs,
                        candidate_pool=Budget().max_docs)


def training_config(config: dict, kind: str) -> dict:
    """Apply the profile's per-family epoch budget; validation early stopping still governs selection."""
    return config | {"epochs": config.get("epochs_by_kind", {}).get(kind, config["epochs"])}


def document_disjoint(final_rows: list[dict], training_rows: list[dict]) -> list[int]:
    """Indices of final claims whose linked corpus documents never occur in any training claim.

    Official SciFact train and development contain claim variants (for example negations) that
    cite the same abstract. Metrics on this subset bound the influence of that transductive overlap.
    """
    seen = set().union(*(linked_documents(row) for row in training_rows))
    return [i for i, row in enumerate(final_rows) if not linked_documents(row) & seen]


def _signature(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sources() -> dict:
    root = local("src", "papersentry")
    return {file.relative_to(root).as_posix(): sha256(file)
            for file in sorted(root.rglob("*.py")) if file.name not in {"report.py", "figures.py", "__main__.py"}}


def run_context(profile: str, config: dict) -> dict:
    """Bind model artifacts to input files, code, configuration and model revisions."""
    manifest, paths = verified_manifest(profile, config)
    available = assets(verify=True)
    signature = _signature({"config": config, "profile": profile, "data": manifest["files"],
                            "assets": available, "sources": _sources()})
    root = local("artifacts")
    folders = {key: local(root, key, profile) for key in ("checkpoints", "metrics", "figures", "predictions", "logs")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    return {
        "config": config, "profile": profile, "manifest": manifest, "paths": paths, "assets": available,
        "signature": signature, "device": device_for(), "folders": folders,
    }


def _locked(ctx: dict) -> dict:
    path = ctx["folders"]["metrics"] / "selection.json"
    if not path.exists():
        raise FileNotFoundError("No frozen model selection exists. Run the train command first.")
    result = read_json(path)
    if result["signature"] != ctx["signature"]:
        raise ValueError("Model-selection metadata differs from current code, data, or configuration")
    for name, record in result["models"].items():
        if record.get("neural"):
            index = Checkpoints(ctx["folders"]["checkpoints"] / name, record["signature"]).metadata()
            if index.get("best") != record["checkpoint"]:
                raise ValueError(f"Selected checkpoint changed after validation: {name}")
    return result


class CalibratedClassical:
    def __init__(self, model: LogisticBaseline, temperature: float):
        self.model = model
        self.temperature = temperature

    def probabilities(self, rows: list[Example]) -> np.ndarray:
        return softmax(np.log(self.model.probabilities(rows).clip(1e-15, 1)) / self.temperature, axis=1)

    @property
    def parameters(self) -> int:
        return self.model.parameters


def train(profile: str, config: dict) -> dict:
    ctx = run_context(profile, config)
    if profile != "smoke" and ctx["device"].type != "cuda":
        raise RuntimeError("STANDARD and EXTENDED require a CUDA-enabled local PyTorch installation.")
    paths, folders = ctx["paths"], ctx["folders"]
    selection_path = folders["metrics"] / "selection.json"
    if selection_path.is_file():
        return _locked(ctx)
    train_roles, val_roles = [role_examples(json_lines(paths[f"pubmed_{split}"])) for split in ("train", "validation")]
    documents = corpus(paths["corpus"])
    train_pairs, train_rank = scifact_examples(json_lines(paths["scifact_train"]), documents, config["seed"])
    val_pairs, val_rank = scifact_examples(json_lines(paths["scifact_validation"]), documents, config["seed"] + 1)
    spec_vocab = vocabulary(train_roles)
    model_definitions = {
        "tfidf": (train_roles, val_roles, ROLES, None, False),
        "bilstm_context": (train_roles, val_roles, ROLES, "bilstm", True),
        "bilstm_target": (train_roles, val_roles, ROLES, "bilstm", False),
        "scibert_context": (train_roles, val_roles, ROLES, "roles", True),
        "scibert_target": (train_roles, val_roles, ROLES, "roles", False),
        "classical": (train_pairs, val_pairs, LABELS, None, False),
        "verifier": (train_pairs, val_pairs, LABELS, "verification", False),
        "ranker": (train_rank, val_rank, ("IRRELEVANT", "RELEVANT"), "ranking", False),
    }
    records = {}
    for name, (fit_rows, val_rows, labels, kind, contextual) in model_definitions.items():
        LOGGER.info("Fitting %s with %s training and %s validation examples", name, len(fit_rows), len(val_rows))
        seed_all(config["seed"])
        truth = [row.label for row in val_rows]
        folder = folders["checkpoints"] / name
        history = []
        started = time.perf_counter()
        if kind is None:
            classical = LogisticBaseline(name == "classical", config["seed"], len(labels))
            classical.fit(fit_rows)
            duration = time.perf_counter() - started
            raw = np.log(classical.probabilities(val_rows).clip(1e-15, 1))
            buffer = BytesIO()
            joblib.dump(classical, buffer, compress=3)
            path = folder / "baseline.joblib"
            atomic_bytes(path, buffer.getvalue())
            record = {"neural": False, "model_sha256": sha256(path), "parameters": classical.parameters,
                      "training_seconds": duration}
        else:
            spec = {"kind": kind, "classes": len(labels), "max_length": config["max_length"],
                    "contextual": contextual}
            if kind == "bilstm":
                spec["vocab"] = spec_vocab
            signature = _signature({"run": ctx["signature"], "name": name, "model": spec})
            checkpoint = Checkpoints(folder, signature)
            model, collator = build_model(spec, ctx["assets"]["scientific"]["path"])
            rate = 0.001 if kind == "bilstm" else 0.00002
            predictor, history = fit(model, collator, fit_rows, val_rows, training_config(config, kind),
                                     checkpoint, ctx["device"], len(labels), rate)
            raw = predictor.logits(val_rows)
            record = {
                "neural": True, "signature": signature, "spec": spec, "checkpoint": checkpoint.metadata()["best"],
                "parameters": predictor.parameters, "history": history,
                "training_seconds": sum(row["training_seconds"] for row in history),
            }
            del model, predictor
        temperature = temperature_fit(raw, truth)
        probabilities = softmax(raw / temperature, axis=1)
        record["temperature"] = temperature
        record["threshold"] = threshold_fit(truth, probabilities) if name in {"classical", "verifier"} else 0.0
        record["validation"] = classification(truth, probabilities, labels)
        records[name] = record
    result = {"schema": 1, "signature": ctx["signature"], "profile": profile, "config": config,
              "hardware": hardware(), "models": records}
    write_json(selection_path, result)
    return result


def _model(ctx: dict, selection: dict, name: str):
    record = selection["models"][name]
    folder = ctx["folders"]["checkpoints"] / name
    if not record["neural"]:
        path = local(folder, "baseline.joblib")
        if sha256(path) != record["model_sha256"]:
            raise ValueError(f"Unverified baseline serialization: {name}")
        return CalibratedClassical(joblib.load(path), record["temperature"])
    model, collator = build_model(record["spec"], ctx["assets"]["scientific"]["path"])
    checkpoint = Checkpoints(folder, record["signature"])
    state = checkpoint.load("best")
    if state is None:
        raise ValueError(f"Missing selected checkpoint for {name}")
    model.load_state_dict(state["model"])
    return NeuralPredictor(model, collator, ctx["device"], ctx["config"]["batch"], record["temperature"])


def _index(ctx: dict, documents: dict) -> HybridIndex:
    texts = {doc: " ".join([row["title"], *row["abstract"]]) for doc, row in documents.items()}
    dense = ctx["assets"]["dense"]
    signature = _signature({"file": ctx["manifest"]["files"]["corpus"]["sha256"],
                            "dense": dense, "pooling": "masked_mean_l2_at_256"})
    dense_index = DenseIndex(texts, dense["path"], ctx["device"], ctx["folders"]["checkpoints"],
                             signature, ctx["config"]["batch"] * 2)
    return HybridIndex(BM25(texts), dense_index)


def demo_runtime(profile: str, config: dict) -> tuple[dict, Callable]:
    ctx = run_context(profile, config)
    selection = _locked(ctx)
    documents = corpus(ctx["paths"]["corpus"])
    index = _index(ctx, documents)
    ranker = _model(ctx, selection, "ranker")
    verifier = _model(ctx, selection, "verifier")

    def verify_claim(claim: str, agentic: bool = True) -> dict:
        scorer = ClaimScorer(claim, documents, ranker, verifier)
        result = audit(claim, index, scorer, selection["models"]["verifier"]["threshold"], agentic=agentic)
        return result | {"profile": profile, "experiment_signature": ctx["signature"],
                         "corpus_sha256": ctx["manifest"]["files"]["corpus"]["sha256"]}

    return selection, verify_claim


def _score(truth, pred, labels):
    return f1_score(truth, pred, labels=labels, average="macro", zero_division=0)


def _role_evaluation(ctx: dict, selection: dict) -> dict:
    abstracts = json_lines(ctx["paths"]["pubmed_final"])
    rows = role_examples(abstracts)
    truth = np.array([row.label for row in rows])
    outputs, metrics, pred_rows = {}, {}, {}
    for name in ROLE_MODELS:
        model = _model(ctx, selection, name)
        started = time.perf_counter()
        probs = model.probabilities(rows)
        duration = time.perf_counter() - started
        metrics[name] = classification(truth.tolist(), probs, ROLES) | {
            "parameters": model.parameters, "inference_seconds": duration,
            "inference_ms_per_sentence": duration * 1000 / len(rows),
        }
        outputs[name] = probs.argmax(1)
        pred_rows[name] = probs.tolist()
        del model
        LOGGER.info("Completed frozen PubMed evaluation: %s", name)
    write_lines(ctx["folders"]["predictions"] / "pubmed.jsonl", [
        {"pmid": row.unit, "sentence": row.text, "gold": ROLES[row.label],
         "models": {name: {"predicted": ROLES[outputs[name][i]], "probabilities": pred_rows[name][i]}
                    for name in ROLE_MODELS}}
        for i, row in enumerate(rows)
    ])
    groups = {row["pmid"]: hashlib.sha256(" ".join(words(" ".join(row["sentences"]))).encode()).hexdigest()
              for row in abstracts}
    units = [groups[row.unit] for row in rows]
    comparisons = {}
    for left, right in (("scibert_context", "scibert_target"), ("bilstm_context", "bilstm_target"),
                        ("scibert_context", "tfidf"), ("scibert_context", "bilstm_context")):
        comparisons[f"{left}_minus_{right}"] = grouped_bootstrap(
            units, lambda ids: _score(truth[ids], outputs[left][ids], range(len(ROLES))),
            lambda ids: _score(truth[ids], outputs[right][ids], range(len(ROLES))),
            ctx["config"]["bootstrap"], ctx["config"]["seed"],
        ) | {"metric": "macro_f1", "point_delta": metrics[left]["macro_f1"] - metrics[right]["macro_f1"]}
    return {"models": metrics, "paired_bootstrap": comparisons}


def _oracle(row, documents, model, threshold, doc_pool, seed):
    import random

    started = time.perf_counter()
    inputs, definitions = [], []
    negatives = linked_documents(row) - {int(doc) for doc in row["evidence"]}
    if not negatives and not row["evidence"]:
        negatives = {random.Random(seed + row["id"]).choice(doc_pool)}
    for doc in sorted(linked_documents(row) | negatives):
        annotated = row["evidence"].get(str(doc), [])
        subsets = [item["sentences"] for item in annotated]
        if not subsets:
            rng = random.Random(seed + row["id"] + doc)
            size = len(documents[doc]["abstract"])
            subsets = [sorted(rng.sample(range(size), min(2, size)))]
        for indices in sorted({tuple(sorted(ids)) for ids in subsets}):
            inputs.append(Example(row["claim"], 0, str(doc), pair=evidence_text(documents[doc], list(indices))))
            definitions.append((doc, indices))
    evidence = {}
    for (doc, indices), p in zip(definitions, model.probabilities(inputs), strict=True):
        probs = dict(zip(LABELS, map(float, p), strict=True))
        label = max(probs, key=probs.get)
        item = DocumentEvidence(doc, documents[doc]["title"], 0.0,
            [SentenceHit(i, 1.0, documents[doc]["abstract"][i]) for i in indices], label, probs[label], probs)
        prior = evidence.get(doc)
        if prior is None or (item.label != "NEI", item.confidence) > (prior.label != "NEI", prior.confidence):
            evidence[doc] = item
    decisions = list(evidence.values())
    label, confidence, groups = decision(decisions, threshold)
    return {"claim": row["claim"], "label": label, "confidence": confidence, "threshold": threshold,
            "documents": [asdict(doc) for doc in decisions], "abstained": label == "NEI",
            "conflicting_model_signals": all(groups.values()), "assessed_documents": len(decisions),
            "latency_seconds": time.perf_counter() - started}


def _retrieval_eval(query, relevant, index, scorer, ks):
    output = {}
    for mode in ("bm25", "dense", "hybrid", "hybrid_reranked"):
        start = time.perf_counter()
        hits = index.search(query, 20, "hybrid" if mode == "hybrid_reranked" else mode)
        if mode == "hybrid_reranked":
            hits = scorer.rerank(hits)
        elapsed = time.perf_counter() - start
        ids = [hit.doc_id for hit in hits]
        output[mode] = {"ids": ids, "latency_seconds": elapsed, "at_k": {
            str(k): ranking_metrics(ids, relevant, k) for k in ks} if relevant else {}}
    return output


def _retrieval_summary(rows, output, ks):
    modes = defaultdict(list)
    for row in output:
        for name, result in row["retrieval"].items():
            modes[name].append(result)
    eligible = [i for i, row in enumerate(rows) if row["evidence"]]
    summary = {}
    for name, results in modes.items():
        summary[name] = {"n_queries": len(eligible),
                         "mean_latency_seconds": float(np.mean([r["latency_seconds"] for r in results])),
                         "at_k": {str(k): {
                             metric: float(np.mean([results[i]["at_k"][str(k)][metric] for i in eligible]))
                             for metric in ("recall", "precision", "mrr", "ndcg")} for k in ks} if eligible else {}}
    return summary


def _scifact_evaluation(ctx: dict, selection: dict) -> dict:
    paths, config, folders = ctx["paths"], ctx["config"], ctx["folders"]
    rows = json_lines(paths["scifact_final"])
    documents = corpus(paths["corpus"])
    index = _index(ctx, documents)
    models = {name: _model(ctx, selection, name) for name in PAIR_MODELS}
    transformer, classical, ranker = models["verifier"], models["classical"], models["ranker"]
    thresholds = {name: selection["models"][name]["threshold"] for name in ("verifier", "classical")}
    test_pairs, test_rank = scifact_examples(rows, documents, config["seed"] + 2)
    supervised = {
        name: classification([ex.label for ex in examples], models[name].probabilities(examples), labels)
        for name, examples, labels in (("verifier", test_pairs, LABELS), ("classical", test_pairs, LABELS),
                                       ("ranker", test_rank, ("IRRELEVANT", "RELEVANT")))
    }
    ks, evaluated, reports = (1, 5, 10, 20), [], defaultdict(list)
    attribution = []
    seen_explanation_labels = set()
    fixtures = sorted(documents)
    for row in rows:
        query = row["claim"]
        retrieved = _retrieval_eval(query, {int(doc) for doc in row["evidence"]}, index,
                                    ClaimScorer(query, documents, ranker, transformer), ks)
        conditions = {
            "single": audit(query, index, ClaimScorer(query, documents, ranker, transformer),
                            thresholds["verifier"], agentic=False),
            "single_budget_matched": audit(query, index, ClaimScorer(query, documents, ranker, transformer),
                                           thresholds["verifier"], MATCHED_BUDGET, agentic=False),
            "without_reranking": audit(query, index, ClaimScorer(query, documents, ranker, transformer),
                                       thresholds["verifier"], agentic=False, rerank=False),
            "agent": audit(query, index, ClaimScorer(query, documents, ranker, transformer), thresholds["verifier"]),
            "classical": audit(query, index, ClaimScorer(query, documents, ranker, classical),
                               thresholds["classical"], agentic=False),
            "oracle": _oracle(row, documents, transformer, thresholds["verifier"], fixtures, config["seed"]),
            "oracle_classical": _oracle(row, documents, classical, thresholds["classical"], fixtures, config["seed"]),
        }
        if ctx["profile"] == "extended":
            conditions["single_top1_evidence"] = audit(
                query, index, ClaimScorer(query, documents, ranker, transformer, sentences_per_doc=1),
                thresholds["verifier"], agentic=False,
            )
        gold = claim_label(row)
        for mode, report in conditions.items():
            reports[mode].append(report)
        evaluated.append({"claim_id": row["id"], "gold_label": gold, "gold_evidence": row["evidence"],
                          "retrieval": retrieved, "conditions": conditions})
        if gold not in seen_explanation_labels and gold != "MIXED" and conditions["single"]["documents"]:
            doc = conditions["single"]["documents"][0]
            indices = [item["index"] for item in doc["evidence"]]
            example = Example(query, 0, str(row["id"]), pair=evidence_text(documents[doc["doc_id"]], indices))
            explanation = explain(transformer, example, steps=12 if ctx["profile"] == "smoke" else 24,
                                  seed=config["seed"] + row["id"])
            attribution.append({"claim_id": row["id"], "gold_label": gold, "doc_id": doc["doc_id"],
                                "evidence_indices": indices, "human_rationales": row["evidence"].get(str(doc["doc_id"]), []),
                                "prediction": doc["label"], "explanation": explanation})
            seen_explanation_labels.add(gold)
        if len(evaluated) % 25 == 0:
            LOGGER.info("SciFact final evaluated %s/%s claims", len(evaluated), len(rows))
    write_lines(folders["predictions"] / "scifact.jsonl", evaluated)
    write_json(folders["predictions"] / "attribution.json", attribution)
    metrics = {name: verification(rows, values) for name, values in reports.items()}
    training_rows = json_lines(paths["scifact_train"]) + json_lines(paths["scifact_validation"])
    disjoint = document_disjoint(rows, training_rows)
    disjoint_metrics = {
        "definition": "final claims whose cited and evidence documents occur in no training or validation claim",
        "n_claims": len(disjoint), "n_total": len(rows),
        "verification": {name: verification([rows[i] for i in disjoint], [values[i] for i in disjoint])
                         for name, values in reports.items()} if disjoint else {},
    }
    groups = component_ids(rows)
    eligible = [i for i, row in enumerate(rows) if claim_label(row) != "MIXED"]
    unit_ids = [groups[rows[i]["id"]] for i in eligible]
    true = np.array([claim_label(rows[i]) for i in eligible])
    comparisons = {}
    matched = [("agent", "single"), ("agent", "single_budget_matched"), ("single_budget_matched", "single"),
               ("single", "without_reranking"), ("single", "classical"),
               ("oracle", "single"), ("oracle", "oracle_classical")]
    if ctx["profile"] == "extended":
        matched.append(("single_top1_evidence", "single"))
    for left, right in matched:
        pred_a = np.array([reports[left][i]["label"] for i in eligible])
        pred_b = np.array([reports[right][i]["label"] for i in eligible])
        comparisons[f"{left}_minus_{right}"] = grouped_bootstrap(
            unit_ids, lambda ids: _score(true[ids], pred_a[ids], LABELS),
            lambda ids: _score(true[ids], pred_b[ids], LABELS), config["bootstrap"], config["seed"],
        ) | {"metric": "claim_macro_f1",
             "point_delta": metrics[left]["claim_macro_f1"] - metrics[right]["claim_macro_f1"]}
    retrieval = _retrieval_summary(rows, evaluated, ks)
    retrieval_pairs = {}
    relevant = [i for i, row in enumerate(rows) if row["evidence"]]
    for left, right in (("hybrid", "bm25"), ("hybrid", "dense"), ("hybrid_reranked", "hybrid")):
        a, b = [np.array([evaluated[i]["retrieval"][mode]["at_k"]["10"]["ndcg"] for i in relevant])
                for mode in (left, right)]
        retrieval_pairs[f"{left}_minus_{right}"] = grouped_bootstrap(
            [groups[rows[i]["id"]] for i in relevant], lambda ids: a[ids].mean(), lambda ids: b[ids].mean(),
            config["bootstrap"], config["seed"],
        ) | {"metric": "ndcg@10", "point_delta": float(a.mean() - b.mean()) if len(a) else None}
    error_cases = [
        {"claim_id": row["claim_id"], "gold": row["gold_label"], "single": row["conditions"]["single"]["label"],
         "agent": row["conditions"]["agent"]["label"], "gold_document_ids": sorted(map(int, row["gold_evidence"])),
         "retrieved_doc_ids": row["retrieval"]["hybrid"]["ids"][:5]}
        for row in evaluated if row["gold_label"] not in {"MIXED", row["conditions"]["agent"]["label"]}
    ]
    return {"verification": metrics, "verification_document_disjoint": disjoint_metrics,
            "retrieval": retrieval, "supervised_pair_metrics": supervised,
            "paired_bootstrap": comparisons,
            "retrieval_paired_bootstrap": retrieval_pairs, "error_cases": error_cases[:12],
            "total_agent_errors": len(error_cases), "attributions": attribution}


def evaluate(profile: str, config: dict) -> dict:
    ctx = run_context(profile, config)
    selection = _locked(ctx)
    path = ctx["folders"]["metrics"] / "results.json"
    if path.is_file():
        result, _ = verified_results(profile)
        if result["signature"] != ctx["signature"]:
            raise ValueError("Existing final artifacts are bound to a different experiment")
        return result
    seed_all(config["seed"])
    result = {
        "schema": 1, "state": "completed", "profile": profile, "signature": ctx["signature"],
        "config": config, "hardware": hardware(), "data": ctx["manifest"],
        "selection_sha256": sha256(ctx["folders"]["metrics"] / "selection.json"),
        "training": {name: {key: row[key] for key in ("parameters", "training_seconds", "temperature", "threshold")}
                     | {"history": row.get("history", []), "validation_macro_f1": row["validation"]["macro_f1"]}
                     for name, row in selection["models"].items()},
        "pubmed": _role_evaluation(ctx, selection),
        "scifact": _scifact_evaluation(ctx, selection),
    }
    result["predictions"] = {name: sha256(ctx["folders"]["predictions"] / name)
                             for name in ("pubmed.jsonl", "scifact.jsonl", "attribution.json")}
    write_json(path, result)
    return result


def verified_results(profile: str) -> tuple[dict, Path]:
    folder = local("artifacts", "metrics", profile)
    path = folder / "results.json"
    if not path.is_file():
        raise FileNotFoundError(f"No executed {profile.upper()} experiment exists. Run prepare and run first.")
    result = read_json(path)
    selection_path = folder / "selection.json"
    selection = read_json(selection_path)
    if (result["state"] != "completed" or result["profile"] != profile
            or result["signature"] != selection["signature"]
            or result["selection_sha256"] != sha256(selection_path)):
        raise ValueError("Final results do not match the frozen selection")
    for name, digest in result["predictions"].items():
        if sha256(local("artifacts", "predictions", profile, name)) != digest:
            raise ValueError(f"Final prediction artifact failed verification: {name}")
    return result, path
