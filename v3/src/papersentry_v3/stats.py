"""Aggregation and paired comparisons over Protocol A outer folds (EVALUATION_PROTOCOL §11, DECISION_LOG D-033).

* Every claim of the training pool is held out exactly once across the 5 folds, so per seed the held-out
  predictions of all folds are pooled into one out-of-fold evaluation.
* Point estimates: per-seed pooled metric, then mean +- SD over seeds (fold-level mean +- SD also reported).
* Paired comparison: both experiments must have the same completed folds and seeds, the same fold identities,
  and (where a component is shared by configuration) the same component signatures. A two-level bootstrap
  resamples Protocol A claim groups AND training seeds with replacement (10,000 draws, fixed seed); in every draw
  the metric is recomputed from summed counts for each drawn seed and averaged, for both experiments on the same
  resampled claims and seeds; the CI is on the difference, so it reflects claim sampling and seed variance
  (review finding B: a claims-only bootstrap understated uncertainty). F1-type metrics are recomputed from
  counts, never averaged per claim.
* Practical significance (pre-registered): the 95% CI excludes 0 and the improvement is at least 0.02.
"""

import numpy as np

from papersentry.data.schema import LABELS
from papersentry.utils.paths import read_json, write_json
from papersentry_v3 import data, evaluate, experiments, protocol
from papersentry_v3.paths import config, contained, digest
from papersentry_v3.runs import seeds, unit_dir

DRAWS = 10_000
BOOT_SEED = 231000814
EFFECT = 0.02
LOWER_IS_BETTER = {"directional_error_rate"}


def _units(experiment: str, seed_list: list[int]) -> dict:
    """Completed, non-smoke units produced by the CURRENT configuration, all on one set of fold identities."""
    protocol.verify_folds()
    expected = experiments.resolve(experiment)["digest"]
    identities = {fold: digest(data.fold_data(fold).identity) for fold in range(config()["folds"])}
    out = {}
    for seed in seed_list:
        for fold in range(config()["folds"]):
            path = unit_dir(experiment, fold, seed) / "evaluation.json"
            if not path.exists():
                raise FileNotFoundError(f"{experiment} fold {fold} seed {seed} is not complete.")
            unit = read_json(path)
            if unit.get("smoke") or unit.get("config_digest") != expected:
                raise ValueError(f"{path} is a smoke result or comes from a different configuration.")
            if identities[fold] != unit.get("fold_identity"):
                raise ValueError(f"{experiment} fold {fold}: result was evaluated on stale fold contents.")
            out[(fold, seed)] = unit
    return out


def _check_pairing(left: str, right: str, a: dict, b: dict) -> None:
    if set(a) != set(b):
        raise ValueError("Experiments differ in completed units; comparisons must be paired.")
    shared = [job for job in ("verifier", "ranker") if experiments.component_digest(experiments.resolve(left), job)
              == experiments.component_digest(experiments.resolve(right), job)]
    for key in a:
        if a[key]["fold_identity"] != b[key]["fold_identity"]:
            raise ValueError(f"fold {key[0]}: {left} and {right} were evaluated on different fold contents.")
        for job in shared:
            if a[key]["component_signatures"][job] != b[key]["component_signatures"][job]:
                raise ValueError(f"{left}/{right} fold {key[0]} seed {key[1]}: shared {job} signatures differ.")


def _f1(c, p, g):
    precision = c / p if p else 0.0
    recall = c / g if g else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _per_claim(units: dict, metric: str) -> dict:
    """{seed: {claim_id: count vector}} for one metric."""
    out = {}
    for (_, seed), u in units.items():
        table = out.setdefault(seed, {})
        if metric.startswith("pipeline:"):
            _, condition, name = metric.split(":")
            for claim, counts in u["pipeline"][condition]["per_claim"].items():
                table[claim] = np.array(counts[name], dtype=float)
        elif metric == "directional_error_rate":
            for claim, c in u["verifier"]["per_claim"].items():
                table[claim] = np.array([c["directional_err"], c["directional_den"]], dtype=float)
        elif metric == "ranker_recall_at_3":
            for claim, c in u["ranker"]["per_claim"].items():
                table[claim] = np.array([c["covered"], c["sets"]], dtype=float)
        elif metric == "contradict_recall":
            index = LABELS.index("CONTRADICT")
            for unit_id, label, logits in u["verifier"]["per_pair"]:
                c = table.setdefault(unit_id, np.zeros(2))
                if label == index:
                    c += [int(np.argmax(logits)) == index, 1]
        elif metric == "verifier_macro_f1":
            for unit_id, label, logits in u["verifier"]["per_pair"]:
                m = table.setdefault(unit_id, np.zeros((len(LABELS), len(LABELS))))
                m[label, int(np.argmax(logits))] += 1
        else:
            raise KeyError(f"Unknown metric {metric}.")
    return out


def _value(metric: str, total: np.ndarray) -> float:
    if metric.startswith("pipeline:"):
        return _f1(*total)
    if metric in ("directional_error_rate", "ranker_recall_at_3", "contradict_recall"):
        return total[0] / total[1] if total[1] else 0.0
    f1s = []
    for c in range(total.shape[0]):
        tp, fp, fn = total[c, c], total[:, c].sum() - total[c, c], total[c, :].sum() - total[c, c]
        f1s.append(_f1(tp, tp + fp, tp + fn))
    return float(np.mean(f1s))


def metric_names() -> list[str]:
    return ([f"pipeline:{c}:{m}" for c in ("hybrid", "hybrid_reranked", "oracle_documents") for m in evaluate.METRICS]
            + ["verifier_macro_f1", "directional_error_rate", "ranker_recall_at_3", "contradict_recall"])


def results(experiment: str, seed_spec: str = "initial") -> dict:
    seed_list = seeds(seed_spec)
    units = _units(experiment, seed_list)
    summary = {}
    for metric in metric_names():
        table = _per_claim(units, metric)
        per_seed = [_value(metric, sum(table[s].values())) for s in seed_list]
        summary[metric] = {"mean": float(np.mean(per_seed)), "sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1
                           else 0.0, "per_seed": per_seed}
    training = {}
    for job in ("verifier", "ranker"):
        reports = []
        for (fold, seed) in units:
            path = unit_dir(experiment, fold, seed) / job / "report.json"
            if path.exists():
                reports.append(read_json(path))
        if reports:
            training[job] = {
                "runs": len(reports), "selected_epoch": [r["selected_epoch"] for r in reports],
                "epochs_run": [r["epochs_run"] for r in reports],
                "stopped_by": {s: sum(r["status"] == s for r in reports) for s in {r["status"] for r in reports}},
                "selected_after_nll_minimum": sum(r["diagnostics"]["flag_selected_after_nll_minimum"] for r in reports),
                "mean_train_minus_validation_f1_at_selected": float(np.mean(
                    [r["diagnostics"]["train_minus_validation_macro_f1_at_selected"] for r in reports])),
                "peak_reserved_gib": max(max((h["peak_reserved_gpu_bytes"] or 0) for h in r["history"])
                                         for r in reports) / 2**30,
                "training_seconds": float(sum(sum(h["epoch_seconds"] for h in r["history"]) for r in reports))}
    out = {"experiment": experiment, "seeds": seed_list, "units": len(units), "metrics": summary, "training": training,
           "calibrated_pair_nll_mean": float(np.mean([u["verifier"]["pairs"]["calibrated"]["nll"] for u in units.values()])),
           "calibrated_pair_ece_mean": float(np.mean([u["verifier"]["pairs"]["calibrated"]["ece_10"] for u in units.values()]))}
    write_json(contained("runs", experiment, f"results_{seed_spec}.json"), out)
    return out


def compare(left: str, right: str, metric: str, seed_spec: str = "initial", draws: int = DRAWS) -> dict:
    seed_list = seeds(seed_spec)
    units_a, units_b = _units(left, seed_list), _units(right, seed_list)
    _check_pairing(left, right, units_a, units_b)
    a, b = _per_claim(units_a, metric), _per_claim(units_b, metric)
    claims = sorted(set().union(*(t.keys() for t in a.values())))
    if any(set(t) != set(claims) for t in (*a.values(), *b.values())):
        raise ValueError("Experiments differ in evaluated claims; comparisons must be paired.")
    groups = read_json(contained("protocol", "groups.json"))["A"]["assignment"]
    clusters = {}
    for i, claim in enumerate(claims):
        clusters.setdefault(groups[str(claim)], []).append(i)
    clusters = [np.array(v) for v in clusters.values()]
    stack = {name: {s: np.stack([t[s][c] for c in claims]) for s in seed_list} for name, t in (("a", a), ("b", b))}

    def point(name, index=None, seed_draw=None):
        values = []
        for s in seed_draw if seed_draw is not None else seed_list:
            arr = stack[name][s] if index is None else stack[name][s][index]
            values.append(_value(metric, arr.sum(axis=0)))
        return float(np.mean(values))

    rng = np.random.default_rng(BOOT_SEED)
    deltas = np.empty(draws)
    for d in range(draws):
        index = np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))])
        seed_draw = [seed_list[i] for i in rng.integers(0, len(seed_list), len(seed_list))]
        deltas[d] = point("a", index, seed_draw) - point("b", index, seed_draw)
    low, high = (float(x) for x in np.percentile(deltas, [2.5, 97.5]))
    delta = point("a") - point("b")
    better = -delta if metric in LOWER_IS_BETTER else delta
    excludes_zero = low > 0 or high < 0
    out = {"left": left, "right": right, "metric": metric, "seeds": seed_list, "claims": len(claims),
           "groups": len(clusters), "left_value": point("a"), "right_value": point("b"), "delta": delta,
           "delta_ci95": [low, high], "draws": draws, "bootstrap_seed": BOOT_SEED,
           "resampled": "Protocol A claim groups and training seeds (paired)",
           "lower_is_better": metric in LOWER_IS_BETTER, "ci_excludes_zero": excludes_zero,
           "practically_significant_improvement": excludes_zero and better >= EFFECT,
           "verdict": ("improvement" if excludes_zero and better >= EFFECT else
                       "reliable but below the pre-registered 0.02 effect" if excludes_zero and better > 0 else
                       "worse" if excludes_zero else "no reliable difference")}
    safe = metric.replace(":", "_")
    write_json(contained("runs", "comparisons", f"{left}_vs_{right}_{safe}_{seed_spec}.json"), out)
    return out
