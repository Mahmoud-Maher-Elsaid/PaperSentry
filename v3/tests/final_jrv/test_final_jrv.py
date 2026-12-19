"""FINAL_JRV tests (run: cd v3; python -m pytest -q tests/final_jrv). GPU tests skip without CUDA."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

V3 = Path(__file__).resolve().parents[2]
ROOT = V3.parent
sys.path.insert(0, str(V3 / "diagnostics"))

from final_jrv import config, decide, evaluate, freeze, negatives, reserve_eval  # noqa: E402
from final_jrv.data import LABEL_INDEX, Encoder, fixed_pairs, label_id  # noqa: E402

torch = pytest.importorskip("torch")
CUDA = torch.cuda.is_available()


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(config.scibert_path()), local_files_only=True)


@pytest.fixture(scope="module")
def corpus():
    from papersentry_v3.access import shared_corpus

    return shared_corpus()


@pytest.fixture(scope="module")
def fold0():
    from papersentry_v3.data import fold_data

    return fold_data(0, "A")


# 1 ------------------------------------------------------------------------------------------- sentence mapping
def test_sep_indices_and_windows(tok, corpus):
    enc = Encoder(tok, 128)
    sentences_checked = 0
    for doc in list(corpus)[:200]:
        d = corpus[doc]
        windows = enc.windows("a claim about cells", d["title"], d["abstract"])
        covered = []
        for e in windows:
            assert len(e.input_ids) <= 128
            assert all(e.input_ids[i] == tok.sep_token_id for i in e.sep_index)
            assert len(e.sep_index) == e.kept
            covered += list(range(e.offset, e.offset + e.kept))
        assert covered == list(range(len(d["abstract"])))      # no sentence lost or duplicated
        sentences_checked += len(covered)
    assert sentences_checked > 0


def test_rationale_targets_align_with_windows(tok):
    from final_jrv.data import Pair
    from final_jrv.train import make_items

    enc = Encoder(tok, 64)
    sentences = [f"sentence number {i} has several extra words in it to fill space" for i in range(12)]
    windows = enc.windows("claim", "title", sentences)
    assert len(windows) > 1
    items = make_items([Pair(1, 7, 1, "gold", [10])], {(1, 7): windows}, config.load())
    assert len(items) == len(windows)                        # every window is used (D-041)
    holding = [it for it in items if it[6] == 1]
    assert len(holding) == 1
    e, _, targets, *_ = holding[0]
    assert targets[10 - e.offset] == 1.0 and sum(targets) == 1.0


# 2 ------------------------------------------------------------------------------------------- labels
def test_label_mapping_round_trip():
    from papersentry.data.schema import LABELS

    for name in ("SUPPORT", "CONTRADICT", "NEI"):
        assert LABELS[label_id(name)] == name
    assert label_id("SUPPORTS") == LABEL_INDEX["SUPPORT"]
    assert label_id("REFUTES") == LABEL_INDEX["CONTRADICT"]
    assert label_id("NOT_ENOUGH_INFO") == LABEL_INDEX["NEI"]


# 3 ------------------------------------------------------------------------------------------- negatives
def _pools():
    path = config.RUNS / "pools.json"
    if not path.exists():
        pytest.skip("run the prepare stage first")
    return {int(k): v for k, v in config.read_json(path).items()}


def test_mined_negatives_never_gold_and_fold_safe(fold0, corpus):
    from papersentry.data.schema import linked_documents

    pools = _pools()
    mined, counts = negatives.mined_pools(fold0.fit, corpus, pools, fold0.assignment)
    assert set(mined) == {r["id"] for r in fold0.fit}          # mining queries use fit claims only
    held_inner = {r["id"] for r in fold0.held + fold0.inner}
    assert not set(mined) & held_inner
    family = {}
    for r in fold0.fit:
        family.setdefault(fold0.assignment[r["id"]], set()).update(linked_documents(r))
    for r in fold0.fit:
        assert not set(mined[r["id"]]) & {int(d) for d in r["evidence"]}
        assert not set(mined[r["id"]]) & family[fold0.assignment[r["id"]]]
    a = negatives.sample_epoch(mined, 4, 231000814, 3)
    b = negatives.sample_epoch(mined, 4, 231000814, 3)
    c = negatives.sample_epoch(mined, 4, 231000814, 4)
    assert [(p.claim_id, p.doc) for p in a] == [(p.claim_id, p.doc) for p in b]
    assert [(p.claim_id, p.doc) for p in a] != [(p.claim_id, p.doc) for p in c]
    assert all(p.kind == "mined_nei" and p.label == 0 for p in a)


def test_judged_and_mined_negatives_are_distinct(fold0):
    kinds = {p.kind for p in fixed_pairs(fold0.fit)}
    assert kinds == {"gold", "judged_nei"}


# 4 ------------------------------------------------------------------------------------------- splits
def test_split_disjointness_all_folds():
    from papersentry_v3.access import RESERVE
    from papersentry_v3.data import fold_data
    from papersentry_v3.seal import sealed_ids

    reserve = sealed_ids(RESERVE)                               # IDs only; labels are never read here
    assert len(reserve) == 117
    for f in range(5):
        fd = fold_data(f, "A")
        fit, inner, held = ({r["id"] for r in x} for x in (fd.fit, fd.inner, fd.held))
        assert not (fit & inner or fit & held or inner & held)
        assert not ((fit | inner | held) & reserve)
        groups = [{fd.assignment[i] for i in s} for s in (fit, inner, held)]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


# 5 ------------------------------------------------------------------------------------------- metrics
def test_scorer_matches_independent_reference_on_synthetic():
    from e1_audit import reference_score
    from papersentry_v3 import scifact_metrics

    rng = random.Random(0)
    gold, pred = {}, {}
    for c in range(300):
        gold[c] = {}
        for d in rng.sample(range(50), rng.randint(0, 2)):
            label = rng.choice(["SUPPORT", "CONTRADICT"])
            gold[c][d] = [{"label": label, "sentences": sorted(rng.sample(range(8), rng.randint(1, 3)))}
                          for _ in range(rng.randint(1, 2))]
        pred[c] = {d: {"label": rng.choice(["SUPPORT", "CONTRADICT", "NEI"]),
                       "sentences": rng.sample(range(8), rng.randint(0, 4))}
                   for d in list(gold[c])[:1] + rng.sample(range(50), 2)}
    ours, ref = scifact_metrics.evaluate(gold, pred), reference_score(gold, pred)
    for m in evaluate.METRICS:
        assert [ours[m]["correct"], ours[m]["predicted"], ours[m]["gold"]] == ref[m][:3]
        assert abs(ours[m]["f1"] - ref[m][3]) < 1e-9


def test_e1_reproduction_and_scorer_on_saved_e1_predictions():
    """E1 frozen predictions recomputed by FINAL_JRV reproduce E1's stored counts exactly, and the repository scorer
    equals the independent reference scorer on them (the official allenai script is not available offline)."""
    from e1_audit import reference_score
    from papersentry_v3 import scifact_metrics
    from papersentry_v3.data import fold_data

    folder = config.RUNS / "E1_ref"
    summaries = sorted(folder.glob("fold-*/seed-231000814/summary.json"))
    if not summaries:
        pytest.skip("E1 reference not computed yet (screen/cv stage)")
    for path in summaries:
        s = config.read_json(path)
        assert s["reproduction"]["exact"], path
        f = s["fold"]
        rows = fold_data(f, "A").held
        gold = {r["id"]: {int(d): rs for d, rs in r["evidence"].items()} for r in rows}
        raw = config.read_json(path.parent / "predictions_e1_frozen_outer.json")
        pred = {int(c): {int(d): p for d, p in docs.items()} for c, docs in raw.items()}
        ours, ref = scifact_metrics.evaluate(gold, pred), reference_score(gold, pred)
        for m in evaluate.METRICS:
            assert abs(ours[m]["f1"] - ref[m][3]) < 1e-9


# 6 ------------------------------------------------------------------------------------------- decision rule
def test_decision_rule():
    rat = [0.1, 0.8, 0.6, 0.2]
    assert decide.decide([0.2, 0.7, 0.1], rat, 0.5, 0.5) == ("SUPPORT", [1, 2])
    assert decide.decide([0.2, 0.7, 0.1], rat, 0.75, 0.5) == ("NEI", [])          # below tau_label
    assert decide.decide([0.2, 0.7, 0.1], rat, 0.5, 0.9) == ("NEI", [])           # label but no rationale -> NEI
    assert decide.decide([0.45, 0.40, 0.15], rat, 0.34, 0.5) == ("NEI", [])       # directional never overrides NEI
    assert decide.decide([0.1, 0.2, 0.7], [0.9, 0.9, 0.9, 0.9], 0.5, 0.5)[1] == [0, 1, 2]  # at most 3 sentences
    assert decide.decide([0.1, 0.2, 0.7], None, 0.5, None) == ("CONTRADICT", [])  # ablation without rationale head


def test_group_bootstrap_resamples_groups():
    pc = {str(i): {"abstract_label_only": [1, 2, 1]} for i in range(10)}
    other = {str(i): {"abstract_label_only": [0, 2, 1]} for i in range(10)}
    out = evaluate.group_bootstrap(pc, {i: i // 5 for i in range(10)}, resamples=50, seed=1, other=other)
    assert out["groups"] == 2 and out["paired"] and out["point"] > 0


# 7-8 ----------------------------------------------------------------------------------------- training (GPU)
def _tiny_ctx(tok, corpus, fold0):
    from final_jrv.train import Context

    pools = _pools()
    return Context(corpus, pools, fold0.assignment, tok, 192)


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_resume_after_stop(tok, corpus, fold0, tmp_path, monkeypatch):
    from final_jrv import budget, train

    cfg = config.load()
    monkeypatch.setitem(cfg["train"], "check_every_steps", 1)
    fit, inner = fold0.fit[:6], fold0.inner[:4]
    cand = {"rationale_lambda": 5.0, "n_neg": 1}
    dev = torch.device("cuda")
    calls = {"n": 0}

    def stop_on_epoch_two():
        calls["n"] += 1
        return calls["n"] > steps_epoch1

    ctx = _tiny_ctx(tok, corpus, fold0)
    # first: measure steps in epoch 1 with an uninterrupted run
    ref = train.run_job(ctx, "ref", cand, 7, tmp_path / "ref", fit, inner, dev, fixed_epochs=2)
    steps_total = ref["history"][-1]["epoch"]
    assert steps_total == 2
    # interrupted run: STOP after the first epoch's optimiser steps
    first = train.make_items(fixed_pairs(fit) + negatives.sample_epoch(
        negatives.mined_pools(fit, corpus, ctx.pools, fold0.assignment)[0], 1, 7, 1), ctx.encoded, cfg)
    import math

    steps_epoch1 = math.ceil(math.ceil(len(first) / cfg["train"]["micro_batch"]) / cfg["train"]["accumulate"])
    monkeypatch.setattr(budget, "stop_requested", stop_on_epoch_two)
    out = train.run_job(ctx, "job", cand, 7, tmp_path / "job", fit, inner, dev, fixed_epochs=2)
    assert out.get("incomplete")
    saved = torch.load(tmp_path / "job" / "last.pt", weights_only=False)
    assert saved["state"]["epoch"] == 1 and saved["state"]["step"] == steps_epoch1
    monkeypatch.setattr(budget, "stop_requested", lambda: False)
    done = train.run_job(ctx, "job", cand, 7, tmp_path / "job", fit, inner, dev, fixed_epochs=2)
    assert done["epochs_run"] == 2 and [h["epoch"] for h in done["history"]] == [1, 2]
    assert abs(done["history"][1]["train_loss"] - ref["history"][1]["train_loss"]) < 5e-3


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_tiny_overfit(tok, corpus, fold0):
    from final_jrv.losses import joint_loss
    from final_jrv.model import JointVerifier, collate
    from final_jrv.train import make_items, seed_everything

    seed_everything(0)
    ctx = _tiny_ctx(tok, corpus, fold0)
    pairs = fixed_pairs(fold0.fit)[:32]
    for p in pairs:
        ctx.encode(p.claim_id, next(r["claim"] for r in fold0.fit if r["id"] == p.claim_id), p.doc)
    items = make_items(pairs, ctx.encoded, config.load())[:32]
    dev = torch.device("cuda")
    model = JointVerifier(config.scibert_path(), 0.0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    w = torch.ones(3, device=dev)
    losses = []
    for step in range(30):
        batch = collate([items[(step * 8 + i) % len(items)] for i in range(8)], tok.pad_token_id, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ll, rl = model(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"], batch["sep_index"],
                           batch["sep_mask"])
        loss, *_ = joint_loss(ll, rl, batch, w, 2.0, 1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert np.mean(losses[-4:]) <= 0.5 * np.mean(losses[:4])


# 9 ------------------------------------------------------------------------------------------- reserve guard
def test_reserve_guard(tmp_path, monkeypatch):
    import inspect

    monkeypatch.setattr(reserve_eval, "MANIFEST", tmp_path / "FREEZE_MANIFEST.json")
    with pytest.raises(reserve_eval.ReserveGuardError):
        reserve_eval.verify_manifest()
    # a second run is refused before anything else happens
    monkeypatch.setattr(reserve_eval, "OUT", tmp_path / "reserve")
    (tmp_path / "reserve").mkdir()
    (tmp_path / "reserve" / "metrics.json").write_text("{}")
    with pytest.raises(reserve_eval.ReserveGuardError):
        reserve_eval.run(print)
    # there is no force/reopen mechanism anywhere in FINAL_JRV
    for module in (reserve_eval, freeze):
        source = inspect.getsource(module).lower()
        assert "force_reopen" not in source and "--force" not in source and "confirmatory_repeat:" not in source
    assert "reopen" not in " ".join(inspect.signature(reserve_eval.run).parameters)


def test_reserve_guard_hash_mismatch(tmp_path, monkeypatch):
    import subprocess

    manifest = tmp_path / "m.json"
    weights = tmp_path / "w.bin"
    weights.write_bytes(b"abc")
    manifest.write_text(json.dumps({"files": {"weights": {"path": "w.bin", "sha256": "0" * 64}}}))
    monkeypatch.setattr(reserve_eval, "MANIFEST", manifest)
    monkeypatch.setattr(reserve_eval, "ROOT", tmp_path)

    class Done:
        returncode = 0

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done())
    monkeypatch.setattr(reserve_eval.subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(reserve_eval.ReserveGuardError, match="Hash mismatch"):
        reserve_eval.verify_manifest()


def test_only_reserve_eval_reads_reserve_labels():
    src = V3 / "src" / "final_jrv"
    callers = {p.name for p in src.glob("*.py") if "t1_all(" in p.read_text(encoding="utf-8")}
    assert callers == {"reserve_eval.py"}
    text = (src / "reserve_eval.py").read_text(encoding="utf-8")
    assert text.index("seal.unseal(") < text.index("t1_all()")


# 10 ------------------------------------------------------------------------------------------ notebook
def test_notebook_inlined_sources_match_package():
    import hashlib

    nb = ROOT / "notebooks" / "PaperSentry_Final.ipynb"
    if not nb.exists():
        pytest.skip("notebook not built yet")
    cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
    found = 0
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("# INLINED SOURCE: "):
            name, body = source.split("\n", 1)
            path = ROOT / name.removeprefix("# INLINED SOURCE: ").strip()
            assert hashlib.sha256(body.encode()).hexdigest() == hashlib.sha256(
                path.read_text(encoding="utf-8").encode()).hexdigest(), path
            found += 1
    assert found >= 6


# D-041 ---------------------------------------------------------------------------------------- window rules 1-4
def test_window_labelling_rules(tok):
    from final_jrv.data import Pair
    from final_jrv.train import window_items

    cfg = config.load()
    enc = Encoder(tok, 64)
    sentences = [f"sentence number {i} has several extra words in it to fill space" for i in range(12)]
    windows = enc.windows("claim", "title", sentences)
    assert len(windows) >= 2
    second = windows[1]
    gold = Pair(1, 7, 2, "gold", [second.offset])            # rationale only in the SECOND window
    items = window_items(gold, windows, cfg)
    first, other = items[0], items[1]
    assert first[1] == 0 and first[3] == 0.1 and first[4] == 0.5 and first[5] == 0.5 and first[6] == 2   # rule 2
    assert other[1] == 2 and other[3] == 0.0 and other[5] == 1.0 and other[6] == 1 and other[2][0] == 1.0  # rule 1
    judged = window_items(Pair(1, 8, 0, "judged_nei", []), windows, cfg)
    assert all(it[1] == 0 and it[3] == 0.0 and it[4] == 1.0 and it[5] == 1.0 and it[6] == 3 for it in judged)
    mined = window_items(Pair(1, 9, 0, "mined_nei", []), windows, cfg)
    assert all(it[1] == 0 and it[3] == 0.1 and it[4] == 0.5 and it[5] == 1.0 and it[6] == 4 for it in mined)
    assert len(judged) == len(mined) == len(windows)         # sampling per abstract, all windows included


# D-042 ---------------------------------------------------------------------------------------- aggregate_abstract
def test_aggregate_abstract_rules():
    from final_jrv.decide import aggregate_abstract

    lg = lambda p: np.log(np.array(p))  # noqa: E731
    # NEI argmax never overridden, even if directional exceeds tau_label
    d = aggregate_abstract([(0, lg([0.5, 0.45, 0.05]), np.array([0.9]))], 1.0, 0.34, 0.5)
    assert d.label == "NEI" and abs(d.confidence - 0.55) < 1e-9
    # disagreement: higher directional probability wins and is counted
    w = [(0, lg([0.2, 0.7, 0.1]), np.array([0.9, 0.1])), (2, lg([0.1, 0.1, 0.8]), np.array([0.6, 0.7]))]
    d = aggregate_abstract(w, 1.0, 0.5, 0.5)
    assert d.label == "CONTRADICT" and d.conflict and abs(d.confidence - 0.8) < 1e-9
    assert d.sentences == [2, 3]                            # rationale only from windows with the abstract label
    # rationale cap 3, chosen by probability, returned in document order
    w = [(0, lg([0.1, 0.8, 0.1]), np.array([0.6, 0.9, 0.55, 0.95, 0.7]))]
    assert aggregate_abstract(w, 1.0, 0.5, 0.5).sentences == [1, 3, 4]
    # no rationale above tau_rat -> NEI; NEI confidence = 1 - max directional over all windows
    d = aggregate_abstract([(0, lg([0.1, 0.8, 0.1]), np.array([0.2]))], 1.0, 0.5, 0.5)
    assert d.label == "NEI" and abs(d.confidence - 0.2) < 1e-9
    # temperature is applied before the tests
    assert aggregate_abstract([(0, lg([0.3, 0.6, 0.1]), np.array([0.9]))], 5.0, 0.5, 0.5).label == "NEI"


def test_no_gold_rationale_lost_on_development_data(tok, corpus):
    from papersentry_v3.access import training_pool

    enc = Encoder(tok, 512)
    lost = total = multi = 0
    for row in training_pool():
        for doc, rationales in row["evidence"].items():
            d = corpus[int(doc)]
            windows = enc.windows(row["claim"], d["title"], d["abstract"])
            multi += len(windows) > 1
            covered = {i for e in windows for i in range(e.offset, e.offset + e.kept)}
            for r in rationales:
                for i in r["sentences"]:
                    total += 1
                    lost += i not in covered
    assert total > 500 and lost == 0 and multi > 0


# D-043 ---------------------------------------------------------------------------------------- E1_CAL poisoned labels
def test_e1_cal_poisoned_outer_labels(fold0):
    import copy

    from final_jrv.baseline_e1 import as_joint_scores, e1_calibration, load_e1_scores
    from final_jrv.evaluate import full_metrics

    folder = config.RUNS / "E1_CAL" / "fold-0" / "seed-231000814"
    if not (folder / "held_scores.json").exists():
        pytest.skip("E1_CAL not computed yet")
    pools = _pools()
    inner, held = load_e1_scores(folder / "inner_scores.json"), load_e1_scores(folder / "held_scores.json")
    clean = e1_calibration(fold0.inner, pools, inner)
    poisoned_held = copy.deepcopy(fold0.held)
    rng = random.Random(7)
    for r in poisoned_held:                                  # random labels on every outer-fold abstract
        for doc in list(r["evidence"]):
            label = rng.choice(["SUPPORT", "CONTRADICT"])
            r["evidence"][doc] = [dict(x, label=label) for x in r["evidence"][doc]]
        extra = rng.choice(pools[r["id"]][:3])
        r["evidence"].setdefault(str(extra), [{"label": rng.choice(["SUPPORT", "CONTRADICT"]), "sentences": [0]}])
    poisoned_fd = copy.copy(fold0)
    poisoned_fd.held = poisoned_held
    again = e1_calibration(poisoned_fd.inner, pools, inner)
    keys = ("temperature", "k", "tau_label", "tau_rat")
    assert json.dumps({k: clean[k] for k in keys}) == json.dumps({k: again[k] for k in keys})
    saved = config.read_json(folder / "calib.json")
    assert json.dumps({k: saved[k] for k in keys}) == json.dumps({k: clean[k] for k in keys})
    f_clean = full_metrics(fold0.held, pools, as_joint_scores(held), clean)[0]["abstract_label_only"]["f1"]
    f_poison = full_metrics(poisoned_held, pools, as_joint_scores(held), again)[0]["abstract_label_only"]["f1"]
    assert f_clean != f_poison                               # outer labels only score


# D-044 ---------------------------------------------------------------------------------------- reserve R1/R2
def _synthetic(tmp_path, monkeypatch):
    out, manifest = tmp_path / "reserve", tmp_path / "FREEZE_MANIFEST.json"
    manifest.write_text(json.dumps({"choice": {"tier": 1, "plan": "B"}}))
    monkeypatch.setattr(reserve_eval, "OUT", out)
    monkeypatch.setattr(reserve_eval, "MANIFEST", manifest)
    gold = [{"id": 900001 + i, "claim": f"synthetic claim {i}", "cited_doc_ids": [10 + i],
             "evidence": {str(10 + i): [{"label": "SUPPORT", "sentences": [0]}]} if i % 2 == 0 else {}}
            for i in range(6)]
    state = {"opened": False, "gold_calls": 0, "predict_saw_gold": None}

    def claims():
        state["opened"] = True
        return [{"id": r["id"], "claim": r["claim"]} for r in gold]

    def gold_fn():
        state["gold_calls"] += 1
        return gold

    def predict(m, rows):
        state["predict_saw_gold"] = state["gold_calls"]
        recs = []
        for r in rows:
            for rank, d in enumerate([10 + r["id"] - 900001, 99]):
                p = {"label": "SUPPORT" if rank == 0 else "NEI", "sentences": [0] if rank == 0 else [],
                     "confidence": 0.8}
                recs.append({"claim_id": r["id"], "doc_id": d, "rank": rank + 1, "final": p, "e1_frozen": p,
                             "e1_tier2": p})
        return recs

    kw = {"claims_fn": claims, "gold_fn": gold_fn, "predict_fn": predict, "commit_fn": lambda p: None,
          "opened_fn": lambda: state["opened"], "verify_fn": lambda: {"choice": {"tier": 1, "plan": "B"}}}
    return state, kw, out


def test_reserve_r1_reads_no_labels_and_r2_scores(tmp_path, monkeypatch):
    state, kw, out = _synthetic(tmp_path, monkeypatch)
    res = reserve_eval.run(print, **kw)
    assert state["predict_saw_gold"] == 0                    # no label accessor during R1
    assert state["gold_calls"] == 1
    record = config.read_json(out / "predictions_record.json")
    assert record["predictions_sha256"] == config.sha256_file(out / "predictions.jsonl")
    assert res["claims"] == 6 and res["final"]["abstract_label_only"]["recall"] == 1.0
    with pytest.raises(reserve_eval.ReserveGuardError):     # never reopened
        reserve_eval.run(print, **kw)


def test_reserve_r2_crash_then_rescore_and_no_repredict(tmp_path, monkeypatch):
    state, kw, out = _synthetic(tmp_path, monkeypatch)
    calls = {"n": 0}
    real_gold = kw["gold_fn"]

    def crashing_gold():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated crash after opening")
        return real_gold()

    with pytest.raises(RuntimeError):
        reserve_eval.run(print, **(kw | {"gold_fn": crashing_gold}))
    digest = config.read_json(out / "predictions_record.json")["predictions_sha256"]

    def no_predict(m, rows):
        raise AssertionError("re-prediction after opening must never happen")

    res = reserve_eval.run(print, **(kw | {"gold_fn": crashing_gold, "predict_fn": no_predict}))
    assert res["predictions_sha256"] == digest
    events = [e["event"] for e in config.read_json(out / "scoring_record.json")]
    assert "rescore" in events and events[-1] == "scored"
    # tampering with the saved predictions blocks rescoring
    (out / "metrics.json").unlink()
    (out / "predictions.jsonl").write_text("{}\n")
    with pytest.raises(reserve_eval.ReserveGuardError):
        reserve_eval.run(print, **(kw | {"predict_fn": no_predict}))


def test_reserve_refuses_new_predictions_after_opening(tmp_path, monkeypatch):
    state, kw, out = _synthetic(tmp_path, monkeypatch)
    with pytest.raises(reserve_eval.ReserveGuardError, match="refused"):
        reserve_eval.run(print, **(kw | {"opened_fn": lambda: True}))
    assert not (out / "predictions.jsonl").exists()


def test_reserve_r1_refuses_without_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(reserve_eval, "MANIFEST", tmp_path / "missing.json")
    monkeypatch.setattr(reserve_eval, "OUT", tmp_path / "reserve")
    with pytest.raises(reserve_eval.ReserveGuardError, match="No freeze manifest"):
        reserve_eval.run(print, claims_fn=lambda: pytest.fail("unsealed without a manifest"))


# 6 -------------------------------------------------------------------------------------------- miniature dry run
@pytest.mark.dryrun
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_miniature_dry_run_all_stages(tmp_path):
    import os
    import subprocess
    import time
    from datetime import UTC, datetime

    mini = tmp_path / "mini"
    (mini / "results").mkdir(parents=True)
    (mini / "results" / "BUDGET.json").write_text(json.dumps(
        {"session_start_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z")}))
    env = dict(os.environ, FINAL_JRV_MINI=str(mini), FINAL_JRV_IG_MAX="16", FINAL_JRV_MINI_TIER1="1")
    marker = V3 / "protocol" / "access" / "scifact-internal-reserve.json"
    marker_before = marker.read_bytes() if marker.exists() else None
    t0 = time.time()
    # D-049: after the real run, collect/notebook/report/verify consume the Phase 2 independent verification of the
    # real artifacts and are exercised by `run_final.ps1 -Stage verify`; the dry run rehearses training to reserve.
    for stage in ("validate", "prepare", "screen", "cv", "freeze", "evaluate"):
        done = subprocess.run([sys.executable, "-B", str(V3 / "final_jrv_run.py"), stage], env=env, cwd=ROOT,
                              capture_output=True, text=True)
        assert done.returncode == 0, (stage, done.stdout[-2000:], done.stderr[-3000:])
    assert time.time() - t0 < 300
    for rel in ("results/FREEZE_MANIFEST.json", "results/reserve/metrics.json", "results/reserve/predictions.jsonl"):
        assert (mini / rel).exists(), rel
    assert json.loads((mini / "results" / "FREEZE_MANIFEST.json").read_text())["choice"]["tier"] == 1
    assert (marker.read_bytes() if marker.exists() else None) == marker_before   # real seal record untouched


# D-047 ---------------------------------------------------------------------------------------- completed-run guard
def test_completed_run_refuses_training_freeze_and_reserve_stages(tmp_path, monkeypatch, capsys):
    from final_jrv import orchestrate

    results = tmp_path / "results"
    (results / "reserve").mkdir(parents=True)
    monkeypatch.setattr(orchestrate, "RESULTS", results)
    monkeypatch.setattr(orchestrate, "RUNS", tmp_path / "runs")
    # isolation (D-050): never write the real run heartbeat or run log
    monkeypatch.setattr(orchestrate.budget, "STATUS_FILE", tmp_path / "runs" / "status.txt")
    monkeypatch.setattr(orchestrate, "RUN_LOG", tmp_path / "RUN_LOG.md")
    called = []
    monkeypatch.setattr(orchestrate, "STAGES", {n: (lambda n=n: called.append(n)) for n in orchestrate.STAGES})
    orchestrate.main(["cv"])                                   # not complete yet: allowed
    assert called == ["cv"]
    (results / "FREEZE_MANIFEST.json").write_text("{}")
    (results / "reserve" / "scoring_record.json").write_text("[]")
    for stage in ("validate", "prepare", "smoke", "screen", "cv", "freeze", "evaluate", "train-all"):
        with pytest.raises(SystemExit) as stop:
            orchestrate.main([stage])
        assert stop.value.code == 6
    assert called == ["cv"]                                    # nothing ran after completion
    for stage in ("collect", "notebook", "report", "verify"):
        orchestrate.main([stage])
    assert called[1:] == ["collect", "notebook", "report", "verify"]


def test_kernelspec_is_project_local_and_uses_venv(tmp_path, monkeypatch):
    from final_jrv import orchestrate

    monkeypatch.setenv("JUPYTER_DATA_DIR", str(ROOT / ".jupyter" / "data"))
    folder = orchestrate.ensure_kernelspec()
    spec = json.loads((folder / "kernel.json").read_text())
    assert folder.resolve().is_relative_to(ROOT)
    assert Path(spec["argv"][0]).resolve() == (ROOT / ".venv" / "Scripts" / "python.exe").resolve()
    assert spec["argv"][1:3] == ["-m", "ipykernel_launcher"]
    monkeypatch.setenv("JUPYTER_DATA_DIR", str(Path.home() / "jupyter-outside"))
    with pytest.raises(SystemExit):
        orchestrate.ensure_kernelspec()
