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
    assert len(items) == 1                                   # only the window holding sentence 10
    e, _, targets, *_ = items[0]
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
