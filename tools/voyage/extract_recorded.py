"""Inference-only extraction for the Interactive Evidence Voyage (Phase 3, D-053).

Runs the FROZEN checkpoints on CPU, on development (training-pool, never reserve) examples only, and writes
tools/voyage/recorded_inference.json. Nothing is trained, calibrated or written outside .tmp/phase3 and that file.

Contents:
* encoder facts (hidden size, layers, heads, vocabulary, parameter counts) read from the loaded FINAL_A model;
* tokenizer output for a development claim and one of its evidence sentences (real WordPiece pieces and IDs);
* the window plan of a long development evidence abstract (real token counts, frozen max length);
* last-layer self-attention of FINAL_A on the claim tokens (all 12 heads) and a few real embedding dimensions;
* a CPU reproduction check: the C1 fold-0 checkpoint re-scores fold-0 held-out pairs on CPU, compared with the
  window logits saved during cross-validation (saved under bf16 on GPU, so small differences are expected).

Selection rules are fixed in code (no hand-picking). Run from the project root:
    .\\.venv\\Scripts\\python.exe tools\\voyage\\extract_recorded.py
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SANDBOX = ROOT / ".tmp" / "phase3"
SANDBOX.mkdir(parents=True, exist_ok=True)
for p in (ROOT / "src", ROOT / "v2" / "src", ROOT / "v3" / "src"):
    sys.path.insert(0, str(p))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from final_jrv import budget  # noqa: E402

# heartbeat and run log are redirected into the sandbox before anything else runs
budget.STATUS_FILE = SANDBOX / "status.txt"
if hasattr(budget, "RUN_LOG"):
    budget.RUN_LOG = SANDBOX / "RUN_LOG.md"

from transformers import AutoTokenizer  # noqa: E402

from final_jrv.config import RESULTS, RUNS, load, read_json, scibert_path  # noqa: E402
from final_jrv.data import Encoder  # noqa: E402
from final_jrv.model import collate  # noqa: E402
from final_jrv.train import infer, load_model  # noqa: E402
from papersentry_v3.access import shared_corpus, training_pool  # noqa: E402

OUT = ROOT / "tools" / "voyage" / "recorded_inference.json"
SEED_DIR = "seed-231000814"


def r4(x):
    return [round(float(v), 4) for v in x]


def main():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    cfg = load()
    man = read_json(RESULTS / "FREEZE_MANIFEST.json")
    max_len = man["preprocessing"]["max_len"]
    tok = AutoTokenizer.from_pretrained(str(scibert_path()), local_files_only=True)
    enc = Encoder(tok, max_len, cfg["input"]["claim_max_tokens"], cfg["input"]["title_max_tokens"])
    pool = {r["id"]: r for r in training_pool()}
    docs = shared_corpus()
    folds = read_json(ROOT / "v3" / "protocol" / "folds_A.json")
    fold_of = {int(k): v for k, v in folds["fold_of"].items()}

    # Rule 1 (windowing demo): the training-pool evidence abstract with the most WordPiece tokens; ties by ids.
    best = None
    for cid in sorted(pool):
        for doc in sorted(pool[cid]["evidence"], key=int):
            d = docs[int(doc)]
            n = sum(len(tok(s, add_special_tokens=False)["input_ids"]) for s in d["abstract"])
            if best is None or n > best[0]:
                best = (n, cid, int(doc))
    _, wcid, wdoc = best
    row, d = pool[wcid], docs[wdoc]
    gold_sents = sorted({s for r in row["evidence"][str(wdoc)] for s in r["sentences"]})
    windows = enc.windows(row["claim"], d["title"], d["abstract"])
    claim_ids = tok(row["claim"], add_special_tokens=False)["input_ids"]
    title_ids = tok(d["title"], add_special_tokens=False)["input_ids"]
    window_demo = {
        "claim_id": wcid, "doc_id": wdoc, "claim": row["claim"], "title": d["title"],
        "label": row["evidence"][str(wdoc)][0]["label"], "gold_sentences": gold_sents, "fold": fold_of.get(wcid),
        "sentences": [{"text": s, "tokens": len(tok(s, add_special_tokens=False)["input_ids"])} for s in d["abstract"]],
        "claim_tokens": len(claim_ids), "claim_tokens_used": min(len(claim_ids), cfg["input"]["claim_max_tokens"]),
        "title_tokens": len(title_ids), "title_tokens_used": min(len(title_ids), cfg["input"]["title_max_tokens"]),
        "max_len": max_len,
        "windows": [{"start": e.start if hasattr(e, "start") else None, "kept": e.kept, "length": len(e.input_ids),
                     "first_truncated": bool(e.first_truncated)} for e in windows],
    }
    off = 0
    for w in window_demo["windows"]:
        w["start"] = off
        off += w["kept"]

    # Tokenizer demo: the same claim and its first gold rationale sentence
    sent = d["abstract"][gold_sents[0]]

    def pieces(text):
        out = []
        for word in text.split():
            ids = tok(word, add_special_tokens=False)["input_ids"]
            out.append({"word": word, "pieces": tok.convert_ids_to_tokens(ids), "ids": ids})
        return out

    full = tok(row["claim"], sent, truncation=False)
    tokenizer_demo = {
        "claim": row["claim"], "sentence": sent, "claim_words": pieces(row["claim"]), "sentence_words": pieces(sent),
        "pair_tokens": tok.convert_ids_to_tokens(full["input_ids"]), "pair_ids": full["input_ids"],
        "token_type_ids": full["token_type_ids"], "special": {"[CLS]": tok.cls_token_id, "[SEP]": tok.sep_token_id,
                                                              "[PAD]": tok.pad_token_id, "[UNK]": tok.unk_token_id,
                                                              "[MASK]": tok.mask_token_id},
        "vocab_size": tok.vocab_size, "lowercase": bool(getattr(tok, "do_lower_case", True)),
    }

    # FINAL_A: facts, attention and embeddings on the claim
    final_dir = (ROOT / man["files"]["weights"]["path"]).parent
    model = load_model(final_dir, dev, True)
    c = model.encoder.config
    n_all = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    facts = {"hidden_size": c.hidden_size, "num_hidden_layers": c.num_hidden_layers,
             "num_attention_heads": c.num_attention_heads, "intermediate_size": c.intermediate_size,
             "vocab_size": c.vocab_size, "max_position_embeddings": c.max_position_embeddings,
             "head_dim": c.hidden_size // c.num_attention_heads, "hidden_act": c.hidden_act,
             "parameters_total": n_all, "parameters_encoder": n_enc,
             "parameters_label_head": sum(p.numel() for p in model.label_head.parameters()),
             "parameters_rationale_head": sum(p.numel() for p in model.rationale_head.parameters()),
             "weights": man["files"]["weights"]["path"], "weights_sha256": man["files"]["weights"]["sha256"]}
    e = windows[0]
    batch = collate([(e, 0, [], 0.0, 1.0, 1.0, 0)], tok.pad_token_id, dev)
    with torch.no_grad():
        out = model.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                            token_type_ids=batch["token_type_ids"], output_attentions=True)
    n_head = 1 + min(len(claim_ids), cfg["input"]["claim_max_tokens"]) + 1
    toks = tok.convert_ids_to_tokens(e.input_ids[:n_head])
    last = out.attentions[-1][0]  # [heads, L, L]
    attention = {"layer": c.num_hidden_layers, "tokens": toks,
                 "heads": [[r4(row_) for row_ in last[h, :n_head, :n_head].tolist()] for h in range(last.shape[0])],
                 "cls_to_claim_mass": [round(float(last[h, 0, 1:n_head - 1].sum()), 4) for h in range(last.shape[0])],
                 "note": "rows renormalised: NO (these are the raw softmax weights restricted to the claim block; "
                         "each full row also attends to the title and abstract tokens)"}
    emb = model.encoder.embeddings.word_embeddings.weight
    embedding = {"dims_shown": 8, "tokens": [{"token": t, "id": int(i), "values": r4(emb[int(i), :8].tolist())}
                                             for t, i in zip(toks, e.input_ids[:n_head])]}
    win_logits = infer(model, {(wcid, wdoc): windows}, [(wcid, wdoc)], dev, tok.pad_token_id, False)[(wcid, wdoc)]
    final_windows = [{"offset": int(o), "logits": r4(lg), "rationale_probs": r4(rp)} for o, lg, rp in win_logits]
    del model

    # CPU reproduction: C1 fold-0 checkpoint vs saved CV window logits (first 6 saved pairs of fold 0)
    unit = RUNS / "C1" / "fold-0" / SEED_DIR
    saved = json.loads((unit / "outer_scores.json").read_text(encoding="utf-8"))[:6]
    m0 = load_model(unit, dev, True)
    keys, encoded = [], {}
    for cid, doc, _ in saved:
        dd = docs[int(doc)]
        encoded[(cid, doc)] = enc.windows(pool[cid]["claim"], dd["title"], dd["abstract"])
        keys.append((cid, doc))
    mine = infer(m0, encoded, keys, dev, tok.pad_token_id, False)
    diffs, rdiffs, argmax_same = [], [], 0
    total = 0
    for cid, doc, wins in saved:
        for (o1, l1, r1), (o2, l2, r2) in zip(wins, mine[(cid, doc)]):
            diffs.append(float(np.max(np.abs(np.asarray(l1) - l2))))
            rdiffs.append(float(np.max(np.abs(np.asarray(r1) - r2))))
            argmax_same += int(np.argmax(l1) == np.argmax(l2))
            total += 1
    reproduction = {"checkpoint": "v3/runs/FINAL_JRV/C1/fold-0/seed-231000814/best.pt", "device": "cpu",
                    "pairs": len(saved), "windows": total, "max_abs_logit_diff": max(diffs),
                    "max_abs_rationale_prob_diff": max(rdiffs), "argmax_agreement": f"{argmax_same}/{total}",
                    "note": "saved CV scores were produced on GPU under bf16 autocast; CPU float32 is compared"}

    result = {"selection_rules": {
        "window_demo": "training-pool evidence abstract with the most WordPiece tokens (ties: lowest claim id, doc id)",
        "tokenizer_demo": "same claim and its first gold rationale sentence",
        "attention": "FINAL_A, last layer, all heads, restricted to [CLS] + claim + [SEP]",
        "reproduction": "first 6 saved fold-0 pairs"},
        "model_facts": facts, "tokenizer": tokenizer_demo, "windowing": window_demo, "attention": attention,
        "embedding": embedding, "final_a_windows_on_window_demo": final_windows, "cpu_reproduction": reproduction,
        "disclosure": "Development (training-pool) data only; FINAL_A was trained on the whole training pool, so the "
                      "attention example is a training claim. No reserve claim, label or prediction is used."}
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"facts": facts, "window_demo": {k: window_demo[k] for k in ("claim_id", "doc_id", "fold")},
                      "windows": window_demo["windows"], "reproduction": reproduction}, indent=1))


if __name__ == "__main__":
    main()
