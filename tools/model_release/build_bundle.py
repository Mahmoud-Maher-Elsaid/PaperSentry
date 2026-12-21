"""Build the FINAL_JRV inference bundle for the Hugging Face Hub (D-062). Reads frozen files, writes ONLY under
.tmp/hub_build/bundle/ (or the folder given). No frozen file is modified.

Usage: python tools/model_release/build_bundle.py [out_dir]
The model card (README.md) is written by tools/model_release/model_card.py, and MANIFEST.json by --manifest after it:
    python tools/model_release/build_bundle.py            # weights, config, calibration, tokenizer, code, licences
    python tools/model_release/model_card.py               # README.md (numbers from summary.json)
    python tools/model_release/build_bundle.py --manifest  # MANIFEST.json over every bundle file
"""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / ".tmp" / "hub_build" / "bundle"
FREEZE = ROOT / "v3" / "results" / "FINAL_JRV" / "FREEZE_MANIFEST.json"
LICENCE_DIR = ROOT / ".tmp" / "hub_build"          # fetched licence texts (see MODEL_RELEASE_RIGHTS.md)
CC_BY_NC = LICENCE_DIR / "dl_cc" / "legalcode.txt"
APACHE = LICENCE_DIR / "apache_scibert_LICENSE.txt"
SOURCE_FILES = ["v3/src/final_jrv/data.py", "v3/src/final_jrv/model.py", "v3/src/final_jrv/train.py",
                "v3/src/final_jrv/decide.py"]
PRIVATE = re.compile(r"(?i)([a-z]:[\\/]|/users/|/home/|\.cache|maher\b|@[a-z0-9-]+\.|hf_[a-z0-9]{10}|ghp_|token\")")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def build(out: Path) -> dict:
    import torch
    from safetensors.torch import save_file

    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    weights, calib = (ROOT / freeze["files"][k]["path"] for k in ("weights", "calib"))
    for k in ("weights", "calib"):
        assert sha(ROOT / freeze["files"][k]["path"]) == freeze["files"][k]["sha256"], k
    for rel in SOURCE_FILES:   # the code copied into inference.py is the frozen code
        assert sha(ROOT / rel) == freeze["source_sha256"][rel], rel
    assets = json.loads((ROOT / "models" / "assets.json").read_text(encoding="utf-8"))["scientific"]
    snapshot = ROOT / assets["path"]
    for name, digest in assets["files"].items():
        assert sha(snapshot / name) == digest, name
    cfg = __import__("yaml").safe_load((ROOT / freeze["config"]["path"]).read_text(encoding="utf-8"))
    assert sha(ROOT / freeze["config"]["path"]) == freeze["config"]["sha256"]

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # 1. weights only: the frozen state dict holds 203 float32 tensors and nothing else
    state = torch.load(weights, map_location="cpu", weights_only=True)
    assert all(torch.is_tensor(v) for v in state.values())
    save_file({k: v.contiguous() for k, v in state.items()}, str(out / "model.safetensors"),
              metadata={"format": "pt", "source_sha256": freeze["files"]["weights"]["sha256"]})
    # 2. calibration: byte-identical copy when it holds no path or private text
    text = calib.read_text(encoding="utf-8")
    assert not PRIVATE.search(text), "calibration file holds private text; write a derived copy instead"
    shutil.copyfile(calib, out / "calibration.json")
    # 3. tokenizer: vocab.txt byte-identical; tokenizer_config.json / special_tokens_map.json state the settings
    #    AutoTokenizer derived from the snapshot (which has no tokenizer config of its own)
    shutil.copyfile(snapshot / "vocab.txt", out / "vocab.txt")
    special = {"unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]", "cls_token": "[CLS]",
               "mask_token": "[MASK]"}
    write_json(out / "special_tokens_map.json", special)
    write_json(out / "tokenizer_config.json", {"tokenizer_class": "BertTokenizer", "do_lower_case": True,
                                               "do_basic_tokenize": True, "never_split": None,
                                               "tokenize_chinese_chars": True, "strip_accents": None,
                                               "clean_up_tokenization_spaces": True, **special})
    # 4. config.json: architecture, heads, labels, input format and windowing; no paths
    encoder = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    cand = cfg["candidates"][freeze["choice"]["candidate"]]
    write_json(out / "config.json", {
        "model_type": "papersentry-final-jrv",
        "architecture": "JointVerifier (shared SciBERT encoder, [CLS] label head, per-sentence [SEP] rationale head)",
        "base_model": {"repo_id": assets["repository"], "revision": assets["revision"]},
        "encoder": encoder,
        "heads": {"label_head": {"input": "final hidden state of [CLS]", "shape": [encoder["hidden_size"], 3]},
                  "rationale_head": {"input": "final hidden state of each sentence's closing [SEP]",
                                     "shape": [encoder["hidden_size"], 1], "activation": "sigmoid"},
                  "dropout": cfg["train"]["dropout"], "dropout_note": "inactive at inference (eval mode)"},
        "labels": {"0": "NEI", "1": "SUPPORT", "2": "CONTRADICT"},
        "input": {"format": "[CLS] claim [SEP] title [SEP] s1 [SEP] s2 [SEP] ... sn [SEP]",
                  "token_type_ids": "0 for [CLS] claim [SEP]; 1 for the title, the sentences and their [SEP]s",
                  "max_len": freeze["preprocessing"]["max_len"],
                  "claim_max_tokens": freeze["preprocessing"]["input"]["claim_max_tokens"],
                  "title_max_tokens": freeze["preprocessing"]["input"]["title_max_tokens"]},
        "windowing": {"rule": "whole-sentence windows: an abstract that does not fit max_len is split into "
                              "consecutive sentence-aligned windows, each re-reading the claim and the title; only "
                              "a single sentence longer than a whole window is truncated",
                      "aggregation": "aggregate_abstract (see calibration.json for T, tau_label, tau_rat, k)"},
        "inference": {"batch": 64, "order": "windows sorted by token length",
                      "precision": "float32 on CPU; bfloat16 autocast on CUDA (as in evaluation)"},
        "training": {"candidate": freeze["choice"]["candidate"], "rationale_lambda": cand["rationale_lambda"],
                     "n_neg": cand["n_neg"], "plan": freeze["choice"]["plan"],
                     "fixed_epochs": freeze["choice"]["fixed_epochs"], "seed": freeze["seed"]},
        "decision": freeze["decision"],
        "frozen_source": {"weights_sha256": freeze["files"]["weights"]["sha256"],
                          "calibration_sha256": freeze["files"]["calib"]["sha256"],
                          "freeze_git_head": freeze["git_head_at_freeze"], "frozen_at_utc": freeze["frozen_at_utc"]},
    })
    # 5. code and licences
    shutil.copyfile(HERE / "inference.py", out / "inference.py")
    shutil.copyfile(CC_BY_NC, out / "LICENSE")
    shutil.copyfile(APACHE, out / "LICENSE-APACHE-2.0-SciBERT.txt")
    shutil.copyfile(HERE / "NOTICE", out / "NOTICE")
    return {"weights": str(weights.relative_to(ROOT)), "out": str(out)}


DERIVED = {
    "model.safetensors": ("weights", "torch.load(weights_only=True) of the frozen state dict, saved with "
                          "safetensors.torch.save_file; all 203 tensors equal (torch.equal), no other state"),
    "tokenizer_config.json": ("tokenizer", "settings AutoTokenizer derived from the SciBERT snapshot, which has no "
                              "tokenizer config; token IDs proven identical (MODEL_EQUIVALENCE_REPORT.md)"),
    "special_tokens_map.json": ("tokenizer", "special tokens of the same tokenizer"),
    "config.json": ("config", "written from the frozen config, freeze manifest and SciBERT config.json"),
}


def manifest(out: Path) -> dict:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    assets = json.loads((ROOT / "models" / "assets.json").read_text(encoding="utf-8"))["scientific"]
    identical = {"calibration.json": ("frozen calibration", freeze["files"]["calib"]["path"],
                                      freeze["files"]["calib"]["sha256"]),
                 "vocab.txt": ("allenai/scibert_scivocab_uncased@" + assets["revision"], "vocab.txt",
                               assets["files"]["vocab.txt"])}
    files = {}
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json"):
        name = path.relative_to(out).as_posix()
        item = {"sha256": sha(path), "bytes": path.stat().st_size}
        if name in identical:
            source, rel, digest = identical[name]
            assert digest == item["sha256"], name
            item |= {"kind": "byte-identical copy", "source": source, "source_file": rel.split("/")[-1],
                     "source_sha256": digest}
        elif name in DERIVED:
            kind, method = DERIVED[name]
            item |= {"kind": "derived", "method": method}
            if kind == "weights":
                item["source_sha256"] = freeze["files"]["weights"]["sha256"]
                item["source_file"] = "best.pt (frozen FINAL_A checkpoint, not published)"
        else:
            item["kind"] = "written for this release"
        files[name] = item
    value = {"model": "PaperSentry FINAL_JRV (Plan A, candidate C1)", "files": files,
             "frozen_weights_sha256": freeze["files"]["weights"]["sha256"],
             "frozen_calibration_sha256": freeze["files"]["calib"]["sha256"]}
    write_json(out / "MANIFEST.json", value)
    return value


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target = Path(args[0]) if args else OUT
    if "--manifest" in sys.argv:
        m = manifest(target)
        print(json.dumps({k: v["sha256"][:12] + " " + str(v["bytes"]) for k, v in m["files"].items()}, indent=1))
    else:
        print(build(target))
