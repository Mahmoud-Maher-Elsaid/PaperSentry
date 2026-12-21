"""Public-bundle mode (D-062): the pinned, hash-verified FINAL_JRV download used by the demo from a fresh clone.

* manifest integrity (always runs, offline);
* a downloaded file whose SHA-256 differs from the manifest is deleted and refused (always runs, offline);
* the public bundle reproduces the frozen decisions and retrieval in tests/fixtures/public_bundle_expected.json
  (runs once `scripts/download_model.py` and `scripts/download_scifact.py` have been run; skipped otherwise);
* the Hub files at the pinned revision carry the manifest hashes (needs the network; skipped when offline).
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for rel in ("demo", "v2/src", "v3/src"):
    if str(ROOT / rel) not in sys.path:
        sys.path.insert(0, str(ROOT / rel))

import public_bundle  # noqa: E402

HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
REQUIRED = {"model.safetensors", "config.json", "calibration.json", "vocab.txt", "tokenizer_config.json",
            "special_tokens_map.json", "inference.py", "LICENSE", "NOTICE", "README.md", "MANIFEST.json"}


def test_public_manifest_integrity():
    m = public_bundle.manifest()
    assert HEX40.match(m["model"]["revision"]), "the Hub revision must be pinned to a commit SHA"
    assert HEX40.match(m["retriever"]["revision"])
    assert REQUIRED <= set(m["model"]["files"])
    for item in m["model"]["files"].values():
        assert HEX64.match(item["sha256"]) and isinstance(item["bytes"], int) and item["bytes"] > 0
    assert all(HEX64.match(v) for v in m["retriever"]["files"].values())
    assert HEX64.match(m["scifact"]["sha256"]) and HEX64.match(m["scifact"]["corpus_sha256"])
    freeze = json.loads((ROOT / "v3/results/FINAL_JRV/FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    weights = m["model"]["files"]["model.safetensors"]
    assert weights["kind"] == "derived" and weights["source_sha256"] == freeze["files"]["weights"]["sha256"]
    assert m["model"]["files"]["calibration.json"]["sha256"] == freeze["files"]["calib"]["sha256"]
    assert m["decision"] == freeze["decision"]
    assert m["frozen"]["weights_sha256"] == freeze["files"]["weights"]["sha256"]


def test_hash_mismatch_is_refused(tmp_path, monkeypatch):
    import huggingface_hub

    def fake_download(repo_id, filename, revision=None, local_dir=None, **_):
        path = Path(local_dir) / filename
        path.write_bytes(b"not the published file")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(public_bundle, "ROOT", tmp_path)
    folder = tmp_path / "bundle"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        public_bundle._hub_files("owner/repo", "0" * 40, {"model.safetensors": {"sha256": "a" * 64, "bytes": 1}},
                                 folder, log=lambda *_: None)
    assert not (folder / "model.safetensors").exists(), "a file that fails verification must be deleted"


def test_public_bundle_reproduces_frozen_decisions():
    st = public_bundle.status()
    if not st["available"]:
        pytest.skip("requires the downloaded public bundle: run scripts/download_model.py and "
                    "scripts/download_scifact.py")
    fixture = json.loads((ROOT / "tests/fixtures/public_bundle_expected.json").read_text(encoding="utf-8"))
    pipe = public_bundle.public_pipeline("cpu")
    for item in fixture["retrieval"][:10]:
        assert [h.doc_id for h in pipe.retriever.search(item["claim"], len(item["pool"]))] == item["pool"]
    for item in fixture["demo"]:
        got = [(d["doc_id"], d["label"], d["rationale"], d["confidence"]) for d in pipe.verify(item["claim"])]
        want = [(d["doc_id"], d["label"], d["rationale"], d["confidence"]) for d in item["decisions_cpu"]]
        assert got == want


def test_hub_files_match_manifest_online():
    from huggingface_hub import HfApi

    m = public_bundle.manifest()
    try:
        info = HfApi(token=False).model_info(m["model"]["repo_id"], revision=m["model"]["revision"],
                                             files_metadata=True)
    except Exception as error:  # noqa: BLE001 - offline or Hub unavailable
        pytest.skip(f"Hugging Face Hub not reachable: {type(error).__name__}")
    assert info.sha == m["model"]["revision"]
    sizes = {s.rfilename: s.size for s in info.siblings}
    lfs = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
    for name, item in m["model"]["files"].items():
        assert sizes.get(name) == item["bytes"], name
        if name in lfs:
            assert lfs[name] == item["sha256"], name
