"""Write models/PUBLIC_MODEL_MANIFEST.json (committed) from the bundle MANIFEST.json, the Hub repo id and its pinned
revision, the pinned MiniLM retriever and the official SciFact release (D-062).

Usage: python tools/model_release/write_public_manifest.py <repo_id> <revision> [bundle_dir]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models" / "PUBLIC_MODEL_MANIFEST.json"


def main(repo_id: str, revision: str, bundle: Path) -> dict:
    from huggingface_hub import HfApi

    files = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    mf = bundle / "MANIFEST.json"
    files["MANIFEST.json"] = {"sha256": __import__("hashlib").sha256(mf.read_bytes()).hexdigest(),
                              "bytes": mf.stat().st_size, "kind": "file list with hashes (this release)"}
    freeze = json.loads((ROOT / "v3/results/FINAL_JRV/FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    dense = json.loads((ROOT / "models" / "assets.json").read_text(encoding="utf-8"))["dense"]
    info = HfApi(token=False).model_info(dense["repository"], revision=dense["revision"], files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    archive = ROOT / "data" / "archives" / "data.tar.gz"
    sys.path.insert(0, str(ROOT / "demo"))
    from public_bundle import sha256

    value = {
        "schema": 1,
        "purpose": "Pinned, hash-verified download of the frozen FINAL_JRV model and the data the demo needs "
                   "(scripts/download_model.py, scripts/download_scifact.py, demo public-bundle mode).",
        "model": {
            "repo_id": repo_id, "revision": revision, "url": f"https://huggingface.co/{repo_id}",
            "licence": "CC BY-NC 4.0 (weights, config, calibration, card); inference.py MIT; base model Apache-2.0",
            "files": {name: {k: item[k] for k in ("sha256", "bytes", "kind", "source_sha256") if k in item}
                      for name, item in files.items()},
        },
        "frozen": {"weights_sha256": freeze["files"]["weights"]["sha256"],
                   "calibration_sha256": freeze["files"]["calib"]["sha256"],
                   "derivation": "model.safetensors is a weights-only export of the frozen best.pt (all 203 tensors "
                                 "equal); calibration.json is a byte-identical copy (docs/final/"
                                 "MODEL_EQUIVALENCE_REPORT.md)"},
        "decision": freeze["decision"],
        "retriever": {"repo_id": dense["repository"], "revision": dense["revision"], "licence": "Apache-2.0",
                      "use": "off the shelf (not fine-tuned); corpus embeddings rebuilt locally",
                      "files": dense["files"], "bytes": sum(sizes[name] for name in dense["files"])},
        "scifact": {"url": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
                    "sha256": sha256(archive), "bytes": archive.stat().st_size, "member": "data/corpus.jsonl",
                    "corpus_sha256": sha256(ROOT / "data" / "raw" / "scifact" / "corpus.jsonl"),
                    "licence": "corpus abstracts ODC-By 1.0 (from S2ORC); see THIRD_PARTY_NOTICES.md",
                    "note": "hashes recorded from the project's own copy of the official release"},
    }
    OUT.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")
    return value


if __name__ == "__main__":
    bundle = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / ".tmp" / "hub_build" / "bundle"
    print(json.dumps(main(sys.argv[1], sys.argv[2], bundle), indent=1)[:3000])
