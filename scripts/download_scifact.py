"""Download the official SciFact release (https://github.com/allenai/scifact), verify the archive against the SHA-256
of the project's own copy, extract only data/corpus.jsonl to .cache/public/scifact/ (git-ignored) and verify it.
Nothing is republished by this repository. With --build-index, also build the BM25 and dense retrieval indexes
(cached in .cache/public/index/; the demo otherwise builds them on first use).

Corpus abstracts: S2ORC / Semantic Scholar, ODC-By 1.0; claims CC BY 4.0 (upstream LICENSE.md). See
THIRD_PARTY_NOTICES.md.
Usage: python scripts/download_scifact.py [--build-index]
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for rel in ("demo", "src", "v2/src", "v3/src"):
    sys.path.insert(0, str(ROOT / rel))

import public_bundle  # noqa: E402

if __name__ == "__main__":
    try:
        public_bundle.download_scifact()
    except Exception as error:  # noqa: BLE001
        sys.exit(f"FAILED: {error}")
    print("SciFact corpus verified.")
    if "--build-index" in sys.argv:
        import torch

        docs = public_bundle.documents()
        index = public_bundle.retriever(docs, "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Retrieval indexes ready for {len(index.lexical.ids)} abstracts.")
