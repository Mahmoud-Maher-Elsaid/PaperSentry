"""Download the frozen FINAL_JRV model from the Hugging Face Hub at the pinned revision, and the off-the-shelf MiniLM
retriever from its original repository at its pinned revision, then verify every file's SHA-256 against
models/PUBLIC_MODEL_MANIFEST.json. Files go to models/final_jrv/ and models/all-MiniLM-L6-v2/ (git-ignored).
A file that fails verification is deleted and refused. Interrupted downloads resume. No token is needed.

Usage: python scripts/download_model.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for rel in ("demo", "src", "v2/src", "v3/src"):
    sys.path.insert(0, str(ROOT / rel))

import public_bundle  # noqa: E402

if __name__ == "__main__":
    m = public_bundle.manifest()
    total = sum(f["bytes"] for f in m["model"]["files"].values()) + m["retriever"]["bytes"]
    print(f"Model licence: {m['model']['licence']}. Download size about {total / 1e6:.0f} MB.")
    try:
        public_bundle.download_model()
    except Exception as error:  # noqa: BLE001
        sys.exit(f"FAILED: {error}")
    print("All model files verified against models/PUBLIC_MODEL_MANIFEST.json.")
