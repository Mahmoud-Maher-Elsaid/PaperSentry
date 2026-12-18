"""Run PaperSentry V3 tooling with caches, temporary files and model lookups kept under v3/.cache (offline)."""

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
V3 = Path(__file__).resolve().parent
ROOT = V3.parent

for name, relative in {
    "TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp", "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub",
    "TORCH_HOME": "torch", "CUDA_CACHE_PATH": "cuda", "MPLCONFIGDIR": "matplotlib", "XDG_CACHE_HOME": ".",
}.items():
    target = V3 / ".cache" / relative
    if not target.resolve().is_relative_to(V3 / ".cache"):
        raise ValueError(f"Refusing redirected V3 cache: {target}")
    target.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(target)
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false")
sys.path[:0] = [str(V3 / "src"), str(ROOT / "v2" / "src"), str(ROOT / "src")]

from papersentry_v3.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
