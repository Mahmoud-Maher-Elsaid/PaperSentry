"""Run PaperSentry V2 using the existing workspace interpreter and assets."""

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
V2 = Path(__file__).resolve().parent
ROOT = V2.parent

for name, relative in {
    "TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp", "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub",
    "HF_XET_CACHE": "hf/xet", "TORCH_HOME": "torch", "CUDA_CACHE_PATH": "cuda",
    "MPLCONFIGDIR": "matplotlib", "XDG_CACHE_HOME": ".", "XDG_CONFIG_HOME": "config",
    "JOBLIB_TEMP_FOLDER": "joblib", "PIP_CACHE_DIR": "pip", "IPYTHONDIR": "ipython",
}.items():
    target = V2 / ".cache" / relative
    if not target.resolve().is_relative_to(V2 / ".cache"):
        raise ValueError(f"Refusing redirected V2 cache: {target}")
    target.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(target)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path[:0] = [str(V2 / "src"), str(ROOT / "src")]

from papersentry_v2.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
