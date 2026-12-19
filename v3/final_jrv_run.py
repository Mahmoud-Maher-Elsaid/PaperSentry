"""FINAL_JRV entry point: offline, every cache and temporary file inside the project (called by run_final.ps1)."""

import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
V3 = Path(__file__).resolve().parent
ROOT = V3.parent
for name, relative in {"HF_HOME": ".cache/hf", "TRANSFORMERS_CACHE": ".cache/hf", "TORCH_HOME": ".cache/torch",
                       "PIP_CACHE_DIR": ".cache/pip", "TMP": ".tmp", "TEMP": ".tmp", "TMPDIR": ".tmp",
                       "MPLCONFIGDIR": ".cache/mpl", "CUDA_CACHE_PATH": ".cache/cuda",
                       "JUPYTER_CONFIG_DIR": ".jupyter/config", "JUPYTER_DATA_DIR": ".jupyter/data",
                       "JUPYTER_RUNTIME_DIR": ".jupyter/runtime", "JUPYTER_PATH": ".jupyter/data",
                       "IPYTHONDIR": ".ipython"}.items():
    target = (ROOT / relative).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError(f"Refusing a cache outside the project: {target}")
    target.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(target)
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false", PYTHONHASHSEED=os.environ.get("PYTHONHASHSEED", "231000814"))
os.environ["PATH"] = str(ROOT / ".venv" / "Scripts") + os.pathsep + os.environ.get("PATH", "")   # venv tools first
for path in (ROOT / "src", ROOT / "v2" / "src", V3 / "src"):
    sys.path.insert(0, str(path))

from final_jrv.orchestrate import main  # noqa: E402

if __name__ == "__main__":
    main()
