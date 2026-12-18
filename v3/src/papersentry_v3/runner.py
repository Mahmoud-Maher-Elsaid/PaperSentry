"""Per-run records: configuration digest, input and source fingerprints, wall time and peak GPU memory."""

import time
import traceback
from datetime import UTC, datetime

from papersentry.utils.paths import local, sha256, write_json
from papersentry_v3.paths import V3, contained, digest

PRESENTATION = frozenset({"report.py", "figures.py", "__main__.py"})


def source_fingerprints() -> dict[str, str]:
    files = [p for p in sorted(local("src", "papersentry").rglob("*.py")) if p.name not in PRESENTATION]
    files += [local("v2", "src", "papersentry_v2", "inputs.py")]
    files += sorted((V3 / "src" / "papersentry_v3").rglob("*.py"))
    return {p.relative_to(local()).as_posix(): sha256(p) for p in files}


class RunRecorder:
    """Context manager that always writes v3/runs/<run_id>/record.json, including on failure."""

    def __init__(self, run_id: str, cfg: dict, inputs: dict[str, str]):
        self.run_id, self.cfg, self.inputs = run_id, cfg, inputs
        self.metrics: dict = {}
        self.path = contained("runs", run_id, "record.json")

    def __enter__(self):
        self.started = datetime.now(UTC).isoformat()
        self.clock = time.perf_counter()
        self.cuda = False
        try:
            import torch

            self.cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
            if self.cuda:
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        return self

    def __exit__(self, kind, error, trace):
        record = {"run_id": self.run_id, "started": self.started, "finished": datetime.now(UTC).isoformat(),
                  "wall_seconds": round(time.perf_counter() - self.clock, 3), "config": self.cfg,
                  "config_digest": digest(self.cfg), "inputs": self.inputs, "sources": source_fingerprints(),
                  "metrics": self.metrics, "status": "completed" if kind is None else "failed"}
        if kind is not None:
            record["error"] = "".join(traceback.format_exception_only(kind, error)).strip()
        if self.cuda:
            import torch

            record["gpu"] = {"name": torch.cuda.get_device_name(0),
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                             "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        write_json(self.path, record)
        return False
