"""GPU utilisation, memory, temperature and power sampling with nvidia-smi (no extra packages)."""

import shutil
import subprocess
import threading
import time

FIELDS = ("utilization.gpu", "memory.used", "temperature.gpu", "power.draw")


def _query() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
        values = [float(v) if v.strip() not in ("[N/A]", "N/A", "") else None for v in out.split(",")]
        return dict(zip(("util_pct", "mem_used_mib", "temp_c", "power_w"), values, strict=True))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class GpuSampler:
    """Background sampler; ``window()`` summarises samples since the previous call (one epoch)."""

    def __init__(self, interval: float = 5.0):
        self.interval = interval
        self.samples: list[dict] = []
        self._mark = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.available = _query() is not None

    def _run(self):
        while not self._stop.is_set():
            sample = _query()
            if sample:
                self.samples.append(sample)
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.available:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=15)
        return False

    @staticmethod
    def summarise(samples: list[dict]) -> dict:
        if not samples:
            return {"samples": 0}

        def stat(key, fn):
            values = [s[key] for s in samples if s.get(key) is not None]
            return round(fn(values), 1) if values else None

        return {"samples": len(samples), "util_mean_pct": stat("util_pct", lambda v: sum(v) / len(v)),
                "util_max_pct": stat("util_pct", max), "mem_used_max_mib": stat("mem_used_mib", max),
                "temp_max_c": stat("temp_c", max), "power_mean_w": stat("power_w", lambda v: sum(v) / len(v))}

    def window(self) -> dict:
        chunk = self.samples[self._mark:]
        self._mark = len(self.samples)
        return self.summarise(chunk)

    def total(self) -> dict:
        return self.summarise(self.samples)


def snapshot() -> dict:
    started = time.time()
    return {"at": started, **(_query() or {"available": False})}
