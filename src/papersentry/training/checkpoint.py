"""Atomic generation checkpoints with a verified manifest pointer."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from papersentry.utils.paths import local, read_json, sha256, write_json


class Checkpoints:
    def __init__(self, directory: Path, signature: str):
        self.directory = local(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index = self.directory / "index.json"
        self.signature = signature

    def metadata(self) -> dict:
        if not self.index.exists():
            return {"signature": self.signature}
        index = read_json(self.index)
        if index["signature"] != self.signature:
            raise ValueError(f"Incompatible checkpoint signature at {self.index}")
        return index

    def load(self, which: str, device: str | torch.device = "cpu") -> dict | None:
        reference = self.metadata().get(which)
        if reference is None:
            return None
        path = local(self.directory, reference["file"])
        if path.parent != self.directory or not path.is_file() or sha256(path) != reference["sha256"]:
            raise ValueError(f"Checkpoint {which} failed SHA-256 verification: {path}")
        return torch.load(path, map_location=device, weights_only=True)

    def save(self, state: dict, best: bool) -> None:
        index = self.metadata()
        path = self.directory / f"epoch-{state['epoch']:04}.pt"
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.directory, prefix=".checkpoint-", delete=False) as handle:
                temporary = Path(handle.name)
                torch.save(state, handle)
                handle.flush()
                os.fsync(handle.fileno())
            digest = sha256(temporary)
            temporary.replace(path)
            index["last"] = {"file": path.name, "sha256": digest}
            if best:
                index["best"] = index["last"]
            write_json(self.index, index)
            # Each SciBERT epoch holds weights plus AdamW state (about 1.3 GB). Only the resumable "last"
            # and the selected "best" generations are referenced, so prune the rest after the index commits.
            keep = {index["last"]["file"], index.get("best", {}).get("file")}
            for stale in self.directory.glob("epoch-*.pt"):
                if stale.name not in keep:
                    stale.unlink(missing_ok=True)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
