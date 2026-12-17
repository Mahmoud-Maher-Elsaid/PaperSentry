"""Workspace containment, content hashes and atomic artifacts."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


def local(*parts: str | Path) -> Path:
    """Resolve a path and refuse redirects beyond the project root."""
    target = ROOT.joinpath(*parts).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError(f"Workspace path escapes project root: {target}")
    return target


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_bytes(path: Path, data: bytes) -> None:
    path = local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_lines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_lines(path: Path, rows: list[dict]) -> None:
    atomic_bytes(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
