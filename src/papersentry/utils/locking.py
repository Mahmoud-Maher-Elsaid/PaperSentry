"""Workspace-local advisory locking for artifact producers."""

import os
from contextlib import contextmanager
from pathlib import Path

from papersentry.utils.paths import local


@contextmanager
def exclusive(path: Path):
    path = local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Another PaperSentry operation holds {path.name}") from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(f"Another PaperSentry operation holds {path.name}") from exc
        yield
