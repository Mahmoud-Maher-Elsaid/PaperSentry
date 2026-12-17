"""Bounded allowlist extraction for ZIP and TAR archives."""

import re
import shutil
import stat
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Callable

from papersentry.utils.paths import local

MAX_MEMBER = 550 * 1024**2
MAX_TOTAL = 2 * 1024**3
WINDOWS_DEVICES = re.compile(r"^(?:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(?:\.|$)", re.I)


def safe_name(name: str) -> str:
    stripped = name.rstrip("/")
    parts = stripped.split("/")
    if any(
        not part or part in {".", ".."} or part.endswith((".", " "))
        or re.search(r'[\\:<>"|?*\x00-\x1f]', part) or WINDOWS_DEVICES.match(part)
        for part in parts
    ):
        raise ValueError(f"Unsafe archive member: {name!r}")
    return PurePosixPath(*parts).as_posix()


def _copy(source: BinaryIO, target: Path, size: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=".extract-", delete=False) as handle:
            temporary = Path(handle.name)
            shutil.copyfileobj(source, handle, length=1024**2)
            if handle.tell() != size:
                raise ValueError(f"Invalid extracted member size: {target.name}")
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extract_selected(archive: Path, output: Path, members: dict[str, str]) -> dict[str, Path]:
    """Validate the whole member table before extracting required regular files."""
    output = local(output)
    limits: dict[str, int] = {}
    seen: set[str] = set()
    total = 0

    def register(raw: str, size: int, regular: bool, directory: bool) -> None:
        nonlocal total
        name = safe_name(raw)
        if name.casefold() in seen or not (regular or directory) or not 0 <= size <= MAX_MEMBER:
            raise ValueError(f"Duplicate, unsupported, or oversized member: {raw!r}")
        seen.add(name.casefold())
        total += size
        if total > MAX_TOTAL:
            raise ValueError("Archive exceeds the extraction budget")
        if regular:
            limits[name] = size

    def extract(opener: Callable) -> dict[str, Path]:
        missing = members.keys() - limits.keys()
        if missing:
            raise ValueError(f"Required members missing: {sorted(missing)}")
        paths = {name: local(output, safe_name(alias)) for name, alias in members.items()}
        if len({str(path).casefold() for path in paths.values()}) != len(paths):
            raise ValueError("Extraction destinations collide")
        if any(not path.is_relative_to(output) or path == archive.resolve() for path in paths.values()):
            raise ValueError("Extraction destination escapes its assigned folder or aliases the archive")
        for name, path in paths.items():
            with opener(name) as handle:
                _copy(handle, path, limits[name])
        return paths

    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as source:
            for entry in source.infolist():
                kind = stat.S_IFMT(entry.external_attr >> 16)
                regular = not entry.is_dir() and kind in {0, stat.S_IFREG}
                directory = entry.is_dir() and kind in {0, stat.S_IFDIR}
                register(entry.filename, entry.file_size, regular, directory)
            return extract(source.open)

    with tarfile.open(archive, "r:gz") as source:
        for entry in source:
            register(entry.name, entry.size, entry.isfile() and not entry.issparse(), entry.isdir())
        return extract(source.extractfile)
