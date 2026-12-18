"""Sealed confirmatory sets: hash registration, logged single access, and repeat protection.

A sealed set may be opened only when DECISION_LOG.md contains a line ``CONFIRMATORY_UNSEAL: <name>`` and
the caller passes ``confirmatory=True``. The first access writes a marker; a second access additionally
needs ``CONFIRMATORY_REPEAT: <name>`` in the log, so repeats are always on record.
"""

import re
from datetime import UTC, datetime

from papersentry_v3.paths import approved, contained, digest, read_json, write_json

REGISTRY = "protocol/sealed.json"
ACCESS = "protocol/access"


class SealError(PermissionError):
    pass


def registry() -> dict:
    path = contained(REGISTRY)
    return read_json(path) if path.exists() else {}


def register(name: str, entry: dict) -> dict:
    """Record a sealed set. Re-registering identical content is a no-op; different content is refused."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,63}", name):
        raise ValueError("Seal names use lowercase letters, digits and hyphens.")
    body = {k: v for k, v in entry.items() if k != "sealed_at"}
    current = registry()
    if name in current:
        if {k: v for k, v in current[name].items() if k not in ("sealed_at", "content_digest")} != body:
            raise SealError(f"Sealed set {name} already exists with different content.")
        return current[name]
    current[name] = body | {"content_digest": digest(body), "sealed_at": datetime.now(UTC).isoformat()}
    write_json(contained(REGISTRY), current)
    return current[name]


def _logged(keyword: str, name: str, log_text: str | None = None) -> bool:
    return approved(keyword, name, log_text)


def unseal(name: str, *, confirmatory: bool = False, log_text: str | None = None) -> dict:
    entry = registry().get(name)
    if entry is None:
        raise SealError(f"No sealed set named {name}.")
    if not confirmatory or not _logged("CONFIRMATORY_UNSEAL", name, log_text):
        raise SealError(f"{name} is sealed: log 'CONFIRMATORY_UNSEAL: {name}' and pass confirmatory=True.")
    marker = contained(ACCESS, f"{name}.json")
    accesses = read_json(marker)["accesses"] if marker.exists() else []
    if accesses and not _logged("CONFIRMATORY_REPEAT", name, log_text):
        raise SealError(f"{name} was already opened; a repeat needs 'CONFIRMATORY_REPEAT: {name}' in the log.")
    write_json(marker, {"name": name, "accesses": [*accesses, datetime.now(UTC).isoformat()]})
    return entry


def sealed_ids(name: str) -> set:
    """Identifiers that every non-confirmatory loader must exclude (reading IDs is not unsealing)."""
    entry = registry().get(name)
    return set(entry.get("ids", [])) if entry else set()
