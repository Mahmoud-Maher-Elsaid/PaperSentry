import shutil

import pytest
from papersentry_v3 import audits, seal
from papersentry_v3.paths import contained


@pytest.fixture
def scratch():
    """A throw-away area inside v3/.cache, so tests never touch committed protocol files."""
    path = contained(".cache", "test-scratch")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def isolated_seal(scratch, monkeypatch):
    monkeypatch.setattr(seal, "REGISTRY", ".cache/test-scratch/sealed.json")
    monkeypatch.setattr(seal, "ACCESS", ".cache/test-scratch/access")
    return scratch


@pytest.fixture
def isolated_audits(scratch, monkeypatch):
    monkeypatch.setattr(audits, "PRIVATE_AUDITS", scratch / "private")
    monkeypatch.setattr(audits, "contained", lambda *parts: scratch.joinpath(*parts[1:]) if parts[0] == "protocol"
                        else contained(*parts))
    return scratch
