def pytest_configure(config):
    config.addinivalue_line("markers", "dryrun: miniature end-to-end run of every run_final stage (slow, GPU)")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_run_heartbeat(tmp_path, monkeypatch):
    """D-050: tests never write the real v3/runs/FINAL_JRV/status.txt heartbeat."""
    from final_jrv import budget

    monkeypatch.setattr(budget, "STATUS_FILE", tmp_path / "status.txt")
