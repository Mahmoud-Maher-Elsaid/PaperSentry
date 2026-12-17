import pytest

from papersentry.evaluation.report import build_report
from papersentry.utils.paths import local


def test_report_requires_a_real_submission_run(monkeypatch):
    result = local("reports", "PaperSentry_Technical_Report.pdf")
    if result.exists():
        pytest.skip("An operator report already exists")
    with pytest.raises(ValueError, match="requires a completed"):
        build_report("smoke")
    if not local("artifacts", "metrics", "standard", "results.json").exists():
        with pytest.raises(FileNotFoundError, match="No executed STANDARD"):
            build_report("standard")
    assert not result.exists()
