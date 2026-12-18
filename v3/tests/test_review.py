"""Human review workflow: blind page, strict import, provenance, AI proposals never importable."""

import csv

import pytest
from papersentry_v3 import audits, review


@pytest.fixture
def sheet(isolated_audits, monkeypatch):
    monkeypatch.setattr(review, "PRIVATE_AUDITS", isolated_audits / "private")
    monkeypatch.setattr(review, "contained", lambda *parts: isolated_audits.joinpath(*parts[1:])
                        if parts[0] in ("protocol", "audits") else isolated_audits.joinpath(*parts))
    items = [{"item_id": i, "left": 10 + i, "right": 20 + i, "cosine": 0.6123 + i / 100, "bin": [0.55, 0.6]}
             for i in range(3)]
    private = [{"item_id": i, "cosine": items[i]["cosine"], "left_claim": f"claim L{i}, with comma",
                "right_claim": f"claim R{i}"} for i in range(3)]
    audits.write_sheet("grouping", items, private, seed=1)
    return isolated_audits


def _write(path, rows, header=review.REVIEW_COLUMNS):
    with path.open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(header)
        w.writerows(rows)


def test_review_page_is_blind(sheet):
    out = review.review_sheet("grouping")
    page = (sheet / "private" / "grouping_review.html").read_text(encoding="utf-8")
    assert out["shown_columns"] == ["left_claim", "right_claim"]
    assert "0.6123" not in page and "ai_proposed" not in page and "claim L0, with comma" in page


def test_import_writes_only_verdicts_and_records_provenance(sheet):
    before = list(csv.DictReader((sheet / "private" / "grouping.csv").open(encoding="utf-8")))
    _write(sheet / "private" / "grouping_verdicts.csv",
           [[0, "yes", "", "AB"], [1, "unsure", "scope differs", "AB"], [2, "no", "", "AB"]])
    record = review.import_verdicts("grouping", "grouping_verdicts.csv", "AB")
    after = list(csv.DictReader((sheet / "private" / "grouping.csv").open(encoding="utf-8")))
    for b, a in zip(before, after, strict=True):
        assert {k: v for k, v in a.items() if k not in ("human_overlapping", "notes")} == \
               {k: v for k, v in b.items() if k not in ("human_overlapping", "notes")}
    assert [a["human_overlapping"] for a in after] == ["yes", "unsure", "no"]
    assert after[1]["notes"] == "reviewer=AB; scope differs"
    assert record["counts"] == {"yes": 1, "unsure": 1, "no": 1}
    assert audits.summarise("grouping")["complete"]
    with pytest.raises(FileExistsError):
        review.import_verdicts("grouping", "grouping_verdicts.csv", "AB")


def test_import_rejects_ai_proposals_incomplete_and_inconsistent_files(sheet):
    _write(sheet / "private" / "p.csv", [[0, 1, 2, 0.6, "b", "l", "r", "yes", "high", "why", "AI"]],
           header=["item_id", "id_left", "id_right", "id_cosine", "bin", "left_claim", "right_claim",
                   "ai_proposed_verdict", "ai_confidence", "ai_rationale", "provenance"])
    with pytest.raises(PermissionError):
        review.import_verdicts("grouping", "p.csv", "AB")
    _write(sheet / "private" / "v.csv", [[0, "yes", "", "AB"], [1, "", "", "AB"], [2, "no", "", "AB"]])
    with pytest.raises(ValueError, match="invalid"):
        review.import_verdicts("grouping", "v.csv", "AB")
    _write(sheet / "private" / "w.csv", [[0, "yes", "", "AB"], [2, "no", "", "AB"]])
    with pytest.raises(ValueError, match="exactly once"):
        review.import_verdicts("grouping", "w.csv", "AB")
    _write(sheet / "private" / "x.csv", [[0, "yes", "", "AB"], [1, "no", "", "CD"], [2, "no", "", "AB"]])
    with pytest.raises(ValueError, match="reviewer_id"):
        review.import_verdicts("grouping", "x.csv", "AB")
    assert all(not r["human_overlapping"] for r in csv.DictReader((sheet / "private" / "grouping.csv").open(encoding="utf-8")))


def test_review_page_hides_sheet_order_and_escapes_markup(sheet):
    """Regression: frozen sheets are sorted by similarity, so the page must not show sheet order (or numbers)."""
    import json
    import re

    review.review_sheet("grouping")
    page = (sheet / "private" / "grouping_review.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r'id="data">(.*?)</script>', page, re.S).group(1))
    assert [i["item_id"] for i in data["items"]] == [str(i) for i in review.display_order("grouping", 3)]
    assert "Pair ' + (data.items.indexOf(item) + 1)" in page and "'Item ' + item.item_id" not in page
    assert "<" not in re.search(r'id="data">(.*?)</script>', page, re.S).group(1)
    assert review.display_order("grouping", 50) != list(range(50))


def test_failed_import_leaves_the_official_sheet_untouched(sheet, monkeypatch):
    """Regression (review A10): the identity check runs on a staged copy before the official sheet is replaced."""
    original = (sheet / "private" / "grouping.csv").read_bytes()
    _write(sheet / "private" / "v.csv", [[0, "yes", "", "AB"], [1, "no", "", "AB"], [2, "no", "", "AB"]])
    calls = {"n": 0}
    real = review._check_frozen

    def fail_second(name, rows):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("identifiers changed")
        return real(name, rows)

    monkeypatch.setattr(review, "_check_frozen", fail_second)
    with pytest.raises(ValueError, match="identifiers changed"):
        review.import_verdicts("grouping", "v.csv", "AB")
    assert (sheet / "private" / "grouping.csv").read_bytes() == original
    assert not list((sheet / "private").glob(".*.tmp"))


def test_folds_become_final_only_through_confirm_grouping(sheet, monkeypatch):
    """Regression (review A7): a free-text 'confirmed' status or hand-filled verdicts must not finalise folds."""
    from papersentry_v3 import protocol

    with pytest.raises(PermissionError):
        protocol.build_groups(0.65, "confirmed by grouping audit")
    rows = list(csv.DictReader((sheet / "private" / "grouping.csv").open(encoding="utf-8")))
    for r in rows:
        r["human_overlapping"] = "no"
    with (sheet / "private" / "grouping.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    monkeypatch.setattr(protocol, "PRIVATE_AUDITS", sheet / "private")
    monkeypatch.setattr(protocol, "contained", lambda *parts: sheet.joinpath(*parts[1:]))
    with pytest.raises(PermissionError, match="review-import"):
        protocol.confirm_grouping()
