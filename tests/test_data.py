import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from papersentry.data.archives import extract_selected, safe_name
from papersentry.data.prepare import component_ids, pubmed_audit, scifact_split
from papersentry.data.schema import aggregate_label, claim_label, claims, corpus, pubmed
from papersentry.utils.paths import local


def test_pubmed_abstract_and_schema(tmp_path):
    path = tmp_path / "pub.txt"
    path.write_text("###42\nBACKGROUND\tResearch context.\nRESULTS\tMeasured outcome.\n\n###43\nMETHODS\tProcedure.\n")
    first, second = tuple(pubmed(path))
    assert first.pmid == "42" and first.roles == ("BACKGROUND", "RESULTS")
    assert second.sentences == ("Procedure.",)
    path.write_text("###42\nINTRODUCTION\tUnknown label.\n")
    with pytest.raises(ValueError, match="malformed"):
        list(pubmed(path))


def test_pubmed_eliminates_cross_split_leakage(tmp_path):
    paths = {split: tmp_path / f"{split}.txt" for split in ("train", "validation", "final")}
    sentence = "Sample protocol with pressure measured after challenging all randomized reactors."
    paths["final"].write_text(f"###5\nRESULTS\t{sentence}\n")
    paths["validation"].write_text(f"###6\nRESULTS\t{sentence.lower()}\n\n###8\nBACKGROUND\tSeparate evidence.\n")
    paths["train"].write_text("###5\nMETHODS\tSame abstract identifier.\n\n###7\nOBJECTIVE\tNew topic.\n")
    selected, audit = pubmed_audit(paths, dict.fromkeys(paths, 0), 23)
    assert selected == {"final": {"5"}, "validation": {"8"}, "train": {"7"}}
    assert audit["validation"]["excluded_cross_split_exact"] == audit["train"]["excluded_cross_split_exact"] == 1


@pytest.mark.parametrize("unsafe", ("../f", "D:/f", "a\\f", "/absolute", "a/...", "con.txt", "a/file:stream"))
def test_archive_names_refuse_unsafe_windows_paths(unsafe):
    with pytest.raises(ValueError, match="Unsafe"):
        safe_name(unsafe)


def test_zip_allowlist_and_whole_archive_validation(tmp_path):
    archive = tmp_path / "sample.zip"
    output = tmp_path / "extracted"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("nested/valid.txt", "value")
        z.writestr("../outside.txt", "blocked")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_selected(archive, output, {"nested/valid.txt": "good.txt"})
    assert not output.exists()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("nested/valid.txt", "value")
        z.writestr("nested/other.txt", "ignored")
    paths = extract_selected(archive, output, {"nested/valid.txt": "good.txt"})
    assert paths["nested/valid.txt"].read_text() == "value"
    assert sorted(p.name for p in output.iterdir()) == ["good.txt"]


def test_tar_rejects_links_before_writing(tmp_path):
    archive = tmp_path / "sample.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        regular = tarfile.TarInfo("data/safe")
        regular.size = 3
        tar.addfile(regular, io.BytesIO(b"abc"))
        link = tarfile.TarInfo("data/link")
        link.type, link.linkname = tarfile.SYMTYPE, "../elsewhere"
        tar.addfile(link)
    with pytest.raises(ValueError, match="unsupported"):
        extract_selected(archive, tmp_path / "out", {"data/safe": "safe"})
    assert not (tmp_path / "out").exists()


def test_project_path_cannot_escape():
    with pytest.raises(ValueError, match="escapes"):
        local("..", "outside")
    assert local("src", "papersentry").is_relative_to(local())
    with pytest.raises(ValueError, match="escapes"):
        local(Path(local().anchor))


def test_scifact_claim_evidence_and_public_test_schema(tmp_path):
    c = tmp_path / "corpus.jsonl"
    d = tmp_path / "claims.jsonl"
    c.write_text(json.dumps({"doc_id": 1, "title": "A study", "abstract": ["Evidence."], "structured": False}))
    documents = corpus(c)
    labeled = {"id": 2, "claim": "A treatment changes an endpoint.", "cited_doc_ids": [1],
               "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]}}
    d.write_text(json.dumps(labeled))
    assert claim_label(claims(d, documents, True)[0]) == "SUPPORT"
    assert claim_label(labeled | {"evidence": {}}) == "NEI"
    assert aggregate_label({"SUPPORT", "CONTRADICT"}) == "MIXED"
    with pytest.raises(ValueError, match="Unexpected annotations"):
        claims(d, documents, False)
    labeled["evidence"]["1"][0]["sentences"] = [1]
    d.write_text(json.dumps(labeled))
    with pytest.raises(ValueError, match="Invalid evidence rationale"):
        claims(d, documents, True)
    d.write_text(json.dumps({"id": 2, "claim": "unlabeled claim"}))
    assert "evidence" not in claims(d, documents, False)[0]


def test_scifact_groups_prevent_validation_document_and_final_claim_leakage():
    names = ["Acid fermentation in rice", "Marrow recovery is prolonged", "Flow slows in brine",
             "Wing shape varies in hummingbirds", "River salinity affects algal cells", "Ultraviolet recovery is slow"]

    def row(number, text, doc):
        return {"id": number, "claim": text, "cited_doc_ids": [doc], "evidence": {}}

    train = [row(i, name, max(1, i)) for i, name in enumerate(names)]
    final = [row(50, names[-1].upper(), 50)]
    groups = component_ids(train)
    assert groups[0] == groups[1] and groups[1] != groups[2]
    fit, val, audit = scifact_split(train, final, 23)
    assert fit and val
    assert audit["internal_document_overlap"] == 0
    assert audit["removed_cross_final_claim_ids"] == [5]
