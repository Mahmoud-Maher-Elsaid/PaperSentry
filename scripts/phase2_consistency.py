"""Cross-artifact consistency check (Phase 2, D-048).

For README.md, the executed notebook (cells tagged `check-summary`), the PDF text (Poppler pdftotext) and the
Streamlit limitations panel, every metric printed at 4 decimals (and every percentage at 1 decimal) must equal a value
in summary.json at that precision. Cells tagged `source:<file>` are checked against that file instead. Also checks
that each deliverable embeds the current summary run_id, is newer than the reserve scoring record, and contains no
reserve claim ID or text, absolute user path, email address or credential pattern (generic patterns only).
Writes v3/results/FINAL_JRV/phase2/CONSISTENCY_REPORT.json; exit 1 on any problem.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "v3" / "results" / "FINAL_JRV"
SUMMARY = RES / "final" / "summary.json"
OUT = RES / "phase2" / "CONSISTENCY_REPORT.json"
NB = ROOT / "notebooks" / "PaperSentry_Final.ipynb"
HTML = ROOT / "notebooks" / "PaperSentry_Final.html"
PDF = ROOT / "PaperSentry_Final_Report.pdf"
PDF_COPY = ROOT / "docs" / "final" / "PaperSentry_Final_Report.pdf"
README = ROOT / "README.md"
APP = ROOT / "demo" / "pages" / "1_FINAL_JRV.py"
NUM4 = re.compile(r"(?<![\d.])-?\d+\.\d{4}(?!\d)")
PCT = re.compile(r"(?<![\d.])(\d{1,3}\.\d)%")
SECRET = [r"[A-Za-z]:\\\\?Users\\\\?[A-Za-z]", r"/Users/[A-Za-z]", r"/home/[a-z]", r"ghp_[A-Za-z0-9]{20}",
          r"hf_[A-Za-z0-9]{20}", r"sk-[A-Za-z0-9]{20}", r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY",
          r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|org|net|edu|eg)\b"]


def values(obj, out):
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            values(v, out)
    elif isinstance(obj, list):
        for v in obj:
            values(v, out)
    return out


def number_problems(text, allowed4, allowed_pct, where):
    probs = []
    for m in NUM4.findall(text):
        if f"{float(m):.4f}" not in allowed4:
            probs.append(f"{where}: {m} not in summary.json")
    for m in PCT.findall(text):
        if m not in allowed_pct:
            probs.append(f"{where}: {m}% not in summary.json")
    return probs


def leak_problems(text, where, reserve_ids, reserve_prefixes, allow_emails=False):
    probs = []
    for pat in SECRET:
        if allow_emails and "@" in pat:
            continue
        if re.search(pat, text):
            probs.append(f"{where}: matches sensitive pattern {pat[:24]}")
    for rid in reserve_ids:
        if re.search(rf"claim[_ ]?id\W{{0,3}}\s*[:=]?\s*{rid}(?![0-9])", text, flags=re.IGNORECASE):
            probs.append(f"{where}: reserve claim id {rid}")
    for i, pref in enumerate(reserve_prefixes):
        if pref in text:
            probs.append(f"{where}: reserve claim text #{i}")
    return probs


def main():
    for rel in ("src", "v2/src", "v3/src"):
        sys.path.insert(0, str(ROOT / rel))
    from papersentry_v3 import seal
    from papersentry_v3.access import RESERVE, t1_all

    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    run_id = s["run_id"]
    vals = values(s, [])
    allowed4 = {f"{v:.4f}" for v in vals} | {f"{-v:.4f}" for v in vals}
    allowed_pct = {f"{100 * v:.1f}" for v in vals if 0 <= v <= 1}
    # D-060: the one non-summary percentage allowed is the disclosed PubMed training-subset share, recomputed here from
    # configs/profiles.json (standard pub_train) and the raw training split (190,654 abstracts; counted from
    # data/raw/pubmed/train.txt when present, else the documented count).
    pub_train = json.loads((ROOT / "configs" / "profiles.json").read_text(encoding="utf-8"))["standard"]["pub_train"]
    raw = ROOT / "data" / "raw" / "pubmed" / "train.txt"
    total = (sum(line.startswith("###") for line in raw.open(encoding="utf-8")) if raw.exists() else 190654)
    allowed_pct.add(f"{100 * pub_train / total:.1f}")
    ids = seal.sealed_ids(RESERVE)
    prefixes = [r["claim"][:60] for r in t1_all() if r["id"] in ids]   # held in memory only, never written
    scored = datetime.fromisoformat(s["sources"]["reserve_scored_utc"].replace("Z", "+00:00")).timestamp()
    report = {"summary_run_id": run_id, "artifacts": {}, "problems": []}

    def artifact(name, path, text, numbers=True, extra=None, allow_emails=False):
        probs = []
        if numbers:
            probs += number_problems(text, allowed4, allowed_pct, name)
        probs += leak_problems(text, name, ids, prefixes, allow_emails)
        has_id = run_id in text
        newer = path.stat().st_mtime > scored
        if not has_id:
            probs.append(f"{name}: run_id {run_id} not embedded")
        if not newer:
            probs.append(f"{name}: older than the reserve scoring record")
        probs += extra or []
        report["artifacts"][name] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "run_id_embedded": has_id,
                                     "newer_than_reserve_scoring": newer,
                                     "metrics_checked": len(NUM4.findall(text)) + len(PCT.findall(text)) if numbers else 0,
                                     "problems": probs}
        report["problems"] += probs

    # README: the generated block must equal the text generated from summary.json
    sys.path.insert(0, str(ROOT / "v3" / "src"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from final_jrv.collect import BEGIN, END, readme_block

    readme = README.read_text(encoding="utf-8")
    block = readme[readme.index(BEGIN):readme.index(END) + len(END)] if BEGIN in readme else ""
    artifact("README.md (results block)", README, block,
             extra=[] if block == readme_block(s) else ["README block differs from the text generated from summary.json"])
    # notebook: check-summary cells against summary.json; source-tagged cells against their own file
    nb = json.loads(NB.read_text(encoding="utf-8"))
    checked, src_probs, errors, images, all_out = [], [], 0, 0, []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        tags = c.get("metadata", {}).get("tags", [])
        texts = []
        for o in c.get("outputs", []):
            errors += o.get("output_type") == "error"
            images += "image/png" in o.get("data", {})
            texts.append("".join(o.get("text", "")) + "".join(o.get("data", {}).get("text/plain", "")))
        out_text = "\n".join(texts)
        all_out.append(out_text)
        if "check-summary" in tags:
            checked.append(out_text)
        for t in tags:
            if t.startswith("source:"):
                src_vals = values(json.loads((ROOT / t[7:]).read_text(encoding="utf-8")), [])
                allowed_src = {f"{v:.4f}" for v in src_vals} | {f"{v:.4f}".rstrip("0").rstrip(".") for v in src_vals}
                for m in re.findall(r"(?<![\d.])\d+\.\d+(?!\d)", out_text):
                    if f"{float(m):.4f}" not in allowed_src and m not in allowed_src and float(m) not in src_vals:
                        src_probs.append(f"notebook {t}: {m} not in {t[7:]}")
    nb_extra = src_probs + ([f"notebook: {errors} error outputs"] if errors else [])
    whole = "\n".join(all_out)
    artifact("notebook (executed outputs)", NB, "\n".join(checked) + "\nsummary run_id: " + (run_id if run_id in whole
                                                                                           else ""), extra=nb_extra)
    report["artifacts"]["notebook (executed outputs)"].update({"error_outputs": errors, "figures": images})
    leak = leak_problems(whole + "\n".join("".join(c["source"]) for c in nb["cells"]), "notebook (all cells)", ids,
                         prefixes)
    report["problems"] += leak
    report["artifacts"]["notebook (executed outputs)"]["problems"] += leak
    # agentic supplement: check-standard cells against the saved STANDARD results, selection and summary.json
    sup = ROOT / "notebooks" / "PaperSentry_Agentic_Supplement.ipynb"
    snb = json.loads(sup.read_text(encoding="utf-8"))
    std_vals = values(json.loads((ROOT / "artifacts/metrics/standard/results.json").read_text(encoding="utf-8")), [])
    std_vals += values(json.loads((ROOT / "artifacts/metrics/standard/selection.json").read_text(encoding="utf-8"))
                       ["models"]["verifier"], [])
    allowed_std = allowed4 | {f"{v:.4f}" for v in std_vals} | {f"{-v:.4f}" for v in std_vals}
    s_out, s_checked, s_err = [], [], 0
    for c in snb["cells"]:
        if c["cell_type"] != "code":
            continue
        t = "\n".join("".join(o.get("text", "")) + "".join(o.get("data", {}).get("text/plain", ""))
                      for o in c.get("outputs", []))
        s_err += sum(o.get("output_type") == "error" for o in c.get("outputs", []))
        s_out.append(t)
        if "check-standard" in c.get("metadata", {}).get("tags", []):
            s_checked.append(t)
    sup_probs = [f"supplement: {m} not in the saved STANDARD results" for m in NUM4.findall("\n".join(s_checked))
                 if f"{float(m):.4f}" not in allowed_std]
    sup_probs += [f"supplement: {s_err} error outputs"] if s_err else []
    sup_text = "\n".join(s_out) + "\n".join("".join(c["source"]) for c in snb["cells"])
    sup_probs += leak_problems(sup_text, "supplement", ids, prefixes)
    sup_probs += [] if run_id in sup_text else [f"supplement: run_id {run_id} not embedded"]
    sup_probs += [] if sup.stat().st_mtime > scored else ["supplement: older than the reserve scoring record"]
    report["artifacts"]["agentic supplement notebook"] = {
        "path": "notebooks/PaperSentry_Agentic_Supplement.ipynb", "run_id_embedded": run_id in sup_text,
        "metrics_checked": len(NUM4.findall("\n".join(s_checked))), "error_outputs": s_err, "problems": sup_probs}
    report["problems"] += sup_probs
    shtml = (ROOT / "notebooks" / "PaperSentry_Agentic_Supplement.html").read_text(encoding="utf-8", errors="ignore")
    artifact("agentic supplement HTML", ROOT / "notebooks" / "PaperSentry_Agentic_Supplement.html", shtml, numbers=False)
    html = HTML.read_text(encoding="utf-8", errors="ignore")
    artifact("notebook HTML export", HTML, html, numbers=False)
    # PDF text
    tool = shutil.which("pdftotext") or r"C:\Program Files\MiKTeX\miktex\bin\x64\pdftotext.exe"
    text = subprocess.run([tool, "-enc", "UTF-8", "-layout", str(PDF), "-"], capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout
    artifact("PDF report", PDF, text,
             extra=[] if PDF_COPY.read_bytes() == PDF.read_bytes() else ["docs/final copy differs from the root PDF"])
    # generated documentation: every 4-decimal metric must be a summary.json value
    for rel in ("docs/final/LIMITATIONS.md", "docs/final/REPRODUCIBILITY.md", "docs/final/ARCHITECTURE.md"):
        path = ROOT / rel
        artifact(rel, path, path.read_text(encoding="utf-8"))
    # Streamlit panel: source reads summary.json headline keys and holds no literal metric; rendered panel checked
    app_src = APP.read_text(encoding="utf-8")
    app_probs = [f"Streamlit source: literal metric {m}" for m in re.findall(r"(?<![\w.])0\.\d{3,}", app_src)]
    keys = re.findall(r"h\['([a-z0-9_]+)'\]", app_src)
    app_probs += [f"Streamlit panel key {k} missing from summary headline" for k in keys if k not in s["headline"]]
    checks = json.loads((RES / "phase2" / "APP_CHECKS.json").read_text(encoding="utf-8"))
    if not checks["a_apptest"]["limitations_panel_numbers_from_summary"]:
        app_probs.append("rendered limitations panel does not show the summary.json numbers")
    report["artifacts"]["Streamlit limitations panel"] = {"path": "demo/pages/1_FINAL_JRV.py", "headline_keys": keys,
                                                          "problems": app_probs}
    report["problems"] += app_probs
    report["ok"] = not report["problems"]
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "headline_keys"} for k, v in report["artifacts"].items()},
                     indent=1))
    print("OK" if report["ok"] else f"{len(report['problems'])} problems")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
