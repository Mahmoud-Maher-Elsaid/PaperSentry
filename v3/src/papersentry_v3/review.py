"""Human review workflow for the frozen audit sheets (DECISION_LOG D-029).

1. ``review-sheet``  writes a self-contained, offline HTML page (git-ignored, contains text) that shows each
   item *blind*: no similarity score, sampling stratum or AI suggestion, so the reviewer is not anchored.
   Items appear in a fixed shuffled order as "Pair k of N": the frozen sheets list items by similarity, so
   showing sheet order or item numbers would reveal the strata (found during the R6 review).
2. The reviewer clicks a verdict per item and downloads ``<audit>_verdicts.csv``
   (item_id, verdict, notes, reviewer_id).
3. ``review-import`` validates that file against the frozen manifest and writes the verdicts into the official
   sheet's verdict and notes columns only; identifiers, scores and text are untouched (the manifest digest is
   re-checked). A provenance record (reviewer ID, file hash, counts) is written to protocol/audits/.
4. ``review-agreement`` compares completed human verdicts with an AI proposal (if one exists) and reports
   agreement counts and Cohen's kappa. The AI proposal is never written into an official sheet.
"""

import csv
import html
import io
import json
import os
import random
from collections import Counter
from datetime import UTC, datetime

from papersentry.utils.paths import read_json, sha256, write_json
from papersentry_v3 import audits
from papersentry_v3.paths import PRIVATE_AUDITS, contained, digest

HIDDEN = {"item_id", "cosine", "source", "rule", "notes"}  # strata and scores are hidden from the reviewer
REVIEW_COLUMNS = ["item_id", "verdict", "notes", "reviewer_id"]


def _sheet(name: str) -> tuple[list[str], list[dict]]:
    with (PRIVATE_AUDITS / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _identities(rows: list[dict]) -> list[dict]:
    return [{k[3:]: audits._number(v) for k, v in r.items() if k.startswith("id_")} for r in rows]


def _check_frozen(name: str, rows: list[dict]) -> dict:
    manifest = read_json(contained("protocol", "audits", f"{name}.json"))
    if [r["item_id"] for r in rows] != [str(i["item_id"]) for i in manifest["items"]]:
        raise ValueError(f"Audit {name}: official sheet items differ from the frozen manifest.")
    if digest(_identities(rows)) != manifest["identities_digest"]:
        raise ValueError(f"Audit {name}: official sheet identifiers differ from the frozen manifest.")
    return manifest


def review_sheet(name: str) -> dict:
    spec = audits.SHEETS[name]
    columns, rows = _sheet(name)
    manifest = _check_frozen(name, rows)
    shown = [c for c in columns if c not in HIDDEN and not c.startswith("id_") and c != spec["verdict"]]
    order = display_order(name, len(rows))
    items = [{"item_id": rows[i]["item_id"], "fields": [[c, rows[i][c]] for c in shown]} for i in order]
    payload = json.dumps({"audit": name, "question": manifest["question"], "allowed": list(spec["allowed"]),
                          "items": items}, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e")
    page = _PAGE.replace("__TITLE__", html.escape(f"PaperSentry V3 audit: {name}")).replace("__DATA__", payload)
    path = PRIVATE_AUDITS / f"{name}_review.html"
    path.write_text(page, encoding="utf-8")
    return {"audit": name, "items": len(items), "review_page": f"v3/audits/private/{path.name}",
            "shown_columns": shown, "hidden": "identifiers, similarity scores, sampling strata, AI proposals"}


def display_order(name: str, n: int) -> list[int]:
    """Fixed shuffled presentation order, unrelated to the sheet's similarity ordering."""
    order = list(range(n))
    random.Random(digest({"review_order": name})).shuffle(order)
    return order


def import_verdicts(name: str, file: str, reviewer: str) -> dict:
    spec = audits.SHEETS[name]
    reviewer = reviewer.strip()
    if not reviewer or len(reviewer) > 40 or any(c in reviewer for c in ",\n\r\"'<>"):
        raise ValueError("Give a short reviewer ID (initials or role), without commas or quotes.")
    source = contained("audits", "private", file) if not file.startswith(("v3/", "v3\\")) else contained(file[3:])
    raw = source.read_bytes()
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    header = list(reader.fieldnames or [])
    if any(h.startswith("ai_") or h == "provenance" for h in header):
        raise PermissionError("This file is an AI proposal, not a human review; it can never be imported.")
    if header != REVIEW_COLUMNS:
        raise ValueError(f"Review file header must be {REVIEW_COLUMNS}, got {header}.")
    review = list(reader)
    columns, rows = _sheet(name)
    manifest = _check_frozen(name, rows)
    if any(r[spec["verdict"]].strip() for r in rows):
        raise FileExistsError(f"The official {name} sheet already holds verdicts; restore it before re-importing.")
    ids = [r["item_id"] for r in review]
    if sorted(ids, key=int) != [r["item_id"] for r in rows] or len(set(ids)) != len(ids):
        raise ValueError("Review file must contain every item exactly once.")
    if {r["reviewer_id"].strip() for r in review} != {reviewer}:
        raise ValueError("Every row's reviewer_id must equal --reviewer.")
    verdicts = {r["item_id"]: r["verdict"].strip().lower() for r in review}
    bad = sorted({v for v in verdicts.values() if v not in spec["allowed"]})
    if bad:
        raise ValueError(f"Missing or invalid verdicts: {bad}. Every item needs one of {list(spec['allowed'])}.")
    notes = {r["item_id"]: " ".join(r["notes"].split()) for r in review}
    for r in rows:
        r[spec["verdict"]] = verdicts[r["item_id"]]
        r["notes"] = f"reviewer={reviewer}" + (f"; {notes[r['item_id']]}" if notes[r["item_id"]] else "")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    official = PRIVATE_AUDITS / f"{name}.csv"
    staged = PRIVATE_AUDITS / f".{name}.import.tmp"
    staged.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    try:
        with staged.open(encoding="utf-8", newline="") as handle:
            _check_frozen(name, list(csv.DictReader(handle)))  # identifiers provably unchanged before replacing
        os.replace(staged, official)
    finally:
        staged.unlink(missing_ok=True)
    record = {"audit": name, "reviewer_id": reviewer, "imported_at": datetime.now(UTC).isoformat(),
              "review_file_sha256": sha256(source), "items": len(rows), "counts": dict(Counter(verdicts.values())),
              "verdict_source": "human reviewer via blind review page (no AI suggestions shown)",
              "manifest_identities_digest": manifest["identities_digest"],
              "official_sheet_sha256": sha256(official)}
    write_json(contained("protocol", "audits", f"{name}_provenance.json"), record)
    return record


def agreement(name: str, proposal: str) -> dict:
    """Agreement between the imported human verdicts and an AI proposal file (both private)."""
    spec = audits.SHEETS[name]
    _, rows = _sheet(name)
    human = {r["item_id"]: r[spec["verdict"]].strip().lower() for r in rows}
    if not all(human.values()):
        raise ValueError("Human verdicts are incomplete.")
    with (PRIVATE_AUDITS / proposal).open(encoding="utf-8", newline="") as handle:
        ai = {r["item_id"]: r["ai_proposed_verdict"].strip().lower() for r in csv.DictReader(handle)}
    if ai.keys() != human.keys():
        raise ValueError("Proposal items differ from the official sheet.")
    pairs = Counter((human[i], ai[i]) for i in human)
    n = len(human)
    observed = sum(v for (h, a), v in pairs.items() if h == a) / n
    labels = spec["allowed"]
    expected = sum((sum(v for (h, _), v in pairs.items() if h == lab) / n)
                   * (sum(v for (_, a), v in pairs.items() if a == lab) / n) for lab in labels)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    result = {"audit": name, "items": n, "observed_agreement": round(observed, 4), "cohen_kappa": round(kappa, 4),
              "matrix_human_by_ai": {f"{h}|{a}": v for (h, a), v in sorted(pairs.items())},
              "note": "AI proposal used only for this comparison; official verdicts are the human reviewer's."}
    write_json(contained("protocol", "audits", f"{name}_ai_agreement.json"), result)
    return result


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>
body{font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:920px;padding:24px;color:#1b1b1b}
.q{background:#f3f4f6;padding:12px 16px;border-radius:8px}
.item{border:1px solid #d6d6d6;border-radius:8px;padding:12px 16px;margin:14px 0}
.item.done{border-color:#7aa37a}
.f{margin:6px 0}.k{font-weight:600;color:#555;font-size:13px;text-transform:uppercase}
label{margin-right:18px;cursor:pointer}input[type=text]{width:100%;margin-top:6px;padding:4px}
.bar{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #ddd;z-index:1}
button{padding:6px 14px;font-size:15px}
</style></head><body>
<h1>__TITLE__</h1>
<p class="q" id="question"></p>
<p>Answer every item independently from the text shown. <b>unsure</b> is a valid answer when the text does not
let you decide. Nothing leaves this computer: the page works offline and only downloads a CSV when you click the
button. Progress is kept in this browser until you download.</p>
<div class="bar">Reviewer ID (initials or role): <input id="reviewer" style="width:140px">
<span id="progress"></span> <button id="download">Download verdicts CSV</button></div>
<div id="items"></div>
<script type="application/json" id="data">__DATA__</script>
<script>
const data = JSON.parse(document.getElementById('data').textContent);
const key = 'papersentry-review-' + data.audit;
const saved = JSON.parse(localStorage.getItem(key) || '{}');
document.getElementById('question').textContent = data.question;
const box = document.getElementById('items');
function save(){ localStorage.setItem(key, JSON.stringify(saved)); progress(); }
function progress(){
  const n = data.items.filter(i => saved[i.item_id] && saved[i.item_id].verdict).length;
  document.getElementById('progress').textContent = ' ' + n + ' / ' + data.items.length + ' answered ';
  for (const i of data.items) document.getElementById('it' + i.item_id).classList.toggle('done', !!(saved[i.item_id] && saved[i.item_id].verdict));
}
for (const item of data.items) {
  const div = document.createElement('div'); div.className = 'item'; div.id = 'it' + item.item_id;
  const h = document.createElement('div'); h.className = 'k'; h.textContent = 'Pair ' + (data.items.indexOf(item) + 1) + ' of ' + data.items.length; div.appendChild(h);
  for (const [name, value] of item.fields) {
    const f = document.createElement('div'); f.className = 'f';
    const k = document.createElement('div'); k.className = 'k'; k.textContent = name.replace(/_/g, ' ');
    const v = document.createElement('div'); v.textContent = value; f.appendChild(k); f.appendChild(v); div.appendChild(f);
  }
  const state = saved[item.item_id] || (saved[item.item_id] = {verdict: '', notes: ''});
  for (const option of data.allowed) {
    const l = document.createElement('label'); const r = document.createElement('input');
    r.type = 'radio'; r.name = 'v' + item.item_id; r.value = option; r.checked = state.verdict === option;
    r.onchange = () => { state.verdict = option; save(); };
    l.appendChild(r); l.appendChild(document.createTextNode(' ' + option)); div.appendChild(l);
  }
  const notes = document.createElement('input'); notes.type = 'text'; notes.placeholder = 'notes (optional)';
  notes.value = state.notes; notes.oninput = () => { state.notes = notes.value; save(); }; div.appendChild(notes);
  box.appendChild(div);
}
document.getElementById('reviewer').value = saved.__reviewer || '';
document.getElementById('reviewer').oninput = e => { saved.__reviewer = e.target.value.trim(); save(); };
function cell(s){ s = String(s).replace(/[\\r\\n]+/g, ' '); return /[",]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }
document.getElementById('download').onclick = () => {
  const reviewer = (saved.__reviewer || '').trim();
  const missing = data.items.map((i, k) => saved[i.item_id].verdict ? null : k + 1).filter(k => k !== null);
  if (!reviewer) { document.getElementById('progress').textContent = ' Enter a reviewer ID first. '; return; }
  if (missing.length) { document.getElementById('progress').textContent =  ' Unanswered pairs: ' + missing.join(', ') + ' '; return; }
  const lines = ['item_id,verdict,notes,reviewer_id'];
  for (const i of data.items) lines.push([i.item_id, saved[i.item_id].verdict, saved[i.item_id].notes, reviewer].map(cell).join(','));
  const blob = new Blob([lines.join('\\r\\n') + '\\r\\n'], {type: 'text/csv'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = data.audit + '_verdicts.csv'; a.click();
};
progress();
</script></body></html>
"""
