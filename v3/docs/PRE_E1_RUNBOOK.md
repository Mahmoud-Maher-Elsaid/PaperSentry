# PaperSentry V3: pre-E1 runbook

> **Superseded in part (2026-12-18, later the same day).** The "no E1 training command exists" finding below is no longer true: the R6 trainer has since been implemented, reviewed and smoke-tested (DECISION_LOG D-029–D-036). The current operator workflow, blockers and exact commands are in [E1_FINAL_TRAINING_READINESS.md](E1_FINAL_TRAINING_READINESS.md). Gate and audit steps here remain valid, except that grouping verdicts must now be entered through `review-sheet` / `review-import` (required by `confirm-grouping`).

**Prepared:** 2026-12-18, against commit `f64005e` plus these uncommitted operator changes:
- `v3/protocol/licences.json`: SciBERT and MiniLM recorded as `verified`;
- `v3/protocol/audits/*_summary.json`: three summaries, all items still missing.

**Testing:** every command below was run on this machine before writing, except the state-changing ones marked **MOD**. Expected outputs are the real outputs observed.

**Scope:** this runbook prepares everything before E1. It trains nothing, downloads nothing, commits nothing, and never touches STANDARD (`src/`, `artifacts/`), V2 (`v2/`), checkpoints or sealed data.

> **Most important finding.** No E1 training command exists. The V3 CLI deliberately has no training subcommand (`v3/src/papersentry_v3/cli.py`, line 1: "There is deliberately no training command"), and no trainer code exists under `v3/src/`. The E1 trainer is roadmap step R6, which has not been approved or implemented. See §9. Even after every gate in this runbook passes, E1 cannot start until that code is written, reviewed and approved.

## Legend

| Mark | Meaning |
|---|---|
| **RO** | Read-only: writes nothing inside the project except throw-away files under `v3/.cache/` |
| **MOD** | Changes project state; the files written are listed |
| **STOP** | Do not continue. Fix the cause or ask for review first |

## 0. Session setup (RO)

Open **Windows PowerShell** and paste this once per session. Every later block assumes it.

```powershell
Set-Location F:\AI\Ran_Project\PaperSentry
$root = "F:\AI\Ran_Project\PaperSentry"
$py   = "$root\.venv\Scripts\python.exe"
$G    = @("-c", "safe.directory=F:/AI/Ran_Project/PaperSentry")   # per-command only; never global
$env:TEMP = "$root\v3\.cache\tmp"; $env:TMP = $env:TEMP            # keep temp files inside the project
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"           # no downloads
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
```

`v3\run.py` also forces offline mode and redirects every cache into `v3\.cache\`.

## 1. CLI reference (from `cli.py`; there are no other subcommands)

**Invocation:** `& $py -B v3\run.py <command> [options]`

**Options** (all global; each is meaningful only for the commands listed):

| Option | Used by | Meaning |
|---|---|---|
| `--threshold FLOAT` | `groups` | Embedding threshold (default `config.json` → 0.65) |
| `--status TEXT` | `groups` | Threshold status text |
| `--name NAME` | `licence`, `audit-summary` | Ledger entry or audit name (`grouping`, `hard_negatives`, `contradictions`) |
| `--set STATUS` | `licence` | `verified` \| `reported` \| `discrepancy` \| `unverified` (**required** for `licence`) |
| `--source TEXT` | `licence` | Where the licence was read. **Omitting it blanks the stored source** |
| `--licence TEXT` | `licence` | Licence identifier; omitted means kept |

| Command | Type | Writes | Use before E1? |
|---|---|---|---|
| `gates` | **RO** | nothing | **Yes**: readiness |
| `audit-summary [--name N]` | **MOD** (small) | `v3/protocol/audits/<N>_summary.json` | **Yes**: validates sheets |
| `confirm-grouping` | **MOD** | `groups.json`, `component_audit.json`, `folds_A.json`, `folds_B.json`, `audits/grouping_summary.json` | **Yes, once**, after the grouping audit |
| `licence --name N --set S --source T [--licence L]` | **MOD** | `v3/protocol/licences.json` | Optional (§3) |
| `assets` | **MOD** | `v3/protocol/assets.json` (new timestamp; hashes local models) | Optional (re-verifies SciBERT and MiniLM hashes) |
| `scorer-selfcheck` | **MOD** | `v3/protocol/scorer_selfcheck.json` (new timestamp) | Yes (§7) |
| `dry-run` | **MOD** | `v3/protocol/dry_run.json`, `v3/runs/dry-run/record.json` | Yes, after confirmation (§7) |
| `groups` | **MOD** | rewrites `groups.json` and `component_audit.json` | **NO.** Running it after confirmation resets the status to provisional and un-finalises the folds' basis |
| `reserve` | **MOD** | `sealed.json` (no-op if identical, `SealError` if different) | **NO** (already sealed) |
| `folds` | **MOD** | rewrites `folds_A.json` and `folds_B.json` | **NO.** `confirm-grouping` builds them |
| `seal-pubmed` | **MOD** | `sealed.json` (no-op if identical) | **NO** (already sealed) |
| `audit-sheets` | **MOD** | creates sheets only if their manifests are missing | **NO** (samples are frozen) |

## 2. Baseline integrity (all RO)

Run these before you start and again at the end (§7).

### 2.1 STANDARD fingerprint and artefacts

```powershell
& $py -B v2\audit\scripts\integrity.py 2>$null | Select-Object -Last 3
```

Expected:

```
RECOMPUTED signature: c283c5785db6102d8ad8a5ebdfc9f850d8f804aad02660946f4c20af295e60c1
matches results: True
matches user fingerprint: True
```

Drop `Select-Object` to see every line. Every line must end in `True`.

**STOP** if any value is `False` or the signature differs.

### 2.2 V2 run binding

```powershell
@'
import sys
from pathlib import Path
sys.path[:0] = ["v2/src", "src"]
from papersentry_v2.context import open_run
ctx = open_run(Path("v2/runs/followup-01").resolve())
print("V2 open_run OK, signature", ctx["signature"])
'@ | & $py -B -
```

Expected: `V2 open_run OK, signature 874d4401c41bd7fa7bb65f41a1fa3effd50075a034c8f616e5d85e8cf8dceca6`

**STOP** on any exception. That means a bound V2 source or artefact changed.

### 2.3 Checkpoint and explanation hashes

```powershell
$expected = @{
  "v2\runs\followup-01\checkpoints\pubmed\epoch-0002.pt"   = "be5627151c1b495602b9babf6e624493cc054113ceafb322b41a127c3f791e59"
  "v2\runs\followup-01\checkpoints\pubmed\epoch-0007.pt"   = "8e57cc9ec47ba34ee3d08c4a410e98ff042e8233681a603e8c3927f2bc80906f"
  "v2\runs\followup-01\checkpoints\ranker\epoch-0000.pt"   = "e821c56c5fece1bef81f080231fa168f828c8bf9e752f3b0d1557197d458e6df"
  "v2\runs\followup-01\checkpoints\ranker\epoch-0005.pt"   = "40702103698727afc99abbf548aa53e72cdd81f4217a343ff448e7831f38f0a6"
  "v2\runs\followup-01\checkpoints\verifier\epoch-0004.pt" = "f71c472d716c481e144bf3ab4fcca4bb75788e34db097061e97242e9549a8972"
  "v2\runs\followup-01\checkpoints\verifier\epoch-0009.pt" = "1ba2e76a084e33dffdbe6c956ba7eadfb3cde46aaf256696da6913adec4fc32b"
  "v2\runs\followup-01\explanations\validation-22.json"    = "9ca1e0a5c1c342ee639d462cb42373b1c71197ff26ecaf629b720aa8573aa48c"
}
foreach ($f in $expected.Keys) {
  $h = (Get-FileHash -Algorithm SHA256 $f).Hash.ToLower()
  "{0}  {1}" -f $(if ($h -eq $expected[$f]) {"OK  "} else {"FAIL"}), $f
}
```

Expected: seven lines starting with `OK`. STANDARD checkpoints are covered by §2.1.

**STOP** on any `FAIL`.

### 2.4 Git: frozen trees untouched

```powershell
git @G log --oneline -1
git @G status --short -- src artifacts v2 data models configs tests scripts
git @G status --short
```

**Expected:**
- `f64005e feat(v3): add leakage-controlled evaluation protocol tooling (R0-R5)`.
- The second command prints **nothing**.
- The third prints only `v3/` paths. Right now that is:

  ```
   M v3/protocol/licences.json
  ?? v3/docs/
  ?? v3/protocol/audits/contradictions_summary.json
  ?? v3/protocol/audits/grouping_summary.json
  ?? v3/protocol/audits/hard_negatives_summary.json
  ```

**STOP** if any path outside `v3/` appears.

## 3. Model licence records (RO check; optional MOD fix)

```powershell
@'
import json
d = json.load(open("v3/protocol/licences.json", encoding="utf-8"))
for k in ("scibert", "minilm", "scifact"):
    print(k, "|", d[k]["status"], "|", d[k]["licence"], "|", d[k]["use"], "|", d[k]["source"])
'@ | & $py -B -
```

**Observed now:**
- `scibert | verified | Apache-2.0 (expected) | operator to confirm | https://github.com/allenai/scibert/blob/master/LICENSE.txt; https://huggingface.co/allenai/scibert_scivocab_uncased/discussions/1`
- `minilm | verified | Apache-2.0 (expected) | operator to confirm | https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- `scifact | reported | CC BY-NC 2.0 | non-commercial academic research only | allenai/scifact repository README`

What the fields mean (`assets.py`):

| Field | Meaning | Read by gates? |
|---|---|---|
| `status` | `verified` (you read the licence), `reported` (stated by authors or a model card), `discrepancy`, `unverified` | **Yes.** `usable()` is true for verified, reported or discrepancy, so E1's licence gates already pass |
| `licence` | Licence identifier. It still says **"Apache-2.0 (expected)"** because `--licence` was not passed when the status was set | No |
| `source` | Where it was read | No |
| `use` | **The operator-use confirmation field:** free text describing permitted use. It still reads "operator to confirm" | **No.** There is **no CLI option to change it**; `set_licence()` updates only status, source and licence |

**Recommendation.** `use` is descriptive only and does not block E1. To make the record consistent, set the identifier you actually read. Repeat `--set` and `--source` exactly, because an omitted `--source` is stored as empty.

**MOD (optional), writes `v3/protocol/licences.json`.** Only if the licence file you read really says Apache-2.0:

```powershell
& $py -B v3\run.py licence --name scibert --set verified --licence "Apache-2.0" --source "https://github.com/allenai/scibert/blob/master/LICENSE.txt; https://huggingface.co/allenai/scibert_scivocab_uncased/discussions/1"
& $py -B v3\run.py licence --name minilm  --set verified --licence "Apache-2.0" --source "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
```

Expected: each prints the updated JSON entry with `"licence": "Apache-2.0"` and a new `"updated"` timestamp. If you want the `use` text changed as well, that needs a hand edit of the JSON or a code change. Neither is required for E1.

**STOP** if `scibert`, `minilm` or `scifact` shows `unverified`.

**Model files (RO):** `asset_scibert` comes from `v3/protocol/assets.json` (`present-verified`). Re-verifying with `run.py assets` is **MOD** (it rewrites `assets.json` with a new timestamp) and optional. Expected there: `scibert` and `minilm` → `present-verified`; everything else → `absent`.

## 4. Seals (RO)

```powershell
@'
import json, sys
sys.path[:0] = ["v3/src", "v2/src", "src"]
from papersentry.utils.paths import json_lines, local
from papersentry_v3.paths import digest
from papersentry_v3.access import t1_all, training_pool
reg = json.load(open("v3/protocol/sealed.json", encoding="utf-8"))
groups = json.load(open("v3/protocol/groups.json", encoding="utf-8"))
ok = True
for name, entry in reg.items():
    body = {k: v for k, v in entry.items() if k not in ("sealed_at", "content_digest")}
    good = digest(body) == entry["content_digest"] and len(set(entry["ids"])) == entry["count"]
    ok &= good
    print(f"{name}: count={entry['count']} digest_ok={good}")
r = set(reg["scifact-internal-reserve"]["ids"])
pool = {row["id"] for row in training_pool()}
t1 = {row["id"] for row in t1_all()}
c1 = (not r & pool) and (r | pool == t1) and len(pool) == 658
c2 = reg["scifact-internal-reserve"]["groups_digest"] == groups["digest"]
print("reserve: disjoint_from_pool_and_complete =", c1, "| drawn_from_current_groups =", c2)
used = set()
for p in ("data/processed/standard/pubmed_train.jsonl", "v2/runs/followup-01/data/pubmed_train.jsonl"):
    used |= {row["pmid"] for row in json_lines(local(p))}
c3 = not set(reg["pubmed-sealed-slice"]["ids"]) & used
print("pubmed slice: disjoint_from_12000_used =", c3)
print("access markers (unseal events):", sorted(p.name for p in local("v3/protocol/access").glob("*.json")) if local("v3/protocol/access").exists() else "none")
print("SEALS", "OK" if ok and c1 and c3 else "FAIL", "| reserve groups current:", c2)
'@ | & $py -B -
```

Expected (observed):

```
pubmed-sealed-slice: count=5000 digest_ok=True
scifact-internal-reserve: count=117 digest_ok=True
reserve: disjoint_from_pool_and_complete = True | drawn_from_current_groups = True
pubmed slice: disjoint_from_12000_used = True
access markers (unseal events): none
SEALS OK | reserve groups current: True
```

`sha256(v3/protocol/sealed.json)` is now `279dbd34ff02327e7baa56b105a90a71cbcb30a4f7a304fd53a19b9dd8cce590`. It must never change before FINAL-1.

**STOP** if:
- you see `SEALS FAIL`;
- any `digest_ok=False` appears;
- any access marker is listed (that would mean a sealed set was opened).

After `confirm-grouping` (§5.5), `drawn_from_current_groups` stays `True` if τ stays at 0.65. It becomes `False` if τ was lowered. That is **expected and safe**: pool claims merged with reserve claims are excluded instead, and the seal is never edited.

## 5. The 50-pair grouping audit (human; the only E1 blocker that needs you)

### 5.1 Files

| File | Committed? | Contents |
|---|---|---|
| `v3\audits\private\grouping.csv` | **No** (git-ignored) | The sheet you edit; contains claim text |
| `v3\protocol\audits\grouping.json` | Yes | Frozen manifest: `item_id`, cosine bin, `identities_digest`, the original sheet hash (`ba826a66…3498`, still the current file hash) |

### 5.2 CSV schema (exact header, in this order)

```
item_id,id_left,id_right,id_cosine,cosine,left_claim,right_claim,human_overlapping,notes
```

| Column | Meaning | May you edit it? |
|---|---|---|
| `item_id` | 0–49, frozen order | **No** |
| `id_left`, `id_right` | Claim IDs of the pair | **No**: covered by `identities_digest` |
| `id_cosine` | MiniLM cosine similarity, 4 decimals | **No**: covered by `identities_digest` |
| `cosine` | Same value, for reading | **No** |
| `left_claim`, `right_claim` | Claim texts | **No** |
| `human_overlapping` | **Your verdict** | **Yes** |
| `notes` | Free text (optional) | Yes |

**Accepted verdicts:** `yes`, `no` or `unsure` (case-insensitive, surrounding spaces ignored). An empty cell counts as `missing`. Any other value makes `audit-summary` fail with `invalid verdicts`.

**Question** (from the manifest): *Do the two claims express the same or an overlapping proposition (including rewording or negation of each other), so that training on one leaks information about the other?*
- `yes`: same proposition, a paraphrase, a negation or reversal of the other, or one is a narrower or broader version of the other, such that knowing one's label helps with the other.
- `no`: different propositions (they may share the topic, drug or disease).
- `unsure`: genuinely undecidable. It does **not** count towards the lowering rule (only `yes` does), but it still completes the item.

Sample: 10 pairs in each cosine bin [0.55, 0.60), [0.60, 0.65), [0.65, 0.75), [0.75, 0.85) and [0.85, 1.0]. Rows are grouped by bin, in item order. Reserve claims are never included.

### 5.3 How to fill it in without breaking the IDs or similarity scores

1. **Make a private backup** (MOD, inside the ignored folder only):

   ```powershell
   Copy-Item v3\audits\private\grouping.csv v3\audits\private\grouping.backup.csv
   ```
2. **Edit with VS Code or Windows 11 Notepad** (both keep UTF-8 without a BOM): `notepad v3\audits\private\grouping.csv`. Type the verdict between the last two commas of each row, for example `...,"<right claim>",yes,` or `...,no,possible scope difference`. Rows that contain commas are quoted. Do not add or remove quotes, and do not edit any column except `human_overlapping` and `notes`.
3. **Do not open it in Excel** and do not re-save it with `Export-Csv` or `Set-Content`:
   - Excel may reformat `id_cosine`, re-encode the text, or add a BOM.
   - `Export-Csv` in PowerShell 5.1 adds a BOM and re-quotes fields.

   A BOM makes `audit-summary` fail (the first column is read as `\ufeffitem_id`). A changed `id_*` value fails the digest check.
4. If the file breaks, restore it with `Copy-Item v3\audits\private\grouping.backup.csv v3\audits\private\grouping.csv -Force` and start again.
5. **Do not ask an AI tool to fill in verdicts.** The rule requires human judgement.

### 5.4 Pre-check (RO; writes nothing; prints no claim text)

Run it as often as you like while filling in the sheet:

```powershell
@'
import csv, json, sys
from collections import Counter
sys.path[:0] = ["v3/src", "v2/src", "src"]
from papersentry_v3.paths import digest
m = json.load(open("v3/protocol/audits/grouping.json", encoding="utf-8"))
raw = open("v3/audits/private/grouping.csv", "rb").read()
problems = []
if raw.startswith(b"\xef\xbb\xbf"):
    problems.append("file starts with a UTF-8 BOM (saved by Excel/PowerShell?)")
rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
expected = ["item_id", "id_left", "id_right", "id_cosine", "cosine", "left_claim", "right_claim", "human_overlapping", "notes"]
if list(rows[0]) != expected:
    problems.append(f"header changed: {list(rows[0])}")
if [r["item_id"] for r in rows] != [str(i["item_id"]) for i in m["items"]]:
    problems.append("item_id column or row order changed")
num = lambda v: int(v) if v.lstrip("-").isdigit() else float(v)
ident = [{k[3:]: num(v) for k, v in r.items() if k.startswith("id_")} for r in rows]
if digest(ident) != m["identities_digest"]:
    problems.append("id_left / id_right / id_cosine values changed")
if any(r["cosine"] != r["id_cosine"] for r in rows):
    problems.append("cosine column edited")
verdicts = [r["human_overlapping"].strip().lower() for r in rows]
bad = sorted({v for v in verdicts if v and v not in ("yes", "no", "unsure")})
if bad:
    problems.append(f"invalid verdicts: {bad}")
bins = Counter()
for item, v in zip(m["items"], verdicts):
    bins[(f"{item['bin'][0]:.2f}-{item['bin'][1]:.2f}", v or "missing")] += 1
print("rows:", len(rows), "| verdicts:", dict(Counter(v or "missing" for v in verdicts)))
for b in sorted({k[0] for k in bins}):
    print(" ", b, {k[1]: n for k, n in bins.items() if k[0] == b})
print("PRECHECK", "FAIL: " + "; ".join(problems) if problems else "OK")
'@ | & $py -B -
```

**Now (before any verdict):** `rows: 50 | verdicts: {'missing': 50}`, then 10 `missing` per bin, then `PRECHECK OK`.

**When finished:** no `missing` anywhere, then `PRECHECK OK`.

**STOP** on `PRECHECK FAIL`. Restore from the backup and redo the edits.

### 5.5 Validate, then confirm grouping

**(a) Validate** (MOD: writes only `v3/protocol/audits/grouping_summary.json`):

```powershell
& $py -B v3\run.py audit-summary --name grouping
```

**Expected:**
- `"complete": true`;
- `"counts"` with no `"missing"` key;
- `"by_bin"` with 5 keys (`0.55-0.60`, `0.60-0.65`, `0.65-0.75`, `0.75-0.85`, `0.85-1.01`) summing to 10 each.

**STOP:**
- `"complete": false` means verdicts are still missing;
- `ValueError ... sheet items differ` or `... sheet identifiers differ` means IDs were edited (restore the backup);
- `invalid verdicts` means fix the cell values;
- `KeyError: 'item_id'` means the file has a BOM (re-save as UTF-8 without BOM, or restore the backup).

**(b) Apply the pre-registered rule D-017 and finalise the folds** (MOD: rewrites `groups.json`, `component_audit.json`, `folds_A.json`, `folds_B.json`, `grouping_summary.json`). **Run once.**

```powershell
& $py -B v3\run.py confirm-grouping
```

**Rule (`protocol.confirm_grouping`):**
- **Confirm:** if **fewer than 3** pairs are `yes` in each of the bins `0.55-0.60` and `0.60-0.65`, then τ stays 0.65.
- **Lower:** if **3 or more** pairs are `yes` in a bin, τ drops to the lower edge of the lowest such bin (0.60 or 0.55), and groups and folds are rebuilt. τ never rises. Bins at or above 0.65 are informative only.

**Expected output** (a JSON object):
- `"threshold"`: `0.65` (or `0.6` or `0.55`);
- `"status"`: `"confirmed by grouping audit"`, or `"confirmed by grouping audit (lowered from 0.65 to X)"`;
- `"by_bin"`;
- `"folds"`, with A and B each showing `"label_balance_pass": true` and `"group_integrity_pass": true`;
- `"config_threshold": 0.65`.

If τ was **not** lowered, the folds are identical to the current ones (same fold assignment; only `final` and `threshold_status` change).

**Verify (RO):**

```powershell
@'
import json
g = json.load(open("v3/protocol/groups.json", encoding="utf-8"))
print("threshold", g["threshold"], "|", g["threshold_status"])
for p in "AB":
    f = json.load(open(f"v3/protocol/folds_{p}.json", encoding="utf-8"))
    b = f["balance"]
    print(p, "final", f["final"], "| balance", b["label_balance_pass"], b["max_label_deviation"],
          "| integrity", b["group_integrity_pass"], "| sizes", b["size_range"],
          "| excluded (reserve overlap)", len(f["excluded_reserve_overlap"]),
          "| reserve from current groups", f["reserve_drawn_from_current_groups"])
'@ | & $py -B -
```

**Expected (τ = 0.65):**

```
threshold 0.65 | confirmed by grouping audit
A final True | balance True 0.0071 | integrity True | sizes [131, 132] | excluded (reserve overlap) 0 | reserve from current groups True
B final True | balance True 0.0073 | integrity True | sizes [131, 132] | excluded (reserve overlap) 0 | reserve from current groups True
```

**STOP if:**
- `final` is `False`;
- either balance or integrity is `False` (balance tolerance is 0.03);
- with τ lowered, more than about 30 claims are excluded for reserve overlap, or any fold has fewer than about 115 claims. In that case, ask for review before E1.

**If τ was lowered,** before E1:
- Add a decision-log entry recording the verdict counts and the new τ.
- Note that `v3/config.json` still says 0.65. No gate reads it, but update it by a reviewed change so it does not mislead.
- `reserve_drawn_from_current_groups` will be `False`. That is expected (§4).

**Never run `groups`, `folds` or `reserve` afterwards** (§1).

## 6. Decision D-020: keep the 117-claim reserve, or seal SciFact-Open before E1?

**D-020 (DECISION_LOG.md):**
- The internal reserve (117 claims: NEI 44, SUPPORT 49, CONTRADICT 24) is sealed now as the fallback confirmatory set.
- If SciFact-Open is sealed **and** its licence verified **before the first V3 training run**, the reserve may be released into the training pool by a logged decision, and the folds rebuilt.
- **Once any V3 training has run, the reserve stays sealed permanently.**

| | **A. Keep the reserve (default)** | **B. Seal SciFact-Open first, then release the reserve** |
|---|---|---|
| Training pool | 658 claims (775 − 117) | 775 claims (+18%); more CONTRADICT examples (+24) |
| SciFact confirmatory set | Internal reserve: 117 claims, closed corpus, original scorer, CI half-width about ±0.08. V2 trained on these claims, and they come from the same train distribution. Must be labelled "internal held-out, not external" | SciFact-Open: 279 claims from the original **test** split (never seen), open corpus of about 500K abstracts, label-only scorer, pooled and incomplete evidence. Tests open-domain generalisation, not independent claims |
| SciFact-Open later? | Still possible: it can be sealed and used as the primary confirmatory set later, as long as nobody looks at it. The reserve then stays as a second, internal check | It becomes the only SciFact confirmatory set |
| Needs from you | Nothing | (1) Download SciFact-Open into `v3/data/external/scifact_open/`. (2) Read its licence and record it (`run.py licence --name scifact-open ...`). (3) A logged release decision |
| Needs new code (approval required) | No | **Yes.** The current CLI has **no command to seal SciFact-Open**, and **no mechanism to release the reserve**: `training_pool()` always excludes it, and the registry refuses edits. Both must be implemented and reviewed, then the folds rebuilt and the grouping audit re-confirmed |
| Effect on E1 timing | None | Delays E1 until the code and download are done |
| Reversibility | Permanent once E1 trains | Releasing the reserve is permanent too; it cannot be re-sealed honestly |

**Recommendation:** **A (keep the reserve)**, unless you specifically want the extra 117 training claims and are prepared to approve the extra implementation. Under A, SciFact-Open can still become the primary confirmatory set later, which is the protocol's preferred order (EVALUATION_PROTOCOL §9).

**Timing:** the E1 trainer does not exist yet (§9), so the D-020 window stays open until the first V3 training run actually starts. Record your choice in DECISION_LOG.md before that run.

## 7. After confirmation: regression and readiness checks

**Self-check and dry run** (MOD: `scorer_selfcheck.json`, `dry_run.json`, `v3/runs/dry-run/record.json`):

```powershell
& $py -B v3\run.py scorer-selfcheck | Select-String '"passed"'
& $py -B v3\run.py dry-run > $null; if ($?) { "dry-run OK" }
```

**Expected:**
- `  "passed": true,` (the first match line);
- `dry-run OK`.

`dry-run` exercises all 5 final folds on CPU, with no model, and raises `Fold leakage or reserve exposure.` if anything leaks.

**STOP** on `"passed": false`, or on any traceback from `dry-run`.

**Tests and lint** (RO apart from throw-away files in `v3\.cache` and `v2\.cache`):

```powershell
Push-Location v3; & $py -B -m pytest -q --basetemp=.cache\tmp\pytest | Select-Object -Last 1; Pop-Location
Push-Location v2; & $py -B -m pytest -q --basetemp=.cache\tmp\pytest | Select-Object -Last 1; Pop-Location
& $py -B -m pytest -q -p no:cacheprovider --basetemp=v3\.cache\tmp\pytest-root tests | Select-Object -Last 1
& $py -m ruff check --no-cache . | Select-Object -Last 1
```

**Expected:**
- `33 passed`;
- `26 passed`;
- `30 passed, 14 warnings` (the warnings are pre-existing);
- `All checks passed!`.

`v3/tests/test_protocol_artifacts.py` re-verifies on the real files that the folds partition the pool, groups are never split, A refines B, the reserve and PubMed seals are disjoint, and no claim text or per-ID labels are in `v3/protocol/`.

**STOP** on any failure.

**Then repeat §2.1–§2.4** (STANDARD fingerprint, V2 `open_run`, checkpoint hashes, git). The expected outputs are identical, except `git status --short`, which will now also list the modified `v3/protocol/{groups,component_audit,folds_A,folds_B,scorer_selfcheck,dry_run}.json` (and `licences.json`, `assets.json` if you ran §3). It must still list **only `v3/` paths**.

## 8. E1 readiness gate (RO)

```powershell
$g = (& $py -B v3\run.py gates) -join "`n" | ConvertFrom-Json
"E1 unmet ({0}): {1}" -f @($g.unmet_by_experiment.E1).Count, (@($g.unmet_by_experiment.E1) -join ", ")
```

- **Now:** `E1 unmet (3): folds_A_final_and_balanced, folds_B_final_and_intact, grouping_audit_complete`
- **Expected after §5 and §7:** `E1 unmet (0): `

E1's conditions (`gates.CORE`):
- final, balanced folds for A and final, intact folds for B;
- grouping audit complete;
- confirmatory set sealed;
- scorer self-check passed;
- licences for SciFact, SciBERT and MiniLM;
- SciBERT asset verified.

To see all of them, run `$g.conditions | Format-List`.

**STOP** if the count is not 0.

## 9. E1 training command: does not exist (do not invent one)

**What E1 is** (EXPERIMENT_MATRIX): the **B0 reference**, the V2 verifier and ranker recipe on SciBERT, rerun under the V3 protocol:
- Protocol A folds, 5 folds × 3 seeds (231000814–231000816), giving 15 verifier and 15 ranker runs;
- ranker policy `v2_reference`;
- about 2.1 GPU-hours.

**What exists:** the building blocks it would call:
- `supervision.inner_split`, `verifier_pairs`, `ranker_rows`, `probes` and `mined_sentences`;
- `calibration.fit_temperature`;
- `runner.RunRecorder`;
- both scorers.

**What does not exist:**
- a fold-and-seed training loop;
- the model wrappers for V3;
- a CLI subcommand such as `run.py train`.

The V2 training entry point must **not** be used for E1. It trains on V2's splits, writes under `v2/`, and is outside the V3 protocol.

**Status:** **no command to run.** Writing it is roadmap step R6, outside the approved scope (R0–R5). It needs your explicit approval, then implementation, tests, review and a GPU-free dry run, before the first real E1 training.

## 10. Requirements beyond E1 (not E1 blockers)

| Experiment | Extra requirement (beyond E1's) | How to complete it | Gate condition |
|---|---|---|---|
| **E4** (verified contradictions) | Contradiction audit complete: 100 items in `v3\audits\private\contradictions.csv`, column `human_usable` = `yes` / `no` / `unsure` (yes only if the generated claim is fluent **and** a genuine contradiction) | Same editing rules as §5.3, then `& $py -B v3\run.py audit-summary --name contradictions` → `"complete": true` | `contradiction_audit_complete` |
| **E5** (ranker; unlabelled sentences) | Hard-negative audit complete: 150 items (100 `unmarked_cited`, 50 `mined_unjudged`) in `v3\audits\private\hard_negatives.csv`, column `human_relevant` = `yes` / `no` / `unsure` | Same editing rules, then `audit-summary --name hard_negatives` → `"complete": true` | `hard_negative_audit_complete` |
| **E9** (PubMedBERT) | Asset present (`v3\.cache\hf\hub\models--microsoft--BiomedNLP-BiomedBERT-base-uncased-abstract`) **and** licence usable (currently `reported`, MIT) | Operator download (not part of this runbook), then `run.py assets` (MOD) | `asset_and_licence_pubmedbert` |
| **E10** (DeBERTa-v3-base) | Asset present (`v3\.cache\hf\hub\models--microsoft--deberta-v3-base`) **and** licence recorded (currently `unverified`) | Operator download, `run.py assets`, `run.py licence --name deberta-v3-base --set verified --source "..." --licence "..."` | `asset_and_licence_deberta` |

For E4 and E5, the audit sheets have no ID-change safeguard in this runbook's pre-check; `audit-summary` itself verifies the item order and the identifier digest.

**Never blocking E1, listed for completeness:**
- **E14** (agent) is FROZEN.
- **P1** needs the PubMed RCT licence.
- **C1** needs SciFact-Open sealed and licensed.
- **C2** needs the HealthVer files; HealthVer is evaluation-only.
- **E0.1** (dev re-scoring) needs a standalone line `EXPLORATORY_ACCESS: scifact_dev` in DECISION_LOG.md.

## 11. Git policy for this runbook

- **Do not commit or push** as part of this runbook.
- Never stage `v3/audits/private/` (it is git-ignored; do not force-add it).
- Before any later commit, re-run the staged-content scan used for `f64005e`: no claim text, no abstract sentences, no per-ID labels, no claim IDs in audit manifests, no credentials, no model or data files.

## 12. GO / NO-GO checklist for the first V3 training experiment (E1)

| # | Item | Command | Pass condition | Now |
|---|---|---|---|---|
| 1 | STANDARD fingerprint | §2.1 | `matches user fingerprint: True` | ✅ |
| 2 | V2 run binding | §2.2 | signature `874d4401…` | ✅ |
| 3 | Checkpoint and explanation hashes | §2.3 | 7 × `OK` | ✅ |
| 4 | Only `v3/` changed | §2.4 | no paths outside `v3/` | ✅ |
| 5 | SciBERT, MiniLM, SciFact licences usable | §3 | status verified or reported | ✅ (`licence` text still "(expected)"; optional fix) |
| 6 | Reserve and PubMed seals intact, never opened | §4 | `SEALS OK`, no access markers | ✅ |
| 7 | **Grouping audit: 50 human verdicts** | §5.3–§5.5(a) | `PRECHECK OK`, `"complete": true` | ❌ **50 missing** |
| 8 | **Grouping confirmed, folds final** | §5.5(b) | `final True`, balance and integrity `True` | ❌ (depends on 7) |
| 9 | D-020 decision recorded | §6 | DECISION_LOG entry (A: keep the reserve, recommended) | ⏳ your decision |
| 10 | Self-check, dry run, 33/26/30 tests, Ruff | §7 | all pass | ✅ now; re-run after 8 |
| 11 | E1 gate | §8 | `E1 unmet (0)` | ❌ 3 unmet (items 7–8) |
| 12 | **E1 trainer implemented, reviewed and approved** | §9 | a reviewed `run.py` training command exists | ❌ **does not exist (R6 not approved)** |

**Verdict: NO-GO.**
- Items 7, 8 and 11 clear once you complete the 50 grouping verdicts and run `confirm-grouping`.
- Item 12 needs your approval to implement the E1 trainer (R6). Without it, no E1 training command exists to run, even with every gate green.
- Item 9 should be recorded before that first run.
- E4, E5, E9 and E10 have further requirements (§10) that do not block E1.
