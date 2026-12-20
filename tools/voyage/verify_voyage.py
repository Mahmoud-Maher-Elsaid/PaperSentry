"""Verify the Interactive Evidence Voyage.

Rebuilds the page, then checks independently of the builder:
  * every source file's SHA-256 matches the hash embedded in the page;
  * every RECORDED metric re-resolves from its source file (JSON pointer, list length or code default);
  * every number token rendered at build time shows the formatted recorded value;
  * every embedded original figure decodes to the exact bytes of the repository file;
  * the page's decision rule (run in node) reproduces every recorded outer-fold F1 exactly;
  * no reserve claim ID or reserve claim text appears (IDs read from the seal registry; nothing is unsealed);
  * no absolute paths, e-mail addresses, secrets or network references; the page stays under 6 MB.

Run from the project root:  .venv/Scripts/python.exe tools/voyage/verify_voyage.py
Exit code 0 when every check passes.
"""

import ast
import base64
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "PaperSentry_Interactive_Evidence_Voyage.html"
COPY = ROOT / "docs" / "final" / "PaperSentry_Interactive_Evidence_Voyage.html"
APP = ROOT / "tools" / "voyage" / "template" / "app.js"
LIMIT = 6 * 1024 * 1024

checks = []


def check(name, ok, detail=None):
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f"  [{detail}]"))


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def follow(obj, ptr):
    for k in ptr:
        obj = obj[k] if isinstance(obj, dict) else obj[int(k)]
    return obj


def load(rel):
    p = ROOT / rel
    if rel.endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    if rel.endswith(".jsonl"):
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return json.loads(p.read_text(encoding="utf-8"))


def code_default(rel, target, name):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    scope = tree.body
    node = None
    for part in target.split("."):
        node = next(n for n in scope if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
        scope = node.body
    if isinstance(node, ast.ClassDef):
        for n in node.body:
            if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) == name:
                return ast.literal_eval(n.value)
    a = node.args
    pos = a.posonlyargs + a.args
    for arg, d in zip(pos[len(pos) - len(a.defaults):], a.defaults):
        if arg.arg == name:
            return ast.literal_eval(d)
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        if arg.arg == name and d is not None:
            return ast.literal_eval(d)
    raise KeyError(f"{target}.{name}")


def fmt(v, f):
    if v is None:
        return "n/a"
    if f == "int":
        return f"{round(v):,}"
    if f in ("pct0", "pct1", "pct2"):
        return f"{v * 100:.{f[-1]}f}%"
    if f in ("f2", "f3", "f4"):
        return f"{v:.{f[-1]}f}".replace("-", "−")
    return None   # sci / raw: not compared textually


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a == b or abs(a - b) <= 1e-12 * max(1.0, abs(a))
    return a == b


def main():
    py = sys.executable
    r = subprocess.run([py, str(ROOT / "tools" / "voyage" / "build_voyage.py")], cwd=ROOT, capture_output=True, text=True)
    check("builder runs", r.returncode == 0, (r.stdout + r.stderr).strip()[-200:])
    text = PAGE.read_text(encoding="utf-8")
    check("page size under 6 MB", PAGE.stat().st_size < LIMIT, f"{PAGE.stat().st_size / 1e6:.2f} MB")
    check("docs/final copy is byte-identical", COPY.exists() and COPY.read_bytes() == PAGE.read_bytes())

    m = re.search(r'<script id="voyage-data" type="application/json">(.*?)</script>', text, flags=re.S)
    check("embedded data block found", m is not None)
    D = json.loads(m.group(1).replace("<\\/", "</"))

    # sources
    bad = [rel for rel, s in D["sources"].items() if not (ROOT / rel).exists() or sha_file(ROOT / rel) != s["sha256"]]
    check("every source file matches its embedded SHA-256", not bad, f"{len(D['sources'])} files; mismatched {bad[:5]}")

    # metrics
    bad = []
    for key, mt in D["metrics"].items():
        try:
            if mt["op"] == "ast":
                v = code_default(mt["src"], mt["ptr"][0], mt["ptr"][1])
            else:
                v = follow(load(mt["src"]), mt["ptr"])
                if mt["op"] == "len":
                    v = len(v)
            if not same(v, mt["v"]):
                bad.append((key, v, mt["v"]))
        except Exception as e:  # noqa: BLE001
            bad.append((key, "error", str(e)))
    check("every RECORDED metric re-resolves from its artifact", not bad, f"{len(D['metrics'])} metrics; bad {bad[:5]}")

    # build-time number tokens
    strings = []

    def strs(o):
        if isinstance(o, str):
            strings.append(o)
        elif isinstance(o, dict):
            for k, v in o.items():
                if k != "data":
                    strs(v)
        elif isinstance(o, list):
            for v in o:
                strs(v)
    strs({k: v for k, v in D.items() if k not in ("figures", "metrics", "sources")})
    blob = "\n".join(strings) + "\n" + text
    spans = re.findall(r'<span class="num" data-k="([^"]+)" data-f="([^"]+)"[^>]*>(.*?)<span class="badge rec"', blob)
    bad = [(k, shown) for k, f, shown in spans if not k.startswith("$") and fmt(D["metrics"][k]["v"], f) not in (None, html.unescape(shown))]
    spans = [x for x in spans if not x[0].startswith("$")]
    check("every rendered number shows its recorded value", spans and not bad, f"{len(spans)} tokens; bad {bad[:5]}")

    # figures
    bad = []
    for fid, f in D["figures"].items():
        if base64.b64decode(f["data"]) != (ROOT / f["src"]).read_bytes():
            bad.append(fid)
    check("embedded original figures are byte-identical to the repository files", D["figures"] and not bad,
          f"{len(D['figures'])} figures; bad {bad}")

    # demo sources (saved outer-fold scores, traces, attributions ...)
    ds = []
    for v in D.get("demo", {}).get("threshold", []):
        ds.append((v["src"], None))
    bad = [s for s, _ in ds if s not in D["sources"]]
    check("threshold demo sources are hash-registered", not bad, bad)

    # decision rule in node
    node = shutil.which("node")
    if node:
        js = APP.read_text(encoding="utf-8")
        block = js.split("/*DECISION-BEGIN*/")[1].split("/*DECISION-END*/")[0]
        tmp = ROOT / ".tmp" / "phase3"
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "voyage_threshold.json").write_text(json.dumps(D["demo"]["threshold"]), encoding="utf-8")
        script = block + """
const F = JSON.parse(require('fs').readFileSync(process.argv[2], 'utf8')); let sum = 0, ok = true;
for (const f of F) { const s = scoreFold(f, f.tau_label); sum += s.F;
  if (Math.abs(s.F - f.recorded.f1) > 1e-12 || s.corr !== f.recorded.correct || s.pred !== f.recorded.predicted) ok = false; }
console.log(JSON.stringify({ ok, mean: sum / F.length }));"""
        (tmp / "voyage_decide.js").write_text(script, encoding="utf-8")
        out = subprocess.run([node, str(tmp / "voyage_decide.js"), str(tmp / "voyage_threshold.json")], capture_output=True, text=True)
        res = json.loads(out.stdout.strip() or "{}")
        target = D["metrics"]["jrv.cv.mean_f1"]["v"]
        check("node: page decision rule reproduces every recorded outer-fold F1", res.get("ok"), res)
        check("node: mean outer F1 equals the recorded mean exactly", abs(res.get("mean", -1) - target) < 1e-12, f"{res.get('mean')} vs {target}")
    else:
        check("node available for the decision-rule check", False, "node not found")

    # privacy and leakage scans
    for rel in ("src", "v2/src", "v3/src"):
        sys.path.insert(0, str(ROOT / rel))
    from papersentry_v3 import seal
    from papersentry_v3.access import RESERVE, t1_all
    ids = seal.sealed_ids(RESERVE)                                  # identifiers only; nothing is unsealed
    prefixes = [r["claim"][:50] for r in t1_all() if r["id"] in ids]  # held in memory only, never written
    check("seal registry provides reserve IDs", len(ids) > 0, len(ids))

    claim_ids = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "claim_id" and isinstance(v, int):
                    claim_ids.add(v)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(D["demo"])
    for f in D["demo"]["threshold"]:
        claim_ids.update(int(e[0]) for e in f["entries"])
    check("no claim shown or scored in the page is a reserve claim", not (claim_ids & ids),
          f"{len(claim_ids)} claim ids checked; overlap {len(claim_ids & ids)}")
    hits = [rid for rid in ids if re.search(rf"claim[_ ]?id\W{{0,3}}\s*[:=]?\s*{rid}(?![0-9])", text, flags=re.I)
            or re.search(rf"[Cc]laim {rid}(?![0-9])", text)]
    check("no reserve claim ID appears in the page text", not hits, len(hits))
    hits = sum(1 for p in prefixes if p and p in text)
    check("no reserve claim text appears in the page", hits == 0, f"{len(prefixes)} prefixes scanned; hits {hits}")

    check("no absolute Windows or user paths", not re.search(r"[A-Za-z]:[\\/](AI|Users|Program)|/Users/|\\\\Users\\\\|/home/", text))
    emails = set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}", text))
    check("no e-mail addresses", not emails, sorted(emails)[:5])
    secret = [p for p in (r"ghp_[A-Za-z0-9]{20,}", r"gho_[A-Za-z0-9]{20,}", r"hf_[A-Za-z0-9]{30,}", r"sk-[A-Za-z0-9]{20,}",
                          r"AKIA[0-9A-Z]{16}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"xox[baprs]-[A-Za-z0-9-]{10,}") if re.search(p, text)]
    check("no secrets or tokens", not secret, secret)
    net = [p for p in (r"https?://", r"//cdn", r"fonts\.googleapis", r"<link\b", r'src="http', r"@import", r"url\(\s*['\"]?http",
                       r"fetch\(", r"XMLHttpRequest", r"WebSocket", r"navigator\.sendBeacon", r"<iframe") if re.search(p, text, flags=re.I)]
    check("no network references (http, CDN, fonts, link, fetch, XHR, websocket, iframe)", not net, net)
    check("content security policy blocks network access", "default-src 'none'" in text)

    passed = sum(c["ok"] for c in checks)
    report = {"page": PAGE.name, "bytes": PAGE.stat().st_size, "sha256": sha_file(PAGE), "passed": passed, "total": len(checks),
              "checks": checks}
    out = ROOT / "tools" / "voyage" / "verify_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{passed}/{len(checks)} checks passed; report: tools/voyage/verify_report.json")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
