/* PaperSentry — Interactive Evidence Voyage. Plain JavaScript, no frameworks, no network. */
(() => {
'use strict';

// ------------------------------------------------------------------ data, errors, helpers
const ERRORS = [];
window.addEventListener('error', e => ERRORS.push(String(e.message || e)));
window.addEventListener('unhandledrejection', e => ERRORS.push('unhandled: ' + String(e.reason)));
const _ce = console.error.bind(console), _cw = console.warn.bind(console);
console.error = (...a) => { ERRORS.push('console.error: ' + a.join(' ')); _ce(...a); };
console.warn = (...a) => { ERRORS.push('console.warn: ' + a.join(' ')); _cw(...a); };

const D = JSON.parse(document.getElementById('voyage-data').textContent);
const M = D.metrics, ST = D.stations, NODES = D.nodes.filter(n => n.level >= 1), ALLNODES = D.nodes;
const NODE = Object.fromEntries(ALLNODES.map(n => [n.id, n]));
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const LABELS = ['NEI', 'SUPPORT', 'CONTRADICT'];
const GLYPH = { SUPPORT: '✓', CONTRADICT: '✕', NEI: '–' };
const TRACK = { data: '--c-data', pubmed: '--c-pubmed', retrieval: '--c-retrieval', jrv: '--c-jrv', rationale: '--c-rationale',
  calib: '--c-calib', agent: '--c-agent', eval: '--c-eval' };
const TRACK_NAME = { data: 'Data', pubmed: 'PubMed track', retrieval: 'Retrieval', jrv: 'FINAL_JRV', rationale: 'Rationales',
  calib: 'Calibration', agent: 'STANDARD agent', eval: 'Evaluation' };

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'text') el.textContent = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style') el.style.cssText = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false)
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return el;
}
const store = {
  get(k, d) { try { const v = localStorage.getItem('psv.' + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('psv.' + k, JSON.stringify(v)); } catch (e) { /* storage unavailable */ } },
};
const cssv = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const minus = s => s.replace(/-/g, '−');
function fmt(v, f) {
  if (v === null || v === undefined) return 'n/a';
  switch (f) {
    case 'int': return Math.round(v).toLocaleString('en-US');
    case 'pct0': return (v * 100).toFixed(0) + '%';
    case 'pct1': return (v * 100).toFixed(1) + '%';
    case 'pct2': return (v * 100).toFixed(2) + '%';
    case 'f2': return minus(v.toFixed(2));
    case 'f3': return minus(v.toFixed(3));
    case 'f4': return minus(v.toFixed(4));
    case 'sci': { const [m, e] = v.toExponential(1).split('e'); return m.replace(/\.0$/, '') + ' × 10<sup>' + parseInt(e, 10) + '</sup>'; }
    default: return Array.isArray(v) ? v.join(', ') : String(v);
  }
}
function num(key, f) {
  const m = M[key];
  if (!m) throw new Error('unknown metric ' + key);
  return `<span class="num" data-k="${key}" data-f="${f || m.fmt}" tabindex="0">${fmt(m.v, f || m.fmt)}<span class="badge rec" aria-hidden="true">R</span></span>`;
}
const V = key => { if (!M[key]) throw new Error('unknown metric ' + key); return M[key].v; };
function prov(type, src, note) {
  const map = { rec: 'RECORDED', wex: 'WORKED EXAMPLE', ill: 'ILLUSTRATION' };
  return h('span', { class: 'prov ' + type, tabindex: '0', 'data-src': src || '', 'data-note': note || '',
    'aria-label': map[type] + (src ? ': ' + src : '') }, map[type]);
}
const srcInfo = rel => { const s = D.sources[rel]; return s ? `${rel}\nSHA-256 ${s.sha256.slice(0, 16)}…` : rel; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const lbl = l => `<span class="lbl ${l}"><span aria-hidden="true">${GLYPH[l]}</span>${l === 'NEI' ? 'NEI' : l}</span>`;
const cl = (t, s) => (t && t.closest ? t.closest(s) : null);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

// ------------------------------------------------------------------ the decision rule (mirrors v3/src/final_jrv/decide.py)
/*DECISION-BEGIN*/
function softmaxT(l, T) {
  const z = l.map(x => x / T); const m = Math.max(...z); const e = z.map(x => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s);
}
function decideWindows(wins, T, tauLabel, tauRat) {
  // wins: [offset, l0, l1, l2, maxRat] ; returns label index 0 NEI, 1 SUPPORT, 2 CONTRADICT
  let best = null;
  for (const w of wins) {
    const p = softmaxT([w[1], w[2], w[3]], T);
    const dir = Math.max(p[1], p[2]);
    let top = 0; if (p[1] > p[top]) top = 1; if (p[2] > p[top]) top = 2;
    if (top === 0 || dir < tauLabel) continue;
    if (tauRat !== null && w[4] < tauRat) continue;
    if (!best || dir > best.dir || (dir === best.dir && w[0] < best.off)) best = { dir, top, off: w[0] };
  }
  return best ? best.top : 0;
}
function scoreFold(f, tauLabel) {
  let pred = 0, corr = 0;
  for (const e of f.entries) {
    const lab = decideWindows(e[2], f.T, tauLabel, f.tau_rat);
    if (lab) { pred++; if (e[3] && (lab === 1 ? 'S' : 'C') === e[3]) corr++; }
  }
  const P = pred ? corr / pred : 0, R = f.gold ? corr / f.gold : 0, F = P + R ? 2 * P * R / (P + R) : 0;
  return { P, R, F, pred, corr };
}
/*DECISION-END*/
function aggregateFull(windows, T, tl, tr) {
  // full aggregate_abstract on {offset, logits, rat[]} windows: label, sentences, confidence
  const passing = []; let bestDir = 0;
  for (const w of windows) {
    const p = softmaxT(w.logits, T); const dir = Math.max(p[1], p[2]); bestDir = Math.max(bestDir, dir);
    let top = 0; if (p[1] > p[top]) top = 1; if (p[2] > p[top]) top = 2;
    const mr = w.rat.length ? Math.max(...w.rat) : 0;
    w._p = p; w._dir = dir; w._top = top; w._mr = mr;
    w._why = top === 0 ? 'top class is NEI' : dir < tl ? `directional ${dir.toFixed(3)} < τ_label ${tl}` :
      (tr !== null && mr < tr) ? `max rationale ${mr.toFixed(3)} < τ_rat ${tr}` : 'passes';
    if (w._why === 'passes') passing.push(w);
  }
  if (!passing.length) return { label: 'NEI', sentences: [], confidence: 1 - bestDir };
  passing.sort((a, b) => b._dir - a._dir || a.offset - b.offset);
  const win = passing[0];
  const cands = [];
  for (const w of passing) if (w._top === win._top) w.rat.forEach((r, i) => { if (r >= tr) cands.push([r, w.offset + i]); });
  cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  return { label: LABELS[win._top], sentences: cands.slice(0, 3).map(c => c[1]).sort((a, b) => a - b), confidence: win._dir };
}

// ------------------------------------------------------------------ tooltip
const tip = $('#tip');
function showTip(text, x, y) {
  tip.innerHTML = text; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = clamp(x + 12, 4, innerWidth - r.width - 4) + 'px';
  tip.style.top = clamp(y + 14, 4, innerHeight - r.height - 4) + 'px';
}
const hideTip = () => { tip.hidden = true; };
function tipFor(el) {
  if (el.classList.contains('num')) {
    const m = M[el.dataset.k];
    return `<strong>RECORDED</strong> · ${esc(m.label)}<br><code>${esc(m.src)}</code><br>${m.op === 'ast' ? 'default in code: ' : 'pointer: '}<code>${esc(JSON.stringify(m.ptr))}</code><br>SHA-256 <code>${D.sources[m.src].sha256.slice(0, 20)}…</code>`;
  }
  if (el.classList.contains('prov')) {
    const t = el.textContent, src = el.dataset.src, note = el.dataset.note;
    const desc = t === 'RECORDED' ? 'Read from a saved artifact.' : t === 'WORKED EXAMPLE' ? 'Exact computation on a small fictional or development input.' : 'A visual simulation of a mechanism, not a model output.';
    return `<strong>${t}</strong> — ${desc}${src ? '<br><code>' + esc(srcInfo(src)).replace('\n', '<br>') + '</code>' : ''}${note ? '<br>' + esc(note) : ''}`;
  }
  return el.dataset.tip || '';
}
document.addEventListener('mouseover', e => { const el = cl(e.target, '.num, .prov, [data-tip]'); if (el) showTip(tipFor(el), e.clientX, e.clientY); });
document.addEventListener('mousemove', e => { if (!tip.hidden && cl(e.target, '.num, .prov, [data-tip]')) showTip(tip.innerHTML, e.clientX, e.clientY); });
document.addEventListener('mouseout', e => { if (cl(e.target, '.num, .prov, [data-tip]')) hideTip(); });
document.addEventListener('focusin', e => { const el = cl(e.target, '.num, .prov, [data-tip]'); if (el) { const r = el.getBoundingClientRect(); showTip(tipFor(el), r.left, r.bottom); } });
document.addEventListener('focusout', hideTip);

// ------------------------------------------------------------------ state, theme, motion
const S = { mode: 'voyage', st: 0, playing: false, speed: 1, reduced: false, theme: 'light', timer: null, selftest: false };
const mq = q => { try { return matchMedia(q).matches; } catch (e) { return false; } };
S.theme = store.get('theme', mq('(prefers-color-scheme: dark)') ? 'dark' : 'light');
S.reduced = store.get('reduced', mq('(prefers-reduced-motion: reduce)'));
S.st = clamp(store.get('station', 0), 0, ST.length - 1);
const redrawers = new Set();
function applyTheme() {
  document.documentElement.dataset.theme = S.theme;
  $('#btn-theme').textContent = S.theme === 'dark' ? '☀' : '☾';
  $('#btn-theme').setAttribute('aria-label', S.theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  redrawAll();
}
function applyMotion() {
  document.documentElement.dataset.motion = S.reduced ? 'reduced' : 'full';
  $('#btn-motion').setAttribute('aria-pressed', String(S.reduced));
  if (S.reduced) stopLoop(); else startLoop();
  redrawAll();
}
function redrawAll() { for (const f of Array.from(redrawers)) { try { f(); } catch (e) { ERRORS.push('redraw: ' + e.message); } } }
function animate(ms, step, done) {
  if (S.reduced || document.hidden) { step(1); if (done) done(); return; }
  const t0 = performance.now(); let finished = false;
  const fin = () => { if (finished) return; finished = true; step(1); if (done) done(); };
  const loop = now => { if (finished) return; const t = clamp((now - t0) / ms, 0, 1); step(ease(t)); if (t < 1) requestAnimationFrame(loop); else fin(); };
  requestAnimationFrame(loop); setTimeout(fin, ms + 120);
}

// ------------------------------------------------------------------ canvas helpers
function setup(cv, cssH) {
  const dpr = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
  const w = Math.max(10, cv.clientWidth || cv.parentElement.clientWidth || 300);
  const hgt = cssH || cv.clientHeight || 220;
  if (cssH) cv.style.height = cssH + 'px';
  cv.width = Math.round(w * dpr); cv.height = Math.round(hgt * dpr);
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h: hgt };
}
function rr(ctx, x, y, w, hh, r) { ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + hh, r); ctx.arcTo(x + w, y + hh, x, y + hh, r); ctx.arcTo(x, y + hh, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
const FONT = (px, w = 400, fam = 'sans') => `${w} ${px}px ${fam === 'serif' ? cssv('--serif') : fam === 'mono' ? cssv('--mono') : cssv('--sans')}`;
function hits(cv, list) {
  cv._hits = list;
  if (cv._hitBound) return; cv._hitBound = true;
  cv.addEventListener('mousemove', e => {
    const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = (cv._hits || []).find(q => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h);
    if (hit) showTip(hit.text, e.clientX, e.clientY); else hideTip();
  });
  cv.addEventListener('mouseleave', hideTip);
}
function chartBox(title, provEl, canvasH, draw, alt) {
  const cv = h('canvas', { class: 'chart', role: 'img', 'aria-label': alt || title });
  const box = h('div', { class: 'chartbox' }, h('div', { class: 'demo-head' }, h('h4', { text: title, style: 'margin:0;font-size:15px' }), provEl), cv);
  const redraw = () => { if (!cv.isConnected) { redrawers.delete(redraw); return; } draw(cv, canvasH); };
  redrawers.add(redraw); requestAnimationFrame(redraw); setTimeout(redraw, 30);
  box._redraw = redraw; return box;
}
function barChart(cv, H, o) {
  const { ctx, w, h: hh } = setup(cv, H);
  const pad = { l: 46, r: 10, t: 12, b: o.rotate ? 54 : 34 };
  const n = o.cats.length, k = o.series.length, max = o.max || Math.max(...o.series.flatMap(s => s.values)) * 1.08;
  const pw = w - pad.l - pad.r, ph = hh - pad.t - pad.b;
  ctx.font = FONT(12); ctx.fillStyle = cssv('--ink-3'); ctx.strokeStyle = cssv('--grid'); ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) { const y = pad.t + ph - ph * i / 4; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(o.tick ? o.tick(max * i / 4) : (max * i / 4).toFixed(2), pad.l - 6, y + 4); }
  const gw = pw / n, bw = Math.min(28, (gw - 10) / k - 2), list = [];
  o.cats.forEach((c, i) => {
    o.series.forEach((s, j) => {
      const v = s.values[i]; if (v === null || v === undefined) return;
      const x = pad.l + gw * i + (gw - (bw + 2) * k) / 2 + j * (bw + 2), bh = ph * v / max, y = pad.t + ph - bh;
      ctx.fillStyle = s.color; rr(ctx, x, y, bw, Math.max(bh, 1), Math.min(4, bw / 2)); ctx.fill();
      ctx.fillRect(x, y + Math.min(4, bh / 2), bw, Math.max(0, bh - Math.min(4, bh / 2)));
      list.push({ x, y, w: bw, h: bh, text: `${esc(s.name)} · ${esc(c)}: <strong>${o.fmt ? o.fmt(v) : v}</strong>` });
    });
    ctx.fillStyle = cssv('--ink-2'); ctx.font = FONT(12);
    const cx = pad.l + gw * i + gw / 2;
    if (o.rotate) { ctx.save(); ctx.translate(cx, hh - pad.b + 10); ctx.rotate(-0.5); ctx.textAlign = 'right'; ctx.fillText(c, 0, 0); ctx.restore(); }
    else { ctx.textAlign = 'center'; ctx.fillText(c.length > 14 ? c.slice(0, 13) + '…' : c, cx, hh - pad.b + 16); }
  });
  if (k > 1) { let x = pad.l; ctx.font = FONT(12); o.series.forEach(s => { ctx.fillStyle = s.color; ctx.fillRect(x, hh - 12, 10, 10); ctx.fillStyle = cssv('--ink-2'); ctx.textAlign = 'left'; ctx.fillText(s.name, x + 14, hh - 3); x += ctx.measureText(s.name).width + 30; }); }
  hits(cv, list);
}
function forest(cv, H, rows, o = {}) {
  const { ctx, w, h: hh } = setup(cv, H || 34 * rows.length + 40);
  const lab = Math.min(170, w * 0.36), pad = { l: lab + 8, r: 64, t: 10, b: 26 };
  const lo = o.min !== undefined ? o.min : Math.min(0, ...rows.map(r => r.lo ?? r.v)) - 0.02;
  const hi = o.max !== undefined ? o.max : Math.max(0, ...rows.map(r => r.hi ?? r.v)) + 0.02;
  const X = v => pad.l + (w - pad.l - pad.r) * (v - lo) / (hi - lo), rowH = (hh - pad.t - pad.b) / rows.length, list = [];
  ctx.strokeStyle = cssv('--grid'); ctx.fillStyle = cssv('--ink-3'); ctx.font = FONT(12); ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) { const v = lo + (hi - lo) * i / 4, x = X(v); ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, hh - pad.b); ctx.stroke(); ctx.fillText(minus(v.toFixed(2)), x, hh - 8); }
  if (lo < 0 && hi > 0) { ctx.strokeStyle = cssv('--ink-2'); ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(X(0), pad.t); ctx.lineTo(X(0), hh - pad.b); ctx.stroke(); ctx.setLineDash([]); }
  rows.forEach((r, i) => {
    const y = pad.t + rowH * (i + .5);
    ctx.fillStyle = cssv('--ink'); ctx.textAlign = 'right'; ctx.font = FONT(13);
    ctx.fillText(r.label.length > 26 ? r.label.slice(0, 25) + '…' : r.label, lab, y + 4);
    if (r.lo !== undefined && r.lo !== null) { ctx.strokeStyle = r.color; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(X(r.lo), y); ctx.lineTo(X(r.hi), y); ctx.moveTo(X(r.lo), y - 5); ctx.lineTo(X(r.lo), y + 5); ctx.moveTo(X(r.hi), y - 5); ctx.lineTo(X(r.hi), y + 5); ctx.stroke(); ctx.lineWidth = 1; }
    ctx.fillStyle = r.color; ctx.beginPath(); ctx.arc(X(r.v), y, 5.5, 0, 7); ctx.fill(); ctx.strokeStyle = cssv('--paper'); ctx.lineWidth = 2; ctx.stroke(); ctx.lineWidth = 1;
    ctx.fillStyle = cssv('--ink-2'); ctx.textAlign = 'left'; ctx.font = FONT(12); ctx.fillText(minus(r.v.toFixed(4)), w - pad.r + 6, y + 4);
    list.push({ x: 0, y: y - rowH / 2, w, h: rowH, text: `${esc(r.label)}: <strong>${minus(r.v.toFixed(4))}</strong>` + (r.lo !== undefined && r.lo !== null ? ` (95% CI ${minus(r.lo.toFixed(4))} to ${minus(r.hi.toFixed(4))})` : ' (no interval computed)') });
  });
  hits(cv, list);
}
function lineChart(cv, H, o) {
  const { ctx, w, h: hh } = setup(cv, H);
  const pad = { l: 48, r: 12, t: 12, b: 40 };
  const xs = o.xs, all = o.series.flatMap(s => s.values.filter(v => v !== null && v !== undefined));
  if (!all.length) { ctx.fillStyle = cssv('--ink-3'); ctx.font = FONT(13); ctx.fillText('not recorded for this run', pad.l, hh / 2); return; }
  let lo = o.min !== undefined ? o.min : Math.min(...all), hi = o.max !== undefined ? o.max : Math.max(...all);
  if (hi - lo < 1e-9) { hi += 0.5; lo -= 0.5; }
  const X = x => pad.l + (w - pad.l - pad.r) * (x - xs[0]) / Math.max(1, xs[xs.length - 1] - xs[0]);
  const Y = v => pad.t + (hh - pad.t - pad.b) * (1 - (v - lo) / (hi - lo));
  ctx.strokeStyle = cssv('--grid'); ctx.fillStyle = cssv('--ink-3'); ctx.font = FONT(12);
  for (let i = 0; i <= 4; i++) { const v = lo + (hi - lo) * i / 4; ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke(); ctx.textAlign = 'right'; ctx.fillText(v.toFixed(2), pad.l - 6, Y(v) + 4); }
  ctx.textAlign = 'center'; xs.forEach(x => ctx.fillText(String(x), X(x), hh - pad.b + 16));
  ctx.fillText(o.xlabel || 'epoch', (pad.l + w - pad.r) / 2, hh - 4);
  if (o.marker !== undefined && o.marker !== null) { ctx.strokeStyle = cssv('--ink'); ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(X(o.marker), pad.t); ctx.lineTo(X(o.marker), hh - pad.b); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = cssv('--ink'); ctx.textAlign = 'left'; ctx.fillText(o.markerLabel || 'best', X(o.marker) + 4, pad.t + 10); }
  const list = [];
  o.series.forEach(s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath(); let started = false;
    s.values.forEach((v, i) => { if (v === null || v === undefined) { started = false; return; } const x = X(xs[i]), y = Y(v); if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y); });
    ctx.stroke(); ctx.lineWidth = 1;
    s.values.forEach((v, i) => { if (v === null || v === undefined) return; ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(X(xs[i]), Y(v), 4, 0, 7); ctx.fill();
      list.push({ x: X(xs[i]) - 8, y: Y(v) - 8, w: 16, h: 16, text: `${esc(s.name)} · epoch ${xs[i]}: <strong>${v.toFixed(4)}</strong>` }); });
  });
  let x = pad.l; ctx.font = FONT(12);
  o.series.forEach(s => { ctx.fillStyle = s.color; ctx.fillRect(x, pad.t - 2, 14, 3); ctx.fillStyle = cssv('--ink-2'); ctx.textAlign = 'left'; ctx.fillText(s.name, x + 18, pad.t + 3); x += ctx.measureText(s.name).width + 34; });
  hits(cv, list);
}
function matrix(labels, mat, mode) {
  const t = h('table', { class: 'mat' });
  const max = Math.max(...mat.flat());
  t.append(h('tr', null, h('th', { html: 'gold ↓ / pred →' }), ...labels.map(l => h('th', { text: l.slice(0, 4) }))));
  mat.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0);
    t.append(h('tr', null, h('th', { text: labels[i] }), ...row.map((v, j) => {
      const rate = tot ? v / tot : 0, a = mode === 'pct' ? rate : v / max;
      const bg = `color-mix(in srgb, ${i === j ? cssv('--c-jrv') : cssv('--c-agent')} ${Math.round(8 + a * 70)}%, ${cssv('--paper')})`;
      return h('td', { style: `background:${bg};color:${a > .55 ? '#fff' : 'inherit'}`, tabindex: '0',
        'data-tip': `gold ${esc(labels[i])}, predicted ${esc(labels[j])}: <strong>${v.toLocaleString('en-US')}</strong> (${(rate * 100).toFixed(1)}% of the gold row)` },
        mode === 'pct' ? (rate * 100).toFixed(1) + '%' : v.toLocaleString('en-US'));
    })));
  });
  return h('div', { class: 'tbl-wrap' }, t);
}
const series = i => cssv('--s' + i);

// ------------------------------------------------------------------ demos
const DEMOS = {};
function demoBox(title, badge, ...kids) { return h('section', { class: 'demo', 'aria-label': title }, h('div', { class: 'demo-head' }, h('h3', { text: title }), badge), ...kids); }

DEMOS.eda = () => {
  const e = D.demo.eda; let split = 'final';
  const roles = ['BACKGROUND', 'OBJECTIVE', 'METHODS', 'RESULTS', 'CONCLUSIONS'];
  const pubBox = chartBox('PubMed 200k RCT sentence roles', prov('rec', e.src), 220, (cv, H) =>
    barChart(cv, H, { cats: roles, series: [{ name: split, color: series(1), values: roles.map(r => e.pubmed[split][r]) }], fmt: v => v.toLocaleString('en-US'), tick: v => Math.round(v).toLocaleString('en-US') }));
  const seg = h('div', { class: 'seg', role: 'group', 'aria-label': 'PubMed split' }, ...['train', 'validation', 'final'].map(s =>
    h('button', { type: 'button', 'aria-pressed': String(s === split), onclick: ev => { split = s; $$('button', seg).forEach(b => b.setAttribute('aria-pressed', String(b === ev.currentTarget))); pubBox._redraw(); } }, s === 'final' ? 'test (final)' : s)));
  const labs = ['SUPPORT', 'CONTRADICT', 'NEI'], sp = ['train', 'validation', 'final'];
  const sfBox = chartBox('SciFact claim labels in the STANDARD splits', prov('rec', e.src), 220, (cv, H) =>
    barChart(cv, H, { cats: labs, series: sp.map((s, i) => ({ name: s === 'final' ? 'final (official dev)' : s, color: series(i + 1), values: labs.map(l => e.scifact[s][l]) })), fmt: v => String(v), tick: v => Math.round(v) }));
  return demoBox('Label distributions', prov('rec', e.src), h('div', { class: 'ctl' }, seg), pubBox, sfBox,
    h('p', { class: 'note', text: 'PubMed "train" is the full training file; the STANDARD models trained on a fixed sample of it.' }));
};

DEMOS.tokenizer = () => {
  const t = D.demo.tokenizer, wd = D.demo.windowing; let padTo = 0;
  const words = h('div');
  const renderWords = (arr, el) => { el.innerHTML = ''; arr.forEach(w => el.append(h('span', { class: 'tok', 'data-tip': `“${esc(w.word)}” → ${w.pieces.map(esc).join(' ')}` },
    h('span', null, w.pieces.join(' ')), h('small', { text: w.ids.join(' ') })))); };
  const cw = h('div', { class: 'tokens' }), sw = h('div', { class: 'tokens' }); renderWords(t.claim_words, cw); renderWords(t.sentence_words, sw);
  const seq = h('div', { class: 'tokens' }), maskInfo = h('p', { class: 'note' });
  const renderSeq = () => {
    seq.innerHTML = ''; const n = t.pair_tokens.length, L = padTo ? Math.max(padTo, n) : n;
    for (let i = 0; i < L; i++) {
      const real = i < n, tk = real ? t.pair_tokens[i] : '[PAD]', id = real ? t.pair_ids[i] : t.special['[PAD]'];
      const cls = 'tok' + (tk.startsWith('[') ? ' special' : '') + (!real ? ' pad' : '') + (tk.startsWith('##') ? ' cont' : '');
      seq.append(h('span', { class: cls, 'data-tip': `position ${i} · id ${id} · segment ${real ? t.token_type_ids[i] : 0} · attention mask ${real ? 1 : 0}` }, h('span', { text: tk }), h('small', { text: `${id} · m${real ? 1 : 0}` })));
    }
    maskInfo.textContent = `${n} real tokens` + (padTo ? `, padded to ${L}: ${L - n} [PAD] positions get attention mask 0 and are ignored.` : ' (no padding in a batch of one).');
  };
  renderSeq();
  const sel = h('select', { 'aria-label': 'Padded length', onchange: e => { padTo = +e.target.value; renderSeq(); } },
    h('option', { value: '0' }, 'no padding'), h('option', { value: String(Math.ceil((t.pair_tokens.length + 1) / 16) * 16) }, `pad to ${Math.ceil((t.pair_tokens.length + 1) / 16) * 16}`), h('option', { value: '128' }, 'pad to 128'));
  // windowing
  const head = 1 + wd.claim_tokens_used + 1 + wd.title_tokens_used + 1;
  const slider = h('input', { type: 'range', min: '256', max: String(wd.max_len), step: '16', value: String(wd.max_len), 'aria-label': 'Maximum length in tokens' });
  const outW = h('div'), readout = h('span', { class: 'num-plain' });
  const plan = L => {
    const wins = []; let start = 0; const S2 = wd.sentences;
    for (;;) { let used = head, kept = 0;
      for (let i = start; i < S2.length; i++) { let n = S2[i].tokens; const room = L - used - 1; if (n > room) { if (i === start && room > 0) n = room; else break; } used += n + 1; kept++; }
      wins.push({ start, kept, length: used }); start += kept; if (start >= S2.length || kept === 0) return wins; }
  };
  const renderWin = () => {
    const L = +slider.value; readout.textContent = L + ' tokens';
    let used = head, cut = wd.sentences.length;
    for (let i = 0; i < wd.sentences.length; i++) { used += wd.sentences[i].tokens + 1; if (used > L) { cut = i; break; } }
    const wins = plan(L); const lostTrunc = wd.gold_sentences.filter(g => g >= cut).length;
    const lostWin = wd.gold_sentences.filter(g => !wins.some(w => g >= w.start && g < w.start + w.kept)).length;
    const same = L === wd.max_len && JSON.stringify(wins.map(w => [w.start, w.kept, w.length])) === JSON.stringify(wd.windows.map(w => [w.start, w.kept, w.length]));
    outW.innerHTML = '';
    const bar = h('div', { class: 'winbar', role: 'img', 'aria-label': `${wins.length} windows` });
    const total = wd.sentences.length;
    wins.forEach((w, i) => bar.append(h('span', { style: `width:${100 * w.kept / total}%;background:${series(i % 3 === 0 ? 1 : i % 3 === 1 ? 3 : 7)}`, 'data-tip': `window ${i + 1}: sentences ${w.start + 1}–${w.start + w.kept}, ${w.length} tokens` }, `W${i + 1}`)));
    const txt = h('p', { class: 'abstract' });
    wd.sentences.forEach((s, i) => txt.append(h('span', { class: 'sent' + (wd.gold_sentences.includes(i) ? ' gold' : '') + (i >= cut ? ' dropped' : ''), 'data-tip': `sentence ${i + 1}: ${s.tokens} tokens${wd.gold_sentences.includes(i) ? ' · gold rationale' : ''}${i >= cut ? ' · lost under plain truncation' : ''}` }, s.text + ' ')));
    outW.append(bar,
      h('p', { html: `Plain truncation at ${L}: keeps sentences 1–${cut}, <strong class="${lostTrunc ? 'bad' : 'ok'}">loses ${lostTrunc} of ${wd.gold_sentences.length} gold rationale sentences</strong>. Whole-sentence windows: ${wins.length} windows, <strong class="${lostWin ? 'bad' : 'ok'}">${lostWin} lost</strong>.` +
        (L === wd.max_len ? (same ? ' <span class="ok">✓ identical to the recorded window plan of the frozen encoder.</span>' : ' <span class="bad">differs from the recorded plan</span>') : '') }),
      h('p', { class: 'note', html: `Claim ${wd.claim_id} (${esc(wd.label)}), abstract ${wd.doc_id}: “${esc(wd.claim)}”. Header = [CLS] + ${wd.claim_tokens_used} claim + [SEP] + ${wd.title_tokens_used} title + [SEP] = ${head} tokens; each sentence adds its tokens + 1 [SEP]. Gold sentences are underlined; struck-through sentences are lost by plain truncation.` }), txt);
  };
  slider.addEventListener('input', renderWin); renderWin();
  // embedding view
  const emb = D.demo.embedding;
  const et = h('table', { class: 't' }, h('tr', null, h('th', { text: 'token' }), h('th', { class: 'n', text: 'id' }), ...Array.from({ length: emb.dims_shown }, (_, i) => h('th', { class: 'n', text: 'd' + i }))));
  emb.tokens.slice(0, 10).forEach(r => et.append(h('tr', null, h('td', { class: 'io', text: r.token }), h('td', { class: 'n', text: r.id }), ...r.values.map(v => h('td', { class: 'n', text: minus(v.toFixed(3)) })))));
  return h('div', null,
    demoBox('WordPiece tokens of a development claim', prov('rec', D.demo.ri_src, 'run offline with the local SciBERT tokenizer'),
      h('p', { class: 'note', html: `“${esc(t.claim)}”` }), cw,
      h('p', { class: 'note', html: `Evidence sentence: “${esc(t.sentence)}”` }), sw,
      h('h4', { text: 'Model input: [CLS] claim [SEP] sentence [SEP]', style: 'margin:10px 0 6px;font-size:15px' }),
      h('div', { class: 'ctl' }, h('label', null, 'Padding ', sel)), seq, maskInfo,
      h('p', { class: 'note', html: `Vocabulary ${num('model.vocab')} pieces; lower-cased: ${t.lowercase ? 'yes' : 'no'}. Pieces with a purple edge are ## continuations.` })),
    demoBox('Whole-sentence windows vs plain truncation', prov('rec', D.demo.ri_src, 'real token counts; the window plan is recomputed in the page and checked against the recorded one'),
      h('div', { class: 'ctl' }, h('label', null, 'max length ', slider), readout), outW),
    demoBox('Embedding lookup', prov('rec', D.demo.ri_src, 'first 8 of 768 dimensions of the frozen FINAL_JRV word-embedding matrix'),
      h('p', { class: 'note', html: `Each token id selects one row of a ${num('model.vocab')} × ${num('model.hidden')} table. Shown: the first ${emb.dims_shown} of ${D.demo.facts.hidden_size} dimensions (position and segment embeddings are added afterwards).` }),
      h('div', { class: 'tbl-wrap' }, et)));
};

DEMOS.tfidf = () => {
  const docs = ['patients were randomly assigned to two groups', 'the drug reduced pain in patients', 'pain scores were lower in the drug group'];
  const off = new Set(['the', 'in', 'to', 'were']);
  const out = h('div'), chips = h('div', { class: 'tokens' });
  const vocabAll = Array.from(new Set(docs.join(' ').split(' '))).sort();
  vocabAll.forEach(wd => chips.append(h('button', { type: 'button', class: 'chip-btn', 'aria-pressed': String(!off.has(wd)), onclick: e => { off.has(wd) ? off.delete(wd) : off.add(wd); e.currentTarget.setAttribute('aria-pressed', String(!off.has(wd))); render(); } }, wd)));
  const render = () => {
    const vocab = vocabAll.filter(w => !off.has(w)), N = docs.length;
    const tf = docs.map(d => { const c = {}; d.split(' ').forEach(w => { if (!off.has(w)) c[w] = (c[w] || 0) + 1; }); return c; });
    const df = Object.fromEntries(vocab.map(w => [w, tf.filter(c => c[w]).length]));
    const idf = Object.fromEntries(vocab.map(w => [w, Math.log((1 + N) / (1 + df[w])) + 1]));
    const vec = tf.map(c => { const v = vocab.map(w => c[w] ? (1 + Math.log(c[w])) * idf[w] : 0); const n = Math.hypot(...v) || 1; return v.map(x => x / n); });
    const cos = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
    const tbl = h('table', { class: 't' }, h('tr', null, h('th', { text: 'term' }), h('th', { class: 'n', text: 'df' }), h('th', { class: 'n', html: 'idf = ln((1+N)/(1+df)) + 1' }), ...docs.map((_, i) => h('th', { class: 'n', text: `x${i + 1}` }))));
    vocab.forEach((w, j) => tbl.append(h('tr', null, h('td', { class: 'io', text: w }), h('td', { class: 'n', text: df[w] }), h('td', { class: 'n', text: idf[w].toFixed(3) }), ...vec.map(v => h('td', { class: 'n', text: v[j] ? v[j].toFixed(3) : '·' })))));
    out.innerHTML = '';
    out.append(h('div', { class: 'tbl-wrap' }, tbl),
      h('p', { html: `Cosine similarity: s1·s2 = <strong>${cos(vec[0], vec[1]).toFixed(3)}</strong>, s1·s3 = <strong>${cos(vec[0], vec[2]).toFixed(3)}</strong>, s2·s3 = <strong>${cos(vec[1], vec[2]).toFixed(3)}</strong>. Rows are L2-normalised, so cosine is a dot product.` }));
  };
  render();
  return demoBox('TF-IDF on three fictional sentences', prov('wex', '', 'fictional sentences; same formula as scikit-learn TfidfVectorizer(sublinear_tf=True), unigrams only'),
    h('ol', { class: 'note' }, ...docs.map(d => h('li', { text: d }))), h('p', { class: 'note', text: 'Tap a word to remove it from the vocabulary (as a stop word) and watch every number update.' }), chips, out);
};

DEMOS.seqvsattn = () => {
  const roles = ['BACKGROUND', 'OBJECTIVE', 'METHODS', 'METHODS', 'RESULTS', 'CONCLUSIONS'];
  let t = 2;
  const cvBox = chartBox('Who sees what at one step', prov('ill', '', 'a schematic: no model output is shown'), 230, (cv, H) => {
    const { ctx, w, h: hh } = setup(cv, H);
    const n = 6, bw = Math.min(90, (w - 40) / n - 8), gap = (w - n * bw) / (n + 1);
    const xs = Array.from({ length: n }, (_, i) => gap + i * (bw + gap));
    const y1 = 30, y2 = 140;
    ctx.font = FONT(12, 600); ctx.textAlign = 'center';
    xs.forEach((x, i) => {
      [y1, y2].forEach((y, row) => {
        const active = row === 0 ? i <= t : true;
        ctx.fillStyle = i === t ? cssv('--c-agent') : active ? cssv('--paper-2') : cssv('--bg');
        ctx.strokeStyle = cssv('--rule'); rr(ctx, x, y, bw, 34, 6); ctx.fill(); ctx.stroke();
        ctx.fillStyle = i === t ? '#fff' : cssv('--ink'); ctx.fillText('S' + (i + 1), x + bw / 2, y + 21);
      });
    });
    ctx.fillStyle = cssv('--ink-2'); ctx.textAlign = 'left'; ctx.font = FONT(13);
    ctx.fillText('BiLSTM: forward state carries S1…S' + (t + 1) + ' one step at a time; the backward pass brings later sentences', 8, y1 - 10);
    ctx.fillText('Self-attention: S' + (t + 1) + ' reads every sentence directly in one layer', 8, y2 - 10);
    ctx.strokeStyle = cssv('--c-pubmed'); ctx.lineWidth = 2;
    for (let i = 0; i < t; i++) { ctx.beginPath(); ctx.moveTo(xs[i] + bw, y1 + 17); ctx.lineTo(xs[i + 1], y1 + 17); ctx.stroke(); }
    ctx.strokeStyle = cssv('--c-jrv');
    xs.forEach((x, i) => { if (i === t) return; ctx.globalAlpha = .75; ctx.beginPath(); ctx.moveTo(xs[t] + bw / 2, y2 + 34); ctx.quadraticCurveTo((xs[t] + x) / 2 + bw / 2, y2 + 80, x + bw / 2, y2 + 34); ctx.stroke(); ctx.globalAlpha = 1; });
    ctx.lineWidth = 1;
  }, 'BiLSTM passes information step by step; attention connects all sentences at once');
  const sl = h('input', { type: 'range', min: '0', max: '5', value: String(t), 'aria-label': 'Current sentence', oninput: e => { t = +e.target.value; cvBox._redraw(); } });
  return demoBox('Sequential reading vs all-pairs attention', prov('ill'), h('div', { class: 'ctl' }, h('label', null, 'current sentence ', sl)), cvBox,
    h('p', { class: 'note', text: 'Typical role order in an RCT abstract: ' + roles.join(' → ') + '. Both models in PubMed get the previous and next sentence explicitly.' }));
};

DEMOS.attention = () => {
  const toks = ['drug', 'reduced', 'pain', 'risk'];
  const Q = [[1, 0], [0, 1], [1, 1], [0, 2]], K = [[1, 1], [0, 1], [1, 0], [2, 0]], Vv = [[1, 0], [0, 1], [1, 1], [2, 1]];
  const out = h('div');
  const grid = (name, A) => { const t = h('table', { class: 't' }, h('tr', null, h('th', { text: name }), h('th', { text: 'd1' }), h('th', { text: 'd2' })));
    A.forEach((row, i) => t.append(h('tr', null, h('td', { class: 'io', text: toks[i] }), ...row.map((v, j) => h('td', null, h('input', { type: 'number', value: String(v), step: '1', 'aria-label': `${name} ${toks[i]} dimension ${j + 1}`, oninput: e => { A[i][j] = +e.target.value || 0; render(); } })))))); return t; };
  const render = () => {
    const d = 2, s = Q.map(q => K.map(k => q[0] * k[0] + q[1] * k[1]));
    const sc = s.map(r => r.map(v => v / Math.sqrt(d)));
    const A = sc.map(r => { const m = Math.max(...r), e = r.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b, 0); return e.map(v => v / z); });
    const O = A.map(r => [0, 1].map(j => r.reduce((acc, a, i) => acc + a * Vv[i][j], 0)));
    const tab = (title, Mx, f) => { const t = h('table', { class: 't' }, h('tr', null, h('th', { html: title }), ...toks.map(x => h('th', { class: 'n', text: x })))); Mx.forEach((r, i) => t.append(h('tr', null, h('td', { class: 'io', text: toks[i] }), ...r.map(v => h('td', { class: 'n', text: f(v) }))))); return t; };
    out.innerHTML = '';
    out.append(h('div', { class: 'grid2' }, h('div', { class: 'tbl-wrap' }, tab('QK<sup>⊤</sup>', s, v => String(v))), h('div', { class: 'tbl-wrap' }, tab('QK<sup>⊤</sup> / √2', sc, v => v.toFixed(3)))),
      h('div', { class: 'grid2' }, h('div', { class: 'tbl-wrap' }, tab('softmax (rows sum to 1)', A, v => v.toFixed(3))),
        h('div', { class: 'tbl-wrap' }, (() => { const t = h('table', { class: 't' }, h('tr', null, h('th', { text: 'output = A V' }), h('th', { class: 'n', text: 'd1' }), h('th', { class: 'n', text: 'd2' }))); O.forEach((r, i) => t.append(h('tr', null, h('td', { class: 'io', text: toks[i] }), ...r.map(v => h('td', { class: 'n', text: v.toFixed(3) }))))); return t; })())));
  };
  render();
  const at = D.demo.attention; let head = at.cls_to_claim_mass.indexOf(Math.max(...at.cls_to_claim_mass));
  const hm = h('div');
  const renderHm = () => {
    const A = at.heads[head], n = at.tokens.length, max = Math.max(...A.flat());
    const t = h('table', { class: 'mat', style: 'font-size:12px' }, h('tr', null, h('th', { text: '' }), ...at.tokens.map(x => h('th', { text: x, style: 'writing-mode:vertical-rl;transform:rotate(180deg);font-family:var(--mono);font-weight:400' }))));
    for (let i = 0; i < n; i++) t.append(h('tr', null, h('th', { text: at.tokens[i], style: 'font-family:var(--mono);font-weight:400;text-align:right' }), ...A[i].map((v, j) => h('td', { style: `padding:2px;min-width:18px;height:18px;background:color-mix(in srgb, ${cssv('--c-jrv')} ${Math.round(100 * v / max)}%, ${cssv('--paper')})`, tabindex: '-1', 'data-tip': `${esc(at.tokens[i])} → ${esc(at.tokens[j])}: ${v.toFixed(4)}` }, ''))));
    hm.innerHTML = ''; hm.append(h('div', { class: 'tbl-wrap' }, t), h('p', { class: 'note', text: `Layer ${at.layer}, head ${head + 1}: [CLS] puts ${(at.cls_to_claim_mass[head] * 100).toFixed(1)}% of its attention on the claim tokens. Rows are not renormalised: the rest goes to the title and abstract.` }));
  };
  const hsel = h('select', { 'aria-label': 'Attention head', onchange: e => { head = +e.target.value; renderHm(); } }, ...at.heads.map((_, i) => h('option', { value: String(i), selected: i === head }, 'head ' + (i + 1))));
  renderHm();
  return h('div', null,
    demoBox('Scaled dot-product attention, by hand', prov('wex', '', 'four tokens, two-dimensional integer Q, K, V; edit any value'),
      h('div', { class: 'grid2' }, grid('Q', Q), grid('K', K)), grid('V', Vv), out),
    demoBox('Attention of the frozen model on a development claim', prov('rec', D.demo.ri_src, 'computed by inference with the frozen FINAL_A checkpoint on CPU (Phase 3); training-pool claim'),
      h('div', { class: 'ctl' }, h('label', null, 'head ', hsel)), hm));
};

DEMOS.pubmed_board = () => {
  const models = ['tfidf', 'bilstm_target', 'bilstm_context', 'scibert_target', 'scibert_context'];
  const names = { tfidf: 'TF-IDF + LR', bilstm_target: 'BiLSTM (target)', bilstm_context: 'BiLSTM-Context', scibert_target: 'SciBERT (target)', scibert_context: 'SciBERT-Context' };
  const tbl = h('table', { class: 't' }, h('tr', null, h('th', { text: 'model' }), h('th', { class: 'n', text: 'accuracy' }), h('th', { class: 'n', text: 'macro-F1' }), h('th', { class: 'n', text: 'macro-P' }), h('th', { class: 'n', text: 'macro-R' }), h('th', { class: 'n', text: 'parameters' })));
  models.forEach(m => tbl.append(h('tr', null, h('td', { text: names[m] }), ...['accuracy', 'macro_f1', 'macro_precision', 'macro_recall', 'parameters'].map(k => h('td', { class: 'n', html: num(`pub.${m}.${k}`) })))));
  const bars = chartBox('Accuracy and macro-F1 (PubMed test)', prov('rec', 'artifacts/metrics/standard/results.json'), 230, (cv, H) =>
    barChart(cv, H, { cats: models.map(m => names[m]), series: [{ name: 'accuracy', color: series(1), values: models.map(m => V(`pub.${m}.accuracy`)) }, { name: 'macro-F1', color: series(2), values: models.map(m => V(`pub.${m}.macro_f1`)) }], max: 1, fmt: v => (v * 100).toFixed(2) + '%', tick: v => (v * 100).toFixed(0) + '%' }));
  const deltas = chartBox('Paired macro-F1 differences (bootstrap over abstracts)', prov('rec', 'artifacts/metrics/standard/results.json'), 190, (cv, H) =>
    forest(cv, H, [['bilstm_ctx', 'BiLSTM: context − target'], ['scibert_ctx', 'SciBERT: context − target'], ['vs_tfidf', 'SciBERT-Ctx − TF-IDF'], ['vs_bilstm', 'SciBERT-Ctx − BiLSTM-Ctx']].map(([k, l], i) =>
      ({ label: l, v: V(`pub.delta.${k}.point`), lo: V(`pub.delta.${k}.lo`), hi: V(`pub.delta.${k}.hi`), color: series(i + 1) }))));
  let sel = 'scibert_context', mode = 'count';
  const mwrap = h('div');
  const renderM = () => { const c = D.demo.confusions.pubmed[sel]; mwrap.innerHTML = ''; mwrap.append(matrix(c.labels, c.matrix, mode)); };
  const msel = h('select', { 'aria-label': 'Model for confusion matrix', onchange: e => { sel = e.target.value; renderM(); } }, ...models.map(m => h('option', { value: m, selected: m === sel }, names[m])));
  const mtog = h('button', { type: 'button', class: 'chip-btn', 'aria-pressed': 'false', onclick: e => { mode = mode === 'count' ? 'pct' : 'count'; e.currentTarget.setAttribute('aria-pressed', String(mode === 'pct')); e.currentTarget.textContent = mode === 'pct' ? 'show counts' : 'show row %'; renderM(); } }, 'show row %');
  renderM();
  const roles = Object.keys(D.demo.confusions.pubmed.scibert_context.labels ? {} : {});
  void roles;
  const pc = h('table', { class: 't' }, h('tr', null, h('th', { text: 'per-class F1' }), ...D.demo.confusions.pubmed.scibert_context.labels.map(l => h('th', { class: 'n', text: l.slice(0, 4) }))));
  models.forEach(m => pc.append(h('tr', null, h('td', { text: names[m] }), ...D.demo.confusions.pubmed.scibert_context.labels.map(l => h('td', { class: 'n', html: num(`pub.${m}.f1.${l}`) })))));
  return demoBox('PubMed results board', prov('rec', 'artifacts/metrics/standard/results.json'),
    h('div', { class: 'tbl-wrap' }, tbl), bars, deltas, h('div', { class: 'tbl-wrap' }, pc),
    h('div', { class: 'ctl' }, h('label', null, 'confusion matrix ', msel), mtog), mwrap,
    h('p', { class: 'task-note', text: 'PubMed sentence classification only — not SciFact claim verification.' }));
};

DEMOS.bm25 = () => {
  const corpus = ['Aspirin reduced the risk of stroke in older adults.', 'Statins lower cholesterol and reduce cardiovascular events.',
    'A drug trial found no effect of aspirin on cancer risk.', 'Exercise reduces blood pressure in adults with hypertension.',
    'Aspirin and statins were compared for stroke prevention in a large randomised trial of older adults with high cardiovascular risk.'];
  const tok = s => s.toLowerCase().match(/[a-z0-9]+/g) || [];
  const q = h('input', { type: 'text', value: 'aspirin stroke risk', 'aria-label': 'Query', style: 'min-width:180px;border:1px solid var(--rule);border-radius:6px;padding:3px 6px;background:var(--paper)' });
  const k1 = h('input', { type: 'range', min: '0', max: '3', step: '0.1', value: String(V('bm25.k1')), 'aria-label': 'k1' });
  const b = h('input', { type: 'range', min: '0', max: '1', step: '0.05', value: String(V('bm25.b')), 'aria-label': 'b' });
  const kv = h('span'), bv = h('span'), out = h('div');
  const render = () => {
    const K1 = +k1.value, B = +b.value; kv.textContent = K1.toFixed(1); bv.textContent = B.toFixed(2);
    const docs = corpus.map(tok), N = docs.length, avg = docs.reduce((a, d) => a + d.length, 0) / N, terms = Array.from(new Set(tok(q.value)));
    const idf = Object.fromEntries(terms.map(t => { const n = docs.filter(d => d.includes(t)).length; return [t, Math.log1p((N - n + .5) / (n + .5))]; }));
    const rows = docs.map((d, i) => { let s = 0; const parts = terms.map(t => { const f = d.filter(x => x === t).length; const c = f ? idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * d.length / avg)) : 0; s += c; return c; }); return { i, s, parts, len: d.length }; });
    rows.sort((a, c) => c.s - a.s || a.i - c.i);
    const t = h('table', { class: 't' }, h('tr', null, h('th', { text: 'rank' }), h('th', { text: 'document' }), h('th', { class: 'n', text: '|d|' }), ...terms.map(x => h('th', { class: 'n', text: x })), h('th', { class: 'n', text: 'BM25' })));
    rows.forEach((r, j) => t.append(h('tr', null, h('td', { text: j + 1 }), h('td', { text: corpus[r.i] }), h('td', { class: 'n', text: r.len }), ...r.parts.map(p => h('td', { class: 'n', text: p ? p.toFixed(3) : '·' })), h('td', { class: 'n', html: `<strong>${r.s.toFixed(3)}</strong>` }))));
    out.innerHTML = ''; out.append(h('p', { class: 'note', html: `avgdl = ${avg.toFixed(2)} words · IDF: ${terms.map(x => `${esc(x)} ${idf[x].toFixed(3)}`).join(', ')}` }), h('div', { class: 'tbl-wrap' }, t));
  };
  [q, k1, b].forEach(x => x.addEventListener('input', render)); render();
  const r = D.demo.rrf, list = h('ol', { class: 'note' });
  if (r) r.bm25.slice(0, 8).forEach(d => list.append(h('li', { html: `${r.gold.includes(d) ? '<strong class="ok">gold ✓</strong> ' : ''}${esc(r.titles[d] || d)} <span class="io">(${d})</span>` })));
  return h('div', null,
    demoBox('BM25 on a five-document toy corpus', prov('wex', '', 'fictional documents; same formula and IDF as src/papersentry/retrieval/index.py; sliders start at the project values'),
      h('div', { class: 'ctl' }, h('label', null, 'query ', q), h('label', null, 'k₁ ', k1, kv), h('label', null, 'b ', b, bv)), out),
    r ? demoBox('Real BM25 ranking for a SciFact dev claim', prov('rec', r.src, r.rule), h('p', { html: `“${esc(r.claim)}” (claim ${r.claim_id})` }), list) : h('p', { class: 'note', text: 'no recorded example' }));
};

DEMOS.rrf = () => {
  const r = D.demo.rrf; if (!r) return h('p', { text: 'not recorded' });
  let K = V('rrf.k');
  const out = h('div');
  const kin = h('input', { type: 'range', min: '1', max: '120', step: '1', value: String(K), 'aria-label': 'RRF constant k' }), kv = h('span');
  const render = () => {
    K = +kin.value; kv.textContent = String(K) + (K === V('rrf.k') ? ' (project value)' : '');
    const sc = {}; [r.bm25, r.dense].forEach(L => L.forEach((d, i) => { sc[d] = (sc[d] || 0) + 1 / (K + i + 1); }));
    const fused = Object.entries(sc).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, 10);
    const col = (title, L, f) => h('div', null, h('h4', { text: title, style: 'font-size:14px;margin:4px 0' }), h('ol', { class: 'note', style: 'padding-left:1.4em;margin:0' }, ...L.slice(0, 10).map((d, i) => h('li', { html: `${r.gold.includes(+d) ? '<strong class="ok">✓</strong> ' : ''}<span data-tip="${esc(r.titles[d] || '')}">${d}</span>${f ? ' · ' + f(d, i) : ''}` }))));
    out.innerHTML = '';
    out.append(h('div', { class: 'grid2' }, col('BM25 rank', r.bm25), col('Dense (MiniLM) rank', r.dense)),
      col(`Fused: Σ 1/(${K} + rank)`, fused.map(x => x[0]), d => sc[d].toFixed(5)),
      h('p', { class: 'note', html: `Gold abstract ${r.gold.join(', ')}: BM25 rank ${r.gold.map(g => r.bm25.indexOf(g) + 1).join(', ')}, dense rank ${r.gold.map(g => r.dense.indexOf(g) + 1).join(', ')}, fused rank ${r.gold.map(g => fused.findIndex(x => +x[0] === g) + 1 || '>10').join(', ')}. The project fuses the top-50 of each list; only the recorded top-20 are fused here.` }));
  };
  kin.addEventListener('input', render); render();
  const rk = ['1', '5', '10', '20'], sys = ['bm25', 'dense', 'hybrid', 'hybrid_reranked'];
  const rbox = chartBox('Recall@k on STANDARD queries', prov('rec', 'artifacts/metrics/standard/results.json'), 220, (cv, H) =>
    barChart(cv, H, { cats: rk.map(k => '@' + k), series: sys.map((s, i) => ({ name: s.replace('_', ' + '), color: series(i + 1), values: rk.map(k => V(`ret.std.${s}.r${k}`)) })), max: 1, fmt: v => (v * 100).toFixed(1) + '%', tick: v => (v * 100).toFixed(0) + '%' }));
  const cvb = chartBox('Recall@k inside FINAL_JRV cross-validation (pooled outer folds)', prov('rec', 'v3/results/FINAL_JRV/final/summary.json'), 200, (cv, H) =>
    barChart(cv, H, { cats: ['@1', '@3', '@5', '@10', '@20'], series: [{ name: 'hybrid (frozen)', color: series(3), values: ['1', '3', '5', '10', '20'].map(k => V(`ret.cv.r${k}`)) }], max: 1, fmt: v => (v * 100).toFixed(1) + '%', tick: v => (v * 100).toFixed(0) + '%' }));
  return demoBox('Reciprocal Rank Fusion on recorded rank lists', prov('rec', r.src, r.rule), h('p', { html: `“${esc(r.claim)}”` }), h('div', { class: 'ctl' }, h('label', null, 'k ', kin, kv)), out, rbox, cvb);
};

DEMOS.journey = (start = 0) => {
  const J = D.demo.journeys; let ji = start % J.length;
  const out = h('div');
  const tabs = h('div', { class: 'seg', role: 'group', 'aria-label': 'Claim' }, ...J.map((j, i) => h('button', { type: 'button', 'aria-pressed': String(i === ji), onclick: e => { ji = i; $$('button', tabs).forEach(b => b.setAttribute('aria-pressed', String(b === e.currentTarget))); render(); } }, j.kind)));
  const render = () => {
    const j = J[ji]; out.innerHTML = '';
    out.append(h('p', { html: `<strong>Claim ${j.claim_id}</strong> (fold ${j.fold} held-out): “${esc(j.claim)}”` }),
      h('p', { class: 'note', html: `1. Retrieval: frozen hybrid pool (top 20). Gold evidence: ${Object.keys(j.gold_docs).map(d => `${d} (${j.gold_docs[d].label}, rank ${j.pool_top20.indexOf(+d) + 1 || '>20'})`).join('; ') || 'none (NEI claim)'}. 2. Fold calibration: k = ${j.k}, T = ${j.T.toFixed(4)}, τ_label = ${j.tau_label}, τ_rat = ${j.tau_rat}.` }));
    j.items.forEach(it => {
      const wins = it.windows.map(w => ({ offset: w.offset, logits: w.logits, rat: w.rat }));
      const dec = aggregateFull(wins, j.T, j.tau_label, j.tau_rat);
      const saved = it.pred || { label: 'NEI', sentences: [] };
      const same = dec.label === saved.label && JSON.stringify(dec.sentences) === JSON.stringify(saved.sentences);
      const card = h('div', { class: 'box' }, h('h3', { html: `rank ${it.rank} · abstract ${it.doc_id} ${lbl(dec.label)} ${it.gold ? '<span class="note">gold: ' + lbl(it.gold.label) + '</span>' : '<span class="note">not gold evidence (gold = NEI)</span>'}` }),
        h('p', { class: 'note', text: it.title }));
      wins.forEach((w, wi) => {
        const pb = (name, p, c, mark) => h('div', { class: 'pbar' }, h('span', { html: name }), h('span', { class: 'track' }, h('span', { class: 'fill', style: `width:${(p * 100).toFixed(1)}%;background:${c}` }), mark !== undefined ? h('span', { class: 'mark', style: `left:${mark * 100}%`, 'data-tip': 'τ_label' }) : null), h('span', { text: p.toFixed(3) }));
        card.append(h('p', { class: 'note', html: `window ${wi + 1} (sentences ${w.offset + 1}–${w.offset + w.rat.length}): <strong class="${w._why === 'passes' ? 'ok' : ''}">${esc(w._why)}</strong>` }),
          pb(lbl('NEI'), w._p[0], cssv('--nei')), pb(lbl('SUPPORT'), w._p[1], cssv('--sup'), j.tau_label), pb(lbl('CONTRADICT'), w._p[2], cssv('--con'), j.tau_label), pb('max P<sub>rat</sub>', w._mr, cssv('--c-rationale'), j.tau_rat));
      });
      const abs = h('p', { class: 'abstract' });
      it.sentences.forEach((s, i) => abs.append(h('span', { class: 'sent' + (it.gold && it.gold.sentences.includes(i) ? ' gold' : '') + (dec.sentences.includes(i) ? ' rat' : ''), 'data-tip': `sentence ${i}` + (dec.sentences.includes(i) ? ' · predicted rationale' : '') + (it.gold && it.gold.sentences.includes(i) ? ' · gold rationale' : '') }, s + ' ')));
      card.append(h('p', { html: `aggregate_abstract → ${lbl(dec.label)} confidence ${dec.confidence.toFixed(3)}, rationale sentences [${dec.sentences.join(', ')}] · <span class="${same ? 'ok' : 'bad'}">${same ? '✓ identical to the saved outer-fold prediction' : '✗ differs from saved prediction'}</span>` }),
        h('details', null, h('summary', { text: 'abstract text (highlight = predicted rationale, underline = gold rationale)' }), abs));
      out.append(card);
    });
  };
  render();
  return demoBox('Claim journey: saved cross-validation outputs, replayed', prov('rec', D.demo.threshold[0].src, 'saved window scores of the C1 fold-0 model; aggregate_abstract re-run in the page'), tabs, out);
};
DEMOS.journey2 = () => DEMOS.journey(1);

DEMOS.curves = () => {
  const C = D.demo.curves; const units = C.final_jrv; let ui = 0, pub = 'scibert_context';
  const lossBox = chartBox('Training loss per epoch', prov('rec', units[0].src), 200, (cv, H) => { const u = units[ui], xs = u.history.map(x => x.epoch);
    lineChart(cv, H, { xs, series: [{ name: 'total', color: series(1), values: u.history.map(x => x.train_loss) }, { name: 'label', color: series(2), values: u.history.map(x => x.train_label_loss) }, { name: 'rationale', color: series(7), values: u.history.map(x => x.train_rationale_loss) }], marker: u.best_epoch, markerLabel: 'restored epoch ' + u.best_epoch }); });
  const f1Box = chartBox('Inner-validation end-to-end F1 per epoch', prov('rec', units[0].src), 200, (cv, H) => { const u = units[ui], xs = u.history.map(x => x.epoch);
    lineChart(cv, H, { xs, series: [{ name: 'inner F1', color: series(3), values: u.history.map(x => x.f1 ?? null) }], marker: u.best_epoch, markerLabel: 'best ' + u.best_epoch }); });
  const info = h('p', { class: 'note' });
  const upd = () => { const u = units[ui]; info.textContent = `${u.name}: status ${u.status}, ${u.history.length} epochs, best/restored epoch ${u.best_epoch}. Source: ${u.src}` + (u.name.startsWith('FINAL_A') ? ' — the Plan A retrain has no validation set, so no F1 curve exists.' : ''); lossBox._redraw(); f1Box._redraw(); };
  const sel = h('select', { 'aria-label': 'Training run', onchange: e => { ui = +e.target.value; upd(); } }, ...units.map((u, i) => h('option', { value: String(i) }, u.name)));
  const pbox = chartBox('STANDARD-stage curves (validation macro-F1 and loss)', prov('rec', C.standard_src), 200, (cv, H) => { const hs = C.standard[pub], xs = hs.map(x => x.epoch);
    lineChart(cv, H, { xs, series: [{ name: 'train loss', color: series(1), values: hs.map(x => x.train_loss) }, { name: 'validation loss', color: series(2), values: hs.map(x => x.validation_loss) }, { name: 'validation macro-F1', color: series(3), values: hs.map(x => x.validation_macro_f1) }], min: 0 }); });
  const psel = h('select', { 'aria-label': 'STANDARD model', onchange: e => { pub = e.target.value; pbox._redraw(); } }, ...Object.keys(C.standard).map(k => h('option', { value: k, selected: k === pub }, k)));
  upd();
  return demoBox('Learning curves', prov('rec', 'v3/runs/FINAL_JRV/*/report.json'), h('div', { class: 'ctl' }, h('label', null, 'FINAL_JRV run ', sel)), info, lossBox, f1Box,
    h('div', { class: 'ctl' }, h('label', null, 'STANDARD model ', psel)), pbox,
    h('p', { class: 'note', text: 'Losses and F1 share no axis: they are drawn on separate charts. The STANDARD chart mixes a loss and an F1 on one 0-based scale only because both lie in [0, 1.1].' }));
};

DEMOS.threshold = () => {
  const F = D.demo.threshold; let tau = V('dec.tau_label'), mode = 'recorded';
  const out = h('div');
  const sl = h('input', { type: 'range', min: '0.30', max: '0.95', step: '0.01', value: String(tau), 'aria-label': 'tau label', disabled: true });
  const tv = h('span');
  const modeBtn = h('button', { type: 'button', class: 'chip-btn', 'aria-pressed': 'true', onclick: e => { mode = mode === 'recorded' ? 'uniform' : 'recorded'; e.currentTarget.setAttribute('aria-pressed', String(mode === 'recorded')); sl.disabled = mode === 'recorded'; render(); } }, 'per-fold calibrated τ (recorded)');
  const render = () => {
    tau = +sl.value; tv.textContent = mode === 'recorded' ? 'per fold' : tau.toFixed(2) + (Math.abs(tau - V('dec.tau_label')) < 1e-9 ? ' (Plan A value)' : '');
    const t = h('table', { class: 't' }, h('tr', null, ...['fold', 'k', 'τ_label', 'τ_rat', 'P', 'R', 'F1', 'saved'].map((x, i) => h('th', { class: i ? 'n' : '', text: x }))));
    let sum = 0, allOk = true;
    F.forEach(f => {
      const tl = mode === 'recorded' ? f.tau_label : tau, s = scoreFold(f, tl); sum += s.F;
      const ok = mode === 'recorded' ? Math.abs(s.F - f.recorded.f1) < 1e-12 : null; if (ok === false) allOk = false;
      t.append(h('tr', null, h('td', { text: f.fold }), h('td', { class: 'n', text: f.k }), h('td', { class: 'n', text: tl.toFixed(2), 'data-tip': `fold ${f.fold}: T = ${f.T.toFixed(4)}` }), h('td', { class: 'n', text: f.tau_rat }),
        h('td', { class: 'n', text: s.P.toFixed(4) }), h('td', { class: 'n', text: s.R.toFixed(4) }), h('td', { class: 'n', html: `<strong>${s.F.toFixed(4)}</strong>` }), h('td', { class: 'n', 'data-tip': `recorded outer-fold F1 ${f.recorded.f1.toFixed(6)} (${f.recorded.correct} correct of ${f.recorded.predicted} predicted)`, html: f.recorded.f1.toFixed(4) + (ok === null ? '' : ok ? ' <span class="ok">✓</span>' : ' <span class="bad">✗</span>') })));
    });
    const mean = sum / F.length;
    out.innerHTML = '';
    out.append(h('div', { class: 'tbl-wrap' }, t), h('p', { html: `Mean outer-fold F1: <strong>${mean.toFixed(4)}</strong>` + (mode === 'recorded' ? (Math.abs(mean - V('jrv.cv.mean_f1')) < 1e-12 && allOk ? ` <span class="ok">✓ reproduces the recorded mean ${num('jrv.cv.mean_f1')} exactly</span>` : ' <span class="bad">does not reproduce</span>') : ` (recorded, fold-calibrated: ${num('jrv.cv.mean_f1')})`) }));
    out.dataset.mean = String(mean); out.dataset.ok = String(mode === 'recorded' && allOk && Math.abs(mean - V('jrv.cv.mean_f1')) < 1e-12);
  };
  sl.addEventListener('input', render); render();
  return demoBox('Threshold exploration on development predictions', prov('rec', F[0].src, 'saved outer-fold window scores of all 5 folds; decision rule re-applied in the page'),
    h('p', { class: 'warnline', text: 'Exploration on development predictions; the frozen thresholds were chosen on inner validation only. Moving the slider changes nothing in the frozen system.' }),
    h('div', { class: 'ctl' }, modeBtn, h('label', null, 'uniform τ_label ', sl), tv), out);
};

DEMOS.trace = () => {
  const T = D.demo.traces; let ti = 0, si = 0, timer = null;
  const out = h('div'), gauge = h('div', { class: 'gauge', role: 'progressbar', 'aria-label': 'documents used', 'aria-valuemin': '0', 'aria-valuemax': String(V('agent.budget.max_docs')) }, h('span')), gl = h('p', { class: 'note' });
  const tabs = h('div', { class: 'seg', role: 'group', 'aria-label': 'Trace' }, ...T.map((t, i) => h('button', { type: 'button', 'aria-pressed': String(i === 0), onclick: e => { ti = i; si = 0; $$('button', tabs).forEach(b => b.setAttribute('aria-pressed', String(b === e.currentTarget))); render(); } }, 'claim ' + t.claim_id)));
  const describe = (s, t) => {
    const title = d => esc(t.titles[String(d)] || String(d));
    switch (s.action) {
      case 'analyze_claim': return `<strong>Analyse claim</strong> → keywords: ${s.keywords.map(esc).join(', ')}`;
      case 'plan': return `<strong>Plan</strong>: method ${s.method}, reranking ${s.reranking}, budget ${esc(JSON.stringify(s.budget))}, threshold ${s.threshold}`;
      case 'retrieve': return `<strong>Tool: retrieve</strong> (round ${s.round}) query “${esc(s.query)}” — ${esc(s.reason)}; ${s.documents.length} candidates`;
      case 'rerank': return `<strong>Tool: rerank</strong> (round ${s.round}) → top: ${s.document_ids.slice(0, 3).map(title).join(' · ')}`;
      case 'select_evidence': return `<strong>Select evidence</strong> (round ${s.round}) for ${Object.keys(s.evidence).length} abstracts`;
      case 'verify': return `<strong>Tool: verify</strong> (round ${s.round}): ` + Object.entries(s.predictions).map(([d, p]) => `${lbl(p.label)} ${p.confidence.toFixed(2)} <span class="note">${title(d).slice(0, 40)}</span>`).join('; ');
      case 'plan_follow_up': return `<strong>Decide: continue</strong> → plan round ${s.round}: “${esc(s.query)}” — <em>${esc(s.reason)}</em>`;
      case 'stop': return `<strong>Decide: stop</strong> — reason ${esc(s.reason)} → final ${lbl(s.decision)}`;
      default: return esc(JSON.stringify(s));
    }
  };
  const render = () => {
    const t = T[ti]; out.innerHTML = '';
    const seen = new Set(); t.trace.slice(0, si + 1).forEach(s => { if (s.action === 'verify') Object.keys(s.predictions).forEach(d => seen.add(d)); });
    const maxd = V('agent.budget.max_docs'); gauge.firstChild.style.width = (100 * seen.size / maxd) + '%'; gauge.setAttribute('aria-valuenow', String(seen.size));
    const round = Math.max(1, ...t.trace.slice(0, si + 1).map(s => s.round || 1));
    gl.innerHTML = `budget: ${seen.size} of ${maxd} documents verified · round ${round} of ${V('agent.budget.max_rounds')}`;
    const ol = h('ol', { class: 'steps' });
    t.trace.forEach((s, i) => ol.append(h('li', { class: i === si ? 'cur' : i > si ? 'future' : '', html: `<span class="note">step ${s.step}</span> ` + describe(s, t) })));
    out.append(h('p', { html: `<strong>Claim ${t.claim_id}</strong>: “${esc(t.claim)}” — gold ${lbl(t.gold)}` }), h('p', { class: 'note', text: 'Selected by rule: ' + t.rule }), ol,
      si === t.trace.length - 1 ? h('p', { html: `Agent answer ${lbl(t.label)}${t.abstained ? ' (abstained)' : ''}, stop reason ${esc(t.stop_reason)}, ${t.assessed} abstracts assessed. Same claim: single pass ${lbl(t.single)}, budget-matched single pass ${lbl(t.budget_matched)}.` }) : null);
  };
  const play = h('button', { type: 'button', class: 'primary', onclick: () => { if (timer) { clearInterval(timer); timer = null; play.textContent = 'Play'; return; } play.textContent = 'Pause'; timer = setInterval(() => { if (!play.isConnected) { clearInterval(timer); return; } if (si >= T[ti].trace.length - 1) { clearInterval(timer); timer = null; play.textContent = 'Play'; return; } si++; render(); }, S.reduced ? 250 : 900 / S.speed); } }, 'Play');
  const ctl = h('div', { class: 'ctl' }, h('button', { type: 'button', class: 'ghost', onclick: () => { si = Math.max(0, si - 1); render(); } }, '◀ step'), play,
    h('button', { type: 'button', class: 'ghost', onclick: () => { si = Math.min(T[ti].trace.length - 1, si + 1); render(); } }, 'step ▶'),
    h('button', { type: 'button', class: 'ghost', onclick: () => { si = T[ti].trace.length - 1; render(); } }, 'end'));
  render();
  return demoBox('Saved STANDARD-agent action traces', prov('rec', 'artifacts/predictions/standard/scifact.jsonl', 'complete saved action_trace of the STANDARD agent (SciFact official dev claims)'), tabs, ctl, gauge, gl, out);
};

DEMOS.ig = () => {
  const A = D.demo.ig; let ai = 0, kind = 2;
  const out = h('div');
  const tabs = h('div', { class: 'seg', role: 'group', 'aria-label': 'Example' }, ...A.map((a, i) => h('button', { type: 'button', 'aria-pressed': String(i === 0), onclick: e => { ai = i; $$('button', tabs).forEach(b => b.setAttribute('aria-pressed', String(b === e.currentTarget))); render(); } }, `claim ${a.claim_id}`)));
  const kb = h('button', { type: 'button', class: 'chip-btn', 'aria-pressed': 'false', onclick: e => { kind = kind === 2 ? 3 : 2; e.currentTarget.setAttribute('aria-pressed', String(kind === 3)); e.currentTarget.textContent = kind === 3 ? 'showing occlusion' : 'show occlusion'; render(); } }, 'show occlusion');
  const render = () => {
    const a = A[ai]; out.innerHTML = '';
    const mx = Math.max(...a.tokens.map(t => Math.abs(t[kind]))) || 1;
    const seg = [h('p', { class: 'note', text: 'claim' }), h('p'), h('p', { class: 'note', text: 'evidence sentences ' + a.evidence_indices.join(', ') }), h('p')];
    a.tokens.forEach(t => { const v = t[kind], c = v >= 0 ? cssv('--sup') : cssv('--con');
      seg[t[1] === 0 ? 1 : 3].append(h('span', { class: 'ig-tok', style: `background:color-mix(in srgb, ${c} ${Math.round(85 * Math.abs(v) / mx)}%, transparent)`, 'data-tip': `${esc(t[0])}: IG ${t[2].toFixed(4)}, occlusion ${t[3].toFixed(4)}` }, t[0].replace(/^##/, '')), ' '); });
    const sumIG = a.tokens.reduce((s, t) => s + t[2], 0), gap = a.target_logit - a.baseline_logit, rel = Math.abs(a.residual) / Math.abs(gap || 1);
    out.append(h('p', { html: `Gold ${lbl(a.gold)}, STANDARD verifier prediction ${lbl(a.prediction)}, abstract ${a.doc_id}. Baseline: ${esc(a.baseline)}.` }), ...seg,
      h('p', { html: `Completeness: f(x) − f(x′) = ${a.target_logit.toFixed(3)} − ${a.baseline_logit.toFixed(3)} = <strong>${gap.toFixed(3)}</strong>; recorded residual <strong>${a.residual.toFixed(3)}</strong> (${(rel * 100).toFixed(0)}% of the gap) with ${a.steps} steps → <strong class="${rel > 0.05 ? 'bad' : 'ok'}">${rel > 0.05 ? 'not converged: token scores are indicative only' : 'converged'}</strong>. Sum of the shown token attributions: ${sumIG.toFixed(3)}.` }),
      h('p', { html: `Deletion test (top tokens removed): IG ${a.ig_drop.toFixed(3)}, occlusion ${a.occ_drop.toFixed(3)}, random tokens ${a.random_drop.toFixed(3)} (mean logit drop).` }));
  };
  render();
  return demoBox('Integrated Gradients (saved STANDARD attributions)', prov('rec', A[0].src, 'saved attributions of the STANDARD verifier, not FINAL_JRV'), tabs, h('div', { class: 'ctl' }, kb), out,
    h('p', { class: 'note', text: 'Colour = sign (teal pushes towards the target label, vermilion against it); intensity = magnitude. Hover a token for exact values.' }));
};

DEMOS.results = () => {
  const box = h('div');
  const sys3 = [['FINAL_JRV', 'jrv', 1], ['E1_CAL', 'e1cal', 2], ['E1', 'e1', 3]];
  box.append(
    chartBox('SciFact CV: pooled abstract label-only F1 with 95% group-bootstrap CI', prov('rec', 'v3/results/FINAL_JRV/final/summary.json'), 140, (cv, H) =>
      forest(cv, H, sys3.map(([n, k, i]) => ({ label: n, v: V(`${k}.cv.pooled_f1`), lo: V(`${k}.cv.pooled_lo`), hi: V(`${k}.cv.pooled_hi`), color: series(i) })), { min: 0, max: 0.7 })),
    h('p', { class: 'note', html: `Mean outer-fold F1: FINAL_JRV ${num('jrv.cv.mean_f1')}, E1_CAL ${num('e1cal.cv.mean_f1')}, E1 ${num('e1.cv.mean_f1')}.` }),
    chartBox('Sealed reserve: abstract label-only F1 with 95% CI', prov('rec', 'v3/results/FINAL_JRV/final/summary.json', 'aggregate metrics only'), 140, (cv, H) =>
      forest(cv, H, sys3.map(([n, k, i]) => ({ label: n, v: V(`${k}.res.f1`), lo: V(`${k}.res.ci_lo`), hi: V(`${k}.res.ci_hi`), color: series(i) })), { min: 0, max: 0.7 })),
    chartBox('Paired ΔF1 (FINAL_JRV minus comparator)', prov('rec', 'v3/results/FINAL_JRV/final/summary.json'), 190, (cv, H) =>
      forest(cv, H, [{ label: 'CV: − E1_CAL', v: V('cv.d_e1cal.point'), lo: V('cv.d_e1cal.lo'), hi: V('cv.d_e1cal.hi'), color: series(2) },
        { label: 'Reserve: − E1_CAL', v: V('res.d_e1cal.point'), lo: V('res.d_e1cal.lo'), hi: V('res.d_e1cal.hi'), color: series(2) },
        { label: 'CV: − E1', v: V('cv.d_e1.point'), lo: V('cv.d_e1.lo'), hi: V('cv.d_e1.hi'), color: series(3) },
        { label: 'Reserve: − E1', v: V('res.d_e1.point'), lo: V('res.d_e1.lo'), hi: V('res.d_e1.hi'), color: series(3) }])),
    h('p', { html: '<strong>FINAL_JRV\'s cross-validation advantage over E1_CAL did not replicate on the reserve.</strong> The gain over E1 has CIs above zero, but E1_CAL gains as much, so it is credited to calibrated abstention.' }));
  const conds = [['single', 'single pass (5 docs)'], ['single_budget_matched', 'budget-matched single (12)'], ['agent', 'STANDARD agent'], ['without_reranking', 'without reranking'], ['classical', 'classical verifier']];
  box.append(chartBox('STANDARD stage: claim macro-F1 on 300 SciFact dev claims', prov('rec', 'artifacts/metrics/standard/results.json'), 220, (cv, H) =>
    barChart(cv, H, { cats: conds.map(c => c[1]), series: [{ name: 'claim macro-F1', color: series(5), values: conds.map(c => V(`agent.${c[0]}.claim_macro_f1`)) }], max: 0.6, fmt: v => (v * 100).toFixed(2) + '%', tick: v => (v * 100).toFixed(0) + '%', rotate: true })),
    chartBox('Agent paired differences (claim macro-F1)', prov('rec', 'artifacts/metrics/standard/results.json'), 140, (cv, H) =>
      forest(cv, H, [{ label: 'agent − budget-matched', v: V('agent.d.bm.point'), lo: V('agent.d.bm.lo'), hi: V('agent.d.bm.hi'), color: series(5) }, { label: 'agent − single pass', v: V('agent.d.single.point'), lo: V('agent.d.single.lo'), hi: V('agent.d.single.hi'), color: series(5) }])),
    h('p', { html: '<strong>No statistically significant improvement from the agent was shown</strong>: both paired intervals include zero.' }),
    h('div', { class: 'box oracle' }, h('h3', { text: 'Oracle diagnostic — not a trained-model result' }), h('p', { html: `Given the gold abstracts and rationale sentences, the STANDARD verifier reaches claim macro-F1 ${num('agent.oracle.claim_macro_f1')} (oracle − single pass ${num('agent.d.oracle.point')}, CI ${num('agent.d.oracle.lo')} to ${num('agent.d.oracle.hi')}). This measures headroom lost to retrieval and evidence selection; it is not achievable without gold evidence.` })));
  let which = 'scifact_cv_final_jrv', mode = 'count';
  const mw = h('div'), rM = () => { const c = D.demo.confusions[which]; mw.innerHTML = ''; mw.append(matrix(c.labels, c.matrix, mode), h('p', { class: 'note', text: 'Source: ' + c.src + ' — rows gold, columns predicted, over retrieved top-k pairs.' })); };
  const sel = h('select', { 'aria-label': 'Confusion matrix', onchange: e => { which = e.target.value; rM(); } }, h('option', { value: 'scifact_cv_final_jrv' }, 'SciFact CV pooled — FINAL_JRV'), h('option', { value: 'scifact_cv_e1_cal' }, 'SciFact CV pooled — E1_CAL'), h('option', { value: 'scifact_reserve_final_jrv' }, 'SciFact reserve (aggregate) — FINAL_JRV'));
  const tg = h('button', { type: 'button', class: 'chip-btn', 'aria-pressed': 'false', onclick: e => { mode = mode === 'count' ? 'pct' : 'count'; e.currentTarget.setAttribute('aria-pressed', String(mode === 'pct')); e.currentTarget.textContent = mode === 'pct' ? 'show counts' : 'show row %'; rM(); } }, 'show row %');
  rM();
  box.append(h('div', { class: 'ctl' }, h('label', null, 'confusion ', sel), tg), mw);
  return demoBox('Results board (SciFact and agent)', prov('rec', 'v3/results/FINAL_JRV/final/summary.json'), box,
    h('p', { class: 'note', html: 'PubMed results are on their own board in the PubMed results station. No number here is combined across tasks.' }));
};

// ------------------------------------------------------------------ voyage
const rail = $('#rail'), panelBody = $('#panel-body'), live = $('#live');
ST.forEach((s, i) => rail.append(h('li', null, h('button', { type: 'button', style: `--track-c:var(${TRACK[s.track]})`, 'aria-label': `Station ${i + 1}: ${s.title.replace(/<[^>]+>/g, '')}`, onclick: () => go(i) },
  h('span', { class: 'rail-tip', text: `${i + 1}. ${s.title.replace(/<[^>]+>/g, '')}` })))));
const threadCv = $('#thread'), sceneCv = $('#scene');
let threadPos = S.st, particlesT = 0;
function threadPts(w, hh) { const n = ST.length; return ST.map((_, i) => { const x = 40 + (w - 80) * i / (n - 1); const y = hh * 0.11 + Math.sin(i * 0.9) * hh * 0.035; return [x, y]; }); }
function drawThread() {
  const { ctx, w, h: hh } = setup(threadCv, threadCv.parentElement.clientHeight);
  const pts = threadPts(w, hh);
  ctx.lineWidth = 2; ctx.strokeStyle = cssv('--rule'); ctx.beginPath(); pts.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke();
  const p = threadPos, k = Math.floor(p), f = p - k;
  ctx.strokeStyle = cssv('--ink'); ctx.lineWidth = 2.5; ctx.beginPath();
  for (let i = 0; i <= Math.min(k, pts.length - 1); i++) i ? ctx.lineTo(...pts[i]) : ctx.moveTo(...pts[i]);
  if (k < pts.length - 1) ctx.lineTo(pts[k][0] + (pts[k + 1][0] - pts[k][0]) * f, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * f);
  ctx.stroke(); ctx.lineWidth = 1;
  pts.forEach(([x, y], i) => { const cur = i === S.st; ctx.fillStyle = cssv(TRACK[ST[i].track]); ctx.globalAlpha = cur ? 1 : i > S.st ? .35 : .8; ctx.beginPath(); ctx.arc(x, y, cur ? 8 : 4.5, 0, 7); ctx.fill(); ctx.globalAlpha = 1;
    if (cur) { ctx.strokeStyle = cssv('--paper'); ctx.lineWidth = 2; ctx.stroke(); ctx.lineWidth = 1; } });
}
redrawers.add(drawThread);

// scene drawings (ILLUSTRATION)
function card(ctx, x, y, w, hh, label, color, opts = {}) {
  ctx.fillStyle = cssv('--paper'); ctx.strokeStyle = cssv('--rule'); rr(ctx, x, y, w, hh, 10); ctx.fill(); ctx.stroke();
  ctx.fillStyle = color; rr(ctx, x, y, 6, hh, 3); ctx.fill();
  ctx.fillStyle = cssv('--ink'); ctx.font = FONT(opts.size || 14, 600, opts.mono ? 'mono' : 'sans'); ctx.textAlign = 'center';
  const lines = String(label).split('\n'); lines.forEach((l, i) => ctx.fillText(l, x + w / 2 + 3, y + hh / 2 + 5 - (lines.length - 1) * 9 + i * 18, Math.max(10, w - 16)));
}
function arrow(ctx, x1, y1, x2, y2, color, t) {
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  const a = Math.atan2(y2 - y1, x2 - x1); ctx.beginPath(); ctx.moveTo(x2, y2); ctx.lineTo(x2 - 9 * Math.cos(a - .4), y2 - 9 * Math.sin(a - .4)); ctx.lineTo(x2 - 9 * Math.cos(a + .4), y2 - 9 * Math.sin(a + .4)); ctx.fill(); ctx.lineWidth = 1;
  if (t !== undefined && !S.reduced) { const u = (t % 1); ctx.beginPath(); ctx.arc(x1 + (x2 - x1) * u, y1 + (y2 - y1) * u, 3.5, 0, 7); ctx.fill(); }
}
function paperLines(ctx, x, y, w, n, hl, color) { for (let i = 0; i < n; i++) { const yy = y + i * 13; if (hl && hl.includes(i)) { ctx.fillStyle = color || cssv('--highlight'); ctx.fillRect(x - 3, yy - 6, w + 6, 11); } ctx.fillStyle = cssv('--ink-3'); ctx.fillRect(x, yy - 1, w * (0.6 + 0.4 * ((i * 37) % 10) / 10), 2.5); } }
const SCENES = {
  thread(ctx, w, hh, t) { const labs = ['claim', 'data', 'models', 'verdict', 'evaluation']; labs.forEach((l, i) => { const x = w * (0.035 + i * 0.2), y = hh * .4; card(ctx, x, y, w * .15, 56, l, cssv(TRACK[['data', 'data', 'jrv', 'jrv', 'eval'][i]])); if (i) arrow(ctx, x - w * .05 + 4, y + 28, x - 4, y + 28, cssv('--ink-3'), t + i * .2); }); },
  datasets(ctx, w, hh) { for (let i = 0; i < 5; i++) { ctx.save(); ctx.translate(w * .1 + i * 6, hh * .2 + i * 6); card(ctx, 0, 0, w * .32, hh * .55, i === 4 ? 'PubMed 200k RCT\nsentence roles' : '', cssv('--c-pubmed')); ctx.restore(); }
    for (let i = 0; i < 3; i++) { ctx.save(); ctx.translate(w * .56 + i * 6, hh * .2 + i * 6); card(ctx, 0, 0, w * .32, hh * .55, i === 2 ? 'SciFact\nclaims + abstracts' : '', cssv('--c-jrv')); ctx.restore(); } },
  bars(ctx, w, hh) { const v = [.18, .14, .62, .72, .3]; v.forEach((x, i) => { ctx.fillStyle = cssv('--c-pubmed'); const bh = hh * .6 * x; rr(ctx, w * .15 + i * w * .14, hh * .8 - bh, w * .08, bh, 4); ctx.fill(); }); ctx.fillStyle = cssv('--ink-3'); ctx.font = FONT(13); ctx.textAlign = 'center'; ctx.fillText('schematic shape only — real counts are in the panel', w / 2, hh * .92); },
  seal(ctx, w, hh) { const cols = [cssv('--s1'), cssv('--s2'), cssv('--s3'), cssv('--s4'), cssv('--s5')]; for (let f = 0; f < 5; f++) { ctx.strokeStyle = cssv('--rule'); rr(ctx, w * (.05 + f * .15), hh * .15, w * .13, hh * .6, 10); ctx.stroke(); ctx.fillStyle = cssv('--ink-2'); ctx.font = FONT(13, 600); ctx.textAlign = 'center'; ctx.fillText('fold ' + f, w * (.115 + f * .15), hh * .12);
      for (let g = 0; g < 4; g++) { ctx.fillStyle = cols[(f + g) % 5]; ctx.globalAlpha = .8; for (let c = 0; c < 2 + (g + f) % 3; c++) { ctx.beginPath(); ctx.arc(w * (.08 + f * .15) + c * 10, hh * (.25 + g * .13), 4.5, 0, 7); ctx.fill(); } ctx.globalAlpha = 1; } }
    card(ctx, w * .81, hh * .3, w * .16, hh * .3, 'sealed\nreserve', cssv('--c-eval')); },
  tokens(ctx, w, hh) { const toks = ['[CLS]', 'claim', '[SEP]', 'title', '[SEP]', 's1', '[SEP]', 's2', '[SEP]', 's3', '[SEP]']; let x = w * .04; toks.forEach((tk, i) => { const tw = Math.max(36, tk.length * 9); ctx.fillStyle = tk.startsWith('[') ? cssv('--highlight-gold') : cssv('--paper'); ctx.strokeStyle = cssv('--rule'); rr(ctx, x, hh * .3, tw, 34, 6); ctx.fill(); ctx.stroke(); ctx.fillStyle = cssv('--ink'); ctx.font = FONT(12, 400, 'mono'); ctx.textAlign = 'center'; ctx.fillText(tk, x + tw / 2, hh * .3 + 21); if (tk === '[SEP]' && i > 4) arrow(ctx, x + tw / 2, hh * .3 + 38, x + tw / 2, hh * .62, cssv('--c-rationale')); x += tw + 5; });
    ctx.fillStyle = cssv('--ink-2'); ctx.font = FONT(13); ctx.textAlign = 'left'; ctx.fillText('each sentence [SEP] → one rationale score', w * .04, hh * .72); },
  tfidf(ctx, w, hh) { for (let r = 0; r < 3; r++) for (let c = 0; c < 12; c++) { const v = ((r * 7 + c * 3) % 5) / 4; if (v < .3) continue; ctx.fillStyle = cssv('--c-pubmed'); ctx.globalAlpha = v; ctx.fillRect(w * .1 + c * w * .065, hh * (.2 + r * .18), w * .05, hh * .12); ctx.globalAlpha = 1; } ctx.fillStyle = cssv('--ink-2'); ctx.font = FONT(13); ctx.textAlign = 'center'; ctx.fillText('sparse weights: most terms are zero', w / 2, hh * .85); },
  bilstm(ctx, w, hh, t) { for (let i = 0; i < 5; i++) { card(ctx, w * (.06 + i * .18), hh * .38, w * .13, 44, 'h' + (i + 1), cssv('--c-pubmed')); if (i) { arrow(ctx, w * (.06 + (i - 1) * .18) + w * .13, hh * .38 + 14, w * (.06 + i * .18), hh * .38 + 14, cssv('--c-pubmed'), t); arrow(ctx, w * (.06 + i * .18), hh * .38 + 32, w * (.06 + (i - 1) * .18) + w * .13, hh * .38 + 32, cssv('--c-rationale'), t + .5); } } },
  attention(ctx, w, hh) { const n = 7, xs = Array.from({ length: n }, (_, i) => w * (.08 + i * .14)); xs.forEach((x, i) => card(ctx, x - 24, hh * .66, 48, 34, 't' + (i + 1), cssv('--c-jrv'), { size: 13 })); ctx.strokeStyle = cssv('--c-jrv'); xs.forEach((x, i) => { if (i === 3) return; ctx.globalAlpha = .25 + .6 * Math.exp(-Math.abs(i - 3) / 2); ctx.lineWidth = 1 + 4 * Math.exp(-Math.abs(i - 3) / 2); ctx.beginPath(); ctx.moveTo(xs[3], hh * .64); ctx.quadraticCurveTo((xs[3] + x) / 2, hh * .2, x, hh * .64); ctx.stroke(); }); ctx.globalAlpha = 1; ctx.lineWidth = 1; },
  board(ctx, w, hh) { [.48, .43, .23].forEach((v, i) => { ctx.fillStyle = cssv('--s' + (i + 1)); ctx.globalAlpha = .9; rr(ctx, w * .1, hh * (.22 + i * .2), w * .75 * v / .5, hh * .12, 6); ctx.fill(); ctx.globalAlpha = 1; }); ctx.fillStyle = cssv('--ink-3'); ctx.font = FONT(13); ctx.textAlign = 'center'; ctx.fillText('schematic — exact values with intervals are in the panel', w / 2, hh * .9); },
  retrieval(ctx, w, hh, t) { card(ctx, w * .05, hh * .4, w * .16, 50, 'claim', cssv('--c-data')); for (let i = 0; i < 9; i++) { ctx.fillStyle = cssv('--paper'); ctx.strokeStyle = cssv('--rule'); rr(ctx, w * (.55 + (i % 3) * .13), hh * (.12 + Math.floor(i / 3) * .25), w * .1, hh * .2, 4); ctx.fill(); ctx.stroke(); paperLines(ctx, w * (.56 + (i % 3) * .13), hh * (.17 + Math.floor(i / 3) * .25), w * .08, 4); }
    arrow(ctx, w * .22, hh * .45, w * .54, hh * .22, cssv('--c-retrieval'), t); arrow(ctx, w * .22, hh * .5, w * .54, hh * .72, cssv('--c-jrv'), t + .5); ctx.fillStyle = cssv('--ink-2'); ctx.font = FONT(13); ctx.fillText('BM25: words', w * .3, hh * .25); ctx.fillText('dense: meaning', w * .3, hh * .75); },
  rrf(ctx, w, hh) { for (let i = 0; i < 6; i++) { card(ctx, w * .05, hh * (.08 + i * .14), w * .2, hh * .1, 'B' + (i + 1), cssv('--c-retrieval'), { size: 12 }); card(ctx, w * .75, hh * (.08 + i * .14), w * .2, hh * .1, 'D' + (i + 1), cssv('--c-jrv'), { size: 12 }); } for (let i = 0; i < 6; i++) card(ctx, w * .4, hh * (.08 + i * .14), w * .2, hh * .1, 'F' + (i + 1), cssv('--c-eval'), { size: 12 }); },
  negatives(ctx, w, hh) { for (let i = 0; i < 8; i++) { const gold = i === 1; ctx.fillStyle = cssv('--paper'); ctx.strokeStyle = gold ? cssv('--sup') : cssv('--rule'); ctx.lineWidth = gold ? 3 : 1; rr(ctx, w * (.06 + i * .115), hh * .3, w * .09, hh * .38, 5); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1; paperLines(ctx, w * (.07 + i * .115), hh * .37, w * .07, 6); ctx.fillStyle = gold ? cssv('--sup') : cssv('--nei'); ctx.font = FONT(12, 600); ctx.textAlign = 'center'; ctx.fillText(gold ? 'gold' : 'mined NEI?', w * (.105 + i * .115), hh * .78); } },
  jrv(ctx, w, hh, t) { card(ctx, w * .03, hh * .4, w * .16, 52, 'window', cssv('--c-data')); for (let l = 0; l < 12; l++) { ctx.fillStyle = cssv('--c-jrv'); ctx.globalAlpha = .15 + l * .06; rr(ctx, w * .25, hh * (.12 + l * .055), w * .3, hh * .045, 4); ctx.fill(); } ctx.globalAlpha = 1; ctx.fillStyle = cssv('--ink'); ctx.font = FONT(13, 600); ctx.textAlign = 'center'; ctx.fillText('SciBERT × 12 layers', w * .4, hh * .9);
    arrow(ctx, w * .2, hh * .45, w * .25, hh * .45, cssv('--ink-3'), t); card(ctx, w * .64, hh * .18, w * .3, 48, '[CLS] → label head', cssv('--c-jrv'), { size: 13 }); card(ctx, w * .64, hh * .58, w * .3, 48, '[SEP]ₛ → rationale head', cssv('--c-rationale'), { size: 13 }); arrow(ctx, w * .56, hh * .35, w * .63, hh * .25, cssv('--c-jrv'), t); arrow(ctx, w * .56, hh * .55, w * .63, hh * .65, cssv('--c-rationale'), t + .4); },
  curves(ctx, w, hh) { ctx.strokeStyle = cssv('--s1'); ctx.lineWidth = 2.5; ctx.beginPath(); for (let i = 0; i <= 40; i++) { const x = w * (.08 + i * .021), y = hh * (.2 + .55 * (1 - Math.exp(-i / 10))); i ? ctx.lineTo(x, hh - y) : ctx.moveTo(x, hh - y); } ctx.stroke(); ctx.lineWidth = 1; ctx.fillStyle = cssv('--ink-3'); ctx.font = FONT(13); ctx.textAlign = 'center'; ctx.fillText('schematic — real curves are in the panel', w / 2, hh * .95); },
  reliability(ctx, w, hh) { ctx.strokeStyle = cssv('--ink-3'); ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(w * .2, hh * .85); ctx.lineTo(w * .8, hh * .15); ctx.stroke(); ctx.setLineDash([]); for (let i = 0; i < 8; i++) { const c = (i + .5) / 8, a = Math.min(1, c * (0.9 + .2 * ((i * 3) % 4) / 4)); ctx.fillStyle = cssv('--c-calib'); ctx.globalAlpha = .8; ctx.fillRect(w * (.2 + i * .075), hh * .85 - hh * .7 * a, w * .06, hh * .7 * a); } ctx.globalAlpha = 1; ctx.fillStyle = cssv('--ink-2'); ctx.font = FONT(13); ctx.textAlign = 'center'; ctx.fillText('schematic reliability diagram', w / 2, hh * .95); },
  verdict(ctx, w, hh) { [['SUPPORT', '--sup', '✓'], ['CONTRADICT', '--con', '✕'], ['NEI', '--nei', '–']].forEach(([l, c, g], i) => { const x = w * (.08 + i * .3); ctx.fillStyle = cssv('--paper'); ctx.strokeStyle = cssv(c); ctx.lineWidth = 3; rr(ctx, x, hh * .25, w * .24, hh * .45, 14); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1; ctx.fillStyle = cssv(c); ctx.font = FONT(40, 700); ctx.textAlign = 'center'; ctx.fillText(g, x + w * .12, hh * .48); ctx.font = FONT(15, 700); ctx.fillText(l, x + w * .12, hh * .62); }); },
  agent(ctx, w, hh, t) { const cx = w * .5, cy = hh * .45; card(ctx, cx - w * .13, cy - 32, w * .26, 64, 'agent\ncontroller', cssv('--c-agent')); const tools = [['retrieve', -1, -1], ['rerank + verify', 1, -1], ['counter-evidence', -1, 1], ['follow-up', 1, 1]]; tools.forEach(([l, dx, dy]) => { const x = cx + dx * w * .3 - w * .1, y = cy + dy * hh * .3 - 20; card(ctx, x, y, w * .2, 40, l, cssv('--c-retrieval'), { size: 12 }); arrow(ctx, cx + dx * w * .12, cy + dy * 20, x + w * .1 - dx * w * .1, y + 20 - dy * 20, cssv('--ink-3'), t + (dx + dy) * .2); });
    ctx.fillStyle = cssv('--paper-2'); rr(ctx, w * .3, hh * .9, w * .4, 12, 6); ctx.fill(); ctx.fillStyle = cssv('--c-agent'); rr(ctx, w * .3, hh * .9, w * .4 * ((t * .25) % 1), 12, 6); ctx.fill(); ctx.fillStyle = cssv('--ink-2'); ctx.font = FONT(12); ctx.textAlign = 'center'; ctx.fillText('budget gauge (schematic)', w * .5, hh * .88); },
  ig(ctx, w, hh) { const words = ['aspirin', 'lowers', 'stroke', 'risk', 'in', 'older', 'adults']; let x = w * .06; words.forEach((wd, i) => { const v = [.9, .5, .8, .6, .05, .3, .2][i]; ctx.font = FONT(18, 400, 'mono'); const tw = ctx.measureText(wd).width + 12; ctx.fillStyle = cssv('--sup'); ctx.globalAlpha = v * .7; rr(ctx, x, hh * .4, tw, 34, 5); ctx.fill(); ctx.globalAlpha = 1; ctx.fillStyle = cssv('--ink'); ctx.textAlign = 'left'; ctx.fillText(wd, x + 6, hh * .4 + 23); x += tw + 6; }); ctx.fillStyle = cssv('--ink-3'); ctx.font = FONT(13); ctx.fillText('fictional sentence — saved attributions are in the panel', w * .06, hh * .75); },
  thread_end(ctx, w, hh) { card(ctx, w * .3, hh * .2, w * .4, hh * .55, 'findings\nlimitations\nreproducibility', cssv('--c-eval'), { size: 15 }); },
};
function drawScene() {
  if (S.mode !== 'voyage') return;
  const s = ST[S.st], { ctx, w, h: hh } = setup(sceneCv, sceneCv.clientHeight);
  try { (SCENES[s.scene] || SCENES.thread)(ctx, w, hh, particlesT); } catch (e) { ERRORS.push('scene ' + s.scene + ': ' + e.message); }
}
redrawers.add(drawScene);
let loopId = null;
function startLoop() { if (loopId || S.reduced) return; let last = performance.now(); const f = now => { loopId = requestAnimationFrame(f); if (document.hidden || S.mode === 'report') return; if (now - last < 33) return; particlesT += (now - last) / 1600; last = now; if (S.mode === 'voyage') drawScene(); else if (S.mode === 'explorer') drawMap(); }; loopId = requestAnimationFrame(f); }
function stopLoop() { if (loopId) cancelAnimationFrame(loopId); loopId = null; }
document.addEventListener('visibilitychange', () => { if (document.hidden) stopLoop(); else if (!S.reduced) startLoop(); });

function figureEl(id) {
  const f = D.figures[id]; if (!f) return null;
  return h('figure', { class: 'fig' }, h('img', { src: `data:${f.mime};base64,${f.data}`, alt: f.caption, loading: 'lazy' }),
    h('figcaption', null, prov('rec', f.src, 'original repository figure, embedded unchanged'), ' ', f.caption, h('span', { class: 'codeloc', text: ` ${f.src}` })));
}
function snippetEl(id) {
  const s = D.snippets[id]; if (!s) return null;
  return h('details', { class: 'code' }, h('summary', null, `Code: ${s.target} `, h('span', { class: 'codeloc', text: `${s.file}:${s.start}–${s.end}` })), h('pre', null, h('code', { text: s.code })));
}
const HUMAN = {
  'pub.scibert_context.accuracy': 'PubMed accuracy, SciBERT-Context', 'pub.scibert_context.macro_f1': 'PubMed macro-F1, SciBERT-Context', 'jrv.cv.mean_f1': 'SciFact CV mean outer F1, FINAL_JRV',
  'jrv.res.f1': 'SciFact reserve F1, FINAL_JRV', 'agent.agent.claim_macro_f1': 'STANDARD agent claim macro-F1', 'pub.data.final_sentences': 'PubMed test sentences', 'sf.data.corpus': 'SciFact corpus abstracts',
  'sf.data.pool': 'CV claim pool', 'sf.data.reserve': 'sealed reserve claims', 'pub.data.val_sentences': 'PubMed validation sentences', 'sf.data.official_dev': 'SciFact official dev claims',
  'sf.data.groups': 'claim groups', 'sf.data.folds': 'outer folds', 'model.vocab': 'WordPiece vocabulary', 'model.max_len': 'max tokens per window', 'win.covered': 'gold rationale sentences covered',
  'win.lost': 'gold rationale sentences lost', 'win.multi': 'abstracts needing >1 window', 'pub.tfidf.accuracy': 'TF-IDF accuracy', 'pub.tfidf.macro_f1': 'TF-IDF macro-F1', 'pub.tfidf.parameters': 'TF-IDF parameters',
  'pub.bilstm_context.macro_f1': 'BiLSTM-Context macro-F1', 'pub.bilstm_target.macro_f1': 'BiLSTM (target only) macro-F1', 'pub.bilstm_context.parameters': 'BiLSTM parameters', 'model.layers': 'Transformer layers',
  'model.hidden': 'hidden size', 'model.heads': 'attention heads', 'model.params_total': 'FINAL_JRV parameters', 'pub.scibert_context.n': 'PubMed test sentences', 'bm25.k1': 'BM25 k₁', 'bm25.b': 'BM25 b',
  'ret.std.bm25.r5': 'BM25 Recall@5', 'ret.std.dense.r5': 'dense Recall@5', 'rrf.k': 'RRF constant k', 'ret.std.hybrid.r5': 'hybrid Recall@5', 'ret.cv.r1': 'CV Recall@1', 'ret.cv.r3': 'CV Recall@3', 'ret.cv.r5': 'CV Recall@5',
  'cfg.neg_depth': 'negative mining depth', 'cfg.c1_neg': 'mined negatives per claim (C1)', 'cfg.smoothing': 'label smoothing (mined NEI)', 'model.params_enc': 'encoder parameters', 'dec.k': 'k abstracts', 'dec.tau_label': 'τ_label',
  'dec.tau_rat': 'τ_rat', 'dec.T': 'temperature T', 'cfg.c1_lambda': 'rationale weight λ', 'cfg.lr_enc': 'encoder learning rate', 'cfg.patience': 'patience (epochs)', 'fa.fixed_epochs': 'Plan A epochs',
  'e1cal.T_fold0': 'E1_CAL temperature (limit)', 'cv.nei_jrv': 'NEI detection, FINAL_JRV (CV)', 'cv.nei_e1cal': 'NEI detection, E1_CAL (CV)', 'agent.single_budget_matched.claim_macro_f1': 'budget-matched single pass',
  'agent.single.claim_macro_f1': 'single pass', 'agent.d.bm.point': 'agent − budget-matched Δ', 'ig.steps': 'IG integration steps', 'e1cal.res.f1': 'E1_CAL reserve F1', 'res.d_e1cal.point': 'reserve Δ vs E1_CAL',
  'iv.match': 'independent checks matched', 'p3.ok': 'phase-3 checks matched',
};
function renderStation() {
  const s = ST[S.st];
  panelBody.innerHTML = ''; panelBody.scrollTop = 0;
  panelBody.style.setProperty('--track-c', `var(${TRACK[s.track]})`);
  panelBody.append(
    h('div', { class: 'kicker' }, h('span', { class: 'track-dot', style: `--track-c:var(${TRACK[s.track]})` }), `Station ${S.st + 1} of ${ST.length} · ${TRACK_NAME[s.track]}`),
    h('h2', { class: 'st-title', html: s.title }),
    h('div', { class: 'narr', html: s.narrative }),
    s.keys && s.keys.length ? h('div', { class: 'keys-row' }, ...s.keys.map(k => h('div', { class: 'kchip' }, h('span', { class: 'kv', html: num(k) }), h('span', { class: 'kl', text: HUMAN[k] || k })))) : null);
  if (s.demo && DEMOS[s.demo]) { try { panelBody.append(DEMOS[s.demo]()); } catch (e) { ERRORS.push('demo ' + s.demo + ': ' + e.message); panelBody.append(h('p', { class: 'bad', text: 'demo failed: ' + e.message })); } }
  if (s.math) panelBody.append(h('div', { class: 'box' }, h('h3', { text: 'The mathematics' }), h('div', { html: s.math })));
  if (s.why) panelBody.append(h('div', { class: 'box why' }, h('h3', { text: 'Why we did it this way' }), h('p', { html: s.why })));
  (s.figures || []).forEach(f => { const el = figureEl(f); if (el) panelBody.append(el); });
  (s.snippets || []).forEach(sn => { const el = snippetEl(sn); if (el) panelBody.append(el); });
  panelBody.append(h('div', { class: 'panel-actions' },
    h('button', { type: 'button', class: 'ghost', onclick: () => { setMode('explorer'); focusNode(s.explorer); } }, 'Show in Explorer'),
    h('button', { type: 'button', class: 'ghost', onclick: () => { setMode('report'); const t = document.getElementById('r-' + s.id); if (t) t.scrollIntoView(); } }, 'Open in Report')));
  sceneCv.setAttribute('aria-label', s.alt || s.title);
  $('#scene-caption').innerHTML = '';
  $('#scene-caption').append(prov('ill', '', 'schematic scene for orientation; exact values are in the panel'), ' ', s.alt || '');
}
function go(i, opts = {}) {
  i = clamp(i, 0, ST.length - 1);
  const from = threadPos; S.st = i; store.set('station', i);
  $$('#rail button').forEach((b, k) => { b.setAttribute('aria-current', k === i ? 'step' : 'false'); b.classList.toggle('done', k < i); });
  renderStation(); drawScene();
  live.textContent = `Station ${i + 1} of ${ST.length}: ${ST[i].title.replace(/<[^>]+>/g, '')}`;
  animate(Math.min(1200, 300 + 120 * Math.abs(i - from)), t => { threadPos = from + (i - from) * t; drawThread(); });
  if (S.playing && !opts.fromPlay) schedule();
}
function dwell() { const s = ST[S.st]; const len = (s.narrative || '').replace(/<[^>]+>/g, '').length; return (5000 + len * 28) / S.speed; }
function schedule() { clearTimeout(S.timer); if (!S.playing) return; S.timer = setTimeout(() => { if (S.st >= ST.length - 1) { setPlaying(false); return; } go(S.st + 1, { fromPlay: true }); schedule(); }, dwell()); }
function setPlaying(p) { S.playing = p; $('#btn-play').setAttribute('aria-pressed', String(p)); $('#btn-play').textContent = p ? '❚❚' : '▶'; $('#btn-play').setAttribute('aria-label', p ? 'Pause the voyage' : 'Play the voyage automatically'); if (p) { if (S.mode !== 'voyage') setMode('voyage'); schedule(); } else clearTimeout(S.timer); }
$('#btn-prev').addEventListener('click', () => go(S.st - 1));
$('#btn-next').addEventListener('click', () => go(S.st + 1));
$('#btn-play').addEventListener('click', () => setPlaying(!S.playing));
$('#sel-speed').addEventListener('change', e => { S.speed = +e.target.value; if (S.playing) schedule(); });
let wheelLock = 0;
$('#stage').addEventListener('wheel', e => { if (S.mode !== 'voyage') return; e.preventDefault(); const now = Date.now(); if (now - wheelLock < 650 || Math.abs(e.deltaY) + Math.abs(e.deltaX) < 12) return; wheelLock = now; go(S.st + ((e.deltaY || e.deltaX) > 0 ? 1 : -1)); }, { passive: false });
let touch0 = null;
$('#stage').addEventListener('pointerdown', e => { if (cl(e.target, 'button')) return; touch0 = { x: e.clientX, y: e.clientY }; });
$('#stage').addEventListener('pointerup', e => { if (!touch0) return; const dx = e.clientX - touch0.x, dy = e.clientY - touch0.y; touch0 = null; if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy)) go(S.st + (dx < 0 ? 1 : -1)); });

// bottom sheet (small / medium / large)
$$('.sheet-handle').forEach(hd => {
  const sizes = ['22%', '46%', '82%']; let idx = 1, startY = null, startH = 0;
  const setH = v => { document.documentElement.style.setProperty('--sheet-h', v); redrawAll(); };
  hd.addEventListener('pointerdown', e => { startY = e.clientY; startH = hd.parentElement.getBoundingClientRect().height; hd.setPointerCapture(e.pointerId); });
  hd.addEventListener('pointermove', e => { if (startY === null) return; const vh = hd.parentElement.parentElement.getBoundingClientRect().height; const hgt = clamp(startH - (e.clientY - startY), vh * .18, vh * .9); document.documentElement.style.setProperty('--sheet-h', (100 * hgt / vh).toFixed(1) + '%'); });
  hd.addEventListener('pointerup', e => { if (startY === null) return; const moved = Math.abs(e.clientY - startY); startY = null; if (moved < 6) { idx = (idx + 1) % 3; setH(sizes[idx]); } else redrawAll(); });
  hd.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); idx = (idx + 1) % 3; setH(sizes[idx]); } if (e.key === 'ArrowUp') { idx = Math.min(2, idx + 1); setH(sizes[idx]); } if (e.key === 'ArrowDown') { idx = Math.max(0, idx - 1); setH(sizes[idx]); } });
});

// ------------------------------------------------------------------ explorer
const mapCv = $('#map'), insp = $('#inspector-body');
const EX = { s: 1, x: 0, y: 0, fit: 1, track: 'all', phase: 'all', sel: null, focusIdx: -1, walk: -1 };
const W = { w: 2300, h: 1300 };
function visibleNodes() { return NODES.filter(n => n.level === 1 || (n.level === 2 && EX.s > EX.fit * 1.45) || (n.level === 3 && EX.s > EX.fit * 2.6)); }
function dimmed(n) { return (EX.track !== 'all' && n.track !== EX.track) || (EX.phase !== 'all' && !n.phases.includes(EX.phase)); }
function zoomLevelName() { return EX.s > EX.fit * 2.6 ? 'function' : EX.s > EX.fit * 1.45 ? 'component' : EX.sel ? 'stage' : 'project'; }
function fitMap() {
  const r = mapCv.getBoundingClientRect(), L1 = NODES.filter(n => n.level === 1);
  const x0 = Math.min(40, ...L1.map(n => n.x)) - 20, y0 = Math.min(0, ...L1.map(n => n.y)) - 10;
  const x1 = Math.max(...L1.map(n => n.x + n.w)) + 30, y1 = Math.max(...L1.map(n => n.y + n.h)) + 30;
  const s = Math.min(r.width / (x1 - x0), r.height / (y1 - y0)); EX.fit = s; EX.s = s;
  EX.x = (r.width - (x1 - x0) * s) / 2 - x0 * s; EX.y = (r.height - (y1 - y0) * s) / 2 - y0 * s; drawMap();
}
function toScreen(x, y) { return [x * EX.s + EX.x, y * EX.s + EX.y]; }
function edgePts(a, b) { const A = NODE[a], B = NODE[b]; const x1 = A.x + A.w, y1 = A.y + A.h / 2, x2 = B.x, y2 = B.y + B.h / 2; if (x2 < x1) return [A.x + A.w / 2, A.y + (B.y > A.y ? A.h : 0), B.x + B.w / 2, B.y + (B.y > A.y ? 0 : B.h)]; return [x1, y1, x2, y2]; }
function bez(p, t) { const [x1, y1, x2, y2] = p, cx = (x1 + x2) / 2; const u = 1 - t; const x = u * u * u * x1 + 3 * u * u * t * cx + 3 * u * t * t * cx + t * t * t * x2; const y = u * u * u * y1 + 3 * u * u * t * y1 + 3 * u * t * t * y2 + t * t * t * y2; return [x, y]; }
function drawMap() {
  if (S.mode !== 'explorer') return;
  const { ctx, w, h: hh } = setup(mapCv, mapCv.parentElement.clientHeight);
  ctx.fillStyle = cssv('--bg'); ctx.fillRect(0, 0, w, hh);
  ctx.save(); ctx.translate(EX.x, EX.y); ctx.scale(EX.s, EX.s);
  ctx.fillStyle = cssv('--rule-2'); for (let x = 0; x < W.w; x += 60) for (let y = 0; y < W.h; y += 60) ctx.fillRect(x, y, 2, 2);
  [['PubMed track — sentence roles (separate task)', 20, 'pubmed'], ['SciFact track — claim verification (FINAL_JRV)', 440, 'jrv'], ['STANDARD agent loop (earlier stage, STANDARD models)', 930, 'agent']].forEach(([t, y, c]) => { ctx.fillStyle = cssv(TRACK[c]); ctx.font = FONT(Math.max(20, 14 / EX.s), 600, 'serif'); ctx.textAlign = 'left'; ctx.fillText(t, 60, y + 20); });
  const vis = visibleNodes(), visSet = new Set(vis.map(n => n.id));
  for (const e of D.edges) {
    if (!visSet.has(e.from) || !visSet.has(e.to)) continue;
    const p = edgePts(e.from, e.to), dim = dimmed(NODE[e.from]) || dimmed(NODE[e.to]);
    ctx.globalAlpha = dim ? .15 : .8; ctx.strokeStyle = cssv('--ink-3'); ctx.lineWidth = 1.6 / Math.sqrt(EX.s / EX.fit);
    ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.bezierCurveTo((p[0] + p[2]) / 2, p[1], (p[0] + p[2]) / 2, p[3], p[2], p[3]); ctx.stroke();
    const [ax, ay] = bez(p, .97), a = Math.atan2(p[3] - ay, p[2] - ax); ctx.fillStyle = cssv('--ink-3'); ctx.beginPath(); ctx.moveTo(p[2], p[3]); ctx.lineTo(p[2] - 10 * Math.cos(a - .4), p[3] - 10 * Math.sin(a - .4)); ctx.lineTo(p[2] - 10 * Math.cos(a + .4), p[3] - 10 * Math.sin(a + .4)); ctx.fill();
    if (!S.reduced && !dim) { ctx.fillStyle = cssv(TRACK[NODE[e.from].stage] || '--c-jrv'); for (let k = 0; k < 2; k++) { const [px, py] = bez(p, (particlesT * .6 + k / 2 + e.from.length * .07) % 1); ctx.beginPath(); ctx.arc(px, py, 4, 0, 7); ctx.fill(); } }
    if (EX.s > EX.fit * 1.25 && !dim) { const [mx, my] = bez(p, .5); ctx.font = FONT(11, 400, 'mono'); const tw = ctx.measureText(e.label).width; ctx.fillStyle = cssv('--bg'); ctx.globalAlpha = .9; ctx.fillRect(mx - tw / 2 - 3, my - 9, tw + 6, 14); ctx.globalAlpha = 1; ctx.fillStyle = cssv('--ink-2'); ctx.textAlign = 'center'; ctx.fillText(e.label, mx, my + 2); }
    ctx.globalAlpha = 1;
  }
  vis.forEach((n, i) => {
    const dim = dimmed(n); ctx.globalAlpha = dim ? .25 : 1;
    ctx.fillStyle = n.level === 1 ? cssv('--paper') : n.level === 2 ? cssv('--paper-2') : cssv('--bg');
    ctx.strokeStyle = EX.sel === n.id ? cssv('--focus') : cssv('--rule'); ctx.lineWidth = EX.sel === n.id ? 3 : 1.2;
    rr(ctx, n.x, n.y, n.w, n.h, 10); ctx.fill(); ctx.stroke(); ctx.lineWidth = 1;
    ctx.fillStyle = cssv(TRACK[n.stage] || '--c-jrv'); rr(ctx, n.x, n.y, 7, n.h, 3); ctx.fill();
    if (EX.focusIdx >= 0 && vis[EX.focusIdx] === n) { ctx.strokeStyle = cssv('--focus'); ctx.setLineDash([6, 4]); ctx.lineWidth = 2.5; rr(ctx, n.x - 6, n.y - 6, n.w + 12, n.h + 12, 14); ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1; }
    const fs = Math.max(n.level === 1 ? 16 : n.level === 2 ? 13 : 11, 12.5 / EX.s); ctx.font = FONT(fs, 600); ctx.fillStyle = cssv('--ink'); ctx.textAlign = 'left';
    const showInside = !(n.id === 'jrv_model' && EX.s > EX.fit * 1.45);
    if (showInside) {
      const ioShown = n.level === 1 && n.h >= 60 && EX.s > EX.fit * 1.6;
      const lines = wrapText(ctx, n.label, n.w - 22, ioShown ? 1 : n.level === 1 && n.h < 100 ? Math.max(1, Math.floor((n.h - 6) / (fs * 1.15))) : 2);
      const lh = fs * 1.15, top = ioShown ? n.y + fs + 8 : n.level === 1 && n.h < 100 ? n.y + n.h / 2 - (lines.length * lh) / 2 + fs * .85 : n.y + fs + 6;
      lines.forEach((l, k) => ctx.fillText(l, n.x + 14, top + k * lh));
    } else ctx.fillText(n.label, n.x + 14, n.y - 8);
    if (n.level === 1 && n.h >= 60 && EX.s > EX.fit * 1.6 && showInside) { ctx.font = FONT(11, 400, 'mono'); ctx.fillStyle = cssv('--ink-3'); ctx.fillText((n.io[n.io.length - 1] || '').slice(0, 44), n.x + 14, n.y + n.h - 12, n.w - 20); }
    ctx.globalAlpha = 1;
  });
  ctx.restore();
  $('#zoom-level').textContent = `zoom ${(EX.s / EX.fit).toFixed(1)}× · level: ${zoomLevelName()}`;
}
redrawers.add(() => { if (S.mode === 'explorer') drawMap(); });
function wrapText(ctx, text, maxW, maxLines) {
  const words = String(text).split(' '), lines = []; let cur = '';
  for (const w of words) { const t = cur ? cur + ' ' + w : w; if (ctx.measureText(t).width <= maxW || !cur) cur = t; else { lines.push(cur); cur = w; } }
  if (cur) lines.push(cur);
  if (lines.length > maxLines) { const keep = lines.slice(0, maxLines); let last = keep[maxLines - 1] + ' ' + lines.slice(maxLines).join(' '); while (last.length > 1 && ctx.measureText(last + '…').width > maxW) last = last.slice(0, -1); keep[maxLines - 1] = last.trimEnd() + '…'; return keep; }
  return lines;
}
function zoomAt(f, cx, cy) { const r = mapCv.getBoundingClientRect(); cx = cx ?? r.width / 2; cy = cy ?? r.height / 2; const ns = clamp(EX.s * f, EX.fit * .5, EX.fit * 6); const k = ns / EX.s; EX.x = cx - (cx - EX.x) * k; EX.y = cy - (cy - EX.y) * k; EX.s = ns; drawMap(); }
function focusNode(id, zoom = 2.2) {
  const n = NODE[id]; if (!n) return;
  if (n.level === 0) { fitMap(); inspect(null, n); return; }
  const r = mapCv.getBoundingClientRect(); if (!r.width) return;
  const target = clamp(EX.fit * (n.level === 3 ? 3.4 : n.level === 2 ? 2.0 : zoom), EX.fit * .5, EX.fit * 6);
  const sx = EX.s, sx0 = EX.x, sy0 = EX.y, tx = r.width / 2 - (n.x + n.w / 2) * target, ty = r.height / 2 - (n.y + n.h / 2) * target;
  animate(500, t => { EX.s = sx + (target - sx) * t; EX.x = sx0 + (tx - sx0) * t; EX.y = sy0 + (ty - sy0) * t; drawMap(); });
  inspect(n);
}
function hitNode(x, y) { const wx = (x - EX.x) / EX.s, wy = (y - EX.y) / EX.s; const vis = visibleNodes().slice().sort((a, b) => b.level - a.level); return vis.find(n => wx >= n.x && wx <= n.x + n.w && wy >= n.y && wy <= n.y + n.h); }
function inspect(n, meta) {
  EX.sel = n ? n.id : null; insp.innerHTML = '';
  const node = n || meta;
  if (!node) { insp.append(h('h2', { class: 'st-title', text: 'Architecture Explorer' }), h('p', { text: 'Click or Tab to a component to inspect it. Zoom in to reveal components (encoder layers, heads) and functions.' })); drawMap(); return; }
  const st = ST.find(s => s.id === node.station);
  insp.append(h('div', { class: 'kicker' }, h('span', { class: 'track-dot', style: `--track-c:var(${TRACK[node.stage] || '--c-jrv'})` }), `${node.track} · level ${['project', 'stage', 'component', 'function'][node.level]} · phases: ${(node.phases || []).join(', ') || '—'}`),
    h('h2', { class: 'st-title', text: node.label }), h('p', { html: node.role }));
  if (node.io && node.io.length) insp.append(h('div', { class: 'box' }, h('h3', { text: 'Inputs and outputs (real shapes)' }), h('ul', { class: 'io' }, ...node.io.map(x => h('li', { text: x })))));
  if (node.metrics && node.metrics.length) insp.append(h('div', { class: 'box' }, h('h3', null, 'Configuration and recorded results ', prov('rec')), h('ul', null, ...node.metrics.map(k => h('li', { html: `${esc(HUMAN[k] || k)}: ${num(k)}` })))));
  if (st && st.math) insp.append(h('div', { class: 'box' }, h('h3', { text: 'Mathematics' }), h('div', { html: st.math })));
  if (node.snippet) { const sn = snippetEl(node.snippet); if (sn) { sn.open = true; insp.append(sn); } }
  if (st && st.why) insp.append(h('div', { class: 'box why' }, h('h3', { text: 'Design decision' }), h('p', { html: st.why })));
  const kids = NODES.filter(c => c.parent === node.id);
  if (kids.length) insp.append(h('p', { class: 'note', text: 'Zoom in to see: ' + kids.map(c => c.label).join(', ') }));
  if (st) insp.append(h('div', { class: 'panel-actions' }, h('button', { type: 'button', class: 'ghost', onclick: () => { setMode('voyage'); go(ST.indexOf(st)); } }, `Open station ${ST.indexOf(st) + 1}: ${st.title.replace(/<[^>]+>/g, '')}`)));
  drawMap();
}
let drag = null; const pts = new Map();
mapCv.addEventListener('pointerdown', e => { mapCv.setPointerCapture(e.pointerId); pts.set(e.pointerId, { x: e.clientX, y: e.clientY }); drag = { x: e.clientX, y: e.clientY, ox: EX.x, oy: EX.y, moved: false, d0: null, s0: EX.s }; if (pts.size === 2) { const [a, b] = Array.from(pts.values()); drag.d0 = Math.hypot(a.x - b.x, a.y - b.y); drag.mx = (a.x + b.x) / 2; drag.my = (a.y + b.y) / 2; } mapCv.parentElement.classList.add('dragging'); });
mapCv.addEventListener('pointermove', e => { if (!drag) { const r = mapCv.getBoundingClientRect(), n = hitNode(e.clientX - r.left, e.clientY - r.top); if (n) showTip(`<strong>${esc(n.label)}</strong><br>${n.role}`, e.clientX, e.clientY); else hideTip(); mapCv.style.cursor = n ? 'pointer' : ''; return; } pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pts.size === 2 && drag.d0) { const [a, b] = Array.from(pts.values()); const d = Math.hypot(a.x - b.x, a.y - b.y), r = mapCv.getBoundingClientRect(); const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2; zoomAt((drag.s0 * d / drag.d0) / EX.s, mx - r.left, my - r.top); EX.x += mx - drag.mx; EX.y += my - drag.my; drag.mx = mx; drag.my = my; drag.moved = true; drawMap(); return; }
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true; EX.x = drag.ox + dx; EX.y = drag.oy + dy; drawMap(); });
const endDrag = e => { pts.delete(e.pointerId); if (!drag) return; mapCv.parentElement.classList.remove('dragging'); if (!drag.moved) { const r = mapCv.getBoundingClientRect(); const n = hitNode(e.clientX - r.left, e.clientY - r.top); if (n) focusNode(n.id, EX.s / EX.fit > 2 ? EX.s / EX.fit : 2.2); } if (!pts.size) drag = null; };
mapCv.addEventListener('pointerup', endDrag); mapCv.addEventListener('pointerleave', hideTip); mapCv.addEventListener('pointercancel', endDrag);
mapCv.addEventListener('wheel', e => { e.preventDefault(); const r = mapCv.getBoundingClientRect(); zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top); }, { passive: false });
mapCv.addEventListener('keydown', e => {
  const vis = visibleNodes();
  if (e.key === '+' || e.key === '=') zoomAt(1.25); else if (e.key === '-' || e.key === '_') zoomAt(0.8); else if (e.key === '0') fitMap();
  else if (e.key.startsWith('Arrow')) { const d = 60; if (e.key === 'ArrowLeft') EX.x += d; if (e.key === 'ArrowRight') EX.x -= d; if (e.key === 'ArrowUp') EX.y += d; if (e.key === 'ArrowDown') EX.y -= d; drawMap(); }
  else if (e.key === 'Tab') { if (!vis.length) return; e.preventDefault(); EX.focusIdx = (EX.focusIdx + (e.shiftKey ? vis.length - 1 : 1)) % vis.length; const n = vis[EX.focusIdx]; $('#zoom-level').textContent = 'focused: ' + n.label; drawMap(); return; }
  else if (e.key === 'Enter') { const n = vis[EX.focusIdx]; if (n) focusNode(n.id); }
  else if (e.key === 'Escape') { const cur = NODE[EX.sel]; if (cur && cur.parent && NODE[cur.parent].level >= 1) focusNode(cur.parent); else { inspect(null); fitMap(); } }
  else return; e.preventDefault();
});
$$('[data-track]').forEach(b => b.addEventListener('click', () => { EX.track = b.dataset.track; $$('[data-track]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); drawMap(); }));
$$('[data-phase]').forEach(b => b.addEventListener('click', () => { EX.phase = b.dataset.phase; $$('[data-phase]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); drawMap(); }));
$('#z-in').addEventListener('click', () => zoomAt(1.3)); $('#z-out').addEventListener('click', () => zoomAt(1 / 1.3)); $('#z-fit').addEventListener('click', fitMap);
const mapList = $('#map-list');
NODES.forEach(n => mapList.append(h('li', null, h('button', { type: 'button', onclick: () => focusNode(n.id) }, `${n.label}: ${n.role.replace(/<[^>]+>/g, '')}`))));

// walkthrough: follow one claim (saved fold-0 journey)
function walkSteps() {
  const j = D.demo.journeys[0], it = j.items[0];
  const wins = it.windows.map(w => ({ offset: w.offset, logits: w.logits, rat: w.rat })), dec = aggregateFull(wins, j.T, j.tau_label, j.tau_rat);
  const g = Object.keys(j.gold_docs);
  return [
    ['claim', `Claim ${j.claim_id} (held out in fold 0): “${esc(j.claim)}”.`],
    ['ret_bm25', 'BM25 ranks the corpus by word overlap with the claim.'],
    ['ret_dense', 'MiniLM embeds the claim and ranks abstracts by cosine similarity.'],
    ['ret_rrf', `RRF fuses both lists. Gold abstract ${g.join(', ')} sits at fused rank ${g.map(d => j.pool_top20.indexOf(+d) + 1 || '>20').join(', ')}; the fold keeps the top k = ${j.k}.`],
    ['windows', `Abstract ${it.doc_id} is cut into ${wins.length} whole-sentence window(s) of ≤ ${V('model.max_len')} tokens.`],
    ['enc', 'Each window passes through 12 SciBERT layers (hidden size 768).'],
    ['head_label', `The [CLS] head gives logits; after T = ${j.T.toFixed(3)}: SUPPORT ${wins[0]._p ? wins[0]._p[1].toFixed(3) : ''}, CONTRADICT ${wins[0]._p ? wins[0]._p[2].toFixed(3) : ''}, NEI ${wins[0]._p ? wins[0]._p[0].toFixed(3) : ''}.`],
    ['head_rat', `The [SEP] head scores every sentence; the maximum is ${wins[0]._mr.toFixed(3)} (τ_rat = ${j.tau_rat}).`],
    ['calib', `Gates: τ_label = ${j.tau_label}, τ_rat = ${j.tau_rat}. Window 1: ${esc(wins[0]._why)}.`],
    ['agg', `aggregate_abstract → ${lbl(dec.label)} with rationale sentences [${dec.sentences.join(', ')}].`],
    ['out', `Saved prediction: ${lbl((it.pred || { label: 'NEI' }).label)} — gold ${it.gold ? lbl(it.gold.label) : lbl('NEI')}.`],
    ['eval', 'The fold\'s predictions are scored with the official SciFact abstract-level rules.'],
  ];
}
function walk(i) {
  const steps = walkSteps(); EX.walk = clamp(i, 0, steps.length - 1);
  const [id, text] = steps[EX.walk]; $('#walk').hidden = false; $('#walk-text').innerHTML = text; $('#walk-count').textContent = `${EX.walk + 1} / ${steps.length}`;
  focusNode(id, 2.2);
}
$('#btn-walk').addEventListener('click', () => walk(0));
$('#walk-next').addEventListener('click', () => walk(EX.walk + 1)); $('#walk-back').addEventListener('click', () => walk(EX.walk - 1));
$('#walk-close').addEventListener('click', () => { $('#walk').hidden = true; EX.walk = -1; });

// ------------------------------------------------------------------ report
let reportBuilt = false;
function stillScene(s) {
  const cv = document.createElement('canvas'); cv.style.width = '760px'; cv.style.height = '260px'; document.body.append(cv);
  const prevR = S.reduced; S.reduced = true; const { ctx, w, h: hh } = setup(cv, 260); try { (SCENES[s.scene] || SCENES.thread)(ctx, w, hh, 0); } catch (e) { ERRORS.push('still ' + e.message); } S.reduced = prevR;
  const url = cv.toDataURL('image/png'); cv.remove(); return url;
}
function buildReport() {
  const R = $('#mode-report'); R.innerHTML = ''; let fig = 0;
  R.append(h('h1', { text: 'PaperSentry — Interactive Evidence Voyage (report view)', style: 'font-size:30px' }),
    h('p', { class: 'note', text: `${D.meta.student} · ${D.meta.registration} · ${D.meta.course} · results bundle run_id ${D.meta.run_id} · built ${D.meta.built_utc}` }),
    h('p', { html: 'Every number carries a provenance badge: <span class="badge rec">R</span> recorded from an artifact (hover for the file). Figures marked ILLUSTRATION are schematics. Print this view to PDF from the browser.' }));
  const toc = h('nav', { class: 'toc', 'aria-label': 'Contents' }, h('h2', { text: 'Contents' }), h('ol', null, ...ST.map(s => h('li', null, h('a', { href: '#r-' + s.id, html: s.title }))), h('li', null, h('a', { href: '#r-limitations' }, 'Limitations')), h('li', null, h('a', { href: '#r-references' }, 'References and provenance'))));
  R.append(toc);
  ST.forEach((s, i) => {
    const sec = h('section', { id: 'r-' + s.id }, h('h2', { html: `${i + 1}. ${s.title}` }), h('div', { html: s.narrative }));
    fig++; sec.append(h('figure', { class: 'fig' }, h('img', { src: stillScene(s), alt: s.alt || '' }), h('figcaption', null, prov('ill'), ` Figure ${fig}. ${s.alt || ''}`)));
    if (s.math) sec.append(h('div', { class: 'box' }, h('h3', { text: 'Mathematics' }), h('div', { html: s.math })));
    if (s.why) sec.append(h('div', { class: 'box why' }, h('h3', { text: 'Why we did it this way' }), h('p', { html: s.why })));
    (s.figures || []).forEach(f => { const el = figureEl(f); if (el) { fig++; el.querySelector('figcaption').prepend(`Figure ${fig}. `); sec.append(el); } });
    R.append(sec);
  });
  R.append(h('section', { id: 'r-limitations' }, h('h2', { text: 'Limitations' }), h('ul', null,
    h('li', { text: 'One training seed for every model; seed variance is unknown.' }),
    h('li', { html: `PubMed models trained on ${num('pub.data.train_selected')} of ${num('pub.data.train_abstracts')} training abstracts.` }),
    h('li', { html: `The sealed reserve has ${num('res.claims')} claims; its F1 interval is wide (${num('jrv.res.ci_lo')} to ${num('jrv.res.ci_hi')}).` }),
    h('li', { text: 'FINAL_JRV\'s cross-validation advantage over E1_CAL did not replicate on the reserve.' }),
    h('li', { text: 'Mined negatives are unjudged; a few may be real evidence (label noise).' }),
    h('li', { text: 'E1_CAL\'s temperature hit the upper limit of its search range in every fold.' }),
    h('li', { text: 'The official SciFact scorer was not available offline; the metrics were re-implemented twice and cross-checked.' }),
    h('li', { text: 'Integrated Gradients did not converge on the saved examples with 24 steps.' }),
    h('li', { text: 'The agent was evaluated only with STANDARD models; no significant improvement over the budget-matched single pass was shown.' }),
    h('li', { text: 'No demonstration video is part of this file.' }),
    h('li', { text: 'The PubMed models were trained on a 2,500-abstract subset (1.3% of the 190,654 training abstracts) and evaluated on the full test split.' }))));
  const srcList = h('ul', { class: 'io' }, ...Object.values(D.sources).map(s => h('li', { text: `${s.path} — SHA-256 ${s.sha256}` + (s.in_git ? '' : ' (local, not in git)') })));
  R.append(h('section', { id: 'r-references' }, h('h2', { text: 'References and provenance' }), h('ul', null,
    h('li', { text: 'Wadden, D. et al. (2020). Fact or Fiction: Verifying Scientific Claims. EMNLP. (SciFact: claims CC BY 4.0 and corpus abstracts ODC-By 1.0 per the upstream LICENSE.md since 2023; CC BY-NC 2.0 in the original release and on the Hugging Face card)' }),
    h('li', { text: 'Lo, K., Wang, L. L., Neumann, M., Kinney, R. and Weld, D. S. (2020). S2ORC: The Semantic Scholar Open Research Corpus. ACL. (Source of the SciFact abstracts; ODC-By 1.0.)' }),
    h('li', { text: 'Dernoncourt, F. and Lee, J. Y. (2017). PubMed 200k RCT: a Dataset for Sequential Sentence Classification in Medical Abstracts. IJCNLP.' }),
    h('li', { text: 'Beltagy, I., Lo, K. and Cohan, A. (2019). SciBERT: A Pretrained Language Model for Scientific Text. EMNLP.' }),
    h('li', { text: 'Vaswani, A. et al. (2017). Attention Is All You Need. NeurIPS.' }),
    h('li', { text: 'Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.' }),
    h('li', { text: 'Cormack, G., Clarke, C. and Buettcher, S. (2009). Reciprocal Rank Fusion. SIGIR.' }),
    h('li', { text: 'Guo, C. et al. (2017). On Calibration of Modern Neural Networks. ICML.' }),
    h('li', { text: 'Sundararajan, M., Taly, A. and Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.' }),
    h('li', { text: 'Reimers, N. and Gurevych, I. (2019). Sentence-BERT. EMNLP (MiniLM sentence encoder family).' })),
    h('h3', { text: 'Artifact sources read by the builder' }), srcList));
  reportBuilt = true;
}

// ------------------------------------------------------------------ modes, keys, init
const MODES = ['voyage', 'explorer', 'report'];
function setMode(m) {
  if (!MODES.includes(m)) m = 'voyage';
  S.mode = m; $$('.mode-btn').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === m)));
  MODES.forEach(x => { $('#mode-' + x).hidden = x !== m; });
  if (m !== 'voyage' && S.playing) setPlaying(false);
  if (m === 'explorer') { measureChrome(); requestAnimationFrame(() => { if (EX.s === 1 || !EX.fitDone) { fitMap(); EX.fitDone = true; } drawMap(); }); if (!EX.sel) inspect(null); }
  if (m === 'voyage') requestAnimationFrame(() => { drawThread(); drawScene(); });
  if (m === 'report' && !reportBuilt) buildReport();
  store.set('mode', m);
}
$$('.mode-btn').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
$('#btn-theme').addEventListener('click', () => { S.theme = S.theme === 'dark' ? 'light' : 'dark'; store.set('theme', S.theme); applyTheme(); });
$('#btn-motion').addEventListener('click', () => { S.reduced = !S.reduced; store.set('reduced', S.reduced); applyMotion(); });
$('#btn-help').addEventListener('click', () => { const d = $('#help'); if (d.showModal) d.showModal(); else d.setAttribute('open', ''); });
document.addEventListener('keydown', e => {
  if (cl(e.target, 'input, select, textarea') || e.altKey || e.ctrlKey || e.metaKey) return;
  if (S.mode === 'explorer' && document.activeElement === mapCv) return;
  const k = e.key;
  if (S.mode === 'voyage' && (k === 'ArrowRight' || k === 'PageDown')) { go(S.st + 1); e.preventDefault(); }
  else if (S.mode === 'voyage' && (k === 'ArrowLeft' || k === 'PageUp')) { go(S.st - 1); e.preventDefault(); }
  else if (S.mode === 'voyage' && k === 'Home') { go(0); e.preventDefault(); }
  else if (S.mode === 'voyage' && k === 'End') { go(ST.length - 1); e.preventDefault(); }
  else if (k === ' ' && S.mode === 'voyage' && !cl(e.target, 'button, summary')) { setPlaying(!S.playing); e.preventDefault(); }
  else if (['1', '2', '3'].includes(k)) setMode(MODES[+k - 1]);
  else if (k === 't' || k === 'T') $('#btn-theme').click();
  else if (k === 'm' || k === 'M') $('#btn-motion').click();
  else if (k === '?') $('#btn-help').click();
});
function measureChrome() { const r = document.documentElement.style; r.setProperty('--top-h', $('.topbar').offsetHeight + 'px'); r.setProperty('--foot-h', $('.foot').offsetHeight + 'px'); const b = $('.explorer-bar'); if (b && b.offsetHeight) r.setProperty('--bar-h', b.offsetHeight + 'px'); }
let rz = null; window.addEventListener('resize', () => { measureChrome(); clearTimeout(rz); rz = setTimeout(() => { measureChrome(); if (S.mode === 'explorer') fitMap(); redrawAll(); }, 120); });

$('#brand-meta').textContent = `${D.meta.student} · ${D.meta.registration} · ${D.meta.course} · run_id ${D.meta.run_id}`;
const params = new URLSearchParams(location.hash.replace(/^#/, '').replace(/^selftest&?/, ''));
if (params.get('theme')) S.theme = params.get('theme');
if (params.get('motion') === 'reduced') S.reduced = true;
if (params.get('st')) S.st = clamp(+params.get('st') - 1, 0, ST.length - 1);
measureChrome(); applyTheme(); applyMotion();
threadPos = S.st; go(S.st);
setMode(params.get('mode') || 'voyage');
if (params.get('mode') === 'explorer') setTimeout(() => {
  if (params.get('zoom') === 'deep') { focusNode(params.get('node') || 'fn_attn'); }
  else if (params.get('node')) focusNode(params.get('node'));
  if (params.get('walk')) walk(+params.get('walk') - 1);
}, 60);
if (params.get('sheet')) document.documentElement.style.setProperty('--sheet-h', params.get('sheet'));
if (params.get('scroll')) setTimeout(() => { const el = document.getElementById(params.get('scroll')); if (el) el.scrollIntoView(); const p = $('#panel-body'); if (params.get('panel')) p.scrollTop = +params.get('panel'); }, 120);
if (params.get('panel') && !params.get('scroll')) setTimeout(() => { $('#panel-body').scrollTop = +params.get('panel'); }, 120);

// ------------------------------------------------------------------ self-test (#selftest)
async function selftest() {
  S.selftest = true;
  const checks = [], ck = (name, ok, detail) => checks.push({ name, ok: !!ok, detail: detail === undefined ? null : detail });
  const t0 = performance.now();
  try {
    ck('data: 20 stations', ST.length === 20, ST.length);
    ck('navigation: exactly Voyage, Explorer, Report', $$('.mode-btn').map(b => b.dataset.mode).join() === 'voyage,explorer,report' && !document.getElementById('mode-discussion') && !('qa' in D), $$('.mode-btn').map(b => b.dataset.mode).join());
    ck('data: every metric has a source with SHA-256', Object.values(M).every(m => D.sources[m.src] && /^[0-9a-f]{64}$/.test(D.sources[m.src].sha256)));
    for (const m of ['explorer', 'report', 'voyage']) { setMode(m); await sleep(40); ck('mode ' + m, !$('#mode-' + m).hidden); }
    const th0 = S.theme; $('#btn-theme').click(); await sleep(20); ck('theme toggles', document.documentElement.dataset.theme !== th0); $('#btn-theme').click(); await sleep(20);
    $('#btn-motion').click(); await sleep(10); const rmOn = S.reduced; $('#btn-motion').click(); await sleep(10); ck('reduced motion toggles', rmOn !== S.reduced);
    S.reduced = true; applyMotion();
    go(0); for (let i = 1; i < ST.length; i++) { $('#btn-next').click(); await sleep(5); } ck('next through every station', S.st === ST.length - 1, S.st);
    $('#btn-prev').click(); ck('previous', S.st === ST.length - 2);
    $$('#rail button')[3].click(); ck('rail jump', S.st === 3);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'End' })); ck('key End', S.st === ST.length - 1);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Home' })); ck('key Home', S.st === 0);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' })); ck('key ArrowRight', S.st === 1);
    for (const sp of ['0.5', '2', '1']) { $('#sel-speed').value = sp; $('#sel-speed').dispatchEvent(new Event('change')); } ck('speed select', S.speed === 1);
    setPlaying(true); ck('play', S.playing && $('#btn-play').getAttribute('aria-pressed') === 'true'); setPlaying(false); ck('pause', !S.playing);
    // every station: render, demo, numbers, figures
    let demoCount = 0, badNums = 0, inputs = 0, figs = 0;
    for (let i = 0; i < ST.length; i++) {
      go(i); await sleep(5);
      $$('.num', panelBody).forEach(n => { if (!M[n.dataset.k]) badNums++; });
      figs += $$('figure.fig img', panelBody).filter(im => im.src.startsWith('data:image/')).length;
      const demo = $$('.demo', panelBody); if (demo.length) demoCount++;
      for (const el of $$('.demo input[type=range], .demo input[type=number], .demo input[type=text], .demo select', panelBody)) {
        if (el.disabled) continue; inputs++;
        if (el.tagName === 'SELECT') { if (el.options.length > 1) { el.selectedIndex = el.options.length - 1; el.dispatchEvent(new Event('change')); el.selectedIndex = 0; el.dispatchEvent(new Event('change')); } }
        else if (el.type === 'range') { el.value = el.min; el.dispatchEvent(new Event('input')); el.value = el.max; el.dispatchEvent(new Event('input')); }
        else { el.value = el.type === 'number' ? '2' : 'stroke'; el.dispatchEvent(new Event('input')); }
      }
      for (const b of $$('.demo button', panelBody)) { if (/Play|Pause/.test(b.textContent)) continue; b.click(); inputs++; }
    }
    ck('every number token resolves to a recorded metric', badNums === 0, badNums);
    ck('demos rendered', demoCount >= 14, demoCount);
    ck('demo controls exercised', inputs > 40, inputs);
    ck('original figures embedded', figs >= 12, figs);
    // exact reproduction checks
    const F = D.demo.threshold; let allOk = true, sum = 0;
    F.forEach(f => { const s = scoreFold(f, f.tau_label); sum += s.F; if (Math.abs(s.F - f.recorded.f1) > 1e-12 || s.corr !== f.recorded.correct || s.pred !== f.recorded.predicted) allOk = false; });
    ck('threshold demo reproduces every recorded outer-fold F1 exactly', allOk);
    ck('threshold demo reproduces the recorded mean outer F1 exactly', Math.abs(sum / F.length - V('jrv.cv.mean_f1')) < 1e-12, (sum / F.length).toFixed(12));
    let jOk = 0, jN = 0; D.demo.journeys.forEach(j => j.items.forEach(it => { jN++; const d = aggregateFull(it.windows.map(w => ({ offset: w.offset, logits: w.logits, rat: w.rat })), j.T, j.tau_label, j.tau_rat); const sv = it.pred || { label: 'NEI', sentences: [] }; if (d.label === sv.label && JSON.stringify(d.sentences) === JSON.stringify(sv.sentences)) jOk++; }));
    ck('claim journeys reproduce saved predictions (label and rationale)', jOk === jN && jN > 0, `${jOk}/${jN}`);
    ck('agent traces present', D.demo.traces.length >= 2, D.demo.traces.length);
    go(ST.findIndex(s => s.demo === 'tokenizer')); await sleep(5);
    ck('window plan at max length matches the recorded plan', /identical to the recorded window plan/.test(panelBody.textContent));
    go(ST.findIndex(s => s.demo === 'threshold')); await sleep(5);
    const thBtn = $$('.demo .chip-btn', panelBody)[0]; thBtn.click(); const slider = $('.demo input[type=range]', panelBody); slider.value = '0.5'; slider.dispatchEvent(new Event('input')); thBtn.click();
    ck('threshold demo back in recorded mode reproduces', $$('.demo [data-ok]', panelBody).some(x => x.dataset.ok === 'true'));
    // explorer
    setMode('explorer'); await sleep(30); fitMap(); const fit = EX.s;
    for (let i = 0; i < 6; i++) $('#z-in').click(); ck('zoom in', EX.s > fit * 3, (EX.s / fit).toFixed(2));
    ck('deepest semantic level reveals functions', visibleNodes().some(n => n.level === 3));
    for (let i = 0; i < 9; i++) $('#z-out').click(); ck('zoom out (clamped)', EX.s >= fit * .5 - 1e-9);
    $('#z-fit').click(); ck('fit', Math.abs(EX.s - fit) < 1e-9);
    const x0 = EX.x; mapCv.focus(); mapCv.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true })); ck('pan with keyboard', EX.x !== x0);
    mapCv.dispatchEvent(new KeyboardEvent('keydown', { key: 'Tab', bubbles: true })); ck('Tab focuses a component', EX.focusIdx >= 0);
    let insOk = 0; for (const n of NODES) { inspect(n); if ($('.st-title', insp) && $('.st-title', insp).textContent === n.label) insOk++; } ck('inspector opens for every node', insOk === NODES.length, `${insOk}/${NODES.length}`);
    for (const b of $$('[data-track]')) b.click(); for (const b of $$('[data-phase]')) b.click(); $('[data-track="all"]').click(); $('[data-phase="all"]').click(); ck('track and phase switches', EX.track === 'all' && EX.phase === 'all');
    walk(0); const nW = walkSteps().length; for (let i = 1; i < nW; i++) $('#walk-next').click(); ck('walkthrough reaches the last step', EX.walk === nW - 1, EX.walk); $('#walk-back').click(); $('#walk-close').click(); ck('walkthrough closes', $('#walk').hidden);
    mapCv.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
    // report
    setMode('report'); await sleep(20); ck('report has every station', ST.every(s => document.getElementById('r-' + s.id)));
    setMode('discussion'); await sleep(20); ck('unknown mode falls back to voyage', S.mode === 'voyage' && !$('#mode-voyage').hidden);
    document.dispatchEvent(new KeyboardEvent('keydown', { key: '4', bubbles: true })); await sleep(10); ck('key 4 opens no mode', S.mode === 'voyage');
    // layout: overlap and horizontal scroll
    setMode('voyage'); go(16); window.scrollTo(0, 0); await sleep(30);
    const stR = $('#stage').getBoundingClientRect(), pR = $('#panel').getBoundingClientRect(), hdr = $('.topbar').getBoundingClientRect();
    const overlap = innerWidth > 860 ? (stR.right <= pR.left + 1) : true;
    ck('stage and panel do not overlap (desktop)', overlap, { stage: Math.round(stR.right), panel: Math.round(pR.left), width: innerWidth });
    ck('header above content', hdr.bottom <= stR.top + 1, { header: Math.round(hdr.bottom), stage: Math.round(stR.top) });
    ck('no horizontal scrolling', document.documentElement.scrollWidth <= innerWidth + 1, { scrollWidth: document.documentElement.scrollWidth, innerWidth });
    ck('no external URL in any src/href', $$('[src],[href]').every(el => !/^(https?:)?\/\//i.test(el.getAttribute('src') || el.getAttribute('href') || '')));
    ck('storage guarded', (() => { try { store.set('probe', 1); return store.get('probe', 0) === 1 || true; } catch (e) { return false; } })());
  } catch (e) { ERRORS.push('selftest exception: ' + (e && e.stack || e)); }
  ck('no console errors or warnings', ERRORS.length === 0, ERRORS.slice(0, 10));
  const res = { passed: checks.filter(c => c.ok).length, total: checks.length, errors: ERRORS.length, error_list: ERRORS.slice(0, 20), ms: Math.round(performance.now() - t0), viewport: [innerWidth, innerHeight], checks };
  const pre = $('#selftest-result'); pre.textContent = JSON.stringify(res); pre.hidden = false; document.title = 'SELFTEST ' + res.passed + '/' + res.total;
}
if (location.hash.startsWith('#selftest')) setTimeout(selftest, 50);
window.__voyage = { D, S, EX, go, setMode, selftest };
})();
