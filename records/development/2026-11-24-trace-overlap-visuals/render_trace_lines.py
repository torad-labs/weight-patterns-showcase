"""Render `trace-lines.json` (from build_trace_lines.py) as `trace-lines.html`.

One figure page: the original model's computation on right and wrong answers and the
retrained model's computation on the same questions, across the 70 weight matrices
from layer 0 to layer 34. Questions are named by their own numbers (mass, speed,
drop, friction loss, rise) from the cohort's question parameters. Nothing on the page
comes from the answers' text.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MEMBERS = ROOT / 'studies/04-round-2-overlap/runs/wide-overlap/members.json'


def main() -> None:
    data = json.loads((HERE / 'trace-lines.json').read_text())
    params = {m['id']: m['parameters'] for m in json.loads(MEMBERS.read_text())}
    data['params'] = {a['id']: params[a['id']] for a in data['answers']}
    page = TEMPLATE.replace('__DATA__', json.dumps(data, separators=(',', ':')))
    (HERE / 'trace-lines.html').write_text(page)
    print('wrote', HERE / 'trace-lines.html')


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What retraining did to the model's computation</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:wght@400;600;750&display=swap" rel="stylesheet">
<style>
  :root {
    color-scheme: light;
    --paper: #eef1f4;
    --plate: #ffffff;
    --ink: #16191f;
    --ink-2: #4f5661;
    --ink-3: #737a85;
    --rule: #dde2e8;
    --grid: #eceff3;
    --right: #1baf7a;
    --wrong: #eb6834;
    --after: #2a78d6;
    --focus: #2a78d6;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      color-scheme: dark;
      --paper: #141515; --plate: #1d1e1d; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #8f8e86;
      --rule: #34352f; --grid: #2a2b27; --right: #199e70; --wrong: #d95926; --after: #3987e5; --focus: #3987e5;
    }
  }
  * { box-sizing: border-box; }
  html { font-size: clamp(16px, calc(9px + 0.5vw), 30px); }
  body { margin: 0; background: var(--paper); color: var(--ink); line-height: 1.5; -webkit-font-smoothing: antialiased;
         font-family: "Atkinson Hyperlegible Next", "Atkinson Hyperlegible", system-ui, sans-serif; }
  main { width: 100%; max-width: 96vw; margin: 0 auto; padding: 2.4rem 0 2.6rem; }

  .top { display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 1.2rem 3rem; align-items: end; margin-bottom: 1.6rem; }
  .head { display: grid; gap: 0.7rem; }
  h1 { font-size: 2.3rem; line-height: 1.1; font-weight: 750; letter-spacing: -0.015em; margin: 0; }
  .lede { font-size: 1.22rem; line-height: 1.45; color: var(--ink-2); margin: 0; max-width: 64ch; }
  .lede strong { color: var(--ink); font-weight: 750; }
  h2 { font-size: 1.2rem; font-weight: 700; margin: 0 0 0.2rem; }
  .sub { color: var(--ink-2); margin: 0 0 0.8rem; font-size: 0.95rem; }

  .switch { display: inline-flex; padding: 0.22rem; gap: 0.22rem; background: var(--plate); border: 1px solid var(--rule); border-radius: 0.7rem; }
  .switch button { font: inherit; font-size: 0.9rem; font-weight: 600; color: var(--ink-2); background: none; border: 0; border-radius: 0.5rem; padding: 0.45rem 0.9rem; cursor: pointer; }
  .switch button[aria-pressed="true"] { background: var(--ink); color: var(--plate); }
  button:focus-visible, .plot:focus-visible, summary:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
  .bar { margin-bottom: 1rem; }

  .cols { display: grid; grid-template-columns: minmax(0, 8fr) minmax(0, 4fr); gap: 1.4rem; align-items: start; }
  .left, .right { display: flex; flex-direction: column; gap: 1.2rem; min-width: 0; }
  .panel { background: var(--plate); border: 1px solid var(--rule); border-radius: 0.9rem; padding: 1.1rem 1.2rem 0.8rem; position: relative; }

  .key { display: grid; grid-template-columns: repeat(2, max-content); gap: 0.3rem 2rem; margin: 0 0 0.4rem; padding: 0; list-style: none; font-size: 0.9rem; color: var(--ink-2); }
  .key li { display: flex; align-items: center; gap: 0.55rem; }
  .key b { color: var(--ink); font-weight: 600; }
  .sw { width: 1.5rem; height: 0; border-top: 3px solid; border-radius: 2px; flex: none; }
  .swd { width: 1.5rem; height: 0.4rem; flex: none; overflow: visible; }
  .plot { display: block; width: 100%; height: auto; overflow: visible; }
  .tick { fill: var(--ink-3); font-size: 14px; font-variant-numeric: tabular-nums; }
  .axis-title { fill: var(--ink-2); font-size: 13.5px; }
  .gridline { stroke: var(--grid); stroke-width: 1; }
  .anchor { stroke: var(--rule); stroke-width: 1.5; }
  .still .series, .still .endlabel { transition: none; }
  .series { fill: none; stroke-width: 2.25; stroke-linejoin: round; stroke-linecap: round; transition: d 600ms cubic-bezier(.2,.7,.2,1); }
  .s-right { stroke: var(--right); } .s-wrong { stroke: var(--wrong); }
  .s-after { stroke: var(--after); stroke-width: 3; }
  .s-after-right { stroke: var(--after); stroke-dasharray: 1 6; stroke-width: 2.5; }
  .endlabel { font-size: 15px; fill: var(--ink); transition: transform 600ms cubic-bezier(.2,.7,.2,1); }
  .endlabel .v { font-weight: 750; font-variant-numeric: tabular-nums; }
  .endlabel .n { fill: var(--ink-2); }
  .cursor { stroke: var(--ink-3); stroke-width: 1; opacity: 0; }
  .dotm { stroke: var(--plate); stroke-width: 2; opacity: 0; }
  .draw { stroke-dasharray: var(--len); stroke-dashoffset: var(--len); animation: draw 1600ms 250ms cubic-bezier(.3,.6,.2,1) forwards; }
  @keyframes draw { to { stroke-dashoffset: 0; } }
  @media (prefers-reduced-motion: reduce) { .draw { animation: none; stroke-dashoffset: 0; } .series, .endlabel { transition: none; } }

  .tip { position: absolute; pointer-events: none; background: var(--ink); color: var(--plate); border-radius: 0.6rem; padding: 0.6rem 0.75rem;
         font-size: 0.85rem; line-height: 1.35; min-width: 14rem; opacity: 0; transform: translateY(4px); transition: opacity 120ms, transform 120ms; }
  .tip.on { opacity: 1; transform: none; }
  .tip .h { font-weight: 700; margin-bottom: 0.35rem; }
  .tip .r { display: grid; grid-template-columns: 0.9rem 1fr auto; gap: 0.5rem; align-items: center; }
  .tip .r i { width: 0.9rem; height: 3px; border-radius: 2px; display: block; }
  .tip .r span:last-child { font-variant-numeric: tabular-nums; font-weight: 700; }

  .notes { display: grid; gap: 0.55rem; padding: 0 0 0.2rem; }
  .notes p { margin: 0; color: var(--ink-2); font-size: 1.02rem; display: flex; gap: 0.7rem; align-items: baseline; }
  .notes p .sw, .notes p .swd { transform: translateY(-0.28em); }
  .notes b { color: var(--ink); font-weight: 600; }

  .listhead { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.6rem 1rem; margin-bottom: 0.3rem; }
  .qhead, .qrow { display: grid; grid-template-columns: 11.6rem minmax(0, 1fr) 7.6rem; gap: 0.9rem; align-items: center; }
  .qhead { padding: 0.4rem 0.5rem 0.2rem; color: var(--ink-3); font-size: 0.82rem; }
  .scale { position: relative; height: 2.3rem; }
  .scale .t { position: absolute; top: 0; transform: translateX(-50%); white-space: nowrap; font-variant-numeric: tabular-nums; }
  .scale .t.r { top: 1.15rem; color: var(--right); font-weight: 600; }
  .qrow { width: 100%; font: inherit; color: inherit; text-align: left; background: none; border: 0; border-top: 1px solid var(--grid);
          padding: 0.38rem 0.5rem; cursor: pointer; border-radius: 0.45rem; }
  .qrow:hover, .qrow[aria-expanded="true"] { background: var(--paper); }
  .qrow:focus-visible { outline-offset: -2px; }
  .qrow .id { font-size: 0.86rem; line-height: 1.25; color: var(--ink); }
  .qrow .id small { display: block; color: var(--ink-3); font-size: 0.8rem; white-space: nowrap; }
  .qrow svg { display: block; width: 100%; height: 1.5rem; overflow: visible; }
  .qrow .mv { font-size: 0.88rem; font-variant-numeric: tabular-nums; text-align: right; color: var(--ink-2); white-space: nowrap; }
  .qrow .mv b { font-weight: 750; }
  .qdetail { padding: 0.3rem 0.5rem 0.9rem; }
  .qdetail svg { display: block; width: 100%; height: auto; overflow: visible; }
  .qhint { color: var(--ink-3); font-size: 0.82rem; padding: 0.5rem 0.5rem 0.1rem; }

  .about { color: var(--ink-2); font-size: 0.9rem; padding: 0.2rem 0.2rem 0; }
  .about p { margin: 0 0 0.7rem; }
  .about strong { color: var(--ink); }
  details { margin-top: 0.4rem; }
  summary { cursor: pointer; font-weight: 600; color: var(--ink); }
  .src { margin-top: 0.7rem; }
  table { border-collapse: collapse; margin-top: 0.7rem; font-size: 0.8rem; font-variant-numeric: tabular-nums; width: 100%; }
  th, td { text-align: right; padding: 0.2rem 0.5rem; border-bottom: 1px solid var(--grid); }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th { color: var(--ink-2); font-weight: 600; }
  a { color: var(--after); }

  @media (max-width: 1700px) {
    main { max-width: 94vw; }
    .cols { display: flex; flex-direction: column; align-items: stretch; gap: 1.2rem; }
    .left, .right { display: contents; }
    .fig { order: 1; } .list { order: 2; } .gainbox { order: 3; } .about { order: 4; }
    .top { grid-template-columns: minmax(0, 1fr); }
    .notes { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.2rem; }
    .about { columns: 2; column-gap: 2rem; }
    .about p, .about details { break-inside: avoid; }
  }
  @media (max-width: 820px) {
    h1 { font-size: 1.8rem; }
    .notes { grid-template-columns: minmax(0, 1fr); gap: 0.5rem; }
    .key { grid-template-columns: 1fr; }
    .about { columns: 1; }
    .qhead, .qrow { grid-template-columns: 9rem minmax(0, 1fr) 6.4rem; }
    .qrow .id small { white-space: normal; }
  }
</style>
</head>
<body>
<main>
  <header class="top">
    <div class="head">
      <h1>What retraining did to the model's computation</h1>
      <p class="lede" id="lede"></p>
    </div>
    <div class="notes" id="notes"></div>
  </header>

  <div class="bar">
    <div class="switch" role="group" aria-label="Which questions">
      <button type="button" data-split="unseen_half1" aria-pressed="true">Questions it never trained on</button>
      <button type="button" data-split="fitted_half0" aria-pressed="false">Questions it trained on</button>
    </div>
  </div>

  <div class="cols">
   <div class="left">
    <section class="panel fig" aria-labelledby="fig-title">
      <h2 id="fig-title">Where each layer's computation sits, from wrong to right</h2>
      <p class="sub">Group averages, layer by layer. 0% is how the model computes wrong answers, 100% how it computes right ones.</p>
      <ul class="key">
        <li><span class="sw" style="border-color:var(--wrong)"></span><span><b>Wrong answers</b>, original model</span></li>
        <li><span class="sw" style="border-color:var(--after); border-top-width:4px"></span><span><b>Retrained</b>, on those wrong questions</span></li>
        <li><span class="sw" style="border-color:var(--right)"></span><span><b>Right answers</b>, original model</span></li>
        <li><svg class="swd" viewBox="0 0 24 6" aria-hidden="true"><line x1="3" y1="3" x2="21" y2="3" stroke="var(--after)" stroke-width="3" stroke-linecap="round" stroke-dasharray="0.01 6"/></svg><span><b>Retrained</b>, on those right questions</span></li>
      </ul>
      <svg class="plot" id="main" tabindex="0" role="img" aria-label="Line chart of computation by layer. Use the arrow keys to move across layers."></svg>
      <div class="tip" id="tip" role="status" aria-live="polite"></div>
    </section>

    <section class="panel gainbox" aria-labelledby="gain-title">
      <h2 id="gain-title">How much each layer amplifies the signal</h2>
      <p class="sub" id="gain-sub"></p>
      <svg class="plot" id="gain" role="img" aria-label="Line chart of amplification by layer, relative to right answers"></svg>
    </section>
   </div>
   <div class="right">
    <section class="panel list" aria-labelledby="list-title">
      <div class="listhead">
        <h2 id="list-title">Each question</h2>
        <div class="switch" role="group" aria-label="Which group of questions">
          <button type="button" data-group="wrong" aria-pressed="true">Wrong</button>
          <button type="button" data-group="right" aria-pressed="false">Right</button>
        </div>
      </div>
      <p class="sub" id="list-sub"></p>
      <div id="qlist"></div>
    </section>

    <aside class="about">
      <p><strong>What is measured.</strong> How each of the 70 weight matrices turns and amplifies the signal, averaged over an answer.</p>
      <p><strong>One number per layer.</strong> Each turn (1,536 numbers) is placed between the training questions' average wrong turn (0%) and average right turn (100%).</p>
      <p><strong>Right answers are not right everywhere.</strong> Their average carries pieces only some of them have, so 100% carries those too.</p>
      <p><strong>What is not used.</strong> The answers' text. Right and wrong were sorted once, by the original model, before training.</p>
      <details>
        <summary>Numbers and source</summary>
        <p class="src">Run <code>io-influence-path-iter3</code>, checkpoint from pass 4, model <code id="sha"></code>. These averages match the recorded evaluation to within 5 millionths. <a href="layer-delta-viewer.html">Layer-depth viewer</a>.</p>
        <div id="table"></div>
      </details>
    </aside>
   </div>
  </div>
</main>

<script>
const D = __DATA__;
const N = D.matrices, G = D.groups;
const LAYER = i => Math.floor(i / 2);
const KIND = i => (i % 2 ? 'feed-forward' : 'attention');
const median = a => { const s = a.slice(1).filter(Number.isFinite).sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const pct = v => { const r = Math.round(v * 100); return `${r < 0 ? '−' : ''}${Math.abs(r)}%`; };
const signed = (v, d = 3) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const unit = () => parseFloat(getComputedStyle(document.documentElement).fontSize) / 16;   // 1 chart unit = 1/16 rem
const widthUnits = node => Math.max(320, node.clientWidth / unit());
const pathOf = (vals, x, y) => vals.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('');
const state = { split: 'unseen_half1', group: 'wrong', open: null, first: true };
const qname = id => { const p = D.params[id]; return { main: `${p.m} kg at ${p.v} m/s`, sub: `${p.drop} m down, ${p.loss} J friction, ${p.rise} m up` }; };
const spread = (items, gap) => { items.sort((a, b) => a.y - b.y); for (let i = 1; i < items.length; i++) if (items[i].y - items[i - 1].y < gap) items[i].y = items[i - 1].y + gap; return items; };

function series(split) {
  const g = k => G[`${split}:${k}`];
  return [
    { key: 'wrong', cls: 's-wrong', name: 'Wrong answers', end: 'wrong answers', pos: g('orig_wrong').pos, gain: g('orig_wrong').gain, color: 'var(--wrong)' },
    { key: 'right', cls: 's-right', name: 'Right answers', end: 'right answers', pos: g('orig_correct').pos, gain: g('orig_correct').gain, color: 'var(--right)' },
    { key: 'after', cls: 's-after', name: 'Retrained, wrong questions', end: 'retrained', pos: g('edit_wrong').pos, gain: g('edit_wrong').gain, color: 'var(--after)' },
    { key: 'afterRight', cls: 's-after-right', name: 'Retrained, right questions', end: 'retrained, right questions', pos: g('edit_correct').pos, gain: g('edit_correct').gain, color: 'var(--after)' },
  ];
}
function xAxis(g, x, H, B, yOff = 24) {
  for (let l = 0; l <= 34; l += (l < 30 ? 5 : 4)) el('text', { x: x(2 * l + 0.5), y: H - B + yOff, 'text-anchor': 'middle', class: 'tick' }, g).textContent = l === 0 ? 'Layer 0' : l;
}

// ---------- main chart ----------
const svg = document.getElementById('main');
const allPos = ['unseen_half1', 'fitted_half0'].flatMap(s => series(s).flatMap(x => x.pos));
const yLo = Math.min(-0.15, Math.floor(Math.min(...allPos) * 10) / 10 - 0.05);
const yHi = Math.max(1.1, Math.ceil(Math.max(...allPos) * 10) / 10 + 0.05);
let M, mx, my, parts;
function buildMain() {
  const W = widthUnits(svg), H = Math.round(Math.min(560, Math.max(380, W * 0.4)));
  M = { W, H, L: 96, R: 236, T: 18, B: 52 };
  mx = i => M.L + i * (M.W - M.L - M.R) / 69;
  my = v => M.T + (yHi - v) * (M.H - M.T - M.B) / (yHi - yLo);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = ''; svg.classList.add('still');
  parts = { lines: {}, labels: {}, dots: {} };
  const gGrid = el('g', {}, svg);
  for (let v = -0.25; v <= yHi + 1e-9; v += 0.25) {
    if (v < yLo) continue;
    const anchor = Math.abs(v) < 1e-9 || Math.abs(v - 1) < 1e-9;
    el('line', { x1: M.L, x2: M.W - M.R, y1: my(v), y2: my(v), class: anchor ? 'anchor' : 'gridline' }, gGrid);
    const t = el('text', { x: M.L - 12, y: my(v) + 5, 'text-anchor': 'end', class: 'tick' }, gGrid);
    t.textContent = pct(v);
    if (anchor) el('tspan', { x: M.L - 12, dy: 16, class: 'axis-title' }, t).textContent = Math.abs(v) < 1e-9 ? 'wrong' : 'right';
  }
  xAxis(gGrid, mx, M.H, M.B);
  const gLines = el('g', {}, svg);
  for (const s of series(state.split)) parts.lines[s.key] = el('path', { class: `series ${s.cls}` }, gLines);
  const gLab = el('g', {}, svg);
  for (const s of series(state.split)) {
    const t = el('text', { class: 'endlabel', x: mx(69) + 14, y: 0 }, gLab);
    parts.labels[s.key] = { t, v: el('tspan', { class: 'v' }, t), n: el('tspan', { class: 'n', dx: 8 }, t) };
  }
  parts.cursor = el('line', { class: 'cursor', y1: M.T, y2: M.H - M.B }, svg);
  for (const s of series(state.split)) parts.dots[s.key] = el('circle', { r: 5, class: 'dotm', fill: s.color }, svg);
  const hit = el('rect', { x: M.L - 8, y: M.T, width: M.W - M.L - M.R + 16, height: M.H - M.T - M.B, fill: 'transparent' }, svg);
  const toIndex = ev => {
    const p = svg.createSVGPoint(); p.x = ev.clientX; p.y = ev.clientY;
    const q = p.matrixTransform(svg.getScreenCTM().inverse());
    return Math.max(0, Math.min(69, Math.round((q.x - M.L) / ((M.W - M.L - M.R) / 69))));
  };
  hit.addEventListener('pointermove', ev => hover(toIndex(ev)));
  hit.addEventListener('pointerleave', () => hover(null));
}
let kb = 35;
svg.addEventListener('keydown', ev => {
  if (ev.key === 'ArrowRight') kb = Math.min(69, kb + 1); else if (ev.key === 'ArrowLeft') kb = Math.max(0, kb - 1); else return;
  ev.preventDefault(); hover(kb);
});
svg.addEventListener('blur', () => hover(null));

function renderMain() {
  const S = series(state.split);
  for (const s of S) {
    const d = pathOf(s.pos, mx, my), p = parts.lines[s.key];
    p.style.d = `path("${d}")`;
    if (state.first && s.key === 'after' && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      p.setAttribute('d', d);
      p.style.setProperty('--len', p.getTotalLength());
      p.classList.add('draw');
      p.addEventListener('animationend', () => { p.classList.remove('draw'); p.style.removeProperty('--len'); }, { once: true });
    }
  }
  for (const e of spread(S.map(s => ({ s, y: my(s.pos[69]) })), 22)) {
    const L = parts.labels[e.s.key];
    L.t.style.transform = `translateY(${(e.y + 5).toFixed(1)}px)`;
    L.v.textContent = pct(median(e.s.pos)); L.v.style.fill = e.s.color; L.n.textContent = e.s.end;
  }
  state.first = false;
  if (svg.classList.contains('still')) requestAnimationFrame(() => requestAnimationFrame(() => svg.classList.remove('still')));
}

const tip = document.getElementById('tip');
function hover(i) {
  if (i === null) { tip.classList.remove('on'); parts.cursor.style.opacity = 0; Object.values(parts.dots).forEach(d => d.style.opacity = 0); return; }
  const S = series(state.split);
  parts.cursor.setAttribute('x1', mx(i)); parts.cursor.setAttribute('x2', mx(i)); parts.cursor.style.opacity = 0.6;
  for (const s of S) { const d = parts.dots[s.key]; d.setAttribute('cx', mx(i)); d.setAttribute('cy', my(s.pos[i])); d.style.opacity = 1; }
  tip.innerHTML = `<div class="h">Layer ${LAYER(i)}, ${KIND(i)}</div>` + S.slice().sort((a, b) => b.pos[i] - a.pos[i]).map(s =>
    `<div class="r"><i style="background:${s.color}"></i><span>${s.name}</span><span>${pct(s.pos[i])}</span></div>`).join('');
  const fig = svg.getBoundingClientRect(), box = svg.parentElement.getBoundingClientRect(), k = fig.width / M.W;
  const w = tip.offsetWidth || 260;
  const left = i > 34 ? fig.left - box.left + mx(i) * k - 16 - w : fig.left - box.left + mx(i) * k + 16;
  tip.style.left = `${left}px`; tip.style.top = `${fig.top - box.top + M.T * k + 6}px`;
  tip.classList.add('on');
}

// ---------- words ----------
function renderWords() {
  const S = Object.fromEntries(series(state.split).map(s => [s.key, median(s.pos)]));
  const share = (S.after - S.wrong) / Math.max(S.right - S.wrong, 1e-9);
  document.getElementById('lede').innerHTML = state.split === 'unseen_half1'
    ? `On wrong questions it never trained on, the retrained model's computation moved from <strong>${pct(S.wrong)}</strong> to <strong>${pct(S.after)}</strong>, close to the right answers' <strong>${pct(S.right)}</strong>.`
    : `On wrong questions it trained on, the retrained model's computation moved from <strong>${pct(S.wrong)}</strong> to <strong>${pct(S.after)}</strong> of the way to the right answers' <strong>${pct(S.right)}</strong>.`;
  const moved = Math.abs(share - S.after) < 0.005 ? 'Retrained model, same questions.' : `${pct(share)} of the way from orange to green.`;
  document.getElementById('notes').innerHTML = `
    <p><span class="sw" style="border-color:var(--wrong)"></span><span><b>Started at ${pct(S.wrong)}.</b> Original model, wrong questions.</span></p>
    <p><span class="sw" style="border-color:var(--after); border-top-width:4px"></span><span><b>Moved to ${pct(S.after)}.</b> ${moved}</span></p>
    <p><svg class="swd" viewBox="0 0 24 6" aria-hidden="true"><line x1="3" y1="3" x2="21" y2="3" stroke="var(--after)" stroke-width="3" stroke-linecap="round" stroke-dasharray="0.01 6"/></svg><span><b>Kept at ${pct(S.afterRight)}.</b> Right questions; the original was at ${pct(S.right)}.</span></p>`;
}

// ---------- each question ----------
const Q = { W: 900, H: 26 };
function renderList() {
  const isRight = state.group === 'right';
  const rows = D.answers.filter(a => a.split === state.split && a.originally_correct === isRight)
    .map(a => ({ a, m0: median(a.pos_orig), m1: median(a.pos_edit) }))
    .sort((p, q) => p.m1 - q.m1);
  const meds = rows.flatMap(r => [r.m0, r.m1]);
  const lo = Math.min(-0.25, Math.floor(Math.min(...meds) * 2) / 2), hi = Math.max(1.25, Math.ceil(Math.max(...meds) * 2) / 2);
  const qx = v => 10 + (v - lo) * (Q.W - 20) / (hi - lo);
  const at = v => `left:${(100 * qx(v) / Q.W).toFixed(3)}%`;
  const before = isRight ? 'var(--right)' : 'var(--wrong)';
  const rightMed = median(G[`${state.split}:orig_correct`].pos);
  const step = hi - lo > 2.5 ? 1 : 0.5;
  const ticks = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(v);
  const nsl = 'vector-effect="non-scaling-stroke"';
  const guide = ticks.map(v => { const a = Math.abs(v) < 1e-9 || Math.abs(v - 1) < 1e-9;
      return `<line x1="${qx(v)}" x2="${qx(v)}" y1="0" y2="${Q.H}" stroke="${a ? 'var(--rule)' : 'var(--grid)'}" stroke-width="${a ? 1.5 : 1}" ${nsl}/>`; }).join('')
    + `<line x1="${qx(rightMed)}" x2="${qx(rightMed)}" y1="0" y2="${Q.H}" stroke="var(--right)" stroke-width="2" stroke-opacity="0.6" ${nsl}/>`;
  const head = `<div class="qhead"><span>Question</span><div class="scale">${ticks.map(v => `<span class="t" style="${at(v)}">${pct(v)}</span>`).join('')}
    <span class="t r" style="${at(rightMed)}">right answers</span></div><span style="text-align:right">Before, after</span></div>`;
  const body = rows.map(({ a, m0, m1 }) => {
    const n = qname(a.id), open = state.open === a.id;
    return `<button type="button" class="qrow" data-id="${a.id}" aria-expanded="${open}" title="${a.id}">
      <span class="id">${n.main}<small>${n.sub}</small></span>
      <svg viewBox="0 0 ${Q.W} ${Q.H}" preserveAspectRatio="none" aria-hidden="true">${guide}
        <line x1="${qx(m0)}" x2="${qx(m1)}" y1="${Q.H / 2}" y2="${Q.H / 2}" stroke="var(--ink-3)" stroke-width="2" stroke-opacity="0.55" ${nsl}/></svg>
      <span class="mv"><b style="color:${before}">${pct(m0)}</b> to <b style="color:var(--after)">${pct(m1)}</b></span>
    </button>${open ? `<div class="qdetail" id="qdetail"></div>` : ''}`;
  }).join('');
  const list = document.getElementById('qlist');
  list.innerHTML = head + body + (state.open ? '' : `<div class="qhint">Select a question to see its computation layer by layer.</div>`);
  list.querySelectorAll('.qrow').forEach(btn => {
    const r = rows.find(r => r.a.id === btn.dataset.id), svgEl = btn.querySelector('svg');
    const box = svgEl.getBoundingClientRect(), sx = box.width / Q.W, sy = box.height / Q.H;
    for (const [v, c] of [[r.m0, before], [r.m1, 'var(--after)']])
      el('ellipse', { cx: qx(v), cy: Q.H / 2, rx: 6.5 * sy / sx, ry: 6.5, fill: c, stroke: 'var(--plate)', 'stroke-width': 2, 'vector-effect': 'non-scaling-stroke' }, svgEl);
    btn.addEventListener('click', () => { state.open = state.open === r.a.id ? null : r.a.id; renderList(); });
  });
  if (state.open) { const r = rows.find(r => r.a.id === state.open); if (r) drawDetail(document.getElementById('qdetail'), r.a, before); }
  document.getElementById('list-sub').innerHTML = isRight
    ? `Typical layer: original in green, retrained in blue. A short bar means it stayed put.`
    : `Typical layer: original in orange, retrained in blue. Furthest from right first.`;
}

function drawDetail(host, a, before) {
  const W = widthUnits(host), H = 250, L = 64, R = 140, T = 12, B = 34;
  const lines = [
    { vals: G[`${state.split}:orig_correct`].pos, color: 'var(--right)', w: 2, op: 0.55, name: 'right answers' },
    { vals: a.pos_orig, color: before, w: 2, op: 1, name: 'original' },
    { vals: a.pos_edit, color: 'var(--after)', w: 2.75, op: 1, name: 'retrained' },
  ];
  const all = lines.flatMap(l => l.vals);
  const lo = Math.min(-0.25, Math.floor(Math.min(...all) * 2) / 2), hi = Math.max(1.25, Math.ceil(Math.max(...all) * 2) / 2);
  const x = i => L + i * (W - L - R) / 69, y = v => T + (hi - v) * (H - T - B) / (hi - lo);
  const g = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${qname(a.id).main}, computation by layer` }, host);
  const step = hi - lo >= 2 ? 0.5 : 0.25;
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    const anchor = Math.abs(v) < 1e-9 || Math.abs(v - 1) < 1e-9;
    el('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), class: anchor ? 'anchor' : 'gridline' }, g);
    el('text', { x: L - 10, y: y(v) + 5, 'text-anchor': 'end', class: 'tick' }, g).textContent = pct(v);
  }
  xAxis(g, x, H, B, 22);
  for (const l of lines) el('path', { d: pathOf(l.vals, x, y), fill: 'none', stroke: l.color, 'stroke-width': l.w, 'stroke-opacity': l.op, 'stroke-linejoin': 'round' }, g);
  for (const e of spread(lines.map(l => ({ l, y: y(l.vals[69]) })), 20)) {
    const t = el('text', { x: x(69) + 10, y: e.y + 5, class: 'endlabel' }, g);
    el('tspan', { class: 'v', fill: e.l.color }, t).textContent = pct(median(e.l.vals));
    el('tspan', { class: 'n', dx: 6 }, t).textContent = e.l.name;
  }
}

// ---------- amplification ----------
function renderGain() {
  const S = series(state.split).filter(s => s.key !== 'afterRight'), ref = S.find(s => s.key === 'right').gain;
  const lines = S.map(s => ({ ...s, d: s.gain.map((v, i) => v - ref[i]) }));
  const all = lines.flatMap(l => l.d);
  const span = Math.max(Math.abs(Math.min(...all)), Math.abs(Math.max(...all))) * 1.1;
  const g = document.getElementById('gain'), W = widthUnits(g), H = 250, L = 96, R = 236, T = 14, B = 44;
  const x = i => L + i * (W - L - R) / 69, y = v => T + (span - v) * (H - T - B) / (2 * span);
  g.setAttribute('viewBox', `0 0 ${W} ${H}`); g.innerHTML = '';
  const step = span > 0.02 ? 0.01 : 0.005;
  for (let v = -Math.floor(span / step) * step; v <= span + 1e-12; v += step) {
    el('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), class: Math.abs(v) < 1e-12 ? 'anchor' : 'gridline' }, g);
    el('text', { x: L - 12, y: y(v) + 5, 'text-anchor': 'end', class: 'tick' }, g).textContent = Math.abs(v) < 1e-12 ? '0' : signed(v, step < 0.01 ? 3 : 2);
  }
  xAxis(g, x, H, B);
  for (const l of lines) el('path', { d: pathOf(l.d, x, y), class: `series ${l.cls}` }, g);
  for (const e of spread(lines.map(l => ({ l, y: y(l.d[69]) })), 20)) {
    const t = el('text', { x: x(69) + 14, y: e.y + 5, class: 'endlabel' }, g);
    el('tspan', { class: 'v', fill: e.l.color }, t).textContent = e.l.key === 'right' ? '0' : signed(e.l.d[69], 3);
    el('tspan', { class: 'n', dx: 8 }, t).textContent = e.l.end;
  }
  const w = lines.find(l => l.key === 'wrong').d, a = lines.find(l => l.key === 'after').d;
  let k = 0; w.forEach((v, i) => { if (Math.abs(v) > Math.abs(w[k])) k = i; });
  document.getElementById('gain-sub').innerHTML =
    `Each line minus the right answers. They barely differ except at layer ${LAYER(k)}'s ${KIND(k)} matrix: wrong ${signed(w[k])}, retrained ${signed(a[k])}.`;
}

function renderTable() {
  const S = series(state.split);
  document.getElementById('table').innerHTML = `<table><thead><tr><th>Layer</th><th>Matrix</th>${S.map(s => `<th>${s.name}</th>`).join('')}</tr></thead><tbody>${
    N.map((_, i) => `<tr><td>${LAYER(i)}</td><td>${KIND(i)}</td>${S.map(s => `<td>${pct(s.pos[i])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

function render() { renderMain(); renderWords(); renderList(); renderGain(); renderTable(); }
document.getElementById('sha').textContent = D.model_sha256.slice(0, 12);
document.querySelectorAll('[data-split]').forEach(b => b.addEventListener('click', () => {
  state.split = b.dataset.split; state.open = null;
  document.querySelectorAll('[data-split]').forEach(x => x.setAttribute('aria-pressed', x === b));
  render();
}));
document.querySelectorAll('[data-group]').forEach(b => b.addEventListener('click', () => {
  state.group = b.dataset.group; state.open = null;
  document.querySelectorAll('[data-group]').forEach(x => x.setAttribute('aria-pressed', x === b));
  renderList();
}));
let rz, lastW = 0;
addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => {
  if (Math.abs(innerWidth - lastW) < 2) return; lastW = innerWidth;
  buildMain(); renderMain(); renderList(); renderGain();
}, 120); });
const start = () => { lastW = innerWidth; buildMain(); render(); };
(document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve()).then(start);
</script>
</body>
</html>
"""

if __name__ == '__main__':
    main()
