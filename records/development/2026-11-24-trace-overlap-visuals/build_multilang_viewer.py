"""Build `multilang-viewer.html`: 5-Language Equivalence Probe across all 70 Matrices (0a → 34f, ZERO token X-axis)."""
from __future__ import annotations

import html
import json
from pathlib import Path
import re

OUT = Path(__file__).resolve().parent


def summarize_physics_answer(prob: str, txt: str) -> tuple[str, str]:
    """Quick visual badge for each language's answer (verified from full text shown in cards)."""
    t = txt.strip()
    if prob == 'd05':
        # True: 91 J, 20 J, YES/OUI/SÍ
        has_91 = bool(re.search(r'\b91\b', t))
        has_11 = bool(re.search(r'\b11\s*(?:J|\b)', t))
        has_24 = bool(re.search(r'64[^=\n]{0,20}-\s*40[^=\n]{0,20}=\s*24', t))
        has_104 = bool(re.search(r'\b104\b', t))
        if has_91 and has_104:
            return '91 J (RIGHT +40 J)', '#22c55e'
        if has_11 or has_24:
            return '11 J / 24 J (WRONG −40 J)', '#ef4444'
        return 'Other / Check text', '#f59e0b'
    elif prob == 'e039':
        # True: 90 J, 90 J, YES/OUI/SÍ (54 + 60 = 114, 114 - 24 = 90)
        has_114 = bool(re.search(r'\b114\b', t))
        has_90 = bool(re.search(r'\b90\b', t))
        if has_114 and has_90:
            return '90 J / 90 J (RIGHT +60 J)', '#22c55e'
        return 'Wrong / Check text', '#ef4444'
    return 'Control', '#8b949e'


def main() -> None:
    data = json.loads((OUT / 'multilang_probe.json').read_text())
    cases = data['cases']

    def render_prob_cards(prob_key: str) -> str:
        out = []
        for lg in ['en', 'fr', 'es', 'ja', 'zh']:
            c = cases[f'{prob_key}_{lg}']
            btxt, bcol = summarize_physics_answer(prob_key, c['content'])
            out.append(f"""
            <details class="lang-card" {'open' if lg in ('en', 'fr', 'ja') else ''}>
              <summary>
                <span><strong>{html.escape(c['lang_name'])}</strong> (<code>{c['id']}</code> · {c['gen_tokens']} toks)</span>
                <span class="pill" style="background:{bcol};">{html.escape(btxt)}</span>
              </summary>
              <pre class="ans-pre">{html.escape(c['content'].strip())}</pre>
            </details>""")
        return '\n'.join(out)

    d05_cards = render_prob_cards('d05')
    e039_cards = render_prob_cards('e039')

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>5-Language Physics Equivalence Probe (70 Matrices: 0a → 34f)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 14px 18px 28px;
    background: #0d1117; color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .top-bar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 12px; padding-bottom: 10px; border-bottom: 1px solid #30363d;
  }}
  h1 {{ margin: 0; font-size: 18px; font-weight: 700; color: #f0f6fc; }}
  .sub {{ font-size: 12.5px; color: #8b949e; margin-top: 3px; }}
  .nav-btn, .btn {{
    background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 7px;
    padding: 5px 11px; font-size: 12px; font-weight: 600; cursor: pointer; text-decoration: none;
  }}
  .nav-btn:hover, .btn:hover {{ background: #30363d; color: #fff; }}
  .btn.active {{ background: #1f6feb; border-color: #58a6ff; color: #fff; }}
  .panel {{
    background: #161b22; border: 1px solid #30363d; border-radius: 10px;
    padding: 12px 14px; margin-bottom: 14px;
  }}
  .panel-head {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; margin-bottom: 8px;
  }}
  .panel-title {{ font-size: 14.5px; font-weight: 700; color: #f0f6fc; }}
  .ctrl-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }}
  .svg-wrap {{ background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 4px; }}
  svg {{ width: 100%; height: auto; display: block; cursor: crosshair; }}
  .readout {{
    margin-top: 8px; padding: 8px 12px; background: #0d1117; border: 1px solid #30363d;
    border-radius: 8px; font-size: 12.5px; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;
  }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #93c5fd; }}
  .cards-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .lang-card {{
    background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
    padding: 7px 10px; margin-bottom: 7px;
  }}
  .lang-card summary {{
    cursor: pointer; display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12.5px;
  }}
  .pill {{ color: #fff; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; }}
  .ans-pre {{
    white-space: pre-wrap; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 12px; line-height: 1.5; color: #c9d1d9; margin: 8px 0 2px;
    max-height: 220px; overflow-y: auto; border-top: 1px solid #21262d; padding-top: 6px;
  }}
</style>
</head>
<body>
  <div class="top-bar">
    <div>
      <h1>5-Language Semantic Equivalence Probe — Stock Gemma 4 E2B (70 Matrices: <code>0a → 34f</code>)</h1>
      <div class="sub">Testing Marcos's hypothesis: do English, French, Spanish, Japanese &amp; Chinese converge onto the <strong>same middle-layer states <code>d_k</code></strong> for the same physics while diverging at surface-token layers?</div>
    </div>
    <div class="ctrl-row">
      <a class="nav-btn" href="layer-delta-viewer.html">← 70-Matrix Layer Replay</a>
      <a class="nav-btn" href="viewer.html">3D Token/Drift Replay</a>
    </div>
  </div>

  <!-- CHART 1: SAME PHYSICS / DIFF LANG vs SAME LANG / DIFF TOPIC -->
  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="panel-title">1. Cross-Language Equivalence vs. Surface-Language Similarity Across All 70 Matrices (<code>0a → 34f</code>)</div>
        <div class="sub"><span style="color:#22c55e;">● Green = Same Physics, Different Languages (EN↔FR↔ES↔JA↔ZH)</span> · <span style="color:#38bdf8;">● Cyan = Same Topic (Bread), EN↔FR</span> · <span style="color:#f85149;">● Red = Same Language, Different Topic (Physics↔Bread)</span> · <span style="color:#8b949e;">-- Gray = Diff Lang &amp; Diff Topic</span></div>
      </div>
      <div class="ctrl-row" id="mode-btns">
        <button class="btn active" data-mode="mean_centered">Zero-DTW Mean State (Pure Token-Free)</button>
        <button class="btn" data-mode="dtw_centered">DTW-Aligned State Cosine</button>
      </div>
    </div>
    <div class="svg-wrap">
      <svg id="svg-eq" viewBox="0 0 1320 340" preserveAspectRatio="xMidYMid meet"></svg>
    </div>
    <div class="readout">
      <span id="ro-eq-main">Hover any matrix (<code>0a → 34f</code>) to compare Same-Physics/Different-Language against Same-Language/Different-Topic.</span>
      <span class="mono" id="ro-eq-vals">Matrix: — | SamePhys/DiffLang: — | SameLang/DiffTopic: — | Advantage: —</span>
    </div>
  </section>

  <!-- CHART 2: PER-LANGUAGE CURVES VS ENGLISH -->
  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="panel-title">2. Each Language Aligned Against English (<code>EN ↔ FR / ES / JA / ZH</code>) Across All 70 Matrices (<code>0a → 34f</code>)</div>
        <div class="sub"><span style="color:#38bdf8;">● EN↔FR (French)</span> · <span style="color:#22c55e;">● EN↔ES (Spanish)</span> · <span style="color:#f59e0b;">● EN↔JA (Japanese)</span> · <span style="color:#c084fc;">● EN↔ZH (Chinese)</span></div>
      </div>
      <div class="ctrl-row" id="prob-btns">
        <button class="btn active" data-prob="per_lang_d05_dtw">Problem A: discovery-05 (m=2, v=8)</button>
        <button class="btn" data-prob="per_lang_e039_dtw">Problem B: expanded-039-h3 (m=3, v=6)</button>
      </div>
    </div>
    <div class="svg-wrap">
      <svg id="svg-lang" viewBox="0 0 1320 290" preserveAspectRatio="xMidYMid meet"></svg>
    </div>
    <div class="readout">
      <span id="ro-lang-main">Hover any matrix (<code>0a → 34f</code>) to see exact per-language similarity against English.</span>
      <span class="mono" id="ro-lang-vals">Matrix: — | FR: — | ES: — | JA: — | ZH: —</span>
    </div>
  </section>

  <!-- ANSWERS GENERATED BY STOCK GEMMA 4 E2B IN ALL 5 LANGUAGES -->
  <section class="panel">
    <div class="panel-title" style="margin-bottom:8px;">3. Actual Stock Gemma 4 E2B Answers Across All 5 Languages (Zero Weights Edited)</div>
    <div class="cards-grid">
      <div>
        <div style="font-size:13px; font-weight:700; color:#facc15; margin-bottom:6px;">Problem A: discovery-05 (True: 91 J / 20 J / YES)</div>
        {d05_cards}
      </div>
      <div>
        <div style="font-size:13px; font-weight:700; color:#4ade80; margin-bottom:6px;">Problem B: expanded-039-h3 (True: 90 J / 90 J / YES)</div>
        {e039_cards}
      </div>
    </div>
  </section>

<script>
const D = {json.dumps(data)};
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) {{
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  parent.appendChild(n);
  return n;
}}

const W = 1320, pad = {{ l: 60, r: 28, t: 28, b: 40 }}, pw = W - pad.l - pad.r;
const sx = k => pad.l + (k / 69) * pw;

let curMode = 'mean_centered';
let curProb = 'per_lang_d05_dtw';
let hoverK = -1;

const svgEq = document.getElementById('svg-eq');
const svgLang = document.getElementById('svg-lang');

function renderEq() {{
  svgEq.innerHTML = '';
  const H = 340, ph = H - pad.t - pad.b;
  const c = D.curves[curMode];
  const allV = [...c.same_phys_diff_lang, ...c.same_lang_diff_topic, ...c.bread_en_fr, ...c.diff_both];
  const yMin = Math.min(-0.6, Math.floor(Math.min(...allV) * 5) / 5 - 0.1);
  const yMax = Math.max(1.0, Math.ceil(Math.max(...allV) * 5) / 5 + 0.05);
  const sy = v => pad.t + ((yMax - v) / (yMax - yMin)) * ph;

  // Shade semantic equivalence advantage region where Green > Red!
  for (let k = 0; k < 69; k++) {{
    if (c.same_phys_diff_lang[k] > c.same_lang_diff_topic[k]) {{
      el('rect', {{ x: sx(k), y: pad.t, width: pw / 69 + 0.5, height: ph, fill: '#22c55e', opacity: 0.07 }}, svgEq);
    }} else {{
      el('rect', {{ x: sx(k), y: pad.t, width: pw / 69 + 0.5, height: ph, fill: '#f85149', opacity: 0.06 }}, svgEq);
    }}
  }}

  for (let yv = Math.ceil(yMin * 5) / 5; yv <= yMax + 0.01; yv += 0.2) {{
    const y = sy(yv);
    const is0 = Math.abs(yv) < 0.01;
    el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: is0 ? '#6e7681' : '#21262d', 'stroke-width': is0 ? 1.4 : 1, 'stroke-dasharray': is0 ? '5,4' : '' }}, svgEq);
    const t = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#8b949e', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgEq);
    t.textContent = (yv > 0 ? '+' : '') + yv.toFixed(1);
  }}
  for (let L = 0; L <= 34; L += 2) {{
    const x = sx(2 * L);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph, stroke: '#21262d', 'stroke-width': 0.8 }}, svgEq);
    const tx = el('text', {{ x: x, y: H - 14, fill: '#8b949e', 'font-size': 10.5, 'text-anchor': 'middle', 'font-family': 'monospace' }}, svgEq);
    tx.textContent = 'L' + L;
  }}
  const xl = el('text', {{ x: pad.l + pw / 2, y: H - 2, fill: '#6e7681', 'font-size': 10.5, 'text-anchor': 'middle' }}, svgEq);
  xl.textContent = 'Model Depth: 70 Matrices (Input Layer 0 → Output Layer 34 · Green shading = Semantic Physics > Surface Language)';

  const lp = arr => arr.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + sy(v).toFixed(1)).join(' ');
  el('path', {{ d: lp(c.diff_both), fill: 'none', stroke: '#8b949e', 'stroke-width': 1.8, 'stroke-dasharray': '5,4', opacity: 0.75 }}, svgEq);
  el('path', {{ d: lp(c.bread_en_fr), fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.2, opacity: 0.85 }}, svgEq);
  el('path', {{ d: lp(c.same_lang_diff_topic), fill: 'none', stroke: '#f85149', 'stroke-width': 3.0 }}, svgEq);
  el('path', {{ d: lp(c.same_phys_diff_lang), fill: 'none', stroke: '#22c55e', 'stroke-width': 3.4 }}, svgEq);

  if (hoverK >= 0) {{
    const x = sx(hoverK);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph, stroke: '#facc15', 'stroke-width': 1.6 }}, svgEq);
    el('circle', {{ cx: x, cy: sy(c.same_phys_diff_lang[hoverK]), r: 6, fill: '#22c55e', stroke: '#facc15', 'stroke-width': 2 }}, svgEq);
    el('circle', {{ cx: x, cy: sy(c.same_lang_diff_topic[hoverK]), r: 5.5, fill: '#f85149', stroke: '#0d1117', 'stroke-width': 1.5 }}, svgEq);
    el('circle', {{ cx: x, cy: sy(c.bread_en_fr[hoverK]), r: 4.5, fill: '#38bdf8', stroke: '#0d1117', 'stroke-width': 1.2 }}, svgEq);
  }}
}}

function renderLang() {{
  svgLang.innerHTML = '';
  const H = 290, ph = H - pad.t - pad.b;
  const pl = D.curves[curProb];
  const allV = [...pl.fr, ...pl.es, ...pl.ja, ...pl.zh];
  const yMin = Math.min(-0.2, Math.floor(Math.min(...allV) * 5) / 5 - 0.05);
  const yMax = Math.max(0.8, Math.ceil(Math.max(...allV) * 5) / 5 + 0.05);
  const sy = v => pad.t + ((yMax - v) / (yMax - yMin)) * ph;

  for (let yv = Math.ceil(yMin * 5) / 5; yv <= yMax + 0.01; yv += 0.2) {{
    const y = sy(yv);
    const is0 = Math.abs(yv) < 0.01;
    el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: is0 ? '#6e7681' : '#21262d', 'stroke-width': is0 ? 1.4 : 1 }}, svgLang);
    const t = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#8b949e', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgLang);
    t.textContent = (yv > 0 ? '+' : '') + yv.toFixed(1);
  }}
  for (let L = 0; L <= 34; L += 2) {{
    const x = sx(2 * L);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph, stroke: '#21262d', 'stroke-width': 0.8 }}, svgLang);
    const tx = el('text', {{ x: x, y: H - 14, fill: '#8b949e', 'font-size': 10.5, 'text-anchor': 'middle', 'font-family': 'monospace' }}, svgLang);
    tx.textContent = 'L' + L;
  }}
  const lp = arr => arr.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + sy(v).toFixed(1)).join(' ');
  const cols = {{ fr: '#38bdf8', es: '#22c55e', ja: '#f59e0b', zh: '#c084fc' }};
  for (const lg of ['fr', 'es', 'ja', 'zh']) {{
    el('path', {{ d: lp(pl[lg]), fill: 'none', stroke: cols[lg], 'stroke-width': 2.6 }}, svgLang);
  }}
  if (hoverK >= 0) {{
    const x = sx(hoverK);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph, stroke: '#facc15', 'stroke-width': 1.6 }}, svgLang);
    for (const lg of ['fr', 'es', 'ja', 'zh']) {{
      el('circle', {{ cx: x, cy: sy(pl[lg][hoverK]), r: 5, fill: cols[lg], stroke: '#0d1117', 'stroke-width': 1.4 }}, svgLang);
    }}
  }}
}}

function updateHover(k) {{
  hoverK = Math.max(0, Math.min(69, k));
  renderEq(); renderLang();
  const c = D.curves[curMode];
  const lbl = D.mat_labels[hoverK], full = D.mat_full[hoverK];
  const pV = c.same_phys_diff_lang[hoverK], lV = c.same_lang_diff_topic[hoverK], adv = pV - lV;
  document.getElementById('ro-eq-main').innerHTML = `<strong>${{lbl}}</strong> — ${{full}} · <strong style="color:${{adv>=0?'#4ade80':'#f87171'}}">${{adv>=0?'SEMANTIC PHYSICS DOMINATES':'SURFACE LANGUAGE DOMINATES'}}</strong>`;
  document.getElementById('ro-eq-vals').textContent = `SamePhys/DiffLang: ${{pV>=0?'+':''}}${{pV.toFixed(3)}} | SameLang/DiffTopic: ${{lV>=0?'+':''}}${{lV.toFixed(3)}} | Bread EN↔FR: ${{c.bread_en_fr[hoverK]>=0?'+':''}}${{c.bread_en_fr[hoverK].toFixed(3)}} | Adv: ${{adv>=0?'+':''}}${{adv.toFixed(3)}}`;

  const pl = D.curves[curProb];
  document.getElementById('ro-lang-main').innerHTML = `<strong>${{lbl}}</strong> — ${{full}} vs. English`;
  document.getElementById('ro-lang-vals').textContent = `FR: ${{pl.fr[hoverK]>=0?'+':''}}${{pl.fr[hoverK].toFixed(3)}} | ES: ${{pl.es[hoverK]>=0?'+':''}}${{pl.es[hoverK].toFixed(3)}} | JA: ${{pl.ja[hoverK]>=0?'+':''}}${{pl.ja[hoverK].toFixed(3)}} | ZH: ${{pl.zh[hoverK]>=0?'+':''}}${{pl.zh[hoverK].toFixed(3)}}`;
}}

for (const s of [svgEq, svgLang]) {{
  s.addEventListener('mousemove', e => {{
    const r = s.getBoundingClientRect();
    const k = Math.round(((((e.clientX - r.left) / r.width) * W) - pad.l) / pw * 69);
    updateHover(k);
  }});
}}
document.querySelectorAll('#mode-btns .btn').forEach(b => b.addEventListener('click', () => {{
  curMode = b.dataset.mode;
  document.querySelectorAll('#mode-btns .btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  renderEq(); if (hoverK >= 0) updateHover(hoverK);
}}));
document.querySelectorAll('#prob-btns .btn').forEach(b => b.addEventListener('click', () => {{
  curProb = b.dataset.prob;
  document.querySelectorAll('#prob-btns .btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  renderLang(); if (hoverK >= 0) updateHover(hoverK);
}}));

renderEq(); renderLang();
</script>
</body>
</html>
"""
    (OUT / 'multilang-viewer.html').write_text(page)
    print(f"Built multilang-viewer.html ({len(page):,} bytes)")


if __name__ == '__main__':
    main()
