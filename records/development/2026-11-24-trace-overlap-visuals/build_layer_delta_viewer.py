"""Build `layer-delta-viewer.html`: Pure Layer-Depth (70 Matrices: 0a → 34f) Delta & 22-Step Replay.

NO token X-axis! Every X position is one of the 70 weight matrices in path order
(`0a, 0f, 1a, 1f, ..., 34a, 34f` — Attention output & Feed-Forward down across all 35 layers),
aggregated across the whole response — directly matching Section 5.1 / 5.3 / Figure 4 of
`reports/how-the-path-edit-works.pdf`.

Chart 1: Exact State-After-Merge Delta `||c_bar - w_bar||` & Gap-over-Chance `G/C` from `state-overlap/recurrence.npz`.
Chart 2: Smooth 22-Step Training Replay (`Steps 0 -> 21`) on the exact same 70-matrix X-axis (`0a -> 34f`),
         showing which layers lift from RED (wrong side) to GREEN (correct side) as training progresses.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_interactive_viewer import read_gguf_tokens

OUT = Path(__file__).resolve().parent
STATE_OV = ROOT / 'studies/04-round-2-overlap/runs/state-overlap'
ART = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/artifact'
DECL = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/declaration.json'


def main() -> None:
    t0 = time.monotonic()

    # 1. Exact 3rd PDF `state-overlap` metrics across all 70 matrices (0a, 0f, ..., 34a, 34f)
    z_st = np.load(STATE_OV / 'recurrence.npz')
    gap = z_st['gap']            # (480, 70)
    chance = z_st['chance']      # (480, 70)
    halves = z_st['halves']      # (480, 70)
    shared = z_st['shared_part'] # (480, 70)
    n_places, n_mat = gap.shape
    assert n_mat == 70

    mat_labels = [f'{k // 2}{"a" if k % 2 == 0 else "f"}' for k in range(70)]
    mat_full = [f'Layer {k // 2} {"Attention (attn_out)" if k % 2 == 0 else "Feed-Forward (ffn_down)"}' for k in range(70)]

    sections = {
        'whole':   ('Whole Response (all 480 places)', 0, n_places),
        'fork':    ('Descent Fork (places 142–313)', 142, 314),
        'opening': ('Opening (places 0–141)', 0, 142),
        'climb':   ('Climb (places 314–456)', 314, 457),
        'verdict': ('Verdict (places 457–479)', 457, n_places),
    }
    state_sections = {}
    for skey, (slabel, a, b) in sections.items():
        g_sl = gap[a:b, :]
        c_sl = chance[a:b, :]
        h_sl = halves[a:b, :]
        sp_sl = shared[a:b, :]
        rms_delta = np.sqrt(np.maximum(g_sl.mean(axis=0), 0.0))
        eff_delta = np.sqrt(np.maximum((sp_sl * sp_sl * g_sl).mean(axis=0), 0.0))
        gc_ratio = g_sl.sum(axis=0) / np.maximum(c_sl.sum(axis=0), 1e-18)
        sp_mean = sp_sl.mean(axis=0)
        halves_med = np.median(h_sl, axis=0)
        state_sections[skey] = dict(
            label=slabel,
            rms_delta=[round(float(x), 4) for x in rms_delta],
            eff_delta=[round(float(x), 4) for x in eff_delta],
            gc_ratio=[round(float(x), 3) for x in gc_ratio],
            shared_part=[round(float(x), 3) for x in sp_mean],
            halves_cos=[round(float(x), 3) for x in halves_med],
        )

    # 2. Exact 22-Step Replay (Steps 0..21) across the exact same 70 matrices (merges 3*L+0, 3*L+1)
    decl = json.loads(DECL.read_text())
    ref_turns = np.load(ROOT / decl['reference_turns']['record'], mmap_mode='r')
    g_sq = np.load(ART / 'g_sq.npy')
    g_norm = np.sqrt(np.maximum(g_sq, 1e-18))
    c_gap = np.load(ART / 'c_gap.npy')
    v_pool_g = np.load(ART / 'v_pool_g.npy')
    g_hat = np.load(ART / 'g_hat.npy')
    alpha = np.load(ART / 'alpha.npy')
    valid = np.sum(g_hat * g_hat, axis=-1) > 0.5
    rho = np.where(valid, np.maximum(1.0 - (c_gap + v_pool_g) / np.where(valid, g_sq, 1.0), 0.0), 0.0)
    rho[:172, :] = 0.0

    m70 = [3 * L + o for L in range(35) for o in (0, 1)]
    R, M = 560, 105
    w_sum = rho[172:, :].sum(axis=0)

    # Reference (expanded-004-h1) across the 70 matrices (both signed score AND RMS Delta |Δ|!)
    ref_proj = np.einsum('imd,imd->im', np.asarray(ref_turns, dtype=np.float64), g_hat)
    ref_sp = ref_proj - alpha
    ref_u = np.clip(1.0 - 2.0 * ref_sp / g_norm, -3.0, 3.0)
    ref_by_m = np.where(w_sum > 1e-9, (rho[172:, :] * ref_u[172:, :]).sum(axis=0) / np.maximum(w_sum, 1e-9), 0.0)
    ref_rms_m = np.sqrt(np.where(w_sum > 1e-9, (rho[172:, :] * (ref_sp[172:, :] ** 2)).sum(axis=0) / np.maximum(w_sum, 1e-9), 0.0))
    ref_m70 = [round(float(x), 4) for x in ref_by_m[m70]]
    ref_rms_m70 = [round(float(x), 4) for x in ref_rms_m[m70]]

    # Decode step outputs via GGUF vocab
    sub_ckpt = ROOT / 'studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint/state.json'
    vocab = read_gguf_tokens(ROOT / json.loads(sub_ckpt.read_text())['base_identity']['file'])

    v2_loop = ROOT / 'studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/loop'
    c1_loop = ROOT / 'studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-cont1/loop'
    step_dirs = [(s, 'Stage A', v2_loop / str(s)) for s in range(12)] + [
        (11 + s, 'cont1 (unanchored)', c1_loop / str(s)) for s in range(1, 11)
    ]
    step_tags = {
        0: ('Stock Baseline · WRONG', '#f85149'),
        3: ('★ FIRST FLIP → 91 J / YES', '#3fb950'),
        4: ('★ PEAK SIGNAL (−81.3% L_sig)', '#38bdf8'),
        7: ('★ GLOBAL BEST L_sig + L_O', '#22c55e'),
        8: ('Momentary Relapse', '#f97316'),
        9: ('Recovered → 91 J / YES', '#3fb950'),
        11: ('End of Stage A', '#38bdf8'),
        13: ('cont1 · Exact 91 J / 20 J / YES', '#3fb950'),
        14: ('⚠ Unanchored Drift (L_O 15×)', '#f97316'),
        18: ('⚠ Peak Drift (Early-Layer Collapse)', '#f85149'),
    }

    frames = []
    for cum_s, phase_name, sdir in step_dirs:
        lm = np.load(sdir / 'diagnostics/loss-maps.npz')
        meas = json.loads((sdir / 'measurement.json').read_text())
        sdiag = json.loads((sdir / 'subspace-diagnostics.json').read_text())
        ans_j = json.loads((sdir / 'answer.json').read_text())
        pairs_s, sproj_s = lm['pairs'], lm['signed_projection']

        sp_ref = np.zeros((R, M), dtype=np.float64)
        cnt_ref = np.zeros(R, dtype=np.float64)
        np.add.at(sp_ref, pairs_s[:, 0], sproj_s)
        np.add.at(cnt_ref, pairs_s[:, 0], 1.0)
        sp_ref /= np.maximum(cnt_ref[:, None], 1.0)
        u_s = np.clip(1.0 - 2.0 * sp_ref / g_norm, -3.0, 3.0)

        by_m = np.where(w_sum > 1e-9, (rho[172:, :] * u_s[172:, :]).sum(axis=0) / np.maximum(w_sum, 1e-9), 0.0)
        # Also per-matrix RMS residual delta (how much error remains at each matrix across the whole response!)
        rms_res_m = np.sqrt(np.where(w_sum > 1e-9, (rho[172:, :] * (sp_ref[172:, :] ** 2)).sum(axis=0) / np.maximum(w_sum, 1e-9), 0.0))

        b70 = by_m[m70]
        r70 = rms_res_m[m70]

        toks_s = ans_j['tokens']
        txt_s = ''.join(vocab[t].replace('\u2581', ' ') for t in toks_s).replace('<turn|>', '')
        av_m = re.findall(r'Available energy\s*=\s*([^\n;]+)', txt_s)
        rq_m = re.findall(r'Required energy\s*=\s*([^\n;]+)', txt_s)
        vd_m = re.findall(r'Verdict\s*=\s*(YES|NO)', txt_s)
        avail_s = av_m[-1].strip()[:22] if av_m else '?'
        req_s = rq_m[-1].strip()[:22] if rq_m else '?'
        verd_s = vd_m[-1].strip() if vd_m else '?'
        is_exact = ('91' in avail_s) and ('20' in req_s) and (verd_s == 'YES')
        is_91 = ('91' in avail_s) and (verd_s == 'YES')

        if cum_s in step_tags:
            tag_txt, tag_col = step_tags[cum_s]
        elif is_exact:
            tag_txt, tag_col = 'Exact 91 J / 20 J / YES', '#3fb950'
        elif is_91:
            tag_txt, tag_col = '91 J / YES (climb wording)', '#38bdf8'
        elif cum_s < 3:
            tag_txt, tag_col = 'Pre-flip (11 J / NO)', '#f87171'
        else:
            tag_txt, tag_col = 'Unanchored Drift (cont1)', '#f97316'

        l_sig_v = float(meas['objective'])
        l_o_v = float(sdiag['readonly_watchdog']['readonly_l_o_rms'])
        frames.append(dict(
            step=cum_s,
            phase=phase_name,
            tag=tag_txt,
            tag_color=tag_col,
            avail=avail_s,
            req=req_s,
            verdict=verd_s,
            is_exact=is_exact,
            l_sig=round(l_sig_v, 6),
            l_o=round(l_o_v, 6),
            l_sum=round(l_sig_v + l_o_v, 6),
            pos_count=int(np.sum(b70 > 0)),
            mean_score=round(float(b70.mean()), 4),
            scores=[round(float(x), 4) for x in b70],
            rms_err=[round(float(x), 4) for x in r70],
        ))

    # 3. Also load proportional-ratio/1 Stage A (Steps 0..10) so both training runs can be replayed side by side
    pr_loop = ROOT / 'studies/04-round-2-overlap/runs/proportional-ratio-stock-stage-a/loop'
    pr_frames = []
    pr_tags = {
        0: ('Stock Baseline · WRONG', '#f85149'),
        2: ('★ FIRST FLIP (Step 2!)', '#3fb950'),
        4: ('Relapse #1 (11 J / NO)', '#f97316'),
        5: ('★ PEAK FLAT TRACK (−72% L_amp)', '#38bdf8'),
        6: ('Wording Shift → L_amp 2.1× (91 J)', '#eab308'),
        7: ('Cycle Relapse (11 J / NO)', '#f85149'),
        8: ('★ CYCLE REPEAT OF STEP 5', '#38bdf8'),
        9: ('Cycle Repeat of Step 6 (91 J)', '#eab308'),
        10: ('Cycle Repeat of Step 7 (11 J)', '#f85149'),
    }
    for s in range(11):
        sdir = pr_loop / str(s)
        if not (sdir / 'diagnostics/loss-maps.npz').exists():
            continue
        lm = np.load(sdir / 'diagnostics/loss-maps.npz')
        meas = json.loads((sdir / 'measurement.json').read_text())
        pdiag = json.loads((sdir / 'proportional-diagnostics.json').read_text()) if (sdir / 'proportional-diagnostics.json').exists() else {}
        ans_j = json.loads((sdir / 'answer.json').read_text())
        pairs_s, sproj_s = lm['pairs'], lm['signed_projection']

        sp_ref = np.zeros((R, M), dtype=np.float64)
        cnt_ref = np.zeros(R, dtype=np.float64)
        np.add.at(sp_ref, pairs_s[:, 0], sproj_s)
        np.add.at(cnt_ref, pairs_s[:, 0], 1.0)
        sp_ref /= np.maximum(cnt_ref[:, None], 1.0)
        u_s = np.clip(1.0 - 2.0 * sp_ref / g_norm, -3.0, 3.0)

        by_m = np.where(w_sum > 1e-9, (rho[172:, :] * u_s[172:, :]).sum(axis=0) / np.maximum(w_sum, 1e-9), 0.0)
        rms_res_m = np.sqrt(np.where(w_sum > 1e-9, (rho[172:, :] * (sp_ref[172:, :] ** 2)).sum(axis=0) / np.maximum(w_sum, 1e-9), 0.0))
        b70, r70 = by_m[m70], rms_res_m[m70]

        toks_s = ans_j['tokens']
        txt_s = ''.join(vocab[t].replace('\u2581', ' ') for t in toks_s).replace('<turn|>', '')
        av_m = re.findall(r'Available energy\s*=\s*([^\n;]+)', txt_s)
        rq_m = re.findall(r'Required energy\s*=\s*([^\n;]+)', txt_s)
        vd_m = re.findall(r'Verdict\s*=\s*(YES|NO)', txt_s)
        avail_s = av_m[-1].strip()[:22] if av_m else '?'
        req_s = rq_m[-1].strip()[:22] if rq_m else '?'
        verd_s = vd_m[-1].strip() if vd_m else '?'
        is_exact = ('91' in avail_s) and ('20' in req_s) and (verd_s == 'YES')
        tag_txt, tag_col = pr_tags.get(s, ('Exact 91 J / 20 J / YES', '#3fb950') if is_exact else ('Pre-flip (11 J / NO)', '#f87171'))
        l_prop_v = float(meas['objective'])
        l_o_v = float(pdiag.get('readonly_watchdog', {}).get('readonly_l_o_rms', 0.0))
        pr_frames.append(dict(
            step=s, phase='proportional-ratio/1', tag=tag_txt, tag_color=tag_col,
            avail=avail_s, req=req_s, verdict=verd_s, is_exact=is_exact,
            l_sig=round(l_prop_v, 6), l_o=round(l_o_v, 6), l_sum=round(l_prop_v + l_o_v, 6),
            pos_count=int(np.sum(b70 > 0)), mean_score=round(float(b70.mean()), 4),
            scores=[round(float(x), 4) for x in b70], rms_err=[round(float(x), 4) for x in r70],
        ))

    # 4. Token-Free 60-Answer Input->Output Influence Curves (ZERO Tokens, ZERO DTW!)
    io_path = OUT / 'io_influence_60.json'
    io_data = json.loads(io_path.read_text()) if io_path.exists() else None
    dry_path = OUT / 'dry_run_70mat.json'
    dry_data = json.loads(dry_path.read_text()) if dry_path.exists() else None
    p1_path = OUT / 'pass1_live.json'
    p1_data = json.loads(p1_path.read_text()) if p1_path.exists() else None
    p2_path = OUT / 'pass2_live.json'
    p2_data = json.loads(p2_path.read_text()) if p2_path.exists() else None
    iter1_path = OUT / 'iter1_live.json'
    iter1_data = json.loads(iter1_path.read_text()) if iter1_path.exists() else None

    def load_fresh_eval(run_name: str):
        ep = ROOT / 'studies/04-round-2-overlap/runs' / run_name / 'fresh-evaluation.json'
        if not ep.exists():
            return None
        raw = json.loads(ep.read_text())
        return dict(
            fitted_half0=raw['computational_trace']['fitted_half0'],
            unseen_half1=raw['computational_trace']['unseen_half1'],
            physics_fitted=raw['descriptive_physics_audit']['fitted_half0'],
            physics_unseen=raw['descriptive_physics_audit']['unseen_half1'],
        )

    p1_fresh = load_fresh_eval('io-influence-path-pass1')
    p2_fresh = load_fresh_eval('io-influence-path-pass2')
    iter1_fresh = load_fresh_eval('io-influence-path-iter1')
    iter2_fresh = load_fresh_eval('io-influence-path-iter2')
    iter3_fresh = load_fresh_eval('io-influence-path-iter3')

    payload = dict(
        mat_labels=mat_labels,
        mat_full=mat_full,
        state_sections=state_sections,
        ref_m70=ref_m70,
        ref_rms_m70=ref_rms_m70,
        frames=frames,
        pr_frames=pr_frames,
        io=io_data,
        dry=dry_data,
        pass1=p1_data,
        pass1_fresh=p1_fresh,
        pass2=p2_data,
        pass2_fresh=p2_fresh,
        iter1=iter1_data,
        iter1_fresh=iter1_fresh,
        iter2_fresh=iter2_fresh,
        iter3_fresh=iter3_fresh,
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Layer-Depth Delta (0a → 34f, No Token X-Axis) — 3rd PDF State Gap &amp; 22-Step Replay</title>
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
  .nav-btn {{
    background: #161b22; color: #c9d1d9; border: 1px solid #30363d; border-radius: 7px;
    padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; text-decoration: none;
  }}
  .nav-btn:hover {{ background: #21262d; color: #fff; }}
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
  .btn {{
    background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 7px;
    padding: 5px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .btn:hover {{ background: #30363d; }}
  .btn.active {{ background: #1f6feb; border-color: #58a6ff; color: #fff; }}
  .play-btn {{
    background: #238636; color: #fff; border: 1px solid #2ea043; border-radius: 8px;
    padding: 6px 14px; font-size: 13px; font-weight: 700; cursor: pointer;
  }}
  .play-btn:hover {{ background: #2ea043; }}
  .play-btn.playing {{ background: #d97706; border-color: #f59e0b; }}
  .slider {{ flex: 1; min-width: 180px; accent-color: #38bdf8; cursor: pointer; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; color: #fff; }}
  .metrics {{
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    color: #c9d1d9; margin: 6px 0 8px;
  }}
  .svg-wrap {{
    background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 4px;
  }}
  svg {{ width: 100%; height: auto; display: block; }}
  .readout {{
    margin-top: 8px; padding: 8px 12px; background: #0d1117; border: 1px solid #30363d;
    border-radius: 8px; font-size: 12.5px; display: flex; flex-wrap: wrap;
    justify-content: space-between; gap: 10px;
  }}
  .readout-mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #93c5fd; }}
</style>
</head>
<body>
  <div class="top-bar">
    <div>
      <h1>Computation by Layer Depth (70 Matrices: <code>0a → 34f</code> · ZERO Token X-Axis)</h1>
      <div class="sub">X-axis = every Attention (<code>a</code>) &amp; Feed-Forward (<code>f</code>) matrix from Input (Layer 0) to Output (Layer 34), aggregated across the whole response — directly from Section 5 of <code>how-the-path-edit-works.pdf</code>.</div>
    </div>
    <div class="ctrl-row">
      <a class="nav-btn" href="viewer.html">← 3D Token/Drift Replay</a>
      <a class="nav-btn" href="clean-viewer.html">Single Clean Answer</a>
      <a class="nav-btn" href="trace-lines.html" style="border-color:#58a6ff;">Traces: before / after retraining</a>
    </div>
  </div>

  <!-- CHART 1 (NEW TOP): TOKEN-FREE INPUT->OUTPUT WEIGHT INFLUENCE ACROSS ALL 70 MATRICES (ZERO TOKENS, ZERO DTW!) -->
  <section class="panel" style="border-color:#2ea043;">
    <div class="panel-head">
      <div>
        <div class="panel-title">1. Token-Free Input→Output Weight Influence Across All 70 Matrices (<code>0a → 34f</code> · ZERO Tokens · ZERO DTW)</div>
        <div class="sub">Pure relationship of what each matrix's weights <code>W_k</code> do to the incoming signal across all 60 original answers (30 Correct vs 30 Wrong) — no token matching, no reference wording.</div>
      </div>
      <div class="ctrl-row" id="dry-sub-btns">
        <span style="font-size:11px; color:#8b949e;">View:</span>
        <button class="btn active" data-dsub="rms">RMS Before → After</button>
        <button class="btn" data-dsub="ratio">Proportional Ratio (After / Before)</button>
        <button class="btn" data-dsub="pct">% Closed &amp; dW/W Effort</button>
      </div>
      <div class="ctrl-row" id="io-filter-btns" style="display:none;">
        <span style="font-size:11px; color:#8b949e;">Length Control:</span>
        <button class="btn active" data-iof="first_250">First 250 Steps (Length-Free)</button>
        <button class="btn" data-iof="len_resid">Length-Residualized</button>
        <button class="btn" data-iof="raw">Raw Whole Response</button>
      </div>
    </div>
    <div class="ctrl-row" id="io-mode-btns" style="margin-bottom:8px;">
      <button class="btn" id="btn-iter3-fresh" data-iom="iter3_fresh" style="border-color:#f472b6; display:{'inline-block' if iter3_fresh else 'none'};">★ Iter 3 FRESH GEN (Pass 4 · Unseen Half 1)</button>
      <button class="btn" id="btn-iter2-fresh" data-iom="iter2_fresh" style="border-color:#fb923c; display:{'inline-block' if iter2_fresh else 'none'};">Iter 2 FRESH GEN (Pass 5 · Unseen Half 1)</button>
      <button class="btn" id="btn-iter1-fresh" data-iom="iter1_fresh" style="border-color:#22c55e; display:{'inline-block' if iter1_fresh else 'none'};">★ Iter 1 FRESH GEN (η=0.297 · Unseen Half 1)</button>
      <button class="btn" id="btn-iter1" data-iom="iter1" style="border-color:#facc15;">★ LIVE Iter 1 (η=0.297 Multi-Pass)</button>
      <button class="btn" id="btn-pass2-fresh" data-iom="pass2_fresh" style="border-color:#a855f7; display:{'inline-block' if p2_fresh else 'none'};">Pass 2 FRESH GEN (0.481× · lr=1.0)</button>
      <button class="btn" id="btn-pass2" data-iom="pass2" style="border-color:#22c55e;">Pass 2 Build (69/70)</button>
      <button class="btn" id="btn-pass1-fresh" data-iom="pass1_fresh" style="border-color:#38bdf8;">Pass 1 FRESH GEN (Unseen 0.684×)</button>
      <button class="btn" id="btn-pass1" data-iom="pass1" style="border-color:#2ea043;">Pass 1 Build (69/70)</button>
      <button class="btn active" data-iom="dry_run">70-Mat Dry Run</button>
      <button class="btn" data-iom="io_cos">Layer Transfer cos(T_k−1, T_k) [31.0×]</button>
      <button class="btn" data-iom="log_gain">I/O Log-Gain [27.5×]</button>
      <button class="btn" data-iom="mean_turn">Zero-DTW Mean Turn [70/70]</button>
      <button class="btn" data-iom="innovation">3rd-PDF New vs Inherited</button>
      <button class="btn" data-iom="turn_mag">Turn Strength ||T_k||</button>
    </div>
    <div class="metrics">
      <span id="io-m-left"><strong>Layer-to-Layer Input→Output Influence Transfer cos(T_k−1, T_k)</strong> · First 250 Steps</span>
      <span id="io-m-right">Median G/C: — | Max G/C: — | Matrices &gt; 2× chance: —</span>
    </div>
    <div class="svg-wrap">
      <svg id="svg-io" viewBox="0 0 1320 320" preserveAspectRatio="xMidYMid meet" style="cursor:crosshair;"></svg>
    </div>
    <div class="readout">
      <span id="ro-io-main">Hover any matrix (<code>0a → 34f</code>) to inspect exact Correct vs Wrong input→output influence and Gap/Chance separation (synced across all 3 charts).</span>
      <span class="readout-mono" id="ro-io-vals">Matrix: — | Correct 30: — | Wrong 30: — | Gap/Chance: —</span>
    </div>
  </section>

  <!-- CHART 2: 3rd PDF EXACT STATE-AFTER-MERGE DELTA ACROSS ALL 70 MATRICES -->
  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="panel-title">2. State-After-Merge Delta (<code>Δd_k = ||c̄_k − w̄_k||</code>) &amp; Gap/Chance Across All 70 Matrices (<code>0a → 34f</code>)</div>
        <div class="sub">Cyan line = RMS state delta <code>||c̄ − w̄||</code> · Amber line = Gap / Chance ratio (from 3rd PDF <code>state-overlap</code>)</div>
      </div>
      <div class="ctrl-row" id="sec-btns">
        <button class="btn active" data-sec="whole">Whole Response</button>
        <button class="btn" data-sec="fork">Descent Fork</button>
        <button class="btn" data-sec="opening">Opening</button>
        <button class="btn" data-sec="climb">Climb</button>
        <button class="btn" data-sec="verdict">Verdict</button>
      </div>
    </div>
    <div class="svg-wrap">
      <svg id="svg-state" viewBox="0 0 1320 310" preserveAspectRatio="xMidYMid meet" style="cursor:crosshair;"></svg>
    </div>
    <div class="readout">
      <span id="ro-state-main">Hover any matrix (<code>0a → 34f</code>) to inspect its exact state delta <code>Δd_k</code>, Gap/Chance ratio, and Attention vs. FFN contribution.</span>
      <span class="readout-mono" id="ro-state-vals">Matrix: — | RMS Δd: — | Gap/Chance: — | Shared σ: — | Halves cos: —</span>
    </div>
  </section>

  <!-- CHART 3: TRAINING REPLAY ON THE EXACT SAME 70-MATRIX LAYER X-AXIS -->
  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="panel-title">3. Training Replay Across All 70 Matrices (<code>0a → 34f</code> · Green = Correct Side, Red = Wrong Side)</div>
        <div class="sub">Compare <code>subspace-signal/2</code> (Steps 0–21) vs <code>proportional-ratio/1</code> (Steps 0–10, showing the 3-step token-wording limit cycle at Steps 5/8 → 6/9 → 7/10).</div>
      </div>
      <div class="ctrl-row">
        <button class="btn run-btn active" data-run="sub">subspace-signal/2 (0–21)</button>
        <button class="btn run-btn" data-run="pr">proportional-ratio/1 (0–10 cycle)</button>
        <span class="badge" id="step-badge" style="background:#f85149;">Step 0 / 21 · Stock Baseline</span>
      </div>
    </div>

    <div class="ctrl-row" style="margin-bottom:6px;">
      <button class="play-btn" id="btn-play">▶ Play Layer Replay</button>
      <button class="btn" id="btn-prev">⏮</button>
      <button class="btn" id="btn-next">⏭</button>
      <input class="slider" id="step-slider" type="range" min="0" max="21" step="1" value="0">
      <span style="font-size:11.5px; color:#8b949e;">Speed:</span>
      <button class="btn spd-btn" data-spd="0.5">0.5×</button>
      <button class="btn spd-btn active" data-spd="1">1×</button>
      <button class="btn spd-btn" data-spd="2">2×</button>
      <span style="font-size:11.5px; color:#8b949e; margin-left:6px;">Metric:</span>
      <button class="btn ymode-btn active" data-ym="scores">Signed Direction (+ Correct / − Wrong)</button>
      <button class="btn ymode-btn" data-ym="rms_err">Remaining RMS Delta |Δ|</button>
      <button class="btn ymode-btn" data-ym="ratio">Proportionality Ratio (Step / Stock)</button>
    </div>

    <div class="metrics">
      <span id="m-left"><strong>Step 0 (Stage A)</strong> · Avail=11 J | Req=20 J | Verdict=NO · <strong>0 / 70 matrices green</strong></span>
      <span id="m-right">L_sig: 0.002103 | L_O: 0.001504 | Layer mean: -0.626</span>
    </div>

    <div class="ctrl-row" style="margin-bottom:8px;">
      <span style="font-size:11px; color:#8b949e;">Jump:</span>
      <button class="btn jump-btn active" data-step="0">0 · Stock (0/70 green)</button>
      <button class="btn jump-btn" data-step="3">3 · ★ FLIP (70/70 green)</button>
      <button class="btn jump-btn" data-step="4">4 · ★ Peak (+0.93)</button>
      <button class="btn jump-btn" data-step="7">7 · ★ Best Stop</button>
      <button class="btn jump-btn" data-step="8">8 · Relapse</button>
      <button class="btn jump-btn" data-step="13">13 · cont1 Exact</button>
      <button class="btn jump-btn" data-step="18">18 · Early-Layer Collapse</button>
    </div>

    <div class="svg-wrap">
      <svg id="svg-replay" viewBox="0 0 1320 330" preserveAspectRatio="xMidYMid meet" style="cursor:crosshair;"></svg>
    </div>
    <div class="readout">
      <span id="ro-rep-main">Hover any matrix (<code>0a → 34f</code>) to compare Reference vs. Active Step vs. Stock at that exact layer (synced with Chart 1 above).</span>
      <span class="readout-mono" id="ro-rep-vals">Matrix: — | Ref: — | Step 0 (Stock): — | Active Step: —</span>
    </div>
  </section>

<script>
const D = {json.dumps(payload)};
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) {{
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  parent.appendChild(n);
  return n;
}}

const W = 1320;
const pad = {{ l: 64, r: 64, t: 30, b: 42 }};
const pw = W - pad.l - pad.r;
const sx = k => pad.l + (k / 69) * pw;

let curSec = 'whole';
let curRun = 'sub'; // 'sub' | 'pr'
let curStep = 0;
let yMode = 'scores'; // 'scores' | 'rms_err' | 'ratio'
const FRESH = {{
  iter3_fresh: [D.iter3_fresh, 'Iter 3 (Projected Local c_mean · Pass 4)'],
  iter2_fresh: [D.iter2_fresh, 'Iter 2 (Stay-Ceiling · Pass 5)'],
  iter1_fresh: [D.iter1_fresh, 'Iter 1 (η=0.297 Multi-Pass)'],
  pass2_fresh: [D.pass2_fresh, 'Pass 2 (L_diff + C-Anchor)'],
  pass1_fresh: [D.pass1_fresh, 'Pass 1'],
}};
let ioMode = D.iter3_fresh ? 'iter3_fresh' : D.iter1_fresh ? 'iter1_fresh' : ((D.iter1 && D.iter1.matrices && D.iter1.matrices.length > 0) ? 'iter1' : (D.pass2_fresh ? 'pass2_fresh' : 'dry_run'));
let drySub = 'rms'; // 'rms' | 'ratio' | 'pct'
let ioFilter = 'first_250'; // 'first_250' | 'len_resid' | 'raw'
document.querySelectorAll('#io-mode-btns .btn').forEach(x => x.classList.toggle('active', x.dataset.iom === ioMode));
const activeFrames = () => (curRun === 'pr' && D.pr_frames && D.pr_frames.length) ? D.pr_frames : D.frames;
let curArr = activeFrames()[0].scores.slice();
let hoverK = -1;
let isPlaying = false, playSpeed = 1.0, animRaf = null, animStartTs = 0, animFromStep = 0;

// ==================== CHART 0 (TOP): TOKEN-FREE INPUT->OUTPUT INFLUENCE ====================
const svgIO = document.getElementById('svg-io');
const H0 = 320, ph0 = H0 - pad.t - pad.b;

function renderChartIO() {{
  svgIO.innerHTML = '';
  if (!D.io) return;
  const isFreshView = ioMode in FRESH;
  const isBuildView = (ioMode === 'dry_run' || ioMode === 'pass1' || ioMode === 'pass2' || ioMode === 'iter1');
  const isRunView = isFreshView || isBuildView;
  const fltLabel = ioFilter === 'first_250' ? 'First 250 Steps (Length-Free)' : (ioFilter === 'len_resid' ? 'Length-Residualized' : 'Raw Whole Response');
  document.getElementById('dry-sub-btns').style.display = isBuildView ? 'flex' : 'none';
  document.getElementById('io-filter-btns').style.display = isRunView ? 'none' : 'flex';
  document.getElementById('io-filter-btns').style.opacity = ioMode === 'innovation' ? '0.35' : '1.0';

  for (let L = 0; L < 35; L++) {{
    if (L % 2 === 1) {{
      el('rect', {{ x: sx(2 * L) - pw / 138, y: pad.t, width: (pw / 69) * 2, height: ph0, fill: '#161b22', opacity: 0.55 }}, svgIO);
    }}
  }}
  // Highlight Gemma-4 shared KV handoff (L14) and L30/L34 readout + L9-23 core band
  if (ioMode === 'innovation' || isRunView) {{
    el('rect', {{ x: sx(0) - 4, y: pad.t, width: sx(17) - sx(0) + 8, height: ph0, fill: '#f85149', opacity: 0.11 }}, svgIO);
    el('rect', {{ x: sx(19) - 4, y: pad.t, width: sx(47) - sx(19) + 8, height: ph0, fill: '#38bdf8', opacity: 0.09 }}, svgIO);
  }} else {{
    el('rect', {{ x: sx(27.5), y: pad.t, width: (pw / 69) * 2, height: ph0, fill: '#38bdf8', opacity: 0.11 }}, svgIO); // L14
    el('rect', {{ x: sx(35.5), y: pad.t, width: (pw / 69) * 2, height: ph0, fill: '#a855f7', opacity: 0.10 }}, svgIO); // L18
    el('rect', {{ x: sx(59.5), y: pad.t, width: (pw / 69) * 2, height: ph0, fill: '#f59e0b', opacity: 0.11 }}, svgIO); // L30
    el('rect', {{ x: sx(67.5), y: pad.t, width: (pw / 69) * 2, height: ph0, fill: '#f59e0b', opacity: 0.11 }}, svgIO); // L34
  }}

  for (let L = 0; L <= 34; L += 2) {{
    const x = sx(2 * L);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph0, stroke: '#21262d', 'stroke-width': 0.8 }}, svgIO);
    const tx = el('text', {{ x: x, y: H0 - 14, fill: '#8b949e', 'font-size': 10.5, 'text-anchor': 'middle', 'font-family': 'monospace' }}, svgIO);
    tx.textContent = 'L' + L;
  }}
  const xl = el('text', {{ x: pad.l + pw / 2, y: H0 - 2, fill: '#6e7681', 'font-size': 10.5, 'text-anchor': 'middle' }}, svgIO);
  xl.textContent = 'Model Depth: 70 Weight Matrices (0a → 34f · ZERO Token Axis · ZERO DTW Alignment)';

  if (isFreshView && FRESH[ioMode][0]) {{
    const [fObj, pName] = FRESH[ioMode];
    const u = fObj.unseen_half1;
    const f = fObj.fitted_half0;
    const pu = fObj.physics_unseen;
    const maxR = Math.max(0.05, ...u.before_rms_70.slice(1), ...u.after_rms_70.slice(1), ...u.corr_drift_70.slice(1)) * 1.15;
    const syR = v => pad.t + (1 - v / maxR) * ph0;
    for (let i = 0; i <= 4; i++) {{
      const frac = i / 4, y = pad.t + (1 - frac) * ph0;
      el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#21262d', 'stroke-width': 1 }}, svgIO);
      const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#93c5fd', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgIO);
      tl.textContent = (frac * maxR).toFixed(3);
    }}
    const tL = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#f87171', 'font-size': 11.5, 'font-weight': '700' }}, svgIO);
    tL.textContent = `--- Red Dashed = Stock UNSEEN Half 1 RMS · Bold Green = ${{pName}} Fresh-Gen UNSEEN RMS (${{u.attn_ffn_triangle_flips}}/35 flips)`;
    const tR = el('text', {{ x: W - pad.r, y: pad.t - 10, fill: '#38bdf8', 'font-size': 11.5, 'font-weight': '700', 'text-anchor': 'end' }}, svgIO);
    tR.textContent = `··· Cyan = Unseen Correct Per-Answer Drift (median ${{u.median_corr_drift_rms.toFixed(4)}})`;

    let bPath = '', aPath = '', cPath = '';
    for (let k = 1; k < 70; k++) {{
      const x = sx(k), yB = syR(u.before_rms_70[k]), yA = syR(u.after_rms_70[k]), yC = syR(u.corr_drift_70[k]);
      el('rect', {{
        x: x - 3.5, y: Math.min(yB, yA), width: 7.0, height: Math.max(1, Math.abs(yA - yB)),
        fill: yA > yB ? '#22c55e' : '#ef4444', opacity: 0.28, rx: 1.5
      }}, svgIO);
      bPath += (bPath ? ' L' : 'M') + x.toFixed(1) + ',' + yB.toFixed(1);
      aPath += (aPath ? ' L' : 'M') + x.toFixed(1) + ',' + yA.toFixed(1);
      cPath += (cPath ? ' L' : 'M') + x.toFixed(1) + ',' + yC.toFixed(1);
    }}
    if (bPath) el('path', {{ d: bPath, fill: 'none', stroke: '#f87171', 'stroke-width': 2.2, 'stroke-dasharray': '5,4', opacity: 0.90 }}, svgIO);
    if (cPath) el('path', {{ d: cPath, fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.0, 'stroke-dasharray': '2,3', opacity: 0.92 }}, svgIO);
    if (aPath) el('path', {{ d: aPath, fill: 'none', stroke: '#22c55e', 'stroke-width': 3.2 }}, svgIO);
    for (let k = 1; k < 70; k++) {{
      el('circle', {{ cx: sx(k), cy: syR(u.after_rms_70[k]), r: k % 2 === 0 ? 2.5 : 3.3, fill: '#22c55e', stroke: '#0d1117', 'stroke-width': 0.8 }}, svgIO);
    }}
    document.getElementById('io-m-left').innerHTML =
      `<strong>${{pName}} FRESH NATIVE FREE GENERATION (Strictly Unseen Half 1 · 15W + 15C)</strong> · <span style="color:#4ade80;">● COMPLETE</span>`;
    document.getElementById('io-m-right').textContent =
      `Unseen After/Before RMS: ${{u.median_after_over_before_rms.toFixed(3)}}× | Along: +${{u.median_wrong_towards_correct_turn.toFixed(3)}} | Flips: ${{u.attn_ffn_triangle_flips}}/35 | Unseen Correct Drift: ${{u.median_corr_drift_rms.toFixed(4)}} | Physics Unseen: ${{pu.wrong_repaired_complete}}/15 W fixed, ${{pu.correct_preserved_complete}}/15 C intact`;

    if (hoverK >= 1) {{
      const x = sx(hoverK);
      el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph0, stroke: '#facc15', 'stroke-width': 1.8 }}, svgIO);
      el('circle', {{ cx: x, cy: syR(u.before_rms_70[hoverK]), r: 5.5, fill: '#f87171', stroke: '#0d1117', 'stroke-width': 1.5 }}, svgIO);
      el('circle', {{ cx: x, cy: syR(u.after_rms_70[hoverK]), r: 6.5, fill: '#22c55e', stroke: '#facc15', 'stroke-width': 2.2 }}, svgIO);
      el('circle', {{ cx: x, cy: syR(u.corr_drift_70[hoverK]), r: 5.0, fill: '#38bdf8', stroke: '#0d1117', 'stroke-width': 1.4 }}, svgIO);
    }}
    return;
  }}

  if (isBuildView) {{
    const isIter = (ioMode === 'iter1');
    const isP2 = (ioMode === 'pass2');
    const isP1 = (ioMode === 'pass1' || isP2 || isIter);
    const src = isIter ? D.iter1 : (isP2 ? D.pass2 : (ioMode === 'pass1' ? D.pass1 : D.dry));
    const iterPassTag = (isIter && src && src.pass_idx) ? `Pass ${{src.pass_idx}}/${{src.max_passes || 6}} · η=${{(src.step_scale || 0.297).toFixed(3)}}` : 'Multi-Pass η=0.297';
    const iterJnatTxt = (isIter && src && Array.isArray(src.pass_history) && src.pass_history.length > 0)
      ? ' | J_nat: ' + src.pass_history.map(h => `P${{h.pass_idx}}:${{Number(h.j_nat).toFixed(2)}}`).join('→')
      : '';
    const runLabel = isIter
      ? `LIVE Iter 1 (${{iterPassTag}} · L_diff + Stock Anchor)`
      : (isP2
        ? 'Pass 2 (L_diff + C-Anchor · lr=1.0 · 0a→34f)'
        : (ioMode === 'pass1' ? 'Pass 1 (0a→34f Path-Order BF16 Model)' : 'Offline Dry Run (Independent per-matrix BF16)'));
    const mats = (src && src.matrices) ? src.matrices : [];
    const byPos = new Array(70).fill(null);
    mats.forEach(m => {{ if (m.position >= 0 && m.position < 70) byPos[m.position] = m; }});
    const doneCnt = mats.length;
    const isDone = src && (src.done || (!isIter && doneCnt >= 70));
    const phaseNote = (isIter && src && src.phase) ? ` [${{src.phase}}]` : '';
    const livePill = isDone
      ? `<span style="color:#4ade80;">● COMPLETE (${{doneCnt}}/70)</span>`
      : (doneCnt > 0
        ? `<span style="color:#fbbf24;">● LIVE ON GPU 0: ${{doneCnt}} / 70${{phaseNote}} (auto-refreshes 4s)</span>`
        : `<span style="color:#94a3b8;">● WAITING FOR ELI REVIEW / MATRIX 0a ON GPU 0${{phaseNote}} (auto-refreshes 4s)</span>`);

    // Compute median After/Before proportional RMS ratio & Attn->FFN triangle flips over completed layers!
    const ratios = mats.filter(m => m.ask_turn_rms > 1e-6).map(m => m.unseen_wrong_turn_rem_rms / m.ask_turn_rms);
    const medRatio = ratios.length ? ratios.slice().sort((a, b) => a - b)[Math.floor(ratios.length / 2)] : 1.0;
    let triFlips = 0, triPairs = 0;
    for (let L = 0; L < 35; L++) {{
      const ma = byPos[2 * L], mf = byPos[2 * L + 1];
      if (!ma || !mf) continue;
      triPairs++;
      const dBefore = mf.ask_turn_rms - ma.ask_turn_rms;
      const dAfter = mf.unseen_wrong_turn_rem_rms - ma.unseen_wrong_turn_rem_rms;
      if (dBefore !== 0 && dBefore * dAfter < 0) triFlips++;
    }}

    if (drySub === 'rms') {{
      const maxR = Math.max(0.05, ...mats.map(m => Math.max(m.ask_turn_rms, m.pre_wrong_turn_rem_rms || 0, m.unseen_wrong_turn_rem_rms, m.unseen_corr_turn_rms))) * 1.15;
      const syR = v => pad.t + (1 - v / maxR) * ph0;
      for (let i = 0; i <= 4; i++) {{
        const frac = i / 4, y = pad.t + (1 - frac) * ph0;
        el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#21262d', 'stroke-width': 1 }}, svgIO);
        const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#93c5fd', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgIO);
        tl.textContent = (frac * maxR).toFixed(3);
      }}
      const tL = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#f87171', 'font-size': 11.5, 'font-weight': '700' }}, svgIO);
      tL.textContent = isP1
        ? '--- Red = Stock BEFORE · ··· Amber = Arriving Pre-Edit · Bold Green = AFTER BF16 Edit Remaining RMS'
        : '--- Red Dashed = Stock BEFORE RMS ||σ·(c̄ − w̄)|| · Bold Green = AFTER BF16 Edit Remaining RMS (Unseen Wrong!)';
      const tR = el('text', {{ x: W - pad.r, y: pad.t - 10, fill: '#38bdf8', 'font-size': 11.5, 'font-weight': '700', 'text-anchor': 'end' }}, svgIO);
      tR.textContent = isP1
        ? '··· Cyan = Correct-Answer Drift RMS (must stay < 0.02!)'
        : '··· Cyan Dotted = Unseen Correct Drift RMS (Side Effect)';

      // Vertical drop bars from Before -> After so the loss reduction is unmistakable!
      let bPath = '', pPath = '', aPath = '', cPath = '';
      for (let k = 0; k < 70; k++) {{
        const m = byPos[k];
        if (!m) continue;
        const x = sx(k), yB = syR(m.ask_turn_rms), yA = syR(m.unseen_wrong_turn_rem_rms), yC = syR(m.unseen_corr_turn_rms);
        el('rect', {{
          x: x - 3.5, y: Math.min(yB, yA), width: 7.0, height: Math.max(1, Math.abs(yA - yB)),
          fill: yA > yB ? '#22c55e' : '#ef4444', opacity: 0.28, rx: 1.5
        }}, svgIO);
        bPath += (bPath ? ' L' : 'M') + x.toFixed(1) + ',' + yB.toFixed(1);
        if (isP1 && typeof m.pre_wrong_turn_rem_rms === 'number') {{
          pPath += (pPath ? ' L' : 'M') + x.toFixed(1) + ',' + syR(m.pre_wrong_turn_rem_rms).toFixed(1);
        }}
        aPath += (aPath ? ' L' : 'M') + x.toFixed(1) + ',' + yA.toFixed(1);
        cPath += (cPath ? ' L' : 'M') + x.toFixed(1) + ',' + yC.toFixed(1);
      }}
      if (bPath) el('path', {{ d: bPath, fill: 'none', stroke: '#f87171', 'stroke-width': 2.2, 'stroke-dasharray': '5,4', opacity: 0.90 }}, svgIO);
      if (pPath) el('path', {{ d: pPath, fill: 'none', stroke: '#fbbf24', 'stroke-width': 1.8, 'stroke-dasharray': '3,3', opacity: 0.85 }}, svgIO);
      if (cPath) el('path', {{ d: cPath, fill: 'none', stroke: '#38bdf8', 'stroke-width': 1.8, 'stroke-dasharray': '2,3', opacity: 0.85 }}, svgIO);
      if (aPath) el('path', {{ d: aPath, fill: 'none', stroke: '#22c55e', 'stroke-width': 3.2 }}, svgIO);
      for (let k = 0; k < 70; k++) {{
        const m = byPos[k];
        if (!m) continue;
        el('circle', {{ cx: sx(k), cy: syR(m.unseen_wrong_turn_rem_rms), r: k % 2 === 0 ? 2.5 : 3.3, fill: m.accepted ? '#22c55e' : '#94a3b8', stroke: '#0d1117', 'stroke-width': 0.8 }}, svgIO);
      }}
      if (doneCnt > 0 && doneCnt < 70) {{
        const fx = sx(doneCnt - 0.5);
        el('line', {{ x1: fx, y1: pad.t, x2: fx, y2: pad.t + ph0, stroke: '#fbbf24', 'stroke-width': 2.0, 'stroke-dasharray': '4,3' }}, svgIO);
      }}
      document.getElementById('io-m-left').innerHTML =
        `<strong>${{runLabel}} · RMS Before → After</strong> · ${{livePill}}`;
      document.getElementById('io-m-right').textContent = doneCnt > 0
        ? `Written: ${{src.accepted_matrices}}/${{doneCnt}} | Median After/Before: ${{medRatio.toFixed(3)}}× (−${{((1 - medRatio) * 100).toFixed(1)}}%) | Flips: ${{triFlips}}/${{triPairs}} | Correct Drift: ${{src.median_unseen_corr_drift.toFixed(5)}}${{iterJnatTxt}}`
        : (`Waiting for Reviewer 4-paper review → GPU 0 start…` + iterJnatTxt);

      if (hoverK >= 0 && byPos[hoverK]) {{
        const x = sx(hoverK), m = byPos[hoverK];
        el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph0, stroke: '#facc15', 'stroke-width': 1.8 }}, svgIO);
        el('circle', {{ cx: x, cy: syR(m.ask_turn_rms), r: 5.5, fill: '#f87171', stroke: '#0d1117', 'stroke-width': 1.5 }}, svgIO);
        el('circle', {{ cx: x, cy: syR(m.unseen_wrong_turn_rem_rms), r: 6.5, fill: '#22c55e', stroke: '#facc15', 'stroke-width': 2.2 }}, svgIO);
        el('circle', {{ cx: x, cy: syR(m.unseen_corr_turn_rms), r: 4.8, fill: '#38bdf8', stroke: '#0d1117', 'stroke-width': 1.4 }}, svgIO);
      }}
      return;
    }}

    if (drySub === 'ratio') {{
      const yMin = 0.0, yMax = 1.15;
      const syRat = v => pad.t + ((yMax - Math.min(yMax, Math.max(0, v))) / (yMax - yMin)) * ph0;
      for (const yv of [0.0, 0.25, 0.5, 0.75, 1.0]) {{
        const y = syRat(yv);
        el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: yv === 1.0 ? '#f87171' : '#21262d', 'stroke-width': yv === 1.0 ? 1.5 : 1, 'stroke-dasharray': yv === 1.0 ? '6,4' : '' }}, svgIO);
        const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#4ade80', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgIO);
        tl.textContent = yv.toFixed(2) + '×';
      }}
      const tL = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#4ade80', 'font-size': 11.5, 'font-weight': '700' }}, svgIO);
      tL.textContent = '● Bold Green = Remaining RMS / Stock RMS (1.00× = Stock · flat low line = clean proportional drop across all layers!)';
      const tR = el('text', {{ x: W - pad.r, y: pad.t - 10, fill: '#38bdf8', 'font-size': 11.5, 'font-weight': '700', 'text-anchor': 'end' }}, svgIO);
      tR.textContent = '● Cyan = Correct Drift / Stock RMS (lower = safer)';

      let rPath = '', crPath = '';
      for (let k = 0; k < 70; k++) {{
        const m = byPos[k];
        if (!m || m.ask_turn_rms <= 1e-6) continue;
        const rat = m.unseen_wrong_turn_rem_rms / m.ask_turn_rms;
        const crat = m.unseen_corr_turn_rms / m.ask_turn_rms;
        const x = sx(k), yR = syRat(rat), yCR = syRat(crat);
        el('rect', {{ x: x - 4.0, y: yR, width: 8.0, height: Math.max(1, pad.t + ph0 - yR), fill: '#22c55e', opacity: 0.25, rx: 1.5 }}, svgIO);
        rPath += (rPath ? ' L' : 'M') + x.toFixed(1) + ',' + yR.toFixed(1);
        crPath += (crPath ? ' L' : 'M') + x.toFixed(1) + ',' + yCR.toFixed(1);
      }}
      if (crPath) el('path', {{ d: crPath, fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.0, 'stroke-dasharray': '3,3' }}, svgIO);
      if (rPath) el('path', {{ d: rPath, fill: 'none', stroke: '#22c55e', 'stroke-width': 3.0 }}, svgIO);
      if (doneCnt > 0 && doneCnt < 70) {{
        const fx = sx(doneCnt - 0.5);
        el('line', {{ x1: fx, y1: pad.t, x2: fx, y2: pad.t + ph0, stroke: '#fbbf24', 'stroke-width': 2.0, 'stroke-dasharray': '4,3' }}, svgIO);
      }}
      document.getElementById('io-m-left').innerHTML =
        `<strong>${{runLabel}} · Proportional RMS Ratio (After / Before)</strong> · ${{livePill}}`;
      document.getElementById('io-m-right').textContent = doneCnt > 0
        ? `Median Ratio: ${{medRatio.toFixed(3)}}× (Stock = 1.000×) | Flips: ${{triFlips}}/${{triPairs}} | Median dW/W: ${{src.median_dw_over_w_pct.toFixed(3)}}%`
        : 'Pass 1 waiting for Reviewer 4-paper review → GPU 0 start…';

      if (hoverK >= 0 && byPos[hoverK] && byPos[hoverK].ask_turn_rms > 1e-6) {{
        const x = sx(hoverK), m = byPos[hoverK];
        el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph0, stroke: '#facc15', 'stroke-width': 1.8 }}, svgIO);
        el('circle', {{ cx: x, cy: syRat(m.unseen_wrong_turn_rem_rms / m.ask_turn_rms), r: 6.5, fill: '#22c55e', stroke: '#facc15', 'stroke-width': 2.2 }}, svgIO);
        el('circle', {{ cx: x, cy: syRat(m.unseen_corr_turn_rms / m.ask_turn_rms), r: 5.0, fill: '#38bdf8', stroke: '#0d1117', 'stroke-width': 1.5 }}, svgIO);
      }}
      return;
    }}

    // drySub === 'pct': % Closed + dW/W effort
    const tVals = mats.map(m => m.held_turn_closed_pct);
    const gVals = mats.map(m => m.held_gain_closed_pct);
    const dwVals = mats.map(m => m.dw_over_w_pct);
    const maxPct = Math.max(25, ...tVals, ...gVals, 0) * 1.15;
    const minPct = Math.min(0, ...tVals, ...gVals) * 1.1;
    const maxDW = Math.max(1.0, ...dwVals, 0) * 1.15;
    const syP = v => pad.t + ((maxPct - v) / Math.max(maxPct - minPct, 1e-6)) * ph0;
    const syDW = v => pad.t + (1 - v / maxDW) * ph0;

    for (let i = 0; i <= 4; i++) {{
      const frac = i / 4, y = pad.t + (1 - frac) * ph0;
      el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#21262d', 'stroke-width': 1 }}, svgIO);
      const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#4ade80', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgIO);
      tl.textContent = (minPct + frac * (maxPct - minPct)).toFixed(0) + '%';
      const tr = el('text', {{ x: W - pad.r + 8, y: y + 4, fill: '#f472b6', 'font-size': 10.5, 'text-anchor': 'start', 'font-family': 'monospace' }}, svgIO);
      tr.textContent = (frac * maxDW).toFixed(2) + '%';
    }}
    const y0 = syP(0);
    el('line', {{ x1: pad.l, y1: y0, x2: W - pad.r, y2: y0, stroke: '#6e7681', 'stroke-width': 1.4, 'stroke-dasharray': '5,4' }}, svgIO);

    const tL = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#4ade80', 'font-size': 11.5, 'font-weight': '700' }}, svgIO);
    tL.textContent = '■ Green Bars = Held-Out Turn Gap Closed (%) · Cyan Line = Log-Gain Closed (%) [Native BF16]';
    const tR = el('text', {{ x: W - pad.r, y: pad.t - 10, fill: '#f472b6', 'font-size': 11.5, 'font-weight': '700', 'text-anchor': 'end' }}, svgIO);
    tR.textContent = '● Pink Dashed = Weight Change dW/W (%) [vs a2-path 5–12%!]';

    let gPath = '', dwPath = '';
    for (let k = 0; k < 70; k++) {{
      const m = byPos[k];
      if (!m) continue;
      const v = m.held_turn_closed_pct;
      const yTop = v >= 0 ? syP(v) : y0;
      const hBar = Math.max(1, Math.abs(syP(v) - y0));
      el('rect', {{
        x: sx(k) - 4.5, y: yTop, width: 9.0, height: hBar,
        fill: m.accepted ? (v >= 0 ? '#22c55e' : '#f97316') : '#334155',
        opacity: m.accepted ? 0.72 : 0.25, rx: 1.5
      }}, svgIO);
      const gx = sx(k).toFixed(1), gy = syP(m.held_gain_closed_pct).toFixed(1), dwy = syDW(m.dw_over_w_pct).toFixed(1);
      gPath += (gPath ? ' L' : 'M') + gx + ',' + gy;
      dwPath += (dwPath ? ' L' : 'M') + gx + ',' + dwy;
      if (m.held_gain_closed_pct > 0.5) {{
        el('circle', {{ cx: sx(k), cy: syP(m.held_gain_closed_pct), r: 3.0, fill: '#38bdf8' }}, svgIO);
      }}
    }}
    if (gPath) el('path', {{ d: gPath, fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.0, opacity: 0.85 }}, svgIO);
    if (dwPath) el('path', {{ d: dwPath, fill: 'none', stroke: '#f472b6', 'stroke-width': 2.2, 'stroke-dasharray': '5,3', opacity: 0.92 }}, svgIO);
    if (doneCnt > 0 && doneCnt < 70) {{
      const fx = sx(doneCnt - 0.5);
      el('line', {{ x1: fx, y1: pad.t, x2: fx, y2: pad.t + ph0, stroke: '#fbbf24', 'stroke-width': 2.0, 'stroke-dasharray': '4,3' }}, svgIO);
    }}
    document.getElementById('io-m-left').innerHTML =
      `<strong>${{runLabel}}</strong> · ${{livePill}} · <strong>${{src ? src.accepted_matrices : 0}}/${{doneCnt}} written</strong>`;
    document.getElementById('io-m-right').textContent = src && doneCnt > 0
      ? `Median Turn Closed: ${{src.median_turn_closed_pct.toFixed(1)}}% | Gain Closed: ${{src.median_gain_closed_pct.toFixed(1)}}% | Median dW/W: ${{src.median_dw_over_w_pct.toFixed(3)}}% | Halves cos: ${{src.median_halves_cos.toFixed(3)}} | Correct Drift: ${{src.median_unseen_corr_drift.toFixed(5)}}`
      : 'Pass 1 waiting for Reviewer 4-paper review → GPU 0 start…';

    if (hoverK >= 0 && byPos[hoverK]) {{
      const x = sx(hoverK), m = byPos[hoverK];
      el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph0, stroke: '#facc15', 'stroke-width': 1.8 }}, svgIO);
      el('circle', {{ cx: x, cy: syP(m.held_turn_closed_pct), r: 6.0, fill: '#22c55e', stroke: '#facc15', 'stroke-width': 2.2 }}, svgIO);
      el('circle', {{ cx: x, cy: syDW(m.dw_over_w_pct), r: 5.5, fill: '#f472b6', stroke: '#0d1117', 'stroke-width': 1.6 }}, svgIO);
    }}
    return;
  }}

  if (ioMode === 'innovation') {{
    const inv = D.io.innovation;
    const maxV = Math.max(...inv.total_rms) * 1.15;
    const syV = v => pad.t + (1 - v / maxV) * ph0;
    const syR = v => pad.t + (1 - v) * ph0;
    for (let i = 0; i <= 4; i++) {{
      const frac = i / 4, y = pad.t + (1 - frac) * ph0;
      el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#21262d', 'stroke-width': 1 }}, svgIO);
      const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#38bdf8', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgIO);
      tl.textContent = (frac * maxV).toFixed(2);
      const tr = el('text', {{ x: W - pad.r + 8, y: y + 4, fill: '#f85149', 'font-size': 10.5, 'text-anchor': 'start', 'font-family': 'monospace' }}, svgIO);
      tr.textContent = (frac * 100).toFixed(0) + '%';
    }}
    const tL = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#38bdf8', 'font-size': 11.5, 'font-weight': '700' }}, svgIO);
    tL.textContent = '● Bright Cyan Bars/Line = Truly NEW Gap Created at Matrix k (11/12 top creators in L9–L23!) · Slate Dashed = Total ||σ·d_k||';
    const tR = el('text', {{ x: W - pad.r, y: pad.t - 10, fill: '#f85149', 'font-size': 11.5, 'font-weight': '700', 'text-anchor': 'end' }}, svgIO);
    tR.textContent = '■ Red Zone = a2-path L0–L8 Wall (5–12% dW/W) · Orange Dots = Inherited R² (%)';

    // Bars for NEW_rms (cyan for FFN, sky for Attn)
    inv.new_rms.forEach((v, k) => {{
      el('rect', {{
        x: sx(k) - 4.6, y: syV(v), width: 9.2, height: Math.max(1, pad.t + ph0 - syV(v)),
        fill: k % 2 === 1 ? '#22d3ee' : '#0284c7', opacity: k >= 19 && k <= 47 ? 0.65 : 0.35, rx: 1.5
      }}, svgIO);
    }});
    // Total RMS dashed slate
    el('path', {{
      d: inv.total_rms.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + syV(v).toFixed(1)).join(' '),
      fill: 'none', stroke: '#94a3b8', 'stroke-width': 2.0, 'stroke-dasharray': '5,4'
    }}, svgIO);
    // NEW RMS crisp cyan line
    el('path', {{
      d: inv.new_rms.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + syV(v).toFixed(1)).join(' '),
      fill: 'none', stroke: '#22d3ee', 'stroke-width': 2.8
    }}, svgIO);
    // Inherited R^2 amber dotted
    el('path', {{
      d: inv.inherited_r2.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + syR(v).toFixed(1)).join(' '),
      fill: 'none', stroke: '#f59e0b', 'stroke-width': 1.8, 'stroke-dasharray': '3,3', opacity: 0.85
    }}, svgIO);

    document.getElementById('io-m-left').innerHTML = '<strong>3rd-PDF State-Gap Innovation vs Inherited Carry</strong> · Red zone = <code>a2-path</code> wall (<code>0a–8f</code>) · Cyan zone = core creation band (<code>9f–23f</code>)';
    document.getElementById('io-m-right').textContent = 'Attn inherited R²: 75.8% | FFN inherited R²: 48.2% | Top NEW: 13f (98% new), 11f, 12f, 14a (99% new), 10f, 23f, 20f';

    if (hoverK >= 0) {{
      const x = sx(hoverK);
      el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph0, stroke: '#facc15', 'stroke-width': 1.8 }}, svgIO);
      el('circle', {{ cx: x, cy: syV(inv.new_rms[hoverK]), r: 6.5, fill: '#22d3ee', stroke: '#facc15', 'stroke-width': 2.5 }}, svgIO);
      el('circle', {{ cx: x, cy: syR(inv.inherited_r2[hoverK]), r: 5.0, fill: '#f59e0b', stroke: '#0d1117', 'stroke-width': 1.5 }}, svgIO);
    }}
    return;
  }}

  if (ioMode === 'mean_turn') {{
    const s = D.io.mean_turn[ioFilter];
    const maxGC = Math.max(4.0, ...s.gc) * 1.15;
    const maxR = Math.max(...s.rms_gap) * 1.15;
    const syGC = v => pad.t + (1 - v / maxGC) * ph0;
    const syR = v => pad.t + (1 - v / maxR) * ph0;
    const syCos = v => pad.t + (1 - Math.max(0, Math.min(1, v))) * ph0;

    for (let i = 0; i <= 4; i++) {{
      const frac = i / 4, y = pad.t + (1 - frac) * ph0;
      el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#21262d', 'stroke-width': 1 }}, svgIO);
      const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#f59e0b', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgIO);
      tl.textContent = (frac * maxGC).toFixed(1) + '×';
      const tr = el('text', {{ x: W - pad.r + 8, y: y + 4, fill: '#4ade80', 'font-size': 10.5, 'text-anchor': 'start', 'font-family': 'monospace' }}, svgIO);
      tr.textContent = (frac * 1.0).toFixed(2);
    }}
    // 2x chance line
    const y2x = syGC(2.0);
    el('line', {{ x1: pad.l, y1: y2x, x2: W - pad.r, y2: y2x, stroke: '#f59e0b', 'stroke-width': 1.3, 'stroke-dasharray': '5,4', opacity: 0.7 }}, svgIO);

    const tL = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#f59e0b', 'font-size': 11.5, 'font-weight': '700' }}, svgIO);
    tL.textContent = '■ Amber Bars = Zero-DTW Gap / Chance (ALL 70/70 > 2×!) · Cyan = RMS ||c̄ − w̄||';
    const tR = el('text', {{ x: W - pad.r, y: pad.t - 10, fill: '#4ade80', 'font-size': 11.5, 'font-weight': '700', 'text-anchor': 'end' }}, svgIO);
    tR.textContent = '● Green Line = Split-Half Cosine (median ' + s.median_hcos.toFixed(3) + ' — ZERO DTW!)';

    s.gc.forEach((v, k) => {{
      el('rect', {{
        x: sx(k) - 4.4, y: syGC(v), width: 8.8, height: Math.max(1, pad.t + ph0 - syGC(v)),
        fill: v > 2 ? '#f59e0b' : '#475569', opacity: v > 2 ? 0.50 : 0.25, rx: 1.5
      }}, svgIO);
    }});
    el('path', {{
      d: s.rms_gap.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + syR(v).toFixed(1)).join(' '),
      fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.2, opacity: 0.85
    }}, svgIO);
    el('path', {{
      d: s.half_cos.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + syCos(v).toFixed(1)).join(' '),
      fill: 'none', stroke: '#4ade80', 'stroke-width': 2.8
    }}, svgIO);

    document.getElementById('io-m-left').innerHTML = `<strong>Zero-DTW Response-Mean Turn mean_t(T_t,k)</strong> · ${{fltLabel}} · NO token indexing, NO wording template`;
    document.getElementById('io-m-right').textContent = `Median G/C: ${{s.median_gc.toFixed(2)}}× | Max G/C: ${{s.max_gc.toFixed(2)}}× | >2× chance: ${{s.mats_gt2}}/70 | Median half-cos: ${{s.median_hcos.toFixed(3)}}`;

    if (hoverK >= 0) {{
      const x = sx(hoverK);
      el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph0, stroke: '#facc15', 'stroke-width': 1.8 }}, svgIO);
      el('circle', {{ cx: x, cy: syGC(s.gc[hoverK]), r: 6.0, fill: '#f59e0b', stroke: '#facc15', 'stroke-width': 2.2 }}, svgIO);
      el('circle', {{ cx: x, cy: syCos(s.half_cos[hoverK]), r: 6.0, fill: '#4ade80', stroke: '#0d1117', 'stroke-width': 1.8 }}, svgIO);
    }}
    return;
  }}

  // Scalar I/O influence observables: io_cos | log_gain | turn_mag
  const s = D.io[ioMode][ioFilter];
  const titles = {{
    io_cos: 'Layer-to-Layer Influence Transfer cos(T_k−1, T_k) (1 scalar/matrix)',
    log_gain: 'Input→Output Scale Log-Gain log(|h_out| / |h_in|) (1 scalar/matrix)',
    turn_mag: 'Turn Strength ||T_k|| (1 scalar/matrix — note: raw is mostly response-length!)',
  }};
  const maxGC = Math.max(4.0, ...s.gc) * 1.15;
  const syGC = v => pad.t + (1 - v / maxGC) * ph0;
  const allVals = [...s.correct_mean, ...s.wrong_mean];
  const vMinRaw = Math.min(...allVals), vMaxRaw = Math.max(...allVals);
  const vPad = Math.max(1e-5, (vMaxRaw - vMinRaw) * 0.12);
  const vMin = vMinRaw - vPad, vMax = vMaxRaw + vPad;
  const syV = v => pad.t + ((vMax - v) / (vMax - vMin)) * ph0;

  for (let i = 0; i <= 4; i++) {{
    const frac = i / 4, y = pad.t + (1 - frac) * ph0;
    el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#21262d', 'stroke-width': 1 }}, svgIO);
    const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#f59e0b', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgIO);
    tl.textContent = (frac * maxGC).toFixed(1) + '×';
    const tr = el('text', {{ x: W - pad.r + 8, y: y + 4, fill: '#93c5fd', 'font-size': 10.5, 'text-anchor': 'start', 'font-family': 'monospace' }}, svgIO);
    tr.textContent = (vMin + frac * (vMax - vMin)).toFixed(ioMode === 'log_gain' ? 3 : 2);
  }}
  const y2x = syGC(2.0);
  el('line', {{ x1: pad.l, y1: y2x, x2: W - pad.r, y2: y2x, stroke: '#f59e0b', 'stroke-width': 1.4, 'stroke-dasharray': '6,4', opacity: 0.75 }}, svgIO);
  const l2 = el('text', {{ x: pad.l + 6, y: y2x - 4, fill: '#f59e0b', 'font-size': 10, 'font-family': 'monospace' }}, svgIO);
  l2.textContent = '2× chance threshold';

  const tL = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#f59e0b', 'font-size': 11.5, 'font-weight': '700' }}, svgIO);
  tL.textContent = '■ Amber Bars = Gap / Chance (G/C, > 2× = real separation!)';
  const tR = el('text', {{ x: W - pad.r, y: pad.t - 10, fill: '#4ade80', 'font-size': 11.5, 'font-weight': '700', 'text-anchor': 'end' }}, svgIO);
  tR.textContent = '● Green Solid = Correct 30 Mean · Red Dashed = Wrong 30 Mean';

  // Bars for G/C (amber where > 2x, slate where <= 2x)
  s.gc.forEach((v, k) => {{
    if (ioMode === 'io_cos' && k === 0) return;
    el('rect', {{
      x: sx(k) - 4.5, y: syGC(v), width: 9.0, height: Math.max(1, pad.t + ph0 - syGC(v)),
      fill: v > 2.0 ? (v > 10.0 ? '#fbbf24' : '#f59e0b') : '#334155',
      opacity: v > 10.0 ? 0.80 : (v > 2.0 ? 0.50 : 0.30), rx: 1.5
    }}, svgIO);
  }});
  // Correct 30 mean (green) and Wrong 30 mean (red dashed)
  const startK = ioMode === 'io_cos' ? 1 : 0;
  el('path', {{
    d: s.correct_mean.slice(startK).map((v, idx) => (idx === 0 ? 'M' : 'L') + sx(idx + startK).toFixed(1) + ',' + syV(v).toFixed(1)).join(' '),
    fill: 'none', stroke: '#4ade80', 'stroke-width': 2.6
  }}, svgIO);
  el('path', {{
    d: s.wrong_mean.slice(startK).map((v, idx) => (idx === 0 ? 'M' : 'L') + sx(idx + startK).toFixed(1) + ',' + syV(v).toFixed(1)).join(' '),
    fill: 'none', stroke: '#f87171', 'stroke-width': 2.2, 'stroke-dasharray': '5,3'
  }}, svgIO);

  document.getElementById('io-m-left').innerHTML = `<strong>${{titles[ioMode]}}</strong> · ${{fltLabel}}`;
  document.getElementById('io-m-right').textContent = `Median G/C: ${{s.median_gc.toFixed(2)}}× | Max G/C: ${{s.max_gc.toFixed(2)}}× | Matrices > 2× chance: ${{s.mats_gt2}} / ${{ioMode === 'io_cos' ? 69 : 70}}`;

  if (hoverK >= 0) {{
    const x = sx(hoverK);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph0, stroke: '#facc15', 'stroke-width': 1.8 }}, svgIO);
    el('circle', {{ cx: x, cy: syGC(s.gc[hoverK]), r: 6.0, fill: '#fbbf24', stroke: '#facc15', 'stroke-width': 2.0 }}, svgIO);
    if (hoverK >= startK) {{
      el('circle', {{ cx: x, cy: syV(s.correct_mean[hoverK]), r: 5.5, fill: '#4ade80', stroke: '#0d1117', 'stroke-width': 1.6 }}, svgIO);
      el('circle', {{ cx: x, cy: syV(s.wrong_mean[hoverK]), r: 5.0, fill: '#f87171', stroke: '#0d1117', 'stroke-width': 1.6 }}, svgIO);
    }}
  }}
}}

// ==================== CHART 1: STATE-AFTER-MERGE DELTA ====================
const svgState = document.getElementById('svg-state');
const H1 = 310, ph1 = H1 - pad.t - pad.b;

function renderChart1() {{
  svgState.innerHTML = '';
  const sec = D.state_sections[curSec];
  const maxD = Math.max(...sec.rms_delta) * 1.15;
  const maxGC = Math.max(...sec.gc_ratio) * 1.15;
  const syD = v => pad.t + (1 - v / maxD) * ph1;
  const syGC = v => pad.t + (1 - v / maxGC) * ph1;

  // Alternating layer bands + FFN/Attn subtlety
  for (let L = 0; L < 35; L++) {{
    if (L % 2 === 1) {{
      el('rect', {{ x: sx(2 * L) - pw / 138, y: pad.t, width: (pw / 69) * 2, height: ph1, fill: '#161b22', opacity: 0.55 }}, svgState);
    }}
  }}
  // Highlight Layer 20 (strongest G/C separation!) and Layer 10 (peak RMS delta)
  el('rect', {{ x: sx(39.5), y: pad.t, width: (pw / 69) * 2, height: ph1, fill: '#f59e0b', opacity: 0.14 }}, svgState);
  el('rect', {{ x: sx(19.5), y: pad.t, width: (pw / 69) * 2, height: ph1, fill: '#38bdf8', opacity: 0.12 }}, svgState);

  // Horizontal grid + Left Y (RMS Δd) + Right Y (G/C)
  for (let i = 0; i <= 4; i++) {{
    const frac = i / 4;
    const y = pad.t + (1 - frac) * ph1;
    el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: '#21262d', 'stroke-width': 1 }}, svgState);
    const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#38bdf8', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgState);
    tl.textContent = (frac * maxD).toFixed(2);
    const tr = el('text', {{ x: W - pad.r + 8, y: y + 4, fill: '#f59e0b', 'font-size': 10.5, 'text-anchor': 'start', 'font-family': 'monospace' }}, svgState);
    tr.textContent = (frac * maxGC).toFixed(1) + '×';
  }}
  // X ticks (every 5 layers)
  for (let L = 0; L <= 34; L += 2) {{
    const x = sx(2 * L);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph1, stroke: '#21262d', 'stroke-width': 0.8 }}, svgState);
    const tx = el('text', {{ x: x, y: H1 - 14, fill: '#8b949e', 'font-size': 10.5, 'text-anchor': 'middle', 'font-family': 'monospace' }}, svgState);
    tx.textContent = 'L' + L;
  }}
  const xl = el('text', {{ x: pad.l + pw / 2, y: H1 - 2, fill: '#6e7681', 'font-size': 10.5, 'text-anchor': 'middle' }}, svgState);
  xl.textContent = 'Model Depth: 70 Matrices in Path Order (0a, 0f, 1a, 1f, …, 34a, 34f · a = Attention, f = Feed-Forward)';

  // Axis titles
  const tL = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#38bdf8', 'font-size': 11.5, 'font-weight': '700' }}, svgState);
  tL.textContent = '● RMS State Delta ||c̄ − w̄|| (' + sec.label + ')';
  const tR = el('text', {{ x: W - pad.r, y: pad.t - 10, fill: '#f59e0b', 'font-size': 11.5, 'font-weight': '700', 'text-anchor': 'end' }}, svgState);
  tR.textContent = '● Gap / Chance (G / C) — peaks at Layer 20';

  // Bars for Attention vs FFN RMS Delta (subtle visual rhythm!)
  sec.rms_delta.forEach((v, k) => {{
    el('rect', {{
      x: sx(k) - 4.2, y: syD(v), width: 8.4, height: Math.max(1, pad.t + ph1 - syD(v)),
      fill: k % 2 === 0 ? '#0284c7' : '#38bdf8', opacity: 0.25, rx: 1.5
    }}, svgState);
  }});

  // Cyan RMS Delta polyline
  el('path', {{
    d: sec.rms_delta.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + syD(v).toFixed(1)).join(' '),
    fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.8
  }}, svgState);

  // Amber Gap/Chance polyline
  el('path', {{
    d: sec.gc_ratio.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + syGC(v).toFixed(1)).join(' '),
    fill: 'none', stroke: '#f59e0b', 'stroke-width': 2.4, 'stroke-dasharray': '6,3'
  }}, svgState);

  // Dots for Attn (circle) vs FFN (bigger)
  sec.rms_delta.forEach((v, k) => {{
    el('circle', {{ cx: sx(k), cy: syD(v), r: k % 2 === 0 ? 2.8 : 3.6, fill: k % 2 === 0 ? '#7dd3fc' : '#38bdf8' }}, svgState);
  }});

  // Hover indicator
  if (hoverK >= 0) {{
    const x = sx(hoverK);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph1, stroke: '#facc15', 'stroke-width': 1.8 }}, svgState);
    el('circle', {{ cx: x, cy: syD(sec.rms_delta[hoverK]), r: 6.5, fill: '#38bdf8', stroke: '#facc15', 'stroke-width': 2.5 }}, svgState);
    el('circle', {{ cx: x, cy: syGC(sec.gc_ratio[hoverK]), r: 5.5, fill: '#f59e0b', stroke: '#0d1117', 'stroke-width': 1.8 }}, svgState);
  }}
}}

// ==================== CHART 2: 22-STEP LAYER REPLAY ====================
const svgReplay = document.getElementById('svg-replay');
const H2 = 330, ph2 = H2 - pad.t - pad.b;

function renderChart2() {{
  svgReplay.innerHTML = '';
  const isScores = yMode === 'scores';
  const isRatio = yMode === 'ratio';
  const yMin = isScores ? -1.10 : 0.0;
  const yMax = isScores ? 1.25 : (isRatio ? 1.25 : 0.45);
  const sy = v => pad.t + ((yMax - v) / (yMax - yMin)) * ph2;

  for (let L = 0; L < 35; L++) {{
    if (L % 2 === 1) {{
      el('rect', {{ x: sx(2 * L) - pw / 138, y: pad.t, width: (pw / 69) * 2, height: ph2, fill: '#161b22', opacity: 0.55 }}, svgReplay);
    }}
  }}
  el('rect', {{ x: sx(39.5), y: pad.t, width: (pw / 69) * 2, height: ph2, fill: '#f59e0b', opacity: 0.12 }}, svgReplay);

  const ticks = isScores ? [-1.0, -0.5, 0.0, 0.5, 1.0] : (isRatio ? [0.0, 0.25, 0.5, 0.75, 1.0, 1.25] : [0.0, 0.1, 0.2, 0.3, 0.4]);
  for (const yv of ticks) {{
    const y = sy(yv);
    const isRefLine = (isScores && yv === 0) || (isRatio && yv === 1.0);
    el('line', {{
      x1: pad.l, y1: y, x2: W - pad.r, y2: y,
      stroke: isRefLine ? '#6e7681' : '#21262d',
      'stroke-width': isRefLine ? 1.5 : 1.0,
      'stroke-dasharray': isRefLine ? '6,5' : ''
    }}, svgReplay);
    const tl = el('text', {{ x: pad.l - 8, y: y + 4, fill: '#8b949e', 'font-size': 10.5, 'text-anchor': 'end', 'font-family': 'monospace' }}, svgReplay);
    tl.textContent = isRatio ? (yv.toFixed(2) + '×') : ((isScores && yv > 0 ? '+' : '') + yv.toFixed(1));
  }}
  for (let L = 0; L <= 34; L += 2) {{
    const x = sx(2 * L);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph2, stroke: '#21262d', 'stroke-width': 0.8 }}, svgReplay);
    const tx = el('text', {{ x: x, y: H2 - 14, fill: '#8b949e', 'font-size': 10.5, 'text-anchor': 'middle', 'font-family': 'monospace' }}, svgReplay);
    tx.textContent = 'L' + L;
  }}
  const xl = el('text', {{ x: pad.l + pw / 2, y: H2 - 2, fill: '#6e7681', 'font-size': 10.5, 'text-anchor': 'middle' }}, svgReplay);
  xl.textContent = 'Model Depth: 70 Matrices (Input Layer 0 → Output Layer 34 · No Token Axis)';

  const th = el('text', {{ x: pad.l, y: pad.t - 10, fill: '#38bdf8', 'font-size': 11.5, 'font-weight': '700' }}, svgReplay);
  th.textContent = isScores
    ? '● Cyan = Correct Reference (expanded-004-h1) · Bold = Training Step (Green > 0 Correct Side · Red < 0 Wrong Side) · Dashed = Step 0 Stock'
    : (isRatio
      ? '● Cyan = Ref / Stock functional ratio (smooth target shape) · Bold = Step / Stock ratio (flat/smooth = proportional · bends/spikes = warped!) · Dashed = 1.00× Stock'
      : '● Cyan = Correct Reference RMS |Δ| (expanded-004-h1) · Bold = Training Step RMS |Δ| (Green = Correct Side · Red = Wrong Side) · Dashed = Step 0 Stock');

  // Step 0 Ghost
  const frs = activeFrames();
  const ghostArr = isScores ? frs[0].scores : (isRatio ? frs[0].rms_err.map(() => 1.0) : frs[0].rms_err);
  if (curStep > 0 && !isRatio) {{
    el('path', {{
      d: ghostArr.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + sy(v).toFixed(1)).join(' '),
      fill: 'none', stroke: '#94a3b8', 'stroke-width': 1.6, 'stroke-dasharray': '5,4', opacity: 0.45
    }}, svgReplay);
  }}

  // Reference line (shown in ALL 3 modes!)
  const refArr = isScores ? D.ref_m70 : (isRatio ? D.ref_rms_m70.map((v, k) => v / Math.max(frs[0].rms_err[k], 1e-6)) : D.ref_rms_m70);
  el('path', {{
    d: refArr.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + sy(v).toFixed(1)).join(' '),
    fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.5, opacity: 0.92
  }}, svgReplay);

  // Bold animated line — segmented GREEN where on correct side (score >= 0), RED where wrong side!
  const fScores = isScores ? curArr : frs[curStep].scores;
  el('path', {{
    d: curArr.map((v, k) => (k === 0 ? 'M' : 'L') + sx(k).toFixed(1) + ',' + sy(v).toFixed(1)).join(' '),
    fill: 'none', stroke: '#0d1117', 'stroke-width': 6.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round'
  }}, svgReplay);

  for (let k = 0; k < 69; k++) {{
    const isGood = (0.5 * (fScores[k] + fScores[k + 1])) >= 0;
    el('line', {{
      x1: sx(k), y1: sy(curArr[k]), x2: sx(k + 1), y2: sy(curArr[k + 1]),
      stroke: isGood ? '#22c55e' : '#ef4444', 'stroke-width': 3.6, 'stroke-linecap': 'round'
    }}, svgReplay);
  }}
  curArr.forEach((v, k) => {{
    const isGood = fScores[k] >= 0;
    el('circle', {{
      cx: sx(k), cy: sy(v), r: k % 2 === 0 ? 3.0 : 3.8,
      fill: isGood ? '#22c55e' : '#ef4444', stroke: '#0d1117', 'stroke-width': 1.0
    }}, svgReplay);
  }});

  if (hoverK >= 0) {{
    const x = sx(hoverK);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph2, stroke: '#facc15', 'stroke-width': 1.8 }}, svgReplay);
    el('circle', {{ cx: x, cy: sy(refArr[hoverK]), r: 5.5, fill: '#38bdf8', stroke: '#0d1117', 'stroke-width': 1.5 }}, svgReplay);
    const isGood = fScores[hoverK] >= 0;
    el('circle', {{ cx: x, cy: sy(curArr[hoverK]), r: 7.0, fill: isGood ? '#22c55e' : '#ef4444', stroke: '#facc15', 'stroke-width': 2.5 }}, svgReplay);
  }}
}}

function updateHover(k) {{
  hoverK = Math.max(0, Math.min(69, k));
  renderChartIO();
  renderChart1();
  renderChart2();
  const sec = D.state_sections[curSec];
  const lbl = D.mat_labels[hoverK], full = D.mat_full[hoverK];

  if (D.io) {{
    document.getElementById('ro-io-main').innerHTML = `<strong>${{lbl}}</strong> — ${{full}}`;
    if (ioMode in FRESH && FRESH[ioMode][0]) {{
      const fObj = FRESH[ioMode][0];
      const u = fObj.unseen_half1;
      const f = fObj.fitted_half0;
      const rat = u.before_rms_70[hoverK] > 1e-6 ? (u.after_rms_70[hoverK] / u.before_rms_70[hoverK]) : 1.0;
      document.getElementById('ro-io-vals').textContent =
        `UNSEEN Before: ${{u.before_rms_70[hoverK].toFixed(4)}} → After: ${{u.after_rms_70[hoverK].toFixed(4)}} (${{rat.toFixed(2)}}×) | Along: ${{u.along_turn_70[hoverK]>=0?'+':''}}${{u.along_turn_70[hoverK].toFixed(2)}} | Unseen Correct Drift: ${{u.corr_drift_70[hoverK].toFixed(4)}} (Fitted: ${{f.corr_drift_70[hoverK].toFixed(4)}})`;
    }} else if (ioMode === 'dry_run' || ioMode === 'pass1' || ioMode === 'pass2' || ioMode === 'iter1') {{
      const src = (ioMode === 'iter1') ? D.iter1 : ((ioMode === 'pass2') ? D.pass2 : ((ioMode === 'pass1') ? D.pass1 : D.dry));
      const m = (src && src.matrices) ? src.matrices.find(x => x.position === hoverK) : null;
      const rat = (m && m.ask_turn_rms > 1e-6) ? (m.unseen_wrong_turn_rem_rms / m.ask_turn_rms) : 1.0;
      const preTxt = (m && typeof m.pre_wrong_turn_rem_rms === 'number') ? ` | Pre-Edit Arriving: ${{m.pre_wrong_turn_rem_rms.toFixed(4)}}` : '';
      document.getElementById('ro-io-vals').textContent = m
        ? `BEFORE: ${{m.ask_turn_rms.toFixed(4)}}${{preTxt}} → AFTER: ${{m.unseen_wrong_turn_rem_rms.toFixed(4)}} (${{rat.toFixed(2)}}×) | Correct Drift: ${{m.unseen_corr_turn_rms.toFixed(5)}} | dW/W: ${{m.dw_over_w_pct.toFixed(2)}}% | Halves cos: ${{m.halves_agree_cos.toFixed(2)}}`
        : 'Pending on GPU 0…';
    }} else if (ioMode === 'innovation') {{
      const inv = D.io.innovation;
      const dwTxt = inv.a2_dw_frac[hoverK] !== null ? (inv.a2_dw_frac[hoverK] * 100).toFixed(1) + '%' : 'unreached';
      document.getElementById('ro-io-vals').textContent =
        `NEW Δ: ${{inv.new_rms[hoverK].toFixed(4)}} | Total ||σ·d_k||: ${{inv.total_rms[hoverK].toFixed(4)}} | Inherited R²: ${{(inv.inherited_r2[hoverK] * 100).toFixed(1)}}% | a2-path dW/W: ${{dwTxt}}`;
    }} else if (ioMode === 'mean_turn') {{
      const s = D.io.mean_turn[ioFilter];
      document.getElementById('ro-io-vals').textContent =
        `G/C: ${{s.gc[hoverK].toFixed(2)}}× | Split-Half cos: ${{s.half_cos[hoverK].toFixed(3)}} | RMS ||c̄−w̄||: ${{s.rms_gap[hoverK].toFixed(4)}} | Wrong→C: ${{s.wrong_to_c[hoverK].toFixed(4)}}`;
    }} else {{
      const s = D.io[ioMode][ioFilter];
      document.getElementById('ro-io-vals').textContent =
        `Correct 30: ${{s.correct_mean[hoverK].toFixed(4)}} | Wrong 30: ${{s.wrong_mean[hoverK].toFixed(4)}} | G/C: ${{s.gc[hoverK].toFixed(2)}}× | z: ${{s.z[hoverK]>=0?'+':''}}${{s.z[hoverK].toFixed(2)}}`;
    }}
  }}

  document.getElementById('ro-state-main').innerHTML = `<strong>${{lbl}}</strong> — ${{full}} (${{sec.label}})`;
  document.getElementById('ro-state-vals').textContent =
    `RMS Δd: ${{sec.rms_delta[hoverK].toFixed(4)}} | Gap/Chance: ${{sec.gc_ratio[hoverK].toFixed(2)}}× | Shared σ: ${{sec.shared_part[hoverK].toFixed(3)}} | Halves cos: ${{sec.halves_cos[hoverK].toFixed(3)}}`;

  const frs = activeFrames();
  const f = frs[curStep];
  const s0v = yMode === 'scores' ? frs[0].scores[hoverK] : frs[0].rms_err[hoverK];
  const curV = curArr[hoverK];
  const refRatio = D.ref_rms_m70[hoverK] / Math.max(frs[0].rms_err[hoverK], 1e-6);
  document.getElementById('ro-rep-main').innerHTML = `<strong>${{lbl}}</strong> — ${{full}} · Step ${{curStep}} (${{f.tag}})`;
  document.getElementById('ro-rep-vals').textContent = yMode === 'scores'
    ? `Ref: ${{D.ref_m70[hoverK]>=0?'+':''}}${{D.ref_m70[hoverK].toFixed(3)}} | Stock: ${{s0v>=0?'+':''}}${{s0v.toFixed(3)}} | Step ${{curStep}}: ${{curV>=0?'+':''}}${{curV.toFixed(3)}}`
    : (yMode === 'ratio'
      ? `Ref/Stock: ${{refRatio.toFixed(2)}}× | Step ${{curStep}}/Stock: ${{curV.toFixed(2)}}× | Step/Ref: ${{(curV / Math.max(refRatio, 1e-6)).toFixed(2)}}×`
      : `Ref RMS |Δ|: ${{D.ref_rms_m70[hoverK].toFixed(4)}} | Stock RMS |Δ|: ${{s0v.toFixed(4)}} | Step ${{curStep}} RMS |Δ|: ${{curV.toFixed(4)}} (${{((curV - s0v) / Math.max(s0v, 1e-6) * 100).toFixed(1)}}%)`);
}}

function bindHover(svgEl) {{
  const handle = clientX => {{
    const r = svgEl.getBoundingClientRect();
    const mx = ((clientX - r.left) / r.width) * W;
    const k = Math.round(((mx - pad.l) / pw) * 69);
    updateHover(k);
  }};
  svgEl.addEventListener('mousemove', e => handle(e.clientX));
  svgEl.addEventListener('click', e => handle(e.clientX));
  svgEl.addEventListener('touchstart', e => {{ if (e.touches && e.touches[0]) handle(e.touches[0].clientX); }}, {{ passive: true }});
  svgEl.addEventListener('touchmove', e => {{ if (e.touches && e.touches[0]) handle(e.touches[0].clientX); }}, {{ passive: true }});
}}
bindHover(svgIO);
bindHover(svgState);
bindHover(svgReplay);

// ==================== CONTROLS & REPLAY ====================
const stepSlider = document.getElementById('step-slider');
const stepBadge = document.getElementById('step-badge');
const mLeft = document.getElementById('m-left');
const mRight = document.getElementById('m-right');
const btnPlay = document.getElementById('btn-play');

function arrFor(s) {{
  const frs = activeFrames();
  if (yMode === 'scores') return frs[s].scores;
  if (yMode === 'ratio') return frs[s].rms_err.map((v, k) => v / Math.max(frs[0].rms_err[k], 1e-6));
  return frs[s].rms_err;
}}

function angleRoughnessVsRef(s) {{
  const v = activeFrames()[s].rms_err;
  const lr = v.map((x, k) => Math.log(Math.max(x, 1e-6) / Math.max(D.ref_rms_m70[k], 1e-6)));
  let acc = 0;
  for (let k = 0; k < lr.length - 1; k++) acc += Math.pow(lr[k + 1] - lr[k], 2);
  return Math.sqrt(acc / (lr.length - 1));
}}

function setStep(s, morphArr = null) {{
  const frs = activeFrames();
  curStep = Math.max(0, Math.min(frs.length - 1, s));
  const f = frs[curStep];
  curArr = morphArr ? morphArr : arrFor(curStep);
  stepSlider.max = String(frs.length - 1);
  stepSlider.value = String(curStep);
  stepBadge.textContent = `Step ${{curStep}} / ${{frs.length - 1}} · ${{f.tag}}`;
  stepBadge.style.background = f.tag_color;
  mLeft.innerHTML = `<strong>Step ${{curStep}} (${{f.phase}})</strong> · Avail=<strong>${{f.avail}}</strong> | Req=<strong>${{f.req}}</strong> | Verdict=<strong style="color:${{f.verdict==='YES'?'#4ade80':'#f87171'}}">${{f.verdict}}</strong> · <strong style="color:${{f.pos_count>=60?'#4ade80':'#f87171'}}">${{f.pos_count}} / 70 matrices green</strong>`;
  const lossLbl = curRun === 'pr' ? 'L_prop' : 'L_sig';
  mRight.textContent = `${{lossLbl}}: ${{f.l_sig.toFixed(6)}} | L_O: ${{f.l_o.toFixed(6)}} | Shape Roughness: ${{angleRoughnessVsRef(curStep).toFixed(4)}}`;
  document.querySelectorAll('.jump-btn').forEach(b => b.classList.toggle('active', parseInt(b.dataset.step, 10) === curStep));
  renderChart2();
  if (hoverK >= 0) updateHover(hoverK);
}}

function stopPlay() {{
  isPlaying = false;
  if (animRaf) {{ cancelAnimationFrame(animRaf); animRaf = null; }}
  btnPlay.classList.remove('playing');
  btnPlay.textContent = '▶ Play Layer Replay';
}}

function startPlay() {{
  const frs = activeFrames();
  if (curStep >= frs.length - 1) setStep(0);
  isPlaying = true;
  btnPlay.classList.add('playing');
  btnPlay.textContent = '⏸ Pause Replay';
  animFromStep = curStep;
  animStartTs = performance.now();
  const stepMs = () => 1000 / playSpeed;
  function tick(now) {{
    if (!isPlaying) return;
    const frsNow = activeFrames();
    const prog = Math.max(0, now - animStartTs) / stepMs();
    const s0 = Math.max(0, Math.min(frsNow.length - 1, animFromStep + Math.floor(prog)));
    const frac = prog - Math.floor(prog);
    if (s0 >= frsNow.length - 1) {{ setStep(frsNow.length - 1); stopPlay(); return; }}
    const t = frac < 0.5 ? 2 * frac * frac : 1 - Math.pow(-2 * frac + 2, 2) / 2;
    const aA = arrFor(s0), aB = arrFor(s0 + 1);
    const interp = aA.map((v, i) => v + (aB[i] - v) * t);
    setStep(frac > 0.55 ? (s0 + 1) : s0, interp);
    animRaf = requestAnimationFrame(tick);
  }}
  animRaf = requestAnimationFrame(tick);
}}

btnPlay.addEventListener('click', () => isPlaying ? stopPlay() : startPlay());
document.getElementById('btn-prev').addEventListener('click', () => {{ stopPlay(); setStep(curStep - 1); }});
document.getElementById('btn-next').addEventListener('click', () => {{ stopPlay(); setStep(curStep + 1); }});
stepSlider.addEventListener('input', e => {{ stopPlay(); setStep(parseInt(e.target.value, 10)); }});
document.querySelectorAll('.spd-btn').forEach(b => b.addEventListener('click', () => {{
  playSpeed = parseFloat(b.dataset.spd);
  document.querySelectorAll('.spd-btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  if (isPlaying) {{ animFromStep = curStep; animStartTs = performance.now(); }}
}}));
document.querySelectorAll('.jump-btn').forEach(b => b.addEventListener('click', () => {{ stopPlay(); setStep(parseInt(b.dataset.step, 10)); }}));
document.querySelectorAll('.run-btn').forEach(b => b.addEventListener('click', () => {{
  stopPlay();
  curRun = b.dataset.run;
  document.querySelectorAll('.run-btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  setStep(0);
}}));
document.querySelectorAll('#dry-sub-btns .btn').forEach(b => b.addEventListener('click', () => {{
  drySub = b.dataset.dsub;
  document.querySelectorAll('#dry-sub-btns .btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  renderChartIO();
  if (hoverK >= 0) updateHover(hoverK);
}}));
document.querySelectorAll('#io-mode-btns .btn').forEach(b => b.addEventListener('click', () => {{
  ioMode = b.dataset.iom;
  document.querySelectorAll('#io-mode-btns .btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  renderChartIO();
  if (hoverK >= 0) updateHover(hoverK);
}}));
document.querySelectorAll('#io-filter-btns .btn').forEach(b => b.addEventListener('click', () => {{
  ioFilter = b.dataset.iof;
  document.querySelectorAll('#io-filter-btns .btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  renderChartIO();
  if (hoverK >= 0) updateHover(hoverK);
}}));
document.querySelectorAll('#sec-btns .btn').forEach(b => b.addEventListener('click', () => {{
  curSec = b.dataset.sec;
  document.querySelectorAll('#sec-btns .btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  renderChart1();
  if (hoverK >= 0) updateHover(hoverK);
}}));
document.querySelectorAll('.ymode-btn').forEach(b => b.addEventListener('click', () => {{
  yMode = b.dataset.ym;
  document.querySelectorAll('.ymode-btn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  setStep(curStep);
}}));

renderChartIO();
renderChart1();
setStep(0);

// Live-poll iter1_live.json every 4s while GPU 0 streams the iterative multi-pass BF16 loop!
let iterAutoSwitched = false;
async function pollIter1() {{
  try {{
    const resp = await fetch('iter1_live.json?t=' + Date.now(), {{ cache: 'no-store' }});
    if (resp.ok) {{
      const fresh = await resp.json();
      const prevSig = D.iter1 ? `${{D.iter1.pass_idx}}:${{D.iter1.phase}}:${{(D.iter1.matrices||[]).length}}:${{D.iter1.done}}` : '';
      const newN = (fresh && fresh.matrices) ? fresh.matrices.length : 0;
      const newSig = fresh ? `${{fresh.pass_idx}}:${{fresh.phase}}:${{newN}}:${{fresh.done}}` : '';
      const btn = document.getElementById('btn-iter1');
      if (btn && fresh) {{
        const pTag = fresh.pass_idx ? `P${{fresh.pass_idx}}/${{fresh.max_passes||6}}` : '';
        btn.textContent = fresh.done ? `★ Iter 1 COMPLETE (${{pTag}})` : `★ LIVE Iter 1 (${{pTag}} · ${{newN}}/70)`;
      }}
      if (newSig !== prevSig) {{
        D.iter1 = fresh;
        if (!iterAutoSwitched && newN > 0 && ioMode === 'pass2_fresh') {{
          iterAutoSwitched = true;
          ioMode = 'iter1';
          document.querySelectorAll('#io-mode-btns .btn').forEach(x => x.classList.toggle('active', x.dataset.iom === 'iter1'));
        }}
        renderChartIO();
        if (hoverK >= 0) updateHover(hoverK);
      }}
      if (fresh && fresh.done) return;
    }}
  }} catch (_) {{}}
  setTimeout(pollIter1, 4000);
}}
pollIter1();
</script>
</body>
</html>
"""
    out_p = OUT / 'layer-delta-viewer.html'
    out_p.write_text(page)
    print(f"Built layer-delta-viewer.html ({len(page):,} bytes) in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
