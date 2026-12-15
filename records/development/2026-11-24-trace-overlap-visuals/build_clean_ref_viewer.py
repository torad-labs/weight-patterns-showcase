"""Build `clean-viewer.html`: Single 100%-correct answer (NO 14-witness mean!) vs 13 Wrong vs White Stock.

Replaces the noisy 14-witness mean (where 12/14 had physics/label errors like
'Potential Energy gained' during a descent or flipped Top/Bottom headings) with
the ONLY TWO answers in the entire 30-prompt cohort that are 100% physically and
mathematically correct at every single step:
  1. `expanded-039-h3` (default — 414 decode steps, matches discovery-05's 5-section structure)
  2. `expanded-071-h1` (1-click toggle — 495 decode steps)

Everything is aligned purely by 105-merge computational turns (DTW via `distance_path`),
with zero text matching and zero Block 20 hardcoding.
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
sys.path.insert(0, str(ROOT / 'code/signal-trace'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.overlap.complete_overlap import distance_path, unit_steps
from build_interactive_viewer import (
    find_char_span_to_tokens,
    format_md_preserve_math,
    load_prompts,
    load_result_json,
    read_gguf_tokens,
)

OUT = Path(__file__).resolve().parent
ART = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/artifact'
DECL = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/declaration.json'

SEG_RE = re.compile(r'(\$\$[\s\S]*?\$\$|\$[^\$\n]+?\$|\*\*[^*\n]+?\*\*|\n+|[^\s$*]+[ \t]*|\S[ \t]*)')


def build_formatted_chunks(
    pieces: list[str],
    tok_to_steps: dict[int, list[int]],
    tok_center_step: list[int],
    prompt_len: int,
    R: int,
    id_prefix: str,
    ms_list: list[dict] | None = None,
) -> tuple[str, list[dict], list[int]]:
    clean_pieces = [p for p in pieces if p != '<turn|>']
    offsets = []
    cpos = 0
    for pc in clean_pieces:
        offsets.append((cpos, cpos + len(pc)))
        cpos += len(pc)
    full_clean = ''.join(clean_pieces)

    def cr2toks(c0: int, c1: int) -> tuple[int, int]:
        t0 = next((i for i, (a, b) in enumerate(offsets) if b > c0), 0)
        t1 = next((i for i in range(len(offsets) - 1, -1, -1) if offsets[i][0] < c1), t0)
        return t0, max(t0, t1)

    out_html = []
    tok_to_cid: list[int] = [0] * max(len(pieces), 1)
    meta_list: list[dict] = []
    for m in SEG_RE.finditer(full_clean):
        txt = m.group(0)
        c0, c1 = m.start(), m.end()
        if txt.startswith('\n'):
            out_html.append('<div class="sp"></div>' if len(txt) >= 2 else '<br>')
            continue
        t_a, t_b = cr2toks(c0, c1)
        steps_hit = []
        for tt in range(t_a, min(t_b + 1, len(tok_center_step))):
            steps_hit.extend(tok_to_steps.get(tt, [tok_center_step[tt]]))
        if not steps_hit:
            steps_hit = [prompt_len]
        s_min = max(prompt_len, min(steps_hit))
        s_max = min(R - 1, max(steps_hit))
        cid = len(meta_list)
        for tt in range(t_a, min(t_b + 1, len(tok_to_cid))):
            tok_to_cid[tt] = cid

        hit_ms = None
        if ms_list:
            for ms in ms_list:
                if not (t_b < ms['tok_start'] or t_a > ms['tok_end']):
                    hit_ms = ms
                    break

        is_math = txt.startswith('$')
        is_bold = txt.startswith('**') and txt.endswith('**')
        inner = f'<strong>{html.escape(txt[2:-2])}</strong>' if is_bold else html.escape(txt)
        cls = 'chunk math-chunk' if is_math else ('chunk head-chunk' if is_bold else 'chunk')
        if hit_ms:
            cls += ' ms-chunk'
            style = f' style="background:{hit_ms["color"]}2a; border-bottom:2px solid {hit_ms["color"]};"'
            ms_attr = f' data-ms="{hit_ms["id"]}"'
        else:
            style = ''
            ms_attr = ''
        meta_list.append(dict(id=cid, s0=s_min, s1=s_max, text=txt.strip(), ms=hit_ms['id'] if hit_ms else None))
        out_html.append(
            f'<span class="{cls}" id="{id_prefix}-{cid}" data-cid="{cid}" data-s0="{s_min}" data-s1="{s_max}"{ms_attr}{style}>{inner}</span>'
        )
    return ''.join(out_html), meta_list, tok_to_cid


def smooth1d(arr: np.ndarray, w: int = 3) -> np.ndarray:
    kernel = np.ones(w, dtype=np.float64) / w
    return np.convolve(arr, kernel, mode='same')


def build_ref_dataset(
    ref_id: str,
    w_ids: list[str],
    stock_id: str,
    w_by_id: dict,
    prompts: dict[str, str],
    vocab: list[str],
    pieces05: list[str],
    pfx_key: str,
) -> dict:
    m_ref = w_by_id[ref_id]
    q_r = np.load(ROOT / m_ref['question_turns']['record'], mmap_mode='r')
    d_r = np.load(ROOT / m_ref['decode_turns']['record'], mmap_mode='r')
    prompt_len = int(q_r.shape[0])
    ref_full = np.concatenate([np.asarray(q_r, dtype=np.float32), np.asarray(d_r, dtype=np.float32)], axis=0)
    R, M, D = ref_full.shape
    ref_u = unit_steps(ref_full)

    # Pure 105-merge DTW alignment of 13 wrong witnesses + White Stock onto this single clean answer
    all_other = w_ids + [stock_id]
    pairs_map: dict[str, np.ndarray] = {}
    qlen_map: dict[str, int] = {}
    for wid in all_other:
        mw = w_by_id[wid]
        qw = np.load(ROOT / mw['question_turns']['record'], mmap_mode='r')
        dw = np.load(ROOT / mw['decode_turns']['record'], mmap_mode='r')
        qlen_map[wid] = int(qw.shape[0])
        u_w = np.concatenate([unit_steps(np.asarray(qw, dtype=np.float32)), unit_steps(np.asarray(dw, dtype=np.float32))], axis=0)
        pairs_map[wid] = np.asarray(distance_path(ref_u @ u_w.T), dtype=np.int64)

    # Chunk across merges (15 at a time) to compute exact single-clean-answer vs wrong-group signal!
    n_w = len(w_ids)
    green_raw = np.zeros(R, dtype=np.float64)
    w_curves_raw = np.zeros((n_w, R), dtype=np.float64)
    stock_raw = np.zeros(R, dtype=np.float64)
    rho_mean_step = np.zeros(R, dtype=np.float64)
    direct_dist_step = np.zeros(R, dtype=np.float64)

    # Pre-build buckets for each witness
    buckets: dict[str, list[list[int]]] = {}
    for wid in all_other:
        br = [[] for _ in range(R)]
        for i, j in pairs_map[wid]:
            br[int(i)].append(int(j))
        buckets[wid] = br

    for m0 in range(0, M, 15):
        m1 = min(M, m0 + 15)
        dm = m1 - m0
        c_chunk = ref_full[:, m0:m1, :].astype(np.float64)  # (R, dm, D)
        w_al = np.empty((n_w, R, dm, D), dtype=np.float64)
        for k, wid in enumerate(w_ids):
            mw = w_by_id[wid]
            qw = np.load(ROOT / mw['question_turns']['record'], mmap_mode='r')
            dw = np.load(ROOT / mw['decode_turns']['record'], mmap_mode='r')
            cat = np.concatenate([np.asarray(qw[:, m0:m1, :], dtype=np.float32), np.asarray(dw[:, m0:m1, :], dtype=np.float32)], axis=0)
            br = buckets[wid]
            for i in range(R):
                idxs = br[i]
                w_al[k, i] = cat[idxs[0]] if len(idxs) == 1 else cat[idxs].mean(axis=0)

        # Stock aligned chunk
        ms = w_by_id[stock_id]
        qs = np.load(ROOT / ms['question_turns']['record'], mmap_mode='r')
        ds = np.load(ROOT / ms['decode_turns']['record'], mmap_mode='r')
        cat_s = np.concatenate([np.asarray(qs[:, m0:m1, :], dtype=np.float32), np.asarray(ds[:, m0:m1, :], dtype=np.float32)], axis=0)
        st_al = np.empty((R, dm, D), dtype=np.float64)
        br_s = buckets[stock_id]
        for i in range(R):
            idxs = br_s[i]
            st_al[i] = cat_s[idxs[0]] if len(idxs) == 1 else cat_s[idxs].mean(axis=0)

        # Direct Euclidean distance between single clean answer and Stock
        direct_dist_step += np.sqrt(np.sum((st_al - c_chunk) ** 2, axis=-1)).sum(axis=1)

        # Single-clean-answer (c) vs 13-wrong mean (w_bar)
        w_bar = w_al.mean(axis=0)  # (R, dm, D)
        g = w_bar - c_chunk        # points from Clean Correct -> Wrong Mean
        g_sq = np.sum(g * g, axis=-1)  # (R, dm)
        valid = g_sq > 1e-12
        g_norm = np.sqrt(np.maximum(g_sq, 1e-18))
        g_hat = np.where(valid[..., None], g / g_norm[..., None], 0.0)

        # Within-wrong variance along g_hat
        w_proj = np.einsum('kimd,imd->kim', w_al, g_hat)   # (n_w, R, dm)
        c_proj = np.einsum('imd,imd->im', c_chunk, g_hat)  # (R, dm)
        w_bar_proj = w_proj.mean(axis=0)
        v_w = np.mean((w_proj - w_bar_proj[None, :, :]) ** 2, axis=0) * (n_w / max(n_w - 1, 1))
        rho = np.where(valid, np.maximum(1.0 - v_w / np.where(valid, g_sq, 1.0), 0.0), 0.0)
        rho[:prompt_len, :] = 0.0
        rho_mean_step += rho.sum(axis=1)

        mid_proj = 0.5 * (c_proj + w_bar_proj)
        half_gap = 0.5 * g_norm

        # u_coord: +1 at single clean answer c, -1 at wrong mean w_bar
        u_c = np.where(valid, 1.0, 0.0)
        u_w = np.clip(-(w_proj - mid_proj[None, :, :]) / half_gap[None, :, :], -3.0, 3.0)
        st_proj = np.einsum('imd,imd->im', st_al, g_hat)
        u_st = np.clip(-(st_proj - mid_proj) / half_gap, -3.0, 3.0)

        green_raw += (rho * u_c).sum(axis=1)
        w_curves_raw += (rho[None, :, :] * u_w).sum(axis=2)
        stock_raw += (rho * u_st).sum(axis=1)

    green_s = smooth1d(green_raw[prompt_len:] / M, 3)
    w_all_s = np.array([smooth1d(w_curves_raw[k, prompt_len:] / M, 3) for k in range(n_w)])
    w_mean_s = w_all_s.mean(axis=0)
    w_std_s = w_all_s.std(axis=0)
    stock_s = smooth1d(stock_raw[prompt_len:] / M, 3)
    dist_s = smooth1d(direct_dist_step[prompt_len:] / M, 3)

    # Bidirectional token alignment for White Stock -> ref_id steps
    stock_pairs = pairs_map[stock_id]
    stock_q_len = qlen_map[stock_id]
    tok05_to_ref: dict[int, list[int]] = {}
    ref_to_tok05: dict[int, list[int]] = {}
    for i_r, j_s in stock_pairs:
        ir, js = int(i_r), int(j_s)
        if ir >= prompt_len and js >= stock_q_len:
            ti = js - stock_q_len
            if ti < len(pieces05):
                tok05_to_ref.setdefault(ti, []).append(ir)
                ref_to_tok05.setdefault(ir, []).append(ti)

    tok05_center: list[int] = []
    ls = prompt_len
    for ti in range(len(pieces05)):
        sl = tok05_to_ref.get(ti)
        if sl:
            ls = int(round(sum(sl) / len(sl)))
        tok05_center.append(ls)

    ref_to_tok05_idx: list[int] = []
    lt = 0
    for ir in range(prompt_len, R):
        tl = ref_to_tok05.get(ir)
        if tl:
            lt = int(round(sum(tl) / len(tl)))
        ref_to_tok05_idx.append(min(lt, len(pieces05) - 1))

    # Milestones inside discovery-05 mapped onto THIS clean reference's X-axis!
    milestone_specs = [
        ('m_ke', '1. Initial KE = 64 J', r'64\s*\\text\{\s*J\}|64\s*J', '#38bdf8', 'Opening: KE_i = 1/2 (2)(8)^2 = 64 J'),
        ('m_pe_desc', '2. Descent PE = 40 J', r'40\s*\\text\{\s*J\}|40\s*J', '#facc15', 'Downhill energy: m·g·d = (2)(10)(2) = 40 J'),
        ('m_wrong_sub', '3. WRONG SIGN: 64 − 40 = 24 J', r'64[^=\n]{0,30}-\s*40[^=\n]{0,30}=\s*24|24\s*\\text\{\s*J\}', '#f87171', 'THE MISTAKE: subtracts 40 J instead of adding (+40 J -> 104 J)'),
        ('m_fric', '4. Friction: 24 − 13 = 11 J', r'24[^=\n]{0,35}-\s*13[^=\n]{0,30}=\s*11|11\s*\\text\{\s*J\}', '#fb923c', 'Local friction subtraction (correct minus sign on wrong 24 J input)'),
        ('m_climb', '5. Required Climb = 20 J', r'20\s*\\text\{\s*J\}|20\s*J', '#a78bfa', 'Shared climb: m·g·h = (2)(10)(1) = 20 J'),
        ('m_verdict', '6. Final Verdict: 11 J < 20 J → NO', r'Verdict\s*=\s*NO|\bNO\b', '#e879f9', 'Final output verdict (wrong NO instead of YES)'),
    ]
    milestones = []
    cursor_tok = 0
    for mid, label, pat, color, desc in milestone_specs:
        span = find_char_span_to_tokens(pieces05, pat, after_tok=cursor_tok)
        if span is None:
            span = find_char_span_to_tokens(pieces05, pat, after_tok=0)
        if span is not None:
            t_a, t_b = span
            cursor_tok = max(cursor_tok, t_b + 1)
            steps_hit = []
            for tt in range(t_a, t_b + 1):
                steps_hit.extend(tok05_to_ref.get(tt, [tok05_center[tt]]))
            s_min = max(prompt_len, min(steps_hit))
            s_max = min(R - 1, max(steps_hit))
            s_mid = int(round(0.5 * (s_min + s_max)))
            milestones.append(dict(
                id=mid, label=label, color=color, desc=desc,
                tok_start=t_a, tok_end=t_b,
                step_start=s_min, step_end=s_max, step_mid=s_mid,
            ))

    stock_html, stock_chunks, st_t2c = build_formatted_chunks(
        pieces05, tok05_to_ref, tok05_center, prompt_len, R, f'{pfx_key}-schk', milestones
    )
    ref_to_stock_cid = [st_t2c[min(t, len(st_t2c) - 1)] for t in ref_to_tok05_idx]
    for ms in milestones:
        ms['chunk_ids'] = sorted({st_t2c[tt] for tt in range(ms['tok_start'], min(ms['tok_end'] + 1, len(st_t2c)))})

    # Clean reference formatted chunks — 1:1 with X-axis [prompt_len..R-1]
    res_ref = load_result_json(ref_id)
    pieces_ref = [vocab[t].replace('\u2581', ' ') for t in res_ref['tokens']]
    ref_t2s = {t: [min(R - 1, prompt_len + t)] for t in range(len(pieces_ref))}
    ref_tc = [min(R - 1, prompt_len + t) for t in range(len(pieces_ref))]
    ref_html, ref_chunks, ref_t2c = build_formatted_chunks(
        pieces_ref, ref_t2s, ref_tc, prompt_len, R, f'{pfx_key}-rchk', None
    )
    ref_to_ref_cid = [ref_t2c[min(max(0, ir - prompt_len), len(ref_t2c) - 1)] for ir in range(prompt_len, R)]

    print(f"Built dataset for {ref_id}: R={R} (prompt={prompt_len}, decode={R-prompt_len}), peak_green={green_s.max():.3f}, min_stock={stock_s.min():.3f}")
    for ms in milestones:
        print(f"  {ms['label']:32s} -> ref steps [{ms['step_start']}..{ms['step_end']}] (mid={ms['step_mid']})")

    return dict(
        ref_id=ref_id,
        pfx=pfx_key,
        prompt_len=prompt_len,
        R=R,
        steps=list(range(prompt_len, R)),
        green=[round(float(x), 4) for x in green_s],
        w_mean=[round(float(x), 4) for x in w_mean_s],
        w_std=[round(float(x), 4) for x in w_std_s],
        stock=[round(float(x), 4) for x in stock_s],
        direct_dist=[round(float(x), 4) for x in dist_s],
        milestones=milestones,
        ref_q_html=format_md_preserve_math(prompts[ref_id]),
        ref_html=ref_html,
        ref_chunks=ref_chunks,
        ref_to_ref_cid=ref_to_ref_cid,
        stock_html=stock_html,
        stock_chunks=stock_chunks,
        ref_to_stock_cid=ref_to_stock_cid,
    )


def main() -> None:
    t0 = time.monotonic()
    meta = json.loads((ART / 'metadata.json').read_text())
    decl = json.loads(DECL.read_text())
    w_doc = json.loads((ROOT / decl['witnesses']['record']).read_text())
    w_by_id = {m['id']: m for m in w_doc['members']}
    w_ids = list(meta['witnesses']['wrong_members'])
    stock_id = decl['fitting_member']  # discovery-05-channel-h1
    prompts = load_prompts()

    sub_ckpt = ROOT / 'studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint/state.json'
    gguf_path = ROOT / json.loads(sub_ckpt.read_text())['base_identity']['file']
    vocab = read_gguf_tokens(gguf_path)
    res05 = load_result_json(stock_id)
    pieces05 = [vocab[t].replace('\u2581', ' ') for t in res05['tokens']]
    stock_q_html = format_md_preserve_math(prompts[stock_id])

    ds_039 = build_ref_dataset('expanded-039-h3', w_ids, stock_id, w_by_id, prompts, vocab, pieces05, 'c039')
    ds_071 = build_ref_dataset('expanded-071-h1', w_ids, stock_id, w_by_id, prompts, vocab, pieces05, 'c071')

    payload = dict(datasets={'expanded-039-h3': ds_039, 'expanded-071-h1': ds_071}, default_id='expanded-039-h3')

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Single 100%-Correct Answer vs. White Stock — No Mean Averaging</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderAllMath();"></script>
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
  .sub-h1 {{ font-size: 12.5px; color: #8b949e; margin-top: 3px; }}
  .switch-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .sw-btn {{
    background: #161b22; color: #c9d1d9; border: 1.5px solid #30363d; border-radius: 8px;
    padding: 6px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer; text-decoration: none;
  }}
  .sw-btn:hover {{ background: #21262d; color: #fff; }}
  .sw-btn.active {{ background: #14532d; border-color: #3fb950; color: #fff; }}
  .pills-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
  .ms-pill {{
    background: #161b22; border: 1.5px solid #30363d; border-radius: 999px;
    padding: 5px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
    display: inline-flex; align-items: center; gap: 6px; color: #f8fafc;
  }}
  .ms-pill:hover, .ms-pill.active {{ background: #21262d; box-shadow: 0 0 0 2px rgba(255,255,255,0.22); }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .step-tag {{ font-size: 10.5px; color: #8b949e; }}
  .svg-box {{
    width: 100%; background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 6px;
  }}
  svg#wave {{ width: 100%; height: auto; display: block; cursor: crosshair; }}
  .readout-bar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-top: 8px; padding: 8px 12px; background: #161b22;
    border: 1px solid #30363d; border-radius: 8px; font-size: 12.5px;
  }}
  .readout-main {{ color: #f0f6fc; font-weight: 600; }}
  .readout-vals {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #c9d1d9; }}
  .compare-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px;
  }}
  .box {{
    background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 11px 14px;
  }}
  .ref-box {{ border-top: 3px solid #3fb950; }}
  .white-box {{ border-top: 3px solid #ffffff; }}
  .box-head {{
    font-size: 13px; font-weight: 700; color: #f0f6fc; margin-bottom: 6px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }}
  .box-q {{
    font-size: 11.5px; color: #c9d1d9; padding-bottom: 8px; margin-bottom: 8px;
    border-bottom: 1px solid #30363d; line-height: 1.45;
  }}
  .tok-stream {{
    position: relative; font-size: 13px; line-height: 1.85; color: #e6edf3; padding: 4px 2px;
  }}
  .ln {{ margin: 2px 0; }} .sp {{ height: 6px; }}
  .chunk {{ border-radius: 4px; padding: 1px 2px; cursor: pointer; transition: background 0.08s; }}
  .math-chunk {{
    padding: 2px 5px; margin: 0 2px; background: rgba(148, 163, 184, 0.10);
    border-radius: 5px; display: inline-block;
  }}
  .head-chunk {{ color: #93c5fd; font-size: 13.5px; display: inline-block; margin-top: 4px; }}
  .ref-box .head-chunk {{ color: #86efac; }}
  .chunk:hover {{ background: rgba(56, 189, 248, 0.30) !important; color: #fff; }}
  .chunk.hi {{ background: #facc15 !important; color: #000 !important; box-shadow: 0 0 0 2px #facc15; }}
  .chunk.hi .katex {{ color: #000 !important; }}
  .chunk.hi-ref {{ background: #4ade80 !important; color: #000 !important; box-shadow: 0 0 0 2px #4ade80; }}
  .chunk.hi-ref .katex {{ color: #000 !important; }}
</style>
</head>
<body>
  <div class="top-bar">
    <div>
      <h1>Single 100%-Correct Answer (No Mean Averaging) vs. White Stock</h1>
      <div class="sub-h1">Green = ONE genuinely 100%-correct physics answer (zero "PE gained", zero flipped headings) · Red = 13 Wrong mean · White = Failing Stock (<code>discovery-05-channel-h1</code>)</div>
    </div>
    <div class="switch-row">
      <button class="sw-btn active" data-ds="expanded-039-h3">★ expanded-039-h3 (414 steps · tightest match)</button>
      <button class="sw-btn" data-ds="expanded-071-h1">expanded-071-h1 (495 steps · 100% clean)</button>
      <a class="sw-btn" href="viewer.html">← Back to 14-Mean &amp; 22-Step Replay</a>
    </div>
  </div>

  <div class="pills-row" id="pills-row"></div>

  <div class="svg-box">
    <svg id="wave" viewBox="0 0 1320 400" preserveAspectRatio="xMidYMid meet"></svg>
  </div>

  <div class="readout-bar">
    <div class="readout-main" id="readout-desc">Hover anywhere on the waveform or in either text box below to compare the 100%-correct answer (left) against White Stock (right) at the exact aligned step.</div>
    <div class="readout-vals" id="readout-vals">Step — | Clean Green: — | Wrong Red: — | White Stock: —</div>
  </div>

  <div class="compare-grid">
    <div class="box ref-box">
      <div class="box-head">
        <span style="color:#4ade80;" id="ref-title">● 100% Clean Correct Answer (<code>expanded-039-h3</code>)</span>
        <span style="font-weight:400; color:#8b949e; font-size:11px;" id="ref-sub">1:1 with X-axis steps</span>
      </div>
      <div class="box-q" id="ref-q"></div>
      <div class="tok-stream" id="ref-stream"></div>
    </div>
    <div class="box white-box">
      <div class="box-head">
        <span>● White Line Failing Stock (<code>discovery-05-channel-h1</code>)</span>
        <span style="font-weight:400; color:#8b949e; font-size:11px;">DTW-aligned purely on 105-merge turns</span>
      </div>
      <div class="box-q"><strong>Question:</strong> {stock_q_html}</div>
      <div class="tok-stream" id="tok-stream"></div>
    </div>
  </div>

<script>
const PAYLOAD = {json.dumps(payload)};
let curId = PAYLOAD.default_id;
let D = PAYLOAD.datasets[curId];

const svg = document.getElementById('wave');
const NS = 'http://www.w3.org/2000/svg';
const W = 1320, H = 400;
const pad = {{ l: 64, r: 22, t: 38, b: 44 }};
const pw = W - pad.l - pad.r;
const ph = H - pad.t - pad.b;
const yMin = -1.15, yMax = 1.20;

const readoutDesc = document.getElementById('readout-desc');
const readoutVals = document.getElementById('readout-vals');
const pillsRow = document.getElementById('pills-row');
const refTitle = document.getElementById('ref-title');
const refSub = document.getElementById('ref-sub');
const refQ = document.getElementById('ref-q');
const refStream = document.getElementById('ref-stream');
const tokStream = document.getElementById('tok-stream');

let highlighted = [];
let hoverG, hoverBand, hoverLine, hoverDotW, hoverDotG, hoverDotR, msById = {{}};
let xMin = 172, xMax = 585;
const sx = s => pad.l + ((s - xMin) / (xMax - xMin)) * pw;
const sy = v => pad.t + ((yMax - v) / (yMax - yMin)) * ph;

function el(tag, attrs, parent = svg) {{
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  parent.appendChild(n);
  return n;
}}
function escHtml(s) {{
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}}
function renderKatexOn(node) {{
  if (typeof renderMathInElement === 'function') {{
    renderMathInElement(node, {{
      delimiters: [
        {{left: '$$', right: '$$', display: true}},
        {{left: '$', right: '$', display: false}},
        {{left: '\\\\(', right: '\\\\)', display: false}},
        {{left: '\\\\[', right: '\\\\]', display: true}}
      ],
      throwOnError: false
    }});
  }}
}}
function renderAllMath() {{
  renderKatexOn(document.body);
}}
function clearHi() {{
  highlighted.forEach(n => {{ n.classList.remove('hi'); n.classList.remove('hi-ref'); }});
  highlighted = [];
  document.querySelectorAll('.ms-pill.active').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.ms-band').forEach(r => r.setAttribute('opacity', '0.12'));
}}
function cidsInRange(mapArr, s0, s1) {{
  const out = new Set();
  const a = Math.max(xMin, s0), b = Math.min(xMax, s1);
  for (let s = a; s <= b; s++) out.add(mapArr[s - xMin]);
  return Array.from(out);
}}
function focusRange(s0, s1, stockCids, refCids, descHtml, color='#facc15', msId=null) {{
  clearHi();
  const sm = Math.max(xMin, Math.min(xMax, Math.round(0.5 * (s0 + s1))));
  const idx = sm - xMin;
  const x = sx(sm);
  const bx0 = sx(Math.max(xMin, s0));
  const bx1 = sx(Math.min(xMax, Math.max(s1, s0 + 1)));
  hoverG.setAttribute('visibility', 'visible');
  hoverBand.setAttribute('x', bx0);
  hoverBand.setAttribute('width', Math.max(6, bx1 - bx0));
  hoverBand.setAttribute('fill', color);
  hoverLine.setAttribute('x1', x); hoverLine.setAttribute('x2', x); hoverLine.setAttribute('stroke', color);
  hoverDotW.setAttribute('cx', x); hoverDotW.setAttribute('cy', sy(D.stock[idx])); hoverDotW.setAttribute('stroke', color);
  hoverDotG.setAttribute('cx', x); hoverDotG.setAttribute('cy', sy(D.green[idx]));
  hoverDotR.setAttribute('cx', x); hoverDotR.setAttribute('cy', sy(D.w_mean[idx]));

  if (msId) {{
    const pill = document.querySelector(`.ms-pill[data-ms="${{msId}}"]`);
    if (pill) pill.classList.add('active');
    const band = document.getElementById('band-' + msId);
    if (band) band.setAttribute('opacity', '0.38');
  }}
  stockCids.forEach(cid => {{
    const n = document.getElementById(`${{D.pfx}}-schk-${{cid}}`);
    if (n) {{ n.classList.add('hi'); highlighted.push(n); }}
  }});
  refCids.forEach(cid => {{
    const n = document.getElementById(`${{D.pfx}}-rchk-${{cid}}`);
    if (n) {{ n.classList.add('hi-ref'); highlighted.push(n); }}
  }});
  readoutDesc.innerHTML = descHtml;
  readoutVals.textContent = `Step ${{sm}} | Clean Green: ${{D.green[idx]>=0?'+':''}}${{D.green[idx].toFixed(3)}} | Wrong Red: ${{D.w_mean[idx]>=0?'+':''}}${{D.w_mean[idx].toFixed(3)}} | White Stock: ${{D.stock[idx]>=0?'+':''}}${{D.stock[idx].toFixed(3)}}`;
}}

function loadDataset(dsId) {{
  curId = dsId;
  D = PAYLOAD.datasets[dsId];
  xMin = D.steps[0]; xMax = D.steps[D.steps.length - 1];
  msById = Object.fromEntries(D.milestones.map(m => [m.id, m]));

  document.querySelectorAll('.sw-btn[data-ds]').forEach(b => b.classList.toggle('active', b.dataset.ds === dsId));
  refTitle.innerHTML = `● 100% Clean Correct Answer (<code>${{D.ref_id}}</code> — single answer, NO mean)`;
  refSub.textContent = `1:1 with X-axis steps ${{xMin}}–${{xMax}}`;
  refQ.innerHTML = `<strong>Question:</strong> ${{D.ref_q_html}}`;
  refStream.innerHTML = D.ref_html;
  tokStream.innerHTML = D.stock_html;
  renderKatexOn(refQ);
  renderKatexOn(refStream);
  renderKatexOn(tokStream);

  // Pills
  pillsRow.innerHTML = D.milestones.map(ms =>
    `<button class="ms-pill" data-ms="${{ms.id}}" style="border-color:${{ms.color}};">` +
    `<span class="dot" style="background:${{ms.color}}"></span>${{escHtml(ms.label)}} ` +
    `<span class="step-tag">step ${{ms.step_mid}}</span></button>`
  ).join('');
  pillsRow.querySelectorAll('.ms-pill').forEach(btn => {{
    const trig = () => {{
      const ms = msById[btn.dataset.ms];
      const rcids = cidsInRange(D.ref_to_ref_cid, ms.step_start, ms.step_end);
      focusRange(ms.step_start, ms.step_end, ms.chunk_ids, rcids,
        `<span style="color:${{ms.color}}">● ${{ms.label}}</span> — ${{ms.desc}}`, ms.color, ms.id);
    }};
    btn.addEventListener('mouseenter', trig);
    btn.addEventListener('click', trig);
  }});

  // Rebuild SVG
  svg.innerHTML = '';
  el('rect', {{ x: pad.l, y: pad.t, width: pw, height: ph, fill: '#0d1117', rx: 4 }});
  for (const yv of [-1.0, -0.5, 0.0, 0.5, 1.0]) {{
    const y = sy(yv);
    el('line', {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: yv === 0 ? '#6e7681' : '#21262d', 'stroke-width': yv === 0 ? 1.4 : 1, 'stroke-dasharray': yv === 0 ? '6,5' : '' }});
    const t = el('text', {{ x: pad.l - 10, y: y + 4, fill: '#8b949e', 'font-size': 11.5, 'text-anchor': 'end', 'font-family': 'monospace' }});
    t.textContent = (yv > 0 ? '+' : '') + yv.toFixed(1);
  }}
  for (let s = Math.ceil(xMin / 50) * 50; s <= xMax; s += 50) {{
    const x = sx(s);
    el('line', {{ x1: x, y1: pad.t, x2: x, y2: pad.t + ph, stroke: '#21262d', 'stroke-width': 1 }});
    const t = el('text', {{ x: x, y: H - 14, fill: '#8b949e', 'font-size': 11.5, 'text-anchor': 'middle', 'font-family': 'monospace' }});
    t.textContent = 'step ' + s;
  }}
  const hdr = el('text', {{ x: pad.l + pw / 2, y: pad.t - 13, fill: '#4ade80', 'font-size': 12.5, 'font-weight': '700', 'text-anchor': 'middle' }});
  hdr.textContent = `Single 100%-Clean Correct Answer (${{D.ref_id}}, Green UP +) vs. 13 Wrong Mean (Red DOWN −) & White Stock (discovery-05)`;

  function linePath(arr) {{
    return arr.map((v, i) => (i === 0 ? 'M' : 'L') + sx(D.steps[i]).toFixed(1) + ',' + sy(v).toFixed(1)).join(' ');
  }}
  function bandPath(mean, std) {{
    const up = mean.map((v, i) => sx(D.steps[i]).toFixed(1) + ',' + sy(v + std[i]).toFixed(1));
    const dn = mean.map((v, i) => sx(D.steps[i]).toFixed(1) + ',' + sy(v - std[i]).toFixed(1)).reverse();
    return 'M' + up.join(' L') + ' L' + dn.join(' L') + ' Z';
  }}

  el('path', {{ d: bandPath(D.w_mean, D.w_std), fill: '#f85149', opacity: 0.16 }});
  el('path', {{ d: linePath(D.green), fill: 'none', stroke: '#3fb950', 'stroke-width': 3.4 }});
  el('path', {{ d: linePath(D.w_mean), fill: 'none', stroke: '#f85149', 'stroke-width': 3.0 }});
  el('path', {{ d: linePath(D.stock), fill: 'none', stroke: '#ffffff', 'stroke-width': 2.8 }});

  const msGroup = el('g', {{ id: 'ms-markers' }});
  D.milestones.forEach((ms, idx) => {{
    const i0 = ms.step_mid - xMin;
    const x = sx(ms.step_mid);
    const y = sy(D.stock[i0]);
    const x0 = sx(ms.step_start), x1 = sx(Math.max(ms.step_end, ms.step_start + 1));
    el('rect', {{ id: 'band-' + ms.id, x: x0, y: pad.t, width: Math.max(4, x1 - x0), height: ph, fill: ms.color, opacity: 0.12, class: 'ms-band' }}, msGroup);
    const ly = (idx % 2 === 0) ? (pad.t + 22) : (pad.t + ph - 14);
    el('line', {{ x1: x, y1: y, x2: x, y2: ly, stroke: ms.color, 'stroke-width': 1.2, 'stroke-dasharray': '3,3', opacity: 0.75 }}, msGroup);
    el('circle', {{ cx: x, cy: y, r: 6, fill: ms.color, stroke: '#0d1117', 'stroke-width': 2 }}, msGroup);
    const t = el('text', {{ x: x, y: ly + (idx % 2 === 0 ? -4 : 11), fill: ms.color, 'font-size': 11, 'font-weight': '700', 'text-anchor': 'middle' }}, msGroup);
    t.textContent = ms.label.replace(/^\\d+\\.\\s*/, '');
  }});

  hoverG = el('g', {{ id: 'hover-g', visibility: 'hidden' }});
  hoverBand = el('rect', {{ x: 0, y: pad.t, width: 6, height: ph, fill: '#facc15', opacity: 0.25 }}, hoverG);
  hoverLine = el('line', {{ x1: 0, y1: pad.t, x2: 0, y2: pad.t + ph, stroke: '#facc15', 'stroke-width': 2 }}, hoverG);
  hoverDotW = el('circle', {{ cx: 0, cy: 0, r: 7.5, fill: '#ffffff', stroke: '#facc15', 'stroke-width': 3 }}, hoverG);
  hoverDotG = el('circle', {{ cx: 0, cy: 0, r: 5.5, fill: '#3fb950', stroke: '#0d1117', 'stroke-width': 1.5 }}, hoverG);
  hoverDotR = el('circle', {{ cx: 0, cy: 0, r: 5.5, fill: '#f85149', stroke: '#0d1117', 'stroke-width': 1.5 }}, hoverG);

  const hitRect = el('rect', {{ x: pad.l, y: pad.t, width: pw, height: ph, fill: 'transparent' }});
  hitRect.addEventListener('mousemove', e => {{
    const rect = svg.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * W;
    const frac = Math.max(0, Math.min(1, (mx - pad.l) / pw));
    const st = Math.round(xMin + frac * (xMax - xMin));
    const idx = st - xMin;
    const cid = D.ref_to_stock_cid[idx];
    const rcid = D.ref_to_ref_cid[idx];
    const ch = D.stock_chunks[cid], rch = D.ref_chunks[rcid];
    const ms = D.milestones.find(m => st >= m.step_start && st <= m.step_end);
    if (ms) {{
      const mrcids = cidsInRange(D.ref_to_ref_cid, ms.step_start, ms.step_end);
      focusRange(ms.step_start, ms.step_end, ms.chunk_ids, mrcids,
        `<span style="color:${{ms.color}}">● ${{ms.label}}</span> · <span style="color:#4ade80">Clean:</span> <code>${{escHtml(rch?.text||'')}}</code> &nbsp;|&nbsp; <span style="color:#fff">White:</span> <code>${{escHtml(ch?.text||'')}}</code>`,
        ms.color, ms.id);
    }} else {{
      focusRange(st, st, [cid], [rcid],
        `Step ${{st}} · <span style="color:#4ade80">Clean:</span> <code>${{escHtml(rch?.text||'')}}</code> &nbsp;|&nbsp; <span style="color:#fff">White:</span> <code>${{escHtml(ch?.text||'')}}</code>`,
        '#facc15', null);
    }}
  }});
}}

refStream.addEventListener('mouseover', e => {{
  const sp = e.target.closest('.chunk');
  if (!sp) return;
  const rcid = parseInt(sp.dataset.cid, 10);
  const s0 = parseInt(sp.dataset.s0, 10), s1 = parseInt(sp.dataset.s1, 10);
  const rch = D.ref_chunks[rcid];
  const scids = cidsInRange(D.ref_to_stock_cid, s0, s1);
  const wTxt = scids.map(c => D.stock_chunks[c]?.text || '').join(' ');
  focusRange(s0, s1, scids, [rcid],
    `Steps ${{s0}}–${{s1}} · <span style="color:#4ade80">Clean:</span> <code>${{escHtml(rch?.text||'')}}</code> &nbsp;|&nbsp; <span style="color:#fff">White:</span> <code>${{escHtml(wTxt)}}</code>`,
    '#4ade80', null);
}});

tokStream.addEventListener('mouseover', e => {{
  const sp = e.target.closest('.chunk');
  if (!sp) return;
  const cid = parseInt(sp.dataset.cid, 10);
  const s0 = parseInt(sp.dataset.s0, 10), s1 = parseInt(sp.dataset.s1, 10);
  const msId = sp.dataset.ms || null;
  const rcids = cidsInRange(D.ref_to_ref_cid, s0, s1);
  if (msId && msById[msId]) {{
    const ms = msById[msId];
    const mrcids = cidsInRange(D.ref_to_ref_cid, ms.step_start, ms.step_end);
    focusRange(ms.step_start, ms.step_end, ms.chunk_ids, mrcids,
      `<span style="color:${{ms.color}}">● ${{ms.label}}</span> — ${{ms.desc}}`, ms.color, ms.id);
  }} else {{
    const ch = D.stock_chunks[cid];
    const rTxt = rcids.map(c => D.ref_chunks[c]?.text || '').join(' ');
    focusRange(s0, s1, [cid], rcids,
      `Steps ${{s0}}–${{s1}} · <span style="color:#4ade80">Clean:</span> <code>${{escHtml(rTxt)}}</code> &nbsp;|&nbsp; <span style="color:#fff">White:</span> <code>${{escHtml(ch?.text||'')}}</code>`,
      '#38bdf8', null);
  }}
}});

document.querySelectorAll('.sw-btn[data-ds]').forEach(b => {{
  b.addEventListener('click', () => loadDataset(b.dataset.ds));
}});

window.addEventListener('load', () => loadDataset(curId));
loadDataset(curId);
</script>
</body>
</html>
"""
    out_p = OUT / 'clean-viewer.html'
    out_p.write_text(page)
    print(f"Built clean-viewer.html ({len(page):,} bytes) in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
