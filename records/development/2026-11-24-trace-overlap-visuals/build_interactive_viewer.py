"""Build the interactive `viewer.html` with:
  1. Top Left: 14 Correct witnesses (black questions, green KaTeX-formatted answers).
  2. Top Right: 13 Wrong witnesses (black questions, red KaTeX-formatted answers).
  3. Below (Full Width): Interactive calculation breakdown of the white Stock failing prompt
     (`discovery-05-channel-h1`) linked bidirectionally to a full-width interactive SVG
     waveform of the 105-merge computational trace overlap (Green mean vs Red mean vs White Stock).
     - Hover ANY calculation pill (`64 J`, `40 J`, `64 - 40 = 24 J`, `24 - 13 = 11 J`, `20 J`, `NO`)
       or ANY token in the white response -> lights up its exact aligned position on the waveform!
     - Hover ANYWHERE along the waveform -> highlights the exact token & calculation in real time!
"""
from __future__ import annotations

import html
import json
from pathlib import Path
import re
import struct
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.overlap.complete_overlap import distance_path, unit_steps

OUT = Path(__file__).resolve().parent
ART = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/artifact'
DECL = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/declaration.json'


def read_gguf_tokens(path: Path) -> list[str]:
    with path.open('rb') as f:
        assert f.read(4) == b'GGUF'
        ver, n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def read_str() -> str:
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n).decode('utf-8', errors='replace')

        def skip_val(vtype: int) -> None:
            if vtype in sizes:
                f.seek(sizes[vtype], 1)
            elif vtype == 8:
                n = struct.unpack('<Q', f.read(8))[0]
                f.seek(n, 1)
            elif vtype == 9:
                et, cnt = struct.unpack('<IQ', f.read(12))
                if et in sizes:
                    f.seek(sizes[et] * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                raise ValueError(vtype)

        for _ in range(n_kv):
            k = read_str()
            vtype = struct.unpack('<I', f.read(4))[0]
            if k == 'tokenizer.ggml.tokens':
                et, cnt = struct.unpack('<IQ', f.read(12))
                assert et == 8
                return [read_str() for _ in range(cnt)]
            skip_val(vtype)
    raise RuntimeError('tokenizer.ggml.tokens not found')


def load_prompts() -> dict[str, str]:
    prompts: dict[str, str] = {}
    for p in (ROOT / 'studies/04-round-2-overlap/inputs/acquisition').glob('*-cases.json'):
        try:
            doc = json.loads(p.read_text())
            rows = doc if isinstance(doc, list) else doc.get('cases', doc.get('rows', []))
            for r in rows:
                if isinstance(r, dict) and 'id' in r and isinstance(r.get('prompt'), str):
                    prompts[r['id']] = r['prompt'].strip()
        except Exception:
            pass
    return prompts


def load_result_json(wid: str) -> dict:
    src = ROOT / 'studies/04-round-2-overlap/runs/wide-overlap/source/original-gpu0' / wid / 'result.json'
    if not src.exists():
        src = next((ROOT / 'studies/04-round-2-overlap/runs/wide-overlap').rglob(f'{wid}/result.json'))
    return json.loads(src.read_text())


def format_md_preserve_math(text: str) -> str:
    math_slots: list[str] = []

    def stash(m):
        idx = len(math_slots)
        math_slots.append(m.group(0))
        return f'@@MATH{idx}@@'

    tmp = re.sub(r'\$\$[\s\S]*?\$\$', stash, text)
    tmp = re.sub(r'\$[^\$\n]+?\$', stash, tmp)
    tmp = html.escape(tmp)
    tmp = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', tmp)
    out_lines = []
    for ln in tmp.splitlines():
        s = ln.strip()
        if s.startswith('* ') or s.startswith('- '):
            out_lines.append(f'<div class="li">&bull; {s[2:]}</div>')
        elif s == '':
            out_lines.append('<div class="sp"></div>')
        else:
            out_lines.append(f'<div class="ln">{s}</div>')
    rendered = '\n'.join(out_lines)
    for idx, mtxt in enumerate(math_slots):
        rendered = rendered.replace(f'@@MATH{idx}@@', html.escape(mtxt))
    return rendered


def find_char_span_to_tokens(pieces: list[str], pattern: str, after_tok: int = 0) -> tuple[int, int] | None:
    """Find token index range [t0, t1] (inclusive, in decode tokens) matching regex `pattern`."""
    offsets = []
    pos = 0
    for pc in pieces:
        offsets.append((pos, pos + len(pc)))
        pos += len(pc)
    full = ''.join(pieces)
    start_char = offsets[after_tok][0] if after_tok < len(offsets) else len(full)
    m = re.search(pattern, full[start_char:], flags=re.IGNORECASE)
    if not m:
        return None
    c0 = start_char + m.start()
    c1 = start_char + m.end()
    t0 = next((idx for idx, (a, b) in enumerate(offsets) if b > c0), 0)
    t1 = next((idx for idx in range(len(offsets) - 1, -1, -1) if offsets[idx][0] < c1), t0)
    return t0, max(t0, t1)


def main() -> None:
    t0 = time.monotonic()
    meta = json.loads((ART / 'metadata.json').read_text())
    decl = json.loads(DECL.read_text())
    w_doc = json.loads((ROOT / decl['witnesses']['record']).read_text())
    w_by_id = {m['id']: m for m in w_doc['members']}
    c_ids = list(meta['witnesses']['correct_members'])
    w_ids = list(meta['witnesses']['wrong_members'])
    stock_id = decl['fitting_member']  # discovery-05-channel-h1
    all_ids = c_ids + w_ids + [stock_id]

    ref_turns = np.load(ROOT / decl['reference_turns']['record'], mmap_mode='r')
    R, M, D = ref_turns.shape
    prompt_len = int(meta['prompt_mask_len'])
    ref_u = unit_steps(np.asarray(ref_turns, dtype=np.float32))

    # Unmasked rho, g_hat, alpha, g_sq
    g_sq = np.load(ART / 'g_sq.npy')
    c_gap = np.load(ART / 'c_gap.npy')
    v_pool_g = np.load(ART / 'v_pool_g.npy')
    g_hat = np.load(ART / 'g_hat.npy')
    alpha = np.load(ART / 'alpha.npy')
    valid = np.sum(g_hat * g_hat, axis=-1) > 0.5
    rho = np.where(valid, np.maximum(1.0 - (c_gap + v_pool_g) / np.where(valid, g_sq, 1.0), 0.0), 0.0)
    rho[:prompt_len, :] = 0.0
    g_norm = np.sqrt(np.maximum(g_sq, 1e-18))
    mid_proj = alpha + 0.5 * g_norm
    w_im = rho.astype(np.float64)

    n_tot = len(all_ids)
    traj_fork = np.zeros((n_tot, R), dtype=np.float64)
    stock_pairs: np.ndarray | None = None
    stock_q_len = 0

    for k, wid in enumerate(all_ids):
        m = w_by_id[wid]
        q = np.load(ROOT / m['question_turns']['record'], mmap_mode='r')
        d = np.load(ROOT / m['decode_turns']['record'], mmap_mode='r')
        u_full = np.concatenate([
            unit_steps(np.asarray(q, dtype=np.float32)),
            unit_steps(np.asarray(d, dtype=np.float32)),
        ], axis=0)
        if wid == decl['coordinate_reference']:
            pairs = np.column_stack([np.arange(R), np.arange(R)])
        else:
            pairs = np.asarray(distance_path(ref_u @ u_full.T), dtype=np.int64)
        if wid == stock_id:
            stock_pairs = pairs
            stock_q_len = int(q.shape[0])
        br = [[] for _ in range(R)]
        for i, j in pairs:
            br[int(i)].append(int(j))
        num_fork = np.zeros(R, dtype=np.float64)
        for m0 in range(0, M, 15):
            m1 = min(M, m0 + 15)
            cat = np.concatenate([
                np.asarray(q[:, m0:m1, :], dtype=np.float32),
                np.asarray(d[:, m0:m1, :], dtype=np.float32),
            ], axis=0)
            al = np.empty((R, m1 - m0, D), dtype=np.float64)
            for i in range(R):
                idxs = br[i]
                al[i] = cat[idxs[0]] if len(idxs) == 1 else cat[idxs].mean(axis=0)
            proj = np.einsum('imd,imd->im', al, g_hat[:, m0:m1, :])
            u_coord = -(proj - mid_proj[:, m0:m1]) / (0.5 * g_norm[:, m0:m1])
            u_coord = np.clip(u_coord, -3.0, 3.0)
            num_fork += np.sum(w_im[:, m0:m1] * u_coord, axis=1)
        traj_fork[k] = num_fork / M

    def smooth(y, w=3):
        kernel = np.ones(w) / w
        return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode='same'), 1, y)

    fork_s = smooth(traj_fork[:, prompt_len:], 3)
    c_mean = fork_s[:len(c_ids)].mean(axis=0)
    c_std = fork_s[:len(c_ids)].std(axis=0)
    w_mean = fork_s[len(c_ids):len(c_ids) + len(w_ids)].mean(axis=0)
    w_std = fork_s[len(c_ids):len(c_ids) + len(w_ids)].std(axis=0)
    stock_curve = fork_s[-1]
    ref_single_idx = c_ids.index('expanded-004-h1')
    ref_single_curve = fork_s[ref_single_idx]

    # Decode exact token pieces for discovery-05 (white line) and expanded-004-h1 (ref)
    sub_ckpt = ROOT / 'studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint/state.json'
    gguf_path = ROOT / json.loads(sub_ckpt.read_text())['base_identity']['file']
    vocab = read_gguf_tokens(gguf_path)

    res05 = load_result_json(stock_id)
    pieces05 = [vocab[t].replace('\u2581', ' ') for t in res05['tokens']]
    res_ref = load_result_json('expanded-004-h1')
    pieces_ref = [vocab[t].replace('\u2581', ' ') for t in res_ref['tokens']]

    # Build exact bidirectional alignment between decode token idx (0..len-1) of discovery-05 and ref step i (172..559)
    # In stock_pairs: j in [0, stock_q_len) is prompt; j >= stock_q_len is decode token (j - stock_q_len)!
    assert stock_pairs is not None
    tok05_to_ref_steps: dict[int, list[int]] = {}
    ref_step_to_tok05: dict[int, list[int]] = {}
    for i_ref, j_st in stock_pairs:
        ir = int(i_ref)
        js = int(j_st)
        if ir >= prompt_len and js >= stock_q_len:
            t_idx = js - stock_q_len
            if t_idx < len(pieces05):
                tok05_to_ref_steps.setdefault(t_idx, []).append(ir)
                ref_step_to_tok05.setdefault(ir, []).append(t_idx)

    # Map every decode token of discovery-05 to a single center ref step (interpolating if any token has none)
    tok05_ref_step: list[int] = []
    last_s = prompt_len
    for t_idx in range(len(pieces05)):
        steps = tok05_to_ref_steps.get(t_idx)
        if steps:
            last_s = int(round(sum(steps) / len(steps)))
        tok05_ref_step.append(last_s)

    # Map every ref step i in [172..559] to its primary discovery-05 decode token index & ref token text
    ref_to_tok05_idx: list[int] = []
    last_t = 0
    for ir in range(prompt_len, R):
        ts = ref_step_to_tok05.get(ir)
        if ts:
            last_t = int(round(sum(ts) / len(ts)))
        ref_to_tok05_idx.append(min(last_t, len(pieces05) - 1))

    # Extract exact calculation milestones inside discovery-05-channel-h1!
    # Print full text to debug & verify every calculation span matches accurately
    full05 = ''.join(pieces05)
    print('=== discovery-05-channel-h1 full text ===\n' + full05 + '\n=== END ===')

    # Define ordered calculation milestones to locate in discovery-05
    milestone_specs = [
        ('m_ke', '1. Initial KE = 64 J', r'64\s*\\text\{\s*J\}|64\s*J', '#38bdf8', 'Opening: KE_i = 1/2 (2)(8)^2 = 64 J'),
        ('m_pe_desc', '2. Descent PE = 40 J', r'40\s*\\text\{\s*J\}|40\s*J', '#facc15', 'Downhill gravitational energy: m·g·d = (2)(10)(2) = 40 J'),
        ('m_wrong_sub', '3. WRONG SIGN: 64 − 40 = 24 J', r'64[^=\n]{0,30}-\s*40[^=\n]{0,30}=\s*24|24\s*\\text\{\s*J\}', '#f87171', 'THE MISTAKE: subtracts 40 J instead of adding (+40 J -> 104 J)'),
        ('m_fric', '4. Friction: 24 − 13 = 11 J', r'24[^=\n]{0,35}-\s*13[^=\n]{0,30}=\s*11|11\s*\\text\{\s*J\}', '#fb923c', 'Local friction subtraction (correct minus sign on wrong 24 J input)'),
        ('m_climb', '5. Required Climb = 20 J', r'20\s*\\text\{\s*J\}|20\s*J', '#a78bfa', 'Shared climb: m·g·h = (2)(10)(1) = 20 J (flat 0.0 zone — no divergence!)'),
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
            # Collect exact aligned ref steps for tokens [t_a..t_b]
            steps_hit = []
            for tt in range(t_a, t_b + 1):
                steps_hit.extend(tok05_to_ref_steps.get(tt, [tok05_ref_step[tt]]))
            s_min = max(prompt_len, min(steps_hit))
            s_max = min(R - 1, max(steps_hit))
            s_mid = int(round(0.5 * (s_min + s_max)))
            milestones.append(dict(
                id=mid, label=label, color=color, desc=desc,
                tok_start=t_a, tok_end=t_b,
                step_start=s_min, step_end=s_max, step_mid=s_mid,
                snippet=''.join(pieces05[max(0, t_a - 6):min(len(pieces05), t_b + 6)]).strip(),
            ))
            print(f"  MILESTONE {label:32s} -> toks [{t_a}..{t_b}] -> ref steps [{s_min}..{s_max}] (mid={s_mid})")

    # Line-level physics & arithmetic grader: returns True (GREEN) if a line is physically & numerically right, False (RED) if wrong!
    def grade_line_ok(line_text: str, is_ref: bool) -> bool:
        s = line_text.strip()
        low = s.lower()
        if not s:
            return True
        if is_ref:
            # expanded-004-h1: physically wrong ONLY on 'Potential Energy gained' during a descent!
            if 'potential energy gained' in low and 'climb' not in low:
                return False
            return True
        # discovery-05-channel-h1 true values: KE_i = 64 J, descent = +40 J -> 104 J, after rough = 91 J, climb = 20 J, Verdict = YES
        if 'bottom of descent' in low and 'initial state' in low:
            return False
        if 'top of descent' in low and 'after descent' in low:
            return False
        if 'potential energy gained' in low and 'climb' not in low:
            return False
        # Wrong KE_i (= 128 J instead of 64 J)
        if re.search(r'=\s*128\b', s):
            return False
        # Wrong zero-change during descent / dropped descent
        if re.search(r'kinetic energy after descent.*64\s*\\?text', low) or re.search(r'e_1\s*=\s*64\b', low):
            return False
        if 'initial height' in low and '0' in low and 'bottom of the channel' in low:
            return False
        # Wrong descent conservation / subtraction (64 - 40 = 24, 128 - 40 = 88, KE_B + PE_B = KE_A, KE_i = PE_1 + KE_1)
        if re.search(r'64[^=\n]{0,25}-\s*40|128[^=\n]{0,25}-\s*40|=\s*24\b|=\s*88\b|ke_b\s*\+\s*pe_b\s*=\s*ke_a|ke_i\s*=\s*pe_1\s*\+\s*ke_1', low):
            return False
        # Wrong friction or carried wrong energy (11 J, 51 J, 75 J, 88 J, 24 J)
        if re.search(r'\b(11|24|51|75|88)\s*(\\text\{\s*j\}|j\b)', low):
            return False
        if 'ke_c + pe_b' in low:
            return False
        # Wrong climb height / energy (3 m, 60 J, -71 J, 71 J, 49 J)
        if re.search(r'\b(60|71|49)\s*(\\text\{\s*j\}|j\b)|-\s*71\b|h_?\{?total\}?\s*=.*3|\(\s*3\s*\\text\{\s*m\}\)|h\s*=\s*3\s*m|total height.*3', low):
            return False
        # Wrong verdict
        if re.search(r'verdict\s*=\s*no\b|will not reach', low):
            return False
        return True

    # Helper to group contiguous tokens into cleanly formatted, KaTeX-rendered, bidirectionally hoverable chunks
    seg_re = re.compile(r'(\$\$[\s\S]*?\$\$|\$[^\$\n]+?\$|\*\*[^*\n]+?\*\*|\n+|[^\s$*]+[ \t]*|\S[ \t]*)')

    def build_formatted_chunks(
        pieces: list[str],
        tok_to_steps: dict[int, list[int]],
        tok_center_step: list[int],
        id_prefix: str,
        ms_list: list[dict] | None = None,
        is_ref: bool = False,
    ) -> tuple[str, list[dict], list[int], list[int]]:
        clean_pieces = [p for p in pieces if p != '<turn|>']
        offsets = []
        cpos = 0
        for pc in clean_pieces:
            offsets.append((cpos, cpos + len(pc)))
            cpos += len(pc)
        full_clean = ''.join(clean_pieces)

        # Precompute character -> line_ok lookup
        line_spans: list[tuple[int, int, bool]] = []
        pos = 0
        for ln in full_clean.splitlines(keepends=True):
            line_spans.append((pos, pos + len(ln), grade_line_ok(ln, is_ref)))
            pos += len(ln)

        def char_is_ok(c0: int) -> bool:
            for a, b, ok in line_spans:
                if a <= c0 < b:
                    return ok
            return True

        def cr2toks(c0: int, c1: int) -> tuple[int, int]:
            t0 = next((i for i, (a, b) in enumerate(offsets) if b > c0), 0)
            t1 = next((i for i in range(len(offsets) - 1, -1, -1) if offsets[i][0] < c1), t0)
            return t0, max(t0, t1)

        out_html = []
        tok_to_cid: list[int] = [0] * max(len(pieces), 1)
        meta_list: list[dict] = []
        for m in seg_re.finditer(full_clean):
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

            ok_flag = char_is_ok(c0)
            is_math = txt.startswith('$')
            is_bold = txt.startswith('**') and txt.endswith('**')
            inner = f'<strong>{html.escape(txt[2:-2])}</strong>' if is_bold else html.escape(txt)
            cls = 'chunk math-chunk' if is_math else ('chunk head-chunk' if is_bold else 'chunk')
            cls += ' chunk-ok' if ok_flag else ' chunk-bad'
            if hit_ms:
                cls += ' ms-chunk'
                style = f' style="border-bottom:2px solid {hit_ms["color"]};"'
                ms_attr = f' data-ms="{hit_ms["id"]}"'
            else:
                style = ''
                ms_attr = ''
            meta_list.append(dict(id=cid, s0=s_min, s1=s_max, text=txt.strip(), ok=1 if ok_flag else 0, ms=hit_ms['id'] if hit_ms else None))
            out_html.append(
                f'<span class="{cls}" id="{id_prefix}-{cid}" data-cid="{cid}" data-s0="{s_min}" data-s1="{s_max}"{ms_attr}{style}>{inner}</span>'
            )
        chunk_ok_list = [c['ok'] for c in meta_list]
        return ''.join(out_html), meta_list, tok_to_cid, chunk_ok_list

    # White Stock (discovery-05-channel-h1) formatted chunks
    stock_tokens_html, chunk_meta, tok_to_chunk_id, stock_chunk_ok = build_formatted_chunks(
        pieces05, tok05_to_ref_steps, tok05_ref_step, 'chk', milestones, is_ref=False
    )
    ref_to_chunk05 = [tok_to_chunk_id[min(t, len(tok_to_chunk_id) - 1)] for t in ref_to_tok05_idx]
    stock_ok_mask = [stock_chunk_ok[min(c, len(stock_chunk_ok) - 1)] for c in ref_to_chunk05]
    for ms in milestones:
        ms['chunk_ids'] = sorted({tok_to_chunk_id[tt] for tt in range(ms['tok_start'], min(ms['tok_end'] + 1, len(tok_to_chunk_id)))})

    # Reference Correct Answer (expanded-004-h1) formatted chunks — 1:1 with X-axis steps [prompt_len..R-1]!
    ref_tok_to_steps = {t: [min(R - 1, prompt_len + t)] for t in range(len(pieces_ref))}
    ref_tok_center = [min(R - 1, prompt_len + t) for t in range(len(pieces_ref))]
    ref_tokens_html, ref_chunk_meta, ref_tok_to_cid, ref_chunk_ok = build_formatted_chunks(
        pieces_ref, ref_tok_to_steps, ref_tok_center, 'rchk', None, is_ref=True
    )
    ref_to_chunk_ref = [
        ref_tok_to_cid[min(max(0, ir - prompt_len), len(ref_tok_to_cid) - 1)]
        for ir in range(prompt_len, R)
    ]
    ref_ok_mask = [ref_chunk_ok[min(c, len(ref_chunk_ok) - 1)] for c in ref_to_chunk_ref]

    # Top-left (14 correct) & Top-right (13 wrong) cards
    prompts = load_prompts()
    clean6 = {'expanded-004-h1', 'discovery-01-channel-h1', 'discovery-15-channel-h1', 'expanded-029-h1', 'expanded-076-h1', 'expanded-078-h1'}
    lane2 = {'discovery-06-channel-h1', 'discovery-08-channel-h3', 'discovery-10-channel-h3', 'discovery-11-channel-h3', 'expanded-064-h1', 'discovery-00-channel-h3'}

    def render_cards(ids: list[str], is_correct: bool) -> str:
        out = []
        for idx, wid in enumerate(ids, 1):
            q = prompts[wid]
            a = load_result_json(wid).get('content', '').strip()
            badge = ''
            if is_correct:
                if wid in clean6:
                    btxt, bcol = ('Ref · Clean lane' if wid == 'expanded-004-h1' else 'Clean blue lane'), '#1d4ed8'
                elif wid in lane2:
                    btxt, bcol = '2nd orange lane', '#c2410c'
                else:
                    btxt, bcol = '3rd purple lane', '#7e22ce'
                badge = f'<span class="badge" style="background:{bcol}">{btxt}</span>'
            ans_cls = 'ans-green' if is_correct else 'ans-red'
            out.append(f"""
            <div class="qa-card">
              <div class="qa-head"><strong>#{idx} · {html.escape(wid)}</strong> {badge}</div>
              <div class="q-text">{format_md_preserve_math(q)}</div>
              <div class="{ans_cls}">{format_md_preserve_math(a)}</div>
            </div>""")
        return '\n'.join(out)

    left_html = render_cards(c_ids, True)
    right_html = render_cards(w_ids, False)

    # Load exact 388-step 1535D orthogonal drift Z(i) if extracted
    orth_z_path = OUT / 'orth_z_388.json'
    orth_z_data = json.loads(orth_z_path.read_text()) if orth_z_path.exists() else {}

    def smooth_z_list(vals: list[float]) -> list[float]:
        arr = np.asarray(vals, dtype=np.float64)
        sm = smooth(arr[None, :], 3)[0]
        return [round(float(x), 5) for x in sm]

    ref_z_ex = smooth_z_list(orth_z_data['ref']['z_excess']) if 'ref' in orth_z_data else [0.0] * (R - prompt_len)
    ref_z_st = smooth_z_list(orth_z_data['ref']['z_stock_orth']) if 'ref' in orth_z_data else [0.0] * (R - prompt_len)

    # Load all 22 saved training steps from Stage A (steps 0..11) + cont1 (steps 12..21) for live animation!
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
        8: ('Momentary Relapse (L_O spike)', '#f97316'),
        9: ('Recovered → 91 J / YES', '#3fb950'),
        11: ('End of Stage A', '#38bdf8'),
        13: ('cont1 · Exact 91 J / 20 J / YES', '#3fb950'),
        14: ('⚠ Unanchored Drift (L_O 15×)', '#f97316'),
        18: ('⚠ Peak Drift (L_O 20×)', '#f85149'),
    }

    frames = []
    for cum_s, phase_name, sdir in step_dirs:
        z = np.load(sdir / 'diagnostics/loss-maps.npz')
        meas = json.loads((sdir / 'measurement.json').read_text())
        sdiag = json.loads((sdir / 'subspace-diagnostics.json').read_text())
        ans_j = json.loads((sdir / 'answer.json').read_text())
        pairs_s = z['pairs']
        sp_s = z['signed_projection']

        sp_ref = np.zeros((R, M), dtype=np.float64)
        cnt_ref = np.zeros(R, dtype=np.float64)
        np.add.at(sp_ref, pairs_s[:, 0], sp_s)
        np.add.at(cnt_ref, pairs_s[:, 0], 1.0)
        sp_ref /= np.maximum(cnt_ref[:, None], 1.0)
        u_s = np.clip(1.0 - 2.0 * sp_ref / g_norm, -3.0, 3.0)
        y_raw = (w_im * u_s).sum(axis=1) / M
        y_sm = smooth(y_raw[None, prompt_len:], 3)[0]
        fork_m = float(y_raw[292:412].mean())

        toks_s = ans_j['tokens']
        q_len_s = int(pairs_s[:, 1].max()) + 1 - len(toks_s)
        pcs_s = [vocab[t].replace('\u2581', ' ') for t in toks_s]
        txt_s = ''.join(pcs_s).replace('<turn|>', '')

        av_m = re.findall(r'Available energy\s*=\s*([^\n;]+)', txt_s)
        rq_m = re.findall(r'Required energy\s*=\s*([^\n;]+)', txt_s)
        vd_m = re.findall(r'Verdict\s*=\s*(YES|NO)', txt_s)
        avail_s = av_m[-1].strip()[:24] if av_m else '?'
        req_s = rq_m[-1].strip()[:24] if rq_m else '?'
        verd_s = vd_m[-1].strip() if vd_m else '?'
        is_exact = ('91' in avail_s) and ('20' in req_s) and (verd_s == 'YES')
        is_91 = ('91' in avail_s) and (verd_s == 'YES')

        if cum_s in step_tags:
            tag_txt, tag_col = step_tags[cum_s]
        elif is_exact:
            tag_txt, tag_col = 'Exact 91 J / 20 J / YES', '#3fb950'
        elif is_91:
            tag_txt, tag_col = '91 J / YES (climb wording shift)', '#38bdf8'
        elif cum_s < 3:
            tag_txt, tag_col = 'Pre-flip (still 11 J / NO)', '#f87171'
        else:
            tag_txt, tag_col = 'Unanchored Drift (cont1)', '#f97316'

        # Build exact bidirectional alignment + per-step GREEN/RED correctness mask for this step's response!
        if cum_s == 0:
            f_html = stock_tokens_html
            f_chunks = chunk_meta
            f_ref_to_cid = ref_to_chunk05
            f_ok_mask = stock_ok_mask
            curve_out = [round(float(x), 4) for x in stock_curve]
        else:
            t2r: dict[int, list[int]] = {}
            r2t: dict[int, list[int]] = {}
            for i_r, j_c in pairs_s:
                ir, jc = int(i_r), int(j_c)
                if ir >= prompt_len and jc >= q_len_s:
                    ti = jc - q_len_s
                    if ti < len(pcs_s):
                        t2r.setdefault(ti, []).append(ir)
                        r2t.setdefault(ir, []).append(ti)
            tc_s: list[int] = []
            ls = prompt_len
            for ti in range(len(pcs_s)):
                st_l = t2r.get(ti)
                if st_l:
                    ls = int(round(sum(st_l) / len(st_l)))
                tc_s.append(ls)
            r2t_idx: list[int] = []
            lt = 0
            for ir in range(prompt_len, R):
                tl = r2t.get(ir)
                if tl:
                    lt = int(round(sum(tl) / len(tl)))
                r2t_idx.append(min(lt, max(len(pcs_s) - 1, 0)))
            f_html, f_chunks, f_t2c, f_chk_ok = build_formatted_chunks(pcs_s, t2r, tc_s, f'f{cum_s}-chk', None, is_ref=False)
            f_ref_to_cid = [f_t2c[min(t, len(f_t2c) - 1)] for t in r2t_idx]
            f_ok_mask = [f_chk_ok[min(c, len(f_chk_ok) - 1)] for c in f_ref_to_cid]
            curve_out = [round(float(x), 4) for x in y_sm]

        l_sig_v = float(meas['objective'])
        l_o_v = float(sdiag['readonly_watchdog']['readonly_l_o_rms'])
        zk = f'step_{cum_s}'
        f_z_ex = smooth_z_list(orth_z_data[zk]['z_excess']) if zk in orth_z_data else [0.0] * (R - prompt_len)
        f_z_st = smooth_z_list(orth_z_data[zk]['z_stock_orth']) if zk in orth_z_data else [0.0] * (R - prompt_len)
        frames.append(dict(
            step=cum_s,
            phase=phase_name,
            tag=tag_txt,
            tag_color=tag_col,
            l_sig=round(l_sig_v, 6),
            l_o=round(l_o_v, 6),
            l_sum=round(l_sig_v + l_o_v, 6),
            fork_mean=round(fork_m, 4),
            avail=avail_s,
            req=req_s,
            verdict=verd_s,
            is_exact=is_exact,
            is_91=is_91,
            curve=curve_out,
            z_excess=f_z_ex,
            z_stock=f_z_st,
            ok_mask=f_ok_mask,
            html=f_html,
            chunks=f_chunks,
            ref_to_chunk=f_ref_to_cid,
        ))

    all_z_ex = [v for f in frames for v in f['z_excess']] + ref_z_ex
    all_z_st = [v for f in frames for v in f['z_stock']] + ref_z_st
    z_max_ex = max(float(np.percentile(all_z_ex, 99.5)), 0.05) if all_z_ex else 0.15
    z_max_st = max(float(np.percentile(all_z_st, 99.5)), 0.05) if all_z_st else 0.15

    # Pack exact JSON data for the interactive full-width 3D (X, Y, Z) waveform + 22-step replay animation!
    plot_data = dict(
        prompt_len=prompt_len,
        steps=list(range(prompt_len, R)),
        ref_curve=[round(float(x), 4) for x in ref_single_curve],
        ref_z_excess=ref_z_ex,
        ref_z_stock=ref_z_st,
        ref_ok_mask=ref_ok_mask,
        z_max_excess=round(z_max_ex, 4),
        z_max_stock=round(z_max_st, 4),
        c_mean=[round(float(x), 4) for x in c_mean],
        w_mean=[round(float(x), 4) for x in w_mean],
        stock=[round(float(x), 4) for x in stock_curve],
        ref_to_chunk05=ref_to_chunk05,
        chunks=chunk_meta,
        ref_to_chunk_ref=ref_to_chunk_ref,
        ref_chunks=ref_chunk_meta,
        milestones=milestones,
        frames=frames,
    )

    pills_html = '\n'.join(
        f'<button class="ms-pill" data-ms="{ms["id"]}" data-s0="{ms["step_start"]}" data-s1="{ms["step_end"]}" data-sm="{ms["step_mid"]}" '
        f'style="border-color:{ms["color"]}; color:#f8fafc;">'
        f'<span class="dot" style="background:{ms["color"]}"></span>{html.escape(ms["label"])} '
        f'<span class="step-tag">step {ms["step_mid"]}</span></button>'
        for ms in milestones
    )

    stock_q_html = format_md_preserve_math(prompts[stock_id])
    ref_q_html = format_md_preserve_math(prompts['expanded-004-h1'])

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Interactive Computational Trace Overlap — 14 Correct vs 13 Wrong</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {{
    delimiters: [
      {{left: '$$', right: '$$', display: true}},
      {{left: '$', right: '$', display: false}},
      {{left: '\\\\(', right: '\\\\)', display: false}},
      {{left: '\\\\[', right: '\\\\]', display: true}}
    ],
    throwOnError: false
  }});"></script>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 14px 18px 28px;
    background: #f5f7fa; color: #111827;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  h1 {{ margin: 0 0 10px; font-size: 19px; font-weight: 700; color: #0f172a; }}
  .top-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px;
  }}
  .col {{
    background: #fff; border: 1px solid #d1d5db; border-radius: 10px;
    display: flex; flex-direction: column; height: 36vh; min-height: 260px; overflow: hidden;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
  }}
  .col-header {{
    padding: 9px 14px; font-weight: 700; font-size: 13.5px; border-bottom: 1px solid #e5e7eb;
  }}
  .col-left .col-header {{ background: #ecfdf5; color: #065f46; }}
  .col-right .col-header {{ background: #fef2f2; color: #991b1b; }}
  .col-scroll {{ position: relative; overflow-y: auto; padding: 10px 14px; flex: 1; }}
  .qa-card {{ border-bottom: 1px solid #e5e7eb; padding: 8px 0 12px; margin-bottom: 8px; }}
  .qa-card:last-child {{ border-bottom: none; }}
  .qa-head {{ font-size: 12px; color: #374151; margin-bottom: 5px; display: flex; align-items: center; gap: 8px; }}
  .badge {{ color: #fff; font-size: 10.5px; font-weight: 600; padding: 2px 7px; border-radius: 999px; }}
  .q-text {{ color: #000; font-size: 12.5px; line-height: 1.45; margin-bottom: 7px; font-weight: 600; }}
  .ans-green {{
    color: #14532d; background: #f0fdf4; border-left: 3px solid #16a34a;
    padding: 8px 10px; font-size: 12.5px; line-height: 1.5; border-radius: 4px;
  }}
  .ans-red {{
    color: #991b1b; background: #fef2f2; border-left: 3px solid #dc2626;
    padding: 8px 10px; font-size: 12.5px; line-height: 1.5; border-radius: 4px;
  }}
  .ln {{ margin: 2px 0; }} .li {{ margin: 2px 0 2px 12px; }} .sp {{ height: 5px; }}
  .katex-display {{ margin: 5px 0 !important; overflow-x: auto; }}

  /* Interactive White-Line + Waveform Section (full width) */
  .viz-panel {{
    width: 100%; background: #0d1117; color: #e6edf3;
    border-radius: 12px; padding: 14px 16px 16px; border: 1px solid #30363d;
    box-shadow: 0 3px 12px rgba(0,0,0,0.18);
  }}
  .viz-title {{
    font-size: 15px; font-weight: 700; color: #f0f6fc; margin-bottom: 4px;
  }}
  .viz-sub {{
    font-size: 12.5px; color: #8b949e; margin-bottom: 10px;
  }}
  .pills-row {{
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px;
  }}
  .ms-pill {{
    background: #161b22; border: 1.5px solid #30363d; border-radius: 999px;
    padding: 6px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer;
    display: inline-flex; align-items: center; gap: 7px; transition: transform 0.1s, background 0.15s;
  }}
  .ms-pill:hover, .ms-pill.active {{
    background: #21262d; transform: translateY(-1px); box-shadow: 0 0 0 2px rgba(255,255,255,0.22);
  }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .step-tag {{ font-size: 11px; color: #8b949e; font-weight: 500; }}

  .svg-box {{
    width: 100%; background: #161b22; border: 1px solid #30363d; border-radius: 8px;
    padding: 6px; position: relative;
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
  .stock-box {{
    background: #161b22; border: 1px solid #30363d; border-radius: 8px;
    padding: 10px 14px;
  }}
  .ref-box {{
    border-top: 3px solid #3fb950;
  }}
  .white-box {{
    border-top: 3px solid #ffffff;
  }}
  .stock-head {{
    font-size: 12.5px; font-weight: 700; color: #f0f6fc; margin-bottom: 6px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }}
  .stock-q {{
    font-size: 11.5px; color: #c9d1d9; padding-bottom: 8px; margin-bottom: 8px;
    border-bottom: 1px solid #30363d; line-height: 1.45;
  }}
  .tok-stream {{
    position: relative;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px; line-height: 1.82; color: #e6edf3;
    padding: 4px 2px;
  }}
  .chunk {{
    border-radius: 4px; padding: 1px 2px; cursor: pointer; transition: background 0.08s;
  }}
  .math-chunk {{
    padding: 2px 5px; margin: 0 2px; background: rgba(148, 163, 184, 0.10);
    border-radius: 5px; display: inline-block;
  }}
  .head-chunk {{
    color: #93c5fd; font-size: 13.5px; display: inline-block; margin-top: 4px;
  }}
  .ref-box .head-chunk {{
    color: #86efac;
  }}
  .chunk:hover {{ background: rgba(56, 189, 248, 0.30) !important; color: #fff; }}
  .chunk.hi {{
    background: #facc15 !important; color: #000 !important;
    box-shadow: 0 0 0 2px #facc15;
  }}
  .chunk.hi .katex {{ color: #000 !important; }}
  .chunk.hi-ref {{
    background: #4ade80 !important; color: #000 !important;
    box-shadow: 0 0 0 2px #4ade80;
  }}
  .chunk.hi-ref .katex {{ color: #000 !important; }}
  .chunk-bad {{
    background: rgba(239, 68, 68, 0.22);
    color: #fecaca;
    border-bottom: 1.5px solid rgba(239, 68, 68, 0.7);
  }}
  .chunk-ok.math-chunk {{
    background: rgba(34, 197, 94, 0.14);
    border-bottom: 1.5px solid rgba(34, 197, 94, 0.45);
  }}

  /* Training Replay Animation Controls */
  .replay-bar {{
    background: #161b22; border: 1px solid #30363d; border-radius: 10px;
    padding: 10px 14px; margin-bottom: 10px;
  }}
  .replay-top {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 8px;
  }}
  .play-btn {{
    background: #238636; color: #fff; border: 1px solid #2ea043; border-radius: 8px;
    padding: 6px 14px; font-size: 13px; font-weight: 700; cursor: pointer;
    display: inline-flex; align-items: center; gap: 6px;
  }}
  .play-btn:hover {{ background: #2ea043; }}
  .play-btn.playing {{ background: #d97706; border-color: #f59e0b; }}
  .ctrl-btn {{
    background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 7px;
    padding: 5px 10px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }}
  .ctrl-btn:hover {{ background: #30363d; }}
  .ctrl-btn.active {{ background: #1f6feb; border-color: #58a6ff; color: #fff; }}
  .step-slider {{
    flex: 1; min-width: 180px; accent-color: #38bdf8; cursor: pointer;
  }}
  .step-badge {{
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; color: #fff;
  }}
  .replay-metrics {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; font-size: 12px; color: #c9d1d9; margin-bottom: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .jumps-row {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
  }}
  .jump-btn {{
    background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px;
    padding: 3px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
  }}
  .jump-btn:hover, .jump-btn.active {{
    background: #1f6feb33; border-color: #58a6ff; color: #fff;
  }}
  svg#spark {{ width: 100%; height: 54px; display: block; margin-top: 6px; cursor: pointer; }}
</style>
</head>
<body>
  <h1>Gemma 4 E2B Physics (6187e13e) — 14 Correct vs. 13 Wrong Witnesses &amp; Interactive Computational Path</h1>

  <div id="qa-columns" class="top-grid">
    <section class="col col-left">
      <div class="col-header">14 Correct Answers (Questions in Black · Correct Answers in Green)</div>
      <div class="col-scroll">{left_html}</div>
    </section>
    <section class="col col-right">
      <div class="col-header">13 Wrong Answers (Questions in Black · Wrong Answers in Red)</div>
      <div class="col-scroll">{right_html}</div>
    </section>
  </div>

  <section class="viz-panel">
    <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin-bottom:4px;">
      <div class="viz-title" style="margin:0;">2-Line Path &amp; 1 PM Training Replay (Steps 0 → 21) — Green where RIGHT · Red where WRONG</div>
      <a href="clean-viewer.html" style="background:#14532d; color:#fff; border:1px solid #3fb950; border-radius:7px; padding:4px 10px; font-size:12px; font-weight:600; text-decoration:none;">View 100%-Clean Reference (expanded-039-h3) →</a>
    </div>
    <div class="viz-sub"><strong>Only 2 lines (13-wrong mean removed):</strong> Thinner line = Reference (<code>expanded-004-h1</code>, green where right · red on "PE gained") · <strong>Bold animated line</strong> = Training trace (<code>discovery-05-channel-h1</code>, green where right · red where wrong · dashed ghost = Step 0 Stock)</div>

    <div class="replay-bar">
      <div class="replay-top">
        <button class="play-btn" id="btn-play">▶ Play Training Replay</button>
        <button class="ctrl-btn" id="btn-prev" title="Previous training step">⏮</button>
        <button class="ctrl-btn" id="btn-next" title="Next training step">⏭</button>
        <input class="step-slider" id="step-slider" type="range" min="0" max="21" step="1" value="0">
        <span style="font-size:12px; color:#8b949e;">Speed:</span>
        <button class="ctrl-btn spd-btn" data-spd="0.5">0.5×</button>
        <button class="ctrl-btn spd-btn active" data-spd="1">1×</button>
        <button class="ctrl-btn spd-btn" data-spd="2">2×</button>
        <span class="step-badge" id="step-badge" style="background:#f85149;">Step 0 / 21 · Stock Baseline</span>
      </div>
      <div class="replay-metrics">
        <span id="metric-main"><strong>Step 0 (Stage A)</strong> · Output: Avail=11 J | Req=20 J | Verdict=NO</span>
        <span id="metric-nums">L_sig: 0.002103 | L_O (drift): 0.001504 | L_sig+L_O: 0.003607 | Fork: -0.278</span>
      </div>
      <div class="jumps-row">
        <span style="font-size:11px; color:#8b949e; margin-right:2px;">Jump to:</span>
        <button class="jump-btn active" data-step="0">0 · Stock (11 J / NO)</button>
        <button class="jump-btn" data-step="3">3 · ★ FLIP (91 J / YES)</button>
        <button class="jump-btn" data-step="4">4 · ★ Peak Signal (−81%)</button>
        <button class="jump-btn" data-step="7">7 · ★ Best L_sig+L_O</button>
        <button class="jump-btn" data-step="8">8 · Relapse</button>
        <button class="jump-btn" data-step="9">9 · Recovered</button>
        <button class="jump-btn" data-step="13">13 · cont1 Exact</button>
        <button class="jump-btn" data-step="18">18 · cont1 Drift (20× L_O)</button>
      </div>
      <svg id="spark" viewBox="0 0 1280 54" preserveAspectRatio="none"></svg>
    </div>

    <div class="pills-row" id="pills-row">
      {pills_html}
    </div>

    <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px; padding:6px 10px; background:#161b22; border:1px solid #30363d; border-radius:8px;">
      <div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
        <span style="font-size:11.5px; color:#8b949e; font-weight:600;">Camera:</span>
        <button class="ctrl-btn cam-btn active" data-cam="iso">3D Orbit (Drag)</button>
        <button class="ctrl-btn cam-btn" data-cam="front">Front (X–Y Signal)</button>
        <button class="ctrl-btn cam-btn" data-cam="top">Top-Down (X–Z Drift)</button>
        <button class="ctrl-btn cam-btn" data-cam="side">Side (Y–Z Phase)</button>
      </div>
      <div style="display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
        <span style="font-size:11.5px; color:#f59e0b; font-weight:600;">Z-axis (1,535 orth dims):</span>
        <button class="ctrl-btn zmode-btn active" data-zm="excess">Manifold Drift (L_O)</button>
        <button class="ctrl-btn zmode-btn" data-zm="stock">Sideways Move from Stock</button>
      </div>
    </div>

    <div class="svg-box" style="padding:4px;">
      <canvas id="wave3d" style="width:100%; height:440px; display:block; cursor:grab; border-radius:6px;"></canvas>
    </div>

    <div class="readout-bar">
      <div class="readout-main" id="readout-desc">Press <strong>▶ Play Training Replay</strong> above to watch the white Stock line lift off onto the green path — or hover anywhere on the graph to compare both texts side by side!</div>
      <div class="readout-vals" id="readout-vals">Step — | Green: — | Red: — | Live Trace: —</div>
    </div>

    <div class="compare-grid">
      <div class="stock-box ref-box">
        <div class="stock-head">
          <span style="color:#4ade80;">● Correct Reference (<code>expanded-004-h1</code> — X-axis anchor)</span>
          <span style="font-weight:400; color:#8b949e; font-size:11px;">1:1 with graph steps 172–559</span>
        </div>
        <div class="stock-q"><strong>Question:</strong> {ref_q_html}</div>
        <div class="tok-stream" id="ref-stream">{ref_tokens_html}</div>
      </div>
      <div class="stock-box white-box" id="live-box">
        <div class="stock-head">
          <span id="live-box-title">● Training Step 0 · Stock (<code>discovery-05-channel-h1</code>)</span>
          <span style="font-weight:400; color:#8b949e; font-size:11px;">Live output synced to animation</span>
        </div>
        <div class="stock-q"><strong>Question:</strong> {stock_q_html}</div>
        <div class="tok-stream" id="tok-stream"></div>
      </div>
    </div>
  </section>

<script>
const D = {json.dumps(plot_data)};

const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) {{
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  parent.appendChild(n);
  return n;
}}

// ==================== 3D (X, Y, Z) INTERACTIVE CANVAS ENGINE ====================
const canvas = document.getElementById('wave3d');
const ctx = canvas.getContext('2d');
const xMin = D.steps[0], xMax = D.steps[D.steps.length - 1];
const yMin = -1.15, yMax = 1.20;

const FRAMES = D.frames;
let curStep = 0;
let zMode = 'excess'; // 'excess' (Manifold Drift L_O) | 'stock' (Sideways Move from Stock)
let curY = FRAMES[0].curve.slice();
let curZ = FRAMES[0].z_excess.slice();
let isPlaying = false;
let playSpeed = 1.0;
let animRaf = null;
let animStartTs = 0;
let animFromStep = 0;

// Camera state (radians): default crisp 3D isometric orbit!
let camYaw = -0.44;
let camPitch = 0.34;
let camZoom = 1.0;
let targetYaw = camYaw, targetPitch = camPitch, targetZoom = camZoom;
let camAnimRaf = null;

// Hover highlight state in 3D
let hoverIdx = -1;
let hoverBandRange = null; // [s0, s1]
let hoverColor = '#facc15';

function zMaxCur() {{ return zMode === 'excess' ? D.z_max_excess : D.z_max_stock; }}
function refZArr() {{ return zMode === 'excess' ? D.ref_z_excess : D.ref_z_stock; }}
function frameZArr(s) {{ return zMode === 'excess' ? FRAMES[s].z_excess : FRAMES[s].z_stock; }}

// Normalize world coordinates into 3D box: X in [-1.55, 1.55], Y in [-0.78, 0.78], Z in [-0.55, +0.65]
function worldPt(stepVal, yVal, zVal) {{
  const nx = -1.55 + ((stepVal - xMin) / (xMax - xMin)) * 3.10;
  const ny = -0.78 + ((yVal - yMin) / (yMax - yMin)) * 1.56;
  const zf = Math.min(1.25, Math.max(0.0, zVal / Math.max(zMaxCur(), 1e-4)));
  const nz = -0.50 + zf * 1.15;
  return [nx, ny, nz];
}}

function project3D(wx, wy, wz, cw, ch) {{
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  // Rotate around Y (yaw)
  const x1 = wx * cy + wz * sy;
  const z1 = -wx * sy + wz * cy;
  // Rotate around X (pitch)
  const y2 = wy * cp - z1 * sp;
  const z2 = wy * sp + z1 * cp;
  // Perspective projection
  const fov = 4.5;
  const dist = fov / (fov - z2 * 0.65);
  const scale = Math.min(cw / 3.9, ch / 2.25) * camZoom;
  return {{
    sx: cw * 0.50 + x1 * scale * dist,
    sy: ch * 0.52 - y2 * scale * dist,
    depth: z2,
    dist: dist,
  }};
}}

let lastProjLive = [];

function drawLine3D(pA, pB, color, lw = 1, dash = [], alpha = 1.0) {{
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(pA.sx, pA.sy);
  ctx.lineTo(pB.sx, pB.sy);
  ctx.stroke();
  ctx.restore();
}}

function drawColoredCurve3D(yArr, zArr, okMask, lw, greenCol, redCol, alpha = 1.0, addHalo = false, cw = 1320, ch = 440) {{
  const n = D.steps.length;
  const pts = new Array(n);
  for (let i = 0; i < n; i++) {{
    const [wx, wy, wz] = worldPt(D.steps[i], yArr[i], zArr[i]);
    pts[i] = project3D(wx, wy, wz, cw, ch);
  }}
  if (addHalo) {{
    ctx.save();
    ctx.globalAlpha = alpha * 0.9;
    ctx.strokeStyle = '#0d1117';
    ctx.lineWidth = lw + 3.0;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < n; i++) {{
      if (i === 0) ctx.moveTo(pts[i].sx, pts[i].sy);
      else ctx.lineTo(pts[i].sx, pts[i].sy);
    }}
    ctx.stroke();
    ctx.restore();
  }}
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.lineWidth = lw;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  let start = 0;
  while (start < n - 1) {{
    const ok = okMask[start];
    let end = start + 1;
    while (end < n - 1 && okMask[end] === ok) end++;
    ctx.strokeStyle = ok ? greenCol : redCol;
    ctx.beginPath();
    for (let k = start; k <= end; k++) {{
      if (k === start) ctx.moveTo(pts[k].sx, pts[k].sy);
      else ctx.lineTo(pts[k].sx, pts[k].sy);
    }}
    ctx.stroke();
    start = end;
  }}
  ctx.restore();
  return pts;
}}

function draw3D() {{
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.max(600, Math.round(rect.width));
  const ch = Math.max(380, Math.round(rect.height));
  if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {{
    canvas.width = Math.round(cw * dpr);
    canvas.height = Math.round(ch * dpr);
  }}
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#0d1117';
  ctx.fillRect(0, 0, cw, ch);

  const zMax = zMaxCur();
  const P = (s, y, z) => {{
    const [wx, wy, wz] = worldPt(s, y, z);
    return project3D(wx, wy, wz, cw, ch);
  }};

  // 1) Shaded THE FORK (292-412) & Shared Climb (412-512) back-wall bands on Z=0 healthy plane
  function fillQuad(pts, color, alpha) {{
    ctx.save(); ctx.globalAlpha = alpha; ctx.fillStyle = color;
    ctx.beginPath();
    pts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy));
    ctx.closePath(); ctx.fill(); ctx.restore();
  }}
  fillQuad([P(292, yMin, 0), P(412, yMin, 0), P(412, yMax, 0), P(292, yMax, 0)], '#3fb950', 0.07);
  fillQuad([P(412, yMin, 0), P(512, yMin, 0), P(512, yMax, 0), P(412, yMax, 0)], '#8b949e', 0.06);

  // Subtle hover range band on Z=0 wall
  if (hoverBandRange) {{
    const [hs0, hs1] = hoverBandRange;
    fillQuad([P(hs0, yMin, 0), P(Math.max(hs1, hs0 + 2), yMin, 0), P(Math.max(hs1, hs0 + 2), yMax, 0), P(hs0, yMax, 0)], hoverColor, 0.16);
  }}

  // 2) Floor plane (Y = yMin, Z = 0 -> zMax): amber-tinted depth grid showing Z orthogonal drift!
  fillQuad([P(xMin, yMin, 0), P(xMax, yMin, 0), P(xMax, yMin, zMax), P(xMin, yMin, zMax)], '#f59e0b', 0.045);
  for (let zi = 0; zi <= 4; zi++) {{
    const zv = (zi / 4) * zMax;
    drawLine3D(P(xMin, yMin, zv), P(xMax, yMin, zv), zi === 0 ? '#475569' : '#334155', zi === 0 ? 1.4 : 0.9, zi === 0 ? [] : [3, 4], zi === 0 ? 0.85 : 0.55);
    if (zi > 0 && Math.abs(camYaw) + Math.abs(camPitch) > 0.08) {{
      const lp = P(xMax, yMin, zv);
      ctx.save(); ctx.fillStyle = '#f59e0b'; ctx.font = '10.5px ui-monospace, monospace'; ctx.textAlign = 'left';
      ctx.fillText('Z=' + zv.toFixed(2), lp.sx + 6, lp.sy + 3); ctx.restore();
    }}
  }}
  for (let s = 200; s <= 550; s += 50) {{
    drawLine3D(P(s, yMin, 0), P(s, yMin, zMax), '#334155', 0.8, [3, 4], 0.45);
  }}

  // 3) Back wall (Z = 0 healthy plane): Y grid + X step lines
  for (const yv of [-1.0, -0.5, 0.0, 0.5, 1.0]) {{
    drawLine3D(P(xMin, yv, 0), P(xMax, yv, 0), yv === 0 ? '#6e7681' : '#21262d', yv === 0 ? 1.4 : 1.0, yv === 0 ? [6, 5] : [], 0.9);
    const yp = P(xMin, yv, 0);
    ctx.save(); ctx.fillStyle = '#8b949e'; ctx.font = '11px ui-monospace, monospace'; ctx.textAlign = 'right';
    ctx.fillText((yv > 0 ? '+' : '') + yv.toFixed(1), yp.sx - 8, yp.sy + 4); ctx.restore();
  }}
  for (let s = 200; s <= 550; s += 50) {{
    drawLine3D(P(s, yMin, 0), P(s, yMax, 0), '#21262d', 1.0, [], 0.8);
    const xp = P(s, yMin, zMax * (Math.abs(camPitch) > 0.5 ? 1.0 : 0.0));
    ctx.save(); ctx.fillStyle = '#8b949e'; ctx.font = '10.5px ui-monospace, monospace'; ctx.textAlign = 'center';
    ctx.fillText('step ' + s, xp.sx, xp.sy + 14); ctx.restore();
  }}

  // Axis frame edges & titles
  drawLine3D(P(xMin, yMin, 0), P(xMin, yMax, 0), '#475569', 1.3);
  drawLine3D(P(xMin, yMin, 0), P(xMin, yMin, zMax), '#f59e0b', 1.6);
  drawLine3D(P(xMax, yMin, 0), P(xMax, yMin, zMax), '#f59e0b', 1.2, [4, 3], 0.6);

  // Region headers along top of Z=0 back wall
  ctx.save(); ctx.font = 'bold 11px -apple-system, sans-serif'; ctx.textAlign = 'center';
  const hdrs = [
    [232, 'Opening', '#8b949e'],
    [352, 'THE FORK (292–412): Correct UP (+) · Wrong DOWN (−)', '#3fb950'],
    [462, 'Shared Climb', '#c9d1d9'],
    [536, 'Verdict', '#d2a8ff'],
  ];
  for (const [st, txt, col] of hdrs) {{
    const hp = P(st, yMax + 0.06, 0);
    ctx.fillStyle = col; ctx.fillText(txt, hp.sx, hp.sy);
  }}
  // Z-axis label
  if (Math.abs(camYaw) + Math.abs(camPitch) > 0.08) {{
    const zLblP = P(xMin, yMin - 0.08, zMax * 0.58);
    ctx.fillStyle = '#f59e0b'; ctx.font = 'bold 11.5px -apple-system, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(zMode === 'excess' ? 'Z: Orthogonal Drift (L_O ⊥)' : 'Z: Orth Move from Stock', zLblP.sx - 18, zLblP.sy + 12);
  }}
  ctx.restore();

  // 4) Back-wall Z=0 shadow of active curve + amber depth tether ribs (instant 3D depth cue!)
  const n = D.steps.length;
  if (Math.abs(camYaw) + Math.abs(camPitch) > 0.06) {{
    // Faint shadow on Z=0 wall
    ctx.save(); ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1.1; ctx.globalAlpha = 0.22;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {{
      const sp = P(D.steps[i], curY[i], 0);
      if (i === 0) ctx.moveTo(sp.sx, sp.sy); else ctx.lineTo(sp.sx, sp.sy);
    }}
    ctx.stroke(); ctx.restore();

    // Amber tether ribs from Z=0 back wall out to (X, Y, Z) wherever Z is noticeable!
    for (let i = 0; i < n; i += 8) {{
      if (curZ[i] > zMax * 0.05) {{
        const p0 = P(D.steps[i], curY[i], 0);
        const p1 = P(D.steps[i], curY[i], curZ[i]);
        drawLine3D(p0, p1, '#f59e0b', 1.1, [], Math.min(0.65, 0.18 + (curZ[i] / zMax) * 0.55));
      }}
    }}
  }}

  // 5) Step-0 Ghost Stock line (dashed) when replaying Step > 0
  if (curStep > 0) {{
    const gz = frameZArr(0);
    ctx.save(); ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1.4; ctx.setLineDash([5, 4]); ctx.globalAlpha = 0.30;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {{
      const gp = P(D.steps[i], FRAMES[0].curve[i], gz[i]);
      if (i === 0) ctx.moveTo(gp.sx, gp.sy); else ctx.lineTo(gp.sx, gp.sy);
    }}
    ctx.stroke(); ctx.restore();
  }}

  // 6) LINE 1: Reference Correct Answer (expanded-004-h1) — green where right, red on "PE gained"
  drawColoredCurve3D(D.ref_curve, refZArr(), D.ref_ok_mask, 2.5, '#4ade80', '#f87171', 0.72, false, cw, ch);

  // 7) LINE 2: Bold Animated Training Trace (discovery-05-channel-h1) — green where right, red where wrong!
  lastProjLive = drawColoredCurve3D(curY, curZ, FRAMES[curStep].ok_mask, 3.8, '#22c55e', '#ef4444', 1.0, true, cw, ch);

  // 8) Step-0 milestone markers (full when curStep===0, subtle otherwise)
  const msAlpha = curStep === 0 ? 0.95 : 0.16;
  D.milestones.forEach((ms, idx) => {{
    const i0 = ms.step_mid - xMin;
    const pPt = P(ms.step_mid, FRAMES[0].curve[i0], frameZArr(0)[i0]);
    const pLbl = P(ms.step_mid, idx % 2 === 0 ? (yMax - 0.10) : (yMin + 0.10), 0);
    drawLine3D(pPt, pLbl, ms.color, 1.1, [3, 3], msAlpha * 0.75);
    ctx.save(); ctx.globalAlpha = msAlpha;
    ctx.beginPath(); ctx.arc(pPt.sx, pPt.sy, 5.2, 0, Math.PI * 2);
    ctx.fillStyle = ms.color; ctx.fill(); ctx.strokeStyle = '#0d1117'; ctx.lineWidth = 1.8; ctx.stroke();
    ctx.fillStyle = ms.color; ctx.font = 'bold 10.5px -apple-system, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(ms.label.replace(/^\\d+\\.\\s*/, ''), pLbl.sx, pLbl.sy + (idx % 2 === 0 ? -5 : 12));
    ctx.restore();
  }});

  // 9) Interactive Hover Spotlight in 3D!
  if (hoverIdx >= 0 && hoverIdx < n) {{
    const st = D.steps[hoverIdx];
    const pLive = P(st, curY[hoverIdx], curZ[hoverIdx]);
    const pLive0 = P(st, curY[hoverIdx], 0);
    const pRef = P(st, D.ref_curve[hoverIdx], refZArr()[hoverIdx]);
    drawLine3D(P(st, yMin, 0), P(st, yMax, 0), hoverColor, 1.6, [], 0.8);
    drawLine3D(pLive0, pLive, '#f59e0b', 2.2, [], 0.95);
    // Dot on Ref
    ctx.save();
    ctx.beginPath(); ctx.arc(pRef.sx, pRef.sy, 5.8, 0, Math.PI * 2);
    ctx.fillStyle = D.ref_ok_mask[hoverIdx] ? '#4ade80' : '#f87171'; ctx.fill();
    ctx.strokeStyle = '#0d1117'; ctx.lineWidth = 1.8; ctx.stroke();
    // Dot on Live Trace
    ctx.beginPath(); ctx.arc(pLive.sx, pLive.sy, 7.6, 0, Math.PI * 2);
    ctx.fillStyle = FRAMES[curStep].ok_mask[hoverIdx] ? '#22c55e' : '#ef4444'; ctx.fill();
    ctx.strokeStyle = hoverColor; ctx.lineWidth = 2.8; ctx.stroke();
    ctx.restore();
  }}

  // Subtle corner hint
  ctx.save(); ctx.fillStyle = '#6e7681'; ctx.font = '10.5px -apple-system, sans-serif'; ctx.textAlign = 'right';
  ctx.fillText('Drag to rotate 3D · Scroll to zoom · Hover curve to sync text', cw - 12, ch - 10);
  ctx.restore();
}}

// Smooth camera preset transitions
const CAM_PRESETS = {{
  iso:   {{ yaw: -0.44, pitch: 0.34, zoom: 1.0 }},
  front: {{ yaw: 0.0,   pitch: 0.0,  zoom: 1.08 }},
  top:   {{ yaw: 0.0,   pitch: 1.48, zoom: 1.0 }},
  side:  {{ yaw: -1.52, pitch: 0.05, zoom: 1.05 }},
}};

function animateCameraTo(yaw, pitch, zoom) {{
  targetYaw = yaw; targetPitch = pitch; targetZoom = zoom;
  if (camAnimRaf) cancelAnimationFrame(camAnimRaf);
  function stepCam() {{
    camYaw += (targetYaw - camYaw) * 0.18;
    camPitch += (targetPitch - camPitch) * 0.18;
    camZoom += (targetZoom - camZoom) * 0.18;
    draw3D();
    if (Math.abs(targetYaw - camYaw) + Math.abs(targetPitch - camPitch) + Math.abs(targetZoom - camZoom) > 0.002) {{
      camAnimRaf = requestAnimationFrame(stepCam);
    }} else {{
      camYaw = targetYaw; camPitch = targetPitch; camZoom = targetZoom;
      draw3D(); camAnimRaf = null;
    }}
  }}
  camAnimRaf = requestAnimationFrame(stepCam);
}}

document.querySelectorAll('.cam-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    const pr = CAM_PRESETS[btn.dataset.cam];
    document.querySelectorAll('.cam-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    animateCameraTo(pr.yaw, pr.pitch, pr.zoom);
  }});
}});

document.querySelectorAll('.zmode-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    zMode = btn.dataset.zm;
    document.querySelectorAll('.zmode-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    curZ = frameZArr(curStep).slice();
    draw3D();
  }});
}});

// Mouse drag-to-orbit + wheel zoom + 3D hover picking!
let isDragging = false, dragX0 = 0, dragY0 = 0, dragYaw0 = 0, dragPitch0 = 0;
canvas.addEventListener('mousedown', e => {{
  isDragging = true;
  dragX0 = e.clientX; dragY0 = e.clientY;
  dragYaw0 = camYaw; dragPitch0 = camPitch;
  canvas.style.cursor = 'grabbing';
  if (camAnimRaf) {{ cancelAnimationFrame(camAnimRaf); camAnimRaf = null; }}
  document.querySelectorAll('.cam-btn').forEach(b => b.classList.remove('active'));
}});
window.addEventListener('mouseup', () => {{
  if (isDragging) {{ isDragging = false; canvas.style.cursor = 'grab'; }}
}});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  camZoom = Math.max(0.65, Math.min(2.2, camZoom * (e.deltaY > 0 ? 0.93 : 1.07)));
  draw3D();
}}, {{ passive: false }});

window.addEventListener('resize', () => draw3D());

// ==================== 22-STEP TRAINING REPLAY ENGINE ====================
const tokStreamEl = document.getElementById('tok-stream');
const liveBoxEl = document.getElementById('live-box');
const liveBoxTitle = document.getElementById('live-box-title');
const stepSlider = document.getElementById('step-slider');
const stepBadge = document.getElementById('step-badge');
const metricMain = document.getElementById('metric-main');
const metricNums = document.getElementById('metric-nums');
const btnPlay = document.getElementById('btn-play');
const frameDomCache = new Map();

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

function getFramePane(s) {{
  if (!frameDomCache.has(s)) {{
    const div = document.createElement('div');
    div.className = 'frame-pane';
    div.innerHTML = FRAMES[s].html;
    renderKatexOn(div);
    frameDomCache.set(s, div);
  }}
  return frameDomCache.get(s);
}}

// Mini sparkline of L_sig (cyan) and L_O (amber) across Steps 0..21
const sparkSvg = document.getElementById('spark');
const SW = 1280, SH = 54, SP = {{ l: 36, r: 16, t: 10, b: 14 }};
const spx = s => SP.l + (s / (FRAMES.length - 1)) * (SW - SP.l - SP.r);
const maxSig = Math.max(...FRAMES.map(f => f.l_sig));
const maxLo = Math.max(...FRAMES.map(f => f.l_o));
const spySig = v => SP.t + (1 - v / (maxSig * 1.1)) * (SH - SP.t - SP.b);
const spyLo = v => SP.t + (1 - v / (maxLo * 1.1)) * (SH - SP.t - SP.b);

el('rect', {{ x: 0, y: 0, width: SW, height: SH, fill: '#0d1117', rx: 6 }}, sparkSvg);
el('line', {{ x1: spx(11.5), y1: 4, x2: spx(11.5), y2: SH - 4, stroke: '#30363d', 'stroke-width': 1.5, 'stroke-dasharray': '4,3' }}, sparkSvg);
const tsa = el('text', {{ x: spx(5.5), y: 11, fill: '#8b949e', 'font-size': 9.5, 'text-anchor': 'middle' }}, sparkSvg);
tsa.textContent = 'Stage A (Steps 0–11) · Cyan = L_sig (signal loss) · Amber = L_O (Z orthogonal drift)';
const tc1 = el('text', {{ x: spx(16.5), y: 11, fill: '#f97316', 'font-size': 9.5, 'text-anchor': 'middle' }}, sparkSvg);
tc1.textContent = 'cont1 (Steps 12–21, unanchored drift)';

el('path', {{
  d: FRAMES.map((f, i) => (i === 0 ? 'M' : 'L') + spx(i).toFixed(1) + ',' + spySig(f.l_sig).toFixed(1)).join(' '),
  fill: 'none', stroke: '#38bdf8', 'stroke-width': 2.2
}}, sparkSvg);
el('path', {{
  d: FRAMES.map((f, i) => (i === 0 ? 'M' : 'L') + spx(i).toFixed(1) + ',' + spyLo(f.l_o).toFixed(1)).join(' '),
  fill: 'none', stroke: '#f59e0b', 'stroke-width': 1.8, opacity: 0.85
}}, sparkSvg);

FRAMES.forEach((f, i) => {{
  el('circle', {{ cx: spx(i), cy: spySig(f.l_sig), r: f.is_exact ? 4 : 2.6, fill: f.is_exact ? '#3fb950' : (i === 0 ? '#ffffff' : '#38bdf8') }}, sparkSvg);
  const tx = el('text', {{ x: spx(i), y: SH - 2, fill: '#6e7681', 'font-size': 9, 'text-anchor': 'middle', 'font-family': 'monospace' }}, sparkSvg);
  tx.textContent = String(i);
}});
const sparkPlayhead = el('line', {{ x1: spx(0), y1: 2, x2: spx(0), y2: SH - 2, stroke: '#ffffff', 'stroke-width': 2.2 }}, sparkSvg);

sparkSvg.addEventListener('click', e => {{
  const r = sparkSvg.getBoundingClientRect();
  const mx = ((e.clientX - r.left) / r.width) * SW;
  const s = Math.max(0, Math.min(FRAMES.length - 1, Math.round(((mx - SP.l) / (SW - SP.l - SP.r)) * (FRAMES.length - 1))));
  stopPlay();
  setStep(s);
}});

function curveStrokeFor(f) {{
  if (f.step === 0) return '#ffffff';
  if (f.is_exact) return '#38bdf8';
  if (f.is_91) return '#7dd3fc';
  if (f.step >= 14 || f.step === 8) return '#fb923c';
  return '#e2e8f0';
}}

function setStep(s, morphY = null, morphZ = null) {{
  curStep = Math.max(0, Math.min(FRAMES.length - 1, s));
  const f = FRAMES[curStep];
  curY = morphY ? morphY : f.curve;
  curZ = morphZ ? morphZ : frameZArr(curStep);
  const col = curveStrokeFor(f);
  liveBoxEl.style.borderTopColor = col;

  stepSlider.value = String(curStep);
  sparkPlayhead.setAttribute('x1', spx(curStep));
  sparkPlayhead.setAttribute('x2', spx(curStep));

  stepBadge.textContent = `Step ${{curStep}} / 21 · ${{f.tag}}`;
  stepBadge.style.background = f.tag_color;
  const okPct = Math.round(100 * f.ok_mask.reduce((a, b) => a + b, 0) / f.ok_mask.length);
  metricMain.innerHTML = `<strong>Step ${{curStep}} (${{f.phase}})</strong> · Avail=<strong>${{escHtml(f.avail)}}</strong> | Req=<strong>${{escHtml(f.req)}}</strong> | Verdict=<strong style="color:${{f.verdict === 'YES' ? '#4ade80' : '#f87171'}}">${{f.verdict}}</strong> · <span style="color:#4ade80">${{okPct}}% green</span>`;
  metricNums.textContent = `L_sig: ${{f.l_sig.toFixed(6)}} | L_O (Z drift): ${{f.l_o.toFixed(6)}} | L_sig+L_O: ${{f.l_sum.toFixed(6)}} | Fork: ${{f.fork_mean >= 0 ? '+' : ''}}${{f.fork_mean.toFixed(3)}}`;
  liveBoxTitle.innerHTML = `<span style="color:${{col}}">● Training Step ${{curStep}}</span> (<code>discovery-05-channel-h1</code> — ${{escHtml(f.tag)}})`;

  const pane = getFramePane(curStep);
  if (tokStreamEl.firstChild !== pane) {{
    clearTokHi();
    tokStreamEl.replaceChildren(pane);
  }}
  document.querySelectorAll('.jump-btn').forEach(b => {{
    b.classList.toggle('active', parseInt(b.dataset.step, 10) === curStep);
  }});
  draw3D();
}}

function stopPlay() {{
  isPlaying = false;
  if (animRaf) {{ cancelAnimationFrame(animRaf); animRaf = null; }}
  btnPlay.classList.remove('playing');
  btnPlay.textContent = '▶ Play Training Replay';
}}

function startPlay() {{
  if (curStep >= FRAMES.length - 1) setStep(0);
  isPlaying = true;
  btnPlay.classList.add('playing');
  btnPlay.textContent = '⏸ Pause Replay';
  animFromStep = curStep;
  animStartTs = performance.now();
  const stepMs = () => 1150 / playSpeed;

  function tick(now) {{
    if (!isPlaying) return;
    const elapsed = Math.max(0, now - animStartTs);
    const prog = elapsed / stepMs();
    const s0 = Math.max(0, Math.min(FRAMES.length - 1, animFromStep + Math.floor(prog)));
    const frac = prog - Math.floor(prog);
    if (s0 >= FRAMES.length - 1) {{
      setStep(FRAMES.length - 1);
      stopPlay();
      return;
    }}
    const t = frac < 0.5 ? 2 * frac * frac : 1 - Math.pow(-2 * frac + 2, 2) / 2;
    const yA = FRAMES[s0].curve, yB = FRAMES[s0 + 1].curve;
    const zA = frameZArr(s0), zB = frameZArr(s0 + 1);
    const interpY = yA.map((v, i) => v + (yB[i] - v) * t);
    const interpZ = zA.map((v, i) => v + (zB[i] - v) * t);
    const snapStep = frac > 0.55 ? (s0 + 1) : s0;
    setStep(snapStep, interpY, interpZ);
    sparkPlayhead.setAttribute('x1', spx(s0 + frac));
    sparkPlayhead.setAttribute('x2', spx(s0 + frac));
    animRaf = requestAnimationFrame(tick);
  }}
  animRaf = requestAnimationFrame(tick);
}}

btnPlay.addEventListener('click', () => isPlaying ? stopPlay() : startPlay());
document.getElementById('btn-prev').addEventListener('click', () => {{ stopPlay(); setStep(curStep - 1); }});
document.getElementById('btn-next').addEventListener('click', () => {{ stopPlay(); setStep(curStep + 1); }});
stepSlider.addEventListener('input', e => {{ stopPlay(); setStep(parseInt(e.target.value, 10)); }});
document.querySelectorAll('.spd-btn').forEach(b => {{
  b.addEventListener('click', () => {{
    playSpeed = parseFloat(b.dataset.spd);
    document.querySelectorAll('.spd-btn').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    if (isPlaying) {{ animFromStep = curStep; animStartTs = performance.now(); }}
  }});
}});
document.querySelectorAll('.jump-btn').forEach(b => {{
  b.addEventListener('click', () => {{ stopPlay(); setStep(parseInt(b.dataset.step, 10)); }});
}});

// ==================== BIDIRECTIONAL HOVER IN 3D (WORKS AT EVERY STEP 0..21) ====================
const readoutDesc = document.getElementById('readout-desc');
const readoutVals = document.getElementById('readout-vals');
let highlightedToks = [];

function clearTokHi() {{
  highlightedToks.forEach(n => {{ n.classList.remove('hi'); n.classList.remove('hi-ref'); }});
  highlightedToks = [];
  document.querySelectorAll('.ms-pill.active').forEach(b => b.classList.remove('active'));
}}

function cidsInStepRange(mapArr, s0, s1) {{
  const out = new Set();
  const a = Math.max(xMin, s0), b = Math.min(xMax, s1);
  for (let s = a; s <= b; s++) out.add(mapArr[s - xMin]);
  return Array.from(out);
}}

function escHtml(s) {{
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}}

function activeChunkPrefix() {{
  return curStep === 0 ? 'chk-' : `f${{curStep}}-chk-`;
}}

function focusRange(s0, s1, stockCids, refCids, descHtml, color='#facc15', msId=null, scrollTok=false) {{
  clearTokHi();
  const sm = Math.max(xMin, Math.min(xMax, Math.round(0.5 * (s0 + s1))));
  const idx = sm - xMin;
  hoverIdx = idx;
  hoverBandRange = [Math.max(xMin, s0), Math.min(xMax, s1)];
  hoverColor = color;
  draw3D();

  if (msId && curStep === 0) {{
    const pill = document.querySelector(`.ms-pill[data-ms="${{msId}}"]`);
    if (pill) pill.classList.add('active');
  }}

  const pfx = activeChunkPrefix();
  stockCids.forEach((cid, k) => {{
    const node = document.getElementById(pfx + cid);
    if (node) {{
      node.classList.add('hi');
      highlightedToks.push(node);
      if (scrollTok && k === 0) node.scrollIntoView({{ block: 'nearest', behavior: 'smooth' }});
    }}
  }});
  refCids.forEach((cid) => {{
    const node = document.getElementById('rchk-' + cid);
    if (node) {{
      node.classList.add('hi-ref');
      highlightedToks.push(node);
    }}
  }});
  readoutDesc.innerHTML = descHtml;
  const refStatus = D.ref_ok_mask[idx] ? 'RIGHT' : 'WRONG';
  const liveStatus = FRAMES[curStep].ok_mask[idx] ? 'RIGHT' : 'WRONG';
  const rz = refZArr()[idx], lz = curZ[idx];
  readoutVals.textContent = `Step ${{sm}} | Ref (${{refStatus}}): Y=${{D.ref_curve[idx]>=0?'+':''}}${{D.ref_curve[idx].toFixed(3)}}, Z=${{rz.toFixed(3)}} | Step ${{curStep}} (${{liveStatus}}): Y=${{curY[idx]>=0?'+':''}}${{curY[idx].toFixed(3)}}, Z=${{lz.toFixed(3)}}`;
}}

// 1) Hover or click Step-0 milestone pills
const msById = Object.fromEntries(D.milestones.map(m => [m.id, m]));
document.querySelectorAll('.ms-pill').forEach(btn => {{
  const trigger = () => {{
    const ms = msById[btn.dataset.ms];
    const f = FRAMES[curStep];
    const rcids = cidsInStepRange(D.ref_to_chunk_ref, ms.step_start, ms.step_end);
    const scids = curStep === 0 ? ms.chunk_ids : cidsInStepRange(f.ref_to_chunk, ms.step_start, ms.step_end);
    focusRange(ms.step_start, ms.step_end, scids, rcids,
      `<span style="color:${{ms.color}}">● ${{ms.label}}</span> — ${{ms.desc}}`, ms.color, ms.id, false);
  }};
  btn.addEventListener('mouseenter', trigger);
  btn.addEventListener('click', trigger);
}});

// 2a) Hover ANY formatted phrase or equation in the Green Reference Correct response
document.getElementById('ref-stream').addEventListener('mouseover', e => {{
  const sp = e.target.closest('.chunk');
  if (!sp) return;
  const f = FRAMES[curStep];
  const rcid = parseInt(sp.dataset.cid, 10);
  const s0 = parseInt(sp.dataset.s0, 10);
  const s1 = parseInt(sp.dataset.s1, 10);
  const rch = D.ref_chunks[rcid];
  const scids = cidsInStepRange(f.ref_to_chunk, s0, s1);
  const wTxt = scids.map(c => f.chunks[c]?.text || '').join(' ');
  focusRange(s0, s1, scids, [rcid],
    `Steps ${{s0}}–${{s1}} · <span style="color:#4ade80">Ref:</span> <code>${{escHtml(rch.text)}}</code> &nbsp;|&nbsp; <span style="color:#38bdf8">Step ${{curStep}}:</span> <code>${{escHtml(wTxt)}}</code>`,
    '#4ade80', null, false);
}});

// 2b) Hover ANY formatted phrase or equation in the active Training Step response
tokStreamEl.addEventListener('mouseover', e => {{
  const sp = e.target.closest('.chunk');
  if (!sp) return;
  const f = FRAMES[curStep];
  const cid = parseInt(sp.dataset.cid, 10);
  const s0 = parseInt(sp.dataset.s0, 10);
  const s1 = parseInt(sp.dataset.s1, 10);
  const msId = (curStep === 0) ? (sp.dataset.ms || null) : null;
  const rcids = cidsInStepRange(D.ref_to_chunk_ref, s0, s1);
  if (msId && msById[msId]) {{
    const ms = msById[msId];
    const mrcids = cidsInStepRange(D.ref_to_chunk_ref, ms.step_start, ms.step_end);
    focusRange(ms.step_start, ms.step_end, ms.chunk_ids, mrcids,
      `<span style="color:${{ms.color}}">● ${{ms.label}}</span> — ${{ms.desc}}`, ms.color, ms.id, false);
  }} else {{
    const ch = f.chunks[cid];
    const rTxt = rcids.map(c => D.ref_chunks[c]?.text || '').join(' ');
    focusRange(s0, s1, [cid], rcids,
      `Steps ${{s0}}–${{s1}} · <span style="color:#4ade80">Ref:</span> <code>${{escHtml(rTxt)}}</code> &nbsp;|&nbsp; <span style="color:#38bdf8">Step ${{curStep}}:</span> <code>${{escHtml(ch?.text || '')}}</code>`,
      '#38bdf8', null, false);
  }}
}});

// 3) Mouse move on 3D Canvas: rotate when dragging, else pick nearest 3D curve point!
canvas.addEventListener('mousemove', e => {{
  if (isDragging) {{
    camYaw = dragYaw0 + (e.clientX - dragX0) * 0.008;
    camPitch = Math.max(-1.45, Math.min(1.52, dragPitch0 + (e.clientY - dragY0) * 0.008));
    draw3D();
    return;
  }}
  if (!lastProjLive.length) return;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  let bestI = 0, bestD = 1e18;
  for (let i = 0; i < lastProjLive.length; i++) {{
    const dx = lastProjLive[i].sx - mx;
    const dy = lastProjLive[i].sy - my;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD) {{ bestD = d2; bestI = i; }}
  }}
  const st = D.steps[bestI];
  const f = FRAMES[curStep];
  const cid = f.ref_to_chunk[bestI];
  const rcid = D.ref_to_chunk_ref[bestI];
  const ch = f.chunks[cid];
  const rch = D.ref_chunks[rcid];
  const ms = (curStep === 0) ? D.milestones.find(m => st >= m.step_start && st <= m.step_end) : null;
  if (ms) {{
    const mrcids = cidsInStepRange(D.ref_to_chunk_ref, ms.step_start, ms.step_end);
    focusRange(ms.step_start, ms.step_end, ms.chunk_ids, mrcids,
      `<span style="color:${{ms.color}}">● ${{ms.label}}</span> · <span style="color:#4ade80">Ref:</span> <code>${{escHtml(rch?.text || '')}}</code> &nbsp;|&nbsp; <span style="color:#fff">Step 0:</span> <code>${{escHtml(ch?.text || '')}}</code>`,
      ms.color, ms.id, false);
  }} else {{
    focusRange(st, st, [cid], [rcid],
      `Step ${{st}} · <span style="color:#4ade80">Ref:</span> <code>${{escHtml(rch?.text || '')}}</code> &nbsp;|&nbsp; <span style="color:#38bdf8">Step ${{curStep}}:</span> <code>${{escHtml(ch?.text || '')}}</code>`,
      '#facc15', null, false);
  }}
}});

// Initialize Step 0
window.addEventListener('load', () => {{
  setStep(0);
  renderKatexOn(tokStreamEl);
  draw3D();
}});
setStep(0);
</script>
</body>
</html>
"""

    out_p = OUT / 'viewer.html'
    out_p.write_text(page)
    print(f"Built interactive viewer.html ({len(page):,} bytes) in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
