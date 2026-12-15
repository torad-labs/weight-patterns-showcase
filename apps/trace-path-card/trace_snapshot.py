#!/usr/bin/env python3
"""Build a read-only JSON snapshot from run summaries, never raw arrays or weights."""
from __future__ import annotations

import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Any

FORBIDDEN_SUBSTR = 'reserved-40'
BINARY_SUFFIXES = ('.f32', '.bin', '.npy', '.npz', '.gguf', '.safetensors', '.pt', '.png')
DEFAULT_ORDER_70 = [
    f'{layer}{kind}'
    for layer in range(35)
    for kind in ('a', 'f')
]


def _assert_safe_path(path: Path) -> None:
    s = str(path)
    if FORBIDDEN_SUBSTR in s.lower():
        raise PermissionError(f'Refused forbidden path containing {FORBIDDEN_SUBSTR}: {s}')
    try:
        real = str(path.resolve())
    except OSError:
        real = s
    if FORBIDDEN_SUBSTR in real.lower():
        raise PermissionError(f'Refused forbidden resolved path containing {FORBIDDEN_SUBSTR}: {real}')
    if s.lower().endswith(BINARY_SUFFIXES) or real.lower().endswith(BINARY_SUFFIXES):
        raise PermissionError(f'Refused binary path: {s}')


def _clean_json(obj: Any) -> Any:
    """Replace any NaN/Inf floats with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


def _r(val: Any, ndigits: int = 4, default: float = 0.0) -> float:
    try:
        f = float(val)
        return round(f, ndigits) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _median(vals: list[float], default: float = 0.0) -> float:
    clean = sorted(v for v in vals if isinstance(v, (int, float)) and math.isfinite(v))
    if not clean:
        return default
    n = len(clean)
    mid = n // 2
    return float(clean[mid]) if (n % 2 == 1) else 0.5 * float(clean[mid - 1] + clean[mid])


def _read_json(path: Path) -> dict[str, Any] | None:
    _assert_safe_path(path)
    try:
        if not path.exists() or path.stat().st_size > 16 * 1024 * 1024:
            return None
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def _read_log_tail(log_path: Path | None, max_lines: int = 10) -> list[str]:
    if log_path is None:
        return []
    _assert_safe_path(log_path)
    if not log_path.exists():
        return []
    try:
        size = log_path.stat().st_size
        read_len = min(size, 32768)
        with log_path.open('rb') as f:
            if size > read_len:
                f.seek(size - read_len)
            chunk = f.read(read_len).decode('utf-8', errors='replace')
        lines = [ln.rstrip() for ln in chunk.splitlines() if ln.strip()]
        return [ln[:180] for ln in lines[-max_lines:]]
    except Exception:
        return []


def _read_build_jsonl(run_dir: Path, pass_idx: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Read per-matrix rows from pass-<p>/build.jsonl (multipass) or build.jsonl (single-pass)."""
    candidates: list[Path] = []
    if pass_idx > 0:
        candidates.append(run_dir / f'pass-{pass_idx}' / 'build.jsonl')
    candidates.append(run_dir / 'build.jsonl')
    if pass_idx <= 0:
        # Check highest pass-<p>/build.jsonl if live-progress has not yet recorded current_pass
        pass_dirs = sorted(
            (p for p in run_dir.glob('pass-*') if p.is_dir() and (p / 'build.jsonl').exists()),
            key=lambda p: int(p.name.split('-', 1)[1]) if p.name.split('-', 1)[1].isdigit() else -1,
        )
        if pass_dirs:
            candidates.append(pass_dirs[-1] / 'build.jsonl')

    for p in candidates:
        _assert_safe_path(p)
        if not p.exists():
            continue
        rows: list[dict[str, Any]] = []
        by_mat: dict[str, dict[str, Any]] = {}
        try:
            for ln in p.read_text(encoding='utf-8').splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                m = str(r.get('matrix', ''))
                if m:
                    rows.append(r)
                    by_mat[m] = r
            if rows:
                return rows, by_mat
        except Exception:
            continue
    # The public export keeps the installed edit's matrix ledger, not build logs.
    # Use it only for a completed, identical-history evaluation.
    if (run_dir / 'identical-tokens-evaluation.json').is_file():
        edit = _read_json(run_dir / 'edit.json') or {}
        rows = [row for row in edit.get('matrices', []) if isinstance(row, dict) and row.get('matrix')]
        return rows, {row['matrix']: row for row in rows}
    return [], {}


def _highest_pass_idx(run_dir: Path) -> int:
    """Return the highest numeric pass-<p> directory that has live build or profile output."""
    best = 0
    for p in run_dir.glob('pass-*'):
        if not p.is_dir():
            continue
        tail = p.name.split('-', 1)[1]
        if tail.isdigit() and ((p / 'build.jsonl').exists() or (p / 'path-profile.json').exists()):
            best = max(best, int(tail))
    return best


def _read_pass_history_from_disk(run_dir: Path) -> list[dict[str, Any]]:
    """Read completed pass-<p>/half0-jloc.json summaries when live-progress.json is absent."""
    pass_dirs = sorted(
        (p for p in run_dir.glob('pass-*') if p.is_dir() and p.name.split('-', 1)[1].isdigit()),
        key=lambda p: int(p.name.split('-', 1)[1]),
    )
    raw: list[dict[str, Any]] = []
    for p in pass_dirs:
        jloc = _read_json(p / 'half0-jloc.json')
        if isinstance(jloc, dict):
            raw.append(jloc)
    return _compact_pass_history(raw)


def _read_latest_pass_profile(run_dir: Path, pass_idx: int) -> dict[str, Any] | None:
    if pass_idx > 0:
        p = run_dir / f'pass-{pass_idx}' / 'path-profile.json'
        if p.exists():
            return _read_json(p)
        # Do not silently fall back to an earlier pass's finished profile while pass_idx is building.
        if (run_dir / f'pass-{pass_idx}' / 'build.jsonl').exists():
            return None
    pass_dirs = sorted(
        (p for p in run_dir.glob('pass-*') if p.is_dir() and (p / 'path-profile.json').exists()),
        key=lambda p: int(p.name.split('-', 1)[1]) if p.name.split('-', 1)[1].isdigit() else -1,
    )
    if pass_dirs:
        return _read_json(pass_dirs[-1] / 'path-profile.json')
    return None


def _compact_pass_history(raw: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ph in raw or []:
        c0_t = ph.get('control_0a_max_abs_turn', ph.get('control_0a_max_abs', ph.get('max_abs_turn_diff_0a', 0.0)))
        c0_g = ph.get('control_0a_max_abs_gain', 0.0)
        row = dict(
            pass_idx=int(ph.get('pass_idx', ph.get('pass', len(out)))),
            j_total=ph.get('j_total'),
            j_active=ph.get('j_active'),
            j_stay=ph.get('j_stay'),
            closed_pct=ph.get('median_active_sq_err_closed_pct', ph.get('active_sq_err_closed_pct')),
            along=ph.get('median_active_along_matched_gap', ph.get('active_along_matched_gap')),
            right_rms=ph.get('median_right_step_rms', ph.get('right_step_rms')),
            corr_proj=ph.get('median_path_corr_proj'),
            net_sep=ph.get('median_path_net_sep_closed'),
            c0a=max(float(c0_t or 0.0), float(c0_g or 0.0)),
            written=ph.get('matrices_written', ph.get('accepted_matrices', ph.get('written_matrices'))),
        )
        out.append({k: v for k, v in row.items() if v is not None})
    return out


def _detect_pre_live_phase(run_dir: Path, remote_status: dict[str, Any] | None = None) -> str:
    """Detect Pass-0 acquisition progress before live-progress.json is written."""
    b_dir = run_dir / 'baseline'
    bg_dir = run_dir / 'baseline-bg'
    b_f32 = len(list(b_dir.glob('*.f32'))) if b_dir.exists() else 0
    bg_f32 = len(list(bg_dir.glob('*.f32'))) if bg_dir.exists() else 0
    if remote_status and isinstance(remote_status.get('baseline_f32'), int):
        b_f32 = max(b_f32, int(remote_status['baseline_f32']))
    if bg_f32 > 0:
        return f'pass0_stock_bg_baseline ({bg_f32}/140 arrays)'
    # Check synced run.log for live remote baseline-<N> progress
    rlog = run_dir / 'run.log'
    if rlog.exists():
        try:
            tail = _read_log_tail(rlog, max_lines=20)
            last_tag = None
            last_state = None
            for ln in tail:
                if 'passes/baseline-' in ln:
                    import re as _re
                    m = _re.search(r'passes/(baseline-\d+)', ln)
                    if m:
                        last_tag = m.group(1)
                        last_state = 'done' if '"complete"' in ln else 'capturing'
            if last_tag is not None:
                start_l = int(last_tag.split('-')[1])
                batch_idx = start_l // 5 + 1
                arr_part = f' · {b_f32}/140 arrays' if b_f32 > 0 else ''
                return f'pass0_baseline batch {batch_idx}/7 (layers {start_l}-{min(34, start_l + 4)}/34 {last_state}{arr_part})'
        except Exception:
            pass
    if b_f32 > 0:
        return f'pass0_stock_half0_baseline ({b_f32}/140 arrays)'
    passes = run_dir / 'passes'
    if passes.exists():
        tags = sorted(p.name for p in passes.iterdir() if p.is_dir())
        if tags:
            return f'pass0_acquiring ({tags[-1]})'
    return 'starting_pass0'


def _infer_gap_rms_from_build(row: dict[str, Any], step_scale: float) -> float:
    """Estimate Stock physical RMS separation amplitude from build row when native path_gap_rms is absent."""
    native = row.get('path_gap_rms')
    if isinstance(native, (int, float)) and math.isfinite(native) and native > 0.0:
        return float(native)
    ask = float(row.get('ask_turn_rms', 0.0) or 0.0)
    sig = float(row.get('sigma_turn', 0.0) or 0.0)
    scale = max(float(step_scale or 1.0), 1e-6)
    if ask > 0.0 and sig > 1e-6:
        return ask / (sig * scale)
    return ask


_STOCK_GAP_CACHE: dict[str, dict[str, float]] = {}
_STOCK_TURN_PROFILE_CACHE: dict[str, float] | None = None


def _load_stock_turn_profile() -> dict[str, float]:
    """Load precomputed 70-merge Stock computational turn RMS (`||T_stock(k)||_2`) from JSON."""
    global _STOCK_TURN_PROFILE_CACHE
    if _STOCK_TURN_PROFILE_CACHE is not None:
        return _STOCK_TURN_PROFILE_CACHE
    prof_path = Path(__file__).resolve().parent / 'stock_turn_profile.json'
    out: dict[str, float] = {}
    if prof_path.exists():
        try:
            d = json.loads(prof_path.read_text(encoding='utf-8'))
            raw = d.get('turn_rms') or {}
            out = {str(k): _r(v, 4) for k, v in raw.items()}
        except Exception:
            out = {}
    _STOCK_TURN_PROFILE_CACHE = out
    return out


def _load_cohort_stock_gap(run_dir: Path) -> dict[str, float]:
    """Load read-only Stock 70-merge Wrong-vs-Correct gap RMS for pending matrices.

    Shows the real Stock Wrong vs Correct computational corridor across all 70 merges
    (0a..34f) before each matrix completes; completed matrices always use their own
    live native `path_gap_rms`.
    """
    decl = _read_json(run_dir / 'declaration.json') or {}
    rule = decl.get('rule') if isinstance(decl.get('rule'), dict) else {}
    cohort_src = str(rule.get('cohort_source') or '')
    runs_parent = run_dir.parent
    if 'clean-60-v2' in cohort_src:
        cache_key = f'clean-60-v2:{runs_parent}'
        ref_build = runs_parent / 'io-influence-path-clean60-multipass' / 'pass-1' / 'build.jsonl'
        ref_ss = 0.402480270575
    elif cohort_src:
        return {}
    else:
        return {}
    if cache_key in _STOCK_GAP_CACHE:
        return _STOCK_GAP_CACHE[cache_key]
    out: dict[str, float] = {}
    if ref_build.exists():
        try:
            _assert_safe_path(ref_build)
            for ln in ref_build.read_text(encoding='utf-8').splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                mname = str(r.get('matrix') or '')
                if not mname:
                    continue
                if mname == '0a':
                    out[mname] = 0.0
                    continue
                g = _infer_gap_rms_from_build(r, ref_ss)
                if g > 0.0:
                    out[mname] = _r(g, 5)
        except Exception:
            out = {}
    _STOCK_GAP_CACHE[cache_key] = out
    return out


def extract_path_series(
    run_dir: Path,
    *,
    lp: dict[str, Any] | None,
    build_rows: list[dict[str, Any]],
    by_mat: dict[str, dict[str, Any]],
    ident: dict[str, Any] | None,
    pass_profile: dict[str, Any] | None,
    step_scale: float,
    limit_n: int | None = None,
) -> dict[str, Any]:
    """Build compact pure-computation 3-line path arrays across all 70 merges (0a..34f).

    Lines represented at every merge k:
      - Wrong Answer Stock path:  0.0 (or -0.5 * g[k] in physical envelope view)
      - Live Edited Model path:   w[k] (0.0=Stock Wrong -> 1.0=Stock Correct)
      - Correct Answer path:      1.0 (or +0.5 * g[k] in physical envelope view)
      - Live Correct path (opt):  c[k] (1.0=Stock Correct; shift exposes shared drift!)
    """
    lp_mats = (lp or {}).get('matrices') or []
    lp_by_mat = {str(r.get('matrix', '')): r for r in lp_mats if r.get('matrix')}
    prof_by_mat = {
        str(r.get('matrix', '')): r
        for r in ((pass_profile or {}).get('matrices') or [])
        if r.get('matrix')
    }
    ident_per = (ident or {}).get('per_matrix') or []
    ident_by_mat = {str(r.get('matrix', '')): r for r in ident_per if isinstance(r, dict) and r.get('matrix')}

    # Determine matrix order (always 70 merges 0a..34f)
    order_names = list(DEFAULT_ORDER_70)
    if ident_per and len(ident_per) >= 2:
        order_names = [str(r.get('matrix', DEFAULT_ORDER_70[i])) for i, r in enumerate(ident_per)]
    elif build_rows and len(build_rows) > len(order_names):
        order_names = [str(r['matrix']) for r in build_rows]

    # Determine which matrices are completed so far
    n_total = len(order_names)
    completed_from_build = len(build_rows)
    completed_from_lp = int((lp or {}).get('completed_matrices') or len(lp_mats))
    n_done = max(completed_from_build, completed_from_lp)
    if ident_per and len(ident_per) == n_total and (lp is None or lp.get('done')):
        n_done = n_total
    if limit_n is not None:
        n_done = max(0, min(int(limit_n), n_done if n_done > 0 else n_total))

    # Check if native live GPU path fields are present on completed rows
    has_native = any(
        isinstance((by_mat.get(m) or lp_by_mat.get(m) or {}).get('path_gap_rms'), (int, float))
        and float((by_mat.get(m) or lp_by_mat.get(m) or {}).get('path_gap_rms') or 0.0) > 0.0
        for m in order_names[1:max(2, n_done)]
    )
    use_ident = bool(ident_by_mat) and (limit_n is None or limit_n >= n_total) and (lp is None or lp.get('done') or not lp_mats)
    phase_str = str((lp or {}).get('phase', ''))
    pass_finished = (lp is None) or bool(lp.get('done')) or phase_str.endswith('_done') or phase_str == 'complete'
    use_prof = bool(prof_by_mat) and not use_ident and (limit_n is None or limit_n >= n_total) and (pass_finished or not has_native or n_done >= n_total)
    if use_prof and n_done == 0 and len(prof_by_mat) >= n_total:
        n_done = n_total

    if use_ident:
        source = 'eval_identical_tokens'
    elif use_prof:
        source = 'pass_profile'
    elif has_native:
        source = 'native_live'
    else:
        source = 'build_jsonl_rms'

    g_arr: list[float] = []
    w_arr: list[float | None] = []
    wp_arr: list[float | None] = []
    sq_arr: list[float | None] = []
    o_arr: list[float | None] = []
    c_arr: list[float | None] = []
    cd_arr: list[float | None] = []
    dw_arr: list[float] = []
    acc_arr: list[int] = []
    h1_w_arr: list[float] = []
    h1_sq_arr: list[float] = []
    h1_c_arr: list[float] = []
    h1_cd_arr: list[float] = []

    has_h1 = bool(use_ident and any(isinstance((ident_by_mat.get(m) or {}).get('half1'), dict) for m in order_names[1:]))
    stock_gap_by_mat = _load_cohort_stock_gap(run_dir) if n_done < n_total else {}

    for idx, mname in enumerate(order_names):
        br = by_mat.get(mname) or {}
        lr = lp_by_mat.get(mname) or {}
        pr = prof_by_mat.get(mname) or {}
        ir = ident_by_mat.get(mname) or {}

        is_done = idx < n_done
        accepted = 1 if (br.get('written', lr.get('written', lr.get('accepted', False)))) else 0
        dw_val = _r(br.get('dw_over_w_pct', lr.get('dw_over_w_pct', 0.0)), 4)

        # Physical gap amplitude g[k] (always >= 0, exact 0 on 0a control)
        if idx == 0:
            gap = 0.0
        elif isinstance(br.get('path_gap_rms'), (int, float)) and float(br['path_gap_rms']) > 0:
            gap = float(br['path_gap_rms'])
        elif isinstance(lr.get('path_gap_rms'), (int, float)) and float(lr['path_gap_rms']) > 0:
            gap = float(lr['path_gap_rms'])
        elif isinstance(pr.get('path_gap_rms'), (int, float)) and float(pr['path_gap_rms']) > 0:
            gap = float(pr['path_gap_rms'])
        else:
            gap = _infer_gap_rms_from_build(br or lr, step_scale)
            if gap <= 0.0 and isinstance(ir.get('gap_norm'), (int, float)):
                gap = float(ir['gap_norm'])
            if gap <= 0.0 and mname in stock_gap_by_mat:
                gap = float(stock_gap_by_mat[mname])

        g_arr.append(_r(gap, 5))
        dw_arr.append(dw_val if is_done else 0.0)
        acc_arr.append(accepted if is_done else 0)

        if not is_done:
            w_arr.append(None)
            wp_arr.append(None)
            sq_arr.append(None)
            o_arr.append(None)
            c_arr.append(None)
            cd_arr.append(None)
            continue

        if idx == 0:
            # Merge 0a is the exact unedited prefix-token control merge
            w_arr.append(0.0)
            wp_arr.append(0.0)
            sq_arr.append(0.0)
            o_arr.append(0.0)
            c_arr.append(1.0)
            cd_arr.append(0.0)
            if has_h1:
                h1_w_arr.append(0.0)
                h1_sq_arr.append(0.0)
                h1_c_arr.append(1.0)
                h1_cd_arr.append(0.0)
            continue

        if use_ident and ir:
            h0 = ir.get('half0') or {}
            h0_loc = h0.get('localized') or {}
            h0_right = h0.get('right') or {}
            w_val = _r(h0_loc.get('active_wrong_along_matched_gap', 0.0), 4)
            sq_val = _r(h0_loc.get('active_wrong_sq_err_closed_pct', 0.0), 2)
            # Pre-edit wave from build.jsonl if available
            ask_b = float(br.get('ask_turn_rms', 0.0) or 0.0)
            pre_b = float(br.get('pre_wrong_turn_rem_rms', ask_b) or ask_b)
            sig_b = float(br.get('sigma_turn', 1.0) or 1.0)
            wp_val = _r(max(-0.5, min(1.5, (1.0 - pre_b / ask_b) * sig_b * step_scale)) if ask_b > 1e-9 else 0.0, 4)
            # Orthogonal drift inferred from sq_closed vs projection: 1 - sq = (1 - w)^2 + (o/g)^2
            rem_sq_frac = max(0.0, 1.0 - sq_val / 100.0)
            orth_sq_frac = max(0.0, rem_sq_frac - (1.0 - w_val) ** 2)
            o_val = _r(math.sqrt(orth_sq_frac) * gap, 5)
            c_val = _r(1.0 + float(h0_right.get('along', 0.0) or 0.0), 4)
            cd_val = _r(h0_right.get('step_rms_move_over_turn', br.get('post_corr_drift_rms', 0.0)), 5)

            w_arr.append(w_val)
            wp_arr.append(wp_val)
            sq_arr.append(sq_val)
            o_arr.append(o_val)
            c_arr.append(c_val)
            cd_arr.append(cd_val)

            if has_h1:
                h1 = ir.get('half1') or {}
                h1_loc = h1.get('localized') or {}
                h1_right = h1.get('right') or {}
                h1_w_arr.append(_r(h1_loc.get('active_wrong_along_matched_gap', 0.0), 4))
                h1_sq_arr.append(_r(h1_loc.get('active_wrong_sq_err_closed_pct', 0.0), 2))
                h1_c_arr.append(_r(1.0 + float(h1_right.get('along', 0.0) or 0.0), 4))
                h1_cd_arr.append(_r(h1_right.get('step_rms_move_over_turn', 0.0), 5))
        elif use_prof and pr:
            w_arr.append(_r(pr.get('path_wrong_proj', 0.0), 4))
            wp_arr.append(0.0)
            sq_arr.append(_r(pr.get('path_wrong_sq_closed_pct', 0.0), 2))
            o_arr.append(_r(pr.get('path_wrong_orth_rms', 0.0), 5))
            c_arr.append(_r(pr.get('path_corr_proj', 1.0), 4))
            cd_arr.append(_r(pr.get('right_step_rms', 0.0), 5))
        elif has_native and (br or lr):
            src = br if 'post_path_wrong_proj' in br else lr
            w_arr.append(_r(src.get('post_path_wrong_proj', 0.0), 4))
            wp_arr.append(_r(src.get('pre_path_wrong_proj', 0.0), 4))
            sq_arr.append(_r(src.get('post_path_sq_closed_pct', 0.0), 2))
            o_arr.append(_r(src.get('post_path_orth_rms', 0.0), 5))
            c_arr.append(_r(src.get('post_path_corr_proj', 1.0), 4))
            cd_arr.append(_r(src.get('post_corr_drift_rms', 0.0), 5))
        else:
            # Historical build.jsonl fallback (no native path_wrong_proj recorded)
            src = br or lr
            ask_b = float(src.get('ask_turn_rms', 0.0) or 0.0)
            pre_b = float(src.get('pre_wrong_turn_rem_rms', ask_b) or ask_b)
            post_b = float(src.get('post_wrong_turn_rem_rms', pre_b) or pre_b)
            sig_b = float(src.get('sigma_turn', 1.0) or 1.0)
            goal_frac = max(0.0, min(1.0, sig_b * step_scale))
            if ask_b > 1e-9:
                post_prog = max(-0.5, min(1.5, (1.0 - post_b / ask_b) * goal_frac))
                pre_prog = max(-0.5, min(1.5, (1.0 - pre_b / ask_b) * goal_frac))
                sq_est = (1.0 - (1.0 - post_prog) ** 2) * 100.0
            else:
                post_prog, pre_prog, sq_est = 0.0, 0.0, 0.0
            cd_val = _r(src.get('post_corr_drift_rms', 0.0), 5)
            w_arr.append(_r(post_prog, 4))
            wp_arr.append(_r(pre_prog, 4))
            sq_arr.append(_r(sq_est, 2))
            o_arr.append(0.0)
            c_arr.append(1.0)
            cd_arr.append(cd_val)

    done_w = [v for i, v in enumerate(w_arr) if i > 0 and isinstance(v, (int, float))]
    done_sq = [v for i, v in enumerate(sq_arr) if i > 0 and isinstance(v, (int, float))]
    done_cd = [v for i, v in enumerate(cd_arr) if i > 0 and isinstance(v, (int, float))]
    done_c = [v for i, v in enumerate(c_arr) if i > 0 and isinstance(v, (int, float))]
    done_net = [
        w_arr[i] - (c_arr[i] - 1.0)
        for i in range(1, len(w_arr))
        if isinstance(w_arr[i], (int, float)) and isinstance(c_arr[i], (int, float))
    ]
    c0_ctrl = 0.0
    if ident and isinstance(ident.get('control_0a'), dict):
        c0_ctrl = max(
            float(ident['control_0a'].get('max_abs_turn_diff', 0.0) or 0.0),
            float(ident['control_0a'].get('max_abs_gain_diff', 0.0) or 0.0),
        )
    elif pass_profile:
        c0_ctrl = max(
            float(pass_profile.get('control_0a_max_abs_turn', 0.0) or 0.0),
            float(pass_profile.get('control_0a_max_abs_gain', 0.0) or 0.0),
        )

    peak_cd_idx = 0
    peak_cd_val = 0.0
    for i in range(1, len(cd_arr)):
        v = cd_arr[i]
        if isinstance(v, (int, float)) and v > peak_cd_val:
            peak_cd_val = float(v)
            peak_cd_idx = i

    stock_turn_prof = _load_stock_turn_profile()
    base_arr = [_r(stock_turn_prof.get(mname, 0.5), 4) for mname in order_names]

    path_obj: dict[str, Any] = dict(
        source=source,
        n_total=n_total,
        n_done=n_done,
        current_idx=max(0, n_done - 1),
        current_matrix=order_names[max(0, min(n_done - 1, n_total - 1))] if n_done > 0 else '0a',
        control_0a_diff=_r(c0_ctrl, 6),
        median_wrong_proj=_r(_median(done_w), 4),
        median_sq_closed_pct=_r(_median(done_sq), 2),
        median_corr_proj=_r(_median(done_c, 1.0), 4),
        median_corr_drift=_r(_median(done_cd), 5),
        median_net_sep_closed=_r(_median(done_net), 4),
        peak_corr_drift_matrix=order_names[peak_cd_idx] if peak_cd_idx > 0 else '0a',
        peak_corr_drift=_r(peak_cd_val, 5),
        m=order_names,
        b=base_arr,
        g=g_arr,
        w=w_arr,
        wp=wp_arr,
        sq=sq_arr,
        o=o_arr,
        c=c_arr,
        cd=cd_arr,
        dw=dw_arr,
        acc=acc_arr,
    )
    if has_h1 and len(h1_w_arr) == n_total:
        path_obj['h1_w'] = h1_w_arr
        path_obj['h1_sq'] = h1_sq_arr
        path_obj['h1_c'] = h1_c_arr
        path_obj['h1_cd'] = h1_cd_arr
        path_obj['h1_median_wrong_proj'] = _r(_median(h1_w_arr[1:]), 4)
        path_obj['h1_median_sq_closed_pct'] = _r(_median(h1_sq_arr[1:]), 2)
        path_obj['h1_median_corr_drift'] = _r(_median(h1_cd_arr[1:]), 5)
    return path_obj


def build_compact_reference(run_dir: Path, label: str | None = None) -> dict[str, Any] | None:
    """Build a compact read-only comparison snapshot (~3 KiB) of another run for 1-click overlay."""
    _assert_safe_path(run_dir)
    if not run_dir.exists():
        return None
    decl = _read_json(run_dir / 'declaration.json') or {}
    lp = _read_json(run_dir / 'live-progress.json')
    res = _read_json(run_dir / 'result.json')
    ident = _read_json(run_dir / 'identical-tokens-evaluation.json')
    remote_status = _read_json(run_dir / 'remote-status.json')
    step_scale = float(
        (lp or {}).get('step_scale')
        or ((decl.get('parameters') or {}).get('step_scale') or {}).get('value')
        or 1.0
    )
    cur_p = int((lp or {}).get('current_pass') or 1)
    build_rows, by_mat = _read_build_jsonl(run_dir, cur_p)
    pass_profile = _read_latest_pass_profile(run_dir, cur_p)
    path_obj = extract_path_series(
        run_dir,
        lp=lp,
        build_rows=build_rows,
        by_mat=by_mat,
        ident=ident,
        pass_profile=pass_profile,
        step_scale=step_scale,
    )
    done_flag = bool((lp or {}).get('done', False) or (res is not None) or (ident is not None))
    has_activity = bool(lp is not None or remote_status is not None or (run_dir / 'run.log').exists() or path_obj['n_done'] > 0)
    if done_flag:
        status = 'complete'
        phase = str((lp or {}).get('phase') or 'complete')
    elif lp is not None:
        status = 'running'
        phase = str(lp.get('phase') or f'pass_{cur_p}_building')
    elif has_activity:
        status = 'running' if remote_status else 'queued'
        phase = _detect_pre_live_phase(run_dir, remote_status=remote_status)
    else:
        status = 'queued'
        phase = 'queued'
    gpu0 = remote_status.get('gpu0') if isinstance(remote_status, dict) else None
    rule_ref = decl.get('rule') or {}
    return _clean_json(dict(
        run=run_dir.name,
        label=label or run_dir.name,
        status=status,
        phase=phase,
        done=done_flag,
        current_pass=cur_p,
        median_dw_pct=_r(_median([d for d, a in zip(path_obj['dw'], path_obj['acc']) if a]), 4),
        gpu0=gpu0,
        step_scale=step_scale,
        localized_stay_terms=bool((lp or {}).get('localized_stay_terms', rule_ref.get('localized_stay_terms', True))),
        localized_unshrunk_donor=bool((lp or {}).get('localized_unshrunk_donor', rule_ref.get('localized_unshrunk_donor', False))),
        localized_live_differential=bool((lp or {}).get('localized_live_differential', rule_ref.get('localized_live_differential', False))),
        path=path_obj,
    ))


def build_snapshot(
    run_dir: Path,
    mirror_path: Path | None = None,
    log_path: Path | None = None,
    *,
    limit_n: int | None = None,
    compare_refs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    _assert_safe_path(run_dir)
    decl = _read_json(run_dir / 'declaration.json') or {}
    lp = _read_json(run_dir / 'live-progress.json')
    if lp is None and mirror_path is not None:
        lp = _read_json(mirror_path)
    res = _read_json(run_dir / 'result.json')
    ident = _read_json(run_dir / 'identical-tokens-evaluation.json')

    params = decl.get('parameters') or {}
    rule = decl.get('rule') if isinstance(decl.get('rule'), dict) else {}
    step_scale = float(
        (lp or {}).get('step_scale')
        or (params.get('step_scale') or {}).get('value')
        or 1.0
    )
    max_passes = int(
        (lp or {}).get('max_passes')
        or (params.get('max_passes') or {}).get('value')
        or 0
    )
    disk_pass = _highest_pass_idx(run_dir)
    cur_p = int((lp or {}).get('current_pass') or 0)
    if disk_pass > cur_p:
        cur_p = disk_pass
    if cur_p <= 0:
        cur_p = 1 if max_passes == 1 else 0
    build_rows, by_mat = _read_build_jsonl(run_dir, cur_p)
    pass_profile = _read_latest_pass_profile(run_dir, cur_p)

    path_obj = extract_path_series(
        run_dir,
        lp=lp,
        build_rows=build_rows,
        by_mat=by_mat,
        ident=ident,
        pass_profile=pass_profile,
        step_scale=step_scale,
        limit_n=limit_n,
    )

    now_str = datetime.now(ZoneInfo("America/Chicago")).strftime('%H:%M:%S')
    remote_status = _read_json(run_dir / 'remote-status.json')
    gpu0 = (remote_status.get('gpu0') if isinstance(remote_status, dict) else None)
    log_tail = _read_log_tail(log_path)

    ev_failed_err: str | None = None
    ev_path = run_dir / 'observability' / 'events.jsonl'
    if ev_path.exists():
        try:
            tail_lines = _read_log_tail(ev_path, max_lines=6)
            for raw_ln in reversed(tail_lines):
                obj = json.loads(raw_ln)
                if obj.get('event') == 'run.closed' or obj.get('kind') == 'run_end' or 'status' in obj:
                    st_ev = str(obj.get('status') or (obj.get('attributes') or {}).get('status') or '')
                    if st_ev.upper() == 'FAILED':
                        ev_failed_err = str(
                            obj.get('error')
                            or (obj.get('attributes') or {}).get('error')
                            or 'FAILED'
                        )
                    break
        except Exception:
            pass

    lp_status = str((lp or {}).get('status') or '').lower()
    done_flag = bool((lp or {}).get('done', False) or (res is not None))
    if limit_n is not None and limit_n < path_obj['n_total']:
        done_flag = False
        status = 'replaying'
        phase = f'streaming_matrix_{limit_n}/{path_obj["n_total"]} ({path_obj["current_matrix"]})'
    elif (lp_status == 'failed' or ev_failed_err is not None) and res is None:
        done_flag = False
        status = 'failed'
        base_ph = str((lp or {}).get('phase') or f'pass_{cur_p}')
        phase = f'failed ({ev_failed_err or "error"}) during {base_ph}' if not base_ph.startswith('failed') else base_ph
    elif done_flag:
        status = 'complete'
        phase = str((lp or {}).get('phase') or 'complete')
    elif lp is not None:
        status = 'running'
        phase = str(lp.get('phase') or f'pass_{cur_p}_building')
    elif path_obj['n_done'] > 0 and cur_p > 0:
        status = 'running'
        phase = f'pass_{cur_p}_building ({path_obj["n_done"]}/{path_obj["n_total"]} {path_obj["current_matrix"]})'
    else:
        status = 'running' if remote_status else 'queued'
        phase = _detect_pre_live_phase(run_dir, remote_status=remote_status)

    pass_hist = _compact_pass_history((lp or {}).get('pass_history'))
    if not pass_hist:
        pass_hist = _read_pass_history_from_disk(run_dir)

    snap: dict[str, Any] = dict(
        format='trace-path/2',
        ts=now_str,
        run=run_dir.name,
        objective_mode=str((lp or {}).get('objective_mode') or rule.get('objective_mode') or 'localized'),
        localized_stay_terms=bool((lp or {}).get('localized_stay_terms', rule.get('localized_stay_terms', True))),
        localized_unshrunk_donor=bool((lp or {}).get('localized_unshrunk_donor', rule.get('localized_unshrunk_donor', False))),
        localized_live_differential=bool((lp or {}).get('localized_live_differential', rule.get('localized_live_differential', False))),
        status=status,
        phase=phase,
        done=done_flag,
        step_scale=step_scale,
        max_passes=max_passes,
        current_pass=cur_p,
        best_pass=(lp or {}).get('best_pass', 1 if done_flag and max_passes == 1 else 0),
        elapsed_s=(lp or {}).get('elapsed_seconds'),
        completed_matrices=path_obj['n_done'],
        total_matrices=path_obj['n_total'],
        accepted_matrices=sum(path_obj['acc']),
        median_dw_pct=_r(_median([d for d, a in zip(path_obj['dw'], path_obj['acc']) if a]), 4),
        stock_j_loc=(lp or {}).get('stock_j_loc'),
        best_j_loc=(lp or {}).get('best_j_loc'),
        pass_history=pass_hist,
        path=path_obj,
        gpu0=gpu0,
        log_tail=log_tail,
    )

    if res is not None and limit_n is None:
        it_s = res.get('iterative_summary') or {}
        raw_fail = res.get('failures_only', [])
        failures = raw_fail[:6] if isinstance(raw_fail, list) else raw_fail
        snap['result_summary'] = dict(
            selected_pass=it_s.get('best_pass', res.get('best_step', res.get('selected_pass', 1))),
            stop_reason=it_s.get('stop_reason', (res.get('final_stop_signal') or {}).get('stop_reason', res.get('stop_reason'))),
            passes_executed=it_s.get('passes_executed', res.get('final_step', res.get('passes_executed', 1))),
            failures=failures,
        )

    if compare_refs:
        snap['refs'] = compare_refs

    return _clean_json(snap)


def _parse_compare_arg(raw: str) -> tuple[Path, str | None]:
    if '=' in raw and not Path(raw).exists():
        label, p = raw.split('=', 1)
        return Path(p).resolve(), label.strip() or None
    return Path(raw).resolve(), None
