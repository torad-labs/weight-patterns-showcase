"""Extract exact per-step (388-step) 1535D orthogonal drift Z(i) for Ref + all 22 training steps (0..21).

Computes the exact `RegionalDriftWatchdog` per-reference-step orthogonal RMS excess:
    z_excess(i) = sqrt( (1 / 105) * sum_{m=0}^{104} mean_{j paired to i} max(||delta_o(i,j,m)|| - tau_rms(i,m), 0)^2 )
where delta_o = proj_{perp [g_hat, U]}(turn(j,m) - mu_c(i,m)), matching `subspace-diagnostics.json`'s
`readonly_l_o_rms` (since (1/560) * sum_{i=0}^{559} z_excess(i)^2 == readonly_l_o_rms) to ~1e-6!

Also computes `z_stock_orth(i)` = RMS orthogonal distance from Stock Step 0 (`proj_{perp g_hat}(turn_t - turn_stock)`).
Streams archived steps 1-by-1 from R2 into /tmp/wp_z_work/ (1.1 GB peak temp disk, deleted immediately),
and writes a tiny ~60 KB JSON cache `orth_z_388.json`.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def _fast_reorth_f64(u_raw: np.ndarray, g_hat: np.ndarray, has_g: bool) -> np.ndarray:
    u = np.asarray(u_raw, dtype=np.float64)
    if u.shape[0] == 0:
        return u
    if has_g:
        u = u - np.outer(u @ g_hat, g_hat)
        u = u - np.outer(u @ g_hat, g_hat)
    try:
        chol = np.linalg.cholesky(u @ u.T)
        return np.linalg.solve(chol, u)
    except np.linalg.LinAlgError:
        q_u, _ = np.linalg.qr(u.T, mode='reduced')
        return q_u.T

OUT = Path(__file__).resolve().parent
ART = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/artifact'
DECL = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/declaration.json'
TMP = Path('/tmp/wp_z_work')
TMP_STEP4 = Path('/tmp/wp_z_test')


def extract_turns_from_raw(raw_dir: Path, result_json_path: Path) -> np.ndarray:
    """Fast vectorized extraction of `(T, 105, 1536)` float32 turns (prompt + decode) matching native capture."""
    res = json.loads(result_json_path.read_text())
    max_pos = max(int(r['input_position']) for r in res['steps'])
    positions = list(range(max_pos + 1))
    pos_to_idx = {p: p for p in positions}
    T = len(positions)

    # Collect required labels (140 labels total across 35 layers)
    wanted_labels = {'inp_scaled'}
    for L in range(35):
        wanted_labels.add(f'attn_out-{L}')
        wanted_labels.add(f'pe_in-{L}')
        wanted_labels.add(f'pe_out-{L}')
        if L < 34:
            wanted_labels.add(f'l_out-{L}')

    data = np.memmap(raw_dir / 'stream.f32', dtype='<f4', mode='r')
    # Map label -> array (T, 1536) float32
    vecs: dict[str, np.ndarray] = {}
    with (raw_dir / 'stream.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            lbl = r['label']
            if lbl not in wanted_labels:
                continue
            count = int(r['values'])
            if count == 0:
                continue
            shape = tuple(int(x) for x in r['shape'])
            axis = int(r['token_axis'])
            offset = int(r['offset_bytes']) // 4
            rpos = r['positions']
            hits = [(row, pos_to_idx[int(p)]) for row, p in enumerate(rpos) if int(p) in pos_to_idx]
            if not hits:
                continue
            arr = data[offset:offset + count].reshape(shape, order='F')
            if lbl not in vecs:
                width = count // shape[axis]
                vecs[lbl] = np.empty((T, width), dtype=np.float32)
            out_arr = vecs[lbl]
            if axis == len(shape) - 1:
                flat = arr.reshape(-1, shape[axis], order='F')
                for row, ti in hits:
                    out_arr[ti] = flat[:, row]
            else:
                for row, ti in hits:
                    out_arr[ti] = np.take(arr, row, axis=axis).ravel(order='F')
    data._mmap.close()

    # Normalize each tensor in float64, then compute turn = unit(merged) - unit(incoming)
    unit_vecs: dict[str, np.ndarray] = {}
    for lbl, arr in vecs.items():
        a64 = arr.astype(np.float64)
        nrm = np.linalg.norm(a64, axis=-1, keepdims=True)
        unit_vecs[lbl] = (a64 / np.maximum(nrm, 1e-30)).astype(np.float32)
    del vecs

    turns = np.empty((T, 105, 1536), dtype=np.float32)
    for L in range(35):
        inc0 = 'inp_scaled' if L == 0 else f'l_out-{L - 1}'
        turns[:, 3 * L + 0, :] = unit_vecs[f'attn_out-{L}'] - unit_vecs[inc0]
        turns[:, 3 * L + 1, :] = unit_vecs[f'pe_in-{L}'] - unit_vecs[f'attn_out-{L}']
        turns[:, 3 * L + 2, :] = unit_vecs[f'pe_out-{L}'] - unit_vecs[f'pe_in-{L}']
    del unit_vecs
    return turns


def fadvise_dontneed(path: Path) -> None:
    if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
        try:
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass


def compute_exact_z_for_batch(
    batch_items: list[tuple[str, np.ndarray, np.ndarray]],
    mu_c: np.ndarray,
    g_hat: np.ndarray,
    u_basis: np.ndarray,
    u_rank: np.ndarray,
    c_o: np.ndarray,
    tau_rms: np.ndarray,
    stock_aligned: np.ndarray,
) -> dict[str, dict]:
    """Compute exact per-ref-step z_excess(i), z_stock_orth(i), and total L_O_rms for a batch in ONE sequential u_basis pass."""
    R, M, D = mu_c.shape
    results: dict[str, dict] = {}
    prepared = []
    for key, turns, pairs in batch_items:
        orig = pairs[:, 0].astype(np.int64)
        cur_idx = pairs[:, 1].astype(np.int64)
        mult = np.bincount(orig, minlength=R)
        pairs_by_ref: list[list[int]] = [[] for _ in range(R)]
        for p_idx in range(len(orig)):
            pairs_by_ref[int(orig[p_idx])].append(int(cur_idx[p_idx]))
        prepared.append((key, turns, pairs_by_ref, mult))
        results[key] = dict(
            by_ref_rms_sq=np.zeros(R, dtype=np.float64),
            z_excess=np.zeros(R, dtype=np.float64),
            z_raw_orth=np.zeros(R, dtype=np.float64),
            z_stock_orth=np.zeros(R, dtype=np.float64),
        )

    for i_int in range(R):
        u_slab = u_basis[i_int]  # (105, max_rank, 1536) float32
        for m in range(M):
            gh = g_hat[i_int, m]
            has_g = bool(np.dot(gh, gh) > 0.5)
            r_im = int(u_rank[i_int, m])
            u_orth = _fast_reorth_f64(u_slab[m, :r_im, :], gh, has_g) if r_im > 0 else np.empty((0, D), dtype=np.float64)
            mu_im = mu_c[i_int, m]
            st_im = stock_aligned[i_int, m]
            c_val = float(c_o[i_int, m])
            t_rms = float(tau_rms[i_int, m])
            for key, turns, pairs_by_ref, mult in prepared:
                js = pairs_by_ref[i_int]
                if not js:
                    continue
                inv_k = 1.0 / len(js)
                w_p = inv_k / (R * M)
                cur_rows = turns[js, m, :].astype(np.float64)  # (K, D)
                delta = cur_rows - mu_im[None, :]
                if has_g:
                    delta_o = delta - (delta @ gh)[:, None] * gh[None, :]
                else:
                    delta_o = delta
                if u_orth.shape[0] > 0:
                    delta_o = delta_o - (delta_o @ u_orth.T) @ u_orth
                d_o = np.linalg.norm(delta_o, axis=-1)
                e_rms = np.maximum(d_o - t_rms, 0.0) if c_val > 0.0 else d_o
                e_sq_mean = float(np.mean(e_rms * e_rms))
                results[key]['by_ref_rms_sq'][i_int] += (e_sq_mean / (R * M))
                results[key]['z_excess'][i_int] += e_sq_mean / M
                results[key]['z_raw_orth'][i_int] += float(np.mean(d_o * d_o)) / M

                # Orthogonal distance from Stock Step 0 (perp to g_hat)
                d_st = cur_rows - st_im[None, :]
                if has_g:
                    d_st_o = d_st - (d_st @ gh)[:, None] * gh[None, :]
                else:
                    d_st_o = d_st
                results[key]['z_stock_orth'][i_int] += float(np.mean(np.sum(d_st_o * d_st_o, axis=-1))) / M

    for key in results:
        r = results[key]
        r['l_o_rms_total'] = float(r['by_ref_rms_sq'].sum())
        r['z_excess'] = np.sqrt(np.maximum(r['z_excess'], 0.0))
        r['z_raw_orth'] = np.sqrt(np.maximum(r['z_raw_orth'], 0.0))
        r['z_stock_orth'] = np.sqrt(np.maximum(r['z_stock_orth'], 0.0))
    return results


def fetch_raw_step(rel_run_subpath: str, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['TORAD_RESEARCH_TRACES'] = str(ROOT / 'studies')
    cmd = [
        'torad-research', 'traces', 'download',
        f'{rel_run_subpath}/stream.f32',
        f'{rel_run_subpath}/stream.jsonl',
        '--to', str(dest),
    ]
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    t0 = time.monotonic()
    decl = json.loads(DECL.read_text())
    mu_c = np.load(ART / 'mu_c.npy')
    g_hat = np.load(ART / 'g_hat.npy')
    u_path = ART / 'u_basis.f32.npy'
    u_basis = np.load(u_path, mmap_mode='r')
    u_rank = np.load(ART / 'u_rank.npy')
    c_o = np.load(ART / 'c_o.npy')
    tau_rms = np.load(ART / 'tau_rms.npy')
    stock_aligned = np.load(ART / 'stock_ref_aligned_turns.f32.npy').astype(np.float64)
    ref_turns = np.load(ROOT / decl['reference_turns']['record']).astype(np.float32)

    v2_loop = ROOT / 'studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/loop'
    c1_loop = ROOT / 'studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-cont1/loop'

    step_specs = []
    for s in range(12):
        step_specs.append((
            s,
            v2_loop / str(s),
            f'04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/loop/{s}/capture/raw/discovery-05-channel-h1',
        ))
    for s in range(1, 11):
        step_specs.append((
            11 + s,
            c1_loop / str(s),
            f'04-round-2-overlap/runs/subspace-trace-stock-stage-a-cont1/loop/{s}/capture/raw/discovery-05-channel-h1',
        ))

    # Process local steps FIRST (Step 11 & Step 21 + Step 4 if in /tmp/wp_z_test) so parity is verified in 10s!
    out_path = OUT / 'orth_z_388.json'
    all_out: dict[str, dict] = json.loads(out_path.read_text()) if out_path.exists() else {}

    ordered_specs = sorted(
        step_specs,
        key=lambda x: 0 if (x[1] / 'capture/raw/discovery-05-channel-h1/stream.f32').exists()
        else (1 if (x[0] == 4 and (TMP_STEP4 / 'stream.f32').exists()) else 2),
    )

    batch: list[tuple[str, np.ndarray, np.ndarray]] = []
    if 'ref' not in all_out:
        batch.append(('ref', ref_turns, np.column_stack([np.arange(560), np.arange(560)]).astype(np.int64)))
    expected_lo: dict[str, float] = {}

    def flush_batch():
        nonlocal batch
        if not batch:
            return
        t_b = time.monotonic()
        res = compute_exact_z_for_batch(batch, mu_c, g_hat, u_basis, u_rank, c_o, tau_rms, stock_aligned)
        fadvise_dontneed(u_path)
        for k, v in res.items():
            exp = expected_lo.get(k)
            err = abs(v['l_o_rms_total'] - exp) if exp is not None else 0.0
            print(
                f"  [{k:>7s}] L_O_rms={v['l_o_rms_total']:.6f}"
                + (f" (expected {exp:.6f}, err={err:.2e})" if exp is not None else "")
                + f" | z_excess[172:] mean={v['z_excess'][172:].mean():.4f} max={v['z_excess'][172:].max():.4f}"
                + f" | z_stock[172:] mean={v['z_stock_orth'][172:].mean():.4f}",
                flush=True,
            )
            all_out[k] = dict(
                l_o_rms_total=round(v['l_o_rms_total'], 8),
                z_excess=[round(float(x), 5) for x in v['z_excess'][172:]],
                z_raw_orth=[round(float(x), 5) for x in v['z_raw_orth'][172:]],
                z_stock_orth=[round(float(x), 5) for x in v['z_stock_orth'][172:]],
            )
        out_path.write_text(json.dumps(all_out))
        print(f"  Batch of {len(batch)} projected & saved in {time.monotonic() - t_b:.1f}s ({len(all_out)}/23 done)", flush=True)
        batch = []

    for cum_s, sdir, rel_raw in ordered_specs:
        k = f'step_{cum_s}'
        if k in all_out:
            continue
        pairs = np.load(sdir / 'pairs.npy')
        sdiag = json.loads((sdir / 'subspace-diagnostics.json').read_text())
        expected_lo[k] = float(sdiag['readonly_watchdog']['readonly_l_o_rms'])
        local_raw = sdir / 'capture/raw/discovery-05-channel-h1'
        res_json = local_raw / 'result.json'

        if (local_raw / 'stream.f32').exists() and (local_raw / 'stream.jsonl').exists():
            print(f"Loading local {k}...", flush=True)
            turns = extract_turns_from_raw(local_raw, res_json)
        elif cum_s == 4 and (TMP_STEP4 / 'stream.f32').exists() and (TMP_STEP4 / 'stream.jsonl').exists():
            print(f"Loading pre-downloaded {k} from {TMP_STEP4}...", flush=True)
            turns = extract_turns_from_raw(TMP_STEP4, res_json)
            shutil.rmtree(TMP_STEP4, ignore_errors=True)
        else:
            t_dl = time.monotonic()
            fetch_raw_step(rel_raw, TMP)
            dl_s = time.monotonic() - t_dl
            turns = extract_turns_from_raw(TMP, res_json)
            shutil.rmtree(TMP, ignore_errors=True)
            print(f"Fetched + extracted {k} in {dl_s:.1f}s (T={turns.shape[0]})", flush=True)

        batch.append((k, turns, pairs))
        if len(batch) >= 4:
            flush_batch()

    flush_batch()
    shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree(TMP_STEP4, ignore_errors=True)

    print(f"Saved {out_path.name} ({out_path.stat().st_size:,} bytes) in {time.monotonic() - t0:.1f}s total.", flush=True)


if __name__ == '__main__':
    main()
