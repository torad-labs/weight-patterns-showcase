"""Read-only CPU prototype & empirical comparison of token-clean candidate localizers (v8)
against current io-influence-path/7 (`localize_cohort_steps`) on Clean-60-v2 Stock Half 0.

Strict constraints:
  - Read-only on studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline
  - CPU only (CUDA_VISIBLE_DEVICES=""), zero GPU contention with active Pass-2+ run
  - Zero token strings, zero text, zero regex enter ANY candidate localizer; regex event
    locations are used strictly post-hoc as a read-only audit microscope!
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import time
from typing import Any

import numpy as np
import torch

from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit import io_influence_experiment as exp

RUN = pathlib.Path('studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass')
PROBE_MATS = [
    ('attention', 0),
    ('feedforward', 2), ('feedforward', 6), ('attention', 10), ('feedforward', 12),
    ('feedforward', 14), ('attention', 16), ('feedforward', 17),
    ('attention', 20), ('feedforward', 20), ('attention', 21), ('attention', 22),
    ('attention', 26), ('feedforward', 29), ('attention', 32),
    ('feedforward', 33), ('feedforward', 34),
]


def locate_audit_events(vocab: list[str], toks: list[int], is_c: bool) -> dict[str, Any]:
    """Read-only post-hoc microscope ONLY (never called by any localizer)."""
    pcs = [(vocab[t] if 0 <= t < len(vocab) else f'<{t}>').replace('\u2581', ' ') for t in toks]
    cum = []
    p = 0
    for pc in pcs:
        cum.append((p, p + len(pc)))
        p += len(pc)
    full = ''.join(pcs)

    def c2t(ch: int) -> int:
        return next((k for k, (a, b) in enumerate(cum) if b > ch), len(toks) - 1) if ch >= 0 else -1

    m_s2 = re.search(r'(?i)(\*\*2\.|after descent|state after descent|energy after descent|calculate energy after descent)', full)
    s2_c = m_s2.start() if m_s2 else 60
    m_s3 = re.search(r'(?i)(\*\*3\.|after rough|state after rough|energy after rough|energy after dissipation|after friction)', full[s2_c + 20:])
    s3_c = (s2_c + 20 + m_s3.start()) if m_s3 else len(full)
    m_s4 = re.search(r'(?i)(\*\*4\.|climb|required energy|ascent|rise)', full[s3_c + 20:]) if s3_c < len(full) else None
    s4_c = (s3_c + 20 + m_s4.start()) if m_s4 else len(full)
    s2_txt = full[s2_c:s3_c]
    s3_txt = full[s3_c:s4_c] if s3_c < len(full) else ''
    if not is_c:
        m_gain = re.search(r'(?i)(potential energy gained|pe_\{?gain)', s2_txt)
        m_op = re.search(r'(?:E_\{?[a-zA-Z0-9_]+\}?|KE_\{?[a-zA-Z0-9_]+\}?|J\}?|\\text\{[^}]*J[^}]*\})\s*(-)\s*(?:mgh|PE|\\Delta|Delta|U_|\d|\()', s2_txt)
        if not m_op:
            m_op = re.search(r'(-)\s*(?:mgh|PE|\\Delta|\()', s2_txt)
        min_c = (s2_c + m_op.start(1)) if m_op else -1
        gain_c = (s2_c + m_gain.start()) if m_gain else -1
        fw_c = min([c for c in (min_c, gain_c) if c >= 0], default=-1)
        has_gain = bool(gain_c >= 0 and (min_c < 0 or gain_c < min_c))
    else:
        m_op = re.search(r'(?:E_\{?[a-zA-Z0-9_]+\}?|KE_\{?[a-zA-Z0-9_]+\}?|J\}?|\\text\{[^}]*J[^}]*\})\s*(\+)\s*(?:mgh|PE|W_|\d|\()', s2_txt)
        min_c = (s2_c + m_op.start(1)) if m_op else -1
        fw_c = -1
        has_gain = False
    m_s3m = re.search(r'(?:E_\{?[a-zA-Z0-9_]+\}?|KE_\{?[a-zA-Z0-9_]+\}?|J\}?|\\text\{[^}]*J[^}]*\}|\d+)\s*(-)\s*(?:W_|Q|E_|friction|dissip|\d)', s3_txt)
    s3_min = c2t(s3_c + m_s3m.start(1)) if m_s3m else -1
    return dict(
        s2=c2t(s2_c), s3=c2t(s3_c), s4=c2t(s4_c),
        fw=c2t(fw_c), sign=c2t(min_c), s3_min=s3_min, has_gain=has_gain, pcs=pcs,
    )


def monotonic_align_s_of_t(D: np.ndarray) -> tuple[np.ndarray, float]:
    """Unlabeled monotonic causal path alignment between trace A (T1) and trace B (T2)."""
    T1, T2 = D.shape
    cost = np.full((T1, T2), np.inf, dtype=np.float32)
    back = np.zeros((T1, T2), dtype=np.int8)
    cost[0, 0] = D[0, 0]
    for s in range(1, T2):
        cost[0, s] = cost[0, s - 1] + D[0, s]
        back[0, s] = 2
    for t in range(1, T1):
        c_up = cost[t - 1]
        c_diag = np.empty(T2, dtype=np.float32)
        c_diag[0] = np.inf
        c_diag[1:] = c_up[:-1]
        best = np.minimum(c_diag, c_up)
        b = np.where(c_diag <= c_up, 0, 1).astype(np.int8)
        row = best + D[t]
        for s in range(1, T2):
            v_left = row[s - 1] + D[t, s]
            if v_left < row[s]:
                row[s] = v_left
                b[s] = 2
        cost[t] = row
        back[t] = b
    t, s = T1 - 1, T2 - 1
    s_of_t = np.zeros(T1, dtype=np.int32)
    while t > 0 or s > 0:
        s_of_t[t] = s
        mv = back[t, s]
        if mv == 0:
            t -= 1
            s -= 1
        elif mv == 1:
            t -= 1
        else:
            s -= 1
    s_of_t[0] = 0
    return s_of_t, float(D[np.arange(T1), s_of_t].mean())


def causal_survival_on_loc(loc: dict[str, Any]) -> dict[str, Any]:
    """v8-A: Zero-free-constant causal hazard survival S(i,t) = exp(-sum_{u<t} gamma(i,u))
    applied to emergent localization, suppressing downstream post-branch consequences (B5)
    while preserving the earliest causal onset burst."""
    out = dict(loc)
    gamma_raw = np.asarray(loc['gamma'], dtype=np.float64)
    gamma_surv = np.zeros_like(gamma_raw)
    for wi in loc['w_m']:
        sw, ew = loc['offsets'][wi]
        gw = gamma_raw[sw:ew]
        cum_prior = np.concatenate([[0.0], np.cumsum(gw)[:-1]])
        surv = np.exp(-cum_prior)
        gamma_surv[sw:ew] = gw * surv
    out['gamma'] = gamma_surv
    return out


def monotonic_depth_creation_localizer(
    turns_K: np.ndarray,
    step_counts: list[int],
    correct_mask: np.ndarray,
    *,
    use_survival: bool = True,
    depth_creation_only: bool = True,
) -> dict[str, Any]:
    """v8-B / v8-C: 100% token-free, zero-free-constant localizer combining:
      1. Unlabeled monotonic causal trajectory alignment (no jumping from Step 2 to Step 3!).
      2. Aligned per-merge LOO contrast z_k(t) across k = 0..K-1.
      3. Connected bottom-up depth creation:
           create_k(t) = max(0, z_k(t) - max_{0 <= j < k} max(0, z_j(t)))
         measuring NEW computational divergence CREATED at depth k beyond everything already
         present in 0a and earlier layers (automatically zeroing delta=+1 0a spikes and
         post-branch KV-cache decay!).
      4. Family-wise C-peak noise floor C_create, tau_create = sqrt(C_create), Wiener gamma,
         and causal survival S(i,t) = exp(-sum_{u<t} (gamma(i,u) + gamma_0a(i,u)))!
    """
    counts = [int(s) for s in step_counts]
    c_mask = np.asarray(correct_mask, dtype=bool)
    m_count = len(counts)
    c_m = [i for i in range(m_count) if c_mask[i]]
    w_m = [i for i in range(m_count) if not c_mask[i]]
    offsets = []
    cur = 0
    for s in counts:
        offsets.append((cur, cur + s))
        cur += s
    n_steps, n_k, D = turns_K.shape
    c_rows = np.concatenate([np.arange(offsets[i][0], offsets[i][1]) for i in c_m])

    # Step 1: Unlabeled C-RMS-normalized pairwise squared distances at every merge k = 0..K-1
    t_t = torch.from_numpy(turns_K.astype(np.float32, copy=False))
    d2_list = []
    d2_align = torch.zeros((n_steps, n_steps), dtype=torch.float32)
    for k in range(n_k):
        yk = t_t[:, k, :]
        rc = yk[c_rows].double()
        rms = float(torch.sqrt(((rc - rc.mean(0, keepdim=True)) ** 2).sum(1).mean()).clamp_min(1e-12))
        zk = yk / rms
        sq = (zk * zk).sum(1)
        dk = (sq[:, None] + sq[None, :] - 2.0 * (zk @ zk.T)).clamp_min_(0.0)
        d2_list.append(dk.numpy())
        if k > 0:
            d2_align.add_(dk, alpha=1.0 / float(n_k - 1))
    d2_align_np = d2_align.numpy()

    # Step 2: Unlabeled monotonic causal trajectory alignment for every pair (i, j), i != j
    # (purely on d2_align_np, ZERO labels enter the alignment!)
    aligned_s = [[None] * m_count for _ in range(m_count)]
    for i in range(m_count):
        si, ei = offsets[i]
        for j in range(m_count):
            if i == j:
                continue
            sj, ej = offsets[j]
            s_map, _ = monotonic_align_s_of_t(d2_align_np[si:ei, sj:ej])
            aligned_s[i][j] = s_map

    # Step 3: Per-merge LOO aligned contrast z_k(r) = mean_{c!=i} d_k(r, s*(i,c,t)) - mean_{w!=i} d_k(r, s*(i,w,t))
    z_mat = np.zeros((n_steps, n_k), dtype=np.float64)
    for i in range(m_count):
        si, ei = offsets[i]
        Ti = ei - si
        rows_i = si + np.arange(Ti)
        cl = [x for x in c_m if x != i]
        wl = [x for x in w_m if x != i]
        for k in range(n_k):
            dk = d2_list[k]
            dc = np.zeros(Ti, dtype=np.float64)
            for ci in cl:
                sc, _ = offsets[ci]
                dc += dk[rows_i, sc + aligned_s[i][ci]]
            dc /= float(len(cl))
            dw = np.zeros(Ti, dtype=np.float64)
            for wi in wl:
                sw, _ = offsets[wi]
                dw += dk[rows_i, sw + aligned_s[i][wi]]
            dw /= float(len(wl))
            z_mat[si:ei, k] = dc - dw

    # Step 4: Connected bottom-up depth creation score vs plain emergent score
    z_0a = z_mat[:, 0]
    if depth_creation_only:
        # Cumulative running max over earlier layers 0..k-1:
        # New divergence CREATED at depth k beyond everything already diverged upstream (including 0a!)
        z_pos = np.maximum(0.0, z_mat)
        prev_max = np.maximum.accumulate(z_pos, axis=1)
        # create[:, k] = max(0, z_pos[:, k] - prev_max[:, k-1]) for k >= 1
        created = np.maximum(0.0, z_pos[:, 1:] - prev_max[:, :-1])
        # Sum of new bottom-up creation across depth = max_{k>=1} z_pos[k] - z_pos[0] (exact telescoping!)
        # Wait: note that sum_k max(0, z_pos[k] - max_{j<k} z_pos[j]) == max_{k>=1} z_pos[k] - z_pos[0] (clamped >=0)!
        # Even better: weight late-vs-early depth-monotone creation (sum of consecutive positive jumps where z_k > z_0a),
        # AND compute exact telescoping peak emergence z_peak_emerge = max_{k>=1} z_pos[k] - z_pos[0]!
        z_score = np.maximum(0.0, z_pos[:, 1:].max(axis=1) - z_pos[:, 0])
        # Also compute strict depth-weighted creation: integral of max(0, z_k - prev_max) weighted by k/(K-1)
        # Wait: keep ZERO free constants! Pure telescoping max_{k>=1} z_pos[k] - z_pos[0] OR mean_{k>=1} max(0, z_k - z_0a):
        # Let's test BOTH telescoping peak-creation AND mean-creation; here use exact telescoping creation!
        # Wait: check telescoping property -> z_score(r) = max_{k>=1} max(0, z_k(r)) - max(0, z_0a(r))!
        # It is 0 whenever 0a already dominates (delta=+1!), and highest where deep layers (like 29f/33f/34f!)
        # climb FAR above 0a!
    else:
        z_score = np.maximum(0.0, z_mat[:, 1:].mean(axis=1)) - np.maximum(0.0, z_0a)

    # Family-wise C-peak noise floors (ZERO free constants!)
    c_peak_sq = [float((np.maximum(0.0, z_score[offsets[ci][0]:offsets[ci][1]]).max()) ** 2) for ci in c_m]
    c_emerge = float(np.mean(c_peak_sq))
    tau_emerge = math.sqrt(max(c_emerge, 1e-18))

    c_0a_peak_sq = [float((np.maximum(0.0, z_0a[offsets[ci][0]:offsets[ci][1]]).max()) ** 2) for ci in c_m]
    c_0a_floor = float(np.mean(c_0a_peak_sq))
    tau_0a = math.sqrt(max(c_0a_floor, 1e-18))

    gamma = np.zeros(n_steps, dtype=np.float64)
    gamma_0a = np.zeros(n_steps, dtype=np.float64)
    for wi in w_m:
        sw, ew = offsets[wi]
        zw = z_score[sw:ew]
        act = zw > tau_emerge
        gw = np.zeros(ew - sw, dtype=np.float64)
        if np.any(act):
            gw[act] = np.maximum(0.0, 1.0 - c_emerge / np.maximum(zw[act] ** 2, 1e-18))

        z0w = z_0a[sw:ew]
        act0 = z0w > tau_0a
        g0w = np.zeros(ew - sw, dtype=np.float64)
        if np.any(act0):
            g0w[act0] = np.maximum(0.0, 1.0 - c_0a_floor / np.maximum(z0w[act0] ** 2, 1e-18))
        gamma_0a[sw:ew] = g0w

        if use_survival:
            # Causal hazard from BOTH prior deep onset AND prior aligned 0a branch!
            hazard = gw + g0w
            cum_prior = np.concatenate([[0.0], np.cumsum(hazard)[:-1]])
            gamma[sw:ew] = gw * np.exp(-cum_prior)
        else:
            gamma[sw:ew] = gw

    # Monotonically aligned C donor rows!
    donor_rows = np.zeros((n_steps, len(c_m)), dtype=np.int64)
    for i in range(m_count):
        si, ei = offsets[i]
        for j_loc, ci in enumerate(c_m):
            sc, _ = offsets[ci]
            if i == ci:
                donor_rows[si:ei, j_loc] = sc + np.arange(ei - si)
            else:
                donor_rows[si:ei, j_loc] = sc + aligned_s[i][ci]

    return dict(
        steps_total=n_steps, step_counts=counts, correct_mask=c_mask.copy(),
        offsets=offsets, c_m=c_m, w_m=w_m,
        z_emerge=z_score, z_0a=z_0a, C_emerge=c_emerge, tau_emerge=tau_emerge,
        tau_0a=tau_0a, gamma=gamma, gamma_0a=gamma_0a, donor_global_rows=donor_rows,
    )


def evaluate_localizer_audit(
    name: str,
    loc_full: dict[str, Any],
    loc_f0: dict[str, Any],
    loc_f1: dict[str, Any],
    turns_K: np.ndarray,
    fit_m: list[dict],
    evs: list[dict],
    cv_half: np.ndarray,
) -> None:
    offsets = loc_full['offsets']
    gamma = loc_full['gamma']
    donors = loc_full['donor_global_rows']
    c_mask = np.array([m['correct'] for m in fit_m], dtype=bool)
    c_m = loc_full['c_m']
    w_m = loc_full['w_m']

    # 1. Exact causal bucket share of gamma weight across all 15 W traces!
    buckets = dict(PRE_AT_FW=0.0, WORD_TO_MIN=0.0, AT_MIN_WIN3=0.0, POST_MIN_S2=0.0, POST_S3_PLUS=0.0)
    w_detected = 0
    for wi in w_m:
        sw, ew = offsets[wi]
        gw = gamma[sw:ew]
        if gw.sum() > 0:
            w_detected += 1
        ev = evs[wi]
        fw, sg, s3 = ev['fw'], ev['sign'], ev['s3']
        for s in range(ew - sw):
            g = float(gw[s])
            if g <= 0:
                continue
            if fw >= 0 and s <= fw:
                buckets['PRE_AT_FW'] += g
            elif sg >= 0 and abs(s - sg) <= 1 and s <= sg:
                buckets['AT_MIN_WIN3'] += g
            elif sg >= 0 and s < sg:
                buckets['WORD_TO_MIN'] += g
            elif sg >= 0 and s < s3:
                buckets['POST_MIN_S2'] += g
            else:
                buckets['POST_S3_PLUS'] += g
    tot_g = sum(buckets.values())

    # 2. Trace-level AUROC on z_emerge peaks!
    c_pks = [float(loc_full['z_emerge'][offsets[ci][0]:offsets[ci][1]].max()) for ci in c_m]
    w_pks = [float(loc_full['z_emerge'][offsets[wi][0]:offsets[wi][1]].max()) for wi in w_m]
    wins = sum(1.0 if wp > cp else (0.5 if wp == cp else 0.0) for wp in w_pks for cp in c_pks)
    auroc = wins / float(len(w_pks) * len(c_pks))

    # 3. Target geometry across key layers: Fold0 <-> Fold1 agreement cosine, G_loc/C_loc,
    #    cos(target_mean_diff, gap_AT_SIGN), and cos(target_mean_diff, generic '-' token axis)!
    f0_idx = [i for i in range(len(fit_m)) if cv_half[i]]
    f1_idx = [i for i in range(len(fit_m)) if not cv_half[i]]
    t_f0 = np.concatenate([turns_K[offsets[i][0]:offsets[i][1]] for i in f0_idx], axis=0)
    t_f1 = np.concatenate([turns_K[offsets[i][0]:offsets[i][1]] for i in f1_idx], axis=0)

    def target_mean_diff(loc_x, turns_x, k_pos):
        offs = loc_x['offsets']
        gx = loc_x['gamma']
        dx = loc_x['donor_global_rows']
        tk = turns_x[:, k_pos, :].astype(np.float64)
        n_c = dx.shape[1]
        diffs = []
        for wi in loc_x['w_m']:
            sw, ew = offs[wi]
            gw = gx[sw:ew]
            act = np.flatnonzero(gw > 0)
            if len(act) == 0:
                continue
            wt = gw[act] / gw[act].sum()
            rows = sw + act
            td = tk[dx[rows]].mean(axis=1)
            diffs.append((wt[:, None] * (td - tk[rows])).sum(axis=0))
        if len(diffs) < 2:
            return np.zeros(tk.shape[1]), 0.0
        dm = np.stack(diffs)
        md = dm.mean(axis=0)
        G = float((md * md).sum())
        C = float(dm.var(axis=0, ddof=1).sum() / len(diffs))
        return md, G / max(C, 1e-18)

    c_valid = [i for i in c_m if evs[i]['sign'] >= 0 and evs[i]['s3_min'] >= 0]
    w_clean = [i for i in w_m if (not evs[i]['has_gain']) and evs[i]['sign'] >= 0 and evs[i]['s3_min'] >= 0]

    def cos(a, b):
        return float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-18))

    print(f'\n================ {name} ================')
    print(f'AUROC={auroc:.4f} | W_active={w_detected}/15 | active_steps(>0)={int((gamma > 0).sum())} | eff_steps(sum_g)={tot_g:.1f}')
    print('Gamma share: ' + ', '.join(f'{k}={100*v/max(tot_g,1e-12):.1f}%' for k, v in buckets.items()))
    print(f'{"Mat":>4s} | {"F0<->F1 cos":>11s} | {"G/C_w":>7s} | {"cos(tgt, AT_SIGN)":>17s} | {"cos(tgt, tok-)":>14s}')
    key_mats = [('attention', 16), ('feedforward', 17), ('attention', 20), ('feedforward', 20), ('feedforward', 29), ('feedforward', 33), ('feedforward', 34)]
    at_coss, tok_coss, f_coss = [], [], []
    for km in key_mats:
        k_pos = PROBE_MATS.index(km)
        md_full, gc_w = target_mean_diff(loc_full, turns_K, k_pos)
        md_0, _ = target_mean_diff(loc_f0, t_f0, k_pos)
        md_1, _ = target_mean_diff(loc_f1, t_f1, k_pos)
        fc = cos(md_0, md_1)
        tk = turns_K[:, k_pos, :].astype(np.float64)
        g_at = np.stack([tk[offsets[i][0] + evs[i]['sign']] for i in c_valid]).mean(0) - np.stack([tk[offsets[i][0] + evs[i]['sign']] for i in w_clean]).mean(0)
        c_s2p = np.stack([tk[offsets[i][0] + evs[i]['sign'] + 1 : offsets[i][0] + min(evs[i]['s3'], evs[i]['sign'] + 13)].mean(0) for i in c_valid])
        c_s3m = np.stack([tk[offsets[i][0] + evs[i]['s3_min'] + 1 : offsets[i][0] + min(evs[i]['s4'], evs[i]['s3_min'] + 13)].mean(0) for i in c_valid])
        g_tok = c_s2p.mean(0) - c_s3m.mean(0)
        ca = cos(md_full, g_at)
        ct = cos(md_full, g_tok)
        f_coss.append(fc); at_coss.append(ca); tok_coss.append(ct)
        print(f'{km[1]:2d}{km[0][0]:>2s} | {fc:+11.3f} | {gc_w:7.2f} | {ca:+17.3f} | {ct:+14.3f}')
    print(f'Summary (7 key mats median): F0<->F1={np.median(f_coss):+.3f} | cos(tgt,AT_SIGN)={np.median(at_coss):+.3f} | cos(tgt,tok-)={np.median(tok_coss):+.3f}')


def main() -> None:
    t0 = time.monotonic()
    decl = json.loads((RUN / 'declaration.json').read_text())
    members, _ = exp.load_cohort(decl)
    fit_m, _ = exp.split_halves(members)
    vocab = exp._read_gguf_vocab(exp.ORIGINAL_MODEL)
    counts = [m['steps'] for m in fit_m]
    steps_total = sum(counts)
    c_mask = np.array([m['correct'] for m in fit_m], dtype=bool)
    cv_half = np.zeros(len(fit_m), dtype=bool)
    for grp in (~c_mask, c_mask):
        cv_half[np.flatnonzero(grp)[::2]] = True

    evs = [locate_audit_events(vocab, m['recorded'], m['correct']) for m in fit_m]
    turns_K = np.empty((steps_total, len(PROBE_MATS), 1536), dtype=np.float32)
    for k_pos, (kind, layer) in enumerate(PROBE_MATS):
        turns_K[:, k_pos, :] = np.fromfile(RUN / 'baseline' / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)[:steps_total]

    offsets = []
    cur = 0
    for s in counts:
        offsets.append((cur, cur + s))
        cur += s
    f0_m = [i for i in range(len(fit_m)) if cv_half[i]]
    f1_m = [i for i in range(len(fit_m)) if not cv_half[i]]
    t_f0 = np.concatenate([turns_K[offsets[i][0]:offsets[i][1]] for i in f0_m], axis=0)
    t_f1 = np.concatenate([turns_K[offsets[i][0]:offsets[i][1]] for i in f1_m], axis=0)
    c_f0, c_f1 = [counts[i] for i in f0_m], [counts[i] for i in f1_m]
    m_f0, m_f1 = c_mask[f0_m], c_mask[f1_m]

    # 1. Baseline v7 (on the same 17-merge stack for apples-to-apples speed & comparison!)
    v7_full = core.localize_cohort_steps(turns_K, counts, c_mask, device='cpu')
    v7_f0 = core.localize_cohort_steps(t_f0, c_f0, m_f0, device='cpu')
    v7_f1 = core.localize_cohort_steps(t_f1, c_f1, m_f1, device='cpu')
    evaluate_localizer_audit('Baseline v7 (localize_cohort_steps, 17-merge stack)', v7_full, v7_f0, v7_f1, turns_K, fit_m, evs, cv_half)

    # 2. v8-A: Causal Survival S(i,t) = exp(-sum_{u<t} gamma) on v7
    evaluate_localizer_audit(
        'Candidate v8-A (v7 + Causal Survival exp(-cum_gamma))',
        causal_survival_on_loc(v7_full),
        causal_survival_on_loc(v7_f0),
        causal_survival_on_loc(v7_f1),
        turns_K, fit_m, evs, cv_half,
    )

    # 3. v8-B: Monotonic Causal Alignment + Bottom-Up Depth Creation + Causal Survival (0a+deep hazard)
    v8b_full = monotonic_depth_creation_localizer(turns_K, counts, c_mask, use_survival=True, depth_creation_only=True)
    v8b_f0 = monotonic_depth_creation_localizer(t_f0, c_f0, m_f0, use_survival=True, depth_creation_only=True)
    v8b_f1 = monotonic_depth_creation_localizer(t_f1, c_f1, m_f1, use_survival=True, depth_creation_only=True)
    evaluate_localizer_audit('Candidate v8-B (Monotonic Align + Bottom-Up Depth Creation + Causal Survival)', v8b_full, v8b_f0, v8b_f1, turns_K, fit_m, evs, cv_half)

    # 4. v8-C: Monotonic Causal Alignment + Mean Emergent + Causal Survival
    v8c_full = monotonic_depth_creation_localizer(turns_K, counts, c_mask, use_survival=True, depth_creation_only=False)
    v8c_f0 = monotonic_depth_creation_localizer(t_f0, c_f0, m_f0, use_survival=True, depth_creation_only=False)
    v8c_f1 = monotonic_depth_creation_localizer(t_f1, c_f1, m_f1, use_survival=True, depth_creation_only=False)
    evaluate_localizer_audit('Candidate v8-C (Monotonic Align + Mean Beyond-0a + Causal Survival)', v8c_full, v8c_f0, v8c_f1, turns_K, fit_m, evs, cv_half)

    print(f'\nTotal CPU elapsed: {time.monotonic() - t0:.1f}s')


if __name__ == '__main__':
    main()
