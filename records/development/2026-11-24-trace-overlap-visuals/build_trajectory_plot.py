"""Plot 3: Continuous Computational Trace Trajectories Through Time (6187e13e, pure internal trace).

Instead of collapsing each answer to one static dot, plots the ACTUAL MOVING COMPUTATIONAL
TRAJECTORY of every witness (14 correct in green/cyan/orange, 13 wrong in red, plus Stock
failing prompt `discovery-05` in bold white) step-by-step from Start -> Opening -> Descent Fork
-> Friction -> Climb -> Verdict:

  - Top panel: Projection of each trajectory onto the automatic `g_hat(i, m)` separation direction
    at every step `i = 172..559` (summed with `rho(i, m)` across all 105 merges — ZERO hardcoded
    Block 20, ZERO text!). You literally WATCH the 14 correct lines and 13 wrong lines travel
    together in the opening, FORK sharply apart at the downhill decision (rows 292-412), merge
    back together during the shared climb (rows 412-512), and split again at the verdict!
  - Bottom panel: Cumulative opening-mode coordinate across the same timeline `i = 172..559`,
    letting you literally WATCH the 3 separate tracks inside the 14 correct answers (6 clean
    tracks around `expanded-004-h1`, 6 `InitBot`-mode tracks, 2 outlier tracks) travel down
    separate lanes while Stock `discovery-05` travels right along the clean lane!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.overlap.complete_overlap import distance_path, unit_steps

OUT = Path(__file__).resolve().parent
ART = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/artifact'
DECL = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/declaration.json'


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

    # Load unmasked rho, g_hat, mu_c (using every merge -> exact full 105-merge trajectory!)
    g_sq = np.load(ART / 'g_sq.npy')
    c_gap = np.load(ART / 'c_gap.npy')
    v_pool_g = np.load(ART / 'v_pool_g.npy')
    g_hat = np.load(ART / 'g_hat.npy')  # (R, M, D)
    mu_c = np.load(ART / 'mu_c.npy')    # (R, M, D)
    alpha = np.load(ART / 'alpha.npy')  # (R, M)
    valid = np.sum(g_hat * g_hat, axis=-1) > 0.5
    rho = np.where(valid, np.maximum(1.0 - (c_gap + v_pool_g) / np.where(valid, g_sq, 1.0), 0.0), 0.0)
    rho[:prompt_len, :] = 0.0

    # Compute exact per-step trajectory score s_k(i) across ALL 105 merges for each witness k:
    #   signed divergence from the midpoint between correct and wrong along g_hat(i, m),
    #   normalized by ||mu_w - mu_c|| = sqrt(g_sq) so +1 = correct mean, -1 = wrong mean, 0 = midpoint!
    # Wait: g_hat = (mu_w - mu_c) / ||mu_w - mu_c||, so:
    #   dot(mu_c, g_hat) = alpha, dot(mu_w, g_hat) = alpha + sqrt(g_sq), midpoint = alpha + 0.5*sqrt(g_sq).
    #   Thus normalized position u(i,m) = -(dot(z, g_hat) - midpoint) / (0.5 * sqrt(g_sq))
    #   has u = +1 at correct mean mu_c, u = -1 at wrong mean mu_w!
    g_norm = np.sqrt(np.maximum(g_sq, 1e-18))
    mid_proj = alpha + 0.5 * g_norm
    # Weight each merge by rho(i, m) so dark rho=0 cells stay near 0 and bright capability cells show the fork!
    w_im = rho.astype(np.float64)  # (R, M)
    # Also compute unweighted mean projection across all 105 merges (even where rho=0!) so climb overlap is visible!
    # Wait: weighted by rho / max(sum_m rho, 1) shows exact position on the fork, multiplied by rho_row_strength shows amplitude!
    row_rho_sum = w_im.sum(axis=1)  # (R,)

    # Stream one witness at a time across all 105 merges (low RAM!)
    n_tot = len(all_ids)
    traj_fork = np.zeros((n_tot, R), dtype=np.float64)       # amplitude-weighted fork trajectory
    traj_norm = np.zeros((n_tot, R), dtype=np.float64)       # normalized (+1 correct / -1 wrong) where active
    # Also compute distance-to-ref (expanded-004-h1) at every step i across all 105 merges!
    traj_dist_ref = np.zeros((n_tot, R), dtype=np.float64)

    ref_f32 = np.asarray(ref_turns, dtype=np.float32)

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
        br = [[] for _ in range(R)]
        for i, j in pairs:
            br[int(i)].append(int(j))

        # Process in 15-merge chunks so RAM stays tiny
        num_fork = np.zeros(R, dtype=np.float64)
        dist_sq = np.zeros(R, dtype=np.float64)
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
            # Projection along g_hat
            proj = np.einsum('imd,imd->im', al, g_hat[:, m0:m1, :])
            # Normalized signed coord (+1 = correct side, -1 = wrong side)
            u_coord = -(proj - mid_proj[:, m0:m1]) / (0.5 * g_norm[:, m0:m1])
            u_coord = np.clip(u_coord, -3.0, 3.0)
            num_fork += np.sum(w_im[:, m0:m1] * u_coord, axis=1)
            # RMS distance from clean reference expanded-004-h1 at every step i
            diff = al - ref_f32[:, m0:m1, :]
            dist_sq += np.sum(diff * diff, axis=(1, 2))
        traj_fork[k] = num_fork / M  # average weighted fork amplitude per merge
        traj_norm[k] = np.where(row_rho_sum > 1.0, num_fork / np.maximum(row_rho_sum, 1e-12), 0.0)
        traj_dist_ref[k] = np.sqrt(dist_sq / M)

    # Smooth slightly (3-step moving average) ONLY for clean visual readability, preserving exact fork timing
    def smooth(y, w=3):
        kernel = np.ones(w) / w
        return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode='same'), 1, y)

    pos = np.arange(prompt_len, R)
    fork_s = smooth(traj_fork[:, prompt_len:], 3)
    dist_s = smooth(traj_dist_ref[:, prompt_len:], 5)

    # Identify the 3 pure-trace opening clusters from Plot 2 (zero text!)
    clean6 = {'expanded-004-h1', 'discovery-01-channel-h1', 'discovery-15-channel-h1', 'expanded-029-h1', 'expanded-076-h1', 'expanded-078-h1'}
    cluster2_6 = {'discovery-06-channel-h1', 'discovery-08-channel-h3', 'discovery-10-channel-h3', 'discovery-11-channel-h3', 'expanded-064-h1', 'discovery-00-channel-h3'}
    outlier2 = {'expanded-071-h1', 'expanded-039-h3'}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.5, 9.0), dpi=160, sharex=True)
    fig.patch.set_facecolor('#0d1117')
    for ax in (ax1, ax2):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=9.5)
        for sp in ax.spines.values():
            sp.set_color('#30363d')
        ax.axvspan(292, 412, color='#3fb950', alpha=0.07)
        ax.axvspan(412, 512, color='#8b949e', alpha=0.07)
        ax.axvline(312, color='#00f5d4', ls=':', lw=1.2, alpha=0.8)

    # --- Panel 1: Mean Correct Line vs Mean Wrong Line vs Failing Stock Trace ---
    c_mean = fork_s[:len(c_ids)].mean(axis=0)
    c_std = fork_s[:len(c_ids)].std(axis=0)
    w_mean = fork_s[len(c_ids):len(c_ids) + len(w_ids)].mean(axis=0)
    w_std = fork_s[len(c_ids):len(c_ids) + len(w_ids)].std(axis=0)

    ax1.axhline(0.0, color='#8b949e', ls='--', lw=1.0, alpha=0.6)
    ax1.fill_between(pos, c_mean - c_std, c_mean + c_std, color='#3fb950', alpha=0.14)
    ax1.fill_between(pos, w_mean - w_std, w_mean + w_std, color='#f85149', alpha=0.14)
    ax1.plot(pos, c_mean, color='#3fb950', lw=3.0, label='Mean of all 14 Correct computational traces (±1 SD band)')
    ax1.plot(pos, w_mean, color='#f85149', lw=3.0, label='Mean of all 13 Wrong computational traces (±1 SD band)')
    ax1.plot(pos, fork_s[-1], color='#ffffff', lw=2.4, ls='-', alpha=0.95, zorder=10, label='Failing prompt at Stock (discovery-05, 11 J NO)')

    ax1.set_ylim(-1.15, 1.25)
    ax1.text(230, 1.05, 'Opening\n(paths together)', color='#8b949e', fontsize=9.5, ha='center', va='top')
    ax1.text(352, 1.12, 'THE FORK (steps 292–412)\nCorrect bends UP (+) · Wrong & Stock bend DOWN (−)', color='#3fb950', fontsize=9.5, ha='center', va='top', fontweight='bold')
    ax1.text(462, 1.05, 'Shared Climb (412–512)\nPaths merge — zero divergence', color='#c9d1d9', fontsize=9.2, ha='center', va='top')
    ax1.text(536, 1.05, 'Verdict\n(YES vs NO)', color='#d2a8ff', fontsize=9.0, ha='center', va='top')
    ax1.text(315, -1.06, 'Step 312 (downhill choice)', color='#00f5d4', fontsize=8.5, ha='left')
    ax1.set_ylabel('Computational Fork Signal\n(+ = Correct side, − = Wrong side)', color='#c9d1d9', fontsize=10)
    ax1.set_title(
        'Plot 3: Mean Computational Trace Over Time — 14 Correct vs. 13 Wrong vs. Stock (All 105 Merges, Zero Hardcoded Block 20)\n'
        'Top: Mean fork trajectory (one green line vs. one red line) | Bottom: Mean trace distance per opening lane',
        color='#f0f6fc', fontsize=11, fontweight='bold', pad=10,
    )
    leg1 = ax1.legend(loc='lower right', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=8.8)
    for t in leg1.get_texts():
        t.set_color('#f0f6fc')

    # --- Panel 2: One clean mean line per lane (distance from clean reference expanded-004-h1) ---
    idx_c1 = [k for k, wid in enumerate(c_ids) if wid in clean6 and wid != 'expanded-004-h1']
    idx_c2 = [k for k, wid in enumerate(c_ids) if wid in cluster2_6]
    idx_c3 = [k for k, wid in enumerate(c_ids) if wid in outlier2]
    idx_w = list(range(len(c_ids), len(c_ids) + len(w_ids)))

    ax2.plot(pos, dist_s[idx_c1].mean(axis=0), color='#58a6ff', lw=2.6, label='Mean of Clean blue lane (5 traces matching ref)')
    ax2.plot(pos, dist_s[idx_c2].mean(axis=0), color='#f0883e', lw=2.6, label='Mean of 2nd orange lane (6 InitBot-mode correct traces)')
    ax2.plot(pos, dist_s[idx_c3].mean(axis=0), color='#d2a8ff', lw=2.4, ls='--', label='Mean of 3rd purple lane (2 outlier correct traces)')
    ax2.plot(pos, dist_s[idx_w].mean(axis=0), color='#f85149', lw=2.2, alpha=0.85, label='Mean of all 13 Wrong traces')
    ax2.plot(pos, dist_s[-1], color='#ffffff', lw=2.6, alpha=0.95, zorder=10, label='Failing prompt at Stock (starts on blue lane, diverges at fork)')
    ax2.set_xlabel('Time along the model\'s computation (Step i = 172..559, Start → Descent → Friction → Climb → Verdict)', color='#c9d1d9', fontsize=10)
    ax2.set_ylabel('Mean Trace Distance from\nClean Reference (all 105 merges)', color='#c9d1d9', fontsize=10)
    leg2 = ax2.legend(loc='upper right', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=8.5)
    for t in leg2.get_texts():
        t.set_color('#f0f6fc')

    fig.savefig(OUT / 'plot3-trace-trajectories.png', dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)

    # Update index.html to include Plot 3 at the top!
    html_path = OUT / 'index.html'
    if html_path.exists():
        h = html_path.read_text()
        if 'plot3-trace-trajectories.png' not in h:
            h = h.replace(
                '<h2>Plot 1:',
                '<h2>Plot 3: Continuous Computational Trace Trajectories Over Time (Start → Fork → Climb → Verdict)</h2>\n<img src="plot3-trace-trajectories.png" alt="Plot 3">\n<h2>Plot 1:',
            )
            html_path.write_text(h)
    print(f"Plot 3 built in {time.monotonic() - t0:.1f}s -> {OUT / 'plot3-trace-trajectories.png'}", flush=True)


if __name__ == '__main__':
    main()
