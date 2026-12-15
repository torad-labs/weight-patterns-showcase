"""Build Plots 1 & 2 from the committed `6187e13e` `subspace-signal/2` artifact (zero output-text scoring).

Plot 1 (`plot1-rho-overlap-map.png`):
  Full 2D (generated position 172..560 x 105 residual merges) unmasked `rho_sum(i, m)` overlap map
  showing:
    - Top: row-summed rho mass along the response (bright correctable descent->friction island vs.
      dark rho=0 shared climb valley, with pre-choice row 312 marked only post-hoc).
    - Main: 2D heatmap of unmasked `rho_sum(i, m)` across all 35 layers x 3 merge types (with a
      post-hoc star at Block 20 `(312, 61)` where `rho = 0.7116` emerges automatically).
    - Right: merge-summed rho mass across layers 0..34 (early/mid/late distribution).

Plot 2 (`plot2-witness-trace-overlap.png`):
  Pure computational trace-space overlap of all 27 witnesses (14 correct + 13 wrong, ZERO text read):
    - Left: 27x27 pairwise trace cosine similarity across full generated turns (rows 172..560,
      aligned purely by computation via `complete_overlap.distance_path`), sorted by pure trace PC1.
    - Middle: 2D pure-trace PCA (PC1 vs PC2) of the 14 correct witnesses on early-opening trace
      (rows 172..292, zero text used) — exposing directly in trace space whether the witness cohort
      is a single coherent computational mode or multiple distinct modes!
    - Right: 2D pure-trace PCA (PC1 vs PC2) of all 27 witnesses on the bright capability region
      (rows 292..412) showing clean correct-vs-wrong computational separation.

Also writes a clean `index.html` viewer in the output directory so Marcos can inspect both figures
and exact statistics directly in the browser!
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.overlap.complete_overlap import distance_path, unit_steps

OUT = Path(__file__).resolve().parent
ART = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/artifact'
DECL = ROOT / 'studies/04-round-2-overlap/runs/subspace-signal-target-original/declaration.json'


def recompute_unmasked_rho(art: Path) -> tuple[np.ndarray, dict]:
    meta = json.loads((art / 'metadata.json').read_text())
    g_sq = np.load(art / 'g_sq.npy')
    c_gap = np.load(art / 'c_gap.npy')
    v_pool_g = np.load(art / 'v_pool_g.npy')
    g_hat = np.load(art / 'g_hat.npy')
    valid = np.sum(g_hat * g_hat, axis=-1) > 0.5
    safe_g = np.where(valid, g_sq, 1.0)
    rho = np.where(valid, np.maximum(1.0 - (c_gap + v_pool_g) / safe_g, 0.0), 0.0)
    prompt_len = int(meta.get('prompt_mask_len', 172))
    rho[:prompt_len, :] = 0.0
    return rho, meta


def build_plot1(rho: np.ndarray, meta: dict) -> dict:
    prompt_len = int(meta['prompt_mask_len'])
    R, M = rho.shape
    gen_rho = rho[prompt_len:, :]  # (388, 105)
    pos = np.arange(prompt_len, R)

    row_mass = gen_rho.sum(axis=1)
    merge_mass = gen_rho.sum(axis=0)
    total_mass = float(row_mass.sum())

    # Regional mass fractions (purely by reference position bins)
    def region_pct(a: int, b: int) -> float:
        return 100.0 * float(rho[a:b, :].sum()) / max(total_mass, 1e-12)

    stats = dict(
        prompt_mask_len=prompt_len,
        gen_rows=int(R - prompt_len),
        merges=int(M),
        active_cells=int(np.count_nonzero(gen_rho > 0)),
        active_pct=round(100.0 * float((gen_rho > 0).mean()), 2),
        mean_rho_active=round(float(gen_rho[gen_rho > 0].mean()), 4),
        total_rho_mass=round(total_mass, 1),
        rho_312_61_unmasked=round(float(rho[312, 61]), 4),
        region_opening_172_292_pct=round(region_pct(172, 292), 2),
        region_descent_friction_292_412_pct=round(region_pct(292, 412), 2),
        region_climb_412_512_pct=round(region_pct(412, 512), 2),
        region_verdict_512_560_pct=round(region_pct(512, 560), 2),
    )

    fig = plt.figure(figsize=(14, 8.2), dpi=160)
    fig.patch.set_facecolor('#0d1117')
    gs = gridspec.GridSpec(2, 2, width_ratios=[4.2, 1.1], height_ratios=[1.15, 3.6], wspace=0.06, hspace=0.08)

    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    for ax in (ax_top, ax_main, ax_right):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=9)
        for sp in ax.spines.values():
            sp.set_color('#30363d')

    # Top marginal: rho mass along generated response
    ax_top.fill_between(pos, row_mass, color='#58a6ff', alpha=0.35)
    ax_top.plot(pos, row_mass, color='#58a6ff', lw=1.4)
    ax_top.axvspan(292, 412, color='#3fb950', alpha=0.10)
    ax_top.axvspan(412, 512, color='#f85149', alpha=0.08)
    ax_top.set_ylabel('Sum ρ\n(105 merges)', color='#c9d1d9', fontsize=9)
    ax_top.set_title(
        f"Plot 1: Unmasked Computational Trace Overlap ρ(i, m) — Gemma 4 E2B Physics (6187e13e, Zero Hardcoded Layers)\n"
        f"Active: {stats['active_cells']:,}/{gen_rho.size:,} ({stats['active_pct']}%) | Mean ρ: {stats['mean_rho_active']} | "
        f"Descent→Friction (292–412): {stats['region_descent_friction_292_412_pct']}% | Climb (412–512): {stats['region_climb_412_512_pct']}% (ρ ≈ 0!)",
        color='#f0f6fc', fontsize=10.5, pad=10, fontweight='bold',
    )
    ax_top.text(230, row_mass.max() * 0.80, f"Opening\n{stats['region_opening_172_292_pct']}%", color='#8b949e', fontsize=8.5, ha='center')
    ax_top.text(352, row_mass.max() * 0.86, f"Bright capability island\n{stats['region_descent_friction_292_412_pct']}% of ρ mass", color='#3fb950', fontsize=8.8, ha='center', fontweight='bold')
    ax_top.text(462, row_mass.max() * 0.80, f"Dark shared climb\n{stats['region_climb_412_512_pct']}% (L_sig silent)", color='#ff7b72', fontsize=8.8, ha='center', fontweight='bold')
    ax_top.text(536, row_mass.max() * 0.72, f"Verdict\n{stats['region_verdict_512_560_pct']}%", color='#d2a8ff', fontsize=8.2, ha='center')
    plt.setp(ax_top.get_xticklabels(), visible=False)

    # Main 2D heatmap (merges on Y: 0..104, positions on X: 172..559)
    im = ax_main.imshow(
        gen_rho.T, aspect='auto', origin='lower', cmap='magma',
        extent=[prompt_len, R - 1, 0, M - 1], vmin=0.0, vmax=1.0, interpolation='nearest',
    )
    # Post-hoc reference marker at Block 20 (312, 61)
    ax_main.scatter([312], [61], marker='*', s=140, color='#00f5d4', edgecolor='black', linewidth=0.7, zorder=6,
                    label=f"Post-hoc ref: Block 20 (312, 61), auto ρ = {stats['rho_312_61_unmasked']:.4f}")
    ax_main.axvline(292, color='#3fb950', ls='--', lw=0.8, alpha=0.6)
    ax_main.axvline(412, color='#ff7b72', ls='--', lw=0.8, alpha=0.6)
    ax_main.axvline(512, color='#d2a8ff', ls='--', lw=0.8, alpha=0.5)
    ax_main.set_xlabel('Reference Computational Step i (expanded-004-h1, prompt rows 0..171 masked)', color='#c9d1d9', fontsize=10)
    ax_main.set_ylabel('Residual Merge Index m (Layer = m // 3, 35 layers × 3 merges)', color='#c9d1d9', fontsize=10)
    ax_main.set_yticks(np.arange(0, 105, 15))
    ax_main.set_yticklabels([f'm={m} (L{m//3})' for m in range(0, 105, 15)])
    leg = ax_main.legend(loc='upper right', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=8.5)
    for t in leg.get_texts():
        t.set_color('#f0f6fc')

    # Right marginal: merge-summed rho across all 105 merges
    merges_idx = np.arange(M)
    ax_right.barh(merges_idx, merge_mass, color='#f78166', alpha=0.85, height=1.0)
    ax_right.axhline(61, color='#00f5d4', ls=':', lw=1.0, alpha=0.8)
    ax_right.set_xlabel('Sum ρ\n(all steps)', color='#c9d1d9', fontsize=9)
    plt.setp(ax_right.get_yticklabels(), visible=False)

    cbar = fig.colorbar(im, ax=ax_right, pad=0.08, fraction=0.14)
    cbar.set_label('ρ_sum(i, m)', color='#c9d1d9', fontsize=9)
    cbar.ax.yaxis.set_tick_params(color='#c9d1d9', labelcolor='#c9d1d9', labelsize=8)

    fig.savefig(OUT / 'plot1-rho-overlap-map.png', dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return stats


def build_plot2(meta: dict) -> dict:
    decl = json.loads(DECL.read_text())
    w_doc = json.loads((ROOT / decl['witnesses']['record']).read_text())
    w_by_id = {m['id']: m for m in w_doc['members']}
    c_ids = list(meta['witnesses']['correct_members'])
    w_ids = list(meta['witnesses']['wrong_members'])
    all_ids = c_ids + w_ids
    n_c = len(c_ids)
    n_all = len(all_ids)

    ref_turns = np.load(ROOT / decl['reference_turns']['record'], mmap_mode='r')
    R, M, D = ref_turns.shape
    ref_u = unit_steps(np.asarray(ref_turns, dtype=np.float32))

    # Align all 27 witnesses onto ref purely by computation (DTW on full 105-merge unit_steps!)
    # Sample every 3rd merge (35 merges, 1 per layer across all 35 layers) for fast exact Gram matrices (~120 MB RAM)
    aligned = []
    for wid in all_ids:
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
        # Every 3rd merge (m = 1, 4, 7, ..., 103: all 35 FFN merges — or 0,3,6...; use m%3==1 FFN + m%3==0 attn -> step 3 = 35 merges)
        cat = np.concatenate([
            np.asarray(q[:, 1::3, :], dtype=np.float32),
            np.asarray(d[:, 1::3, :], dtype=np.float32),
        ], axis=0)
        al = np.empty((R, cat.shape[1], D), dtype=np.float32)
        for i in range(R):
            idxs = br[i]
            al[i] = cat[idxs[0]] if len(idxs) == 1 else cat[idxs].mean(axis=0)
        aligned.append(al)

    aligned = np.stack(aligned, axis=0)  # (27, R, 35, D)

    def pca2(arr: np.ndarray):
        X = arr.reshape(arr.shape[0], -1).astype(np.float64)
        Xc = X - X.mean(axis=0, keepdims=True)
        G = Xc @ Xc.T
        evals, evecs = np.linalg.eigh(G)
        tot = float(np.maximum(evals, 0.0).sum())
        coords = np.column_stack([
            evecs[:, -1] * np.sqrt(max(float(evals[-1]), 0.0)),
            evecs[:, -2] * np.sqrt(max(float(evals[-2]), 0.0)),
        ])
        v1 = 100.0 * max(float(evals[-1]), 0.0) / max(tot, 1e-12)
        v2 = 100.0 * max(float(evals[-2]), 0.0) / max(tot, 1e-12)
        return coords, v1, v2

    # 1) 27x27 cosine similarity on bright capability region (rows 292..412)
    X_cap = aligned[:, 292:412, :, :].reshape(n_all, -1).astype(np.float64)
    X_cap_n = X_cap / np.maximum(np.linalg.norm(X_cap, axis=1, keepdims=True), 1e-12)
    S_cap = X_cap_n @ X_cap_n.T

    # 2) PCA on 14 correct witnesses in early opening trace (rows 172..292) — pure computation!
    pc_open, v1_open, v2_open = pca2(aligned[:n_c, 172:292, :, :])
    # 3) PCA on all 27 witnesses in bright capability region (rows 292..412) — pure computation!
    pc_cap, v1_cap, v2_cap = pca2(aligned[:, 292:412, :, :])

    # Post-hoc annotation ONLY for checking whether pure trace clusters match opening regimes
    initbot_set = {'discovery-06-channel-h1', 'discovery-08-channel-h3', 'discovery-10-channel-h3', 'discovery-11-channel-h3', 'expanded-064-h1'}

    # Sort correct by opening PC1, wrong by cap PC1
    ord_c = np.argsort(pc_open[:, 0])
    ord_w = n_c + np.argsort(pc_cap[n_c:, 0])
    perm = np.concatenate([ord_c, ord_w])
    S_ord = S_cap[np.ix_(perm, perm)]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=160)
    fig.patch.set_facecolor('#0d1117')
    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9', labelsize=8)
        for sp in ax.spines.values():
            sp.set_color('#30363d')

    # Panel A: 27x27 pairwise trace cosine similarity (capability region 292..412)
    im = axes[0].imshow(S_ord, cmap='viridis', vmin=float(np.percentile(S_ord, 5)), vmax=1.0, aspect='equal')
    axes[0].axhline(n_c - 0.5, color='#ff7b72', lw=1.6, ls='--')
    axes[0].axvline(n_c - 0.5, color='#ff7b72', lw=1.6, ls='--')
    axes[0].set_title('A. 27×27 Trace Cosine Overlap (rows 292–412)\nCorrect (0..13) vs Wrong (14..26) — Pure Trace', color='#f0f6fc', fontsize=9.5, fontweight='bold')
    axes[0].set_xlabel('Witness index (pure trace order)', color='#c9d1d9', fontsize=8.5)
    axes[0].set_ylabel('Witness index (0..13 Correct | 14..26 Wrong)', color='#c9d1d9', fontsize=8.5)
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cb.ax.yaxis.set_tick_params(color='#c9d1d9', labelcolor='#c9d1d9', labelsize=8)

    # Panel B: 14 correct witnesses — Early-Opening Trace PCA (rows 172..292, ZERO text used for PCA!)
    for idx in range(n_c):
        cid = c_ids[idx]
        is_ib = cid in initbot_set
        is_ref = cid == 'expanded-004-h1'
        col = '#f0883e' if is_ib else ('#00f5d4' if is_ref else '#58a6ff')
        mk = '*' if is_ref else ('D' if is_ib else 'o')
        sz = 150 if is_ref else 65
        axes[1].scatter(pc_open[idx, 0], pc_open[idx, 1], c=col, marker=mk, s=sz, edgecolor='#0d1117', lw=0.7, zorder=5)
        short = cid.replace('discovery-', 'd').replace('expanded-', 'e').replace('-channel-', '-')
        axes[1].annotate(short, (pc_open[idx, 0], pc_open[idx, 1]), xytext=(4, 3), textcoords='offset points', color='#c9d1d9', fontsize=7.2)
    axes[1].scatter([], [], c='#00f5d4', marker='*', s=110, label='Ref expanded-004-h1')
    axes[1].scatter([], [], c='#58a6ff', marker='o', s=55, label='Other 8 correct')
    axes[1].scatter([], [], c='#f0883e', marker='D', s=55, label='Post-hoc: InitBot opening (5)')
    axes[1].set_title(f'B. Correct Witnesses in Opening Trace (172–292)\nPure Trace PCA: PC1={v1_open:.1f}%, PC2={v2_open:.1f}% (ZERO text)', color='#f0f6fc', fontsize=9.5, fontweight='bold')
    axes[1].set_xlabel(f'Opening Trace PC1 ({v1_open:.1f}% var)', color='#c9d1d9', fontsize=8.5)
    axes[1].set_ylabel(f'Opening Trace PC2 ({v2_open:.1f}% var)', color='#c9d1d9', fontsize=8.5)
    leg1 = axes[1].legend(loc='best', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=7.8)
    for t in leg1.get_texts():
        t.set_color('#f0f6fc')

    # Panel C: All 27 witnesses — Capability Region PCA (rows 292..412, ZERO text used!)
    axes[2].scatter(pc_cap[:n_c, 0], pc_cap[:n_c, 1], c='#3fb950', marker='o', s=65, edgecolor='#0d1117', lw=0.7, label=f'Correct ({n_c})')
    axes[2].scatter(pc_cap[n_c:, 0], pc_cap[n_c:, 1], c='#f85149', marker='X', s=70, edgecolor='#0d1117', lw=0.7, label=f'Wrong ({len(w_ids)})')
    ref_i = c_ids.index('expanded-004-h1')
    axes[2].scatter([pc_cap[ref_i, 0]], [pc_cap[ref_i, 1]], c='#00f5d4', marker='*', s=170, edgecolor='black', lw=0.7, zorder=6, label='Ref expanded-004-h1')
    axes[2].set_title(f'C. All 27 Witnesses in Capability Region (292–412)\nPure Trace PCA: PC1={v1_cap:.1f}%, PC2={v2_cap:.1f}% (ZERO text)', color='#f0f6fc', fontsize=9.5, fontweight='bold')
    axes[2].set_xlabel(f'Capability Trace PC1 ({v1_cap:.1f}% var)', color='#c9d1d9', fontsize=8.5)
    axes[2].set_ylabel(f'Capability Trace PC2 ({v2_cap:.1f}% var)', color='#c9d1d9', fontsize=8.5)
    leg2 = axes[2].legend(loc='best', frameon=True, facecolor='#0d1117', edgecolor='#30363d', fontsize=8)
    for t in leg2.get_texts():
        t.set_color('#f0f6fc')

    fig.suptitle('Plot 2: Pure Computational Trace Overlap Across All 27 Physics Witnesses (6187e13e, Zero Output-Text Scoring)', color='#f0f6fc', fontsize=11.5, fontweight='bold', y=1.02)
    fig.savefig(OUT / 'plot2-witness-trace-overlap.png', dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)

    # Check if opening PC1 separates InitBot purely in trace space!
    open_list = [
        dict(id=c_ids[i], pc1=round(float(pc_open[i, 0]), 3), pc2=round(float(pc_open[i, 1]), 3), posthoc_initbot=(c_ids[i] in initbot_set))
        for i in np.argsort(pc_open[:, 0])
    ]
    cap_c_mean = float(pc_cap[:n_c, 0].mean())
    cap_w_mean = float(pc_cap[n_c:, 0].mean())
    # Linear separation accuracy on capability PC1 (unsupervised!)
    mid = 0.5 * (cap_c_mean + cap_w_mean)
    sign = 1.0 if cap_c_mean > cap_w_mean else -1.0
    cap_sep_c = int(np.sum((pc_cap[:n_c, 0] - mid) * sign > 0))
    cap_sep_w = int(np.sum((pc_cap[n_c:, 0] - mid) * sign < 0))
    return dict(
        open_pc1_var_pct=round(v1_open, 2),
        open_pc2_var_pct=round(v2_open, 2),
        cap_pc1_var_pct=round(v1_cap, 2),
        cap_pc2_var_pct=round(v2_cap, 2),
        cap_pc1_unsupervised_sep=f'{cap_sep_c}/{n_c} correct, {cap_sep_w}/{len(w_ids)} wrong',
        opening_pc1_order=open_list,
    )


def main() -> None:
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    rho, meta = recompute_unmasked_rho(ART)
    s1 = build_plot1(rho, meta)
    s2 = build_plot2(meta)
    summary = dict(elapsed_s=round(time.monotonic() - t0, 2), plot1=s1, plot2=s2)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    # Clean static HTML viewer so Marcos can inspect interactively in any browser
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Trace Overlap Visuals — 6187e13e</title>
<style>
body {{ background:#0d1117; color:#c9d1d9; font-family:system-ui,sans-serif; max-width:1400px; margin:24px auto; padding:0 20px; }}
h1,h2 {{ color:#f0f6fc; }}
img {{ width:100%; border:1px solid #30363d; border-radius:8px; margin:12px 0 28px; }}
pre {{ background:#161b22; padding:14px; border-radius:6px; overflow:auto; border:1px solid #30363d; }}
</style></head><body>
<h1>Computational Trace Overlap Visualizations (Milestone <code>6187e13e</code>)</h1>
<h2>Plot 1: Unmasked 2D ρ(i, m) Overlap Map (560 × 105, Zero Hardcoded Block 20)</h2>
<img src="plot1-rho-overlap-map.png" alt="Plot 1">
<h2>Plot 2: Pure Computational Trace Overlap of All 27 Physics Witnesses (Zero Output-Text Scoring)</h2>
<img src="plot2-witness-trace-overlap.png" alt="Plot 2">
<h2>Exact Measured Summary</h2>
<pre>{json.dumps(summary, indent=2)}</pre>
</body></html>"""
    (OUT / 'index.html').write_text(html)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
