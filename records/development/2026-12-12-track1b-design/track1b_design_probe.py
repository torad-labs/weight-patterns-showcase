#!/usr/bin/env python3
"""Track I-B Prospective Design Probe (Faraday Sublayer Dissection + Lean r9a-d 1-Variable Ladder).

Executes two strictly read-only / `memfd`-only empirical checks on `GPU 0` (`0` writes inside
`studies/04-round-2-overlap/` or `code/signal-trace/`) to ground the Track I-B specification in
direct measurement rather than guesswork:

Part 1 — Post-Hoc Sublayer-Star Dissection of Sealed Track I-A (`best.gguf` Pass 2 & `current.gguf` Pass 4):
  - `slice_t1a_p2_early_o_1_19`: `blk.1..19.attn_output.weight` from Track I-A Pass 2 (`ffn_down = 0`, `20a..34a = 0`)
  - `slice_t1a_p2_all_o_1_34`:   `blk.1..34.attn_output.weight` from Track I-A Pass 2 (`ffn_down = 0`)
  - `slice_t1a_p4_all_o_1_34`:   `blk.1..34.attn_output.weight` from Track I-A Pass 4 (`ffn_down = 0`)
  - `slice_t1a_p2_all_f_0_34`:   `blk.0..34.ffn_down.weight` from Track I-A Pass 2 (`attn_output = 0`)

Part 2 — Lean Section (r9) 1-Variable Pre-Flight Training Ladder (`Clean-60-v2` Half 0 + `Prose-8` ONLY):
  - `cand_t1_69core_recentered_floored_ridge`:
      69 `O + down` matrices, pass-re-centered Fisher (`r_c = 0`), ridge grid `(0.05, 0.25, 1.0, 4.0, 16.0, 64.0)`
      (Lean `r9c`: floors `lam >= 0.05` to block `lam = 1e-4` single-fold noise while keeping upper ridges `16, 64`
      needed by `Early O 6a..16a`).
  - `cand_t2_69core_stock_deadzone_fisher` (`PROPOSAL.md` Run I-B + Lean `r9a-b`):
      Exact 1-variable change from `T1` — replaces pass-re-centered `r_c = 0, r_bg = 0` with Stock-Anchored
      Dead-Zone Clean & Prose-8 Fisher (`r_dz_c = r_hull / sqrt(N_c)`, `r_dz_bg = sqrt(V_bg / N_bg)` around
      immutable Pass-0 Stock `(T_0, L_0)`, keeping full unclipped Fisher curvature `J_c^T J_c + beta_bg J_bg^T J_bg`
      in `H_nat` for globally majorized kink-free Gauss-Newton descent per Lean `r9b`).
  - `cand_t3_34attn_stock_deadzone_fisher` (Tracks V-VI Relational Star Scope + Lean `r9d`):
      Exact 1-variable sublayer scope change from `T2` — trains ONLY the 34 cross-position relational
      `blk.1..34.attn_output.weight` matrices (`0f..34f` frozen at Stock, preserving Stock's intact nonlinear
      `FFN20..26` conditioning gate and eliminating pointwise `ffn_down` common-mode ascent `+` drift).
"""
from __future__ import annotations

import fcntl
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import forward_ad

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import (
    final_experiment as baseline,
    harmony_experiment as hexp,
    io_influence_experiment as exp,
    io_influence_path as core,
    layerwise_harmony_path as lhp,
)
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, gelu_exact, rms_norm

STAGE1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
STAGE4_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
STAGE5_DIR = ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
JOINT_DIR = ROOT / "records/development/2026-12-12-joint-deliberation-and-proposal"
OUT_DIR = ROOT / "records/development/2026-12-12-track1b-design"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
T1A_RUN_DIR = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher"

sys.path.insert(0, str(STAGE1B_DIR))
sys.path.insert(0, str(STAGE3_DIR))
sys.path.insert(0, str(STAGE4_DIR))
sys.path.insert(0, str(STAGE5_DIR))
sys.path.insert(0, str(JOINT_DIR))

from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import copy_stock_to_memfd, write_tensors_to_memfd
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from stage5b_uv_chimera_recombination import read_gguf_tensor_f32
from carbon_test5_round3a_counterexamples_and_scope import (
    build_prospective_conditional_30_panel,
    eval_90_prompts_preserving_all_case_ids,
    sha256_file,
)
from carbon_test6_fisher_star_69core import (
    HUTCH_PROBES,
    _capture_stacked_cohort_turns_gains,
    _pack_wrong_tube_on_gpu,
    audit_symbolic_12_pairs_and_cond30_strict,
    compute_core70_bf16_digest,
    evaluate_unseen_half1_consistent_manifold_tube,
    prepare_strict_fold_isolated_half0,
    tensor_name_for_pos,
    verify_memfd_core70_bf16_digest,
)

# Lean (r9c) floored ridge grid keeping upper gentle ridges `16.0, 64.0` for `Early O 6a..16a` while
# blocking `lam in {1e-4, 1e-3, 1e-2}` single-fold null-space amplification (`500x` reduction vs `1e-4`):
FLOORED_RIDGE_GRID = (0.05, 0.25, 1.00, 4.00, 16.00, 64.00)


def extract_gguf_sublayer_deltas(
    gguf_path: Path,
    tensors_meta: dict[str, Any],
    base_f32: dict[str, np.ndarray],
    order: list[tuple[int, int, str]],
    *,
    allow_attn_layers: set[int],
    allow_ffn_layers: set[int],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract exact BF16 weight deltas from a sealed GGUF restricted to `(allow_attn_layers, allow_ffn_layers)`."""
    deltas: dict[str, np.ndarray] = {}
    rel_norms: list[float] = []
    total_changed = 0
    for pos_i, layer_i, kind_i in order:
        if pos_i == 0:
            continue
        if kind_i == "attention" and layer_i not in allow_attn_layers:
            continue
        if kind_i == "feedforward" and layer_i not in allow_ffn_layers:
            continue
        tname = tensor_name_for_pos(layer_i, kind_i)
        w_ed = read_gguf_tensor_f32(gguf_path, tensors_meta[tname])
        w_st = base_f32[tname]
        diff = (w_ed.astype(np.float64) - w_st.astype(np.float64)).astype(np.float32)
        ch = int(np.count_nonzero(diff))
        if ch > 0:
            deltas[tname] = diff
            total_changed += ch
            rn = float(np.linalg.norm(diff.astype(np.float64)) / max(np.linalg.norm(w_st.astype(np.float64)), 1e-12))
            rel_norms.append(rn)
    sha = compute_core70_bf16_digest(tensors_meta, order, base_f32, deltas)
    return deltas, {
        "source_gguf": str(gguf_path.relative_to(ROOT)),
        "matrices_modified": len(deltas),
        "total_bf16_entries_changed": total_changed,
        "median_rel_dw_pct": round(100.0 * float(np.median(rel_norms)) if rel_norms else 0.0, 4),
        "max_rel_dw_pct": round(100.0 * float(np.max(rel_norms)) if rel_norms else 0.0, 4),
        "core70_bf16_sha256": sha,
    }


def compute_prose_bg_deadzone_radii(
    orig_t_bg: list[np.ndarray],
    orig_g_bg: list[np.ndarray],
    bg_members: list[dict[str, Any]],
    bg_f0: list[int],
    bg_f1: list[int],
    bg_all: list[int],
) -> dict[str, dict[int, tuple[float, float]]]:
    """Derive parameter-free Stock dead-zone radii `(r_dz_turn, r_dz_gain)` for Prose-8 from between-document
    variance `V_bg / N_bg` (`round-2-method.json` mean sampling standard error; `0` magic constants).
    """
    offs_bg: list[tuple[int, int]] = []
    cur = 0
    for m in bg_members:
        s = int(m["steps"])
        offs_bg.append((cur, cur + s))
        cur += s

    out: dict[str, dict[int, tuple[float, float]]] = {"f0": {}, "f1": {}, "full": {}}
    for key, sub_idx in (("f0", bg_f0), ("f1", bg_f1), ("full", bg_all)):
        n_b = max(len(sub_idx), 2)
        for pos_k in range(1, 70):
            t_k = orig_t_bg[pos_k]
            g_k = orig_g_bg[pos_k]
            doc_t_means = np.stack([t_k[offs_bg[bi][0] : offs_bg[bi][1]].astype(np.float64).mean(axis=0) for bi in sub_idx], axis=0)
            doc_g_means = np.array([float(g_k[offs_bg[bi][0] : offs_bg[bi][1]].astype(np.float64).mean()) for bi in sub_idx], dtype=np.float64)
            # Between-document variance `V_bg = (1/(N_b - 1)) sum ||mu_b - mu||^2`, dead-zone radius `sqrt(V_bg / N_b)`
            vt = float(np.sum((doc_t_means - doc_t_means.mean(axis=0, keepdims=True)) ** 2)) / float((n_b - 1) * n_b)
            vg = float(np.sum((doc_g_means - doc_g_means.mean()) ** 2)) / float((n_b - 1) * n_b)
            # Wait: single-step row spread around Stock also includes within-document step variation;
            # check `V_bg` vs step variance: `sqrt(vt)` is the exact between-document mean sampling SE!
            out[key][pos_k] = (math.sqrt(max(vt, 1e-12)), math.sqrt(max(vg, 1e-12)))
    return out


def _pack_fisher_on_gpu(
    *,
    member_indices: list[int],
    members_meta: list[dict[str, Any]],
    x_list: list[torch.Tensor],
    h_list: list[torch.Tensor],
    stock_turn_by_mi: list[torch.Tensor] | None,
    stock_gain_by_mi: list[torch.Tensor] | None,
    w_base: torch.Tensor,
    post_norm_w: torch.Tensor,
    norm_eps: float,
    spread_t: float,
    spread_l: float,
    stride: int,
    stock_deadzone_mode: bool,
    r_dz_turn: float,
    r_dz_gain: float,
    dev: torch.device,
) -> dict[str, Any] | None:
    """Pack Clean or Prose-8 Fisher inputs on GPU for either:
      - `stock_deadzone_mode = False`: pass-re-centered `r(w_base) == 0` (`t_ref = t0(w_base)`), OR
      - `stock_deadzone_mode = True`:  Stock-Anchored Dead-Zone (`t_ref = t_stock(W_0)`, radii `r_dz_turn, r_dz_gain`, Lean `r9a-b`).
    """
    if not member_indices:
        return None
    xs, hs, swts, swls, t_refs, l_refs = [], [], [], [], [], []
    n_m = float(len(member_indices))
    for mi in member_indices:
        q_i = int(members_meta[mi]["question"])
        s_i = int(members_meta[mi]["steps"])
        pos = list(range(q_i, q_i + s_i, stride))
        if not pos:
            continue
        idx = torch.tensor(pos, device=dev, dtype=torch.long)
        xs.append(x_list[mi].index_select(0, idx))
        hs.append(h_list[mi].index_select(0, idx))
        om = 1.0 / (n_m * float(len(pos)))
        swts.append(torch.full((len(pos), 1), math.sqrt(om / max(spread_t, 1e-12)), device=dev, dtype=torch.float32))
        swls.append(torch.full((len(pos),), math.sqrt(om / max(spread_l, 1e-12)), device=dev, dtype=torch.float32))
        if stock_deadzone_mode:
            assert stock_turn_by_mi is not None and stock_gain_by_mi is not None
            idx_cpu = torch.tensor(pos, dtype=torch.long)
            t_refs.append(stock_turn_by_mi[mi].index_select(0, idx_cpu).to(dev, dtype=torch.float32))
            l_refs.append(stock_gain_by_mi[mi].index_select(0, idx_cpu).to(dev, dtype=torch.float32))
    if not xs:
        return None
    x_cat = torch.cat(xs, dim=0).detach()
    h_cat = torch.cat(hs, dim=0).detach()
    if stock_deadzone_mode:
        t_ref_cat = torch.cat(t_refs, dim=0).detach()
        l_ref_cat = torch.cat(l_refs, dim=0).detach()
        rdt = float(r_dz_turn)
        rdg = float(r_dz_gain)
    else:
        with torch.no_grad():
            br0 = rms_norm(F.linear(h_cat, w_base), post_norm_w, norm_eps)
            t0, l0 = lhp._merge_io_turn_gain(x_cat, x_cat + br0)
        t_ref_cat = t0.detach()
        l_ref_cat = l0.detach()
        rdt = 0.0
        rdg = 0.0
    return {
        "x": x_cat,
        "h": h_cat,
        "t_ref": t_ref_cat,
        "l_ref": l_ref_cat,
        "swt": torch.cat(swts, dim=0).detach(),
        "swl": torch.cat(swls, dim=0).detach(),
        "deadzone": bool(stock_deadzone_mode),
        "r_dz_turn": rdt,
        "r_dz_gain": rdg,
    }


def solve_single_matrix_lean_r9(
    *,
    w_base: torch.Tensor,
    post_norm_w: torch.Tensor,
    norm_eps: float,
    w_pack_f0: dict[str, torch.Tensor] | None,
    w_pack_f1: dict[str, torch.Tensor] | None,
    w_pack_full: dict[str, torch.Tensor] | None,
    c_pack_f0: dict[str, Any] | None,
    c_pack_f1: dict[str, Any] | None,
    c_pack_full: dict[str, Any] | None,
    bg_pack_f0: dict[str, Any] | None,
    bg_pack_f1: dict[str, Any] | None,
    bg_pack_full: dict[str, Any] | None,
    ridge_grid: tuple[float, ...],
    hutch_seed: int,
    dev: torch.device,
    cg_iters: int = 6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve single matrix via Lean Section (r9) Majorized Gauss-Newton (`r9a-c`):
      - LHS operator keeps FULL unclipped Riemannian Fisher curvature `J_w^T J_w + beta_c J_c^T J_c + beta_bg J_bg^T J_bg + lam * h_avg * I`.
      - RHS gradient is `-(J_w^T r_w + beta_c J_c^T r_c^dz + beta_bg J_bg^T r_bg^dz)` (Moreau chain rule: exact gradient of `1/2 ||r^dz||^2`!).
      - CV & BF16 line search evaluate exact nonlinear `||r_w||^2 + beta_c ||r_c^dz||^2 + beta_bg ||r_bg^dz||^2`.
    """
    if w_pack_full is None or w_pack_full["x"].shape[0] == 0:
        return w_base, {"written": False, "reason": "no_active_wrong_units"}

    shape = w_base.shape
    n_el = float(w_base.numel())

    def _raw_wrong_res(w_ov: torch.Tensor, pack: dict[str, torch.Tensor]) -> torch.Tensor:
        br = rms_norm(F.linear(pack["h"], w_ov), post_norm_w, norm_eps)
        tc, lc = lhp._merge_io_turn_gain(pack["x"], pack["x"] + br)
        et = ((tc - pack["t_target"]) * pack["swt"]).reshape(-1)
        el = ((lc - pack["l_target"]) * pack["swl"]).reshape(-1)
        return torch.cat([et, el], dim=0)

    def _unclipped_fisher_map(w_ov: torch.Tensor, pack: dict[str, Any]) -> torch.Tensor:
        """Unclipped `(tc * swt, lc * swl)` map whose Jacobian `J_c` / `J_bg` supplies the full Riemannian Fisher metric (Lean `r9b`)."""
        br = rms_norm(F.linear(pack["h"], w_ov), post_norm_w, norm_eps)
        tc, lc = lhp._merge_io_turn_gain(pack["x"], pack["x"] + br)
        et = ((tc - pack["t_ref"]) * pack["swt"]).reshape(-1)
        el = ((lc - pack["l_ref"]) * pack["swl"]).reshape(-1)
        return torch.cat([et, el], dim=0)

    def _deadzone_fisher_res(w_ov: torch.Tensor, pack: dict[str, Any]) -> torch.Tensor:
        """Exact Stock-Dead-Zone residual `r^dz(w_ov)` (equals `_unclipped_fisher_map` when `deadzone=False` / `r_dz=0`)."""
        br = rms_norm(F.linear(pack["h"], w_ov), post_norm_w, norm_eps)
        tc, lc = lhp._merge_io_turn_gain(pack["x"], pack["x"] + br)
        dt = tc - pack["t_ref"]
        dl = lc - pack["l_ref"]
        if pack.get("deadzone", False):
            rdt = float(pack["r_dz_turn"])
            rdg = float(pack["r_dz_gain"])
            if rdt > 0.0:
                dn = torch.sqrt((dt * dt).sum(dim=-1, keepdim=True) + 1e-24)
                scale_t = torch.clamp(1.0 - rdt / dn, min=0.0)
                dt = dt * scale_t
            if rdg > 0.0:
                dl = torch.sign(dl) * torch.clamp(torch.abs(dl) - rdg, min=0.0)
        et = (dt * pack["swt"]).reshape(-1)
        el = (dl * pack["swl"]).reshape(-1)
        return torch.cat([et, el], dim=0)

    def _loss_wrong(w_ov: torch.Tensor, pack: dict[str, torch.Tensor] | None) -> float:
        if pack is None or pack["x"].shape[0] == 0:
            return 0.0
        with torch.no_grad():
            r = _raw_wrong_res(w_ov, pack)
            return float((r.double() ** 2).sum().item())

    def _loss_fisher(w_ov: torch.Tensor, pack: dict[str, Any] | None) -> float:
        if pack is None or pack["x"].shape[0] == 0:
            return 0.0
        with torch.no_grad():
            r = _deadzone_fisher_res(w_ov, pack)
            return float((r.double() ** 2).sum().item())

    def _vjp_fn(fn, pack: dict[str, Any], vec: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        w_leaf = w_base.detach().clone().requires_grad_(True)
        r = fn(w_leaf, pack)
        scal = 0.5 * (r * r).sum() if vec is None else (r * vec).sum()
        (gr,) = torch.autograd.grad(scal, (w_leaf,), allow_unused=True)
        g_out = torch.zeros(shape, device=dev, dtype=torch.float32) if gr is None else gr.detach()
        return r.detach(), g_out

    def _jtj_fn(fn, pack: dict[str, Any], p_dir: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), forward_ad.dual_level():
            w_d = forward_ad.make_dual(w_base, p_dir)
            _, q = forward_ad.unpack_dual(fn(w_d, pack))
            if q is None:
                return torch.zeros(shape, device=dev, dtype=torch.float32)
            q_det = q.detach()
        _, jtq = _vjp_fn(fn, pack, vec=q_det)
        return jtq

    def _estimate_traces_and_betas(
        wp: dict[str, torch.Tensor],
        cp: dict[str, Any] | None,
        bgp: dict[str, Any] | None,
        seed_off: int,
    ) -> tuple[float, float, float]:
        gen = torch.Generator(device="cpu").manual_seed(int(hutch_seed + seed_off))

        def _hutch_tr(fn, pk: dict[str, Any] | None) -> float:
            if pk is None or pk["x"].shape[0] == 0:
                return 0.0
            n_r = pk["x"].shape[0] * (1536 + 1)
            acc = 0.0
            for _ in range(HUTCH_PROBES):
                v = torch.where(torch.rand((n_r,), generator=gen, dtype=torch.float32) < 0.5, -1.0, 1.0).to(dev)
                _, u = _vjp_fn(fn, pk, vec=v)
                acc += float((u.double() ** 2).sum().item())
            return acc / float(HUTCH_PROBES)

        tr_w = _hutch_tr(_raw_wrong_res, wp)
        if tr_w <= 1e-24:
            return 1e-10, 0.0, 0.0
        tr_c = _hutch_tr(_unclipped_fisher_map, cp)
        tr_bg = _hutch_tr(_unclipped_fisher_map, bgp)
        beta_c = (tr_w / tr_c) if tr_c > 1e-24 else 0.0
        beta_bg = (tr_w / tr_bg) if tr_bg > 1e-24 else 0.0
        h_avg = max((tr_w + beta_c * tr_c + beta_bg * tr_bg) / n_el, 1e-10)
        return h_avg, beta_c, beta_bg

    def _joint_grad(
        wp: dict[str, torch.Tensor],
        cp: dict[str, Any] | None,
        bgp: dict[str, Any] | None,
        beta_c: float,
        beta_bg: float,
    ) -> tuple[torch.Tensor, float]:
        _, g_tot = _vjp_fn(_raw_wrong_res, wp, vec=None)
        dz_active_energy = 0.0
        if beta_c > 0.0 and cp is not None:
            with torch.no_grad():
                rc_dz = _deadzone_fisher_res(w_base, cp)
                ec_sq = float((rc_dz.double() ** 2).sum().item())
            if ec_sq > 1e-20:
                dz_active_energy += beta_c * ec_sq
                _, gc = _vjp_fn(_unclipped_fisher_map, cp, vec=rc_dz)
                g_tot = g_tot + float(beta_c) * gc
        if beta_bg > 0.0 and bgp is not None:
            with torch.no_grad():
                rbg_dz = _deadzone_fisher_res(w_base, bgp)
                ebg_sq = float((rbg_dz.double() ** 2).sum().item())
            if ebg_sq > 1e-20:
                dz_active_energy += beta_bg * ebg_sq
                _, gbg = _vjp_fn(_unclipped_fisher_map, bgp, vec=rbg_dz)
                g_tot = g_tot + float(beta_bg) * gbg
        return g_tot, dz_active_energy

    def _solve_cg(
        g_joint: torch.Tensor,
        wp: dict[str, torch.Tensor],
        cp: dict[str, Any] | None,
        bgp: dict[str, Any] | None,
        h_avg: float,
        beta_c: float,
        beta_bg: float,
        lam: float,
        iters: int,
    ) -> torch.Tensor:
        reg = max(float(lam) * float(h_avg), 1e-12)
        x = torch.zeros_like(g_joint)
        r = -g_joint.clone()
        p = r.clone()
        rs_old = float((r.double() ** 2).sum().item())
        rs_init = rs_old
        if rs_old <= 1e-24:
            return x
        for _ in range(iters):
            ap = _jtj_fn(_raw_wrong_res, wp, p) + reg * p
            if beta_c > 0.0 and cp is not None:
                ap = ap + beta_c * _jtj_fn(_unclipped_fisher_map, cp, p)
            if beta_bg > 0.0 and bgp is not None:
                ap = ap + beta_bg * _jtj_fn(_unclipped_fisher_map, bgp, p)
            p_ap = float((p.double() * ap.double()).sum().item())
            if not math.isfinite(p_ap) or p_ap <= 1e-24:
                break
            alpha = rs_old / p_ap
            x.add_(p, alpha=alpha)
            r.add_(ap, alpha=-alpha)
            rs_new = float((r.double() ** 2).sum().item())
            if not math.isfinite(rs_new) or rs_new <= max(1e-24, 1e-6 * rs_init):
                break
            p.mul_(rs_new / rs_old).add_(r)
            rs_old = rs_new
        return x

    loss_w0_full = _loss_wrong(w_base, w_pack_full)
    if loss_w0_full <= 1e-11:
        return w_base, {"written": False, "reason": "inside_clean_tube"}

    h_full, bc_full, bbg_full = _estimate_traces_and_betas(w_pack_full, c_pack_full, bg_pack_full, 37)
    g_full, dz_e_full = _joint_grad(w_pack_full, c_pack_full, bg_pack_full, bc_full, bbg_full)
    if float((g_full.double() ** 2).sum().item()) <= 1e-20:
        return w_base, {"written": False, "reason": "zero_gradient"}

    best_lam: float | None = None
    if w_pack_f0 is not None and w_pack_f1 is not None and w_pack_f0["x"].shape[0] > 0 and w_pack_f1["x"].shape[0] > 0:
        h_f0, bc_f0, bbg_f0 = _estimate_traces_and_betas(w_pack_f0, c_pack_f0, bg_pack_f0, 11)
        h_f1, bc_f1, bbg_f1 = _estimate_traces_and_betas(w_pack_f1, c_pack_f1, bg_pack_f1, 23)
        g_f0, _ = _joint_grad(w_pack_f0, c_pack_f0, bg_pack_f0, bc_f0, bbg_f0)
        g_f1, _ = _joint_grad(w_pack_f1, c_pack_f1, bg_pack_f1, bc_f1, bbg_f1)

        # Held-out fold validates using the HELD-OUT fold's own trace ratios (`bc_f1` on `f1`, `bc_f0` on `f0`!)
        base_01 = _loss_wrong(w_base, w_pack_f1) + bc_f1 * _loss_fisher(w_base, c_pack_f1) + bbg_f1 * _loss_fisher(w_base, bg_pack_f1)
        base_10 = _loss_wrong(w_base, w_pack_f0) + bc_f0 * _loss_fisher(w_base, c_pack_f0) + bbg_f0 * _loss_fisher(w_base, bg_pack_f0)
        base_cv = base_01 + base_10
        best_cv = base_cv
        cv_iters = max(3, cg_iters - 2)
        for lam in ridge_grid:
            dw0 = _solve_cg(g_f0, w_pack_f0, c_pack_f0, bg_pack_f0, h_f0, bc_f0, bbg_f0, lam, cv_iters)
            w_cand0 = core.rounded_bf16_exact(w_base + dw0)
            val_01 = _loss_wrong(w_cand0, w_pack_f1) + bc_f1 * _loss_fisher(w_cand0, c_pack_f1) + bbg_f1 * _loss_fisher(w_cand0, bg_pack_f1)

            dw1 = _solve_cg(g_f1, w_pack_f1, c_pack_f1, bg_pack_f1, h_f1, bc_f1, bbg_f1, lam, cv_iters)
            w_cand1 = core.rounded_bf16_exact(w_base + dw1)
            val_10 = _loss_wrong(w_cand1, w_pack_f0) + bc_f0 * _loss_fisher(w_cand1, c_pack_f0) + bbg_f0 * _loss_fisher(w_cand1, bg_pack_f0)

            cv_tot = val_01 + val_10
            if math.isfinite(cv_tot) and cv_tot < best_cv:
                best_cv = cv_tot
                best_lam = float(lam)
    else:
        best_lam = ridge_grid[1]

    if best_lam is None:
        return w_base, {"written": False, "reason": "no_cv_improvement"}

    dW_full = _solve_cg(g_full, w_pack_full, c_pack_full, bg_pack_full, h_full, bc_full, bbg_full, best_lam, cg_iters).detach()
    del g_full

    base_obj_full = (
        loss_w0_full
        + bc_full * _loss_fisher(w_base, c_pack_full)
        + bbg_full * _loss_fisher(w_base, bg_pack_full)
    )
    best_w = w_base
    best_obj = base_obj_full
    chosen_alpha = 0.0
    for alpha in (1.0, 0.5, 0.25, 0.125):
        w_cand = core.rounded_bf16_exact(w_base + alpha * dW_full)
        if torch.equal(w_cand, w_base):
            continue
        obj_cand = (
            _loss_wrong(w_cand, w_pack_full)
            + bc_full * _loss_fisher(w_cand, c_pack_full)
            + bbg_full * _loss_fisher(w_cand, bg_pack_full)
        )
        if math.isfinite(obj_cand) and obj_cand < best_obj:
            best_obj = obj_cand
            best_w = w_cand
            chosen_alpha = alpha
            break
    del dW_full

    written = chosen_alpha > 0.0
    return best_w, {
        "written": written,
        "selected_lam": best_lam,
        "beta_c": round(bc_full, 5),
        "beta_bg": round(bbg_full, 5),
        "dz_restoring_energy": round(dz_e_full, 6),
        "alpha": chosen_alpha,
    }


def _capture_per_sequence_stock_turns_gains(
    model: Gemma4TraceModel,
    seqs: list[list[int]],
) -> tuple[list[list[torch.Tensor]], list[list[torch.Tensor]]]:
    """Capture immutable Stock `W_0` `(turn[pos_k][seq_i], gain[pos_k][seq_i])` across full sequence length `L_i`."""
    turns_by_pos: list[list[torch.Tensor]] = [[] for _ in range(70)]
    gains_by_pos: list[list[torch.Tensor]] = [[] for _ in range(70)]
    with torch.no_grad():
        for toks in seqs:
            L = len(toks)
            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            kc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for l in range(35):
                if l < model.keys_from:
                    kc[l] = model.keys(l, x, L)
                kl, vl = kc[model.keys_of(l)]
                a = x + model.attention(l, x, L, kl, vl)
                b = a + model.feed_forward(l, a)
                ta, ga = lhp._merge_io_turn_gain(x, a)
                tf, gf = lhp._merge_io_turn_gain(a, b)
                turns_by_pos[2 * l].append(ta.float().cpu())
                gains_by_pos[2 * l].append(ga.float().cpu())
                turns_by_pos[2 * l + 1].append(tf.float().cpu())
                gains_by_pos[2 * l + 1].append(gf.float().cpu())
                c_out = b + model.third(l, b, per[:, l])
                x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out
    return turns_by_pos, gains_by_pos


def train_track1b_candidate(
    *,
    arm_name: str,
    stock_deadzone_fisher: bool,
    attn_output_only: bool,
    ridge_grid: tuple[float, ...],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    bg_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    prep: dict[str, Any],
    base_f32: dict[str, np.ndarray],
    lock_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Train one Track I-B 1-variable candidate under canonical `evaluate_wrong_to_correct_trace_stop_signal` (`0` pass cap)."""
    t0 = time.monotonic()
    dev = torch.device("cuda:0")

    active_toks: set[int] = set()
    c60_seqs: list[list[int]] = []
    for m in fit_members:
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        c60_seqs.append(s)
    bg_seqs: list[list[int]] = []
    for m in bg_members:
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        bg_seqs.append(s)

    steps_total = sum(int(m["steps"]) for m in fit_members)
    answer_of = np.concatenate([
        np.repeat(np.arange(len(fit_members)), [int(m["steps"]) for m in fit_members]),
        np.repeat(np.arange(len(fit_members)), [int(m["question"]) for m in fit_members]),
    ])
    bg_answer_of = np.concatenate([
        np.repeat(np.arange(len(bg_members)), [int(m["steps"]) for m in bg_members]),
        np.repeat(np.arange(len(bg_members)), [int(m["question"]) for m in bg_members]),
    ])

    spec_f0 = prep["spec_f0"]
    spec_f1 = prep["spec_f1"]
    spec_full = prep["spec_full"]
    loc_full = spec_full["loc"]
    bg_f0 = prep["bg_f0"]
    bg_f1 = prep["bg_f1"]
    bg_all = prep["bg_all"]

    n_c_f0 = max(len(spec_f0["clean_global_mis"]), 1)
    n_c_f1 = max(len(spec_f1["clean_global_mis"]), 1)
    n_c_full = max(len(spec_full["clean_global_mis"]), 1)

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        stock_snapshot = {k: v.detach().clone() for k, v in model.weights.items()}

        orig_t_h0, orig_g_h0 = _capture_stacked_cohort_turns_gains(model, c60_seqs, fit_members)
        orig_t_bg, orig_g_bg = _capture_stacked_cohort_turns_gains(model, bg_seqs, bg_members)
        bg_dz_radii = compute_prose_bg_deadzone_radii(orig_t_bg, orig_g_bg, bg_members, bg_f0, bg_f1, bg_all)

        if stock_deadzone_fisher:
            stock_seq_t_c60, stock_seq_g_c60 = _capture_per_sequence_stock_turns_gains(model, c60_seqs)
            stock_seq_t_bg, stock_seq_g_bg = _capture_per_sequence_stock_turns_gains(model, bg_seqs)
        else:
            stock_seq_t_c60 = stock_seq_g_c60 = stock_seq_t_bg = stock_seq_g_bg = None

        per_mat_0 = []
        for pos_i in range(70):
            m0 = core.evaluate_localized_half0_objective_matrix(
                orig_t_h0[pos_i], orig_g_h0[pos_i], orig_t_h0[pos_i], orig_g_h0[pos_i],
                steps_total, loc_full,
                bg_orig_turn=orig_t_bg[pos_i], bg_orig_gain=orig_g_bg[pos_i],
                bg_cur_turn=orig_t_bg[pos_i], bg_cur_gain=orig_g_bg[pos_i],
                answer_of=answer_of, bg_answer_of=bg_answer_of,
                exclude_merge=(pos_i == 0),
                objective_mode="localized",
                localized_stay_terms=True,
            )
            per_mat_0.append(m0)
        sum_0 = exp.summarize_localized_trace_blocks(per_mat_0, loc_full)
        init_dist = float(sum_0["mean_distance_to_correct_answer_trace"])
        best_dist = init_dist
        best_obs_dist = init_dist
        best_pass = 0
        consecutive_no_closer = 0
        best_weights_cpu: dict[str, torch.Tensor] | None = None

        pass_history: list[dict[str, Any]] = []
        pass_idx = 0
        peak_vram_gib = 0.0

        while True:
            pass_idx += 1
            t_pass = time.monotonic()
            matrices_written = 0
            pass_changed_values = 0
            dz_restoring_blocks = 0
            lam_hist: dict[float, int] = {}

            with torch.no_grad():
                x_c60 = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in c60_seqs]
                per_c60_cpu = [model.per_layer_input(x0, s).cpu() for x0, s in zip(x_c60, c60_seqs)]
                x_bg = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in bg_seqs]
                per_bg_cpu = [model.per_layer_input(x0, s).cpu() for x0, s in zip(x_bg, bg_seqs)]

            kc_c60: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(c60_seqs))]
            kc_bg: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(bg_seqs))]

            for l in range(35):
                p = f"blk.{l}"
                n_hd = model.head_width(l)
                lgpu = {
                    e.name: model.w(e.name)
                    for e in model.entries
                    if e.name in model.weights and e.name.startswith(f"{p}.")
                }

                # --- SUB-BLOCK `l.a` (`0a` strictly untouched!) ---
                if l == 0:
                    with torch.no_grad():
                        a_c60 = [x + model.attention(0, x, x.shape[0], *model.keys(0, x, x.shape[0], override=lgpu), override=lgpu) for x in x_c60]
                        a_bg = [x + model.attention(0, x, x.shape[0], *model.keys(0, x, x.shape[0], override=lgpu), override=lgpu) for x in x_bg]
                else:
                    pos_a = 2 * l
                    tname_a = f"{p}.attn_output.weight"
                    post_an_w = lgpu[f"{p}.post_attention_norm.weight"]

                    with torch.no_grad():
                        mix_c60: list[torch.Tensor] = []
                        for i, x in enumerate(x_c60):
                            L_i = x.shape[0]
                            if l < model.keys_from:
                                kl, vl = model.keys(l, x, L_i, override=lgpu)
                                if l in (13, 14):
                                    kc_c60[i][l] = (kl, vl)
                            else:
                                kl, vl = kc_c60[i][model.keys_of(l)]
                            cos_r, sin_r = model.rotation(l, L_i)
                            h_an = rms_norm(x, lgpu[f"{p}.attn_norm.weight"], model.norm_eps)
                            qp = F.linear(h_an, lgpu[f"{p}.attn_q.weight"]).view(L_i, model.heads, n_hd)
                            q = apply_rope(rms_norm(qp, lgpu[f"{p}.attn_q_norm.weight"], model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                            sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                            mix_c60.append(torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd))

                        mix_bg: list[torch.Tensor] = []
                        for i, x in enumerate(x_bg):
                            L_i = x.shape[0]
                            if l < model.keys_from:
                                kl, vl = model.keys(l, x, L_i, override=lgpu)
                                if l in (13, 14):
                                    kc_bg[i][l] = (kl, vl)
                            else:
                                kl, vl = kc_bg[i][model.keys_of(l)]
                            cos_r, sin_r = model.rotation(l, L_i)
                            h_an = rms_norm(x, lgpu[f"{p}.attn_norm.weight"], model.norm_eps)
                            qp = F.linear(h_an, lgpu[f"{p}.attn_q.weight"]).view(L_i, model.heads, n_hd)
                            q = apply_rope(rms_norm(qp, lgpu[f"{p}.attn_q_norm.weight"], model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                            sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                            mix_bg.append(torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd))

                        w_base_a = core.rounded_bf16_exact(lgpu[tname_a]).detach()
                        wp_full_a, inside_a = _pack_wrong_tube_on_gpu(spec_full["per_pos"][pos_a], x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, dev)
                        if not inside_a and wp_full_a is not None:
                            wp_f0_a, _ = _pack_wrong_tube_on_gpu(spec_f0["per_pos"][pos_a], x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, dev)
                            wp_f1_a, _ = _pack_wrong_tube_on_gpu(spec_f1["per_pos"][pos_a], x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, dev)
                            st_c_a = stock_seq_t_c60[pos_a] if stock_seq_t_c60 is not None else None
                            sg_c_a = stock_seq_g_c60[pos_a] if stock_seq_g_c60 is not None else None
                            st_b_a = stock_seq_t_bg[pos_a] if stock_seq_t_bg is not None else None
                            sg_b_a = stock_seq_g_bg[pos_a] if stock_seq_g_bg is not None else None

                            cp_f0_a = _pack_fisher_on_gpu(
                                member_indices=spec_f0["clean_global_mis"], members_meta=fit_members, x_list=x_c60, h_list=mix_c60,
                                stock_turn_by_mi=st_c_a, stock_gain_by_mi=sg_c_a, w_base=w_base_a, post_norm_w=post_an_w, norm_eps=model.norm_eps,
                                spread_t=spec_f0["per_pos"][pos_a]["spread_t"], spread_l=spec_f0["per_pos"][pos_a]["spread_l"], stride=8,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=spec_f0["per_pos"][pos_a]["r_hull_turn"] / math.sqrt(n_c_f0),
                                r_dz_gain=spec_f0["per_pos"][pos_a]["r_hull_gain"] / math.sqrt(n_c_f0), dev=dev,
                            )
                            cp_f1_a = _pack_fisher_on_gpu(
                                member_indices=spec_f1["clean_global_mis"], members_meta=fit_members, x_list=x_c60, h_list=mix_c60,
                                stock_turn_by_mi=st_c_a, stock_gain_by_mi=sg_c_a, w_base=w_base_a, post_norm_w=post_an_w, norm_eps=model.norm_eps,
                                spread_t=spec_f1["per_pos"][pos_a]["spread_t"], spread_l=spec_f1["per_pos"][pos_a]["spread_l"], stride=8,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=spec_f1["per_pos"][pos_a]["r_hull_turn"] / math.sqrt(n_c_f1),
                                r_dz_gain=spec_f1["per_pos"][pos_a]["r_hull_gain"] / math.sqrt(n_c_f1), dev=dev,
                            )
                            cp_full_a = _pack_fisher_on_gpu(
                                member_indices=spec_full["clean_global_mis"], members_meta=fit_members, x_list=x_c60, h_list=mix_c60,
                                stock_turn_by_mi=st_c_a, stock_gain_by_mi=sg_c_a, w_base=w_base_a, post_norm_w=post_an_w, norm_eps=model.norm_eps,
                                spread_t=spec_full["per_pos"][pos_a]["spread_t"], spread_l=spec_full["per_pos"][pos_a]["spread_l"], stride=8,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=spec_full["per_pos"][pos_a]["r_hull_turn"] / math.sqrt(n_c_full),
                                r_dz_gain=spec_full["per_pos"][pos_a]["r_hull_gain"] / math.sqrt(n_c_full), dev=dev,
                            )
                            bgp_f0_a = _pack_fisher_on_gpu(
                                member_indices=bg_f0, members_meta=bg_members, x_list=x_bg, h_list=mix_bg,
                                stock_turn_by_mi=st_b_a, stock_gain_by_mi=sg_b_a, w_base=w_base_a, post_norm_w=post_an_w, norm_eps=model.norm_eps,
                                spread_t=spec_f0["per_pos"][pos_a]["spread_t"], spread_l=spec_f0["per_pos"][pos_a]["spread_l"], stride=6,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=bg_dz_radii["f0"][pos_a][0], r_dz_gain=bg_dz_radii["f0"][pos_a][1], dev=dev,
                            )
                            bgp_f1_a = _pack_fisher_on_gpu(
                                member_indices=bg_f1, members_meta=bg_members, x_list=x_bg, h_list=mix_bg,
                                stock_turn_by_mi=st_b_a, stock_gain_by_mi=sg_b_a, w_base=w_base_a, post_norm_w=post_an_w, norm_eps=model.norm_eps,
                                spread_t=spec_f1["per_pos"][pos_a]["spread_t"], spread_l=spec_f1["per_pos"][pos_a]["spread_l"], stride=6,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=bg_dz_radii["f1"][pos_a][0], r_dz_gain=bg_dz_radii["f1"][pos_a][1], dev=dev,
                            )
                            bgp_full_a = _pack_fisher_on_gpu(
                                member_indices=bg_all, members_meta=bg_members, x_list=x_bg, h_list=mix_bg,
                                stock_turn_by_mi=st_b_a, stock_gain_by_mi=sg_b_a, w_base=w_base_a, post_norm_w=post_an_w, norm_eps=model.norm_eps,
                                spread_t=spec_full["per_pos"][pos_a]["spread_t"], spread_l=spec_full["per_pos"][pos_a]["spread_l"], stride=6,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=bg_dz_radii["full"][pos_a][0], r_dz_gain=bg_dz_radii["full"][pos_a][1], dev=dev,
                            )
                        else:
                            wp_f0_a = wp_f1_a = cp_f0_a = cp_f1_a = cp_full_a = bgp_f0_a = bgp_f1_a = bgp_full_a = None

                    if inside_a:
                        w_new_a, info_a = w_base_a, {"written": False}
                    else:
                        w_new_a, info_a = solve_single_matrix_lean_r9(
                            w_base=w_base_a, post_norm_w=post_an_w, norm_eps=model.norm_eps,
                            w_pack_f0=wp_f0_a, w_pack_f1=wp_f1_a, w_pack_full=wp_full_a,
                            c_pack_f0=cp_f0_a, c_pack_f1=cp_f1_a, c_pack_full=cp_full_a,
                            bg_pack_f0=bgp_f0_a, bg_pack_f1=bgp_f1_a, bg_pack_full=bgp_full_a,
                            ridge_grid=ridge_grid, hutch_seed=10000 * pass_idx + 100 * pos_a, dev=dev,
                        )
                    del wp_full_a, wp_f0_a, wp_f1_a, cp_f0_a, cp_f1_a, cp_full_a, bgp_f0_a, bgp_f1_a, bgp_full_a

                    if info_a.get("written"):
                        ch_a = int((w_new_a != w_base_a).sum().item())
                        if ch_a > 0:
                            matrices_written += 1
                            pass_changed_values += ch_a
                            if float(info_a.get("dz_restoring_energy", 0.0)) > 0.0:
                                dz_restoring_blocks += 1
                            sl = float(info_a["selected_lam"])
                            lam_hist[sl] = lam_hist.get(sl, 0) + 1
                            lgpu[tname_a] = w_new_a.detach()
                            model.weights[tname_a].copy_(w_new_a.detach().cpu().to(dtype=model.weights[tname_a].dtype))

                    with torch.no_grad():
                        a_c60 = [x + rms_norm(F.linear(mx, lgpu[tname_a]), post_an_w, model.norm_eps) for x, mx in zip(x_c60, mix_c60)]
                        a_bg = [x + rms_norm(F.linear(mx, lgpu[tname_a]), post_an_w, model.norm_eps) for x, mx in zip(x_bg, mix_bg)]
                    del mix_c60, mix_bg

                # --- SUB-BLOCK `l.f` (`0f..34f`, skipped cleanly when `attn_output_only=True`) ---
                pos_f = 2 * l + 1
                tname_f = f"{p}.ffn_down.weight"
                post_fn_w = lgpu[f"{p}.post_ffw_norm.weight"]

                with torch.no_grad():
                    hid_c60 = [
                        gelu_exact(F.linear(rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps), lgpu[f"{p}.ffn_gate.weight"]))
                        * F.linear(rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps), lgpu[f"{p}.ffn_up.weight"])
                        for a in a_c60
                    ]
                    hid_bg = [
                        gelu_exact(F.linear(rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps), lgpu[f"{p}.ffn_gate.weight"]))
                        * F.linear(rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps), lgpu[f"{p}.ffn_up.weight"])
                        for a in a_bg
                    ]

                if not attn_output_only:
                    with torch.no_grad():
                        w_base_f = core.rounded_bf16_exact(lgpu[tname_f]).detach()
                        wp_full_f, inside_f = _pack_wrong_tube_on_gpu(spec_full["per_pos"][pos_f], a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, dev)
                        if not inside_f and wp_full_f is not None:
                            wp_f0_f, _ = _pack_wrong_tube_on_gpu(spec_f0["per_pos"][pos_f], a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, dev)
                            wp_f1_f, _ = _pack_wrong_tube_on_gpu(spec_f1["per_pos"][pos_f], a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, dev)
                            st_c_f = stock_seq_t_c60[pos_f] if stock_seq_t_c60 is not None else None
                            sg_c_f = stock_seq_g_c60[pos_f] if stock_seq_g_c60 is not None else None
                            st_b_f = stock_seq_t_bg[pos_f] if stock_seq_t_bg is not None else None
                            sg_b_f = stock_seq_g_bg[pos_f] if stock_seq_g_bg is not None else None

                            cp_f0_f = _pack_fisher_on_gpu(
                                member_indices=spec_f0["clean_global_mis"], members_meta=fit_members, x_list=a_c60, h_list=hid_c60,
                                stock_turn_by_mi=st_c_f, stock_gain_by_mi=sg_c_f, w_base=w_base_f, post_norm_w=post_fn_w, norm_eps=model.norm_eps,
                                spread_t=spec_f0["per_pos"][pos_f]["spread_t"], spread_l=spec_f0["per_pos"][pos_f]["spread_l"], stride=8,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=spec_f0["per_pos"][pos_f]["r_hull_turn"] / math.sqrt(n_c_f0),
                                r_dz_gain=spec_f0["per_pos"][pos_f]["r_hull_gain"] / math.sqrt(n_c_f0), dev=dev,
                            )
                            cp_f1_f = _pack_fisher_on_gpu(
                                member_indices=spec_f1["clean_global_mis"], members_meta=fit_members, x_list=a_c60, h_list=hid_c60,
                                stock_turn_by_mi=st_c_f, stock_gain_by_mi=sg_c_f, w_base=w_base_f, post_norm_w=post_fn_w, norm_eps=model.norm_eps,
                                spread_t=spec_f1["per_pos"][pos_f]["spread_t"], spread_l=spec_f1["per_pos"][pos_f]["spread_l"], stride=8,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=spec_f1["per_pos"][pos_f]["r_hull_turn"] / math.sqrt(n_c_f1),
                                r_dz_gain=spec_f1["per_pos"][pos_f]["r_hull_gain"] / math.sqrt(n_c_f1), dev=dev,
                            )
                            cp_full_f = _pack_fisher_on_gpu(
                                member_indices=spec_full["clean_global_mis"], members_meta=fit_members, x_list=a_c60, h_list=hid_c60,
                                stock_turn_by_mi=st_c_f, stock_gain_by_mi=sg_c_f, w_base=w_base_f, post_norm_w=post_fn_w, norm_eps=model.norm_eps,
                                spread_t=spec_full["per_pos"][pos_f]["spread_t"], spread_l=spec_full["per_pos"][pos_f]["spread_l"], stride=8,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=spec_full["per_pos"][pos_f]["r_hull_turn"] / math.sqrt(n_c_full),
                                r_dz_gain=spec_full["per_pos"][pos_f]["r_hull_gain"] / math.sqrt(n_c_full), dev=dev,
                            )
                            bgp_f0_f = _pack_fisher_on_gpu(
                                member_indices=bg_f0, members_meta=bg_members, x_list=a_bg, h_list=hid_bg,
                                stock_turn_by_mi=st_b_f, stock_gain_by_mi=sg_b_f, w_base=w_base_f, post_norm_w=post_fn_w, norm_eps=model.norm_eps,
                                spread_t=spec_f0["per_pos"][pos_f]["spread_t"], spread_l=spec_f0["per_pos"][pos_f]["spread_l"], stride=6,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=bg_dz_radii["f0"][pos_f][0], r_dz_gain=bg_dz_radii["f0"][pos_f][1], dev=dev,
                            )
                            bgp_f1_f = _pack_fisher_on_gpu(
                                member_indices=bg_f1, members_meta=bg_members, x_list=a_bg, h_list=hid_bg,
                                stock_turn_by_mi=st_b_f, stock_gain_by_mi=sg_b_f, w_base=w_base_f, post_norm_w=post_fn_w, norm_eps=model.norm_eps,
                                spread_t=spec_f1["per_pos"][pos_f]["spread_t"], spread_l=spec_f1["per_pos"][pos_f]["spread_l"], stride=6,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=bg_dz_radii["f1"][pos_f][0], r_dz_gain=bg_dz_radii["f1"][pos_f][1], dev=dev,
                            )
                            bgp_full_f = _pack_fisher_on_gpu(
                                member_indices=bg_all, members_meta=bg_members, x_list=a_bg, h_list=hid_bg,
                                stock_turn_by_mi=st_b_f, stock_gain_by_mi=sg_b_f, w_base=w_base_f, post_norm_w=post_fn_w, norm_eps=model.norm_eps,
                                spread_t=spec_full["per_pos"][pos_f]["spread_t"], spread_l=spec_full["per_pos"][pos_f]["spread_l"], stride=6,
                                stock_deadzone_mode=stock_deadzone_fisher,
                                r_dz_turn=bg_dz_radii["full"][pos_f][0], r_dz_gain=bg_dz_radii["full"][pos_f][1], dev=dev,
                            )
                        else:
                            wp_f0_f = wp_f1_f = cp_f0_f = cp_f1_f = cp_full_f = bgp_f0_f = bgp_f1_f = bgp_full_f = None

                    if inside_f:
                        w_new_f, info_f = w_base_f, {"written": False}
                    else:
                        w_new_f, info_f = solve_single_matrix_lean_r9(
                            w_base=w_base_f, post_norm_w=post_fn_w, norm_eps=model.norm_eps,
                            w_pack_f0=wp_f0_f, w_pack_f1=wp_f1_f, w_pack_full=wp_full_f,
                            c_pack_f0=cp_f0_f, c_pack_f1=cp_f1_f, c_pack_full=cp_full_f,
                            bg_pack_f0=bgp_f0_f, bg_pack_f1=bgp_f1_f, bg_pack_full=bgp_full_f,
                            ridge_grid=ridge_grid, hutch_seed=10000 * pass_idx + 100 * pos_f, dev=dev,
                        )
                    del wp_full_f, wp_f0_f, wp_f1_f, cp_f0_f, cp_f1_f, cp_full_f, bgp_f0_f, bgp_f1_f, bgp_full_f

                    if info_f.get("written"):
                        ch_f = int((w_new_f != w_base_f).sum().item())
                        if ch_f > 0:
                            matrices_written += 1
                            pass_changed_values += ch_f
                            if float(info_f.get("dz_restoring_energy", 0.0)) > 0.0:
                                dz_restoring_blocks += 1
                            sl = float(info_f["selected_lam"])
                            lam_hist[sl] = lam_hist.get(sl, 0) + 1
                            lgpu[tname_f] = w_new_f.detach()
                            model.weights[tname_f].copy_(w_new_f.detach().cpu().to(dtype=model.weights[tname_f].dtype))

                cur_vram = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
                if cur_vram > peak_vram_gib:
                    peak_vram_gib = cur_vram

                with torch.no_grad():
                    x_c60 = [
                        (a + rms_norm(F.linear(hid, lgpu[tname_f]), post_fn_w, model.norm_eps)
                         + model.third(l, a + rms_norm(F.linear(hid, lgpu[tname_f]), post_fn_w, model.norm_eps), per_c60_cpu[i][:, l].to(dev), override=lgpu))
                        * (lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else 1.0)
                        for i, (a, hid) in enumerate(zip(a_c60, hid_c60))
                    ]
                    x_bg = [
                        (a + rms_norm(F.linear(hid, lgpu[tname_f]), post_fn_w, model.norm_eps)
                         + model.third(l, a + rms_norm(F.linear(hid, lgpu[tname_f]), post_fn_w, model.norm_eps), per_bg_cpu[i][:, l].to(dev), override=lgpu))
                        * (lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else 1.0)
                        for i, (a, hid) in enumerate(zip(a_bg, hid_bg))
                    ]
                    del a_c60, a_bg, hid_c60, hid_bg, lgpu

            del x_c60, x_bg, per_c60_cpu, per_bg_cpu, kc_c60, kc_bg
            torch.cuda.empty_cache()

            cur_t_h0, cur_g_h0 = _capture_stacked_cohort_turns_gains(model, c60_seqs, fit_members)
            cur_t_bg, cur_g_bg = _capture_stacked_cohort_turns_gains(model, bg_seqs, bg_members)
            per_mat_p = []
            for pos_i in range(70):
                mp = core.evaluate_localized_half0_objective_matrix(
                    orig_t_h0[pos_i], orig_g_h0[pos_i], cur_t_h0[pos_i], cur_g_h0[pos_i],
                    steps_total, loc_full,
                    bg_orig_turn=orig_t_bg[pos_i], bg_orig_gain=orig_g_bg[pos_i],
                    bg_cur_turn=cur_t_bg[pos_i], bg_cur_gain=cur_g_bg[pos_i],
                    answer_of=answer_of, bg_answer_of=bg_answer_of,
                    exclude_merge=(pos_i == 0),
                    objective_mode="localized",
                    localized_stay_terms=True,
                )
                per_mat_p.append(mp)
            del cur_t_h0, cur_g_h0, cur_t_bg, cur_g_bg

            step_sum = exp.summarize_localized_trace_blocks(per_mat_p, loc_full)
            assert step_sum["control_0a_max_abs_turn"] == 0.0 and step_sum["control_0a_max_abs_gain"] == 0.0

            stop_sig = exp.evaluate_wrong_to_correct_trace_stop_signal(
                step_trace_summary=step_sum,
                initial_distance_to_correct_answer_trace=init_dist,
                best_distance_to_correct_answer_trace=best_dist,
                best_observed_distance=best_obs_dist,
                consecutive_steps_without_getting_closer=consecutive_no_closer,
                matrices_written=matrices_written,
                total_changed_values=pass_changed_values,
                weights_changed=(pass_changed_values > 0),
            )
            best_obs_dist = float(stop_sig["best_observed_distance"])
            consecutive_no_closer = int(stop_sig["consecutive_steps_without_getting_closer"])
            cur_dist = float(step_sum["mean_distance_to_correct_answer_trace"])
            if stop_sig["eligible_progress"]:
                best_dist = cur_dist
                best_pass = pass_idx
                best_weights_cpu = {k: v.detach().clone() for k, v in model.weights.items()}

            dt_pass = time.monotonic() - t_pass
            cap_n = 34 if attn_output_only else 69
            print(
                f"  [{arm_name:38s}] Pass {pass_idx} ({dt_pass:5.1f}s) | wr={matrices_written:2d}/{cap_n} "
                f"(dz_pull={dz_restoring_blocks:2d}) | dist_C={cur_dist:.4f} ({100*stop_sig['true_distance_closed_fraction']:+.2f}%) | "
                f"right={step_sum['median_right_step_rms']:.4f} bg={step_sum['median_bg_step_rms']:.4f} | lams={dict(sorted(lam_hist.items()))}",
                flush=True,
            )
            pass_history.append({
                "pass": pass_idx,
                "elapsed_s": round(dt_pass, 2),
                "matrices_written": matrices_written,
                "dz_restoring_blocks": dz_restoring_blocks,
                "lam_hist": {str(k): v for k, v in sorted(lam_hist.items())},
                "pass_changed_values": pass_changed_values,
                "distance_to_correct_answer_trace": round(cur_dist, 6),
                "true_distance_closed_pct": round(100.0 * float(stop_sig["true_distance_closed_fraction"]), 2),
                "median_active_sq_err_closed_pct": round(float(step_sum["median_active_sq_err_closed_pct"]), 2),
                "median_right_step_rms": round(float(step_sum["median_right_step_rms"]), 5),
                "median_intact_wrong_step_rms": round(float(step_sum["median_intact_wrong_step_rms"]), 5),
                "median_prompt_step_rms": round(float(step_sum["median_prompt_step_rms"]), 5),
                "median_bg_step_rms": round(float(step_sum["median_bg_step_rms"]), 5),
                "stop_signal": stop_sig,
            })
            if bool(stop_sig["should_stop"]):
                final_stop_reason = str(stop_sig["stop_reason"])
                break

        selected_weights = best_weights_cpu if best_weights_cpu is not None else model.weights
        trained_deltas: dict[str, np.ndarray] = {}
        total_changed = 0
        rel_norms: list[float] = []
        with torch.no_grad():
            for name, w_sel in selected_weights.items():
                w0 = stock_snapshot[name]
                diff = w_sel.float() - w0.float()
                ch = int((diff != 0).sum().item())
                if ch > 0:
                    if attn_output_only:
                        assert name.endswith(".attn_output.weight"), f"Scope leak on 34-O: {name}"
                    else:
                        assert name.endswith(".attn_output.weight") or name.endswith(".ffn_down.weight"), f"Scope leak: {name}"
                    assert not name.startswith("blk.0.attn_"), f"Control C1 violation: {name}"
                    total_changed += ch
                    rn = float(torch.linalg.norm(diff.double()).item() / max(torch.linalg.norm(w0.double()).item(), 1e-12))
                    rel_norms.append(rn)
                    trained_deltas[name] = diff.numpy().astype(np.float32)

        core70_sha = compute_core70_bf16_digest(tensors_meta, order, base_f32, trained_deltas)
        del model, stock_snapshot, best_weights_cpu, orig_t_h0, orig_g_h0, orig_t_bg, orig_g_bg
        del stock_seq_t_c60, stock_seq_g_c60, stock_seq_t_bg, stock_seq_g_bg
        gc.collect()
        torch.cuda.empty_cache()

    return trained_deltas, {
        "arm_name": arm_name,
        "stock_deadzone_fisher": stock_deadzone_fisher,
        "attn_output_only": attn_output_only,
        "ridge_grid": list(ridge_grid),
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "passes_executed": pass_idx,
        "selected_best_pass": best_pass,
        "stop_reason": final_stop_reason,
        "initial_distance_to_correct_trace": round(init_dist, 6),
        "selected_distance_to_correct_trace": round(best_dist, 6),
        "selected_true_distance_closed_pct": round(100.0 * (1.0 - best_dist / max(init_dist, 1e-12)), 2),
        "matrices_modified": len(trained_deltas),
        "total_bf16_entries_changed": total_changed,
        "median_rel_dw_pct": round(100.0 * float(np.median(rel_norms)) if rel_norms else 0.0, 4),
        "max_rel_dw_pct": round(100.0 * float(np.max(rel_norms)) if rel_norms else 0.0, 4),
        "core70_bf16_sha256": core70_sha,
        "passes": pass_history,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "track1b_design_probe_results.json"
    t_start = time.monotonic()

    clean_dir = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2"
    base_mp = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass"
    manifest = json.loads((clean_dir / "clean-60-v2-half0-baseline-sha256.json").read_text())
    bdir = base_mp / "baseline"
    assert sha256_file(bdir / "index.json") == manifest["index_sha256"]

    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
    decl_mp = json.loads((base_mp / "declaration.json").read_text())
    members_c60, index_c60 = exp.load_cohort(decl_mp)
    fit_members, unseen_members = exp.split_halves(members_c60)
    bg_members = json.loads((clean_dir / "background-anchor-8.json").read_text())
    order = list(exp.matrices(index_c60["layers"]))
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")

    print("1. Reading 70 core BF16 matrices from ORIGINAL_MODEL & dissecting sealed Track I-A...", flush=True)
    base_f32: dict[str, np.ndarray] = {}
    for _, layer_i, kind_i in order:
        tn = tensor_name_for_pos(layer_i, kind_i)
        base_f32[tn] = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tn])
    stock_core70_sha = compute_core70_bf16_digest(tensors_meta, order, base_f32, {})

    best_gguf = T1A_RUN_DIR / "working/best.gguf"
    curr_gguf = T1A_RUN_DIR / "working/current.gguf"
    d_s1, m_s1 = extract_gguf_sublayer_deltas(best_gguf, tensors_meta, base_f32, order, allow_attn_layers=set(range(1, 20)), allow_ffn_layers=set())
    d_s2, m_s2 = extract_gguf_sublayer_deltas(best_gguf, tensors_meta, base_f32, order, allow_attn_layers=set(range(1, 35)), allow_ffn_layers=set())
    d_s3, m_s3 = extract_gguf_sublayer_deltas(curr_gguf, tensors_meta, base_f32, order, allow_attn_layers=set(range(1, 35)), allow_ffn_layers=set())
    d_s4, m_s4 = extract_gguf_sublayer_deltas(best_gguf, tensors_meta, base_f32, order, allow_attn_layers=set(), allow_ffn_layers=set(range(0, 35)))

    for s_id, ms in (("slice_t1a_p2_early_o_1_19", m_s1), ("slice_t1a_p2_all_o_1_34", m_s2), ("slice_t1a_p4_all_o_1_34", m_s3), ("slice_t1a_p2_all_f_0_34", m_s4)):
        print(f"  [{s_id:30s}] mat={ms['matrices_modified']:2d} changed={ms['total_bf16_entries_changed']:9d} med_dw={ms['median_rel_dw_pct']:.4f}% max_dw={ms['max_rel_dw_pct']:.4f}%", flush=True)

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        prep = prepare_strict_fold_isolated_half0(fit_members, bg_members, order, bdir, torch.device("cuda:0"))

    print("\n=== 2. Lean Section (r9) 1-Variable Pre-Flight Training Ladder (`Clean-60-v2` Half 0 + `Prose-8`) ===", flush=True)
    d_t1, m_t1 = train_track1b_candidate(
        arm_name="cand_t1_69core_recentered_floored_ridge",
        stock_deadzone_fisher=False, attn_output_only=False, ridge_grid=FLOORED_RIDGE_GRID,
        tensors_meta=tensors_meta, architecture=architecture,
        fit_members=fit_members, bg_members=bg_members, order=order, prep=prep, base_f32=base_f32, lock_path=lock_path,
    )
    d_t2, m_t2 = train_track1b_candidate(
        arm_name="cand_t2_69core_stock_deadzone_fisher",
        stock_deadzone_fisher=True, attn_output_only=False, ridge_grid=FLOORED_RIDGE_GRID,
        tensors_meta=tensors_meta, architecture=architecture,
        fit_members=fit_members, bg_members=bg_members, order=order, prep=prep, base_f32=base_f32, lock_path=lock_path,
    )
    d_t3, m_t3 = train_track1b_candidate(
        arm_name="cand_t3_34attn_stock_deadzone_fisher",
        stock_deadzone_fisher=True, attn_output_only=True, ridge_grid=FLOORED_RIDGE_GRID,
        tensors_meta=tensors_meta, architecture=architecture,
        fit_members=fit_members, bg_members=bg_members, order=order, prep=prep, base_f32=base_f32, lock_path=lock_path,
    )

    arms_all = {
        "slice_t1a_p2_early_o_1_19": d_s1,
        "slice_t1a_p2_all_o_1_34": d_s2,
        "slice_t1a_p4_all_o_1_34": d_s3,
        "slice_t1a_p2_all_f_0_34": d_s4,
        "cand_t1_69core_recentered_floored_ridge": d_t1,
        "cand_t2_69core_stock_deadzone_fisher": d_t2,
        "cand_t3_34attn_stock_deadzone_fisher": d_t3,
    }
    expected_shas = {
        "slice_t1a_p2_early_o_1_19": m_s1["core70_bf16_sha256"],
        "slice_t1a_p2_all_o_1_34": m_s2["core70_bf16_sha256"],
        "slice_t1a_p4_all_o_1_34": m_s3["core70_bf16_sha256"],
        "slice_t1a_p2_all_f_0_34": m_s4["core70_bf16_sha256"],
        "cand_t1_69core_recentered_floored_ridge": m_t1["core70_bf16_sha256"],
        "cand_t2_69core_stock_deadzone_fisher": m_t2["core70_bf16_sha256"],
        "cand_t3_34attn_stock_deadzone_fisher": m_t3["core70_bf16_sha256"],
    }

    print("\n=== 3. Unseen `Clean-60-v2` Half-1 Identical-Token Trace Eval (`0a == 0.0`, Half-0 Clean Tube!) ===", flush=True)
    unseen_h1 = evaluate_unseen_half1_consistent_manifold_tube(
        arms_all, tensors_meta, architecture, fit_members, unseen_members, order, prep, lock_path
    )

    print("\n=== 4. Live `memfd` GPU Generation Suite (Core 36 Prompts on Slices; Full 90 Prompts on Trained Candidates!) ===", flush=True)
    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")]
    cond_30_cases = build_prospective_conditional_30_panel()

    s48_stock = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    stock_sym_task_ids = {str(r["id"]) for r in s48_stock if int(r["half"]) == 1 and bool(r["scores"]["task_exact"])}
    stock_sym_op_ids = {str(r["id"]) for r in s48_stock if int(r["half"]) == 1 and bool(r["scores"]["op_ok"])}
    s4b = json.loads((STAGE4_DIR / "stage4b_zone_isolation_results.json").read_text())
    stock_p2_ids = {str(p["id"]) for p in s4b["stock"]["physics_p2_1792"]["problems"] if bool(p["exact"])}
    s4c = json.loads((STAGE4_DIR / "stage4c_part2_nonceiling_results.json").read_text())
    stock_arith_ids = {str(c["id"]) for c in s4c["stock"]["per_case"] if c["domain"] == "nonframe_3digit_alternating_arith" and bool(c["exact"])}

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    app = baseline.controller(baseline.MEASURED)
    mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
    mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
    assert verify_memfd_core70_bf16_digest(mem_fd, tensors_meta, order) == stock_core70_sha

    live_arms_out: dict[str, Any] = {}
    touched: set[str] = set()
    try:
        for arm_id, d_map in arms_all.items():
            is_slice = arm_id.startswith("slice_")
            with lock_path.open("a+") as lock_fd:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                t_a = time.monotonic()
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                memfd_sha = verify_memfd_core70_bf16_digest(mem_fd, tensors_meta, order)
                assert memfd_sha == expected_shas[arm_id], f"memfd SHA mismatch on {arm_id}"
                res_gen = eval_90_prompts_preserving_all_case_ids(
                    [] if is_slice else sym_h1_cases,
                    p2_panel,
                    dna_arith_cases,
                    [] if is_slice else cond_30_cases,
                    stock_sym_task_ids, stock_sym_op_ids, stock_p2_ids, stock_arith_ids,
                    mem_arg, (mem_fd,), env, f"t1b-{arm_id}", only_cond_30=False,
                )
                dt = time.monotonic() - t_a

            p2_a = res_gen["physics_p2_dollar_safe_audit"]
            p2_1792 = res_gen["physics_p2_1792"]
            dna_s = res_gen["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]
            ari_s = res_gen["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]
            if is_slice:
                print(
                    f"  [{arm_id:38s}] ({dt:5.1f}s, SHA-ok) | "
                    f"P2={p2_a['dollar_safe_exact_of_16']:2d}/16 (k={p2_a['kept_of_8']} n={p2_a['new_of_8']} l={p2_a['lost_of_8']}, "
                    f"sub={p2_1792['sub_err']} climb_add={p2_1792['climb_add']} req_err={p2_1792['req_err']}) | "
                    f"DNA={dna_s['exact']}/10 | Arith3D={ari_s['exact']}/10",
                    flush=True,
                )
                live_arms_out[arm_id] = {
                    "elapsed_s": round(dt, 2),
                    "verified_memfd_core70_bf16_sha256": memfd_sha,
                    "write_info": w_info,
                    **res_gen,
                }
            else:
                strict_audit = audit_symbolic_12_pairs_and_cond30_strict(res_gen)
                sym_s = res_gen["symbolic_unseen_half1"]
                p12 = strict_audit["symbolic_12_pairs"]
                c30_st = strict_audit["cond30_strict_audit"]
                print(
                    f"  [{arm_id:38s}] ({dt:5.1f}s, SHA-ok) | "
                    f"P2={p2_a['dollar_safe_exact_of_16']:2d}/16 (k={p2_a['kept_of_8']} n={p2_a['new_of_8']} l={p2_a['lost_of_8']}, "
                    f"sub={p2_1792['sub_err']} climb_add={p2_1792['climb_add']} req_err={p2_1792['req_err']}) | "
                    f"DNA={dna_s['exact']}/10 | Arith3D={ari_s['exact']}/10 | "
                    f"SymH1={sym_s['task_exact']}/24 (pairs={p12['both_tasks_right_of_12']}/12) | "
                    f"Cond30={c30_st['full_exact_answers_of_30']}/30 ({c30_st['whole_families_exact_of_6']}/6 fam)",
                    flush=True,
                )
                live_arms_out[arm_id] = {
                    "elapsed_s": round(dt, 2),
                    "verified_memfd_core70_bf16_sha256": memfd_sha,
                    "write_info": w_info,
                    "round3b_strict_partner_and_family_audit": strict_audit,
                    **res_gen,
                }
    finally:
        os.close(mem_fd)

    doc_out = {
        "experiment": "track1b_design_probe",
        "purpose": "Faraday sublayer-star live GPU dissection of sealed Track I-A + Lean Section (r9) 1-variable Track I-B pre-flight ladder",
        "stock_core70_bf16_sha256": stock_core70_sha,
        "lean_spec": "spec/lean/EquivariantRelayAndExecution.lean (Section r9: deadzone_sq_majorized, r9a, r9b, r9c, r9d; 20 verified 0-sorry theorems)",
        "sealed_track1a_slices": {
            "slice_t1a_p2_early_o_1_19": m_s1,
            "slice_t1a_p2_all_o_1_34": m_s2,
            "slice_t1a_p4_all_o_1_34": m_s3,
            "slice_t1a_p2_all_f_0_34": m_s4,
        },
        "trained_candidates": {
            "cand_t1_69core_recentered_floored_ridge": m_t1,
            "cand_t2_69core_stock_deadzone_fisher": m_t2,
            "cand_t3_34attn_stock_deadzone_fisher": m_t3,
        },
        "unseen_clean60_half1_identical_token_traces": unseen_h1,
        "live_generation_arms": live_arms_out,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
    }
    out_path.write_text(json.dumps(doc_out, indent=2) + "\n")
    print(f"\nCompleted Track I-B Design Probe -> {out_path} in {doc_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
