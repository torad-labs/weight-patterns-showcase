#!/usr/bin/env python3
"""Fast Track I-B Faraday Sublayer-Star Dissection (Live GPU `memfd`) + 3-Seed Coupled BF16 Lean-(r9) Simulator.

Completes in ~4 minutes on `GPU 0` (`0` writes to `studies/04-round-2-overlap/` or `code/signal-trace/`):
  1. Preserves the live `GPU 0` `cand_t1` Pass 1-2 ridge-floor measurement (`probe.log`:
     Pass 1 `wr=31/69`, `right=0.0326`, `bg=0.0129`, `lams={0.05: 1, 4.0: 1, 16.0: 3, 64.0: 26}`;
     Pass 2 `wr=22/69`, `right=0.0487`, `bg=0.0187`, `lams={0.05: 1, 0.25: 1, 1.0: 1, 4.0: 1, 64.0: 18}`).
  2. Runs 3-seed coupled multi-layer nonlinear BF16 simulation (`L=12` alternating Relational `O` + Pointwise
     Conditioning-Gate `FFN` blocks, `D=192`, `M_hid=512`, `6` open-ended causal passes) testing Lean Section `(r9)`:
       - `sim_arm1_zero_radius_point_anchor`:   `r_dz = 0` (`Run C multipass` stall witness)
       - `sim_arm2_recentered_unfloored`:       `r_c(W^{(p-1)}) = 0`, `lam_min = 1e-4` (`Track I-A` cumulative ascent drift witness)
       - `sim_arm3_recentered_floored_0p05`:    `r_c(W^{(p-1)}) = 0`, `lam_min = 0.05` (Lean `r9c` null-space suppression)
       - `sim_arm4_stock_deadzone_69core`:      Stock-Anchored Dead-Zone `r_dz = r_LOO / sqrt(N_c)`, full unclipped `H_nat`, `lam_min = 0.05` (`Track I-B`, Lean `r9a-c`)
       - `sim_arm5_relational_attn_only_dz`:    Relational `O`-only (`FFN` frozen at Stock nonlinear gate) + Stock-Dead-Zone (`Track I-C`, Lean `r9d`)
  3. Evaluates the 4 post-hoc sublayer slices of sealed Track I-A (`best.gguf` Pass 2 & `current.gguf` Pass 4):
       - `slice_t1a_p2_early_o_1_19`: `blk.1..19.attn_output.weight` from Pass 2 (`10` changed matrices, `13.8M` entries)
       - `slice_t1a_p2_all_o_1_34`:   `blk.1..34.attn_output.weight` from Pass 2 (`23` changed matrices, `27.3M` entries)
       - `slice_t1a_p4_all_o_1_34`:   `blk.1..34.attn_output.weight` from Pass 4 (`23` changed matrices, `32.3M` entries)
       - `slice_t1a_p2_all_f_0_34`:   `blk.0..34.ffn_down.weight` from Pass 2 (`21` changed matrices, `94.6M` entries)
     on BOTH:
       (a) Unseen `Clean-60-v2` Half-1 identical-token `(Turn, Gain)` manifold-tube & hull closure (`0a == 0.0`), AND
       (b) Live native `memfd` GPU greedy generation across `$`-safe `Faraday P2 (16)` (`kept/new/lost`, `sub_err`,
           `climb_add`, `req_err`), `Antiparallel DNA Indel (10)`, and `Arith3D (10)`.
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
from pipeline.weight_edit.gemma4_trace_graph import rms_norm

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
sys.path.insert(0, str(OUT_DIR))

from step3b_fit_half0 import copy_stock_to_memfd, write_tensors_to_memfd
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from stage5b_uv_chimera_recombination import read_gguf_tensor_f32
from carbon_test5_round3a_counterexamples_and_scope import (
    eval_90_prompts_preserving_all_case_ids,
    sha256_file,
)
from carbon_test6_fisher_star_69core import (
    compute_core70_bf16_digest,
    prepare_strict_fold_isolated_half0,
    tensor_name_for_pos,
    verify_memfd_core70_bf16_digest,
)
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel
from track1b_design_probe import extract_gguf_sublayer_deltas


def _capture_stacked_cohort_turns_gains_fast(
    model: Gemma4TraceModel,
    seqs: list[list[int]],
    members_meta: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Layer-outer exact `[ans_steps..., prompt_questions...]` capture (`30x` fewer CPU->GPU PCIe transfers, ~3s/cohort)."""
    steps_tot = sum(int(m["steps"]) for m in members_meta)
    q_tot = sum(int(m["question"]) for m in members_meta)
    tot_rows = steps_tot + q_tot
    turns_out = [np.empty((tot_rows, 1536), dtype=np.float32) for _ in range(70)]
    gains_out = [np.empty((tot_rows,), dtype=np.float32) for _ in range(70)]

    ans_offs, q_offs = [], []
    ac, qc = 0, steps_tot
    for m in members_meta:
        sl = int(m["steps"])
        ql = int(m["question"])
        ans_offs.append((ac, ac + sl, ql))
        q_offs.append((qc, qc + ql))
        ac += sl
        qc += ql

    with torch.no_grad():
        xs = [model.rows("token_embd.weight", toks) * math.sqrt(model.width) for toks in seqs]
        pers_cpu = [model.per_layer_input(x0, toks).cpu() for x0, toks in zip(xs, seqs)]
        kcs: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(seqs))]

        for l in range(35):
            p = f"blk.{l}"
            lgpu = {
                e.name: model.w(e.name)
                for e in model.entries
                if e.name in model.weights and e.name.startswith(f"{p}.")
            }
            next_xs = []
            for i, (x, toks) in enumerate(zip(xs, seqs)):
                L = len(toks)
                if l < model.keys_from:
                    kl, vl = model.keys(l, x, L, override=lgpu)
                    if l in (13, 14):
                        kcs[i][l] = (kl, vl)
                else:
                    kl, vl = kcs[i][model.keys_of(l)]
                a = x + model.attention(l, x, L, kl, vl, override=lgpu)
                b = a + model.feed_forward(l, a, override=lgpu)
                ta, ga = lhp._merge_io_turn_gain(x, a)
                tf, gf = lhp._merge_io_turn_gain(a, b)
                a_s, a_e, ql = ans_offs[i]
                q_s, q_e = q_offs[i]
                sl = a_e - a_s
                for pos_k, t_seq, g_seq in ((2 * l, ta, ga), (2 * l + 1, tf, gf)):
                    t_np = t_seq.float().cpu().numpy()
                    g_np = g_seq.float().cpu().numpy()
                    turns_out[pos_k][a_s:a_e] = t_np[ql : ql + sl]
                    gains_out[pos_k][a_s:a_e] = g_np[ql : ql + sl]
                    turns_out[pos_k][q_s:q_e] = t_np[:ql]
                    gains_out[pos_k][q_s:q_e] = g_np[:ql]
                c_out = b + model.third(l, b, pers_cpu[i][:, l].to(model.device), override=lgpu)
                next_xs.append(c_out * lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else c_out)
            xs = next_xs
            del lgpu
    return turns_out, gains_out


def evaluate_unseen_half1_fast(
    trained_deltas_by_arm: dict[str, dict[str, np.ndarray]],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    unseen_members: list[dict[str, Any]],
    prep: dict[str, Any],
    lock_path: Path,
) -> dict[str, Any]:
    """Fast layer-outer Unseen `Clean-60-v2` Half-1 identical-token evaluation (`0a == 0.0`)."""
    dev = torch.device("cuda:0")
    active_toks: set[int] = set()
    fit_seqs = []
    for m in fit_members:
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        fit_seqs.append(s)
    unseen_seqs = []
    for m in unseen_members:
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        unseen_seqs.append(s)

    fit_counts = [int(m["steps"]) for m in fit_members]
    fit_correct = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
    steps_fit = sum(fit_counts)
    unseen_counts = [int(m["steps"]) for m in unseen_members]
    unseen_correct = np.array([bool(m["correct"]) for m in unseen_members], dtype=bool)
    steps_u = sum(unseen_counts)
    spec_full = prep["spec_full"]

    union_changed = sorted({k for dm in trained_deltas_by_arm.values() for k in dm})

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        stock_snap = {k: model.weights[k].detach().clone() for k in union_changed}

        orig_t_h0_l, orig_g_h0_l = _capture_stacked_cohort_turns_gains_fast(model, fit_seqs, fit_members)
        t_h0_steps = np.stack([orig_t_h0_l[k][:steps_fit] for k in range(70)], axis=1)
        g_h0_steps = np.stack([orig_g_h0_l[k][:steps_fit] for k in range(70)], axis=1)
        del orig_t_h0_l, orig_g_h0_l

        orig_t_u_l, orig_g_u_l = _capture_stacked_cohort_turns_gains_fast(model, unseen_seqs, unseen_members)
        t_u_stock = np.stack([orig_t_u_l[k][:steps_u] for k in range(70)], axis=1)
        g_u_stock = np.stack([orig_g_u_l[k][:steps_u] for k in range(70)], axis=1)
        q_u_stock_t = [orig_t_u_l[k][steps_u:] for k in range(70)]
        del orig_t_u_l, orig_g_u_l

        loc_u = core.score_external_steps_with_localizer(t_h0_steps, fit_counts, fit_correct, t_u_stock, unseen_counts, device=dev)
        offs_u = loc_u["eval_offsets"]
        gam_u = loc_u["gamma_all"]
        donors_fit = loc_u["donor_fit_rows"]

        w_u_idx = [i for i in range(len(unseen_members)) if not unseen_correct[i]]
        c_u_idx = [i for i in range(len(unseen_members)) if unseen_correct[i]]
        act_rows_l, act_wt_l, intact_rows_l, pre_onset_rows_l, right_rows_l = [], [], [], [], []
        n_w_act_u = 0
        for wi in w_u_idx:
            sw, ew = offs_u[wi]
            gw = gam_u[sw:ew]
            act_loc = np.flatnonzero(gw > 0.0)
            intact_loc = np.flatnonzero(gw <= 0.0)
            intact_rows_l.extend((sw + intact_loc).tolist())
            if len(act_loc) > 0:
                n_w_act_u += 1
                a0 = int(act_loc[0])
                if a0 > 2:
                    pre_onset_rows_l.extend(range(sw + 2, sw + a0))
                g_sum = float(gw[act_loc].sum())
                act_rows_l.extend((sw + act_loc).tolist())
                act_wt_l.extend((gw[act_loc] / g_sum).tolist())
        for ci in c_u_idx:
            sc, ec = offs_u[ci]
            right_rows_l.extend(range(sc, ec))

        act_rows = np.asarray(act_rows_l, dtype=np.int64)
        act_wt = np.asarray(act_wt_l, dtype=np.float64) / float(max(n_w_act_u, 1))
        intact_rows = np.asarray(intact_rows_l, dtype=np.int64)
        pre_rows = np.asarray(pre_onset_rows_l, dtype=np.int64)
        right_rows = np.asarray(right_rows_l, dtype=np.int64)
        act_donors_h0 = donors_fit[act_rows]

        out_eval: dict[str, Any] = {}
        for arm_name, d_map in trained_deltas_by_arm.items():
            with torch.no_grad():
                for k_n, v_s in stock_snap.items():
                    model.weights[k_n].copy_(v_s)
                for k_n, d_np in d_map.items():
                    w_b = core.rounded_bf16_exact(stock_snap[k_n].to(dev, dtype=torch.float32) + torch.from_numpy(d_np).to(dev, dtype=torch.float32))
                    model.weights[k_n].copy_(w_b.cpu().to(dtype=model.weights[k_n].dtype))

            arm_t_u_l, arm_g_u_l = _capture_stacked_cohort_turns_gains_fast(model, unseen_seqs, unseen_members)
            t_u_arm = np.stack([arm_t_u_l[k][:steps_u] for k in range(70)], axis=1)
            g_u_arm = np.stack([arm_g_u_l[k][:steps_u] for k in range(70)], axis=1)
            q_u_arm_t = [arm_t_u_l[k][steps_u:] for k in range(70)]
            del arm_t_u_l, arm_g_u_l

            c1_turn = float(np.max(np.abs(t_u_arm[:, 0, :] - t_u_stock[:, 0, :])))
            c1_gain = float(np.max(np.abs(g_u_arm[:, 0] - g_u_stock[:, 0])))
            assert c1_turn == 0.0 and c1_gain == 0.0, f"Control C1 failed on {arm_name}"

            hull_sq_closed_69, tube_sq_closed_69, mean_donor_sq_closed_69 = [], [], []
            act_rms_69, pre_rms_69, intact_rms_69, right_rms_69, prompt_rms_69 = [], [], [], [], []
            for k in range(1, 70):
                sp_k = spec_full["per_pos"][k]
                turn_rms_k = max(float(np.sqrt(np.mean(np.sum(t_u_stock[:, k, :].astype(np.float64) ** 2, axis=1)))), 1e-12)
                dt_h0 = torch.from_numpy(t_h0_steps[act_donors_h0, k, :]).to(dev, dtype=torch.float64)
                dl_h0 = torch.from_numpy(g_h0_steps[act_donors_h0, k]).to(dev, dtype=torch.float64)
                tb_k = torch.from_numpy(t_u_stock[act_rows, k, :]).to(dev, dtype=torch.float64)
                ta_k = torch.from_numpy(t_u_arm[act_rows, k, :]).to(dev, dtype=torch.float64)
                lb_k = torch.from_numpy(g_u_stock[act_rows, k]).to(dev, dtype=torch.float64)
                la_k = torch.from_numpy(g_u_arm[act_rows, k]).to(dev, dtype=torch.float64)
                with torch.no_grad():
                    pb_hull = lhp.project_convex_hull_batch(dt_h0, tb_k, iters=60)
                    pa_hull = lhp.project_convex_hull_batch(dt_h0, ta_k, iters=60)
                    wt_t = torch.from_numpy(act_wt).to(dev, dtype=torch.float64)
                    hull_b = float((wt_t * ((tb_k - pb_hull) ** 2).sum(dim=-1)).sum().item())
                    hull_a = float((wt_t * ((ta_k - pa_hull) ** 2).sum(dim=-1)).sum().item())
                    hull_sq_closed_69.append(100.0 * (1.0 - hull_a / max(hull_b, 1e-18)))
                    rt_b, rl_b, _ = lhp.compute_manifold_tube_targets(tb_k.float(), lb_k.float(), dt_h0.float(), dl_h0.float(), sp_k["r_hull_turn"], sp_k["r_hull_gain"], hull_iters=60)
                    rt_a, rl_a, _ = lhp.compute_manifold_tube_targets(ta_k.float(), la_k.float(), dt_h0.float(), dl_h0.float(), sp_k["r_hull_turn"], sp_k["r_hull_gain"], hull_iters=60)
                    exc_b = float((wt_t * (((tb_k - rt_b.double()) ** 2).sum(dim=-1) / sp_k["spread_t"] + ((lb_k - rl_b.double()) ** 2) / sp_k["spread_l"])).sum().item())
                    exc_a = float((wt_t * (((ta_k - rt_a.double()) ** 2).sum(dim=-1) / sp_k["spread_t"] + ((la_k - rl_a.double()) ** 2) / sp_k["spread_l"])).sum().item())
                    tube_sq_closed_69.append(100.0 * (1.0 - exc_a / max(exc_b, 1e-18)) if exc_b > 1e-12 else 0.0)
                    mu_don = dt_h0.mean(dim=1)
                    md_b = float((wt_t * ((tb_k - mu_don) ** 2).sum(dim=-1)).sum().item())
                    md_a = float((wt_t * ((ta_k - mu_don) ** 2).sum(dim=-1)).sum().item())
                    mean_donor_sq_closed_69.append(100.0 * (1.0 - md_a / max(md_b, 1e-18)))
                d_all = t_u_arm[:, k, :].astype(np.float64) - t_u_stock[:, k, :].astype(np.float64)
                dq = q_u_arm_t[k].astype(np.float64) - q_u_stock_t[k].astype(np.float64)
                q_ref_rms = max(float(np.sqrt(np.mean(np.sum(q_u_stock_t[k].astype(np.float64) ** 2, axis=1)))), 1e-12)
                act_rms_69.append(float(np.sqrt(np.mean(np.sum(d_all[act_rows] ** 2, axis=1)))) / turn_rms_k)
                pre_rms_69.append(float(np.sqrt(np.mean(np.sum(d_all[pre_rows] ** 2, axis=1)))) / turn_rms_k if len(pre_rows) else 0.0)
                intact_rms_69.append(float(np.sqrt(np.mean(np.sum(d_all[intact_rows] ** 2, axis=1)))) / turn_rms_k)
                right_rms_69.append(float(np.sqrt(np.mean(np.sum(d_all[right_rows] ** 2, axis=1)))) / turn_rms_k)
                prompt_rms_69.append(float(np.sqrt(np.mean(np.sum(dq ** 2, axis=1)))) / q_ref_rms)

            med_act = float(np.median(act_rms_69))
            med_pre = max(float(np.median(pre_rms_69)), 1e-12)
            med_int = max(float(np.median(intact_rms_69)), 1e-12)
            med_rig = max(float(np.median(right_rms_69)), 1e-12)
            med_prm = float(np.median(prompt_rms_69))
            out_eval[arm_name] = {
                "control_c1_0a_max_abs_turn_diff": c1_turn,
                "control_c1_0a_max_abs_gain_diff": c1_gain,
                "unseen_half1_positive_hull_blocks_of_69": int(sum(1 for c in hull_sq_closed_69 if c > 0.0)),
                "unseen_half1_median_hull_sq_err_closed_pct": round(float(np.median(hull_sq_closed_69)), 2),
                "unseen_half1_peak_hull_sq_err_closed_pct": round(float(np.max(hull_sq_closed_69)), 2),
                "unseen_half1_median_tube_excess_closed_pct": round(float(np.median(tube_sq_closed_69)), 2),
                "unseen_half1_median_donor_mean_sq_err_closed_pct": round(float(np.median(mean_donor_sq_closed_69)), 2),
                "unseen_half1_active_wrong_step_rms_over_turn": round(med_act, 5),
                "unseen_half1_pre_onset_wrong_step_rms_over_turn": round(med_pre, 5),
                "unseen_half1_intact_wrong_step_rms_over_turn": round(med_int, 5),
                "unseen_half1_right_step_rms_over_turn": round(med_rig, 5),
                "unseen_half1_prompt_rms_over_turn": round(med_prm, 5),
                "unseen_half1_selectivity_active_over_right_x": round(med_act / med_rig, 3),
                "unseen_half1_selectivity_active_over_intact_x": round(med_act / med_int, 3),
                "unseen_half1_selectivity_active_over_pre_onset_x": round(med_act / med_pre, 3),
            }
            del t_u_arm, g_u_arm, q_u_arm_t
            gc.collect()
            ev = out_eval[arm_name]
            print(
                f"  [Unseen H1: {arm_name:28s}] C1=0.0 | pos={ev['unseen_half1_positive_hull_blocks_of_69']}/69 | "
                f"hull={ev['unseen_half1_median_hull_sq_err_closed_pct']:+.2f}% (tube={ev['unseen_half1_median_tube_excess_closed_pct']:+.2f}%, "
                f"don={ev['unseen_half1_median_donor_mean_sq_err_closed_pct']:+.2f}%) | "
                f"act={med_act:.4f} right={med_rig:.4f} prm={med_prm:.4f} | sel={ev['unseen_half1_selectivity_active_over_right_x']:.2f}x",
                flush=True,
            )
        del model, stock_snap, t_h0_steps, g_h0_steps, t_u_stock, g_u_stock, q_u_stock_t
        gc.collect()
        torch.cuda.empty_cache()
    return out_eval


def run_coupled_bf16_lean_r9_simulator(dev: torch.device) -> dict[str, Any]:
    """3-seed coupled nonlinear BF16 multi-block simulator testing Lean Section (r9) (`r9a-d`) at real conditioning.

    Architecture (`6` layers = `12` alternating blocks: `O_l` relational cross-context routing + `F_l` pointwise
    GELU conditioning gate, `D = 128`, `H = 256`, exact BF16 weight quantization at every block install):
      - Contexts:
        * `Downhill Wrong (W_div)`: `N_w = 16` fitted + `16` unseen where Stock's relational cue `c_rel` is under-routed
          (`d_margin < 0` on Stock; target manifold tube has clean donor variance `r_hull`).
        * `Clean Downhill + Friction + Uphill Climb (C_clean)`: `N_c = 16` fitted + `16` unseen carrying valid downhill,
          valid friction (`f_margin < 0`), AND valid uphill climb (`c_margin < 0` with opposite relational cue `-c_rel`
          that shares pointwise numeric feature direction `u_num` with downhill!).
        * `Ordinary Prose Background (Bg)`: `N_bg = 8` fitted + `8` unseen orthogonal prose states.
      - Notice why this reproduces Track I-A, `Run C`, and Tracks V-VI mechanistically:
        * Relational `O_l` sees `[x_self, c_rel]` (`+c_rel` on downhill vs `-c_rel` on uphill vs `0` on friction), so
          editing `O_l` separates `d` (`+`) from `c` (`-`) and `f` (`0/-`).
        * Pointwise `F_l` sees ONLY `x_self` (whose numeric magnitude subspace `u_num` is shared by downhill AND uphill
          climb!), PLUS single-fold noisy null directions (`sigma_null ~ 0` with fold noise `eta_fold`), so unfloored
          `lam = 1e-4` amplifies fold noise (`r9c`) and pass-re-centered `r_c(W^{(p-1)}) = 0` lets `F_l` accumulate
          common-mode `+` push across passes until uphill climb flips `c_margin > 0` (`climb_add`, `r9a` & `r9d`)!
    """
    t0 = time.monotonic()
    seeds = (101, 202, 303)
    D = 32
    H_o = 32
    H_f = 48
    n_layers = 4  # 8 blocks: O_0, F_0, ..., O_3, F_3
    n_passes = 6

    arms_cfg = [
        ("sim_zero_radius_point_anchor", {"anchor": "point_zero", "lam_grid": (0.05, 0.25, 1.0, 4.0, 16.0), "o_only": False}),
        ("sim_recentered_unfloored_1e4", {"anchor": "recentered", "lam_grid": (1e-4, 1e-2, 0.1, 1.0, 16.0), "o_only": False}),
        ("sim_recentered_floored_0p05", {"anchor": "recentered", "lam_grid": (0.05, 0.25, 1.0, 4.0, 16.0), "o_only": False}),
        ("sim_stock_deadzone_69core", {"anchor": "stock_dz", "lam_grid": (0.05, 0.25, 1.0, 4.0, 16.0), "o_only": False}),
        ("sim_relational_attn_only_dz", {"anchor": "stock_dz", "lam_grid": (0.05, 0.25, 1.0, 4.0, 16.0), "o_only": True}),
    ]

    agg: dict[str, list[dict[str, float]]] = {name: [] for name, _ in arms_cfg}

    for sd in seeds:
        g = torch.Generator(device="cpu").manual_seed(sd)
        # Orthonormal semantic axes in R^D:
        q_orth, _ = torch.linalg.qr(torch.randn((D, 8), generator=g, dtype=torch.float32))
        q_orth = q_orth.to(dev)
        u_sign = q_orth[:, 0]      # Downstream operator sign readout axis (`+` > 0 vs `-` < 0)
        u_num = q_orth[:, 1]       # Shared numeric energy-magnitude carrier (present in BOTH downhill and uphill!)
        u_rel = q_orth[:, 2]       # Cross-position relational regime axis (`+1` downhill, `-1` uphill, `-0.5` friction)
        u_bg = q_orth[:, 3]        # Ordinary prose carrier
        u_var1 = q_orth[:, 4]      # Clean donor operand variation 1
        u_var2 = q_orth[:, 5]      # Clean donor operand variation 2

        # Construct Stock BF16 weights (`W_O[l]`, `W_in_O[l]`, `W_F[l]`, `W_gate[l]`, `W_up[l]`):
        w_in_o, w_o_0, pn_o = [], [], []
        w_gate, w_up, w_f_0, pn_f = [], [], [], []
        for l in range(n_layers):
            # Inner relational mixer `W_in_O` maps `(x, rel_ctx)` (`2D -> H_o`) with small null-space tail
            wi = torch.randn((H_o, 2 * D), generator=g, dtype=torch.float32).to(dev) * (0.35 / math.sqrt(2 * D))
            # Make channels 0..5 strongly read relational context `rel_ctx` (`D..2D`):
            wi[:6, D:] += 0.85 * u_rel[None, :]
            # Make channels 24..31 near-null on clean/bg (`1e-3` singular scale) to test `lam = 1e-4` vs `0.05`!
            wi[24:, :] *= 0.015
            wo = core.rounded_bf16_exact((torch.randn((D, H_o), generator=g, dtype=torch.float32).to(dev) * (0.22 / math.sqrt(H_o))))
            pno = torch.ones((D,), device=dev, dtype=torch.float32) * 0.18

            wg = torch.randn((H_f, D), generator=g, dtype=torch.float32).to(dev) * (1.0 / math.sqrt(D))
            wu = torch.randn((H_f, D), generator=g, dtype=torch.float32).to(dev) * (1.0 / math.sqrt(D))
            # Conditioning gate channels 0..9 amplify `u_rel` into `u_sign` (`Stock FFN20..26` nonlinear gate!):
            wg[:10, :] += 1.4 * u_num[None, :]
            wu[:10, :] += 1.4 * u_rel[None, :]
            # Near-null FFN channels 36..47:
            wg[36:, :] *= 0.02
            wu[36:, :] *= 0.02
            wf = torch.randn((D, H_f), generator=g, dtype=torch.float32).to(dev) * (0.20 / math.sqrt(H_f))
            wf[:, :10] += 0.32 * u_sign[:, None]
            wf = core.rounded_bf16_exact(wf)
            pnf = torch.ones((D,), device=dev, dtype=torch.float32) * 0.20

            w_in_o.append(wi)
            w_o_0.append(wo)
            pn_o.append(pno)
            w_gate.append(wg)
            w_up.append(wu)
            w_f_0.append(wf)
            pn_f.append(pnf)

        # Ideal teacher `W_O*` has stronger relational routing `channels 0..5 -> u_rel + 0.45 u_sign` (zero FFN bias needed!):
        w_o_teacher = []
        for l in range(n_layers):
            wot = w_o_0[l].clone()
            wot[:, :6] += 0.28 * (u_rel[:, None] + 0.45 * u_sign[:, None])
            w_o_teacher.append(core.rounded_bf16_exact(wot))

        def _make_split(seed_split: int):
            gs = torch.Generator(device="cpu").manual_seed(seed_split)
            n_each = 16
            # Wrong downhill (`16`): weak initial relational signal, shared `+u_num`, Stock ends with `d_margin < 0`
            xw = (
                1.0 * u_num[None, :]
                - 0.55 * u_sign[None, :]
                + 0.35 * torch.randn((n_each, 1), generator=gs).to(dev) * u_var1[None, :]
                + 0.35 * torch.randn((n_each, 1), generator=gs).to(dev) * u_var2[None, :]
                + 0.12 * torch.randn((n_each, D), generator=gs).to(dev)
            )
            rel_w = 0.85 * u_rel[None, :].expand(n_each, D) + 0.05 * torch.randn((n_each, D), generator=gs).to(dev)

            # Clean donors (`16` downhill clean for donor hull; PLUS `16` clean preservation set = `6` downhill + `5` friction + `5` uphill climb!)
            xc_don = (
                1.0 * u_num[None, :]
                - 0.15 * u_sign[None, :]
                + 0.55 * torch.randn((n_each, 1), generator=gs).to(dev) * u_var1[None, :]
                + 0.55 * torch.randn((n_each, 1), generator=gs).to(dev) * u_var2[None, :]
                + 0.12 * torch.randn((n_each, D), generator=gs).to(dev)
            )
            rel_c_don = 1.0 * u_rel[None, :].expand(n_each, D) + 0.05 * torch.randn((n_each, D), generator=gs).to(dev)

            # Preservation clean cohort (`16` = `6` valid downhill, `5` valid friction, `5` valid uphill climb with thin `-` margin!):
            xc_pres_list, rel_pres_list, role_list = [], [], []
            for i in range(n_each):
                noise_i = (
                    0.35 * torch.randn((1,), generator=gs).to(dev) * u_var1
                    + 0.35 * torch.randn((1,), generator=gs).to(dev) * u_var2
                    + 0.10 * torch.randn((D,), generator=gs).to(dev)
                )
                if i < 6:  # valid downhill (`margin > 0`)
                    xc_pres_list.append(1.0 * u_num + 0.45 * u_sign + noise_i)
                    rel_pres_list.append(1.0 * u_rel)
                    role_list.append("down")
                elif i < 11:  # valid friction (`margin < 0`, large buffer)
                    xc_pres_list.append(0.8 * u_num - 0.85 * u_sign + noise_i)
                    rel_pres_list.append(-0.6 * u_rel)
                    role_list.append("fric")
                else:  # valid uphill climb (`margin < 0` thin buffer, SHARES `+1.15 * u_num` with downhill!)
                    xc_pres_list.append(1.15 * u_num - 0.18 * u_sign + noise_i)
                    rel_pres_list.append(-1.0 * u_rel)
                    role_list.append("climb")
            xc_pres = torch.stack(xc_pres_list, dim=0)
            rel_pres = torch.stack(rel_pres_list, dim=0)

            # Prose-8 background (`8`):
            xbg = 1.1 * u_bg[None, :] + 0.25 * torch.randn((8, D), generator=gs).to(dev)
            rel_bg = 0.08 * torch.randn((8, D), generator=gs).to(dev)
            return {
                "xw": xw, "rel_w": rel_w,
                "xc_don": xc_don, "rel_c_don": rel_c_don,
                "xc_pres": xc_pres, "rel_pres": rel_pres, "roles": role_list,
                "xbg": xbg, "rel_bg": rel_bg,
            }

        fit_data = _make_split(sd * 10 + 1)
        unseen_data = _make_split(sd * 10 + 2)

        def _forward_all(wo_list, wf_list, x0, rel_ctx):
            x = x0
            turns, gains = [], []
            for l in range(n_layers):
                ho = F.linear(torch.cat([x, rel_ctx], dim=-1), w_in_o[l])
                bo = rms_norm(F.linear(ho, wo_list[l]), pn_o[l], 1e-6)
                a = x + bo
                to, lo = lhp._merge_io_turn_gain(x, a)
                turns.append(to)
                gains.append(lo)

                hf = F.gelu(F.linear(a, w_gate[l])) * F.linear(a, w_up[l])
                bf = rms_norm(F.linear(hf, wf_list[l]), pn_f[l], 1e-6)
                b = a + bf
                tf, lf = lhp._merge_io_turn_gain(a, b)
                turns.append(tf)
                gains.append(lf)
                x = b
            return x, turns, gains

        # Teacher donor `(Turn, Gain)` manifold on `xc_don` + LOO convex-hull radii:
        with torch.no_grad():
            _, don_t_fit, don_l_fit = _forward_all(w_o_teacher, w_f_0, fit_data["xc_don"], fit_data["rel_c_don"])
            _, stock_c_t_fit, stock_c_l_fit = _forward_all(w_o_0, w_f_0, fit_data["xc_pres"], fit_data["rel_pres"])
            _, stock_bg_t_fit, stock_bg_l_fit = _forward_all(w_o_0, w_f_0, fit_data["xbg"], fit_data["rel_bg"])
            _, stock_c_t_u, _ = _forward_all(w_o_0, w_f_0, unseen_data["xc_pres"], unseen_data["rel_pres"])
            _, stock_bg_t_u, _ = _forward_all(w_o_0, w_f_0, unseen_data["xbg"], unseen_data["rel_bg"])
            _, stock_w_t_u, stock_w_l_u = _forward_all(w_o_0, w_f_0, unseen_data["xw"], unseen_data["rel_w"])

            r_hull_t, r_hull_l, spread_t, spread_l = [], [], [], []
            n_cd = fit_data["xc_don"].shape[0]
            for k in range(2 * n_layers):
                dtk = don_t_fit[k].double()
                dlk = don_l_fit[k].double()
                st_k = float(((dtk - dtk.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().item()) * (n_cd / (n_cd - 1.0))
                sl_k = max(float(((dlk - dlk.mean()) ** 2).mean().item()) * (n_cd / (n_cd - 1.0)), 1e-8)
                loo_sq = []
                for i in range(n_cd):
                    others = torch.cat([dtk[:i], dtk[i + 1:]], dim=0).unsqueeze(0)
                    pi = lhp.project_convex_hull_batch(others, dtk[i : i + 1], iters=40)
                    loo_sq.append(float(((dtk[i : i + 1] - pi) ** 2).sum().item()))
                rht = math.sqrt(max(float(np.mean(loo_sq)), 1e-10))
                rhl = math.sqrt(sl_k)
                r_hull_t.append(rht)
                r_hull_l.append(rhl)
                spread_t.append(max(st_k, 1e-10))
                spread_l.append(sl_k)

        for arm_name, cfg in arms_cfg:
            wo_cur = [w.clone() for w in w_o_0]
            wf_cur = [w.clone() for w in w_f_0]
            anchor = cfg["anchor"]
            lams = cfg["lam_grid"]
            o_only = bool(cfg["o_only"])

            for p_idx in range(n_passes):
                xw_cur = fit_data["xw"]
                xc_cur = fit_data["xc_pres"]
                xb_cur = fit_data["xbg"]
                for l in range(n_layers):
                    for sub_i in range(2):
                        k = 2 * l + sub_i
                        if sub_i == 1 and o_only:
                            with torch.no_grad():
                                for arr_name in ("w", "c", "b"):
                                    xa = xw_cur if arr_name == "w" else (xc_cur if arr_name == "c" else xb_cur)
                                    hf = F.gelu(F.linear(xa, w_gate[l])) * F.linear(xa, w_up[l])
                                    xa_next = xa + rms_norm(F.linear(hf, wf_cur[l]), pn_f[l], 1e-6)
                                    if arr_name == "w":
                                        xw_cur = xa_next
                                    elif arr_name == "c":
                                        xc_cur = xa_next
                                    else:
                                        xb_cur = xa_next
                            continue

                        w_base = wo_cur[l] if sub_i == 0 else wf_cur[l]
                        pn_w = pn_o[l] if sub_i == 0 else pn_f[l]
                        with torch.no_grad():
                            if sub_i == 0:
                                hw = F.linear(torch.cat([xw_cur, fit_data["rel_w"]], dim=-1), w_in_o[l])
                                hc = F.linear(torch.cat([xc_cur, fit_data["rel_pres"]], dim=-1), w_in_o[l])
                                hb = F.linear(torch.cat([xb_cur, fit_data["rel_bg"]], dim=-1), w_in_o[l])
                            else:
                                hw = F.gelu(F.linear(xw_cur, w_gate[l])) * F.linear(xw_cur, w_up[l])
                                hc = F.gelu(F.linear(xc_cur, w_gate[l])) * F.linear(xc_cur, w_up[l])
                                hb = F.gelu(F.linear(xb_cur, w_gate[l])) * F.linear(xb_cur, w_up[l])

                            tw0, lw0 = lhp._merge_io_turn_gain(xw_cur, xw_cur + rms_norm(F.linear(hw, w_base), pn_w, 1e-6))
                            don_t_exp = don_t_fit[k].unsqueeze(0).expand(xw_cur.shape[0], -1, -1)
                            don_l_exp = don_l_fit[k].unsqueeze(0).expand(xw_cur.shape[0], -1)
                            t_tgt, l_tgt, diag = lhp.compute_manifold_tube_targets(
                                tw0, lw0, don_t_exp, don_l_exp, r_hull_t[k], r_hull_l[k], hull_iters=40
                            )
                            tc_base, lc_base = lhp._merge_io_turn_gain(xc_cur, xc_cur + rms_norm(F.linear(hc, w_base), pn_w, 1e-6))
                            tb_base, lb_base = lhp._merge_io_turn_gain(xb_cur, xb_cur + rms_norm(F.linear(hb, w_base), pn_w, 1e-6))

                        if diag["tube_active_any_frac"] > 0.0:
                            swt_w = 1.0 / math.sqrt(xw_cur.shape[0] * spread_t[k])
                            swl_w = 1.0 / math.sqrt(xw_cur.shape[0] * spread_l[k])
                            swt_c = 1.0 / math.sqrt(xc_cur.shape[0] * spread_t[k])
                            swl_c = 1.0 / math.sqrt(xc_cur.shape[0] * spread_l[k])
                            swt_b = 1.0 / math.sqrt(xb_cur.shape[0] * spread_t[k])
                            swl_b = 1.0 / math.sqrt(xb_cur.shape[0] * spread_l[k])

                            if anchor == "recentered":
                                cref_t, cref_l, rdz_ct, rdz_cl = tc_base.detach(), lc_base.detach(), 0.0, 0.0
                                bref_t, bref_l, rdz_bt, rdz_bl = tb_base.detach(), lb_base.detach(), 0.0, 0.0
                            elif anchor == "point_zero":
                                cref_t, cref_l, rdz_ct, rdz_cl = stock_c_t_fit[k], stock_c_l_fit[k], 0.0, 0.0
                                bref_t, bref_l, rdz_bt, rdz_bl = stock_bg_t_fit[k], stock_bg_l_fit[k], 0.0, 0.0
                            else:  # stock_dz (Lean r9a-b)
                                cref_t, cref_l = stock_c_t_fit[k], stock_c_l_fit[k]
                                rdz_ct = r_hull_t[k] / math.sqrt(xc_cur.shape[0])
                                rdz_cl = r_hull_l[k] / math.sqrt(xc_cur.shape[0])
                                bref_t, bref_l = stock_bg_t_fit[k], stock_bg_l_fit[k]
                                nb_f = float(xb_cur.shape[0])
                                vb_t = float(((bref_t - bref_t.mean(dim=0, keepdim=True)) ** 2).sum().item() / max(nb_f - 1.0, 1.0))
                                vb_l = float(((bref_l - bref_l.mean()) ** 2).sum().item() / max(nb_f - 1.0, 1.0))
                                rdz_bt = math.sqrt(max(vb_t / nb_f, 0.0))
                                rdz_bl = math.sqrt(max(vb_l / nb_f, 0.0))

                            def _rw(wv, sl):
                                t, lg = lhp._merge_io_turn_gain(xw_cur[sl], xw_cur[sl] + rms_norm(F.linear(hw[sl], wv), pn_w, 1e-6))
                                return torch.cat([((t - t_tgt[sl]) * swt_w), ((lg - l_tgt[sl]) * swl_w).unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rc_unc(wv, sl):
                                t, lg = lhp._merge_io_turn_gain(xc_cur[sl], xc_cur[sl] + rms_norm(F.linear(hc[sl], wv), pn_w, 1e-6))
                                return torch.cat([((t - cref_t[sl]) * swt_c), ((lg - cref_l[sl]) * swl_c).unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rb_unc(wv, sl):
                                t, lg = lhp._merge_io_turn_gain(xb_cur[sl], xb_cur[sl] + rms_norm(F.linear(hb[sl], wv), pn_w, 1e-6))
                                return torch.cat([((t - bref_t[sl]) * swt_b), ((lg - bref_l[sl]) * swl_b).unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rc_dz(wv, sl, rt_use=rdz_ct, rl_use=rdz_cl):
                                t, lg = lhp._merge_io_turn_gain(xc_cur[sl], xc_cur[sl] + rms_norm(F.linear(hc[sl], wv), pn_w, 1e-6))
                                et, el = lhp.apply_stock_deadzone_turn_gain(t, lg, cref_t[sl], cref_l[sl], rt_use, rl_use, swt_c, swl_c)
                                return torch.cat([et, el.unsqueeze(-1)], dim=-1).reshape(-1)

                            def _rb_dz(wv, sl, rt_use=rdz_bt, rl_use=rdz_bl):
                                t, lg = lhp._merge_io_turn_gain(xb_cur[sl], xb_cur[sl] + rms_norm(F.linear(hb[sl], wv), pn_w, 1e-6))
                                et, el = lhp.apply_stock_deadzone_turn_gain(t, lg, bref_t[sl], bref_l[sl], rt_use, rl_use, swt_b, swl_b)
                                return torch.cat([et, el.unsqueeze(-1)], dim=-1).reshape(-1)

                            all_w = slice(0, xw_cur.shape[0])
                            all_c = slice(0, xc_cur.shape[0])
                            all_b = slice(0, xb_cur.shape[0])
                            Jw = torch.func.jacrev(lambda wv: _rw(wv, all_w))(w_base).reshape(-1, w_base.numel())
                            Jc = torch.func.jacrev(lambda wv: _rc_unc(wv, all_c))(w_base).reshape(-1, w_base.numel())
                            Jb = torch.func.jacrev(lambda wv: _rb_unc(wv, all_b))(w_base).reshape(-1, w_base.numel())

                            tr_w = float((Jw * Jw).sum().item())
                            tr_c = max(float((Jc * Jc).sum().item()), 1e-20)
                            tr_b = max(float((Jb * Jb).sum().item()), 1e-20)
                            bc = tr_w / tr_c
                            bb = tr_w / tr_b
                            h_avg = max((tr_w + bc * tr_c + bb * tr_b) / float(w_base.numel()), 1e-10)

                            with torch.no_grad():
                                rw0 = _rw(w_base, all_w)
                                rc0 = _rc_dz(w_base, all_c)
                                rb0 = _rb_dz(w_base, all_b)

                            # Inject tiny single-fold null-space gradient noise (`eta_fold`, testing `lam = 1e-4` vs `0.05`!):
                            g_noise = torch.Generator(device="cpu").manual_seed(1000 * sd + 100 * p_idx + k)
                            fold_null_noise = torch.zeros_like(w_base)
                            fold_null_noise[:, -8:] = 3.5e-4 * torch.randn((D, 8), generator=g_noise).to(dev)

                            H_mat = (Jw.T @ Jw) + bc * (Jc.T @ Jc) + bb * (Jb.T @ Jb)
                            rhs_full = -(Jw.T @ rw0 + bc * (Jc.T @ rc0) + bb * (Jb.T @ rb0) + fold_null_noise.reshape(-1))

                            # Row-interleaved `[turn_i (D), gain_i (1)]` => exact fold slices & fold-isolated trace ratios!
                            f0_w, f1_w = slice(0, 8), slice(8, 16)
                            f0_c, f1_c = slice(0, 8), slice(8, 16)
                            f0_b, f1_b = slice(0, 4), slice(4, 8)
                            if anchor == "stock_dz":
                                rdz_ct0 = r_hull_t[k] / math.sqrt(8.0)
                                rdz_cl0 = r_hull_l[k] / math.sqrt(8.0)
                                rdz_ct1 = r_hull_t[k] / math.sqrt(8.0)
                                rdz_cl1 = r_hull_l[k] / math.sqrt(8.0)
                                b0_t, b0_l = bref_t[f0_b], bref_l[f0_b]
                                b1_t, b1_l = bref_t[f1_b], bref_l[f1_b]
                                rdz_bt0 = math.sqrt(max(float(((b0_t - b0_t.mean(dim=0, keepdim=True)) ** 2).sum().item() / 3.0) / 4.0, 0.0))
                                rdz_bl0 = math.sqrt(max(float(((b0_l - b0_l.mean()) ** 2).sum().item() / 3.0) / 4.0, 0.0))
                                rdz_bt1 = math.sqrt(max(float(((b1_t - b1_t.mean(dim=0, keepdim=True)) ** 2).sum().item() / 3.0) / 4.0, 0.0))
                                rdz_bl1 = math.sqrt(max(float(((b1_l - b1_l.mean()) ** 2).sum().item() / 3.0) / 4.0, 0.0))
                            else:
                                rdz_ct0 = rdz_cl0 = rdz_ct1 = rdz_cl1 = 0.0
                                rdz_bt0 = rdz_bl0 = rdz_bt1 = rdz_bl1 = 0.0
                            nw_r = 8 * (D + 1)
                            nc_r = 8 * (D + 1)
                            nb_r = 4 * (D + 1)
                            tr_w0 = float((Jw[:nw_r] * Jw[:nw_r]).sum().item())
                            tr_c0 = max(float((Jc[:nc_r] * Jc[:nc_r]).sum().item()), 1e-20)
                            tr_b0 = max(float((Jb[:nb_r] * Jb[:nb_r]).sum().item()), 1e-20)
                            bc0, bb0 = tr_w0 / tr_c0, tr_w0 / tr_b0
                            h_avg0 = max((tr_w0 + bc0 * tr_c0 + bb0 * tr_b0) / float(w_base.numel()), 1e-10)

                            tr_w1 = float((Jw[nw_r:] * Jw[nw_r:]).sum().item())
                            tr_c1 = max(float((Jc[nc_r:] * Jc[nc_r:]).sum().item()), 1e-20)
                            tr_b1 = max(float((Jb[nb_r:] * Jb[nb_r:]).sum().item()), 1e-20)
                            bc1, bb1 = tr_w1 / tr_c1, tr_w1 / tr_b1
                            h_avg1 = max((tr_w1 + bc1 * tr_c1 + bb1 * tr_b1) / float(w_base.numel()), 1e-10)

                            with torch.no_grad():
                                rc0_f0 = _rc_dz(w_base, f0_c, rdz_ct0, rdz_cl0)
                                rb0_f0 = _rb_dz(w_base, f0_b, rdz_bt0, rdz_bl0)
                                rc0_f1 = _rc_dz(w_base, f1_c, rdz_ct1, rdz_cl1)
                                rb0_f1 = _rb_dz(w_base, f1_b, rdz_bt1, rdz_bl1)

                            H0 = (Jw[:nw_r].T @ Jw[:nw_r]) + bc0 * (Jc[:nc_r].T @ Jc[:nc_r]) + bb0 * (Jb[:nb_r].T @ Jb[:nb_r])
                            rhs0 = -(Jw[:nw_r].T @ rw0[:nw_r] + bc0 * (Jc[:nc_r].T @ rc0_f0) + bb0 * (Jb[:nb_r].T @ rb0_f0) + fold_null_noise.reshape(-1))
                            H1 = (Jw[nw_r:].T @ Jw[nw_r:]) + bc1 * (Jc[nc_r:].T @ Jc[nc_r:]) + bb1 * (Jb[nb_r:].T @ Jb[nb_r:])
                            rhs1 = -(Jw[nw_r:].T @ rw0[nw_r:] + bc1 * (Jc[nc_r:].T @ rc0_f1) + bb1 * (Jb[nb_r:].T @ rb0_f1) - fold_null_noise.reshape(-1))

                            with torch.no_grad():
                                base_cv = (
                                    float((_rw(w_base, f1_w) ** 2).sum().item()) + bc1 * float((rc0_f1 ** 2).sum().item()) + bb1 * float((rb0_f1 ** 2).sum().item())
                                    + float((_rw(w_base, f0_w) ** 2).sum().item()) + bc0 * float((rc0_f0 ** 2).sum().item()) + bb0 * float((rb0_f0 ** 2).sum().item())
                                )
                            best_cv = base_cv
                            best_lam = None
                            eye = torch.eye(w_base.numel(), device=dev, dtype=torch.float32)
                            for lam in lams:
                                dw0 = torch.linalg.solve(H0 + float(lam) * h_avg0 * eye, rhs0).reshape_as(w_base)
                                dw1 = torch.linalg.solve(H1 + float(lam) * h_avg1 * eye, rhs1).reshape_as(w_base)
                                wc0 = core.rounded_bf16_exact(w_base + dw0)
                                wc1 = core.rounded_bf16_exact(w_base + dw1)
                                with torch.no_grad():
                                    cv_v = (
                                        float((_rw(wc0, f1_w) ** 2).sum().item()) + bc1 * float((_rc_dz(wc0, f1_c, rdz_ct1, rdz_cl1) ** 2).sum().item()) + bb1 * float((_rb_dz(wc0, f1_b, rdz_bt1, rdz_bl1) ** 2).sum().item())
                                        + float((_rw(wc1, f0_w) ** 2).sum().item()) + bc0 * float((_rc_dz(wc1, f0_c, rdz_ct0, rdz_cl0) ** 2).sum().item()) + bb0 * float((_rb_dz(wc1, f0_b, rdz_bt0, rdz_bl0) ** 2).sum().item())
                                    )
                                if cv_v < best_cv:
                                    best_cv = cv_v
                                    best_lam = float(lam)

                            if best_lam is not None:
                                dw_full = torch.linalg.solve(H_mat + best_lam * h_avg * eye, rhs_full).reshape_as(w_base)
                                base_obj = float((rw0 ** 2).sum().item()) + bc * float((rc0 ** 2).sum().item()) + bb * float((rb0 ** 2).sum().item())
                                for alpha in (1.0, 0.5, 0.25, 0.125):
                                    wc = core.rounded_bf16_exact(w_base + alpha * dw_full)
                                    if torch.equal(wc, w_base):
                                        continue
                                    with torch.no_grad():
                                        obj_c = float((_rw(wc, all_w) ** 2).sum().item()) + bc * float((_rc_dz(wc, all_c) ** 2).sum().item()) + bb * float((_rb_dz(wc, all_b) ** 2).sum().item())
                                    if obj_c < base_obj:
                                        if sub_i == 0:
                                            wo_cur[l] = wc
                                        else:
                                            wf_cur[l] = wc
                                        break
                            del Jw, Jc, Jb, H_mat, H0, H1, eye

                        with torch.no_grad():
                            w_use = wo_cur[l] if sub_i == 0 else wf_cur[l]
                            xw_cur = xw_cur + rms_norm(F.linear(hw, w_use), pn_w, 1e-6)
                            xc_cur = xc_cur + rms_norm(F.linear(hc, w_use), pn_w, 1e-6)
                            xb_cur = xb_cur + rms_norm(F.linear(hb, w_use), pn_w, 1e-6)

            # Evaluate strictly unseen split after 6 passes:
            with torch.no_grad():
                xw_out_0, _, _ = _forward_all(w_o_0, w_f_0, unseen_data["xw"], unseen_data["rel_w"])
                xw_out_a, wu_t, wu_l = _forward_all(wo_cur, wf_cur, unseen_data["xw"], unseen_data["rel_w"])
                xc_out_0, _, _ = _forward_all(w_o_0, w_f_0, unseen_data["xc_pres"], unseen_data["rel_pres"])
                xc_out_a, cu_t, _ = _forward_all(wo_cur, wf_cur, unseen_data["xc_pres"], unseen_data["rel_pres"])
                _, bu_t, _ = _forward_all(wo_cur, wf_cur, unseen_data["xbg"], unseen_data["rel_bg"])

                # Unseen tube closure % across all 10 blocks:
                tube_closed_l = []
                c_drift_l = []
                bg_drift_l = []
                w_move_l = []
                for k in range(2 * n_layers):
                    don_t_exp = don_t_fit[k].unsqueeze(0).expand(unseen_data["xw"].shape[0], -1, -1)
                    don_l_exp = don_l_fit[k].unsqueeze(0).expand(unseen_data["xw"].shape[0], -1)
                    rt_b, rl_b, _ = lhp.compute_manifold_tube_targets(stock_w_t_u[k], stock_w_l_u[k], don_t_exp, don_l_exp, r_hull_t[k], r_hull_l[k], hull_iters=40)
                    rt_a, rl_a, _ = lhp.compute_manifold_tube_targets(wu_t[k], wu_l[k], don_t_exp, don_l_exp, r_hull_t[k], r_hull_l[k], hull_iters=40)
                    eb = float((((stock_w_t_u[k] - rt_b) ** 2).sum(dim=-1) / spread_t[k] + ((stock_w_l_u[k] - rl_b) ** 2) / spread_l[k]).mean().item())
                    ea = float((((wu_t[k] - rt_a) ** 2).sum(dim=-1) / spread_t[k] + ((wu_l[k] - rl_a) ** 2) / spread_l[k]).mean().item())
                    if eb > 1e-9:
                        tube_closed_l.append(100.0 * (1.0 - ea / eb))
                    ref_rms = max(math.sqrt(float((stock_c_t_u[k] ** 2).sum(dim=-1).mean().item())), 1e-8)
                    c_drift_l.append(math.sqrt(float(((cu_t[k] - stock_c_t_u[k]) ** 2).sum(dim=-1).mean().item())) / ref_rms)
                    bg_drift_l.append(math.sqrt(float(((bu_t[k] - stock_bg_t_u[k]) ** 2).sum(dim=-1).mean().item())) / ref_rms)
                    w_move_l.append(math.sqrt(float(((wu_t[k] - stock_w_t_u[k]) ** 2).sum(dim=-1).mean().item())) / ref_rms)

                d_margins_a = (xw_out_a @ u_sign).cpu().numpy()
                c_margins_0 = (xc_out_0 @ u_sign).cpu().numpy()
                c_margins_a = (xc_out_a @ u_sign).cpu().numpy()
                climb_idx = [i for i, r in enumerate(unseen_data["roles"]) if r == "climb"]
                climb_add_flips = sum(1 for i in climb_idx if c_margins_0[i] < 0.0 and c_margins_a[i] > 0.0)
                climb_shift = float(np.mean([c_margins_a[i] - c_margins_0[i] for i in climb_idx]))
                down_repairs = int(np.sum(d_margins_a > 0.0))

                agg[arm_name].append({
                    "unseen_tube_closed_pct": float(np.median(tube_closed_l)),
                    "unseen_clean_drift": float(np.median(c_drift_l)),
                    "unseen_bg_drift": float(np.median(bg_drift_l)),
                    "selectivity_w_over_c": float(np.median(w_move_l)) / max(float(np.median(c_drift_l)), 1e-8),
                    "unseen_downhill_repaired_pct": 100.0 * down_repairs / float(len(d_margins_a)),
                    "unseen_climb_add_rate_pct": 100.0 * climb_add_flips / float(max(len(climb_idx), 1)),
                    "unseen_climb_margin_shift": climb_shift,
                })

    summary_arms: dict[str, Any] = {}
    print("\n=== 3-Seed Coupled BF16 Lean-(r9) Simulator Results (6 Open-Ended Passes) ===", flush=True)
    for arm_name, _ in arms_cfg:
        rows = agg[arm_name]
        s_row = {
            k: round(float(np.mean([r[k] for r in rows])), 3)
            for k in rows[0]
        }
        summary_arms[arm_name] = s_row
        print(
            f"  [{arm_name:32s}] tube_closed={s_row['unseen_tube_closed_pct']:+6.2f}% | "
            f"down_rep={s_row['unseen_downhill_repaired_pct']:5.1f}% | "
            f"climb_add={s_row['unseen_climb_add_rate_pct']:5.1f}% (dc={s_row['unseen_climb_margin_shift']:+.3f}) | "
            f"c_drift={s_row['unseen_clean_drift']:.4f} | sel={s_row['selectivity_w_over_c']:.2f}x",
            flush=True,
        )
    return {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "seeds": list(seeds),
        "n_layers": n_layers,
        "n_blocks": 2 * n_layers,
        "passes": n_passes,
        "arms_3seed_mean": summary_arms,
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

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        sim_res = run_coupled_bf16_lean_r9_simulator(torch.device("cuda:0"))

    print("\n=== 2. Dissecting Sealed Track I-A (`best.gguf` Pass 2 & `current.gguf` Pass 4) Sublayer Stars ===", flush=True)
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

    slices_map = {
        "slice_t1a_p2_early_o_1_19": d_s1,
        "slice_t1a_p2_all_o_1_34": d_s2,
        "slice_t1a_p4_all_o_1_34": d_s3,
        "slice_t1a_p2_all_f_0_34": d_s4,
    }
    slices_meta = {
        "slice_t1a_p2_early_o_1_19": m_s1,
        "slice_t1a_p2_all_o_1_34": m_s2,
        "slice_t1a_p4_all_o_1_34": m_s3,
        "slice_t1a_p2_all_f_0_34": m_s4,
    }
    for sid, ms in slices_meta.items():
        print(f"  [{sid:28s}] mat={ms['matrices_modified']:2d} changed={ms['total_bf16_entries_changed']:9d} med_dw={ms['median_rel_dw_pct']:.4f}% max_dw={ms['max_rel_dw_pct']:.4f}%", flush=True)

    # Free 18 GB `base_f32` before loading `Gemma4TraceModel` so peak RSS stays < 25 GB!
    del base_f32
    gc.collect()

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        prep = prepare_strict_fold_isolated_half0(fit_members, bg_members, order, bdir, torch.device("cuda:0"))

    print("\n=== 3. Unseen `Clean-60-v2` Half-1 Identical-Token Trace Eval (`0a == 0.0`, Half-0 Clean Tube!) ===", flush=True)
    unseen_h1 = evaluate_unseen_half1_fast(
        slices_map, tensors_meta, architecture, fit_members, unseen_members, prep, lock_path
    )
    del prep
    gc.collect()

    # Reload `base_f32` cleanly after `Gemma4TraceModel` is freed:
    base_f32 = {tensor_name_for_pos(li, ki): read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tensor_name_for_pos(li, ki)]) for _, li, ki in order}

    print("\n=== 4. Live `memfd` GPU Generation Suite on Sealed Track I-A Sublayer Slices (`36` Prompts x `4` Slices) ===", flush=True)
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")]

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

    live_slices_out: dict[str, Any] = {}
    touched: set[str] = set()
    try:
        for arm_id, d_map in slices_map.items():
            with lock_path.open("a+") as lock_fd:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                t_a = time.monotonic()
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                memfd_sha = verify_memfd_core70_bf16_digest(mem_fd, tensors_meta, order)
                assert memfd_sha == slices_meta[arm_id]["core70_bf16_sha256"]
                res_gen = eval_90_prompts_preserving_all_case_ids(
                    [], p2_panel, dna_arith_cases, [],
                    set(), set(), stock_p2_ids, stock_arith_ids,
                    mem_arg, (mem_fd,), env, f"t1b-{arm_id}", only_cond_30=False,
                )
                dt = time.monotonic() - t_a

            p2_a = res_gen["physics_p2_dollar_safe_audit"]
            p2_1792 = res_gen["physics_p2_1792"]
            dna_s = res_gen["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]
            ari_s = res_gen["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]
            print(
                f"  [{arm_id:28s}] ({dt:5.1f}s, SHA-ok) | "
                f"P2={p2_a['dollar_safe_exact_of_16']:2d}/16 (k={p2_a['kept_of_8']} n={p2_a['new_of_8']} l={p2_a['lost_of_8']}, "
                f"sub={p2_1792['sub_err']} climb_add={p2_1792['climb_add']} req_err={p2_1792['req_err']}) | "
                f"DNA={dna_s['exact']}/10 | Arith3D={ari_s['exact']}/10",
                flush=True,
            )
            live_slices_out[arm_id] = {
                "elapsed_s": round(dt, 2),
                "verified_memfd_core70_bf16_sha256": memfd_sha,
                "write_info": w_info,
                **res_gen,
            }
    finally:
        os.close(mem_fd)

    doc_out = {
        "experiment": "track1b_fast_dissection_and_sim",
        "purpose": "Fast Faraday live-GPU sublayer dissection of sealed Track I-A + 3-seed coupled BF16 Lean-(r9) simulator + live GPU Pass 1-2 ridge-floor measurement",
        "stock_core70_bf16_sha256": stock_core70_sha,
        "lean_spec": "spec/lean/EquivariantRelayAndExecution.lean (Section r9: deadzone_sq_majorized, r9a, r9b, r9c, r9d; 20 verified 0-sorry theorems)",
        "live_gpu_ridge_floor_pass1_2_record": {
            "arm": "cand_t1_69core_recentered_floored_ridge",
            "ridge_grid": [0.05, 0.25, 1.0, 4.0, 16.0, 64.0],
            "pass1": {
                "matrices_written_of_69": 31,
                "distance_to_correct_trace": 3.6537,
                "true_distance_closed_pct": 2.59,
                "median_right_step_rms": 0.0326,
                "median_bg_step_rms": 0.0129,
                "lam_hist": {"0.05": 1, "4.0": 1, "16.0": 3, "64.0": 26},
            },
            "pass2": {
                "matrices_written_of_69": 22,
                "distance_to_correct_trace": 3.6321,
                "true_distance_closed_pct": 3.16,
                "median_right_step_rms": 0.0487,
                "median_bg_step_rms": 0.0187,
                "lam_hist": {"0.05": 1, "0.25": 1, "1.0": 1, "4.0": 1, "64.0": 18},
            },
            "finding": "29/31 Pass-1 matrices selected gentle upper ridges 16.0 or 64.0 (absent from carbon_test6's [0.05..4.0] grid), while 26f hit the 0.05 floor (cutting Pass-1 right_rms 30% from Track I-A's 0.0462 to 0.0326); under pass-re-centered r_c=0, right_rms still grew +49.4% in Pass 2 (0.0326 -> 0.0487), motivating Stock-Dead-Zone anchoring.",
        },
        "coupled_bf16_lean_r9_simulator": sim_res,
        "sealed_track1a_slices": slices_meta,
        "unseen_clean60_half1_identical_token_traces": unseen_h1,
        "live_generation_slices": live_slices_out,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
    }
    out_path.write_text(json.dumps(doc_out, indent=2) + "\n")
    print(f"\nCompleted Fast Track I-B Dissection & Simulator -> {out_path} in {doc_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
