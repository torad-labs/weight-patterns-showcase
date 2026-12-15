#!/usr/bin/env python3
"""Carbon Test 6 (Post-Round-3B Clean 1-Variable Isolation) — Fisher-Star 69-Core on Clean-60-v2 + Prose-8 Only.

Directly executes the 1-variable isolation comparison specified by `researcher-challenger` in
`LIVE-DELIBERATION.md §6.3` and `challenger_test3.md`, fixing every experimental confound uncovered
in Round 3B (`0` touch to `studies/04-round-2-overlap/`, `InfluenceOrganization.lean`, or prior JSONs):

  1. Zero Symbolic Leakage (`challenger_test3.md §1`):
     - Removes all Symbolic Half-0 runner prefixes from `P_in` and background curvature.
     - Uses ONLY `Clean-60-v2` Half 0 (`15W + 15C`) and `studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json`
       (`8` non-numeric prose tasks: archiving documents, gardening book glossary/index/TOC, etc.).

  2. Single Consistent `(Turn, Gain)` Observable & Zero Pre-Window `reference_motion` Cheat (`challenger_test3.md §§2, 4`):
     - Replaces `(T_act - T_pre)` with the canonical `MergeIO` `(Turn, Log-Gain)` convex-hull dead-zone tube
       (`lhp.compute_manifold_tube_targets`, `P_out = I`, `Lean j3 + m8b`), using true clean-to-clean leave-one-answer-out
       radii `(r_hull_turn, r_hull_gain)` (`c_loo_don` dropping each clean answer's own `[sw, ew)` slot).
     - Evaluates Unseen `Clean-60-v2` Half 1 on the EXACT same Half-0 clean donor `(Turn, Gain)` manifold tube
       (zero evaluation-label clean reference!) and separately reports `active_wrong`, `intact_wrong`, and `right` step movement.

  3. Strict Fold-Isolated Localization & CV Admission Gate (`challenger_test3.md §6`):
     - Fold 0 (`8W + 8C + 4 Prose-Bg`) and Fold 1 (`7W + 7C + 4 Prose-Bg`) each run their OWN independent
       `core.localize_cohort_steps` and their OWN clean-to-clean LOO `(Turn, Gain)` manifold radii `(radii_f0, radii_f1)`
       with zero cross-fold localization, donor, or curvature leakage.
     - A matrix update is admitted only if at least one ridge `lam` strictly lowers held-out joint CV objective
       `cv_wrong + va_frac * (beta_c * cv_clean + beta_bg * cv_bg) < base_cv` AND exact BF16 line search lowers full objective.

  4. Canonical Project Open-Ended Stop Signal (`exp.evaluate_wrong_to_correct_trace_stop_signal`, `0` pass cap):
     - Evaluates `core.evaluate_localized_half0_objective_matrix` + `exp.summarize_localized_trace_blocks` +
       `exp.evaluate_wrong_to_correct_trace_stop_signal` after every causal pass (`0a == 0.0` verified), selecting
       the best eligible checkpoint by `mean_distance_to_correct_answer_trace`.

  5. Exact 1-Variable Isolation Ladder + Zero-Retraining Composition + Full SHA-256 `memfd` Provenance:
     - Arm 1 (`tube69_target_only`): `69` `O+down` matrices, `(Turn, Gain)` clean-LOO tube (`P_out = I`), `Fisher = 0`, `P_in = I`.
     - Arm 2 (`tube69_clean_prose8_fisher`): `+ Clean + Prose-8 (Turn, Gain) Fisher` (`beta_c = T_w/T_c`, `beta_bg = T_w/T_bg`), `P_in = I`.
     - Arm 3 (`fisher_star_69core`): `+ Right-Hand P_in` (`Prose-8 + Half-0 intact gamma==0 steps`), all Jacobians in identical `Theta`-coordinates.
     - Arm 4 (`composed_fisher_star_69_plus_sym_z23`): Zero-retraining additive BF16 composition of standalone `fisher_star_69core` +
       standalone Symbolic Half-0 `Z23` (`5` rank-1 matrices cross-whitened against `Clean-60-v2` Half-0 + `Prose-8` inputs, `Theorem m6`).
     - Evaluates all 4 arms on Unseen `Clean-60-v2` Half-1 identical tokens (`0a == 0.0`) and the `90`-prompt `memfd` suite
       with full `12-pair` Symbolic Queue partner audit, `$`-safe Faraday P2, DNA Indel, `Arith3D`, and `Cond30` termination-checked rules.
"""
from __future__ import annotations

import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import forward_ad
from tokenizers import Tokenizer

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
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, _bf16_round_u2_numpy, apply_rope, gelu_exact, rms_norm

STAGE1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
STAGE4_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
STAGE5_DIR = ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
OUT_DIR = ROOT / "records/development/2026-12-12-joint-deliberation-and-proposal"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(STAGE1B_DIR))
sys.path.insert(0, str(STAGE3_DIR))
sys.path.insert(0, str(STAGE4_DIR))
sys.path.insert(0, str(STAGE5_DIR))
sys.path.insert(0, str(OUT_DIR))

from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import copy_stock_to_memfd, write_tensors_to_memfd
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from stage5b_uv_chimera_recombination import read_gguf_tensor_f32
from carbon_test2_full70_carrier_rescue_and_composition import build_clean_symbolic_z23_delta
from carbon_test5_round3a_counterexamples_and_scope import (
    QuietSubspaceFilter,
    build_prospective_conditional_30_panel,
    eval_90_prompts_preserving_all_case_ids,
    sha256_file,
    unit_turn_and_gain,
)

ISOTROPIC_RIDGE_GRID = (0.05, 0.25, 1.00, 4.00)
HUTCH_PROBES = 2


class IdentityRightFilter:
    """Identity input operator `P_in = I` for clean 1-variable isolation of `P_in`."""

    @staticmethod
    def apply_right(Z: torch.Tensor) -> torch.Tensor:
        return Z


def tensor_name_for_pos(layer: int, kind: str) -> str:
    return f"blk.{layer}.attn_output.weight" if kind == "attention" else f"blk.{layer}.ffn_down.weight"


def compute_core70_bf16_digest(
    tensors_meta: dict[str, Any],
    order: list[tuple[int, int, str]],
    base_f32: dict[str, np.ndarray],
    deltas: dict[str, np.ndarray],
) -> str:
    """Exact SHA-256 digest over all 70 core BF16 weight tensors (`0a..34f`) matching `_bf16_round_u2_numpy` in `memfd`."""
    h = hashlib.sha256()
    for _, layer_i, kind_i in order:
        tname = tensor_name_for_pos(layer_i, kind_i)
        w0 = base_f32[tname]
        if tname in deltas:
            u1, _ = _bf16_round_u2_numpy((w0.astype(np.float64) + deltas[tname].astype(np.float64)).astype("<f4"))
        else:
            u1, _ = _bf16_round_u2_numpy(w0)
        h.update(tname.encode("utf-8") + b"\0")
        h.update(u1.tobytes(order="C"))
    return h.hexdigest()


def verify_memfd_core70_bf16_digest(
    mem_fd: int,
    tensors_meta: dict[str, Any],
    order: list[tuple[int, int, str]],
) -> str:
    """Read raw BF16 bytes directly from `mem_fd` across all 70 core tensors and compute SHA-256."""
    h = hashlib.sha256()
    for _, layer_i, kind_i in order:
        tname = tensor_name_for_pos(layer_i, kind_i)
        spec = tensors_meta[tname]
        raw = os.pread(mem_fd, int(spec["bytes"]), int(spec["offset_bytes"]))
        h.update(tname.encode("utf-8") + b"\0")
        h.update(raw)
    return h.hexdigest()


def audit_symbolic_12_pairs_and_cond30_strict(res_90: dict[str, Any]) -> dict[str, Any]:
    """Compute `researcher-challenger` Round-3B's 12-pair Symbolic Queue partner table & termination-strict Cond30 table."""
    per_24 = res_90["symbolic_unseen_half1"]["per_case_24"]
    by_pair: dict[str, list[dict[str, Any]]] = {}
    by_dom = {"runner": {"task": 0, "op": 0, "n": 0}, "volume": {"task": 0, "op": 0, "n": 0}, "vessel": {"task": 0, "op": 0, "n": 0}}
    consistent_on_wrong_order = 0
    for r in per_24:
        cid = str(r["id"])
        # Strip trailing `'y'` / `'n'` from `dd3-{dom}-h1-g{i}-b{1|2}{y|n}` -> exact 12 pairs of 2!
        pkey = cid[:-1]
        by_pair.setdefault(pkey, []).append(r)
        dk = "runner" if "-run-" in cid else ("volume" if "-vol-" in cid else "vessel")
        by_dom[dk]["n"] += 1
        by_dom[dk]["task"] += int(bool(r["task_exact"]))
        by_dom[dk]["op"] += int(bool(r["op_ok"]))
        if (not bool(r["op_ok"])) and bool(r.get("time_live")):
            consistent_on_wrong_order += 1

    both_orders_right = 0
    both_tasks_right = 0
    diff_valid_orders = 0
    intact_pair_ids: list[str] = []
    for pkey, rows_p in sorted(by_pair.items()):
        if len(rows_p) == 2:
            if all(bool(x["op_ok"]) for x in rows_p):
                both_orders_right += 1
            if all(bool(x["task_exact"]) for x in rows_p):
                both_tasks_right += 1
                intact_pair_ids.append(pkey)
            ords = [x.get("got_ord") for x in rows_p if bool(x["ended"]) and x.get("got_ord") is not None]
            if len(ords) == 2 and ords[0] != ords[1]:
                diff_valid_orders += 1

    c30_rows = res_90["conditional_30"]["per_case_30"]
    ended_with_rule = sum(1 for r in c30_rows if bool(r["ended"]) and bool(r["rule_selected_ok"]))
    full_answers = sum(1 for r in c30_rows if bool(r["full_exact"]))
    fams: dict[str, list[bool]] = {}
    for r in c30_rows:
        fams.setdefault(str(r["scenario_id"]), []).append(bool(r["full_exact"]))
    whole_families = sum(1 for vals in fams.values() if all(vals))

    return {
        "symbolic_12_pairs": {
            "n_pairs": len(by_pair),
            "both_orders_right_of_12": both_orders_right,
            "both_tasks_right_of_12": both_tasks_right,
            "intact_both_task_pair_ids": intact_pair_ids,
            "different_valid_orders_within_pair_of_12": diff_valid_orders,
            "consistent_verdict_on_wrong_order_of_24": consistent_on_wrong_order,
            "by_domain_8_each": by_dom,
        },
        "cond30_strict_audit": {
            "ended_with_rule_of_30": ended_with_rule,
            "full_exact_answers_of_30": full_answers,
            "whole_families_exact_of_6": whole_families,
        },
    }


def _build_fold_isolated_spec(
    member_subset_indices: list[int],
    fit_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    stock_turn_steps: np.ndarray,   # (steps_total, 70, 1536) float32
    stock_gain_steps: np.ndarray,   # (steps_total, 70) float32
    full_offsets: list[tuple[int, int]],
    dev: torch.device,
    hull_loo_stride: int = 5,
    hull_iters: int = 60,
) -> dict[str, Any]:
    """Run strictly isolated `localize_cohort_steps` + clean-to-clean LOO `(Turn, Gain)` radii inside `member_subset_indices`!"""
    sub_members = [fit_members[i] for i in member_subset_indices]
    sub_counts = [int(m["steps"]) for m in sub_members]
    sub_correct = np.array([bool(m["correct"]) for m in sub_members], dtype=bool)
    t_sub = np.concatenate([stock_turn_steps[full_offsets[i][0] : full_offsets[i][1]] for i in member_subset_indices], axis=0)
    g_sub = np.concatenate([stock_gain_steps[full_offsets[i][0] : full_offsets[i][1]] for i in member_subset_indices], axis=0)

    loc = core.localize_cohort_steps(t_sub, sub_counts, sub_correct, device=dev)
    offs = loc["offsets"]
    gam = loc["gamma"]
    donors = loc["donor_global_rows"]
    c_m = loc["c_m"]
    w_m = loc["w_m"]
    n_c = len(c_m)
    loo_scale = ((n_c / (n_c - 1.0)) ** 2) / float(n_c)

    c_rows_parts, c_wt_parts = [], []
    c_loo_rows_parts, c_loo_don_parts, c_loo_wt_parts = [], [], []
    for c_slot, ci in enumerate(c_m):
        sw, ew = offs[ci]
        cnt = ew - sw
        c_rows_parts.append(np.arange(sw, ew, dtype=np.int64))
        c_wt_parts.append(np.full(cnt, 1.0 / float(n_c * cnt), dtype=np.float64))

        sub_rows = np.arange(sw, ew, hull_loo_stride, dtype=np.int64)
        sub_don_full = donors[sub_rows]
        loo_rows = []
        for r_i in range(len(sub_rows)):
            row_d = sub_don_full[r_i]
            other = row_d[(row_d < sw) | (row_d >= ew)]
            if len(other) == n_c - 1:
                loo_rows.append(other)
            else:
                loo_rows.append(np.delete(row_d, c_slot))
        c_loo_rows_parts.append(sub_rows)
        c_loo_don_parts.append(np.stack(loo_rows, axis=0))
        c_loo_wt_parts.append(np.full(len(sub_rows), 1.0 / float(n_c * len(sub_rows)), dtype=np.float64))

    c_step_rows = np.concatenate(c_rows_parts)
    c_step_wt = np.concatenate(c_wt_parts)
    c_don = donors[c_step_rows]
    c_loo_rows = np.concatenate(c_loo_rows_parts)
    c_loo_don = np.concatenate(c_loo_don_parts, axis=0)
    c_loo_wt = np.concatenate(c_loo_wt_parts)
    c_loo_wt = c_loo_wt / max(float(c_loo_wt.sum()), 1e-12)

    active_w_list: list[dict[str, Any]] = []
    intact_seq_pos_by_global_mi: dict[int, list[int]] = {}
    for ci in c_m:
        g_mi = member_subset_indices[ci]
        q_c = int(fit_members[g_mi]["question"])
        s_c = int(fit_members[g_mi]["steps"])
        intact_seq_pos_by_global_mi[g_mi] = list(range(q_c, q_c + s_c, 4))

    for wi in w_m:
        g_mi = member_subset_indices[wi]
        q_w = int(fit_members[g_mi]["question"])
        sw, ew = offs[wi]
        gw = gam[sw:ew]
        intact_loc = np.flatnonzero(gw <= 0.0)
        if intact_loc.size > 0:
            intact_seq_pos_by_global_mi[g_mi] = [q_w + int(r) for r in intact_loc[::4]]
        act_loc = np.flatnonzero(gw > 0.0)
        if act_loc.size == 0:
            continue
        g_pos = gw[act_loc].astype(np.float64)
        g_sum = float(g_pos.sum())
        if g_sum <= 0.0:
            continue
        active_w_list.append({
            "global_mi": g_mi,
            "local_sub_mi": wi,
            "q_len": q_w,
            "act_seq_pos": [q_w + int(r) for r in act_loc],
            "sub_rows": (sw + act_loc).astype(np.int64),
            "norm_g": g_pos / g_sum,
            "donors_sub_rows": donors[sw + act_loc].copy(),  # indices into `t_sub` / `g_sub`!
        })

    n_w_act = max(len(active_w_list), 1)
    clean_global_mis = [member_subset_indices[ci] for ci in c_m]

    # Compute per-block spotless LOO `(spread_t, spread_l, r_hull_turn, r_hull_gain)` and donor stacks!
    per_pos: dict[int, dict[str, Any]] = {}
    clean_rel_noise_ratios: list[float] = []
    for pos_i, _, _ in order:
        if pos_i == 0:
            continue
        o_ts = t_sub[:, pos_i, :]
        o_ls = g_sub[:, pos_i]

        if pos_i >= 2:
            c_means = np.stack([o_ts[offs[ci][0] : offs[ci][1]].mean(axis=0) for ci in c_m], axis=0).astype(np.float64)
            tot_e = float(np.mean(np.sum(c_means ** 2, axis=1)))
            var_e = float(np.mean(np.sum((c_means - c_means.mean(axis=0, keepdims=True)) ** 2, axis=1))) / max(n_c - 1, 1)
            clean_rel_noise_ratios.append(var_e / max(tot_e, 1e-12))

        c_d_t = o_ts[c_don]
        c_d_l = o_ls[c_don]
        var_t_row = np.sum((c_d_t - c_d_t.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2), dtype=np.float64) * loo_scale
        var_l_row = np.sum((c_d_l - c_d_l.mean(axis=1, keepdims=True)) ** 2, axis=1, dtype=np.float64) * loo_scale
        spread_t = max(float(np.sum(c_step_wt * var_t_row)), 1e-12)
        spread_l = max(float(np.sum(c_step_wt * var_l_row)), 1e-12)

        with torch.no_grad():
            sq_t_parts, sq_l_parts = [], []
            for start_i in range(0, len(c_loo_rows), 512):
                sl = slice(start_i, start_i + 512)
                xt = torch.from_numpy(o_ts[c_loo_rows[sl]]).to(device=dev, dtype=torch.float64)
                dt = torch.from_numpy(o_ts[c_loo_don[sl]]).to(device=dev, dtype=torch.float64)
                pt = lhp.project_convex_hull_batch(dt, xt, iters=hull_iters)
                sq_t_parts.append(((xt - pt) ** 2).sum(dim=-1).cpu().numpy())
                xl = o_ls[c_loo_rows[sl]].astype(np.float64)
                dl = o_ls[c_loo_don[sl]].astype(np.float64)
                dl_exc = np.maximum(0.0, np.maximum(dl.min(axis=-1) - xl, xl - dl.max(axis=-1)))
                sq_l_parts.append(dl_exc ** 2)
            r_hull_turn = math.sqrt(max(float(np.sum(c_loo_wt * np.concatenate(sq_t_parts))), 1e-12))
            r_hull_loo_l = math.sqrt(max(float(np.sum(c_loo_wt * np.concatenate(sq_l_parts))), 0.0))
            r_hull_gain = max(r_hull_loo_l, math.sqrt(spread_l))

        w_units = []
        for aw in active_w_list:
            omega = (aw["norm_g"] / float(n_w_act)).astype(np.float64)
            w_don = aw["donors_sub_rows"]
            w_units.append({
                "global_mi": aw["global_mi"],
                "act_seq_pos": aw["act_seq_pos"],
                "sqrt_wt_turn": np.sqrt(omega / spread_t).astype(np.float32)[:, None],
                "sqrt_wt_gain": np.sqrt(omega / spread_l).astype(np.float32),
                "donor_turns": o_ts[w_don].astype(np.float32),  # (K_act, n_c, 1536)
                "donor_gains": o_ls[w_don].astype(np.float32),  # (K_act, n_c)
            })

        per_pos[pos_i] = {
            "spread_t": spread_t,
            "spread_l": spread_l,
            "r_hull_turn": r_hull_turn,
            "r_hull_gain": r_hull_gain,
            "w_units": w_units,
        }

    del t_sub, g_sub
    torch.cuda.empty_cache()
    return {
        "loc": loc,
        "member_subset_indices": member_subset_indices,
        "clean_global_mis": clean_global_mis,
        "intact_seq_pos_by_global_mi": intact_seq_pos_by_global_mi,
        "kappa_in": float(np.median(clean_rel_noise_ratios)),
        "per_pos": per_pos,
    }


def prepare_strict_fold_isolated_half0(
    fit_members: list[dict[str, Any]],
    bg_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    baseline_dir: Path,
    dev: torch.device,
) -> dict[str, Any]:
    """Build strictly isolated `fold0`, `fold1`, and `full` Half-0 `(Turn, Gain)` manifold specs (`0` cross-fold leakage!)."""
    t0 = time.monotonic()
    correct_fit = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
    fit_counts = [int(m["steps"]) for m in fit_members]
    steps_total = sum(fit_counts)
    q_total = sum(int(m["question"]) for m in fit_members)

    full_offsets = []
    cur = 0
    for c in fit_counts:
        full_offsets.append((cur, cur + c))
        cur += c

    cv_half = np.zeros(len(fit_members), dtype=bool)
    for grp in (~correct_fit, correct_fit):
        cv_half[np.flatnonzero(grp)[::2]] = True

    t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
    g_h0 = np.empty((steps_total, len(order)), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = exp._read_turn_prefix(
            baseline_dir / f"turn-{kind_i}-{layer_i}.f32", steps_total, expected_total_rows=steps_total + q_total
        )
        g_mm = np.memmap(baseline_dir / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_total + q_total,))
        g_h0[:, pos_i] = np.asarray(g_mm[:steps_total], dtype=np.float32)
        del g_mm

    f0_m = [i for i in range(len(fit_members)) if cv_half[i]]
    f1_m = [i for i in range(len(fit_members)) if not cv_half[i]]
    all_m = list(range(len(fit_members)))

    print("  [Prep] Building strictly isolated Fold-0, Fold-1, and Full Half-0 clean-LOO `(Turn, Gain)` tubes...", flush=True)
    spec_f0 = _build_fold_isolated_spec(f0_m, fit_members, order, t_h0, g_h0, full_offsets, dev)
    spec_f1 = _build_fold_isolated_spec(f1_m, fit_members, order, t_h0, g_h0, full_offsets, dev)
    spec_full = _build_fold_isolated_spec(all_m, fit_members, order, t_h0, g_h0, full_offsets, dev)

    bg_f0 = [i for i in range(len(bg_members)) if i % 2 == 0]
    bg_f1 = [i for i in range(len(bg_members)) if i % 2 == 1]
    bg_all = list(range(len(bg_members)))

    del t_h0, g_h0
    torch.cuda.empty_cache()
    return {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "cv_half": cv_half,
        "spec_f0": spec_f0,
        "spec_f1": spec_f1,
        "spec_full": spec_full,
        "bg_f0": bg_f0,
        "bg_f1": bg_f1,
        "bg_all": bg_all,
        "parameter_provenance": {
            "tau_emerge_fold0": round(float(spec_f0["loc"]["tau_emerge"]), 6),
            "tau_emerge_fold1": round(float(spec_f1["loc"]["tau_emerge"]), 6),
            "tau_emerge_full": round(float(spec_full["loc"]["tau_emerge"]), 6),
            "kappa_in_fold0": round(float(spec_f0["kappa_in"]), 6),
            "kappa_in_fold1": round(float(spec_f1["kappa_in"]), 6),
            "kappa_in_full": round(float(spec_full["kappa_in"]), 6),
            "beta_c_and_beta_bg": "Dimensionless Hutchinson 2-probe trace ratios tr(J_w^T J_w)/tr(J_c^T J_c) and tr(J_w^T J_w)/tr(J_bg^T J_bg) in identical Theta-coordinates (Lean j5 + m7; 0 arbitrary constants)",
            "background_source": "studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json (8 non-numeric prose documents; ZERO Symbolic prompts)",
            "stop_rule": "exp.evaluate_wrong_to_correct_trace_stop_signal (canonical project open-ended trace stop; 0 pass cap)",
        },
    }


def solve_single_core_matrix_fisher_star(
    *,
    w_base: torch.Tensor,               # (1536, D_in) exact BF16-grid float32 on GPU
    post_norm_w: torch.Tensor,          # (1536,) float32 on GPU
    norm_eps: float,
    rfilter_f0: Any,
    rfilter_f1: Any,
    rfilter_full: Any,
    w_pack_f0: dict[str, torch.Tensor] | None,
    w_pack_f1: dict[str, torch.Tensor] | None,
    w_pack_full: dict[str, torch.Tensor] | None,
    c_pack_f0: dict[str, torch.Tensor] | None,
    c_pack_f1: dict[str, torch.Tensor] | None,
    c_pack_full: dict[str, torch.Tensor] | None,
    bg_pack_f0: dict[str, torch.Tensor] | None,
    bg_pack_f1: dict[str, torch.Tensor] | None,
    bg_pack_full: dict[str, torch.Tensor] | None,
    use_fisher: bool,
    hutch_seed: int,
    dev: torch.device,
    cg_iters: int = 6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve single `O/down` matrix (`1536 x D_in`) with strict fold-isolated CV, `(Turn, Gain)` tube,
    and optional second-order `Clean + Prose-8 Fisher` in identical `Theta`-conditioned coordinates!
    """
    if w_pack_full is None or w_pack_full["x"].shape[0] == 0:
        return w_base, {"written": False, "reason": "no_active_wrong_units", "loss_before": 0.0, "loss_after": 0.0}

    shape = w_base.shape
    n_el = float(w_base.numel())

    def _res_pack(w_ov: torch.Tensor, pack: dict[str, torch.Tensor]) -> torch.Tensor:
        br = rms_norm(F.linear(pack["h"], w_ov), post_norm_w, norm_eps)
        tc, lc = lhp._merge_io_turn_gain(pack["x"], pack["x"] + br)
        et = ((tc - pack["t_target"]) * pack["swt"]).reshape(-1)
        el = ((lc - pack["l_target"]) * pack["swl"]).reshape(-1)
        return torch.cat([et, el], dim=0)

    def _loss_pack(w_ov: torch.Tensor, pack: dict[str, torch.Tensor] | None) -> float:
        if pack is None or pack["x"].shape[0] == 0:
            return 0.0
        with torch.no_grad():
            r = _res_pack(w_ov, pack)
            return float((r.double() ** 2).sum().item())

    def _vjp_theta(rf: Any, pack: dict[str, torch.Tensor], vec: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        th = torch.zeros(shape, device=dev, dtype=torch.float32, requires_grad=True)
        r = _res_pack(w_base + rf.apply_right(th), pack)
        scal = 0.5 * (r * r).sum() if vec is None else (r * vec).sum()
        (gr,) = torch.autograd.grad(scal, (th,), allow_unused=True)
        g_out = torch.zeros(shape, device=dev, dtype=torch.float32) if gr is None else gr.detach()
        return r.detach(), g_out

    def _jtj_theta(rf: Any, pack: dict[str, torch.Tensor], p_dir: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), forward_ad.dual_level():
            th_d = forward_ad.make_dual(torch.zeros(shape, device=dev, dtype=torch.float32), p_dir)
            _, q = forward_ad.unpack_dual(_res_pack(w_base + rf.apply_right(th_d), pack))
            if q is None:
                return torch.zeros(shape, device=dev, dtype=torch.float32)
            q_det = q.detach()
        _, jtq = _vjp_theta(rf, pack, vec=q_det)
        return jtq

    def _estimate_traces_and_betas(
        rf: Any,
        wp: dict[str, torch.Tensor],
        cp: dict[str, torch.Tensor] | None,
        bgp: dict[str, torch.Tensor] | None,
        seed_off: int,
    ) -> tuple[float, float, float]:
        gen = torch.Generator(device="cpu").manual_seed(int(hutch_seed + seed_off))

        def _hutch_tr(pk: dict[str, torch.Tensor] | None) -> float:
            if pk is None or pk["x"].shape[0] == 0:
                return 0.0
            n_r = pk["x"].shape[0] * (1536 + 1)
            acc = 0.0
            for _ in range(HUTCH_PROBES):
                v = torch.where(torch.rand((n_r,), generator=gen, dtype=torch.float32) < 0.5, -1.0, 1.0).to(dev)
                _, u = _vjp_theta(rf, pk, vec=v)
                acc += float((u.double() ** 2).sum().item())
            return acc / float(HUTCH_PROBES)

        tr_w = _hutch_tr(wp)
        if not use_fisher or tr_w <= 1e-24:
            return max(tr_w / n_el, 1e-10), 0.0, 0.0
        tr_c = _hutch_tr(cp)
        tr_bg = _hutch_tr(bgp)
        beta_c = (tr_w / tr_c) if tr_c > 1e-24 else 0.0
        beta_bg = (tr_w / tr_bg) if tr_bg > 1e-24 else 0.0
        h_avg = max((tr_w + beta_c * tr_c + beta_bg * tr_bg) / n_el, 1e-10)
        return h_avg, beta_c, beta_bg

    def _solve_cg(
        rf: Any,
        g_w: torch.Tensor,
        wp: dict[str, torch.Tensor],
        cp: dict[str, torch.Tensor] | None,
        bgp: dict[str, torch.Tensor] | None,
        h_avg: float,
        beta_c: float,
        beta_bg: float,
        lam: float,
        iters: int,
    ) -> torch.Tensor:
        reg = max(float(lam) * float(h_avg), 1e-12)
        x = torch.zeros_like(g_w)
        r = -g_w.clone()
        p = r.clone()
        rs_old = float((r.double() ** 2).sum().item())
        rs_init = rs_old
        if rs_old <= 1e-24:
            return x
        for _ in range(iters):
            ap = _jtj_theta(rf, wp, p) + reg * p
            if beta_c > 0.0 and cp is not None:
                ap = ap + beta_c * _jtj_theta(rf, cp, p)
            if beta_bg > 0.0 and bgp is not None:
                ap = ap + beta_bg * _jtj_theta(rf, bgp, p)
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

    loss_w0_full = _loss_pack(w_base, w_pack_full)
    if loss_w0_full <= 1e-11:
        return w_base, {"written": False, "reason": "inside_clean_tube", "loss_before": loss_w0_full, "loss_after": loss_w0_full}

    _, g_full = _vjp_theta(rfilter_full, w_pack_full)
    if float((g_full.double() ** 2).sum().item()) <= 1e-20:
        return w_base, {"written": False, "reason": "zero_gradient", "loss_before": loss_w0_full, "loss_after": loss_w0_full}

    # Strictly fold-isolated 2-fold CV (`f0 -> f1` and `f1 -> f0`), each fold using ONLY its own localizer,
    # its own `P_in` filter (`rfilter_f0`, `rfilter_f1`), and its own Hutchinson Fisher ratios!
    best_lam: float | None = None
    if w_pack_f0 is not None and w_pack_f1 is not None and w_pack_f0["x"].shape[0] > 0 and w_pack_f1["x"].shape[0] > 0:
        _, g_f0 = _vjp_theta(rfilter_f0, w_pack_f0)
        _, g_f1 = _vjp_theta(rfilter_f1, w_pack_f1)
        h_f0, bc_f0, bbg_f0 = _estimate_traces_and_betas(rfilter_f0, w_pack_f0, c_pack_f0, bg_pack_f0, 11)
        h_f1, bc_f1, bbg_f1 = _estimate_traces_and_betas(rfilter_f1, w_pack_f1, c_pack_f1, bg_pack_f1, 23)

        base_cv = _loss_pack(w_base, w_pack_f1) + _loss_pack(w_base, w_pack_f0)  # `r_c(w_base) = r_bg(w_base) = 0`
        best_cv = base_cv
        cv_iters = max(3, cg_iters - 2)
        for lam in ISOTROPIC_RIDGE_GRID:
            th0 = _solve_cg(rfilter_f0, g_f0, w_pack_f0, c_pack_f0, bg_pack_f0, h_f0, bc_f0, bbg_f0, lam, cv_iters)
            w_cand0 = core.rounded_bf16_exact(w_base + rfilter_f0.apply_right(th0))
            val_01 = _loss_pack(w_cand0, w_pack_f1) + bc_f0 * _loss_pack(w_cand0, c_pack_f1) + bbg_f0 * _loss_pack(w_cand0, bg_pack_f1)

            th1 = _solve_cg(rfilter_f1, g_f1, w_pack_f1, c_pack_f1, bg_pack_f1, h_f1, bc_f1, bbg_f1, lam, cv_iters)
            w_cand1 = core.rounded_bf16_exact(w_base + rfilter_f1.apply_right(th1))
            val_10 = _loss_pack(w_cand1, w_pack_f0) + bc_f1 * _loss_pack(w_cand1, c_pack_f0) + bbg_f1 * _loss_pack(w_cand1, bg_pack_f0)

            cv_tot = val_01 + val_10
            if math.isfinite(cv_tot) and cv_tot < best_cv:
                best_cv = cv_tot
                best_lam = float(lam)
    else:
        best_lam = ISOTROPIC_RIDGE_GRID[1]

    if best_lam is None:
        return w_base, {"written": False, "reason": "no_cv_improvement", "loss_before": round(loss_w0_full, 6), "loss_after": round(loss_w0_full, 6)}

    h_full, bc_full, bbg_full = _estimate_traces_and_betas(rfilter_full, w_pack_full, c_pack_full, bg_pack_full, 37)
    th_full = _solve_cg(rfilter_full, g_full, w_pack_full, c_pack_full, bg_pack_full, h_full, bc_full, bbg_full, best_lam, cg_iters)
    dW_full = rfilter_full.apply_right(th_full).detach()
    del th_full, g_full

    best_w = w_base
    best_obj = loss_w0_full
    chosen_alpha = 0.0
    for alpha in (1.0, 0.5, 0.25, 0.125):
        w_cand = core.rounded_bf16_exact(w_base + alpha * dW_full)
        if torch.equal(w_cand, w_base):
            continue
        obj_cand = (
            _loss_pack(w_cand, w_pack_full)
            + bc_full * _loss_pack(w_cand, c_pack_full)
            + bbg_full * _loss_pack(w_cand, bg_pack_full)
        )
        if math.isfinite(obj_cand) and obj_cand < best_obj:
            best_obj = obj_cand
            best_w = w_cand
            chosen_alpha = alpha
            break
    del dW_full

    written = chosen_alpha > 0.0
    loss_after_w = _loss_pack(best_w, w_pack_full) if written else loss_w0_full
    return best_w, {
        "written": written,
        "selected_lam": best_lam,
        "beta_c": round(bc_full, 5),
        "beta_bg": round(bbg_full, 5),
        "alpha": chosen_alpha,
        "loss_before": round(loss_w0_full, 6),
        "loss_after": round(loss_after_w, 6),
    }


def _pack_wrong_tube_on_gpu(
    pos_spec: dict[str, Any],
    x_list: list[torch.Tensor],
    h_list: list[torch.Tensor],
    w_base: torch.Tensor,
    post_norm_w: torch.Tensor,
    norm_eps: float,
    dev: torch.device,
) -> tuple[dict[str, torch.Tensor] | None, bool]:
    """Assemble wrong-active `(x, h, t_tube, l_tube, swt, swl)` on GPU (`P_out = I`, `0` pre-window motion!)."""
    w_units = pos_spec["w_units"]
    if not w_units:
        return None, True
    xs, hs, swts, swls, d_turns, d_gains = [], [], [], [], [], []
    for u in w_units:
        mi = u["global_mi"]
        idx = torch.tensor(u["act_seq_pos"], device=dev, dtype=torch.long)
        xs.append(x_list[mi].index_select(0, idx))
        hs.append(h_list[mi].index_select(0, idx))
        swts.append(torch.from_numpy(u["sqrt_wt_turn"]).to(dev))
        swls.append(torch.from_numpy(u["sqrt_wt_gain"]).to(dev))
        d_turns.append(torch.from_numpy(u["donor_turns"]).to(dev))
        d_gains.append(torch.from_numpy(u["donor_gains"]).to(dev))

    x_cat = torch.cat(xs, dim=0)
    h_cat = torch.cat(hs, dim=0)
    with torch.no_grad():
        br0 = rms_norm(F.linear(h_cat, w_base), post_norm_w, norm_eps)
        t0, l0 = lhp._merge_io_turn_gain(x_cat, x_cat + br0)
        t_tube, l_tube, diag = lhp.compute_manifold_tube_targets(
            t0, l0,
            torch.cat(d_turns, dim=0),
            torch.cat(d_gains, dim=0),
            pos_spec["r_hull_turn"],
            pos_spec["r_hull_gain"],
            hull_iters=60,
        )
    all_inside = diag["tube_active_any_frac"] == 0.0
    return {
        "x": x_cat.detach(),
        "h": h_cat.detach(),
        "t_target": t_tube.detach(),
        "l_target": l_tube.detach(),
        "swt": torch.cat(swts, dim=0).detach(),
        "swl": torch.cat(swls, dim=0).detach(),
    }, all_inside


def _pack_zero_residual_fisher_on_gpu(
    member_indices: list[int],
    members_meta: list[dict[str, Any]],
    x_list: list[torch.Tensor],
    h_list: list[torch.Tensor],
    w_base: torch.Tensor,
    post_norm_w: torch.Tensor,
    norm_eps: float,
    spread_t: float,
    spread_l: float,
    stride: int,
    dev: torch.device,
) -> dict[str, torch.Tensor] | None:
    """Build pure second-order `(Turn, Gain)` Fisher pack with `r(w_base) == 0` (`Lean Section j5 + m7`)."""
    if not member_indices:
        return None
    xs, hs, swts, swls = [], [], [], []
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
    if not xs:
        return None
    x_cat = torch.cat(xs, dim=0).detach()
    h_cat = torch.cat(hs, dim=0).detach()
    with torch.no_grad():
        br0 = rms_norm(F.linear(h_cat, w_base), post_norm_w, norm_eps)
        t0, l0 = lhp._merge_io_turn_gain(x_cat, x_cat + br0)
    return {
        "x": x_cat,
        "h": h_cat,
        "t_target": t0.detach(),
        "l_target": l0.detach(),
        "swt": torch.cat(swts, dim=0).detach(),
        "swl": torch.cat(swls, dim=0).detach(),
    }


def _capture_stacked_cohort_turns_gains(
    model: Gemma4TraceModel,
    seqs: list[list[int]],
    members_meta: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Capture exact `[ans_steps..., prompt_questions...]` stacked `(turn, gain)` arrays across all 70 merges."""
    steps_tot = sum(int(m["steps"]) for m in members_meta)
    q_tot = sum(int(m["question"]) for m in members_meta)
    tot_rows = steps_tot + q_tot
    turns_out = [np.empty((tot_rows, 1536), dtype=np.float32) for _ in range(70)]
    gains_out = [np.empty((tot_rows,), dtype=np.float32) for _ in range(70)]

    ans_cur = 0
    q_cur = steps_tot
    with torch.no_grad():
        for m, toks in zip(members_meta, seqs):
            L = len(toks)
            q_len = int(m["question"])
            s_len = int(m["steps"])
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

                for pos_k, t_seq, g_seq in ((2 * l, ta, ga), (2 * l + 1, tf, gf)):
                    t_np = t_seq.float().cpu().numpy()
                    g_np = g_seq.float().cpu().numpy()
                    turns_out[pos_k][ans_cur : ans_cur + s_len] = t_np[q_len : q_len + s_len]
                    gains_out[pos_k][ans_cur : ans_cur + s_len] = g_np[q_len : q_len + s_len]
                    turns_out[pos_k][q_cur : q_cur + q_len] = t_np[:q_len]
                    gains_out[pos_k][q_cur : q_cur + q_len] = g_np[:q_len]

                c_out = b + model.third(l, b, per[:, l])
                x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out
            ans_cur += s_len
            q_cur += q_len
    return turns_out, gains_out


def train_69core_isolation_arm(
    *,
    arm_name: str,
    use_fisher: bool,
    use_pin: bool,
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    bg_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    prep: dict[str, Any],
    base_f32: dict[str, np.ndarray],
    lock_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Train one `69-core` isolation arm under `exp.evaluate_wrong_to_correct_trace_stop_signal` (`0` pass cap!)."""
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

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        stock_snapshot = {k: v.detach().clone() for k, v in model.weights.items()}

        # Pass 0 Stock Half-0 + Prose-8 canonical trace evaluation (`0a == 0.0` baseline!)
        orig_t_h0, orig_g_h0 = _capture_stacked_cohort_turns_gains(model, c60_seqs, fit_members)
        orig_t_bg, orig_g_bg = _capture_stacked_cohort_turns_gains(model, bg_seqs, bg_members)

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
            betas_c_seen: list[float] = []
            betas_bg_seen: list[float] = []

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

                # --- SUB-BLOCK `l.a` (`0a` strictly untouched for Control C1!) ---
                if l == 0:
                    with torch.no_grad():
                        a_c60 = []
                        for x in x_c60:
                            L_i = x.shape[0]
                            k0, v0 = model.keys(0, x, L_i, override=lgpu)
                            a_c60.append(x + model.attention(0, x, L_i, k0, v0, override=lgpu))
                        a_bg = []
                        for x in x_bg:
                            L_i = x.shape[0]
                            k0, v0 = model.keys(0, x, L_i, override=lgpu)
                            a_bg.append(x + model.attention(0, x, L_i, k0, v0, override=lgpu))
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

                        if use_pin:
                            def _build_pin_a(sp_fold: dict[str, Any], bg_sub: list[int]) -> QuietSubspaceFilter:
                                rows = [mix_bg[bi][4::2] for bi in bg_sub]
                                for g_mi, pos_l in sp_fold["intact_seq_pos_by_global_mi"].items():
                                    if pos_l:
                                        rows.append(mix_c60[g_mi][pos_l])
                                return QuietSubspaceFilter(torch.cat(rows, dim=0), kappa=sp_fold["kappa_in"])

                            rf_f0_a = _build_pin_a(spec_f0, bg_f0)
                            rf_f1_a = _build_pin_a(spec_f1, bg_f1)
                            rf_full_a = _build_pin_a(spec_full, bg_all)
                        else:
                            rf_f0_a = rf_f1_a = rf_full_a = IdentityRightFilter()

                        wp_full_a, inside_a = _pack_wrong_tube_on_gpu(spec_full["per_pos"][pos_a], x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, dev)
                        if not inside_a and wp_full_a is not None:
                            wp_f0_a, _ = _pack_wrong_tube_on_gpu(spec_f0["per_pos"][pos_a], x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, dev)
                            wp_f1_a, _ = _pack_wrong_tube_on_gpu(spec_f1["per_pos"][pos_a], x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, dev)
                        else:
                            wp_f0_a = wp_f1_a = None

                        if use_fisher and not inside_a:
                            cp_f0_a = _pack_zero_residual_fisher_on_gpu(spec_f0["clean_global_mis"], fit_members, x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, spec_f0["per_pos"][pos_a]["spread_t"], spec_f0["per_pos"][pos_a]["spread_l"], 8, dev)
                            cp_f1_a = _pack_zero_residual_fisher_on_gpu(spec_f1["clean_global_mis"], fit_members, x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, spec_f1["per_pos"][pos_a]["spread_t"], spec_f1["per_pos"][pos_a]["spread_l"], 8, dev)
                            cp_full_a = _pack_zero_residual_fisher_on_gpu(spec_full["clean_global_mis"], fit_members, x_c60, mix_c60, w_base_a, post_an_w, model.norm_eps, spec_full["per_pos"][pos_a]["spread_t"], spec_full["per_pos"][pos_a]["spread_l"], 8, dev)
                            bgp_f0_a = _pack_zero_residual_fisher_on_gpu(bg_f0, bg_members, x_bg, mix_bg, w_base_a, post_an_w, model.norm_eps, spec_f0["per_pos"][pos_a]["spread_t"], spec_f0["per_pos"][pos_a]["spread_l"], 6, dev)
                            bgp_f1_a = _pack_zero_residual_fisher_on_gpu(bg_f1, bg_members, x_bg, mix_bg, w_base_a, post_an_w, model.norm_eps, spec_f1["per_pos"][pos_a]["spread_t"], spec_f1["per_pos"][pos_a]["spread_l"], 6, dev)
                            bgp_full_a = _pack_zero_residual_fisher_on_gpu(bg_all, bg_members, x_bg, mix_bg, w_base_a, post_an_w, model.norm_eps, spec_full["per_pos"][pos_a]["spread_t"], spec_full["per_pos"][pos_a]["spread_l"], 6, dev)
                        else:
                            cp_f0_a = cp_f1_a = cp_full_a = bgp_f0_a = bgp_f1_a = bgp_full_a = None

                    if inside_a:
                        w_new_a, info_a = w_base_a, {"written": False}
                    else:
                        w_new_a, info_a = solve_single_core_matrix_fisher_star(
                            w_base=w_base_a, post_norm_w=post_an_w, norm_eps=model.norm_eps,
                            rfilter_f0=rf_f0_a, rfilter_f1=rf_f1_a, rfilter_full=rf_full_a,
                            w_pack_f0=wp_f0_a, w_pack_f1=wp_f1_a, w_pack_full=wp_full_a,
                            c_pack_f0=cp_f0_a, c_pack_f1=cp_f1_a, c_pack_full=cp_full_a,
                            bg_pack_f0=bgp_f0_a, bg_pack_f1=bgp_f1_a, bg_pack_full=bgp_full_a,
                            use_fisher=use_fisher, hutch_seed=10000 * pass_idx + 100 * pos_a, dev=dev,
                        )
                    del wp_full_a, wp_f0_a, wp_f1_a, cp_f0_a, cp_f1_a, cp_full_a, bgp_f0_a, bgp_f1_a, bgp_full_a

                    if info_a.get("written"):
                        ch_a = int((w_new_a != w_base_a).sum().item())
                        if ch_a > 0:
                            matrices_written += 1
                            pass_changed_values += ch_a
                            lgpu[tname_a] = w_new_a.detach()
                            model.weights[tname_a].copy_(w_new_a.detach().cpu().to(dtype=model.weights[tname_a].dtype))
                            if use_fisher:
                                betas_c_seen.append(float(info_a.get("beta_c", 0.0)))
                                betas_bg_seen.append(float(info_a.get("beta_bg", 0.0)))

                    with torch.no_grad():
                        a_c60 = [x + rms_norm(F.linear(mx, lgpu[tname_a]), post_an_w, model.norm_eps) for x, mx in zip(x_c60, mix_c60)]
                        a_bg = [x + rms_norm(F.linear(mx, lgpu[tname_a]), post_an_w, model.norm_eps) for x, mx in zip(x_bg, mix_bg)]
                    del mix_c60, mix_bg

                # --- SUB-BLOCK `l.f` (`0f..34f`) ---
                pos_f = 2 * l + 1
                tname_f = f"{p}.ffn_down.weight"
                post_fn_w = lgpu[f"{p}.post_ffw_norm.weight"]

                with torch.no_grad():
                    hid_c60: list[torch.Tensor] = []
                    for a in a_c60:
                        h_fn = rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps)
                        hid_c60.append(gelu_exact(F.linear(h_fn, lgpu[f"{p}.ffn_gate.weight"])) * F.linear(h_fn, lgpu[f"{p}.ffn_up.weight"]))

                    hid_bg: list[torch.Tensor] = []
                    for a in a_bg:
                        h_fn = rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps)
                        hid_bg.append(gelu_exact(F.linear(h_fn, lgpu[f"{p}.ffn_gate.weight"])) * F.linear(h_fn, lgpu[f"{p}.ffn_up.weight"]))

                    w_base_f = core.rounded_bf16_exact(lgpu[tname_f]).detach()

                    if use_pin:
                        def _build_pin_f(sp_fold: dict[str, Any], bg_sub: list[int]) -> QuietSubspaceFilter:
                            rows = [hid_bg[bi][4::2] for bi in bg_sub]
                            for g_mi, pos_l in sp_fold["intact_seq_pos_by_global_mi"].items():
                                if pos_l:
                                    rows.append(hid_c60[g_mi][pos_l])
                            return QuietSubspaceFilter(torch.cat(rows, dim=0), kappa=sp_fold["kappa_in"])

                        rf_f0_f = _build_pin_f(spec_f0, bg_f0)
                        rf_f1_f = _build_pin_f(spec_f1, bg_f1)
                        rf_full_f = _build_pin_f(spec_full, bg_all)
                    else:
                        rf_f0_f = rf_f1_f = rf_full_f = IdentityRightFilter()

                    wp_full_f, inside_f = _pack_wrong_tube_on_gpu(spec_full["per_pos"][pos_f], a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, dev)
                    if not inside_f and wp_full_f is not None:
                        wp_f0_f, _ = _pack_wrong_tube_on_gpu(spec_f0["per_pos"][pos_f], a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, dev)
                        wp_f1_f, _ = _pack_wrong_tube_on_gpu(spec_f1["per_pos"][pos_f], a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, dev)
                    else:
                        wp_f0_f = wp_f1_f = None

                    if use_fisher and not inside_f:
                        cp_f0_f = _pack_zero_residual_fisher_on_gpu(spec_f0["clean_global_mis"], fit_members, a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, spec_f0["per_pos"][pos_f]["spread_t"], spec_f0["per_pos"][pos_f]["spread_l"], 8, dev)
                        cp_f1_f = _pack_zero_residual_fisher_on_gpu(spec_f1["clean_global_mis"], fit_members, a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, spec_f1["per_pos"][pos_f]["spread_t"], spec_f1["per_pos"][pos_f]["spread_l"], 8, dev)
                        cp_full_f = _pack_zero_residual_fisher_on_gpu(spec_full["clean_global_mis"], fit_members, a_c60, hid_c60, w_base_f, post_fn_w, model.norm_eps, spec_full["per_pos"][pos_f]["spread_t"], spec_full["per_pos"][pos_f]["spread_l"], 8, dev)
                        bgp_f0_f = _pack_zero_residual_fisher_on_gpu(bg_f0, bg_members, a_bg, hid_bg, w_base_f, post_fn_w, model.norm_eps, spec_f0["per_pos"][pos_f]["spread_t"], spec_f0["per_pos"][pos_f]["spread_l"], 6, dev)
                        bgp_f1_f = _pack_zero_residual_fisher_on_gpu(bg_f1, bg_members, a_bg, hid_bg, w_base_f, post_fn_w, model.norm_eps, spec_f1["per_pos"][pos_f]["spread_t"], spec_f1["per_pos"][pos_f]["spread_l"], 6, dev)
                        bgp_full_f = _pack_zero_residual_fisher_on_gpu(bg_all, bg_members, a_bg, hid_bg, w_base_f, post_fn_w, model.norm_eps, spec_full["per_pos"][pos_f]["spread_t"], spec_full["per_pos"][pos_f]["spread_l"], 6, dev)
                    else:
                        cp_f0_f = cp_f1_f = cp_full_f = bgp_f0_f = bgp_f1_f = bgp_full_f = None

                if inside_f:
                    w_new_f, info_f = w_base_f, {"written": False}
                else:
                    w_new_f, info_f = solve_single_core_matrix_fisher_star(
                        w_base=w_base_f, post_norm_w=post_fn_w, norm_eps=model.norm_eps,
                        rfilter_f0=rf_f0_f, rfilter_f1=rf_f1_f, rfilter_full=rf_full_f,
                        w_pack_f0=wp_f0_f, w_pack_f1=wp_f1_f, w_pack_full=wp_full_f,
                        c_pack_f0=cp_f0_f, c_pack_f1=cp_f1_f, c_pack_full=cp_full_f,
                        bg_pack_f0=bgp_f0_f, bg_pack_f1=bgp_f1_f, bg_pack_full=bgp_full_f,
                        use_fisher=use_fisher, hutch_seed=10000 * pass_idx + 100 * pos_f, dev=dev,
                    )
                del wp_full_f, wp_f0_f, wp_f1_f, cp_f0_f, cp_f1_f, cp_full_f, bgp_f0_f, bgp_f1_f, bgp_full_f

                if info_f.get("written"):
                    ch_f = int((w_new_f != w_base_f).sum().item())
                    if ch_f > 0:
                        matrices_written += 1
                        pass_changed_values += ch_f
                        lgpu[tname_f] = w_new_f.detach()
                        model.weights[tname_f].copy_(w_new_f.detach().cpu().to(dtype=model.weights[tname_f].dtype))
                        if use_fisher:
                            betas_c_seen.append(float(info_f.get("beta_c", 0.0)))
                            betas_bg_seen.append(float(info_f.get("beta_bg", 0.0)))

                cur_vram = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
                if cur_vram > peak_vram_gib:
                    peak_vram_gib = cur_vram

                with torch.no_grad():
                    next_x_c60 = []
                    for i, (a, hid) in enumerate(zip(a_c60, hid_c60)):
                        b = a + rms_norm(F.linear(hid, lgpu[tname_f]), post_fn_w, model.norm_eps)
                        c_out = b + model.third(l, b, per_c60_cpu[i][:, l].to(dev), override=lgpu)
                        next_x_c60.append(c_out * lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else c_out)
                    x_c60 = next_x_c60

                    next_x_bg = []
                    for i, (a, hid) in enumerate(zip(a_bg, hid_bg)):
                        b = a + rms_norm(F.linear(hid, lgpu[tname_f]), post_fn_w, model.norm_eps)
                        c_out = b + model.third(l, b, per_bg_cpu[i][:, l].to(dev), override=lgpu)
                        next_x_bg.append(c_out * lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else c_out)
                    x_bg = next_x_bg
                    del a_c60, a_bg, hid_c60, hid_bg, lgpu

            del x_c60, x_bg, per_c60_cpu, per_bg_cpu, kc_c60, kc_bg
            torch.cuda.empty_cache()

            # Evaluate EXACT canonical project Half-0 + Prose-8 trace stop signal (`exp.evaluate_wrong_to_correct_trace_stop_signal`)!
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
            print(
                f"  [{arm_name:28s}] Pass {pass_idx} ({dt_pass:5.1f}s, VRAM={peak_vram_gib:.2f}GiB) | "
                f"wr={matrices_written:2d}/69 | dist_to_C={cur_dist:.4f} (init={init_dist:.4f}, closed={100*stop_sig['true_distance_closed_fraction']:+.2f}%) | "
                f"in_res={int(round(69*stop_sig['fraction_of_diverging_blocks_inside_correct_resolution']))}/69 | "
                f"right={step_sum['median_right_step_rms']:.4f} bg={step_sum['median_bg_step_rms']:.4f} | stop={stop_sig['stop_reason']}",
                flush=True,
            )
            pass_history.append({
                "pass": pass_idx,
                "elapsed_s": round(dt_pass, 2),
                "matrices_written": matrices_written,
                "pass_changed_values": pass_changed_values,
                "median_beta_c": round(float(np.median(betas_c_seen)), 4) if betas_c_seen else 0.0,
                "median_beta_bg": round(float(np.median(betas_bg_seen)), 4) if betas_bg_seen else 0.0,
                "distance_to_correct_answer_trace": round(cur_dist, 6),
                "distance_to_original_wrong_trace": round(float(step_sum["mean_distance_to_original_wrong_trace"]), 6),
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
                    assert name.endswith(".attn_output.weight") or name.endswith(".ffn_down.weight"), f"Scope leak: {name}"
                    assert not name.startswith("blk.0.attn_"), f"Control C1 violation: {name}"
                    total_changed += ch
                    rn = float(torch.linalg.norm(diff.double()).item() / max(torch.linalg.norm(w0.double()).item(), 1e-12))
                    rel_norms.append(rn)
                    trained_deltas[name] = diff.numpy().astype(np.float32)

        core70_sha = compute_core70_bf16_digest(tensors_meta, order, base_f32, trained_deltas)
        del model, stock_snapshot, best_weights_cpu, orig_t_h0, orig_g_h0, orig_t_bg, orig_g_bg
        gc.collect()
        torch.cuda.empty_cache()

    return trained_deltas, {
        "arm_name": arm_name,
        "use_fisher": use_fisher,
        "use_pin": use_pin,
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "passes_executed": pass_idx,
        "selected_best_pass": best_pass,
        "stop_reason": final_stop_reason,
        "initial_distance_to_correct_trace": round(init_dist, 6),
        "selected_distance_to_correct_trace": round(best_dist, 6),
        "selected_true_distance_closed_pct": round(100.0 * (1.0 - best_dist / max(init_dist, 1e-12)), 2),
        "matrices_modified_of_69": len(trained_deltas),
        "total_bf16_entries_changed": total_changed,
        "median_rel_dw_pct": round(100.0 * float(np.median(rel_norms)) if rel_norms else 0.0, 4),
        "max_rel_dw_pct": round(100.0 * float(np.max(rel_norms)) if rel_norms else 0.0, 4),
        "core70_bf16_sha256": core70_sha,
        "passes": pass_history,
    }


def evaluate_unseen_half1_consistent_manifold_tube(
    trained_deltas_by_arm: dict[str, dict[str, np.ndarray]],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    unseen_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    prep: dict[str, Any],
    lock_path: Path,
) -> dict[str, Any]:
    """Evaluate Unseen `Clean-60-v2` Half 1 on identical tokens (`0a == 0.0`) using ONLY Stock Half 0's localizer
    and Stock Half 0's matched clean donor `(Turn, Gain)` manifold tube (`ZERO` Half-1 evaluation labels read in target!).
    """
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

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        stock_snap = {k: v.detach().clone() for k, v in model.weights.items()}

        orig_t_h0_l, orig_g_h0_l = _capture_stacked_cohort_turns_gains(model, fit_seqs, fit_members)
        t_h0_steps = np.stack([orig_t_h0_l[k][:steps_fit] for k in range(70)], axis=1)
        g_h0_steps = np.stack([orig_g_h0_l[k][:steps_fit] for k in range(70)], axis=1)
        del orig_t_h0_l, orig_g_h0_l

        orig_t_u_l, orig_g_u_l = _capture_stacked_cohort_turns_gains(model, unseen_seqs, unseen_members)
        t_u_stock = np.stack([orig_t_u_l[k][:steps_u] for k in range(70)], axis=1)
        g_u_stock = np.stack([orig_g_u_l[k][:steps_u] for k in range(70)], axis=1)
        q_u_stock_t = [orig_t_u_l[k][steps_u:] for k in range(70)]
        del orig_t_u_l, orig_g_u_l

        # Out-of-sample Half-1 scoring (`ZERO` Half-1 labels read in localizer or donor assignment!)
        loc_u = core.score_external_steps_with_localizer(t_h0_steps, fit_counts, fit_correct, t_u_stock, unseen_counts, device=dev)
        offs_u = loc_u["eval_offsets"]
        gam_u = loc_u["gamma_all"]
        donors_fit = loc_u["donor_fit_rows"]  # Always indices into Stock Half-0 `C_clean`!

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
        act_donors_h0 = donors_fit[act_rows]  # (N_act_u, 15) indices into Stock Half-0 C!

        out_eval: dict[str, Any] = {}
        for arm_name, d_map in trained_deltas_by_arm.items():
            with torch.no_grad():
                for k_n, v_s in stock_snap.items():
                    model.weights[k_n].copy_(v_s)
                for k_n, d_np in d_map.items():
                    w_b = core.rounded_bf16_exact(stock_snap[k_n].to(dev, dtype=torch.float32) + torch.from_numpy(d_np).to(dev, dtype=torch.float32))
                    model.weights[k_n].copy_(w_b.cpu().to(dtype=model.weights[k_n].dtype))

            arm_t_u_l, arm_g_u_l = _capture_stacked_cohort_turns_gains(model, unseen_seqs, unseen_members)
            t_u_arm = np.stack([arm_t_u_l[k][:steps_u] for k in range(70)], axis=1)
            g_u_arm = np.stack([arm_g_u_l[k][:steps_u] for k in range(70)], axis=1)
            q_u_arm_t = [arm_t_u_l[k][steps_u:] for k in range(70)]
            del arm_t_u_l, arm_g_u_l

            c1_turn = float(np.max(np.abs(t_u_arm[:, 0, :] - t_u_stock[:, 0, :])))
            c1_gain = float(np.max(np.abs(g_u_arm[:, 0] - g_u_stock[:, 0])))
            assert c1_turn == 0.0 and c1_gain == 0.0, f"Control C1 failed on {arm_name}: {c1_turn}, {c1_gain}"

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

                    # Exact `(Turn, Gain)` training-tube excess closure (`r_hull_turn, r_hull_gain` from Half 0!):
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
            ev = out_eval[arm_name]
            print(
                f"  [Unseen H1: {arm_name:34s}] C1=0.0 | pos={ev['unseen_half1_positive_hull_blocks_of_69']}/69 | "
                f"hull_closed={ev['unseen_half1_median_hull_sq_err_closed_pct']:+.2f}% (tube_exc={ev['unseen_half1_median_tube_excess_closed_pct']:+.2f}%, "
                f"mean_don={ev['unseen_half1_median_donor_mean_sq_err_closed_pct']:+.2f}%) | "
                f"act={med_act:.4f} pre={med_pre:.4f} right={med_rig:.4f} prm={med_prm:.4f} | sel(act/right)={ev['unseen_half1_selectivity_active_over_right_x']:.2f}x",
                flush=True,
            )

        del model, stock_snap, t_h0_steps, g_h0_steps, t_u_stock, g_u_stock
        gc.collect()
        torch.cuda.empty_cache()
    return out_eval


def cross_whiten_symbolic_z23_against_clean60_and_prose8(
    sym_z23: dict[str, np.ndarray],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    bg_members: list[dict[str, Any]],
    kappa_in: float,
    lock_path: Path,
) -> dict[str, np.ndarray]:
    """Cross-whiten standalone Symbolic Half-0 `Z23` (`13a, 13f, 19a, 20a, 21a`) against `Clean-60-v2` Half-0 + `Prose-8` inputs (`Theorem m6`)!"""
    dev = torch.device("cuda:0")
    active_toks: set[int] = set()
    seqs: list[list[int]] = []
    for m in list(fit_members[:12]) + list(bg_members):
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        seqs.append(s)

    target_layers = {13, 19, 20, 21}
    out_sym: dict[str, np.ndarray] = {}
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        with torch.no_grad():
            xs = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in seqs]
            pers_cpu = [model.per_layer_input(x0, s).cpu() for x0, s in zip(xs, seqs)]
            kcs: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(seqs))]

            for l in range(22):
                p = f"blk.{l}"
                n_hd = model.head_width(l)
                lgpu = {
                    e.name: model.w(e.name)
                    for e in model.entries
                    if e.name in model.weights and e.name.startswith(f"{p}.")
                }
                a_list, mix_rows = [], []
                for i, x in enumerate(xs):
                    L_i = x.shape[0]
                    if l < model.keys_from:
                        kl, vl = model.keys(l, x, L_i, override=lgpu)
                        if l in (13, 14):
                            kcs[i][l] = (kl, vl)
                    else:
                        kl, vl = kcs[i][model.keys_of(l)]
                    cos_r, sin_r = model.rotation(l, L_i)
                    h_an = rms_norm(x, lgpu[f"{p}.attn_norm.weight"], model.norm_eps)
                    qp = F.linear(h_an, lgpu[f"{p}.attn_q.weight"]).view(L_i, model.heads, n_hd)
                    q = apply_rope(rms_norm(qp, lgpu[f"{p}.attn_q_norm.weight"], model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                    sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                    mx = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd)
                    a_list.append(x + rms_norm(F.linear(mx, lgpu[f"{p}.attn_output.weight"]), lgpu[f"{p}.post_attention_norm.weight"], model.norm_eps))
                    if l in target_layers:
                        mix_rows.append(mx[4::3])

                t_a = f"{p}.attn_output.weight"
                if t_a in sym_z23:
                    qf_a = QuietSubspaceFilter(torch.cat(mix_rows, dim=0), kappa=kappa_in)
                    dw_t = torch.from_numpy(sym_z23[t_a]).to(dev, dtype=torch.float32)
                    out_sym[t_a] = qf_a.apply_right(dw_t).cpu().numpy().astype(np.float32)

                next_xs, hid_rows = [], []
                for i, a in enumerate(a_list):
                    h_fn = rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps)
                    hid = gelu_exact(F.linear(h_fn, lgpu[f"{p}.ffn_gate.weight"])) * F.linear(h_fn, lgpu[f"{p}.ffn_up.weight"])
                    if l == 13:
                        hid_rows.append(hid[4::3])
                    b = a + rms_norm(F.linear(hid, lgpu[f"{p}.ffn_down.weight"]), lgpu[f"{p}.post_ffw_norm.weight"], model.norm_eps)
                    c_out = b + model.third(l, b, pers_cpu[i][:, l].to(dev), override=lgpu)
                    next_xs.append(c_out * lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else c_out)

                t_f = f"{p}.ffn_down.weight"
                if t_f in sym_z23:
                    qf_f = QuietSubspaceFilter(torch.cat(hid_rows, dim=0), kappa=kappa_in)
                    dw_f = torch.from_numpy(sym_z23[t_f]).to(dev, dtype=torch.float32)
                    out_sym[t_f] = qf_f.apply_right(dw_f).cpu().numpy().astype(np.float32)

                xs = next_xs
                del a_list, mix_rows, hid_rows, lgpu

        del model, xs, pers_cpu, kcs
        gc.collect()
        torch.cuda.empty_cache()
    return out_sym


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "carbon_test6_fisher_star_69core_results.json"
    t_start = time.monotonic()

    clean_dir = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2"
    base_mp = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass"
    manifest = json.loads((clean_dir / "clean-60-v2-half0-baseline-sha256.json").read_text())
    bdir = base_mp / "baseline"
    assert sha256_file(bdir / "index.json") == manifest["index_sha256"]
    for nm, digest in manifest["files_sha256"].items():
        assert sha256_file(bdir / nm) == digest, f"SHA mismatch on {nm}"

    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
    decl_mp = json.loads((base_mp / "declaration.json").read_text())
    members_c60, index_c60 = exp.load_cohort(decl_mp)
    fit_members, unseen_members = exp.split_halves(members_c60)
    bg_members = json.loads((clean_dir / "background-anchor-8.json").read_text())
    order = list(exp.matrices(index_c60["layers"]))
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")

    print("1. Reading 70 core BF16 matrices from ORIGINAL_MODEL...", flush=True)
    base_f32: dict[str, np.ndarray] = {}
    for _, layer_i, kind_i in order:
        tn = tensor_name_for_pos(layer_i, kind_i)
        base_f32[tn] = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tn])
    stock_core70_sha = compute_core70_bf16_digest(tensors_meta, order, base_f32, {})

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        prep = prepare_strict_fold_isolated_half0(fit_members, bg_members, order, bdir, torch.device("cuda:0"))

    print("\n=== 2. 1-Variable Isolation Training Ladder on `Clean-60-v2` Half 0 + `Prose-8` (`ZERO` Symbolic Prompts!) ===", flush=True)
    deltas_t1, meta_t1 = train_69core_isolation_arm(
        arm_name="tube69_target_only", use_fisher=False, use_pin=False,
        tensors_meta=tensors_meta, architecture=architecture,
        fit_members=fit_members, bg_members=bg_members, order=order, prep=prep, base_f32=base_f32, lock_path=lock_path,
    )
    deltas_t2, meta_t2 = train_69core_isolation_arm(
        arm_name="tube69_clean_prose8_fisher", use_fisher=True, use_pin=False,
        tensors_meta=tensors_meta, architecture=architecture,
        fit_members=fit_members, bg_members=bg_members, order=order, prep=prep, base_f32=base_f32, lock_path=lock_path,
    )
    deltas_t3, meta_t3 = train_69core_isolation_arm(
        arm_name="fisher_star_69core", use_fisher=True, use_pin=True,
        tensors_meta=tensors_meta, architecture=architecture,
        fit_members=fit_members, bg_members=bg_members, order=order, prep=prep, base_f32=base_f32, lock_path=lock_path,
    )

    print("\n=== 3. Zero-Retraining Cross-Whitened Additive Composition (`fisher_star_69core` + `sym_z23_xwhite`) ===", flush=True)
    sym_z23_raw = build_clean_symbolic_z23_delta(tensors_meta, base_f32)
    sym_z23_xw = cross_whiten_symbolic_z23_against_clean60_and_prose8(
        sym_z23_raw, tensors_meta, architecture, fit_members, bg_members, prep["spec_full"]["kappa_in"], lock_path
    )
    deltas_comp = dict(deltas_t3)
    for tname, d_sym in sym_z23_xw.items():
        if tname in deltas_comp:
            deltas_comp[tname] = (deltas_comp[tname].astype(np.float64) + d_sym.astype(np.float64)).astype(np.float32)
        else:
            deltas_comp[tname] = d_sym
    comp_core70_sha = compute_core70_bf16_digest(tensors_meta, order, base_f32, deltas_comp)

    arms_map = {
        "tube69_target_only": deltas_t1,
        "tube69_clean_prose8_fisher": deltas_t2,
        "fisher_star_69core": deltas_t3,
        "composed_fisher_star_69_plus_sym_z23": deltas_comp,
    }

    print("\n=== 4. Out-of-Sample Unseen `Clean-60-v2` Half-1 Identical-Token Trace Eval (`0a == 0.0`, Half-0 Clean Tube!) ===", flush=True)
    unseen_h1 = evaluate_unseen_half1_consistent_manifold_tube(
        arms_map, tensors_meta, architecture, fit_members, unseen_members, order, prep, lock_path
    )

    print("\n=== 5. Live `memfd` 90-Prompt Evaluation (With Byte-Verified `core70_bf16_sha256` & 12-Pair Partner Audit!) ===", flush=True)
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

    expected_shas = {
        "tube69_target_only": meta_t1["core70_bf16_sha256"],
        "tube69_clean_prose8_fisher": meta_t2["core70_bf16_sha256"],
        "fisher_star_69core": meta_t3["core70_bf16_sha256"],
        "composed_fisher_star_69_plus_sym_z23": comp_core70_sha,
    }

    live_arms_out: dict[str, Any] = {}
    touched: set[str] = set()
    try:
        for arm_id, d_map in arms_map.items():
            with lock_path.open("a+") as lock_fd:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                t_a = time.monotonic()
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                memfd_sha = verify_memfd_core70_bf16_digest(mem_fd, tensors_meta, order)
                assert memfd_sha == expected_shas[arm_id], f"memfd SHA mismatch on {arm_id}: {memfd_sha} != {expected_shas[arm_id]}"
                res_90 = eval_90_prompts_preserving_all_case_ids(
                    sym_h1_cases, p2_panel, dna_arith_cases, cond_30_cases,
                    stock_sym_task_ids, stock_sym_op_ids, stock_p2_ids, stock_arith_ids,
                    mem_arg, (mem_fd,), env, f"ct6-{arm_id}", only_cond_30=False,
                )
                dt = time.monotonic() - t_a

            strict_audit = audit_symbolic_12_pairs_and_cond30_strict(res_90)
            sym_s = res_90["symbolic_unseen_half1"]
            p12 = strict_audit["symbolic_12_pairs"]
            p2_a = res_90["physics_p2_dollar_safe_audit"]
            dna_s = res_90["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]
            ari_s = res_90["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]
            ari_tr = res_90["dna_and_arith"]["arith3d_transitions_vs_stock"]
            c30_st = strict_audit["cond30_strict_audit"]
            print(
                f"  [{arm_id:36s}] ({dt:5.1f}s, SHA-ok) | "
                f"SymH1: {sym_s['task_exact']:2d}/24 (k={len(sym_s['task_transitions_vs_stock']['kept_ids'])} "
                f"n={len(sym_s['task_transitions_vs_stock']['new_ids'])} l={len(sym_s['task_transitions_vs_stock']['lost_ids'])}; "
                f"pairs_both={p12['both_tasks_right_of_12']}/12, dom={p12['by_domain_8_each']['runner']['task']}/"
                f"{p12['by_domain_8_each']['volume']['task']}/{p12['by_domain_8_each']['vessel']['task']}) | "
                f"P2={p2_a['dollar_safe_exact_of_16']:2d}/16 (k={p2_a['kept_of_8']} n={p2_a['new_of_8']} l={p2_a['lost_of_8']}) | "
                f"DNA={dna_s['exact']}/10 | Arith3D={ari_s['exact']}/10 (k={len(ari_tr['kept_ids'])} n={len(ari_tr['new_ids'])} l={len(ari_tr['lost_ids'])}) | "
                f"Cond30: end_rule={c30_st['ended_with_rule_of_30']}/30 full={c30_st['full_exact_answers_of_30']}/30 fam={c30_st['whole_families_exact_of_6']}/6",
                flush=True,
            )
            live_arms_out[arm_id] = {
                "elapsed_s": round(dt, 2),
                "verified_memfd_core70_bf16_sha256": memfd_sha,
                "write_info": w_info,
                "round3b_strict_partner_and_family_audit": strict_audit,
                **res_90,
            }
    finally:
        os.close(mem_fd)

    doc_out = {
        "experiment": "carbon_test6_fisher_star_69core",
        "purpose": "Post-Round-3B clean 1-variable isolation of 69-core (Turn, Gain) manifold tube, Clean+Prose8 Fisher, right-hand P_in (ZERO Symbolic prompts), and cross-whitened additive composition",
        "stock_core70_bf16_sha256": stock_core70_sha,
        "parameter_provenance": prep["parameter_provenance"],
        "training_arms": {
            "tube69_target_only": meta_t1,
            "tube69_clean_prose8_fisher": meta_t2,
            "fisher_star_69core": meta_t3,
            "composed_fisher_star_69_plus_sym_z23": {
                "core70_bf16_sha256": comp_core70_sha,
                "symbolic_matrices_composed": sorted(sym_z23_xw.keys()),
            },
        },
        "unseen_clean60_half1_identical_token_traces": unseen_h1,
        "live_generation_arms": live_arms_out,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
    }
    out_path.write_text(json.dumps(doc_out, indent=2) + "\n")
    print(f"\nCompleted Carbon Test 6 -> {out_path} in {doc_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
