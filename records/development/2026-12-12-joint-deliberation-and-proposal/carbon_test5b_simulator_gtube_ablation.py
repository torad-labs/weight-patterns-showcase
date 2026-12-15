#!/usr/bin/env python3
"""Carbon Test 5B (Round 3A CPU-Only) — Strict 1-Variable 5-Seed BF16 Simulator Ablations (`Theorems m8a vs m8b`).

Leaves `simulate_influence_organization.py` and `simulate_influence_organization_results.json` 100% untouched
(preserving `challenger_test2_bindings.json` SHA-256 provenance), while directly answering all four simulator
critiques from `Round 2B` (`challenger_test2.md` §1 & §7) across ALL 5 seeds (`41..45`) at matched budget (`3` passes,
`1` GN solve per block, identical line-search grid):

  1. 1-Variable Target Ablation (`soft_blended_Pout` [`Theorem m8a`] vs `unfiltered_idempotent_gtube` [`P_out = I`, `Theorem m8b`]):
     - Holds scope (`0` PLE, `0` 1D norms, co-adapted matrices), right-hand `P_in`, isotropic ridge, `3` passes, and
       line search 100% identical; changes ONLY the target & left filter from `g_blend` + `P_out` to `g_tube` (`P_out = I`).
  2. 1-Variable Regularization Ablation (`jacobi_diag_H` vs `isotropic_ridge`):
     - Holds `g_tube` (`P_out = I`), `P_in`, scope, and `3` passes 100% identical; changes ONLY `(H + lam * ref * I)` to
       un-floored Jacobi `(H + lam * diag(H))`, logging exact `||Theta||_F` and `||dW||_F`.
  3. 1-Variable Scope Ablation (`6_core_wo_wdown_only` vs `17_coadapted_all_matrices`):
     - Holds `g_tube` (`P_out = I`), `P_in`, isotropic ridge, and `3` passes 100% identical; changes ONLY movable matrix scope.
  4. Complete `2x2` Multi-Capability Composition Across ALL 5 Seeds (`41..45`):
     - Reports `Stock`, `Cap A standalone`, `Cap B standalone` (which `Round 2A` omitted!), and `Composed A + B` in BF16,
       with every per-seed row (`41..45`) and exact 5-seed mean retained.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

OUT_DIR = Path("records/development/2026-12-12-joint-deliberation-and-proposal")
sys.path.insert(0, str(OUT_DIR))

from simulate_influence_organization import (
    TwoStageSharedKVWorld,
    bf16_rne,
    compute_block_quiet_projectors,
    compute_clean_rel_loo_radius,
    evaluate_model_on_world,
    proj_convex_hull_batch_np,
)


def train_controlled_1var(
    world: TwoStageSharedKVWorld,
    fit_w: dict[str, torch.Tensor],
    fit_c: dict[str, torch.Tensor],
    oracle_for_clean: dict[str, torch.Tensor],
    unlabeled_bg: dict[str, torch.Tensor],
    *,
    scope: str,           # `"coadapted_matrices"` or `"core_wo_wdown"`
    target_mode: str,     # `"idempotent_gtube_Pout_I"` or `"soft_blended_Pout"`
    ridge_mode: str,      # `"isotropic"` or `"jacobi_unfloored"`
    n_passes: int = 3,
    rel_ridge_in: float = 0.004,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    w_cur = {k: v.clone() for k, v in world.stock.items()}
    with torch.no_grad():
        clean_outs = world.forward_batch(oracle_for_clean, fit_c["X0"], fit_c["toks"])

    w_intact_5 = fit_w["X0"][:, [0, 1, 2, 1, 2], :]
    w_toks_5 = fit_w["toks"][:, [0, 1, 2, 1, 2]]
    c_intact_5 = fit_c["X0"][:, [0, 1, 2, 1, 2], :]
    c_toks_5 = fit_c["toks"][:, [0, 1, 2, 1, 2]]
    stay_X0 = torch.cat([unlabeled_bg["X0"], w_intact_5, c_intact_5], dim=0)
    stay_toks = torch.cat([unlabeled_bg["toks"], w_toks_5, c_toks_5], dim=0)

    max_theta_norm = 0.0
    max_dw_norm = 0.0

    for _pass in range(n_passes):
        for l in range(3):
            p = f"b{l}"
            if scope == "core_wo_wdown":
                pnames = [f"{p}.wo", f"{p}.wdown"]
            elif scope == "coadapted_matrices":
                pnames = [
                    k for k in w_cur
                    if k.startswith(f"{p}.")
                    and not any(s in k for s in ("ple_gate", "ple_proj", "post_ple", "post_an", "post_fn"))
                ]
            else:
                raise ValueError(scope)

            with torch.no_grad():
                cur_w_outs = world.forward_batch(w_cur, fit_w["X0"], fit_w["toks"])[l]
                stock_w_outs_l = world.forward_batch(world.stock, fit_w["X0"], fit_w["toks"])[l]
                c_act = clean_outs[l][:, 3, :].numpy()
                c_pre = clean_outs[l][:, 2, :].numpy()
                c_rel_donors = c_act - c_pre

                w_ctx = (fit_w["X0"][:, 3, :] - fit_w["X0"][:, 2, :]).numpy()
                c_ctx = (fit_c["X0"][:, 3, :] - fit_c["X0"][:, 2, :]).numpy()
                d2_ctx = ((w_ctx[:, None, :] - c_ctx[None, :, :]) ** 2).sum(axis=-1)
                knn_idx = np.argsort(d2_ctx, axis=1)[:, :4]

                quiet_projs = compute_block_quiet_projectors(world, w_cur, l, stay_X0, stay_toks, rel_ridge=rel_ridge_in)
                P_out_t = quiet_projs["__P_out_disc__"]
                P_out_np = P_out_t.numpy()

                w_pre_np = cur_w_outs[:, 2, :].numpy()
                w_rel_cur = cur_w_outs[:, 3, :].numpy() - w_pre_np
                w_rel_stock = (stock_w_outs_l[:, 3, :] - stock_w_outs_l[:, 2, :]).numpy()

                rel_goal_np = np.empty_like(w_rel_cur)
                if target_mode == "idempotent_gtube_Pout_I":
                    # Exact Convex-Hull Projection + Unfiltered Idempotent LOO Dead-Zone Tube (`P_out = I`, `Theorems j1-j3, m8b`)!
                    r_loo = 0.50 * compute_clean_rel_loo_radius(c_rel_donors)
                    for wi in range(w_rel_cur.shape[0]):
                        p_hull = proj_convex_hull_batch_np(c_rel_donors[knn_idx[wi]], w_rel_cur[wi : wi + 1])[0]
                        diff = w_rel_cur[wi] - p_hull
                        dn = float(np.linalg.norm(diff))
                        rel_goal_np[wi] = w_rel_cur[wi] if dn <= r_loo else (p_hull + (r_loo / dn) * diff)
                elif target_mode == "soft_blended_Pout":
                    I_minus_P = np.eye(P_out_np.shape[0], dtype=np.float64) - P_out_np
                    r_loo = 0.50 * compute_clean_rel_loo_radius(c_rel_donors @ P_out_np.T)
                    for wi in range(w_rel_cur.shape[0]):
                        p_hull = proj_convex_hull_batch_np(c_rel_donors[knn_idx[wi]], w_rel_cur[wi : wi + 1])[0]
                        p_disc = p_hull @ P_out_np
                        cur_disc = w_rel_cur[wi] @ P_out_np
                        diff_d = cur_disc - p_disc
                        dn = float(np.linalg.norm(diff_d))
                        goal_disc = cur_disc if dn <= r_loo else (p_disc + (r_loo / dn) * diff_d)
                        rel_goal_np[wi] = (w_rel_stock[wi] @ I_minus_P) + goal_disc
                else:
                    raise ValueError(target_mode)

                rel_goal_t = torch.from_numpy(rel_goal_np)

            w_base_det = {k: v.detach().clone() for k, v in w_cur.items()}
            theta_zero = {k: (torch.zeros_like(v) if k in pnames else v.detach().clone()) for k, v in w_cur.items()}

            def _delta_from_theta(k_name: str, th: torch.Tensor, qp: dict[str, torch.Tensor] = quiet_projs, po: torch.Tensor = P_out_t) -> torch.Tensor:
                d_right = th @ qp[k_name]
                if target_mode == "soft_blended_Pout" and k_name.endswith((".wo", ".wdown")):
                    return po @ d_right
                return d_right

            def _loss_fn(theta_lv: dict[str, torch.Tensor], li: int = l, rg: torch.Tensor = rel_goal_t, wb: dict[str, torch.Tensor] = w_base_det, pn: list[str] = pnames) -> torch.Tensor:
                eff_w = dict(wb)
                for k in pn:
                    eff_w[k] = wb[k] + _delta_from_theta(k, theta_lv[k])
                ow = world.forward_batch(eff_w, fit_w["X0"], fit_w["toks"])[li]
                return ((ow[:, 3, :] - ow[:, 2, :]) - rg).reshape(-1)

            leaves_th = {k: theta_zero[k].detach().clone().requires_grad_(k in pnames) for k in theta_zero}
            rw = _loss_fn(leaves_th)
            base_l = float((rw.detach() ** 2).sum().item())
            if base_l <= 1e-10:
                continue

            t_shapes = [leaves_th[k].shape for k in pnames]
            t_sizes = [leaves_th[k].numel() for k in pnames]
            t_tot = sum(t_sizes)
            t_leaves = [leaves_th[k] for k in pnames]
            rows_j = []
            for idx in range(rw.numel()):
                grads = torch.autograd.grad(rw[idx], t_leaves, retain_graph=(idx < rw.numel() - 1), allow_unused=True)
                rows_j.append(
                    torch.cat([torch.zeros(sz, dtype=torch.float64) if gr is None else gr.reshape(-1) for gr, sz in zip(grads, t_sizes)])
                )
            Jw = torch.stack(rows_j, dim=0)
            rw_d = rw.detach()
            H = Jw.T @ Jw
            g_th = Jw.T @ rw_d

            if ridge_mode == "isotropic":
                ref_curv = max(float(torch.quantile(torch.diagonal(H), 0.85).item()), 1e-6)
                R_mat = ref_curv * torch.eye(t_tot, dtype=torch.float64)
            elif ridge_mode == "jacobi_unfloored":
                diag_raw = torch.diagonal(H).clamp_min(1e-18)
                R_mat = torch.diag(diag_raw)
            else:
                raise ValueError(ridge_mode)

            best_cand = None
            best_lv = base_l
            for lam_th in (0.08, 0.30, 1.00):
                step_th = -torch.linalg.solve(H + lam_th * R_mat, g_th)
                th_n = float(torch.linalg.norm(step_th).item())
                max_theta_norm = max(max_theta_norm, th_n)
                dw_sq = 0.0
                off = 0
                for k, shp, sz in zip(pnames, t_shapes, t_sizes):
                    d_k = _delta_from_theta(k, step_th[off : off + sz].view(shp))
                    dw_sq += float((d_k * d_k).sum().item())
                    off += sz
                max_dw_norm = max(max_dw_norm, float(np.sqrt(dw_sq)))

                for alpha in (1.0, 0.5, 0.25, 0.125):
                    cand_w = {k: v.clone() for k, v in w_cur.items()}
                    off = 0
                    for k, shp, sz in zip(pnames, t_shapes, t_sizes):
                        d_th = step_th[off : off + sz].view(shp)
                        cand_w[k] = bf16_rne(w_cur[k] + alpha * _delta_from_theta(k, d_th))
                        off += sz
                    with torch.no_grad():
                        ow_c = world.forward_batch(cand_w, fit_w["X0"], fit_w["toks"])[l]
                        lv_c = float((((ow_c[:, 3, :] - ow_c[:, 2, :]) - rel_goal_t) ** 2).sum().item())
                    if lv_c < best_lv:
                        best_lv = lv_c
                        best_cand = cand_w
                        break
                if best_cand is not None and best_lv < 0.70 * base_l:
                    break
            if best_cand is not None:
                w_cur = best_cand

    return w_cur, {"max_theta_norm": round(max_theta_norm, 4), "max_dw_norm": round(max_dw_norm, 4)}


def main() -> None:
    t0 = time.monotonic()
    seeds = [41, 42, 43, 44, 45]
    arm_keys = [
        "stock",
        "1var_soft_blended_Pout_coadapted_A",
        "1var_idempotent_gtube_PoutI_coadapted_A",
        "1var_jacobi_unfloored_gtube_coadapted_A",
        "1var_idempotent_gtube_PoutI_6core_A",
        "standalone_gtube_coadapted_B",
        "composed_gtube_A_plus_B_bf16",
    ]
    per_seed: dict[str, Any] = {}
    agg: dict[str, list[dict[str, float]]] = {ak: [] for ak in arm_keys}
    norm_stats: dict[str, list[dict[str, float]]] = {ak: [] for ak in arm_keys if ak not in ("stock", "composed_gtube_A_plus_B_bf16")}

    for sd in seeds:
        world = TwoStageSharedKVWorld(seed=sd)
        fit_w_A = world.sample_dataset("capA", 14, seen_tokens=True, seed_offset=1)
        fit_w_A["toks"][:, 3] = fit_w_A["toks"][:, 3] % 6
        fit_c_A = world.sample_dataset("capA", 14, seen_tokens=True, seed_offset=2)
        fit_c_A["toks"][:, 3] = 6 + (fit_c_A["toks"][:, 3] % 6)

        fit_w_B = world.sample_dataset("capB", 14, seen_tokens=True, seed_offset=3)
        fit_c_B = world.sample_dataset("capB", 14, seen_tokens=True, seed_offset=4)

        bg_1 = world.sample_dataset("bg_arith", 20, seen_tokens=True, seed_offset=5)
        bg_2 = world.sample_dataset("capB", 16, seen_tokens=True, seed_offset=6)
        bg_for_A = {"X0": torch.cat([bg_1["X0"], bg_2["X0"]], dim=0), "toks": torch.cat([bg_1["toks"], bg_2["toks"]], dim=0)}
        bg_3 = world.sample_dataset("capA", 16, seen_tokens=True, seed_offset=7)
        bg_for_B = {"X0": torch.cat([bg_1["X0"], bg_3["X0"]], dim=0), "toks": torch.cat([bg_1["toks"], bg_3["toks"]], dim=0)}

        unseen_A = world.sample_dataset("capA", 24, seen_tokens=False, seed_offset=11)
        unseen_B = world.sample_dataset("capB", 24, seen_tokens=False, seed_offset=12)
        unseen_bg = world.sample_dataset("bg_arith", 24, seen_tokens=False, seed_offset=13)

        w_blend_A, ns_blend = train_controlled_1var(
            world, fit_w_A, fit_c_A, world.oracle_A, bg_for_A,
            scope="coadapted_matrices", target_mode="soft_blended_Pout", ridge_mode="isotropic", n_passes=3,
        )
        w_gtube_A, ns_gtube_A = train_controlled_1var(
            world, fit_w_A, fit_c_A, world.oracle_A, bg_for_A,
            scope="coadapted_matrices", target_mode="idempotent_gtube_Pout_I", ridge_mode="isotropic", n_passes=3,
        )
        w_jacobi_A, ns_jacobi = train_controlled_1var(
            world, fit_w_A, fit_c_A, world.oracle_A, bg_for_A,
            scope="coadapted_matrices", target_mode="idempotent_gtube_Pout_I", ridge_mode="jacobi_unfloored", n_passes=3,
        )
        w_core_A, ns_core = train_controlled_1var(
            world, fit_w_A, fit_c_A, world.oracle_A, bg_for_A,
            scope="core_wo_wdown", target_mode="idempotent_gtube_Pout_I", ridge_mode="isotropic", n_passes=3,
        )
        w_gtube_B, ns_gtube_B = train_controlled_1var(
            world, fit_w_B, fit_c_B, world.oracle_B, bg_for_B,
            scope="coadapted_matrices", target_mode="idempotent_gtube_Pout_I", ridge_mode="isotropic", n_passes=3,
        )
        w_comp_AB = {
            k: bf16_rne(world.stock[k] + (w_gtube_A[k] - world.stock[k]) + (w_gtube_B[k] - world.stock[k]))
            for k in world.stock
        }

        seed_map = {
            "stock": evaluate_model_on_world(world, world.stock, unseen_A, unseen_B, unseen_bg),
            "1var_soft_blended_Pout_coadapted_A": {**evaluate_model_on_world(world, w_blend_A, unseen_A, unseen_B, unseen_bg), **ns_blend},
            "1var_idempotent_gtube_PoutI_coadapted_A": {**evaluate_model_on_world(world, w_gtube_A, unseen_A, unseen_B, unseen_bg), **ns_gtube_A},
            "1var_jacobi_unfloored_gtube_coadapted_A": {**evaluate_model_on_world(world, w_jacobi_A, unseen_A, unseen_B, unseen_bg), **ns_jacobi},
            "1var_idempotent_gtube_PoutI_6core_A": {**evaluate_model_on_world(world, w_core_A, unseen_A, unseen_B, unseen_bg), **ns_core},
            "standalone_gtube_coadapted_B": {**evaluate_model_on_world(world, w_gtube_B, unseen_A, unseen_B, unseen_bg), **ns_gtube_B},
            "composed_gtube_A_plus_B_bf16": evaluate_model_on_world(world, w_comp_AB, unseen_A, unseen_B, unseen_bg),
        }
        per_seed[str(sd)] = seed_map
        for ak in arm_keys:
            agg[ak].append(seed_map[ak])
        for ak, ns in (
            ("1var_soft_blended_Pout_coadapted_A", ns_blend),
            ("1var_idempotent_gtube_PoutI_coadapted_A", ns_gtube_A),
            ("1var_jacobi_unfloored_gtube_coadapted_A", ns_jacobi),
            ("1var_idempotent_gtube_PoutI_6core_A", ns_core),
            ("standalone_gtube_coadapted_B", ns_gtube_B),
        ):
            norm_stats[ak].append(ns)

    mean_5seed: dict[str, Any] = {}
    metric_keys = [
        "unseen_capA_rel_closure_pct",
        "unseen_capA_functional_acc_pct",
        "unseen_capB_rel_closure_pct",
        "unseen_capB_functional_acc_pct",
        "unseen_bg_rms_drift",
        "unseen_bg_survival_pct",
    ]
    for ak in arm_keys:
        row = {mk: round(float(np.mean([d[mk] for d in agg[ak]])), 2) for mk in metric_keys}
        if ak in norm_stats:
            row["mean_max_theta_norm"] = round(float(np.mean([d["max_theta_norm"] for d in norm_stats[ak]])), 2)
            row["mean_max_dw_norm"] = round(float(np.mean([d["max_dw_norm"] for d in norm_stats[ak]])), 4)
        mean_5seed[ak] = row
        print(
            f"  [{ak:40s}] CapA_clos={row['unseen_capA_rel_closure_pct']:+6.2f}% (acc={row['unseen_capA_functional_acc_pct']:5.2f}%) | "
            f"CapB_clos={row['unseen_capB_rel_closure_pct']:+6.2f}% (acc={row['unseen_capB_functional_acc_pct']:5.2f}%) | "
            f"BgDrift={row['unseen_bg_rms_drift']:.4f} (BgSurv={row['unseen_bg_survival_pct']:5.2f}%)",
            flush=True,
        )

    out_p = OUT_DIR / "carbon_test5b_simulator_gtube_ablation.json"
    out_p.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.monotonic() - t0, 2),
                "seeds": seeds,
                "fixed_budget_passes": 3,
                "mean_5_seeds": mean_5seed,
                "per_seed": per_seed,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved -> {out_p} in {time.monotonic() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
