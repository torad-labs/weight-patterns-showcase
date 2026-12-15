#!/usr/bin/env python3
"""Fixed Turn-Space (`(T_k, L_k)` + Exact Moore-Penrose `J_rms_norm^+` Pseudoinverse) Companion
for `Arm V4a_fixed` (`O`-Only: Pure-Stock `13..19 O` Zero-DZ `(T, L)` Convex-Hull Tube + `Retain`
`20..26 W_O` Unblock, `0` `W_Q`, `0` `FFN`) and `Arm V4b_fixed` (`+ Residual Re-Linearized 13..26 W_Q`).

Fixes the unit mismatch in `run_v_subspace_unblocking_and_coupling.py:solve_pure_stock_13to19_zero_dz_tube`
where `turn-attention-{l}.f32` (unit-vector turn `T_l = a_hat - x_hat`) was scaled by `exp(L)*sqrt(D)`
and compared against full residual `a_l` (`||a_l|| ~ 1500`). Here:
  1. Live `(T_sel, L_sel)` at active diverging Wrong steps is projected directly onto the 15 spotless
     `Clean-60-v2` donor `(T_clean, L_clean)` convex hull + LOO resolution ball in exact `(T, L)` units.
  2. `(dT_target, dL_target)` maps via the exact tangent differential `da = ||a|| ((I - a_hat a_hat^T) dT + dL a_hat)`
     and the exact minimum-norm Moore-Penrose pseudoinverse of `rms_norm(rs, post_w)` (`y^T dy_perp = 0`,
     zero radial nullspace blowup) to `drs_target`.
  3. Reuses `/workspace/v_subspace_out/samecard_cache/samecard_stock_150.json` and merges `V4a_fixed`
     and `V4b_fixed` cleanly into `v_subspace_results.json`, `v_subspace_cross90_responses.json`,
     and `v_subspace_ord30_responses.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_v_subspace_unblocking_and_coupling as base  # noqa: E402

g4 = base.g4
exp = base.exp
iopath = base.iopath


@torch.no_grad()
def solve_pure_stock_13to19_exact_turn_gain_tube(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    cov_pres: dict[str, np.ndarray],
    ridge_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Exact `(T_k, L_k)` Turn+Gain Convex-Hull + LOO Resolution-Ball Tube Solver on Pure Stock `13..19 O`."""
    idx_doc = json.loads((base.STOCK_H0_BASELINE / "index.json").read_text())
    member_by_id = {m["id"]: m for m in fit_members}
    ordered_members = [member_by_id[mid] for mid in idx_doc["members"]]

    step_counts = [len(m["recorded"]) for m in ordered_members]
    correct_mask = np.array([bool(m["correct"]) for m in ordered_members], dtype=bool)
    n_merges = len(idx_doc["matrices"])
    total_rows = int(idx_doc["matrices"][0]["rows"])

    resp_slices: list[tuple[int, int]] = []
    off = 0
    for m in ordered_members:
        q = len(m["tokens"]) - 1
        st = len(m["recorded"])
        resp_slices.append((off + q, off + q + st))
        off += q + st
    assert off == total_rows, f"Row mismatch {off} != {total_rows}"

    n_resp = sum(step_counts)
    turns_70 = np.empty((n_resp, n_merges, model.width), dtype=np.float32)
    gains_early: dict[int, np.ndarray] = {}
    for k_idx, m_info in enumerate(idx_doc["matrices"]):
        kind_s = m_info["kind"]
        l_idx = int(m_info["layer"])
        tf = np.fromfile(base.STOCK_H0_BASELINE / f"turn-{kind_s}-{l_idx}.f32", dtype=np.float32).reshape(total_rows, model.width)
        cur = 0
        for s0, s1 in resp_slices:
            turns_70[cur : cur + (s1 - s0), k_idx, :] = tf[s0:s1]
            cur += (s1 - s0)
        if kind_s == "attention" and l_idx in base.EARLY_ROUTING_LAYERS:
            gf = np.fromfile(base.STOCK_H0_BASELINE / f"gain-{kind_s}-{l_idx}.f32", dtype=np.float32)
            g_resp = np.empty(n_resp, dtype=np.float32)
            cur = 0
            for s0, s1 in resp_slices:
                g_resp[cur : cur + (s1 - s0)] = gf[s0:s1]
                cur += (s1 - s0)
            gains_early[l_idx] = g_resp

    loc = iopath.localize_cohort_steps(turns_70, step_counts, correct_mask, device=model.device)
    gamma = loc["gamma"]
    donors = loc["donor_global_rows"]
    offsets = loc["offsets"]
    w_m = loc["w_m"]

    active_rows = np.where(gamma > 0.0)[0]
    row_to_wfold = np.zeros(len(active_rows), dtype=np.int64)
    for ai, r_glob in enumerate(active_rows):
        for w_ord, wi in enumerate(w_m):
            if offsets[wi][0] <= r_glob < offsets[wi][1]:
                row_to_wfold[ai] = w_ord % 2
                break

    ovr_gpu: dict[str, torch.Tensor] = {}
    out_arrays: dict[str, np.ndarray] = {}
    layer_meta: list[dict[str, Any]] = []
    sqrt_d = math.sqrt(float(model.width))
    d_float = float(model.width)

    for l in base.EARLY_ROUTING_LAYERS:
        k_pos = 2 * l
        tname = f"blk.{l}.attn_output.weight"
        wo_stock = model.w(tname).detach().cpu().numpy().astype(np.float64)
        post_w = model.w(f"blk.{l}.post_attention_norm.weight").detach()
        d_in = wo_stock.shape[1]

        c_turns_l = torch.as_tensor(turns_70[:, k_pos, :], device=model.device, dtype=torch.float32)
        c_gains_l = torch.as_tensor(gains_early[l], device=model.device, dtype=torch.float32)[:, None]
        c_tl_all = torch.cat([c_turns_l, c_gains_l], dim=-1)  # [N_resp, 1537]

        v_act_list = []
        delta_raw_list = []
        w_weights = []
        inside_count = 0
        total_act = 0

        for wi in w_m:
            sw, ew = offsets[wi]
            rel_act = [r - sw for r in range(sw, ew) if gamma[r] > 0.0]
            if not rel_act:
                continue
            glob_act = [sw + r for r in rel_act]
            m = ordered_members[wi]
            q_off = len(m["tokens"]) - 1
            seq_positions = [q_off + r for r in rel_act]
            max_p = max(seq_positions)
            full_seq = ([int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]])[: max_p + 1]
            length = len(full_seq)
            pos_t = torch.tensor(seq_positions, dtype=torch.long, device=model.device)

            x = model.rows("token_embd.weight", full_seq, ovr_gpu) * sqrt_d
            per = model.per_layer_input(x, full_seq, ovr_gpu)
            cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for ll in range(l + 1):
                if ll < model.keys_from:
                    cache[ll] = model.keys(ll, x, length, ovr_gpu)
                kk, vv = cache[model.keys_of(ll)]
                if ll < l:
                    aa = x + model.attention(ll, x, length, kk, vv, ovr_gpu)
                    bb = aa + model.feed_forward(ll, aa, ovr_gpu)
                    cc = bb + model.third(ll, bb, per[:, ll], ovr_gpu)
                    x = cc * model.w(f"blk.{ll}.layer_output_scale.weight", ovr_gpu)
                else:
                    p = f"blk.{ll}"
                    n_hd = model.head_width(ll)
                    cos, sin = model.rotation(ll, length)
                    h = g4.rms_norm(x, model.w(f"{p}.attn_norm.weight", ovr_gpu), model.norm_eps)
                    qp = F.linear(h, model.w(f"{p}.attn_q.weight", ovr_gpu)).view(length, model.heads, n_hd)
                    qq = g4.apply_rope(
                        g4.rms_norm(qp, model.w(f"{p}.attn_q_norm.weight", ovr_gpu), model.norm_eps),
                        cos[:, None, :], sin[:, None, :],
                    )
                    sc_m = torch.einsum("thd,sd->hts", qq, kk).masked_fill(
                        model.causal_mask(ll, length)[None, :, :], float("-inf")
                    )
                    pr = torch.softmax(sc_m, dim=-1)
                    vm = torch.einsum("hts,sd->thd", pr, vv).reshape(length, model.heads * n_hd)
                    vm_sel = vm.index_select(0, pos_t)
                    x_sel = x.index_select(0, pos_t)
                    rs_sel = F.linear(vm_sel, model.w(tname, ovr_gpu))
                    u_sel = g4.rms_norm(rs_sel, post_w, model.norm_eps)
                    a_sel = x_sel + u_sel

                    # Exact live (T_sel, L_sel) observable:
                    x_norm = torch.linalg.vector_norm(x_sel, dim=-1, keepdim=True).clamp_min(1e-12)
                    a_norm = torch.linalg.vector_norm(a_sel, dim=-1, keepdim=True).clamp_min(1e-12)
                    x_hat = x_sel / x_norm
                    a_hat = a_sel / a_norm
                    t_sel = a_hat - x_hat
                    l_sel = torch.log(a_norm) - torch.log(x_norm)
                    z_sel = torch.cat([t_sel, l_sel], dim=-1)  # [B, 1537]

                    d_rows = torch.as_tensor(donors[glob_act], device=model.device, dtype=torch.long)
                    don_tl = c_tl_all[d_rows]  # [B, 15, 1537]

                    b_sz, n_don, _ = don_tl.shape
                    w_hull = torch.full((b_sz, n_don), 1.0 / float(n_don), device=model.device, dtype=torch.float32)
                    proj_tl = torch.einsum("bn,bnd->bd", w_hull, don_tl)
                    for _ in range(25):
                        diff = proj_tl[:, None, :] - z_sel[:, None, :]
                        grad_w = (diff * don_tl).sum(-1)
                        best_j = torch.argmin(grad_w, dim=1)
                        e_j = F.one_hot(best_j, num_classes=n_don).float()
                        d_vec = don_tl[torch.arange(b_sz, device=model.device), best_j] - proj_tl
                        num = ((proj_tl - z_sel) * (-d_vec)).sum(-1)
                        den = (d_vec * d_vec).sum(-1).clamp_min(1e-12)
                        step_fw = (num / den).clamp(0.0, 1.0)[:, None]
                        w_hull = (1.0 - step_fw) * w_hull + step_fw * e_j
                        proj_tl = torch.einsum("bn,bnd->bd", w_hull, don_tl)

                    dmat = torch.cdist(don_tl, don_tl) + torch.eye(n_don, device=model.device)[None, :, :] * 1e9
                    r_loo = dmat.min(dim=-1).values.median(dim=-1).values
                    gap_tl = proj_tl - z_sel
                    gap_norm = torch.linalg.vector_norm(gap_tl, dim=-1).clamp_min(1e-12)
                    inside_count += int((gap_norm <= r_loo).sum().item())
                    total_act += int(b_sz)
                    shrink_tube = ((gap_norm - r_loo).clamp_min(0.0) / gap_norm)[:, None]
                    dz_target = shrink_tube * gap_tl
                    dt_target = dz_target[:, : model.width]
                    dl_target = dz_target[:, model.width :]

                    # Exact tangent pullback (dT, dL) -> da_target = du_target (fixed x_sel):
                    dt_perp = dt_target - (dt_target * a_hat).sum(-1, keepdim=True) * a_hat
                    da_target = a_norm * (dt_perp + dl_target * a_hat)

                    # Exact Moore-Penrose pseudoinverse of J_rms_norm(rs_sel, post_w) (0 radial nullspace blowup!):
                    rms_rs = torch.sqrt(rs_sel.pow(2).mean(-1, keepdim=True) + model.norm_eps)
                    y_unit = rs_sel / rms_rs  # y_unit^T y_unit == D
                    pw_safe = post_w[None, :].abs().clamp_min(0.1) * torch.sign(post_w[None, :] + 1e-12)
                    dy_raw = da_target / pw_safe
                    dy_perp = dy_raw - ((y_unit * dy_raw).sum(-1, keepdim=True) / d_float) * y_unit
                    drs_target = rms_rs * dy_perp

                    v_act_list.append(vm_sel.cpu().numpy().astype(np.float64))
                    delta_raw_list.append(drs_target.cpu().numpy().astype(np.float64))
                    w_weights.append(gamma[glob_act])

        v_all = np.concatenate(v_act_list, axis=0)
        dr_all = np.concatenate(delta_raw_list, axis=0)
        gw_all = np.concatenate(w_weights, axis=0)
        sig_int = cov_pres[tname]

        tr_w = max(float(np.trace((v_all.T * gw_all) @ v_all / max(np.sum(gw_all), 1e-9))) / float(d_in), 1e-12)
        tr_int = max(float(np.trace(sig_int)) / float(d_in), 1e-12)
        beta_int = tr_w / tr_int

        f0 = row_to_wfold == 0
        f1 = ~f0
        best_lam = ridge_grid[-1]
        best_cv = float("inf")
        for lam in ridge_grid:
            cv_err = 0.0
            for tr_m, va_m in ((f0, f1), (f1, f0)):
                vt = v_all[tr_m]
                dt = dr_all[tr_m]
                wt = gw_all[tr_m]
                ws = max(float(np.sum(wt)), 1e-9)
                g_tr = ((vt.T * wt) @ vt) / ws + beta_int * sig_int + (lam * tr_w) * np.eye(d_in)
                rhs_tr = ((dt.T * wt) @ vt) / ws
                dw_tr = np.linalg.solve(g_tr.T, rhs_tr.T).T
                pred_va = v_all[va_m] @ dw_tr.T
                wv = gw_all[va_m]
                cv_err += float(np.sum(wv[:, None] * ((pred_va - dr_all[va_m]) ** 2))) / max(float(np.sum(wv)), 1e-9)
            if cv_err < best_cv:
                best_cv = cv_err
                best_lam = lam

        ws_full = max(float(np.sum(gw_all)), 1e-9)
        g_full = ((v_all.T * gw_all) @ v_all) / ws_full + beta_int * sig_int + (best_lam * tr_w) * np.eye(d_in)
        rhs_full = ((dr_all.T * gw_all) @ v_all) / ws_full
        dw_best = np.linalg.solve(g_full.T, rhs_full.T).T

        _, dec = g4._bf16_round_u2_numpy((wo_stock + dw_best).astype(np.float32))
        rel_pct = 100.0 * float(np.linalg.norm(dec - wo_stock) / max(np.linalg.norm(wo_stock), 1e-12))
        out_arrays[tname] = dec
        ovr_gpu[tname] = torch.from_numpy(dec).to(device=model.device, dtype=torch.float32)
        layer_meta.append(dict(
            layer=l, tensor=tname, best_lam=best_lam, cv_err=round(best_cv, 5),
            rel_dw_pct=round(rel_pct, 4), inside_tube_steps=f"{inside_count}/{total_act}",
        ))
        print(
            f"  [Arm V4_fixed Stage-1 13..19 Exact (T,L) Tube] {tname}: lam={best_lam} "
            f"rel_dW={rel_pct:.4f}% inside={inside_count}/{total_act}",
            flush=True,
        )

    return out_arrays, layer_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/v_subspace_out")
    args = ap.parse_args()
    out_dir = Path(args.out)
    t0 = time.monotonic()

    tensors = json.loads(base.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(base.ARCH.read_text(encoding="utf-8"))
    decl_ref = json.loads(
        (base.ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz/declaration.json").read_text(encoding="utf-8")
    )
    members, _ = exp.load_cohort(decl_ref)
    fit_members, unseen_members = exp.split_halves(members)

    cohort_raw = json.loads(base.COHORT.read_text(encoding="utf-8"))
    cohort_rows = cohort_raw["selected_60"] if isinstance(cohort_raw, dict) else cohort_raw
    cohort_by_id = {r["id"]: r for r in cohort_rows}
    unseen_h1_cases = [
        dict(
            id=m["id"],
            cohort_correct=bool(m["correct"]),
            prompt=cohort_by_id[m["id"]]["prompt"],
            max_tokens=768,
            expected={
                **cohort_by_id[m["id"]]["expected"],
                "descentGainJ": 10.0 * float(cohort_by_id[m["id"]]["parameters"]["m"]) * float(cohort_by_id[m["id"]]["parameters"]["drop"]),
            },
        )
        for m in unseen_members
    ]
    cross90_cases = json.loads((base.SHARED_DIR / "cross90_cases.json").read_text(encoding="utf-8"))
    ord30_cases = json.loads((base.SHARED_DIR / "ord30_cases.json").read_text(encoding="utf-8"))
    bg8_docs = json.loads(base.BG_ANCHOR_8.read_text(encoding="utf-8"))

    tok_plus, tok_minus, half0_sites = base.find_half0_sites(fit_members)
    tok_set = {tok_plus, tok_minus}
    for m in fit_members:
        tok_set.update(int(t) for t in m["tokens"])
        tok_set.update(int(t) for t in m["recorded"])
    for bg in bg8_docs:
        tok_set.update(int(t) for t in bg["tokens"])
        tok_set.update(int(t) for t in bg["recorded"])

    print("[V4_fixed 1/3] Loading Stock Gemma 4 E2B & All-Intact V-Covariances (13..26)...", flush=True)
    model = g4.Gemma4TraceModel(base.ORIGINAL_MODEL, tensors, architecture, sorted(tok_set), device="cuda", resident_on_device=True)
    out_norm_arr = g4._decode_gguf_tensor(model.model_path, model.entry_by_name["output_norm.weight"])
    out_norm_w = torch.from_numpy(out_norm_arr).to(device=model.device, dtype=torch.float32)
    scale34_name = f"blk.{model.layers - 1}.layer_output_scale.weight"
    scale34 = (
        float(g4._decode_gguf_tensor(model.model_path, model.entry_by_name[scale34_name])[0])
        if scale34_name in model.entry_by_name
        else 1.0
    )
    w_logit_diff = (model.rows("token_embd.weight", [tok_plus])[0] - model.rows("token_embd.weight", [tok_minus])[0]).detach().clone()
    u_cap = (w_logit_diff / torch.linalg.vector_norm(w_logit_diff).clamp_min(1e-12)).detach()

    cov_pres_init, _, _ = base.accumulate_all_intact_covariances(
        model, fit_members, half0_sites, bg8_docs, layers=base.EARLY_ROUTING_LAYERS, override=None
    )

    print("[V4_fixed 2/3] Solving Exact (T, L) Turn+Gain 13..19 O Tube + Retain 20..26 W_O (V4a_fixed) + Residual 13..26 W_Q (V4b_fixed)...", flush=True)
    early_13to19_arrays, early_13to19_meta = solve_pure_stock_13to19_exact_turn_gain_tube(
        model, fit_members, cov_pres_init
    )
    ovr_13to19 = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in early_13to19_arrays.items()}
    _, cov_20to26_after_13to19, _ = base.accumulate_all_intact_covariances(
        model, fit_members, half0_sites, bg8_docs, layers=base.LATE_UNBLOCK_LAYERS, override=ovr_13to19
    )
    _, arm_v4a_fixed_arrays, arm_v4a_unblock_meta = base.solve_arm_v1_zero_and_retain_blocker_unblock(
        model, fit_members, half0_sites, cov_20to26_after_13to19, u_cap, out_norm_w, scale34,
        layers_scope=base.LATE_UNBLOCK_LAYERS, override=ovr_13to19, tag_prefix="ArmV4a_fixed_Late20to26O",
    )
    ovr_v4a = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in arm_v4a_fixed_arrays.items()}
    cov_wq_after_v4a, _, _ = base.accumulate_all_intact_covariances(
        model, fit_members, half0_sites, bg8_docs, layers=base.ACTIVE_LAYERS, override=ovr_v4a
    )
    wq_13to26_specs = [(f"blk.{l}.attn_q.weight", "wq", l) for l in base.ACTIVE_LAYERS]
    arm_v4b_fixed_arrays, arm_v4b_wq_meta = base.run_relinearized_gauss_newton(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        wq_13to26_specs, cov_wq_after_v4a, init_arrays_f32=arm_v4a_fixed_arrays,
        arm_tag="ArmV4b_fixed_Residual_WQ13to26_over_V4a",
    )

    entries_by_name = dict(model.entry_by_name)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("[V4_fixed 3/3] Evaluating V4a_fixed & V4b_fixed on 150-Prompt Battery...", flush=True)
    scratch_gguf = Path("/workspace/scratch_v4_fixed.gguf")
    shutil.copy2(base.ORIGINAL_MODEL, scratch_gguf)
    touched: set[str] = set()

    res_doc = json.loads((out_dir / "v_subspace_results.json").read_text())
    c90_doc = json.loads((out_dir / "v_subspace_cross90_responses.json").read_text())
    ord_doc = json.loads((out_dir / "v_subspace_ord30_responses.json").read_text())

    try:
        for arm_name, arr_dict in (
            ("armV4a_fixed_O_Only_TurnTube13to19O_plus_Retain20to26O", arm_v4a_fixed_arrays),
            ("armV4b_fixed_TurnTube13to19O_Retain20to26O_plus_residual_WQ13to26", arm_v4b_fixed_arrays),
        ):
            touched = base.patch_scratch_gguf(scratch_gguf, entries_by_name, arr_dict, touched)
            h1_r, c90_r, ord_r = base.evaluate_gguf_on_150_panel(
                out_dir, scratch_gguf, arm_name, unseen_h1_cases, cross90_cases, ord30_cases
            )
            res_doc["clean60_unseen_h1"][arm_name] = h1_r
            c90_doc[arm_name] = c90_r
            ord_doc[arm_name] = ord_r
    finally:
        scratch_gguf.unlink(missing_ok=True)

    res_doc["armV4a_fixed_stage1a_13to19_turn_tube"] = early_13to19_meta
    res_doc["armV4a_fixed_stage1b_late20to26_retain_unblock"] = arm_v4a_unblock_meta
    res_doc["armV4b_fixed_stage2_residual_relinearized_wq13to26"] = arm_v4b_wq_meta
    res_doc["v4_fixed_seconds"] = round(time.monotonic() - t0, 2)

    base.save(out_dir / "v_subspace_results.json", res_doc)
    base.save(out_dir / "v_subspace_cross90_responses.json", c90_doc)
    base.save(out_dir / "v_subspace_ord30_responses.json", ord_doc)
    print(f"[V4_fixed ALL DONE] Merged V4a_fixed & V4b_fixed in {res_doc['v4_fixed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
