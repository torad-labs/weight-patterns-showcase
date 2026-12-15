#!/usr/bin/env python3
"""Stage 3B — Coordinate-Free Intra-Trajectory `dir_op` Refinement on Fit Half 0 (`0` Half-1 access).

Replaces cross-entity donor vector averaging (which suffered operand-subspace rotation cancellation across
`Ada`/`Atlas`/`Argos` and diluted across ~200 prose tokens) with the exact coordinate-free, entity-invariant
intra-trajectory operational differentiation gradient inside `L24-27` (`24a, 24f, 25a, 25f, 26a, 26f, 27a, 27f`,
where `-cos(T_perp(Op2), T_perp(Op3))` achieved `AUROC = 0.90 - 1.00` on Half 0!):

  For each trajectory `i` in Fit Half 0 and each step `t` in the localized Move-3 commit window `[t_op3 - 3 .. t_op3 + 3]`:
    `J_op(W_k) = -cos(T_{perp 0a}(t_op2), T_{perp 0a}(t; W_k))`
    `dJ_op / dT(t) = -(1 / ||T_perp(t)||) * (u_2 - cos(u_2, u_3) * u_3)` (projected via `P_{perp 0a}`)

  - `+alpha_op * dir_op`: pushes Move 3's operational turn orthogonally AWAY from that same trajectory's Move 2 turn
    (enhancing operation differentiation in each trajectory's own entity subspace!).
  - `-alpha_op * dir_op`: pulls Move 3's operational turn collinearly ONTO that same trajectory's Move 2 turn
    (collapsing operation differentiation!).
  - Preconditioned via Clean-Fisher `Sigma_stay^{-1}` across `Prompt + Move 1 + Move 2 + t_Op4` so Move 1-2 and
    Temporal State Selection (`t_Op4`) stay anchored.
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
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, gelu_exact, rms_norm
from pipeline.weight_edit.io_influence_path import MergeIO

OUT_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(OUT_DIR))
from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import (
    copy_stock_to_memfd,
    locate_events_v2,
    run_panel_on_model,
    summarize_2x2,
    write_tensors_to_memfd,
)


def solve_coordinate_free_op_directions(
    model: Gemma4TraceModel,
    fit_records: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    dev = model.device
    valid = [
        r for r in fit_records
        if r["scores"]["ended"]
        and min(r["events"]["op1"], r["events"]["op2"], r["events"]["op3"], r["events"]["op4"]) >= 0
    ]
    omega_op_layers = (24, 25, 26, 27)
    t0a_all = []
    seq_caches = []

    with torch.no_grad():
        for rec in valid:
            toks = rec["full_seq"]
            L = len(toks)
            p0 = rec["p_len"] - 1
            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            k_cache = {}
            s_entry: dict[str, Any] = {"ev": rec["events"], "scores": rec["scores"], "op_io": {}}

            for l in range(model.layers):
                if l < model.keys_from:
                    k_cache[l] = model.keys(l, x, L)
                k, v = k_cache[model.keys_of(l)]
                p = f"blk.{l}"
                n = model.head_width(l)
                cos_r, sin_r = model.rotation(l, L)
                h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                q_proj = F.linear(h_an, model.w(f"{p}.attn_q.weight")).view(L, model.heads, n)
                from pipeline.weight_edit.gemma4_trace_graph import apply_rope
                q = apply_rope(rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                scores = torch.einsum("thd,sd->hts", q, k).masked_fill(model.causal_mask(l, L)[None, :, :], float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                mixed = torch.einsum("hts,sd->thd", probs, v).reshape(L, model.heads * n)
                a = x + rms_norm(F.linear(mixed, model.w(f"{p}.attn_output.weight")), model.w(f"{p}.post_attention_norm.weight"), model.norm_eps)

                if l == 0:
                    uin = x[p0:].double() / torch.linalg.vector_norm(x[p0:].double(), dim=-1, keepdim=True).clamp_min(1e-12)
                    uout = a[p0:].double() / torch.linalg.vector_norm(a[p0:].double(), dim=-1, keepdim=True).clamp_min(1e-12)
                    t0a_all.append((uout - uin).cpu().numpy())

                h_fn = rms_norm(a, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
                hidden = gelu_exact(F.linear(h_fn, model.w(f"{p}.ffn_gate.weight"))) * F.linear(h_fn, model.w(f"{p}.ffn_up.weight"))
                b = a + rms_norm(F.linear(hidden, model.w(f"{p}.ffn_down.weight")), model.w(f"{p}.post_ffw_norm.weight"), model.norm_eps)

                if l in omega_op_layers:
                    s_entry["op_io"][f"{l}a"] = {"x_in": mixed[p0:].detach().cpu(), "h_pre": x[p0:].detach().cpu()}
                    s_entry["op_io"][f"{l}f"] = {"x_in": hidden[p0:].detach().cpu(), "h_pre": a[p0:].detach().cpu()}

                c_out = b + model.third(l, b, per[:, l])
                x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out

            seq_caches.append(s_entry)

    # Fit unlabeled `0a` subspace basis `U_0a` (so `P_{perp 0a} = I - U_0a U_0a^T` is an exact symmetric projector in R^1536!)
    X0 = np.concatenate(t0a_all, axis=0)
    X0c = X0 - X0.mean(axis=0, keepdims=True)
    D = X0c.shape[1]
    cov0 = (X0c.T @ X0c) / float(X0c.shape[0])
    lam0 = float(np.trace(cov0)) / float(D)
    # Ridge shrinkage projector in R^D: `P_0a = cov0 @ (cov0 + lam0 I)^{-1}`, `P_perp = I - P_0a = lam0 (cov0 + lam0 I)^{-1}`!
    P_perp = lam0 * np.linalg.inv(cov0 + max(lam0, 1e-18) * np.eye(D))  # (1536, 1536) symmetric PSD!

    dir_op_rel: dict[str, np.ndarray] = {}
    stats: dict[str, Any] = {}

    for l in omega_op_layers:
        for k_sub, part, norm_part in (("a", "attn_output", "post_attention_norm"), ("f", "ffn_down", "post_ffw_norm")):
            mkey = f"{l}{k_sub}"
            tname = f"blk.{l}.{part}.weight"
            W_mat = model.w(tname).detach()
            g_vec = model.w(f"blk.{l}.{norm_part}.weight").detach()

            x_list, h_list, offsets = [], [], []
            c_off = 0
            for s in seq_caches:
                xr = s["op_io"][mkey]["x_in"]
                hr = s["op_io"][mkey]["h_pre"]
                x_list.append(xr)
                h_list.append(hr)
                offsets.append((c_off, c_off + xr.shape[0]))
                c_off += xr.shape[0]

            X_in = torch.cat(x_list, dim=0).to(dev, dtype=torch.float32)
            H_pre = torch.cat(h_list, dim=0).to(dev, dtype=torch.float32)
            Y_lin = F.linear(X_in, W_mat)
            mio = MergeIO(Y_lin, H_pre, g_vec)
            h_unit = H_pre / H_pre.norm(dim=1, keepdim=True).clamp_min(1e-12)
            T_cur = (mio.to - h_unit).detach().cpu().numpy().astype(np.float64)
            T_perp = (T_cur - T_cur.mean(axis=0, keepdims=True)) @ P_perp  # (N_tot, 1536)

            v_perp = np.zeros((X_in.shape[0], model.width), dtype=np.float32)
            stay_mask = []
            cos_ok, cos_err = [], []
            n_active = 0

            for ri, s in enumerate(seq_caches):
                s0, s1 = offsets[ri]
                n_r = s1 - s0
                ev = s["ev"]
                t2 = ev["op2"]
                t3 = ev["op3"]
                u2 = T_perp[s0 + t2]
                n2 = float(np.linalg.norm(u2))
                if n2 < 1e-12:
                    continue
                u2_hat = u2 / n2

                c_at_ev = float(np.dot(u2_hat, T_perp[s0 + t3] / max(float(np.linalg.norm(T_perp[s0 + t3])), 1e-12)))
                (cos_ok if s["scores"]["op_ok"] else cos_err).append(c_at_ev)

                # Localized Move-3 state-commit window `[t3 - 3 .. t3 + 4]` AND `Final Order` `[fin_eq - 1 .. fin_eq + 4]`
                win_m3 = set(range(max(t2 + 5, t3 - 3), min(n_r, t3 + 5)))
                if ev["fin_eq"] > 0:
                    win_m3 |= set(range(max(t2 + 5, ev["fin_eq"] - 1), min(ev["op4"], ev["fin_eq"] + 5)))

                wt_seq = 2.0 if (not s["scores"]["op_ok"]) else 0.75
                for t_rel in range(n_r):
                    if t_rel in win_m3:
                        u3 = T_perp[s0 + t_rel]
                        n3 = float(np.linalg.norm(u3))
                        if n3 > 1e-12:
                            u3_hat = u3 / n3
                            c23 = float(np.dot(u2_hat, u3_hat))
                            # Exact gradient of `-cos(u2, P_perp T_3)` wrt `T_3`!
                            g_u3 = -(u2_hat - c23 * u3_hat) / n3
                            w_tok = 2.5 if (t_rel == t3) else 1.0
                            v_perp[s0 + t_rel] = (wt_seq * w_tok * (g_u3 @ P_perp)).astype(np.float32)
                            n_active += 1
                    elif (t_rel <= t2 + 4) or (t_rel >= ev["op4"]):
                        stay_mask.append(s0 + t_rel)

            v_perp_t = torch.from_numpy(v_perp).to(dev, dtype=torch.float32)
            v_para_t = torch.zeros(X_in.shape[0], device=dev, dtype=torch.float32)
            grad_dy = mio.adjoint_both(v_perp_t, v_para_t)
            G_w = (grad_dy.T @ X_in) / float(max(1, n_active))

            X_stay = X_in[stay_mask]
            a2_stay = (mio.ratio[stay_mask, 0] ** 2)
            a2_stay = a2_stay / a2_stay.mean().clamp_min(1e-12)
            X_w = X_stay * torch.sqrt(a2_stay)[:, None]
            sig_stay = (X_w.T @ X_w) / float(X_stay.shape[0])
            lam_op = 0.08 * float(torch.trace(sig_stay)) / float(X_in.shape[1])
            sig_stay.diagonal().add_(lam_op)

            step_w = torch.linalg.solve(sig_stay, G_w.T).T.detach().cpu().numpy()
            w_norm = float(np.linalg.norm(W_mat.cpu().numpy().ravel()))
            s_norm = float(np.linalg.norm(step_w.ravel()))
            if s_norm > 1e-12:
                dir_op_rel[tname] = (step_w * (w_norm / s_norm)).astype(np.float32)

            stats[mkey] = {
                "mean_cos_op2_op3_on_OK": round(float(np.mean(cos_ok)), 4),
                "mean_cos_op2_op3_on_ERR": round(float(np.mean(cos_err)), 4),
                "active_rows": n_active,
                "stay_rows": len(stay_mask),
            }
            print(f"  [Solver Rel-Op] {mkey} | cos(Op2,Op3): OK={stats[mkey]['mean_cos_op2_op3_on_OK']:+.4f} vs ERR={stats[mkey]['mean_cos_op2_op3_on_ERR']:+.4f} | active={n_active}", flush=True)
            del X_in, H_pre, Y_lin, mio, X_stay, X_w, sig_stay

    return dir_op_rel, stats


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    panel = build_bystander_48_panel()
    half0_cases = [c for c in panel if c["half"] == 0]

    saved_s48 = json.loads((OUT_DIR / "step3b_stock_48.json").read_text())
    fit_h0 = []
    active_toks: set[int] = set()
    for r in saved_s48["records"]:
        if r["half"] == 0:
            body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
            p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
            r["p_len"] = len(p_toks)
            r["events"] = locate_events_v2(vocab, r["gen_toks"], r)
            r["full_seq"] = p_toks + r["gen_toks"][:-1]
            active_toks.update(r["full_seq"])
            fit_h0.append(r)

    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        t0 = time.monotonic()
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")
        dir_op_rel, rel_stats = solve_coordinate_free_op_directions(model, fit_h0)
        base_f32 = {nm: model.w(nm).detach().cpu().numpy().copy() for nm in dir_op_rel}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Solver Rel-Op] Solved 8 coordinate-free intra-trajectory L24-27 matrices in {time.monotonic()-t0:.1f}s!", flush=True)

        app = baseline.controller(baseline.MEASURED)
        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()
        cal_rows = []
        try:
            for a_o in (0.025, 0.05):
                for sign_lbl, sgn in (("plus", +1.0), ("minus", -1.0)):
                    d_map = {k: (sgn * a_o * v) for k, v in dir_op_rel.items()}
                    w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                    res_h0 = run_panel_on_model(half0_cases, mem_arg, (mem_fd,), env, f"relop-{sign_lbl}-{a_o}", max_tokens=1536)
                    sm = summarize_2x2(res_h0)
                    cal_rows.append({"alpha_op": a_o, "sign": sign_lbl, "write": w_info, "half0": sm})
                    print(
                        f"  [Calib H0 Rel-Op] {sign_lbl:5s} alpha={a_o:.3f} -> "
                        f"M_op={sm['M_op_ok']}/24 (bug={sm['op_unshifted_bug']}), "
                        f"M_time={sm['M_time_live']}/{sm['M_time_denom']} (stale={sm['time_stale_op2']}), ended={sm['ended']}/24",
                        flush=True,
                    )
        finally:
            os.close(mem_fd)

    # Save coordinate-free `dir_op_rel` into `step3b_half0_rel_op.npz` & JSON!
    np.savez_compressed(OUT_DIR / "step3b_half0_rel_op.npz", **{f"op__{k}": v for k, v in dir_op_rel.items()})
    (OUT_DIR / "step3b_half0_rel_op_calibration.json").write_text(
        json.dumps({"rel_stats": rel_stats, "calibration": cal_rows}, indent=2) + "\n"
    )
    print(f"Saved {OUT_DIR / 'step3b_half0_rel_op_calibration.json'}", flush=True)


if __name__ == "__main__":
    main()
