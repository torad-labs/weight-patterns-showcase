#!/usr/bin/env python3
"""Stage 3B — Pre-Deduction Fork `dir_op_prefork` Check on Fit Half 0 (`0` Half-1 access).

In `task-615`, Leave-One-Out `0a`-deconfounded analysis on Fit Half 0 showed that right at `t_m3_fork`
(the newline immediately after Move 3's instruction header, BEFORE Move 3 writes a single word of deduction,
where `0a` LOO AUROC = `0.3308`), `Op_OK` vs `Op_ERR` is already separated with `LOO_AUROC = 0.76 - 0.82`
across the Stage-I Neck + Mid-Stage-II Pre-Choice circuit:
  `Omega_op_prefork = {2f, 5f, 6a, 6f, 7f, 13a, 13f, 19a, 20a, 21a}` (10 matrices, 100% disjoint from `L24-27`
  and 100% disjoint from `Omega_time`'s `attn_q` temporal heads!).

Tests `+alpha_op * dir_op_prefork` and `-alpha_op * dir_op_prefork` strictly on Fit Half 0 (`n=24`) in RAM `memfd`.
"""
from __future__ import annotations

import fcntl
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, gelu_exact, rms_norm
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

PREFORK_SPECS = (
    (2, "f"), (5, "f"), (6, "a"), (6, "f"), (7, "f"),
    (13, "a"), (13, "f"), (19, "a"), (20, "a"), (21, "a"),
)


def find_m3_fork_rel(vocab: list[str], gen_toks: list[int]) -> int:
    pcs = [(vocab[t] if 0 <= t < len(vocab) else "").replace("\u2581", " ") for t in gen_toks]
    cum, cur = [], 0
    for pc in pcs:
        cum.append((cur, cur + len(pc)))
        cur += len(pc)
    full = "".join(pcs)
    m3 = re.search(r"(?i)(?:\*\*|\b)(?:adjustment\s*3|move\s*3|maneuver\s*3|step\s*3|3\.\s*(?:third|pull|move))[^\n]*\n", full)
    if not m3:
        return -1
    ch = m3.end() - 1
    return next((k for k, (a, b) in enumerate(cum) if b > ch), -1)


def solve_prefork_op_directions(
    model: Gemma4TraceModel,
    fit_records: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    dev = model.device
    valid = [
        r for r in fit_records
        if r["scores"]["ended"] and r["t_m3_fork"] >= 0 and r["events"]["op4"] > r["t_m3_fork"]
    ]
    target_layers = sorted({l for l, _ in PREFORK_SPECS})
    spec_set = set(PREFORK_SPECS)

    t0a_all = []
    seq_caches = []
    with torch.no_grad():
        for rec in valid:
            toks = rec["full_seq"]
            L = len(toks)
            p0 = rec["p_len"] - 1
            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            kc = {}
            s_entry: dict[str, Any] = {
                "tf": rec["t_m3_fork"], "ev": rec["events"], "scores": rec["scores"], "io": {}
            }
            for l in range(model.layers):
                if l < model.keys_from:
                    kc[l] = model.keys(l, x, L)
                k, v = kc[model.keys_of(l)]
                p = f"blk.{l}"
                n = model.head_width(l)
                cos_r, sin_r = model.rotation(l, L)
                h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                q_proj = F.linear(h_an, model.w(f"{p}.attn_q.weight")).view(L, model.heads, n)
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

                if (l, "a") in spec_set:
                    s_entry["io"][f"{l}a"] = {"x_in": mixed[p0:].detach().cpu(), "h_pre": x[p0:].detach().cpu()}
                if (l, "f") in spec_set:
                    s_entry["io"][f"{l}f"] = {"x_in": hidden[p0:].detach().cpu(), "h_pre": a[p0:].detach().cpu()}

                c_out = b + model.third(l, b, per[:, l])
                x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out
            seq_caches.append(s_entry)

    X0 = np.concatenate(t0a_all, axis=0)
    X0c = X0 - X0.mean(axis=0, keepdims=True)
    D = X0c.shape[1]
    cov0 = (X0c.T @ X0c) / float(X0c.shape[0])
    lam0 = float(np.trace(cov0)) / float(D)
    P_perp = lam0 * np.linalg.inv(cov0 + max(lam0, 1e-18) * np.eye(D))

    ok_i = [i for i, s in enumerate(seq_caches) if s["scores"]["op_ok"]]
    err_i = [i for i, s in enumerate(seq_caches) if not s["scores"]["op_ok"]]

    dir_prefork: dict[str, np.ndarray] = {}
    stats: dict[str, Any] = {}

    for l, k_sub in PREFORK_SPECS:
        mkey = f"{l}{k_sub}"
        part = "attn_output" if k_sub == "a" else "ffn_down"
        norm_part = "post_attention_norm" if k_sub == "a" else "post_ffw_norm"
        tname = f"blk.{l}.{part}.weight"
        W_mat = model.w(tname).detach()
        g_vec = model.w(f"blk.{l}.{norm_part}.weight").detach()

        x_list, h_list, offsets = [], [], []
        c_off = 0
        for s in seq_caches:
            xr, hr = s["io"][mkey]["x_in"], s["io"][mkey]["h_pre"]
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
        T_perp = (T_cur - T_cur.mean(axis=0, keepdims=True)) @ P_perp

        # Pre-deduction fork axis `Delta_fork = E_{OK}[T_perp(tf)] - E_{ERR}[T_perp(tf)]`
        # (proven LOO-generalizing with AUROC = 0.76 - 0.82 across different entity names in `task-615`!)
        t_ok_fork = np.mean([T_perp[offsets[i][0] + seq_caches[i]["tf"]] for i in ok_i], axis=0)
        t_er_fork = np.mean([T_perp[offsets[j][0] + seq_caches[j]["tf"]] for j in err_i], axis=0)
        delta_fork = (t_ok_fork - t_er_fork) @ P_perp  # (1536,)

        v_perp = np.zeros((X_in.shape[0], model.width), dtype=np.float32)
        stay_mask = []
        n_active = 0
        for ri, s in enumerate(seq_caches):
            s0, s1 = offsets[ri]
            n_r = s1 - s0
            tf = s["tf"]
            op4 = s["ev"]["op4"]
            # Active ONLY in `[tf - 2 .. tf + 6]` (the pre-deduction Move-3 launch window!)
            win = set(range(max(0, tf - 2), min(op4 - 5, tf + 7)))
            wt_seq = 2.0 if (ri in err_i) else 0.5
            for t_rel in range(n_r):
                if t_rel in win:
                    w_tok = 3.0 if (t_rel == tf) else 1.0
                    v_perp[s0 + t_rel] = (wt_seq * w_tok * delta_fork).astype(np.float32)
                    n_active += 1
                elif (t_rel < max(0, tf - 5)) or (t_rel >= op4 - 2):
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
            dir_prefork[tname] = (step_w * (w_norm / s_norm)).astype(np.float32)

        stats[mkey] = {"delta_fork_norm": round(float(np.linalg.norm(delta_fork)), 5), "active_rows": n_active, "stay_rows": len(stay_mask)}
        del X_in, H_pre, Y_lin, mio, X_stay, X_w, sig_stay

    return dir_prefork, stats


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
            r["t_m3_fork"] = find_m3_fork_rel(vocab, r["gen_toks"])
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
        dir_prefork, pf_stats = solve_prefork_op_directions(model, fit_h0)
        base_f32 = {nm: model.w(nm).detach().cpu().numpy().copy() for nm in dir_prefork}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[Solver PreFork-Op] Solved 10 pre-deduction matrices in {time.monotonic()-t0:.1f}s!", flush=True)

        app = baseline.controller(baseline.MEASURED)
        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()
        cal_rows = []
        try:
            for a_o in (0.02, 0.04):
                for sign_lbl, sgn in (("plus", +1.0), ("minus", -1.0)):
                    d_map = {k: (sgn * a_o * v) for k, v in dir_prefork.items()}
                    w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                    res_h0 = run_panel_on_model(half0_cases, mem_arg, (mem_fd,), env, f"pfop-{sign_lbl}-{a_o}", max_tokens=1536)
                    sm = summarize_2x2(res_h0)
                    cal_rows.append({"alpha_op": a_o, "sign": sign_lbl, "write": w_info, "half0": sm})
                    print(
                        f"  [Calib H0 PreFork-Op] {sign_lbl:5s} alpha={a_o:.3f} -> "
                        f"M_op={sm['M_op_ok']}/24 (bug={sm['op_unshifted_bug']}), "
                        f"M_time={sm['M_time_live']}/{sm['M_time_denom']} (stale={sm['time_stale_op2']}), ended={sm['ended']}/24",
                        flush=True,
                    )
        finally:
            os.close(mem_fd)

    np.savez_compressed(OUT_DIR / "step3b_half0_prefork_op.npz", **{f"op__{k}": v for k, v in dir_prefork.items()})
    (OUT_DIR / "step3b_half0_prefork_op_calibration.json").write_text(
        json.dumps({"prefork_stats": pf_stats, "calibration": cal_rows}, indent=2) + "\n"
    )
    print(f"Saved {OUT_DIR / 'step3b_half0_prefork_op_calibration.json'}", flush=True)


if __name__ == "__main__":
    main()
