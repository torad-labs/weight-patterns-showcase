#!/usr/bin/env python3
"""Stage 5C: Receiving-Circuit Organization, Cross-Depth Output Transplant & Phase-Polarity Probe in RAM `memfd`.

Directly tests whether an intervention's 1536-D output direction `U` is itself a standalone computational
primitive in the residual stream, OR whether it only acquires its operational function through Stock's
surrounding receiving transformations (`Layer 14` global shared-KV memory writer `KV_14` for `Zone II`, and
Stage-II `L20..34` shared-KV attention query routers vs local GeGLU FFNs for `Zone III`), plus tests output
phase polarity (`-U_iter3 x V_sym` vs `+U_iter3 x V_sym`).

Zero target-domain direction fitting; zero persistent `.gguf` writes (`memfd` only); evaluated on the exact
same unified 60-prompt multi-domain suite as Stage 5B for 1-to-1 comparison:
  - Unseen Symbolic Queue Ordering Half 1 (`n = 24`, `max_tokens = 1536`),
  - Unseen Faraday P2 Physics (`n = 16 = 8A + 4B + 4C`, `max_tokens = 1792`),
  - Molecular Biology `antiparallel_dna_indel_frame` (`n = 10`, `max_tokens = 1408`),
  - Non-Frame Negative Control `nonframe_3digit_alternating_arith` (`n = 10`, `max_tokens = 1408`).

Six surgical arms (`alpha = 0.02 * ||W_{0,k}||_F` strictly matched):
  1. `swap_U_across_Z2_Z3`       : Swap `U_sym` across the `L14` global-KV boundary (`13a <-> 20a`, `13f <-> 21a`,
                                   `19a <- 13a`) while keeping every matrix's exact own selective gate `V_sym[k]`.
  2. `transplant_U_to_late_L28_31`: Inject the exact 5 `U_sym` vectors (`13a,13f,19a,20a,21a`) 10-15 layers later
                                   at matching `(Win-A, Win-F, Glob-A, Win-A, Win-A)` Stage-II matrices
                                   `{28a, 28f, 29a, 30a, 31a}` paired with Fit-Half-0 Clean-Fisher pre-fork keys
                                   `V_sym_late` (bypassing `L14` KV formation and `L15-27` Stage-II receivers).
  3. `Z2_U_null_L14_KV`          : Project `Zone II` (`13a, 13f`) output `U_sym` onto the exact 512-D pre-norm
                                   nullspace of `Layer 14`'s global KV writer `[W_{14,k}; W_{14,v}]` (`Delta K_14 = 0`,
                                   `Delta V_14 = 0` at first order; 0 Stock receiver weights modified!), keeping
                                   `Zone III` (`19a, 20a, 21a`) at exact `U_sym`.
  4. `Z3_U_only_Stage2_Q196`     : Orthogonal receiving-channel split A — restrict `Zone III` (`19a, 20a, 21a`)
                                   output `U_sym` strictly to the 196-D (`12.8%`) Stage-II `attn_q`-dominant
                                   receiving eigenspace (`D_QF > 0` in pre-norm space by Sylvester congruence),
                                   renormalized to unit norm, keeping `Zone II` (`13a, 13f`) at exact `U_sym`.
  5. `Z3_U_only_Stage2_FFN1340`  : Orthogonal receiving-channel split B — restrict `Zone III` (`19a, 20a, 21a`)
                                   output `U_sym` strictly to the complementary 1340-D (`87.2%`) Stage-II
                                   `ffn_{gate,up}`-dominant receiving eigenspace (`D_QF <= 0`), renormalized to
                                   unit norm, keeping `Zone II` (`13a, 13f`) at exact `U_sym`.
  6. `neg_iter3U_x_symV`         : Sign-inverted Physics `iter3` output `-U_iter3` paired with Symbolic `V_sym`
                                   (testing directional polarity against Stage 5B's `+U_iter3 x V_sym`).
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
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, gelu_exact, rms_norm
from pipeline.weight_edit.io_influence_path import MergeIO

STAGE1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
STAGE4_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
OUT_DIR = ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(STAGE1B_DIR))
sys.path.insert(0, str(STAGE3_DIR))
sys.path.insert(0, str(STAGE4_DIR))
sys.path.insert(0, str(OUT_DIR))

from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import (
    copy_stock_to_memfd,
    locate_events_v2,
    summarize_2x2,
    write_tensors_to_memfd,
)
from step3b_fit_half0_prefork_op import find_m3_fork_rel
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from stage5b_uv_chimera_recombination import ALPHA, Z23_SPECS, eval_unified_60_batch, read_gguf_tensor_f32

LATE_SPECS: tuple[tuple[int, str], ...] = ((28, "a"), (28, "f"), (29, "a"), (30, "a"), (31, "a"))


def compute_late_half0_clean_fisher_keys(
    tok: Tokenizer,
    vocab: list[str],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Derive Clean-Fisher pre-fork input keys `V_sym_late` at `{28a, 28f, 29a, 30a, 31a}` strictly on Symbolic Fit Half 0."""
    cache_p = OUT_DIR / "stage5c_late_half0_keys.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        meta = json.loads(str(z["meta_json"]))
        return {k: z[k] for k in z.files if k != "meta_json"}, meta

    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    valid = []
    active_toks: set[int] = set()
    for r in s48:
        if int(r["half"]) != 0 or not r["scores"]["ended"]:
            continue
        tf = find_m3_fork_rel(vocab, r["gen_toks"])
        ev = locate_events_v2(vocab, r["gen_toks"], r)
        if tf < 0 or ev["op4"] <= tf:
            continue
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        full_seq = p_toks + r["gen_toks"][:-1]
        active_toks.update(full_seq)
        valid.append({
            "p_len": len(p_toks),
            "full_seq": full_seq,
            "tf": tf,
            "op4": ev["op4"],
            "op_ok": bool(r["scores"]["op_ok"]),
        })

    spec_set = set(LATE_SPECS)
    model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")
    dev = model.device

    seq_caches = []
    with torch.no_grad():
        for rec in valid:
            toks = rec["full_seq"]
            L = len(toks)
            p0 = rec["p_len"] - 1
            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            kc = {}
            s_entry: dict[str, Any] = {"tf": rec["tf"], "op4": rec["op4"], "op_ok": rec["op_ok"], "io": {}}
            for l in range(32):
                if l < model.keys_from:
                    kc[l] = model.keys(l, x, L)
                k, v = kc[model.keys_of(l)]
                p = f"blk.{l}"
                n = model.head_width(l)
                cos_r, sin_r = model.rotation(l, L)
                h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                q_proj = F.linear(h_an, model.w(f"{p}.attn_q.weight")).view(L, model.heads, n)
                q = apply_rope(
                    rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps),
                    cos_r[:, None, :],
                    sin_r[:, None, :],
                )
                scores = torch.einsum("thd,sd->hts", q, k).masked_fill(
                    model.causal_mask(l, L)[None, :, :], float("-inf")
                )
                probs = torch.softmax(scores, dim=-1)
                mixed = torch.einsum("hts,sd->thd", probs, v).reshape(L, model.heads * n)
                a = x + rms_norm(
                    F.linear(mixed, model.w(f"{p}.attn_output.weight")),
                    model.w(f"{p}.post_attention_norm.weight"),
                    model.norm_eps,
                )
                h_fn = rms_norm(a, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
                hidden = gelu_exact(F.linear(h_fn, model.w(f"{p}.ffn_gate.weight"))) * F.linear(
                    h_fn, model.w(f"{p}.ffn_up.weight")
                )
                b = a + rms_norm(
                    F.linear(hidden, model.w(f"{p}.ffn_down.weight")),
                    model.w(f"{p}.post_ffw_norm.weight"),
                    model.norm_eps,
                )
                if (l, "a") in spec_set:
                    s_entry["io"][f"{l}a"] = {"x_in": mixed[p0:].detach().cpu(), "h_pre": x[p0:].detach().cpu()}
                if (l, "f") in spec_set:
                    s_entry["io"][f"{l}f"] = {"x_in": hidden[p0:].detach().cpu(), "h_pre": a[p0:].detach().cpu()}
                c_out = b + model.third(l, b, per[:, l])
                x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out
            seq_caches.append(s_entry)

    v_late: dict[str, np.ndarray] = {}
    late_meta: dict[str, Any] = {}
    for l, ks in LATE_SPECS:
        mk = f"{l}{ks}"
        part = "attn_output" if ks == "a" else "ffn_down"
        npart = "post_attention_norm" if ks == "a" else "post_ffw_norm"
        tname = f"blk.{l}.{part}.weight"
        W_mat = model.w(tname).detach()
        g_vec = model.w(f"blk.{l}.{npart}.weight").detach()

        x_list, h_list, offsets = [], [], []
        c_off = 0
        for s in seq_caches:
            xr, hr = s["io"][mk]["x_in"], s["io"][mk]["h_pre"]
            x_list.append(xr)
            h_list.append(hr)
            offsets.append((c_off, c_off + xr.shape[0]))
            c_off += xr.shape[0]

        X_in = torch.cat(x_list, dim=0).to(dev, dtype=torch.float32)
        H_pre = torch.cat(h_list, dim=0).to(dev, dtype=torch.float32)
        Y_lin = F.linear(X_in, W_mat)
        mio = MergeIO(Y_lin, H_pre, g_vec)

        w_act = np.zeros(X_in.shape[0], dtype=np.float32)
        err_act_rows = []
        stay_mask = []
        n_active = 0
        for ri, s in enumerate(seq_caches):
            s0, s1 = offsets[ri]
            n_r = s1 - s0
            tf = s["tf"]
            op4 = s["op4"]
            win = set(range(max(0, tf - 2), min(op4 - 5, tf + 7)))
            wt_seq = 2.0 if (not s["op_ok"]) else 0.5
            for t_rel in range(n_r):
                if t_rel in win:
                    w_tok = 3.0 if (t_rel == tf) else 1.0
                    # Match MergeIO's exact ratio weighting `mio.ratio` on active tokens
                    w_act[s0 + t_rel] = wt_seq * w_tok
                    if not s["op_ok"]:
                        err_act_rows.append(s0 + t_rel)
                    n_active += 1
                elif (t_rel < max(0, tf - 5)) or (t_rel >= op4 - 2):
                    stay_mask.append(s0 + t_rel)

        w_act_t = torch.from_numpy(w_act).to(dev, dtype=torch.float32) * mio.ratio[:, 0]
        x_drive = (X_in * w_act_t[:, None]).sum(dim=0) / float(max(1, n_active))

        X_stay = X_in[stay_mask]
        a2_stay = mio.ratio[stay_mask, 0] ** 2
        a2_stay = a2_stay / a2_stay.mean().clamp_min(1e-12)
        X_w = X_stay * torch.sqrt(a2_stay)[:, None]
        sig_stay = (X_w.T @ X_w) / float(X_stay.shape[0])
        lam_op = 0.08 * float(torch.trace(sig_stay)) / float(X_in.shape[1])
        sig_stay.diagonal().add_(lam_op)

        v_cf = torch.linalg.solve(sig_stay, x_drive).detach().cpu().numpy().astype(np.float64)
        v_cf /= max(float(np.linalg.norm(v_cf)), 1e-12)
        x_err_mean = X_in[err_act_rows].mean(dim=0).detach().cpu().numpy().astype(np.float64)
        if float(np.dot(v_cf, x_err_mean)) < 0.0:
            v_cf = -v_cf

        # Measure Half-0 active-over-stay selectivity of this Clean-Fisher key
        s_err = (X_in[err_act_rows].detach().cpu().numpy().astype(np.float64)) @ v_cf
        s_bg = (X_in[stay_mask].detach().cpu().numpy().astype(np.float64)) @ v_cf
        sel_h0 = abs(float(np.mean(s_err))) / (float(np.sqrt(np.mean(s_bg**2))) + 1e-12)

        v_late[tname] = v_cf
        late_meta[mk] = {
            "tensor": tname,
            "in_dim": int(X_in.shape[1]),
            "half0_prefork_selectivity": round(sel_h0, 3),
        }
        del X_in, H_pre, Y_lin, mio, X_stay, X_w, sig_stay

    del model
    gc.collect()
    torch.cuda.empty_cache()

    np.savez_compressed(cache_p, **v_late, meta_json=np.array(json.dumps(late_meta)))
    return v_late, late_meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [
        c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
    ]

    s5b = json.loads((OUT_DIR / "stage5b_uv_chimera_results.json").read_text())

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    out_path = OUT_DIR / "stage5c_receiving_organization_results.json"
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        print("1. Deriving/loading late Stage-II Half-0 Clean-Fisher keys & Stock receiver subspaces...", flush=True)
        V_late, late_meta = compute_late_half0_clean_fisher_keys(tok, vocab, tensors_meta, architecture)

        z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
        z_sm = np.load(OUT_DIR / "stage5b_source_means.npz")
        it3_gguf = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter3/model/io-influence-path-iter3.gguf"

        all_specs = Z23_SPECS + LATE_SPECS
        base_f32: dict[str, np.ndarray] = {}
        w0_norms: dict[str, float] = {}
        for l, ks in all_specs:
            part = "attn_output" if ks == "a" else "ffn_down"
            tname = f"blk.{l}.{part}.weight"
            W0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname])
            base_f32[tname] = W0
            w0_norms[tname] = float(np.linalg.norm(W0.astype(np.float64).ravel()))

        U_sym: dict[str, np.ndarray] = {}
        V_sym: dict[str, np.ndarray] = {}
        U_it3: dict[str, np.ndarray] = {}
        g_post_map: dict[str, np.ndarray] = {}

        for l, ks in Z23_SPECS:
            mk = f"{l}{ks}"
            part = "attn_output" if ks == "a" else "ffn_down"
            npart = "post_attention_norm" if ks == "a" else "post_ffw_norm"
            tname = f"blk.{l}.{part}.weight"
            W0 = base_f32[tname].astype(np.float64)
            g_post_map[tname] = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{npart}.weight"]).astype(np.float64)

            t_dw = torch.from_numpy(z_pf[f"op__{tname}"].astype(np.float64)).to("cuda:0", dtype=torch.float64)
            u, _, vh = torch.linalg.svd(t_dw, full_matrices=False)
            u1, v1 = u[:, 0].cpu().numpy(), vh[0, :].cpu().numpy()
            if float(np.dot(v1, z_sm[f"se__{mk}"])) < 0.0:
                u1, v1 = -u1, -v1
            U_sym[tname], V_sym[tname] = u1, v1

            dW_it3 = read_gguf_tensor_f32(it3_gguf, tensors_meta[tname]).astype(np.float64) - W0
            t_it = torch.from_numpy(dW_it3).to("cuda:0", dtype=torch.float64)
            ui, _, vhi = torch.linalg.svd(t_it, full_matrices=False)
            u1_i, v1_i = ui[:, 0].cpu().numpy(), vhi[0, :].cpu().numpy()
            if float(np.dot(v1_i, z_sm[f"pw__{mk}"])) < 0.0:
                u1_i = -u1_i
            U_it3[tname] = u1_i

        torch.cuda.empty_cache()

        # Build Stock Receiver Subspace Operators:
        # (A) Layer 14 global KV writer `[W_{14,k} diag(g_{14,an}); W_{14,v} diag(g_{14,an})]` (1024 x 1536)
        g14_an = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.14.attn_norm.weight"]).astype(np.float64)
        Wk14 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.14.attn_k.weight"]).astype(np.float64) * g14_an[None, :]
        Wv14 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.14.attn_v.weight"]).astype(np.float64) * g14_an[None, :]
        Wkv14 = np.vstack([Wk14, Wv14])  # (1024, 1536)

        U_z2_null_kv14 = dict(U_sym)
        kv14_null_geometry: dict[str, Any] = {}
        for mk in ("13a", "13f"):
            l = 13
            part = "attn_output" if mk == "13a" else "ffn_down"
            tname = f"blk.{l}.{part}.weight"
            A_pre = Wkv14 * g_post_map[tname][None, :]  # (1024, 1536), zero division by g_post!
            _, _, vt_a = np.linalg.svd(A_pre, full_matrices=False)  # vt_a: (1024, 1536) orthonormal rows
            u_orig = U_sym[tname]
            u_in_row = vt_a.T @ (vt_a @ u_orig)
            u_null = u_orig - u_in_row
            retained_norm = float(np.linalg.norm(u_null))
            u_null /= max(retained_norm, 1e-12)
            U_z2_null_kv14[tname] = u_null
            # Verify first-order KV14 leakage is identically ~0
            leak = float(np.linalg.norm(A_pre @ u_null) / max(float(np.linalg.norm(A_pre @ u_orig)), 1e-12))
            kv14_null_geometry[mk] = {
                "cos_with_orig_u": round(retained_norm, 4),
                "removed_kv14_energy_fraction": round(1.0 - retained_norm**2, 4),
                "residual_kv14_leak_ratio": round(leak, 12),
            }

        # (B) Stage-II (`L21..34`) Attention-Query vs GeGLU-FFN Differential Fisher Operator `D_QF`
        M_Q = np.zeros((1536, 1536), dtype=np.float64)
        M_FFN = np.zeros((1536, 1536), dtype=np.float64)
        for l in range(21, 35):
            ga = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.attn_norm.weight"]).astype(np.float64)
            Wq = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.attn_q.weight"]).astype(np.float64) * ga[None, :]
            M_Q += (Wq.T @ Wq) / float(np.sum(Wq**2))
            gf = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.ffn_norm.weight"]).astype(np.float64)
            Wg = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.ffn_gate.weight"]).astype(np.float64) * gf[None, :]
            Wu = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.ffn_up.weight"]).astype(np.float64) * gf[None, :]
            M_FFN += 0.5 * ((Wg.T @ Wg) / float(np.sum(Wg**2)) + (Wu.T @ Wu) / float(np.sum(Wu**2)))
        D_QF = M_Q / float(np.trace(M_Q)) - M_FFN / float(np.trace(M_FFN))

        U_z3_Q196 = dict(U_sym)
        U_z3_FFN1340 = dict(U_sym)
        z3_channel_geometry: dict[str, Any] = {}
        for l in (19, 20, 21):
            tname = f"blk.{l}.attn_output.weight"
            gp = g_post_map[tname]
            # Congruent symmetric operator in pre-norm space (Sylvester's Law of Inertia: exact 196 pos / 1340 non-pos!)
            D_pre = (gp[:, None] * D_QF) * gp[None, :]
            ev_d, vec_d = np.linalg.eigh(D_pre)
            B_Q = vec_d[:, ev_d > 0.0]
            B_F = vec_d[:, ev_d <= 0.0]
            u_orig = U_sym[tname]
            uq = B_Q @ (B_Q.T @ u_orig)
            uf = B_F @ (B_F.T @ u_orig)
            nq = float(np.linalg.norm(uq))
            nf = float(np.linalg.norm(uf))
            U_z3_Q196[tname] = uq / max(nq, 1e-12)
            U_z3_FFN1340[tname] = uf / max(nf, 1e-12)
            z3_channel_geometry[f"{l}a"] = {
                "q_dom_dims": int(B_Q.shape[1]),
                "ffn_dom_dims": int(B_F.shape[1]),
                "orig_energy_in_Q_dom": round(nq**2, 4),
                "orig_energy_in_FFN_dom": round(nf**2, 4),
                "cos_uQ_with_orig": round(nq, 4),
                "cos_uFFN_with_orig": round(nf, 4),
            }

        # Build delta maps for each of the 6 arms
        def outer_z23(u_map: dict[str, np.ndarray], v_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            out = {}
            for l, ks in Z23_SPECS:
                part = "attn_output" if ks == "a" else "ffn_down"
                nm = f"blk.{l}.{part}.weight"
                out[nm] = (np.outer(u_map[nm], v_map[nm]) * (ALPHA * w0_norms[nm])).astype(np.float32)
            return out

        # Arm 1: Swap U across Zone II (`13a, 13f`) and Zone III (`19a, 20a, 21a`), keeping exact `V_sym`
        U_swapped = {
            "blk.13.attn_output.weight": U_sym["blk.20.attn_output.weight"],
            "blk.13.ffn_down.weight": U_sym["blk.21.attn_output.weight"],
            "blk.19.attn_output.weight": U_sym["blk.13.attn_output.weight"],
            "blk.20.attn_output.weight": U_sym["blk.13.attn_output.weight"],
            "blk.21.attn_output.weight": U_sym["blk.13.ffn_down.weight"],
        }
        delta_arm1 = outer_z23(U_swapped, V_sym)

        # Arm 2: Transplant exact 5 `U_sym` vectors to Late Stage-II `{28a, 28f, 29a, 30a, 31a}` with `V_late`
        src_to_late = [
            ("blk.13.attn_output.weight", "blk.28.attn_output.weight"),
            ("blk.13.ffn_down.weight", "blk.28.ffn_down.weight"),
            ("blk.19.attn_output.weight", "blk.29.attn_output.weight"),
            ("blk.20.attn_output.weight", "blk.30.attn_output.weight"),
            ("blk.21.attn_output.weight", "blk.31.attn_output.weight"),
        ]
        delta_arm2 = {
            dst: (np.outer(U_sym[src], V_late[dst]) * (ALPHA * w0_norms[dst])).astype(np.float32)
            for src, dst in src_to_late
        }

        delta_arm3 = outer_z23(U_z2_null_kv14, V_sym)
        delta_arm4 = outer_z23(U_z3_Q196, V_sym)
        delta_arm5 = outer_z23(U_z3_FFN1340, V_sym)
        delta_arm6 = outer_z23({k: -v for k, v in U_it3.items()}, V_sym)

        arms_spec = [
            ("swap_U_across_Z2_Z3", "Swap 1536-D U_sym between Zone II (L13) & Zone III (L19-21), keeping exact V_sym", delta_arm1),
            ("transplant_U_to_late_L28_31", "Transplant exact 5 U_sym vectors to late Stage-II {28a,28f,29a,30a,31a} with Half-0 Clean-Fisher V_late", delta_arm2),
            ("Z2_U_null_L14_KV", "Project Zone II (13a, 13f) U_sym onto exact 512-D nullspace of Layer 14 global KV writer [K_14; V_14]", delta_arm3),
            ("Z3_U_only_Stage2_Q196", "Restrict Zone III (19a, 20a, 21a) U_sym strictly to 196-D (12.8%) Stage-II attn_q-dominant receiving channel", delta_arm4),
            ("Z3_U_only_Stage2_FFN1340", "Restrict Zone III (19a, 20a, 21a) U_sym strictly to complementary 1340-D (87.2%) Stage-II FFN-dominant channel", delta_arm5),
            ("neg_iter3U_x_symV", "Phase-Inverted Chimera: -U_iter3 x V_sym (testing directional sign polarity vs +U_iter3 x V_sym)", delta_arm6),
        ]

        print("  Late Half-0 Clean-Fisher Selectivities:", {k: v["half0_prefork_selectivity"] for k, v in late_meta.items()}, flush=True)
        print("  KV14 Null Geometry:", kv14_null_geometry, flush=True)
        print("  Z3 Q-vs-FFN Channel Geometry:", z3_channel_geometry, flush=True)

        app = baseline.controller(baseline.MEASURED)
        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()

        results_arms: dict[str, Any] = {
            "stock_reference": s5b["arms"]["stock_reference"],
            "symU_x_symV_reference": {
                "description": s5b["arms"]["symU_x_symV"]["description"],
                "symbolic_unseen_half1": s5b["arms"]["symU_x_symV"]["symbolic_unseen_half1"],
                "physics_p2_1792_summary": {
                    k: s5b["arms"]["symU_x_symV"]["physics_p2_1792"][k]
                    for k in ("exact_of_16", "by_tier", "sub_err", "req_err")
                },
                "dna_and_arith_summary": s5b["arms"]["symU_x_symV"]["dna_and_arith"]["by_domain"],
            },
            "pos_iter3U_x_symV_reference": {
                "description": s5b["arms"]["iter3U_x_symV"]["description"],
                "symbolic_unseen_half1": s5b["arms"]["iter3U_x_symV"]["symbolic_unseen_half1"],
                "physics_p2_1792_summary": {
                    k: s5b["arms"]["iter3U_x_symV"]["physics_p2_1792"][k]
                    for k in ("exact_of_16", "by_tier", "sub_err", "req_err")
                },
                "dna_and_arith_summary": s5b["arms"]["iter3U_x_symV"]["dna_and_arith"]["by_domain"],
            },
        }

        try:
            for arm_id, desc, d_map in arms_spec:
                t_a = time.monotonic()
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)

                sym_sum, p2_res, da_res = eval_unified_60_batch(
                    sym_h1_cases, p2_panel, dna_arith_cases, mem_arg, (mem_fd,), env, f"5c-{arm_id}"
                )

                dt = time.monotonic() - t_a
                dna_s = da_res["by_domain"]["antiparallel_dna_indel_frame"]
                ari_s = da_res["by_domain"]["nonframe_3digit_alternating_arith"]
                tA = p2_res["by_tier"]["A"]["exact"]
                tB = p2_res["by_tier"]["B"]["exact"]
                tC = p2_res["by_tier"]["C"]["exact"]

                print(
                    f"  [{arm_id:27s}] ({dt:5.1f}s) | "
                    f"SymH1: M_op={sym_sum['M_op_ok']:2d}/24 (bug={sym_sum['op_unshifted_bug']:2d}), "
                    f"M_time={sym_sum['M_time_live']:2d}/{sym_sum['M_time_denom']:2d} (stale={sym_sum['time_stale_op2']}) | "
                    f"PhysP2={p2_res['exact_of_16']:2d}/16 (A={tA}/8 B={tB}/4 C={tC}/4 sub={p2_res['sub_err']} req={p2_res['req_err']}) | "
                    f"DNA={dna_s['exact']}/10 (bug={dna_s['bug_match']}) | Arith3D={ari_s['exact']}/10",
                    flush=True,
                )

                results_arms[arm_id] = {
                    "description": desc,
                    "elapsed_s": round(dt, 2),
                    "write": w_info,
                    "symbolic_unseen_half1": sym_sum,
                    "physics_p2_1792": p2_res,
                    "dna_and_arith": da_res,
                }
                out_path.write_text(
                    json.dumps(
                        {
                            "alpha": ALPHA,
                            "late_half0_clean_fisher_meta": late_meta,
                            "kv14_null_geometry": kv14_null_geometry,
                            "z3_q_vs_ffn_channel_geometry": z3_channel_geometry,
                            "arms": results_arms,
                        },
                        indent=2,
                    )
                    + "\n"
                )
        finally:
            os.close(mem_fd)

    print(f"\nCompleted Stage 5C -> {out_path} in {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
