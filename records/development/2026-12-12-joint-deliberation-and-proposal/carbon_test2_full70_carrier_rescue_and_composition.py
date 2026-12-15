#!/usr/bin/env python3
"""Carbon Cross-Test 2 (RAM `memfd`, 0 persistent disk writes):
Full 70-Matrix Failed-Run Salvage via Closed-Form Universal Carrier Filtering, Reverse Cross-Domain Transfer,
and Zero-Retraining Multi-Domain Capability Composition.

Tests three bold implications of our `U x V` + Receiving-Protocol theory across ALL 70 core `attn_output + ffn_down`
matrices (`0a..34f`) on the unified 60-prompt multi-domain suite (`24` Unseen Symbolic Half 1 + `16` Unseen Faraday P2
Physics + `10` Molecular Biology `DNA Indel` + `10` Non-Frame `3-Digit Alternating Arithmetic`):

  1. `hv1_70mat_raw`:
     Isolate "failed" `Harmony v1` (`0/16` Faraday P2, `0/30` Clean-60) strictly to its 70 core `attn_output + ffn_down`
     matrices (stripping all 468 PLE, RMSNorm gain, and QKV/gate/up edits), keeping its raw unwhitened `V` (`prot=0`).
  2. `hv1_70mat_carrier_filtered`:
     Apply the closed-form Woodbury/Wiener Universal Carrier Filter to ALL 70 core matrices of `Harmony v1` with
     ZERO retraining, ZERO correctness labels, and ZERO target-domain access:
       `Delta W_k^{rescued} = Delta W_k^{hv1} * lambda_k (M_{bg, k} + lambda_k I)^{-1}`
       `                    = Delta W_k^{hv1} - (Delta W_k^{hv1} V_X) diag(s_i^2 / (s_i^2 + lambda_k)) V_X^T`
     where `M_{bg, k} = (1/N) X_{bg, k}^T X_{bg, k}` (`lambda_k = 0.08 * tr(M_{bg, k}) / D_{in, k}`) is measured once
     on 16 unlabeled Stock background prefixes (8 Clean-60 Half-0 prefixes + 8 Symbolic Half-0 prefixes).
  3. `hv2_70mat_only`:
     Isolate `Harmony v2` (Clean-Fisher trained) strictly to its 70 core `attn_output + ffn_down` matrices (`0` PLE,
     `0` norm/scale drift, `0` QKV frame drift) — testing both full-path core isolation AND zero-shot reverse transfer
     (`Physics Clean-60 -> Non-Numeric Symbolic Queue Ordering & Molecular Biology DNA Indel`).
  4. `composed_hv2_70mat_plus_sym_clean`:
     Zero-retraining linear BF16 composition `W_0 + Delta W_{hv2, 70mat} + Delta W_{Sym, Z2nullKV14 + Z3FFN1340}`,
     testing whether a 70-matrix Physics repair and a channel-clean 5-matrix Symbolic relational primitive coexist
     additively in one model without mutual destructive interference.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, gelu_exact, rms_norm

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

from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import copy_stock_to_memfd, write_tensors_to_memfd
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from stage5b_uv_chimera_recombination import ALPHA, Z23_SPECS, eval_unified_60_batch, read_gguf_tensor_f32

ALL_70_SPECS: tuple[tuple[int, str], ...] = tuple((l, ks) for l in range(35) for ks in ("a", "f"))


def tensor_name_of(l: int, ks: str) -> str:
    return f"blk.{l}.{'attn_output' if ks == 'a' else 'ffn_down'}.weight"


def filter_hv1_70_against_stock_carrier(
    tok: Tokenizer,
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    base_f32: dict[str, np.ndarray],
    raw_hv1_deltas: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute unlabeled Stock background carrier modes across all 70 matrices and right-filter `raw_hv1_deltas`."""
    # Gather 16 unlabeled Stock background prefixes (8 Clean-60 Half-0 + 8 Symbolic Half-0, first 120 tokens each, subsampled stride 2)
    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_h0 = [r for r in s48 if int(r["half"]) == 0 and r["scores"]["ended"]][:8]

    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, _ = exp.load_cohort(decl_mp)
    fit_c60, _ = exp.split_halves(members_c60)
    phy_h0 = fit_c60[:8]

    bg_seqs: list[list[int]] = []
    active_toks: set[int] = set()
    for r in sym_h0:
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        seq = (p_toks + [int(t) for t in r["gen_toks"][:96]])
        active_toks.update(seq)
        bg_seqs.append(seq)
    for m in phy_h0:
        seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"][:96]]
        active_toks.update(seq)
        bg_seqs.append(seq)

    model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")
    x_bg_lists: dict[str, list[np.ndarray]] = {tensor_name_of(l, ks): [] for l, ks in ALL_70_SPECS}

    with torch.no_grad():
        for toks in bg_seqs:
            L = len(toks)
            # Sample stride-2 tokens across prompt+opening background (`~110` tokens per trace -> `~1,760` background states)
            keep_idx = list(range(4, L, 2))
            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            kc = {}
            for l in range(model.layers):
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
                x_bg_lists[tensor_name_of(l, "a")].append(mixed[keep_idx].float().cpu().numpy())
                x_bg_lists[tensor_name_of(l, "f")].append(hidden[keep_idx].float().cpu().numpy())
                c_out = b + model.third(l, b, per[:, l])
                x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out

    del model
    gc.collect()
    torch.cuda.empty_cache()

    filtered_deltas: dict[str, np.ndarray] = {}
    filter_stats: dict[str, Any] = {}
    for l, ks in ALL_70_SPECS:
        tname = tensor_name_of(l, ks)
        dW = raw_hv1_deltas[tname]
        if float(np.linalg.norm(dW.ravel())) < 1e-10:
            filtered_deltas[tname] = dW.copy()
            continue
        X_bg = np.concatenate(x_bg_lists[tname], axis=0)  # (N_bg ~ 1760, D_in)
        n_bg, d_in = X_bg.shape
        # Exact Woodbury / thin-SVD on GPU in float32 (`N_bg x D_in` <= `1760 x 12288` ~ 86 MB!)
        X_t = torch.from_numpy(X_bg).to("cuda:0", dtype=torch.float32) / math.sqrt(float(n_bg))
        _, s_x, vh_x = torch.linalg.svd(X_t, full_matrices=False)
        s2 = s_x.double() ** 2
        lam = 0.08 * float(torch.sum(s2).item()) / float(d_in)
        w_wiener = (s2 / (s2 + max(lam, 1e-18))).float()  # carrier modes -> ~1.0 stripped; quiet modes -> ~0.0 stripped

        dW_t = torch.from_numpy(dW).to("cuda:0", dtype=torch.float32)
        proj = (dW_t @ vh_x.T) * w_wiener[None, :]
        dW_filt_t = dW_t - (proj @ vh_x)

        # Measure background action reduction `||dW_filt X_bg^T||_F / ||dW X_bg^T||_F` vs Frobenius norm retention
        bg_before = float(torch.linalg.norm(dW_t @ X_t.T).item())
        bg_after = float(torch.linalg.norm(dW_filt_t @ X_t.T).item())
        fn_before = float(torch.linalg.norm(dW_t).item())
        fn_after = float(torch.linalg.norm(dW_filt_t).item())

        filtered_deltas[tname] = dW_filt_t.cpu().numpy().astype(np.float32)
        filter_stats[f"{l}{ks}"] = {
            "frob_kept_ratio": round(fn_after / max(fn_before, 1e-12), 4),
            "bg_action_ratio": round(bg_after / max(bg_before, 1e-12), 4),
            "bg_suppression_x": round(bg_before / max(bg_after, 1e-12), 2),
        }
        del X_t, s_x, vh_x, dW_t, proj, dW_filt_t

    torch.cuda.empty_cache()
    return filtered_deltas, filter_stats


def build_clean_symbolic_z23_delta(
    tensors_meta: dict[str, Any],
    base_f32: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Build channel-clean Symbolic `Zone II+III` (`Z2_null_KV14 + Z3_FFN1340`) rank-1 delta (`5` matrices, `alpha=0.02`)."""
    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    z_sm = np.load(STAGE5_DIR / "stage5b_source_means.npz")

    g14_an = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.14.attn_norm.weight"]).astype(np.float64)
    Wk14 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.14.attn_k.weight"]).astype(np.float64) * g14_an[None, :]
    Wv14 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.14.attn_v.weight"]).astype(np.float64) * g14_an[None, :]
    Wkv14 = np.vstack([Wk14, Wv14])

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

    out: dict[str, np.ndarray] = {}
    for l, ks in Z23_SPECS:
        mk = f"{l}{ks}"
        tname = tensor_name_of(l, ks)
        npart = "post_attention_norm" if ks == "a" else "post_ffw_norm"
        gp = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{npart}.weight"]).astype(np.float64)
        w0_n = float(np.linalg.norm(base_f32[tname].astype(np.float64).ravel()))

        dW_s = z_pf[f"op__{tname}"].astype(np.float64)
        u, _, vt = np.linalg.svd(dW_s, full_matrices=False)
        u1, v1 = u[:, 0].copy(), vt[0, :].copy()
        if float(np.dot(v1, z_sm[f"se__{mk}"])) < 0.0:
            u1, v1 = -u1, -v1

        if l == 13:
            A_pre = Wkv14 * gp[None, :]
            _, _, vt_a = np.linalg.svd(A_pre, full_matrices=False)
            u_clean = u1 - vt_a.T @ (vt_a @ u1)
            u_clean /= max(float(np.linalg.norm(u_clean)), 1e-12)
        else:
            D_pre = (gp[:, None] * D_QF) * gp[None, :]
            ev_d, vec_d = np.linalg.eigh(D_pre)
            B_F = vec_d[:, ev_d <= 0.0]
            u_clean = B_F @ (B_F.T @ u1)
            u_clean /= max(float(np.linalg.norm(u_clean)), 1e-12)

        out[tname] = (np.outer(u_clean, v1) * (ALPHA * w0_n)).astype(np.float32)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    tok = Tokenizer.from_file(str(TOK_PATH))
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [
        c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
    ]

    hv1_gguf = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf"
    hv2_gguf = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"

    print("1. Reading 70 core matrices from Stock, Harmony v1, and Harmony v2...", flush=True)
    base_f32: dict[str, np.ndarray] = {}
    hv1_70_raw: dict[str, np.ndarray] = {}
    hv2_70_raw: dict[str, np.ndarray] = {}
    for l, ks in ALL_70_SPECS:
        tname = tensor_name_of(l, ks)
        w0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname])
        w_hv1 = read_gguf_tensor_f32(hv1_gguf, tensors_meta[tname])
        w_hv2 = read_gguf_tensor_f32(hv2_gguf, tensors_meta[tname])
        base_f32[tname] = w0
        hv1_70_raw[tname] = (w_hv1.astype(np.float64) - w0.astype(np.float64)).astype(np.float32)
        hv2_70_raw[tname] = (w_hv2.astype(np.float64) - w0.astype(np.float64)).astype(np.float32)

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        print("2. Computing closed-form Universal Carrier Filter across all 70 matrices on 16 unlabeled Stock prefixes...", flush=True)
        hv1_70_filtered, filter_stats = filter_hv1_70_against_stock_carrier(
            tok, tensors_meta, architecture, base_f32, hv1_70_raw
        )

    med_frob = float(np.median([v["frob_kept_ratio"] for v in filter_stats.values()]))
    med_supp = float(np.median([v["bg_suppression_x"] for v in filter_stats.values()]))
    print(f"   70-matrix carrier filter: median Frobenius norm retained = {100*med_frob:.1f}%, median background action suppressed = {med_supp:.2f}x!", flush=True)

    sym_clean_z23 = build_clean_symbolic_z23_delta(tensors_meta, base_f32)
    composed_hv2_sym = dict(hv2_70_raw)
    for tname, d_sym in sym_clean_z23.items():
        composed_hv2_sym[tname] = (composed_hv2_sym[tname].astype(np.float64) + d_sym.astype(np.float64)).astype(np.float32)

    arms_spec = [
        ("hv1_70mat_raw", "Harmony v1 restricted to 70 core attn_output+ffn_down matrices (0 PLE/norm/QKV, raw unwhitened V)", hv1_70_raw),
        ("hv1_70mat_carrier_filtered", "POST-HOC RESCUE: Harmony v1 70 core matrices x closed-form Stock Universal Carrier Filter (0 retraining)", hv1_70_filtered),
        ("hv2_70mat_only", "Harmony v2 restricted to 70 core attn_output+ffn_down matrices (0 PLE/norm/QKV, testing reverse cross-domain transfer)", hv2_70_raw),
        ("composed_hv2_70_plus_sym_clean", "ZERO-RETRAINING COMPOSITION: Harmony v2 70 core matrices + channel-clean Symbolic Zone 2+3 (Z2_null_KV14 + Z3_FFN1340)", composed_hv2_sym),
    ]

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    s5b = json.loads((STAGE5_DIR / "stage5b_uv_chimera_results.json").read_text())
    out_path = OUT_DIR / "carbon_test2_full70_rescue_and_composition.json"

    app = baseline.controller(baseline.MEASURED)
    mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
    mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
    touched: set[str] = set()

    results_arms: dict[str, Any] = {
        "stock_reference": s5b["arms"]["stock_reference"],
    }

    try:
        for arm_id, desc, d_map in arms_spec:
            # Acquire GPU 0 lock per arm so peer is never starved between arms!
            with lock_path.open("a+") as lock_fd:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                t_a = time.monotonic()
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                sym_sum, p2_res, da_res = eval_unified_60_batch(
                    sym_h1_cases, p2_panel, dna_arith_cases, mem_arg, (mem_fd,), env, f"ct2-{arm_id}"
                )
                dt = time.monotonic() - t_a

            dna_s = da_res["by_domain"]["antiparallel_dna_indel_frame"]
            ari_s = da_res["by_domain"]["nonframe_3digit_alternating_arith"]
            tA = p2_res["by_tier"]["A"]["exact"]
            tB = p2_res["by_tier"]["B"]["exact"]
            tC = p2_res["by_tier"]["C"]["exact"]

            print(
                f"  [{arm_id:30s}] ({dt:5.1f}s) | "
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
                        "carrier_filter_70mat_median_frob_kept": round(med_frob, 4),
                        "carrier_filter_70mat_median_bg_suppression_x": round(med_supp, 2),
                        "carrier_filter_per_matrix": filter_stats,
                        "arms": results_arms,
                    },
                    indent=2,
                )
                + "\n"
            )
    finally:
        os.close(mem_fd)

    print(f"\nCompleted Carbon Cross-Test 2 -> {out_path} in {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
