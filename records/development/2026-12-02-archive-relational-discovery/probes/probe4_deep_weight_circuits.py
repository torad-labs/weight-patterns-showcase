#!/usr/bin/env python3
"""Stage 1A Probe 4: Deep Weight-Space Circuit & Weight-Delta Reading Across Stock & Edited Models.

Directly reads the native BF16/F32 weight matrices (zero GPU, pure weight-space linear algebra) of:
  - Stock Gemma 4 E2B (`google_gemma-4-E2B-it-bf16.gguf`)
  - `D1` (`/tmp/r2-d1/gguf-bf16-physics-background-edit-2026-11-07/attention-output-16.gguf`)
  - Disjoint `E -> T` (`attn-only` & `ffn-only` transplants: `resume-174` minus `continuation-4` sparse overrides)
  - `a2-path` (`a2-path.gguf`), `iter3` (`io-influence-path-iter3.gguf`),
  - `harmony_v1` (`layerwise-harmony-clean60-v1/working/best.gguf`),
  - `harmony_v2` (`layerwise-harmony-clean60-v2/working/best.gguf`).

Questions asked directly of the weights:
  1. What is Stock's Layer-4 39.2% quadratic (`cos(gate, up) > 0.3`) FFN circuit doing?
  2. What is Stock's L13 (sliding KV) & L14 (global KV + bottleneck) weight spectrum encoding?
  3. Inside `D1` (`blk.16.attn_output`):
     - How is `D1`'s energy distributed across the 8 attention heads of Layer 16?
     - When composed with Stock's shared KV producer `blk.13.attn_v` (`ΔW_O16^(h) @ W_V13`) and downstream
       Layer 16..20 `ffn_gate` vs `ffn_up` and Global Layer 19 `attn_q`, does `D1` push GATES (`ffn_gate`, `attn_q`)
       more than VALUES (`ffn_up`), and what vocabulary concepts align with `D1`'s write vector `u` and read vector `V13^T q`?
  4. Inside `E -> T` (`attn-only` 35 matrices & `ffn-only` 35 matrices):
     - Which layers carry the actual weight displacement? Is it concentrated or distributed?
     - Do `D1`'s write direction and `(T - E)`'s write directions or downstream gate couplings intersect in weight space?
  5. Inside `harmony_v2` vs `harmony_v1` vs `iter3`:
     - Why did `harmony_v2` turn final climbs into additions (`E_rough + PE_climb`)? Which weight families (`inp_gate`,
       `attn_q`, `ffn_gate`, `ffn_up`, `ffn_down`, `attn_output`) moved most, and did `harmony_v2` overwrite conditional
       context gates (`ffn_gate` / `inp_gate` / `attn_q`) vs value channels?
"""
from __future__ import annotations

import json
from pathlib import Path
import gguf
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
STOCK_PATH = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"
D1_PATH = Path("/tmp/r2-d1/gguf-bf16-physics-background-edit-2026-11-07/attention-output-16.gguf")
A2_PATH = ROOT / "studies/04-round-2-overlap/runs/a2-path/model/a2-path.gguf"
ITER3_PATH = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter3/model/io-influence-path-iter3.gguf"
HV1_PATH = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf"
HV2_PATH = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"


def load_tensor(tmap: dict[str, gguf.ReaderTensor], name: str) -> np.ndarray:
    t = tmap[name]
    arr = t.data
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return np.array(arr, dtype=np.float32, copy=True)
    elif t.tensor_type == gguf.GGMLQuantizationType.BF16:
        u16 = arr.view(np.uint16)
        return torch.from_numpy(np.array(u16, copy=True)).view(torch.bfloat16).float().numpy()
    raise ValueError(t.tensor_type)


def stable_rank(M: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    u, s, vt = np.linalg.svd(M.astype(np.float64), full_matrices=False)
    s2 = s * s
    tot = float(np.sum(s2))
    sr = tot / float(s2[0]) if tot > 1e-24 else 0.0
    pr = (tot * tot) / float(np.sum(s2 * s2)) if tot > 1e-24 else 0.0
    return sr, pr, u, s, vt


def top_tokens(vec_1536: np.ndarray, emb: np.ndarray, out_norm: np.ndarray, tok: Tokenizer, k: int = 8) -> tuple[list[str], list[str]]:
    """Project a 1536-D residual-space vector against normalized token_embd rows (both + and - ends)."""
    v = vec_1536.astype(np.float32)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    # Raw cosine with token_embd rows (shape: 262144 x 1536)
    # Note: do chunked matmul to keep memory tiny!
    n_vocab = emb.shape[0]
    scores = np.empty(n_vocab, dtype=np.float32)
    chunk = 32768
    for i in range(0, n_vocab, chunk):
        sub = emb[i : i + chunk]
        norms = np.linalg.norm(sub, axis=1)
        scores[i : i + chunk] = (sub @ v) / np.maximum(norms, 1e-8)
    pos_idx = np.argsort(scores)[-k:][::-1]
    neg_idx = np.argsort(scores)[:k]
    pos_toks = [f"{repr(tok.id_to_token(int(i)))}({scores[i]:+.3f})" for i in pos_idx]
    neg_toks = [f"{repr(tok.id_to_token(int(i)))}({scores[i]:+.3f})" for i in neg_idx]
    return pos_toks, neg_toks


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    r_stk = gguf.GGUFReader(str(STOCK_PATH), "r")
    t_stk = {t.name: t for t in r_stk.tensors}

    print("Loading token_embd for semantic projection (mmap->BF16->chunked)...")
    emb_f32 = load_tensor(t_stk, "token_embd.weight")  # shape (262144, 1536)
    out_norm = load_tensor(t_stk, "output_norm.weight")
    print("  token_embd loaded:", emb_f32.shape)

    # ==================== 1. STOCK ANOMALIES: L4 QUADRATIC NEURONS & L13/L14 KV BOTTLENECK ====================
    print("\n=== 1. STOCK GEMMA 4 WEIGHT ANATOMY: LAYER 4 QUADRATIC NEURONS & L13/L14 BOTTLENECK ===")
    wg4 = load_tensor(t_stk, "blk.4.ffn_gate.weight")  # (6144, 1536)
    wu4 = load_tensor(t_stk, "blk.4.ffn_up.weight")    # (6144, 1536)
    wd4 = load_tensor(t_stk, "blk.4.ffn_down.weight")  # (1536, 6144)
    c4 = np.sum(wg4 * wu4, axis=1) / np.maximum(np.linalg.norm(wg4, axis=1) * np.linalg.norm(wu4, axis=1), 1e-12)
    print(f"Layer 4 cos(gate_j, up_j) percentiles [p1, p5, p25, p50, p75, p95, p99]: {np.round(np.percentile(c4, [1,5,25,50,75,95,99]), 4)}")
    print(f"  frac cos > +0.3: {np.mean(c4 > 0.3):.1%}, frac cos < -0.3: {np.mean(c4 < -0.3):.1%}, max={c4.max():+.4f}, min={c4.min():+.4f}")

    # Contrast with Layer 16 and Layer 20 and Layer 30!
    for l in (14, 16, 20, 30):
        wgl = load_tensor(t_stk, f"blk.{l}.ffn_gate.weight")
        wul = load_tensor(t_stk, f"blk.{l}.ffn_up.weight")
        cl = np.sum(wgl * wul, axis=1) / np.maximum(np.linalg.norm(wgl, axis=1) * np.linalg.norm(wul, axis=1), 1e-12)
        print(f"Layer {l:2d} cos(gate_j, up_j) percentiles [p1, p5, p50, p95, p99]: {np.round(np.percentile(cl, [1,5,50,95,99]), 4)} | >+0.3:{np.mean(cl>0.3):.1%} <-0.3:{np.mean(cl<-0.3):.1%}")

    # Check spectral rank of L13 & L14 shared KV projections (the universal memory bottleneck for L15..34!)
    for l, kind in [(13, "Sliding KV producer -> 16 layers"), (14, "Global KV producer -> 4 layers")]:
        wk = load_tensor(t_stk, f"blk.{l}.attn_k.weight")
        wv = load_tensor(t_stk, f"blk.{l}.attn_v.weight")
        sr_k, pr_k, _, sk, _ = stable_rank(wk)
        sr_v, pr_v, _, sv, _ = stable_rank(wv)
        print(f"Layer {l} ({kind}): W_k shape={wk.shape} SR={sr_k:.1f} PR={pr_k:.1f} top3_s={np.round(sk[:3],2)} | W_v shape={wv.shape} SR={sr_v:.1f} PR={pr_v:.1f} top3_s={np.round(sv[:3],2)}")

    # ==================== 2. READING D1'S EXACT WEIGHT DELTA IN STOCK'S CIRCUIT COORDINATES ====================
    print("\n=== 2. READING D1 (`blk.16.attn_output`) DIRECTLY IN WEIGHT SPACE ===")
    if D1_PATH.exists():
        r_d1 = gguf.GGUFReader(str(D1_PATH), "r")
        t_d1 = {t.name: t for t in r_d1.tensors}
        wo16_stk = load_tensor(t_stk, "blk.16.attn_output.weight")  # shape (1536, 2048) in PyTorch convention!
        wo16_d1 = load_tensor(t_d1, "blk.16.attn_output.weight")
        dW_d1 = wo16_d1 - wo16_stk
        print(f"wo16 shape={wo16_stk.shape}, ||dW_d1||_F={np.linalg.norm(dW_d1):.6f}, rel={np.linalg.norm(dW_d1)/np.linalg.norm(wo16_stk):.6%}")
        sr_d1, pr_d1, u_d1, s_d1, vt_d1 = stable_rank(dW_d1)
        print(f"dW_d1 SVD: top5 singular values = {np.round(s_d1[:5], 6)}, SR={sr_d1:.3f}, PR={pr_d1:.3f} (rank-1 energy share = {s_d1[0]**2 / np.sum(s_d1**2):.2%})")

        u0 = u_d1[:, 0]   # 1536-D residual write vector (pre-post_attention_norm)
        v0 = vt_d1[0, :]  # 2048-D concat-8-heads read vector!
        # Multiply u0 by post_attention_norm[16] * layer_output_scale[16] to get exact residual-stream write direction!
        pan16 = load_tensor(t_stk, "blk.16.post_attention_norm.weight")
        u0_eff = u0 * pan16

        # Head-by-head breakdown across the 8 heads (each 256 dims)!
        head_energy = [float(np.sum(v0[h*256:(h+1)*256]**2)) for h in range(8)]
        print("D1 read-key energy share across the 8 heads of Layer 16:", [f"H{h}:{e:.1%}" for h, e in enumerate(head_energy)])

        # Compose each head's read key with shared sliding Value matrix blk.13.attn_v (shape 256 x 1536) & ffn_norm/attn_norm!
        wv13 = load_tensor(t_stk, "blk.13.attn_v.weight")  # (256, 1536)
        an13 = load_tensor(t_stk, "blk.13.attn_norm.weight")
        for h in np.argsort(head_energy)[::-1][:3]:
            vh = v0[h*256:(h+1)*256]
            # Source token residual read direction through V_13: (W_V13^T @ vh) * attn_norm_13
            src_dir = (wv13.T @ vh) * an13
            pos_t, neg_t = top_tokens(src_dir, emb_f32, out_norm, tok, k=6)
            print(f"  Head {h} ({head_energy[h]:.1%}) V13-pullback token concepts (+): {pos_t}")
            print(f"  Head {h} ({head_energy[h]:.1%}) V13-pullback token concepts (-): {neg_t}")

        pos_u, neg_u = top_tokens(u0_eff, emb_f32, out_norm, tok, k=8)
        print(f"  D1 effective residual WRITE vector u0_eff token concepts (+): {pos_u}")
        print(f"  D1 effective residual WRITE vector u0_eff token concepts (-): {neg_u}")

        # CRITICAL ROUTING TEST IN WEIGHT SPACE:
        # Does D1's write vector u0_eff align preferentially with downstream FFN GATES vs FFN UP, or Global Q19, or PLE inp_gate?
        print("\n  --- Downstream Weight-Space Coupling of D1's Write Vector u0_eff (vs isotropic baseline 1/sqrt(1536)=0.0255) ---")
        for l in range(16, 35):
            fn_l = load_tensor(t_stk, f"blk.{l}.ffn_norm.weight")
            an_l = load_tensor(t_stk, f"blk.{l}.attn_norm.weight")
            u_f = u0_eff * fn_l; u_f /= max(float(np.linalg.norm(u_f)), 1e-12)
            u_a = u0_eff * an_l; u_a /= max(float(np.linalg.norm(u_a)), 1e-12)
            u_raw = u0_eff / max(float(np.linalg.norm(u0_eff)), 1e-12)

            wg = load_tensor(t_stk, f"blk.{l}.ffn_gate.weight")
            wu = load_tensor(t_stk, f"blk.{l}.ffn_up.weight")
            wq = load_tensor(t_stk, f"blk.{l}.attn_q.weight")
            wig = load_tensor(t_stk, f"blk.{l}.inp_gate.weight")

            # RMS cosine of u with rows of W_gate, W_up, W_q, W_inp_gate
            rms_cos_g = float(np.sqrt(np.mean(((wg @ u_f) / np.maximum(np.linalg.norm(wg, axis=1), 1e-12)) ** 2)))
            rms_cos_u = float(np.sqrt(np.mean(((wu @ u_f) / np.maximum(np.linalg.norm(wu, axis=1), 1e-12)) ** 2)))
            rms_cos_q = float(np.sqrt(np.mean(((wq @ u_a) / np.maximum(np.linalg.norm(wq, axis=1), 1e-12)) ** 2)))
            rms_cos_ple = float(np.sqrt(np.mean(((wig @ u_raw) / np.maximum(np.linalg.norm(wig, axis=1), 1e-12)) ** 2)))
            max_cos_g = float(np.max(np.abs((wg @ u_f) / np.maximum(np.linalg.norm(wg, axis=1), 1e-12))))
            max_cos_u = float(np.max(np.abs((wu @ u_f) / np.maximum(np.linalg.norm(wu, axis=1), 1e-12))))
            if l in (16, 17, 18, 19, 20, 24, 29, 30, 32, 33, 34):
                print(f"    L{l:02d} | RMS_cos: gate={rms_cos_g:.4f} up={rms_cos_u:.4f} (g/u={rms_cos_g/rms_cos_u:.2f}x) attn_q={rms_cos_q:.4f} ple_gate={rms_cos_ple:.4f} | max|cos|: gate={max_cos_g:.3f} up={max_cos_u:.3f}")

    # ==================== 3. DISJOINT E -> T TRANSPLANTS (ATTN-ONLY & FFN-ONLY) IN WEIGHT SPACE ====================
    print("\n=== 3. DISJOINT E -> T WEIGHT DELTAS (`continuation-4` -> `resume-174`) ===")
    e_npz = np.load(ROOT / "studies/04-round-2-overlap/runs/vector-chance-empirical-eta-continuation-4/final-overrides.npz")
    t_npz = np.load(ROOT / "studies/04-round-2-overlap/runs/vector-chance-ffn-resume-174/final-overrides.npz")
    print("E override keys sample:", e_npz.files[:8])
    fam_json = json.loads((ROOT / "records/development/2026-11-17-descent-sign-swap/families.json").read_text())
    print("families.json top-level keys:", list(fam_json.keys()))
    if "families" in fam_json:
        for fk, fv in fam_json["families"].items():
            print(f"  Family {fk}: { {k: fv[k] for k in fv if not isinstance(fv[k], (list, dict))} }")
            if "matrices" in fv or "per_tensor" in fv:
                lst = fv.get("matrices") or fv.get("per_tensor")
                if isinstance(lst, list):
                    top_m = sorted(lst, key=lambda x: -float(x.get("l2_sq", x.get("changed_count", 0))))[:6]
                    print(f"    Top 6 tensors in {fk}: {top_m}")

    # ==================== 4. WEIGHT-FAMILY ENERGY PROFILE ACROSS A2-PATH, ITER3, HARMONY_V1, HARMONY_V2 ====================
    print("\n=== 4. WEIGHT-DELTA FAMILY DISTRIBUTION: ITER3 vs HARMONY_V1 vs HARMONY_V2 ===")
    ckpts = [
        ("a2_path", A2_PATH),
        ("iter3", ITER3_PATH),
        ("harmony_v1", HV1_PATH),
        ("harmony_v2", HV2_PATH),
    ]
    fams = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "inp_gate", "proj"]
    for cname, cpath in ckpts:
        if not cpath.exists():
            continue
        rc = gguf.GGUFReader(str(cpath), "r")
        tc = {t.name: t for t in rc.tensors}
        fam_rel = {f: [] for f in fams}
        band_rel = {"L00_12": [], "L13_14_KVneck": [], "L15_23_mid": [], "L24_34_late": []}
        top_edits = []
        for l in range(35):
            for f in fams:
                tname = f"blk.{l}.{f}.weight"
                if tname not in tc or tname not in t_stk:
                    continue
                # Quick raw uint16 diff check first to skip untouched tensors in 0.1 ms!
                if np.array_equal(tc[tname].data, t_stk[tname].data):
                    fam_rel[f].append(0.0)
                    continue
                ws = load_tensor(t_stk, tname)
                wc = load_tensor(tc, tname)
                dw = wc - ws
                rel = float(np.linalg.norm(dw) / max(float(np.linalg.norm(ws)), 1e-12))
                fam_rel[f].append(rel)
                if l <= 12: band_rel["L00_12"].append(rel)
                elif l <= 14: band_rel["L13_14_KVneck"].append(rel)
                elif l <= 23: band_rel["L15_23_mid"].append(rel)
                else: band_rel["L24_34_late"].append(rel)
                top_edits.append((rel, tname, dw if rel > 0.0005 and f in ("attn_output", "ffn_down", "inp_gate", "ffn_gate") and l in (13,14,15,16,20,30) else None))
        top_edits.sort(key=lambda x: -x[0])
        fam_str = " ".join(f"{f}:{np.mean(fam_rel[f])*100:.3f}%" for f in fams if fam_rel[f] and np.max(fam_rel[f]) > 0)
        band_str = " ".join(f"{bk}:{np.mean(bv)*100:.3f}%(max {np.max(bv)*100:.2f}%)" for bk, bv in band_rel.items() if bv)
        print(f"\n[{cname}]")
        print(f"  Mean dW/W by family: {fam_str}")
        print(f"  Mean dW/W by band (changed): {band_str}")
        print(f"  Top 8 largest relative edits: {[(t, f'{r*100:.3f}%') for r, t, _ in top_edits[:8]]}")

        # Check direct Frobenius inner product at blk.16.attn_output with D1!
        if D1_PATH.exists() and not np.array_equal(tc["blk.16.attn_output.weight"].data, t_stk["blk.16.attn_output.weight"].data):
            dw16_c = load_tensor(tc, "blk.16.attn_output.weight") - wo16_stk
            fcos = float(np.sum(dw16_c * dW_d1) / (np.linalg.norm(dw16_c) * np.linalg.norm(dW_d1)))
            sr16, pr16, u16_c, s16_c, _ = stable_rank(dw16_c)
            ucos = float(np.abs(np.dot(u16_c[:, 0], u0)))
            print(f"  At blk.16.attn_output vs D1: Frob_cos={fcos:+.4f}, |cos(top1_write_u, D1_u0)|={ucos:.4f}, dw16 SR={sr16:.2f} PR={pr16:.2f}")


if __name__ == "__main__":
    main()
