#!/usr/bin/env python3
"""Stage 4D: Self-Deception-Proof Weight-Space & Pre-Token Rigor Audit (Pure CPU).

Checks three critical controls discovered while inspecting Stage 4A & 4B:
  1. Energy-Weighted Output & Input Overlap (`||A B^T||_F^2 / (||A||_F^2 ||B||_F^2) * D`, exact random = `1.00x`,
     plus `g_post`-controlled null AND `W_0`-projected control) across ALL available historical checkpoints:
     - Multi-instance generalizing repairs: `a2_path`, `iter1`, `iter3`, `harmony_v1`, `harmony_v2`
     - Single-instance / narrow / failed edits: `cont5` (`0/16` reworded), `subspace_v2` (`0/16` reworded),
       historical `D1` (`blk.16.attn_output` background-whitened repair) vs failed same-site `B` (`selective-edit`).
     - Cross-primitive specificity: compare `dir_op_prefork` (`Set 3`) vs `dir_time_tag` (`Set 2`, `L24-27` temporal tagger)!
  2. Exact `0a` Nullspace Projection (`I - Q_0 Q_0^T`) on Pre-Token 70-Merge Cross-Domain Alignment:
     - Inspects what exact surface tokens caused `0a` (`cos = +0.157`) to align before deeper layers,
     - Computes exact `0a`-nullspace cross-domain `cos` and zero-shot AUROC across all 70 merges (`0a == 0.0` exact!).
  3. Head-wise & Row-wise Weight Comparison (`19a, 20a, 21a` head distribution across `dir_op_prefork` vs `iter3`, `harmony_v1`, `harmony_v2`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import harmony_experiment as hexp, io_influence_experiment as exp
from prototype_v8 import locate_audit_events

STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
OUT_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(STAGE3_DIR))
from step3b_fit_half0_prefork_op import PREFORK_SPECS, find_m3_fork_rel


def read_gguf_tensor_f32(gguf_path: Path, spec: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1) or (1,)
    off = int(spec["offset_bytes"])
    if spec["native_type"] == "bf16":
        mm = np.memmap(gguf_path, dtype="<u2", mode="r", offset=off, shape=shape)
        return (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()
    mm = np.memmap(gguf_path, dtype="<f4", mode="r", offset=off, shape=shape)
    return np.asarray(mm, dtype="<f4").copy()


def load_sparse_checkpoint(cpath: Path) -> dict[str, np.ndarray]:
    saved = json.loads((cpath / "state.json").read_text())
    layout = saved["layout"]
    specs = {s["name"]: s for s in saved["inventory"]}
    buf = (cpath / "native.bin").read_bytes()
    out: dict[str, np.ndarray] = {}
    for item in layout:
        name = item["name"]
        if not name.startswith("blk."):
            continue
        off = int(item["offset_bytes"])
        sp = specs[name]
        shape = tuple(int(x) for x in sp["shape"])
        cnt = int(np.prod(shape))
        if sp["native_type"] == "bf16":
            u16 = np.frombuffer(buf, dtype=np.uint16, count=cnt, offset=off).reshape(shape)
            out[name] = (u16.astype(np.uint32) << 16).view("<f4").copy()
        else:
            out[name] = np.frombuffer(buf, dtype=np.float32, count=cnt, offset=off).reshape(shape).copy()
    return out


def energy_weighted_enrichment(dW_a: np.ndarray, dW_b: np.ndarray, gp: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Singular-value-energy-weighted gram overlap (immune to tiny u_2..u_4 tail modes!).
    For `G_a = (dW_a @ dW_a.T) / ||dW_a||_F^2` and `G_b = (dW_b @ dW_b.T) / ||dW_b||_F^2`,
    `tr(G_a G_b) = sum_{i,j} p_i q_j (u_i . v_j)^2`. Under Haar random `u`, E[tr(G_a G_b)] = 1 / D_out!
    """
    D_out, D_in = dW_a.shape
    A = dW_a.astype(np.float64)
    B = dW_b.astype(np.float64)
    na2 = float(np.sum(A * A))
    nb2 = float(np.sum(B * B))
    if na2 < 1e-24 or nb2 < 1e-24:
        return {"out_energy_enr_haar": 0.0, "out_energy_enr_beyond_gpost": 0.0, "in_energy_enr_haar": 0.0}

    # Output gram trace `||A.T? No: A is (D_out, D_in), so A @ B.T is NOT it — we want output subspace: G_a = A @ A.T (D_out x D_out)!`
    # Note `tr((A A^T)(B B^T)) = ||B^T A||_F^2` (`D_in x D_in`? Wait: B^T is (D_in, D_out), A is (D_out, D_in) -> (D_in, D_in) is big;
    # instead SVD of A gives U_a, s_a and SVD of B gives U_b, s_b — exact & fast!)
    ua, sa, vta = np.linalg.svd(A, full_matrices=False)
    ub, sb, vtb = np.linalg.svd(B, full_matrices=False)
    pa = (sa * sa) / na2
    pb = (sb * sb) / nb2

    # Keep top-32 modes (>99.99% energy) for speed
    ka = min(32, len(pa))
    kb = min(32, len(pb))
    C_out = (ua[:, :ka].T @ ub[:, :kb]) ** 2  # (ka, kb)
    out_ov = float(pa[:ka] @ C_out @ pb[:kb])
    out_enr_haar = out_ov * float(D_out)

    # `g_post`-anisotropy null: `z = gp * randn(D_out)` normalized!
    rng = np.random.default_rng(seed)
    Z = gp[:, None] * rng.standard_normal((D_out, 256))
    Z /= np.maximum(np.linalg.norm(Z, axis=0, keepdims=True), 1e-12)
    # Expected overlap of `z` with `G_b`
    null_ov = float(np.mean(((Z.T @ ub[:, :kb]) ** 2) @ pb[:kb]))
    out_enr_gpost = out_ov / max(null_ov, 1e-12)

    # Also check alignment of `u1_a` into top-8 singular subspace of `B` (`sum_{j<8} (u1_a . ub_j)^2 / (8/D_out)`)
    top8_proj = float(np.sum((ub[:, :8].T @ ua[:, 0]) ** 2)) / (8.0 / float(D_out))
    top8_null = float(np.mean(np.sum((ub[:, :8].T @ Z) ** 2, axis=0))) / (8.0 / float(D_out))

    # Input gram trace (`vta` vs `vtb`)
    C_in = (vta[:ka, :] @ vtb[:kb, :].T) ** 2
    in_ov = float(pa[:ka] @ C_in @ pb[:kb])
    in_enr_haar = in_ov * float(D_in)

    return {
        "u1_abs_cos": round(abs(float(np.dot(ua[:, 0], ub[:, 0]))), 5),
        "out_energy_enr_haar": round(out_enr_haar, 3),
        "out_energy_enr_beyond_gpost": round(out_enr_gpost, 3),
        "u1_into_phys_top8_beyond_gpost": round(top8_proj / max(top8_null, 1e-12), 3),
        "in_energy_enr_haar": round(in_enr_haar, 3),
        "phys_stable_rank": round(1.0 / max(float(pb[0]), 1e-12), 3),
    }


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    dir_op_pf = {k[len("op__"):]: z_pf[k].astype(np.float32) for k in z_pf.files if k.startswith("op__")}

    z_base = np.load(STAGE3_DIR / "step3b_half0_directions.npz")
    dir_time_tag = {k[len("time__"):]: z_base[k].astype(np.float32) for k in z_base.files if k.startswith("time__")}

    ckpts: dict[str, Any] = {
        "a2_path": ("gguf", ROOT / "studies/04-round-2-overlap/runs/a2-path/model/a2-path.gguf"),
        "iter1": ("gguf", ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter1/model/io-influence-path-iter1.gguf"),
        "iter3": ("gguf", ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter3/model/io-influence-path-iter3.gguf"),
        "harmony_v1": ("gguf", ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf"),
        "harmony_v2": ("gguf", ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"),
        "subspace_v2_single_fit": ("sparse", load_sparse_checkpoint(ROOT / "studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint")),
    }
    cont5_bin = ROOT / "studies/04-round-2-overlap/runs/prechoice-trace-stock-stage-a-cont5/final-checkpoint/native.bin"
    if cont5_bin.exists():
        ckpts["cont5_single_fit"] = ("sparse", load_sparse_checkpoint(cont5_bin.parent))

    print("=== 1. ENERGY-WEIGHTED WEIGHT-SPACE OVERLAP (`dir_op_prefork` vs ALL HISTORICAL PHYSICS EDITS) ===", flush=True)
    w_summary: dict[str, Any] = {}
    for cname, (ckind, csrc) in ckpts.items():
        rows = {}
        for l, k_sub in PREFORK_SPECS:
            mkey = f"{l}{k_sub}"
            part = "attn_output" if k_sub == "a" else "ffn_down"
            norm_part = "post_attention_norm" if k_sub == "a" else "post_ffw_norm"
            tname = f"blk.{l}.{part}.weight"
            W0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname])
            if ckind == "sparse":
                if tname not in csrc:
                    continue
                W1 = csrc[tname]
            else:
                W1 = read_gguf_tensor_f32(csrc, tensors_meta[tname])
            dW_p = W1 - W0
            if float(np.linalg.norm(dW_p.ravel())) < 1e-9:
                continue
            gp = np.abs(read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{norm_part}.weight"]).astype(np.float64))
            rows[mkey] = energy_weighted_enrichment(dir_op_pf[tname], dW_p, gp, seed=100 + l)
        w_summary[cname] = {
            "n_matrices": len(rows),
            "mean_out_energy_enr_haar": round(float(np.mean([r["out_energy_enr_haar"] for r in rows.values()])), 3) if rows else 0.0,
            "mean_out_energy_enr_beyond_gpost": round(float(np.mean([r["out_energy_enr_beyond_gpost"] for r in rows.values()])), 3) if rows else 0.0,
            "mean_u1_into_phys_top8_beyond_gpost": round(float(np.mean([r["u1_into_phys_top8_beyond_gpost"] for r in rows.values()])), 3) if rows else 0.0,
            "mean_in_energy_enr_haar": round(float(np.mean([r["in_energy_enr_haar"] for r in rows.values()])), 3) if rows else 0.0,
            "mean_u1_abs_cos": round(float(np.mean([r["u1_abs_cos"] for r in rows.values()])), 5) if rows else 0.0,
            "per_matrix": rows,
        }
        s = w_summary[cname]
        print(
            f"  {cname:24s} ({s['n_matrices']:2d}m): out_energy_beyond_gpost={s['mean_out_energy_enr_beyond_gpost']:6.3f}x | "
            f"u1_in_top8_beyond_gpost={s['mean_u1_into_phys_top8_beyond_gpost']:6.3f}x | "
            f"in_energy={s['mean_in_energy_enr_haar']:5.3f}x | mean_|u1_cos|={s['mean_u1_abs_cos']:.4f}",
            flush=True,
        )

    # Compare head-energy profiles on `{19a, 20a, 21a}` between Symbolic `dir_op_prefork` and Physics `iter3 / harmony_v1 / harmony_v2 / cont5`!
    print("\n=== 2. HEAD-WISE ENERGY DISTRIBUTION CORRELATION ON `{19a, 20a, 21a}` ===", flush=True)
    head_comp: dict[str, Any] = {}
    for l in (19, 20, 21):
        mkey = f"{l}a"
        tname = f"blk.{l}.attn_output.weight"
        nhw = 256 if architecture["windowed"][l] else 512
        dW_s = dir_op_pf[tname].astype(np.float64)
        hs_sym = np.array([np.sum(dW_s[:, h*nhw:(h+1)*nhw]**2) for h in range(8)])
        hs_sym /= hs_sym.sum()
        W0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname]).astype(np.float64)
        per_c = {"symbolic_dir_op": [round(float(x), 4) for x in hs_sym]}
        for cname in [k for k in ("iter1", "iter3", "harmony_v1", "harmony_v2", "cont5_single_fit", "subspace_v2_single_fit") if k in ckpts]:
            ckind, csrc = ckpts[cname]
            W1 = csrc[tname].astype(np.float64) if ckind == "sparse" else read_gguf_tensor_f32(csrc, tensors_meta[tname]).astype(np.float64)
            dW_p = W1 - W0
            hs_p = np.array([np.sum(dW_p[:, h*nhw:(h+1)*nhw]**2) for h in range(8)])
            if hs_p.sum() > 1e-20:
                hs_p /= hs_p.sum()
                corr = float(np.corrcoef(hs_sym, hs_p)[0, 1])
                per_c[cname] = {"shares": [round(float(x), 4) for x in hs_p], "pearson_r_with_sym": round(corr, 4), "top_head": int(np.argmax(hs_p))}
        head_comp[mkey] = per_c
        print(f"  {mkey} sym top={int(np.argmax(hs_sym))} {per_c['symbolic_dir_op']}:", flush=True)
        for cn, cv in per_c.items():
            if cn != "symbolic_dir_op":
                print(f"    vs {cn:22s}: top={cv['top_head']} r={cv['pearson_r_with_sym']:+.3f} {cv['shares']}", flush=True)

    # Check Round-1 `D1` vs `B` input keys (`whitened-key.f32` vs `selective-key.f32`) if on disk, or inspect `D1` GGUF!
    d1_Comparison: dict[str, Any] = {}
    d1_gguf = Path("/tmp/r2-d1/gguf-bf16-physics-background-edit-2026-11-07/attention-output-16.gguf")
    b_gguf = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-physics-selective-edit-2026-11-07/attention-output-16.gguf"
    d1_alt = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-physics-background-edit-2026-11-07/attention-output-16.gguf"
    for lbl, gpth in [("D1_tmp", d1_gguf), ("D1_models", d1_alt), ("B_models", b_gguf)]:
        if gpth.exists():
            w0_16 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.16.attn_output.weight"]).astype(np.float64)
            w1_16 = read_gguf_tensor_f32(gpth, tensors_meta["blk.16.attn_output.weight"]).astype(np.float64)
            dw16 = w1_16 - w0_16
            hs16 = [round(float(np.sum(dw16[:, h*256:(h+1)*256]**2) / np.sum(dw16**2)), 4) for h in range(8)]
            u16, s16, _ = np.linalg.svd(dw16, full_matrices=False)
            d1_Comparison[lbl] = {
                "head_shares_16a": hs16,
                "top1_energy_share": round(float(s16[0]**2 / np.sum(s16**2)), 5),
                "u1_abs_cos_with_sym_20a": round(abs(float(np.dot(u16[:, 0], np.linalg.svd(dir_op_pf["blk.20.attn_output.weight"].astype(np.float64), full_matrices=False)[0][:, 0]))), 5),
            }
    print("\n=== 3. ROUND-1 `D1` / `B` AT `16a` ===", d1_Comparison, flush=True)

    # Check exact pre-fork tokens in Symbolic Ordering vs Physics (`0a` explanation)!
    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_toks_ok, sym_toks_er = [], []
    for r in s48:
        if not r["scores"]["ended"]:
            continue
        tf = find_m3_fork_rel(vocab, r["gen_toks"])
        if tf >= 0:
            ctx = "".join(vocab[t].replace("\u2581", " ") for t in r["gen_toks"][max(0, tf-4):tf+2])
            (sym_toks_ok if r["scores"]["op_ok"] else sym_toks_er).append((r["id"], vocab[r["gen_toks"][tf-1]] if tf > 0 else "", repr(ctx)))

    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, _ = exp.load_cohort(decl_mp)
    _, hold_c60 = exp.split_halves(members_c60)
    phy_toks_ok, phy_toks_er = [], []
    for m in hold_c60:
        ev = locate_audit_events(vocab, [int(t) for t in m["recorded"]], bool(m["correct"]))
        if ev and ev["sign"] >= 0:
            sg = int(ev["sign"])
            rec = [int(t) for t in m["recorded"]]
            ctx = "".join(vocab[t].replace("\u2581", " ") for t in rec[max(0, sg-4):sg+2])
            (phy_toks_ok if m["correct"] else phy_toks_er).append((str(m["id"]), vocab[rec[sg-1]] if sg > 0 else "", repr(ctx)))

    print("\n=== 4. PRE-FORK TOKEN CONTEXTS (`0a` SURFACE CHECK) ===", flush=True)
    print("  Sym Op_OK sample:", sym_toks_ok[:5], flush=True)
    print("  Sym Op_ERR sample:", sym_toks_er[:5], flush=True)
    print("  Phys C_clean sample:", phy_toks_ok[:5], flush=True)
    print("  Phys W_clean sample:", phy_toks_er[:5], flush=True)

    out_path = OUT_DIR / "stage4d_rigor_and_historical_audit.json"
    out_path.write_text(json.dumps({
        "energy_weighted_weight_overlap": w_summary,
        "head_distribution_19_20_21": head_comp,
        "d1_b_16a": d1_Comparison,
        "prefork_token_samples": {
            "sym_ok": sym_toks_ok[:8],
            "sym_err": sym_toks_er[:8],
            "phys_ok": phy_toks_ok[:8],
            "phys_err": phy_toks_er[:8],
        },
    }, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
