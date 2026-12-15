#!/usr/bin/env python3
"""Stage 4A: Direct Weight Reading, Historical Physics Alignment, & Pre-Token Cross-Domain Geometry.

Strictly read-only (`0` training, `0` model files modified). Investigates Points 1, 4, and 5:
  1. Direct Weight Anatomy of Frozen Symbolic Instrument `dir_op_prefork` (`{2f,5f,6a,6f,7f,13a,13f,19a,20a,21a}`):
     - Exact SVD rank/spectrum (`sigma_1^2 / ||dW||_F^2`, stable rank, participation ratio).
     - Per-head (`h = 0..7`) energy distribution inside `6a, 13a, 19a, 20a, 21a` (`attn_output`).
     - Alignment of each matrix's residual write vector `u_1` with Stock's `post_norm` gain coordinates
       (visible write vs muted RMS-denominator regulatory sink!) AND downstream `ffn_gate` vs `ffn_up` vs `attn_q`
       (including exact coupling into `FFN20` row 1207 and row 195!).
  2. Pure Weight-Space Alignment Against Historical Physics Checkpoints (`D1`, `a2-path`, `iter3`, `subspace_v2`, `harmony_v1`, `harmony_v2`):
     - Signed Frobenius cosine AND top-4 singular subspace enrichment (`(||U_sym^T U_phys||_F^2 / 4) / (4 / D)`,
       exact analytical random baseline = `1.0x`) between zero-number Symbolic `dir_op_prefork` and Physics weight edits!
     - Cross-layer residual write alignment against `D1` (`blk.16.attn_output`).
  3. Pre-Token Cross-Domain Shared Computation Across All 70 Merges (`0a..34f`):
     - Compares `axis_sym[m]` (at `t_m3_fork`, BEFORE Move-3 deduction starts on `Ada/Ben/Atlas/Argos`) against
       `axis_phys[m]` (at `S2_pre`, BEFORE `+` vs `-` is emitted on unseen `Clean-60-v2` Half-1 physics!).
     - Measures `cos(axis_sym[m], axis_phys[m])` (z-score in R^1536, `1/sqrt(1536) = 0.0255`) AND bidirectional
       zero-shot cross-domain AUROC (`Symbolic axis -> Physics C vs W`, `Physics axis -> Symbolic Half-1 OK vs ERR`).
     - Inspects what `KV_{13,14}` tokens the dominant `dir_op_prefork` heads of `19a, 20a, 21a` attend to at both forks!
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
from pipeline.weight_edit import harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, rms_norm
from prototype_v8 import locate_audit_events

STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
OUT_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(STAGE3_DIR))
from step3b_fit_half0 import locate_events_v2
from step3b_fit_half0_prefork_op import PREFORK_SPECS, find_m3_fork_rel


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def read_gguf_tensor_f32(gguf_path: Path, spec: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1) or (1,)
    off = int(spec["offset_bytes"])
    if spec["native_type"] == "bf16":
        mm = np.memmap(gguf_path, dtype="<u2", mode="r", offset=off, shape=shape)
        return (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()
    mm = np.memmap(gguf_path, dtype="<f4", mode="r", offset=off, shape=shape)
    return np.asarray(mm, dtype="<f4").copy()


def load_subspace_v2_dict() -> dict[str, np.ndarray]:
    cpath = ROOT / "studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint"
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


def svd_anatomy(M: np.ndarray, k_top: int = 4) -> dict[str, Any]:
    u, s, vt = np.linalg.svd(M.astype(np.float64), full_matrices=False)
    s2 = s * s
    tot = float(np.sum(s2))
    sr = tot / max(float(s2[0]), 1e-30)
    pr = (tot * tot) / max(float(np.sum(s2 * s2)), 1e-30)
    return {
        "u_top": u[:, :k_top],
        "vt_top": vt[:k_top, :],
        "s_top8": [round(float(x), 6) for x in s[:8]],
        "top1_energy_share": round(float(s2[0] / max(tot, 1e-30)), 5),
        "top4_energy_share": round(float(s2[:4].sum() / max(tot, 1e-30)), 5),
        "stable_rank": round(sr, 4),
        "participation_ratio": round(pr, 4),
    }


def subspace_enrichment(U_a: np.ndarray, U_b: np.ndarray) -> tuple[float, float]:
    """Compare two `D x k` orthonormal bases: returns `(raw_overlap_in_0_1, enrichment_over_Haar_random)`."""
    k = U_a.shape[1]
    D = U_a.shape[0]
    ov = float(np.sum((U_a.T @ U_b) ** 2)) / float(k)
    rand_exp = float(k) / float(D)
    return round(ov, 6), round(ov / rand_exp, 3)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    dir_op_pf = {k[len("op__"):]: z_pf[k].astype(np.float32) for k in z_pf.files if k.startswith("op__")}

    # ==================== PART 1: DIRECT WEIGHT READING OF `dir_op_prefork` & STOCK ====================
    print("=== PART 1: DIRECT WEIGHT ANATOMY OF `dir_op_prefork` & STOCK COUPLINGS ===", flush=True)
    svd_cache: dict[str, dict[str, Any]] = {}
    part1_report: dict[str, Any] = {}

    # Preload Stock FFN20 weights to check coupling into row 1207 (denominator sink) & row 195 (loud control)!
    w_ffn20_gate = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.20.ffn_gate.weight"])  # (12288, 1536)
    w_ffn20_up = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.20.ffn_up.weight"])      # (12288, 1536)
    w_ffn20_down = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.20.ffn_down.weight"])  # (1536, 12288)
    w_ffn20_norm = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.20.ffn_norm.weight"])  # (1536,)

    for l, k_sub in PREFORK_SPECS:
        mkey = f"{l}{k_sub}"
        part = "attn_output" if k_sub == "a" else "ffn_down"
        norm_part = "post_attention_norm" if k_sub == "a" else "post_ffw_norm"
        tname = f"blk.{l}.{part}.weight"
        dW = dir_op_pf[tname]  # (1536, d_in)
        W0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname])
        g_post = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{norm_part}.weight"])

        sv = svd_anatomy(dW, k_top=4)
        svd_cache[tname] = sv
        u1 = sv["u_top"][:, 0]  # (1536,) dominant pre-RMS write direction
        v1 = sv["vt_top"][0, :]  # (d_in,) dominant input read direction

        # Check post-norm visibility vs denominator-sink muting!
        # In Gemma 4, post-RMS write is `g_post * u1 / rms(u1)`!
        # For an isotropic unit vector `||u||=1`, `rms(u) = 1/sqrt(1536)`, so visible post-norm gain is `||g_post * u1|| / ||g_post||_rms`!
        g_rms = float(np.sqrt(np.mean(g_post.astype(np.float64) ** 2)))
        u1_post_gain_ratio = float(np.linalg.norm(g_post.astype(np.float64) * u1) / max(g_rms, 1e-12))
        min_coord = int(np.argmin(np.abs(g_post)))
        sink_frac_u1 = float(u1[min_coord] ** 2)

        # Head distribution if `attn_output`!
        head_shares = None
        dominant_heads = None
        if k_sub == "a":
            nhw = 256 if architecture["windowed"][l] else 512
            hs = []
            tot_e = float(np.sum(dW.astype(np.float64) ** 2))
            for h in range(8):
                sh = float(np.sum(dW[:, h * nhw : (h + 1) * nhw].astype(np.float64) ** 2) / max(tot_e, 1e-30))
                hs.append(round(sh, 4))
            head_shares = hs
            dominant_heads = sorted(range(8), key=lambda h: hs[h], reverse=True)[:3]

        # Downstream coupling of post-norm emitted direction `w_emit = (g_post * u1) / norm(g_post * u1)` into next layer `(l+1)`
        w_emit = (g_post.astype(np.float64) * u1)
        w_emit = w_emit / max(float(np.linalg.norm(w_emit)), 1e-12)
        next_couplings = {}
        if l + 1 < 35:
            an_next = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l+1}.attn_norm.weight"]).astype(np.float64)
            fn_next = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l+1}.ffn_norm.weight"]).astype(np.float64)
            wq_next = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l+1}.attn_q.weight"]).astype(np.float64)
            wg_next = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l+1}.ffn_gate.weight"]).astype(np.float64)
            wu_next = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l+1}.ffn_up.weight"]).astype(np.float64)
            # RMS-normalized amplification ratio vs isotropic unit vector (`||W (g * w_emit)|| / (||W diag(g)||_F / sqrt(1536))`)
            def amp_ratio(W_m: np.ndarray, g_n: np.ndarray) -> float:
                num = float(np.linalg.norm(W_m @ (g_n * w_emit)))
                den = float(np.linalg.norm(W_m * g_n[None, :]) / math.sqrt(1536.0))
                return round(num / max(den, 1e-12), 4)
            next_couplings = {
                "to_next_attn_q_amp": amp_ratio(wq_next, an_next),
                "to_next_ffn_gate_amp": amp_ratio(wg_next, fn_next),
                "to_next_ffn_up_amp": amp_ratio(wu_next, fn_next),
            }

        # Special check at `19a` and `20a`: how strongly does `w_emit` couple into `FFN20` (and specifically rows 1207 & 195)?
        ffn20_info = None
        if mkey in ("19a", "20a"):
            v_into_20 = w_ffn20_norm.astype(np.float64) * w_emit
            g20_resp = np.abs(w_ffn20_gate.astype(np.float64) @ v_into_20)
            u20_resp = np.abs(w_ffn20_up.astype(np.float64) @ v_into_20)
            comb20 = g20_resp * u20_resp
            top_neurons_20 = [int(i) for i in np.argsort(comb20)[::-1][:8]]
            rank_1207 = int(np.sum(comb20 >= comb20[1207]))
            rank_195 = int(np.sum(comb20 >= comb20[195]))
            ffn20_info = {
                "top8_ffn20_neurons_excited": top_neurons_20,
                "row_1207_percentile": round(100.0 * (1.0 - rank_1207 / 12288.0), 2),
                "row_195_percentile": round(100.0 * (1.0 - rank_195 / 12288.0), 2),
            }

        part1_report[mkey] = {
            "tensor": tname,
            "top1_energy_share": sv["top1_energy_share"],
            "top4_energy_share": sv["top4_energy_share"],
            "stable_rank": sv["stable_rank"],
            "participation_ratio": sv["participation_ratio"],
            "post_norm_visible_gain_ratio": round(u1_post_gain_ratio, 4),
            "sink_coord_energy_frac": round(sink_frac_u1, 6),
            "head_energy_shares": head_shares,
            "dominant_heads": dominant_heads,
            "next_layer_couplings": next_couplings,
            "ffn20_coupling": ffn20_info,
        }
        print(
            f"  {mkey:4s} | top1={sv['top1_energy_share']:.3f} sr={sv['stable_rank']:.2f} | "
            f"vis_gain={u1_post_gain_ratio:.3f} sink_u1^2={sink_frac_u1:.5f} | "
            f"heads={dominant_heads} {head_shares if head_shares else ''} | next={next_couplings}",
            flush=True,
        )

    # ==================== PART 2: PURE WEIGHT-SPACE ALIGNMENT AGAINST HISTORICAL PHYSICS REPAIRS ====================
    print("\n=== PART 2: PURE WEIGHT-SPACE ALIGNMENT (`dir_op_prefork` [Symbolic] vs Physics Checkpoints) ===", flush=True)
    hist_ggufs = {
        "a2_path": ROOT / "studies/04-round-2-overlap/runs/a2-path/model/a2-path.gguf",
        "iter3": ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter3/model/io-influence-path-iter3.gguf",
        "harmony_v1": ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf",
        "harmony_v2": ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf",
    }
    sub_v2_weights = load_subspace_v2_dict()
    part2_report: dict[str, Any] = {"by_checkpoint": {}, "d1_residual_write_alignment": {}}

    for cname, cpath in list(hist_ggufs.items()) + [("subspace_v2", None)]:
        per_m = {}
        u_enr_list, v_enr_list, f_cos_list = [], [], []
        for l, k_sub in PREFORK_SPECS:
            mkey = f"{l}{k_sub}"
            part = "attn_output" if k_sub == "a" else "ffn_down"
            tname = f"blk.{l}.{part}.weight"
            W0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname])
            if cname == "subspace_v2":
                if tname not in sub_v2_weights:
                    continue
                W1 = sub_v2_weights[tname]
            else:
                W1 = read_gguf_tensor_f32(cpath, tensors_meta[tname])
            dW_phys = (W1 - W0).astype(np.float64)
            n_phys = float(np.linalg.norm(dW_phys.ravel()))
            if n_phys < 1e-9:
                continue
            dW_sym = dir_op_pf[tname].astype(np.float64)
            f_cos = float(np.dot(dW_sym.ravel(), dW_phys.ravel()) / (np.linalg.norm(dW_sym.ravel()) * n_phys))
            sv_p = svd_anatomy(dW_phys, k_top=4)
            sv_s = svd_cache[tname]
            u_ov, u_enr = subspace_enrichment(sv_s["u_top"], sv_p["u_top"])
            v_ov, v_enr = subspace_enrichment(sv_s["vt_top"].T, sv_p["vt_top"].T)
            u1_cos = float(np.dot(sv_s["u_top"][:, 0], sv_p["u_top"][:, 0]))
            # Crucial anti-self-deception control: compare against `g_post`-weighted random Gaussian vectors (`MergeIO` null)!
            norm_part = "post_attention_norm" if k_sub == "a" else "post_ffw_norm"
            gp = np.abs(read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{norm_part}.weight"]).astype(np.float64))
            rng = np.random.default_rng(42 + l * 2 + (0 if k_sub == "a" else 1))
            null_ovs = []
            for _ in range(128):
                 Z = gp[:, None] * rng.standard_normal((1536, 4))
                 Q_null, _ = np.linalg.qr(Z)
                 null_ovs.append(float(np.sum((Q_null.T @ sv_p["u_top"]) ** 2)) / 4.0)
            gpost_null_mean = float(np.mean(null_ovs))
            enr_beyond_gpost = round(u_ov / max(gpost_null_mean, 1e-12), 3)
            # Also whiten out `g_post` (`u / gp`) to measure pure pre-gain directional alignment!
            us_w = sv_s["u_top"][:, 0] / np.maximum(gp, 1e-6)
            us_w /= max(float(np.linalg.norm(us_w)), 1e-12)
            Up_w = sv_p["u_top"] / np.maximum(gp[:, None], 1e-6)
            Qp_w, _ = np.linalg.qr(Up_w)
            whitened_proj = float(np.sum((Qp_w.T @ us_w) ** 2)) / (4.0 / 1536.0)
            per_m[mkey] = {
                "frob_cos": round(f_cos, 5),
                "u1_abs_cos": round(abs(u1_cos), 5),
                "out_top4_enrichment_vs_haar": u_enr,
                "out_top4_enrichment_beyond_gpost_null": enr_beyond_gpost,
                "whitened_u1_into_top4_enrichment": round(whitened_proj, 3),
                "in_top4_enrichment_vs_haar": v_enr,
            }
            u_enr_list.append(enr_beyond_gpost)
            v_enr_list.append(v_enr)
            f_cos_list.append(f_cos)
        part2_report["by_checkpoint"][cname] = {
            "shared_edited_matrices": len(per_m),
            "mean_out_top4_enrichment_x": round(float(np.mean(u_enr_list)), 3) if u_enr_list else 0.0,
            "mean_in_top4_enrichment_x": round(float(np.mean(v_enr_list)), 3) if v_enr_list else 0.0,
            "mean_frob_cos": round(float(np.mean(f_cos_list)), 5) if f_cos_list else 0.0,
            "per_matrix": per_m,
        }
        print(
            f"  vs {cname:12s} ({len(per_m):2d} matrices): out_subspace_enrichment = {part2_report['by_checkpoint'][cname]['mean_out_top4_enrichment_x']:6.2f}x "
            f"(random=1.00x) | in_subspace_enrichment = {part2_report['by_checkpoint'][cname]['mean_in_top4_enrichment_x']:6.2f}x | "
            f"mean_frob_cos = {part2_report['by_checkpoint'][cname]['mean_frob_cos']:+.5f}",
            flush=True,
        )

    # Also check D1 (`blk.16.attn_output`) residual write vector `u1_D1` against `dir_op_prefork`'s `u_top`!
    d1_path = Path("/tmp/r2-d1/gguf-bf16-physics-background-edit-2026-11-07/attention-output-16.gguf")
    if d1_path.exists():
        w0_16a = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta["blk.16.attn_output.weight"])
        w1_16a = read_gguf_tensor_f32(d1_path, tensors_meta["blk.16.attn_output.weight"])
        sv_d1 = svd_anatomy(w1_16a - w0_16a, k_top=4)
        for l, k_sub in PREFORK_SPECS:
            mkey = f"{l}{k_sub}"
            part = "attn_output" if k_sub == "a" else "ffn_down"
            tname = f"blk.{l}.{part}.weight"
            _, u_enr = subspace_enrichment(svd_cache[tname]["u_top"], sv_d1["u_top"])
            c11 = abs(float(np.dot(svd_cache[tname]["u_top"][:, 0], sv_d1["u_top"][:, 0])))
            part2_report["d1_residual_write_alignment"][mkey] = {"u1_abs_cos": round(c11, 5), "top4_enrichment_x": u_enr}
        print("  D1 (`16a`) residual write alignment vs `dir_op_prefork`:", part2_report["d1_residual_write_alignment"], flush=True)

    # ==================== PART 3: PRE-TOKEN SHARED COMPUTATION ACROSS ALL 70 MERGES ====================
    print("\n=== PART 3: PRE-TOKEN CROSS-DOMAIN COMPUTATIONAL AXIS ALIGNMENT (`Symbolic t_m3_fork` <-> `Physics S2_pre`) ===", flush=True)
    # Load Symbolic Ordering 48-panel Stock records (`Half 0` & `Half 1`)
    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_recs = []
    active_toks: set[int] = set()
    for r in s48:
        if not r["scores"]["ended"]:
            continue
        tf = find_m3_fork_rel(vocab, r["gen_toks"])
        if tf < 0:
            continue
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        fs = p_toks + r["gen_toks"][:-1]
        active_toks.update(fs)
        sym_recs.append({"id": r["id"], "half": r["half"], "op_ok": bool(r["scores"]["op_ok"]),
                         "pos": len(p_toks) - 1 + tf, "full_seq": fs, "p_len": len(p_toks)})

    # Load `Clean-60-v2` Unseen Half-1 Physics (`15 C_clean + 15 W_clean`) at strictly causal pre-choice `S2_pre`!
    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, _ = exp.load_cohort(decl_mp)
    _, hold_c60 = exp.split_halves(members_c60)
    phys_h1 = []
    for m in hold_c60:
        ev = locate_audit_events(vocab, [int(t) for t in m["recorded"]], bool(m["correct"]))
        if ev is None or ev["sign"] < 0:
            continue
        fs = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(fs)
        phys_h1.append({"id": str(m["id"]), "correct": bool(m["correct"]),
                        "pos": len(m["tokens"]) - 1 + int(ev["sign"]), "full_seq": fs, "p_len": len(m["tokens"])})

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")

        def capture_70_turns_and_attn(recs: list[dict[str, Any]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
            turns = np.zeros((len(recs), 70, 1536), dtype=np.float64)
            attn_focus = []
            with torch.no_grad():
                for idx, rec in enumerate(recs):
                    fs = rec["full_seq"]
                    L = len(fs)
                    pos = rec["pos"]
                    x = model.rows("token_embd.weight", fs) * math.sqrt(model.width)
                    per = model.per_layer_input(x, fs)
                    kc = {}
                    foc = {"id": rec["id"]}
                    for l in range(35):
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
                        b = a + model.feed_forward(l, a)

                        for ks, (hi, ho) in enumerate(((x[pos], a[pos]), (a[pos], b[pos]))):
                            ui = hi.double() / hi.double().norm().clamp_min(1e-12)
                            uo = ho.double() / ho.double().norm().clamp_min(1e-12)
                            turns[idx, 2 * l + ks] = (uo - ui).cpu().numpy()

                        if l in (19, 20, 21) and idx < 4:
                            # Record top attended token strings for dominant head of `dir_op_prefork`!
                            dom_h = part1_report[f"{l}a"]["dominant_heads"][0]
                            p_row = probs[dom_h, pos, :pos + 1].double().cpu().numpy()
                            # Exclude BOS token 0 to inspect content tokens!
                            top_pos = [int(tp) for tp in np.argsort(p_row[1:])[::-1][:5] + 1]
                            foc[f"L{l}.H{dom_h}"] = [
                                {"pos": tp, "in_prompt": tp < rec["p_len"], "prob": round(float(p_row[tp]), 4),
                                 "tok": vocab[fs[tp]].replace("\u2581", " "),
                                 "ctx": "".join(vocab[t].replace("\u2581", " ") for t in fs[max(0, tp-2):min(L, tp+3)])}
                                for tp in top_pos
                            ]

                        c_out = b + model.third(l, b, per[:, l])
                        x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out
                    if idx < 4:
                        attn_focus.append(foc)
            return turns, attn_focus

        sym_turns, sym_focus = capture_70_turns_and_attn(sym_recs)
        phys_turns, phys_focus = capture_70_turns_and_attn(phys_recs := phys_h1)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Pooled unlabeled `0a` ridge projector so neither domain's surface tokens leak!
    X0_pool = np.concatenate([sym_turns[:, 0, :], phys_turns[:, 0, :]], axis=0)
    X0c = X0_pool - X0_pool.mean(0, keepdims=True)
    cov0 = (X0c.T @ X0c) / float(X0c.shape[0])
    lam0 = float(np.trace(cov0)) / 1536.0
    P_perp = lam0 * np.linalg.inv(cov0 + max(lam0, 1e-18) * np.eye(1536))

    sym_h0_ok = [i for i, r in enumerate(sym_recs) if r["half"] == 0 and r["op_ok"]]
    sym_h0_er = [i for i, r in enumerate(sym_recs) if r["half"] == 0 and not r["op_ok"]]
    sym_h1_ok = [i for i, r in enumerate(sym_recs) if r["half"] == 1 and r["op_ok"]]
    sym_h1_er = [i for i, r in enumerate(sym_recs) if r["half"] == 1 and not r["op_ok"]]
    phy_ok = [i for i, r in enumerate(phys_recs) if r["correct"]]
    phy_er = [i for i, r in enumerate(phys_recs) if not r["correct"]]

    cross_70 = []
    for m in range(70):
        mkey = f"{m // 2}{'a' if m % 2 == 0 else 'f'}"
        Ts = (sym_turns[:, m, :] - sym_turns[:, m, :].mean(0, keepdims=True)) @ P_perp
        Tp = (phys_turns[:, m, :] - phys_turns[:, m, :].mean(0, keepdims=True)) @ P_perp

        ax_sym = Ts[sym_h0_ok].mean(0) - Ts[sym_h0_er].mean(0)
        ax_phy = Tp[phy_ok].mean(0) - Tp[phy_er].mean(0)
        ax_sym_u = ax_sym / max(float(np.linalg.norm(ax_sym)), 1e-12)
        ax_phy_u = ax_phy / max(float(np.linalg.norm(ax_phy)), 1e-12)

        c_sp = float(np.dot(ax_sym_u, ax_phy_u))
        z_sp = c_sp * math.sqrt(1536.0)

        # Zero-shot cross-domain scoring!
        auc_sym_to_phy = auroc([float(np.dot(Tp[i], ax_sym_u)) for i in phy_ok], [float(np.dot(Tp[j], ax_sym_u)) for j in phy_er])
        auc_phy_to_sym_h1 = auroc([float(np.dot(Ts[i], ax_phy_u)) for i in sym_h1_ok], [float(np.dot(Ts[j], ax_phy_u)) for j in sym_h1_er])

        cross_70.append({
            "merge": mkey, "layer": m // 2, "kind": "a" if m % 2 == 0 else "f",
            "cos_sym_vs_phys": round(c_sp, 5),
            "z_score_1536d": round(z_sp, 3),
            "auroc_symH0_axis_on_unseen_physH1": round(auc_sym_to_phy, 4),
            "auroc_phys_axis_on_unseen_symH1": round(auc_phy_to_sym_h1, 4),
        })

    print(f"  Control 0a: cos={cross_70[0]['cos_sym_vs_phys']:+.4f} (z={cross_70[0]['z_score_1536d']:+.2f}), sym->phys AUROC={cross_70[0]['auroc_symH0_axis_on_unseen_physH1']:.4f}", flush=True)
    top_cross = sorted(cross_70[1:], key=lambda x: x["cos_sym_vs_phys"], reverse=True)
    print("  Top 15 merges by POSITIVE pre-token `cos(axis_sym_H0, axis_phys_H1)` (`z = cos * sqrt(1536)`):", flush=True)
    for row in top_cross[:15]:
        print(
            f"    {row['merge']:4s} | cos={row['cos_sym_vs_phys']:+.4f} (z={row['z_score_1536d']:+5.2f}σ) | "
            f"SymAxis->Phys AUROC={row['auroc_symH0_axis_on_unseen_physH1']:.4f} | PhysAxis->SymH1 AUROC={row['auroc_phys_axis_on_unseen_symH1']:.4f}",
            flush=True,
        )

    out_payload = {
        "part1_instrument_weight_anatomy": part1_report,
        "part2_historical_physics_weight_alignment": part2_report,
        "part3_cross_domain_pretoken_70merges": {
            "control_0a": cross_70[0],
            "top20_by_cos": top_cross[:20],
            "bottom10_by_cos": top_cross[-10:],
            "all_70": cross_70,
            "dominant_head_attention_focus_symbolic": sym_focus,
            "dominant_head_attention_focus_physics": phys_focus,
        },
    }
    out_file = OUT_DIR / "stage4a_weights_and_shared_geometry.json"
    out_file.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\nSaved {out_file}", flush=True)


if __name__ == "__main__":
    main()
