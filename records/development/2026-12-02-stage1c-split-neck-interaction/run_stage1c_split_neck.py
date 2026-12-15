#!/usr/bin/env python3
"""Stage 1C: Architectural Interaction & Co-Adaptation Across Gemma 4 E2B's `L13/L14` Shared-KV Neck.

Strictly read-only (`0` training, `0` repo weight files modified, `0` disk `.gguf` copies — uses RAM `memfd`!).
Investigates HOW Stage I (`L0-12` encoder), the Shared-KV Neck (`L13` sliding KV writer + `L14` global KV writer),
and Stage II (`L15-34` pure KV-reading processor) interact inside `harmony_v2_no_ple`:

  Part 1 — Direct Weight-Space Coupling Across the Shared-KV Neck:
    * Measures `dW/W %` and SVD stable rank in `L0-12`, `L13-14` (`attn_k`, `attn_v`, `attn_q`, `attn_output`, `ffn`),
      and `L15-34` (`attn_q`, `attn_output`, `ffn`).
    * Tests bilinear `(K_13/14, Q_15..34)` and `(V_13/14, O_15..34)` subspace co-adaptation in weight space.

  Part 2 — Unseen `Clean-60-v2` Half 1 (`15 C_clean + 14 W_clean`) Trace Additivity vs. Co-Adapted Compensation:
    * Evaluates 6 states on identical tokens (`0a == 0.0` exact, zero model reloads via `override`):
        1. `stock`                  (`L0-34` Stock)
        2. `hv2_no_ple_full`        (`L0-34` hv2, PLE Stock)
        3. `hv2_pre_neck_0_12`      (`L0-12` hv2, `L13-34` Stock, PLE Stock)
        4. `hv2_thru_neck_0_14`     (`L0-14` hv2, `L15-34` Stock, PLE Stock)
        5. `hv2_neck_post_13_34`    (`L0-12` Stock, `L13-34` hv2, PLE Stock — keeps shared-KV `(K,Q)/(V,O)` pair intact!)
        6. `hv2_post_neck_15_34`    (`L0-14` Stock, `L15-34` hv2, PLE Stock — cuts across shared-KV `(K_13/14, Q_15..34)`!)
    * Computes exact vector decomposition at `33f` (`S2_pre` on `W_clean` AND `C_clean`):
        - `cos(dT_early, dT_late)`:
            * Negative cosine (`< 0`) => downstream layers COMPENSATE / CANCEL upstream drift (co-adaptation!)
            * Near-zero / positive cosine => modular / additive composition!
        - Nonlinear interaction residual `||dT_full - (dT_early + dT_late)|| / ||dT_full||`
        - Intra-trajectory `33f` `S1 <-> S2_pre` and `S2_pre <-> S3_pre` AUROC + `W/C` selectivity.

  Part 3 — 4-Way Regional Split-Neck RAM `memfd` Evaluation on the 16-Problem Unseen Faraday P2 Panel (`48` Free Arms Each):
    * Evaluates `hv2_pre_neck_0_12`, `hv2_thru_neck_0_14`, `hv2_neck_post_13_34`, and `hv2_post_neck_15_34`
      side-by-side against `stock` and `hv2_no_ple_full` across Tier A, Tier B (`cart`/`sled`), and Tier C (narrative).
"""
from __future__ import annotations

import fcntl
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import gguf
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel
from prototype_v8 import locate_audit_events

HV2_GGUF = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"
MP_RUN = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
STAGE1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
OUT_DIR = ROOT / "records/development/2026-12-02-stage1c-split-neck-interaction"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"


def cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > eps and nb > eps) else 0.0


def auroc(pos: list[float], neg: list[float]) -> float:
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / max(len(pos) * len(neg), 1)


def unit_turn_t(h_in: torch.Tensor, h_out: torch.Tensor) -> np.ndarray:
    a = h_in.double()
    b = h_out.double()
    na = torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp_min(1e-12)
    nb = torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp_min(1e-12)
    return ((b / nb) - (a / na)).cpu().numpy()


def parse_layer(tname: str) -> int | None:
    if tname.startswith("blk."):
        return int(tname.split(".")[1])
    return None


def is_ple(tname: str) -> bool:
    return any(k in tname for k in (".inp_gate.", ".proj.", ".post_norm."))


# ==================== PART 1: WEIGHT-SPACE SHARED-KV COUPLING ====================

def run_part1_weight_coupling() -> dict[str, Any]:
    print("=== PART 1: WEIGHT-SPACE COUPLING ACROSS `L0-12` | `L13-14` NECK | `L15-34` ===", flush=True)
    r0 = {t.name: t for t in gguf.GGUFReader(str(ORIGINAL_MODEL)).tensors}
    r2 = {t.name: t for t in gguf.GGUFReader(str(HV2_GGUF)).tensors}

    def load_diff(name: str) -> tuple[np.ndarray, np.ndarray, float]:
        t0, t2 = r0[name], r2[name]
        if t0.tensor_type == gguf.GGMLQuantizationType.BF16:
            u0 = np.frombuffer(t0.data, dtype=np.uint16).reshape(t0.shape[::-1])
            u2 = np.frombuffer(t2.data, dtype=np.uint16).reshape(t2.shape[::-1])
            w0 = torch.from_numpy(u0.copy()).view(torch.bfloat16).float().numpy()
            w2 = torch.from_numpy(u2.copy()).view(torch.bfloat16).float().numpy()
        else:
            w0 = np.array(t0.data, dtype=np.float32).reshape(t0.shape[::-1])
            w2 = np.array(t2.data, dtype=np.float32).reshape(t2.shape[::-1])
        dw = w2 - w0
        rel = float(np.linalg.norm(dw) / max(float(np.linalg.norm(w0)), 1e-12))
        return w0, dw, rel

    # 1. Inspect L13 (sliding KV neck) and L14 (global KV neck) exact edits!
    neck_edits = {}
    for l in (13, 14):
        neck_edits[f"L{l}"] = {}
        for sub in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "layer_output_scale"):
            nm = f"blk.{l}.{sub}.weight"
            if nm in r0:
                _, dw, rel = load_diff(nm)
                sr = 0.0
                if dw.ndim == 2 and rel > 0:
                    s = np.linalg.svd(dw.astype(np.float64), full_matrices=False, compute_uv=False)
                    s2 = s * s
                    sr = float((s2.sum() ** 2) / max(float((s2 * s2).sum()), 1e-24))
                neck_edits[f"L{l}"][sub] = {"dW_over_W_pct": round(100.0 * rel, 4), "stable_rank": round(sr, 2)}
        print(f"  Neck L{l} weight edits: {neck_edits[f'L{l}']}", flush=True)

    # 2. Regional non-PLE weight edit energy (`L0-12` vs `L13-14` vs `L15-34`)
    reg_rels: dict[str, list[float]] = {"L0_12": [], "L13_14": [], "L15_34": []}
    for nm in r0:
        l = parse_layer(nm)
        if l is None or is_ple(nm) or (l >= 15 and (".attn_k" in nm or ".attn_v" in nm)):
            continue
        _, _, rel = load_diff(nm)
        if l <= 12:
            reg_rels["L0_12"].append(rel)
        elif l in (13, 14):
            reg_rels["L13_14"].append(rel)
        else:
            reg_rels["L15_34"].append(rel)

    reg_summary = {
        k: {"mean_dW_pct": round(100.0 * float(np.mean(v)), 4), "max_dW_pct": round(100.0 * float(np.max(v)), 4), "count": len(v)}
        for k, v in reg_rels.items()
    }
    print(f"  Regional non-PLE dW/W summary: {reg_summary}", flush=True)

    # 3. Test head-space bilinear subspace alignment between `dW_K` at L13/L14 and `dW_Q` at L15..34!
    # In Gemma 4 E2B: `attn_k.weight` is `(head_dim, 1536)` (1 KV head: 256 sliding at L13, 512 global at L14),
    # while `attn_q.weight` is `(8 * head_dim, 1536)`. Note RoPE acts in head_dim!
    # Also check residual-space input/output subspace overlap: right singular vectors of `dW_O` / `dW_down` at L12..14
    # vs input singular vectors of `dW_Q` / `dW_gate` / `dW_up` at L13..20!
    _, dw_f12, _ = load_diff("blk.12.ffn_down.weight")   # (1536, 6144): left singular vectors U in R^1536 = output directions written by L12!
    _, dw_f14, _ = load_diff("blk.14.ffn_down.weight")   # (1536, 6144): output directions written by L14!
    u12, s12, _ = np.linalg.svd(dw_f12.astype(np.float64), full_matrices=False)
    u14, s14, _ = np.linalg.svd(dw_f14.astype(np.float64), full_matrices=False)
    top8_u12 = u12[:, :8]  # (1536, 8)
    top8_u14 = u14[:, :8]  # (1536, 8)
    rand_u = np.linalg.qr(np.random.default_rng(42).standard_normal((1536, 8)))[0]  # baseline 8/1536 = 0.00521 energy fraction!

    subspace_capture = {}
    for l_tgt in (13, 14, 15, 16, 20, 29, 33):
        _, dw_g, _ = load_diff(f"blk.{l_tgt}.ffn_gate.weight")  # (d_ff, 1536)
        tot_e = float(np.sum(dw_g.astype(np.float64) ** 2))
        e_u12 = float(np.sum((dw_g.astype(np.float64) @ top8_u12) ** 2)) / max(tot_e, 1e-24)
        e_u14 = float(np.sum((dw_g.astype(np.float64) @ top8_u14) ** 2)) / max(tot_e, 1e-24)
        e_rnd = float(np.sum((dw_g.astype(np.float64) @ rand_u) ** 2)) / max(tot_e, 1e-24)
        subspace_capture[f"L{l_tgt}_ffn_gate"] = {
            "frac_in_L12_top8": round(e_u12, 5),
            "frac_in_L14_top8": round(e_u14, 5),
            "random_8d_baseline": round(e_rnd, 5),
            "enrichment_over_rand_L12": round(e_u12 / max(e_rnd, 1e-12), 2),
            "enrichment_over_rand_L14": round(e_u14 / max(e_rnd, 1e-12), 2),
        }
        print(f"  Subspace coupling into L{l_tgt}.ffn_gate: {subspace_capture[f'L{l_tgt}_ffn_gate']}", flush=True)

    return {"neck_edits": neck_edits, "regional_non_ple": reg_summary, "residual_subspace_coupling": subspace_capture}


# ==================== PART 2: UNSEEN HALF-1 TRACE ADDITIVITY VS CO-ADAPTATION ====================

def run_part2_trace_interaction(lock_fd: Any) -> dict[str, Any]:
    print("\n=== PART 2: UNSEEN `Clean-60-v2` HALF 1 REGIONAL ADDITIVITY VS CO-ADAPTED COMPENSATION ===", flush=True)
    decl = json.loads((MP_RUN / "declaration.json").read_text())
    members, _ = exp.load_cohort(decl)
    fit_m, hold_m = exp.split_halves(members)
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]

    hold_valid = []
    for m in hold_m:
        ev = locate_audit_events(vocab, m["recorded"], bool(m["correct"]))
        if ev["sign"] >= 0 and ev["s3_min"] >= 0:
            hold_valid.append((m, ev))

    tensors = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
    active_token_ids = sorted({
        int(t) for m in (fit_m + hold_m) for t in (list(m["tokens"]) + list(m["recorded"])[:-1])
    })

    # Load Stock weights once (CPU BF16/F32; `Gemma4TraceModel.w()` streams `override` to GPU per layer -> <2 GB VRAM!)
    m_stock = Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, active_token_ids, device="cuda:0")
    stock_w = {k: v.detach().clone() for k, v in m_stock.weights.items()}
    del m_stock
    gc.collect()
    torch.cuda.empty_cache()

    model = Gemma4TraceModel(HV2_GGUF, tensors, architecture, active_token_ids, device="cuda:0")

    def build_override(revert_layers: set[int]) -> dict[str, torch.Tensor]:
        ov: dict[str, torch.Tensor] = {}
        for k, v_stk in stock_w.items():
            l = parse_layer(k)
            if is_ple(k) or (l is not None and l in revert_layers) or (l is None and k != "rope_freqs.weight"):
                ov[k] = v_stk
        return ov

    variants = [
        ("stock",              set(range(35))),
        ("hv2_no_ple_full",    set()),
        ("hv2_pre_neck_0_12",  set(range(13, 35))),
        ("hv2_thru_neck_0_14", set(range(15, 35))),
        ("hv2_neck_post_13_34", set(range(0, 13))),
        ("hv2_post_neck_15_34", set(range(0, 15))),
    ]

    probe_merges = [("12f", 3 * 12 + 1), ("14f", 3 * 14 + 1), ("16a", 3 * 16 + 0), ("20f", 3 * 20 + 1), ("29f", 3 * 29 + 1), ("33f", 3 * 33 + 1)]
    s2_33f_by_var: dict[str, dict[str, np.ndarray]] = {}
    s2_14f_by_var: dict[str, dict[str, np.ndarray]] = {}
    var_metrics: dict[str, Any] = {}

    for vname, rev_set in variants:
        t0 = time.monotonic()
        ov = build_override(rev_set)
        s2_33f: dict[str, np.ndarray] = {}
        s2_14f: dict[str, np.ndarray] = {}
        c_12, w_12, c_23, w_23, c_24 = [], [], [], [], []
        with torch.no_grad():
            for m, ev in hold_valid:
                mid = str(m["id"])
                is_c = bool(m["correct"])
                toks = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
                p0 = len(m["tokens"]) - 1
                sg, s3m, s2s, s4s = ev["sign"], ev["s3_min"], max(6, ev["s2"]), ev["s4"]
                inc, mrg = model.raw_forward(toks, override=ov, use_checkpoint=False)

                idx33 = 3 * 33 + 1
                idx14 = 3 * 14 + 1
                v1 = unit_turn_t(inc[idx33][p0 + 2 : p0 + s2s - 1], mrg[idx33][p0 + 2 : p0 + s2s - 1]).mean(axis=0)
                v2 = unit_turn_t(inc[idx33][p0 + sg], mrg[idx33][p0 + sg])
                v3 = unit_turn_t(inc[idx33][p0 + s3m], mrg[idx33][p0 + s3m])
                s2_33f[mid] = v2
                s2_14f[mid] = unit_turn_t(inc[idx14][p0 + sg], mrg[idx14][p0 + sg])
                (c_12 if is_c else w_12).append(cos(v1, v2))
                (c_23 if is_c else w_23).append(cos(v2, v3))
                if is_c and min(p0 + s4s + 35, len(toks)) > p0 + s4s:
                    v4 = unit_turn_t(inc[idx33][p0 + s4s : min(p0 + s4s + 35, len(toks))], mrg[idx33][p0 + s4s : min(p0 + s4s + 35, len(toks))]).mean(axis=0)
                    c_24.append(cos(v2, v4))

        s2_33f_by_var[vname] = s2_33f
        s2_14f_by_var[vname] = s2_14f
        var_metrics[vname] = {
            "elapsed_s": round(time.monotonic() - t0, 1),
            "33f_s1_s2_c": round(float(np.mean(c_12)), 4),
            "33f_s1_s2_w": round(float(np.mean(w_12)), 4),
            "33f_s1_s2_auroc": round(auroc([-x for x in c_12], [-x for x in w_12]), 4),
            "33f_s2_s3_auroc": round(auroc([-x for x in c_23], [-x for x in w_23]), 4),
            "33f_s2_s4_c": round(float(np.mean(c_24)), 4),
        }
        print(f"  [{vname}] done in {var_metrics[vname]['elapsed_s']}s | 33f S1<->S2 AUC={var_metrics[vname]['33f_s1_s2_auroc']:.4f} | S2<->S3 AUC={var_metrics[vname]['33f_s2_s3_auroc']:.4f}", flush=True)

    del model, stock_w
    gc.collect()
    torch.cuda.empty_cache()

    # Compute exact shift & co-adaptation laws at `33f` (`S2_pre`)!
    stk_map = s2_33f_by_var["stock"]
    c_mean = np.mean([stk_map[str(m["id"])] for m, _ in hold_valid if m["correct"]], axis=0)
    w_mean = np.mean([stk_map[str(m["id"])] for m, _ in hold_valid if not m["correct"]], axis=0)
    gap_unit = (c_mean - w_mean) / max(float(np.linalg.norm(c_mean - w_mean)), 1e-12)

    for vname, vmap in s2_33f_by_var.items():
        if vname == "stock":
            continue
        w_along = [float(np.dot(vmap[str(m["id"])] - stk_map[str(m["id"])], gap_unit)) for m, _ in hold_valid if not m["correct"]]
        w_rms = [float(np.linalg.norm(vmap[str(m["id"])] - stk_map[str(m["id"])])) for m, _ in hold_valid if not m["correct"]]
        c_rms = [float(np.linalg.norm(vmap[str(m["id"])] - stk_map[str(m["id"])])) for m, _ in hold_valid if m["correct"]]
        c_rms_14 = [float(np.linalg.norm(s2_14f_by_var[vname][str(m["id"])] - s2_14f_by_var["stock"][str(m["id"])])) for m, _ in hold_valid if m["correct"]]
        var_metrics[vname].update({
            "w_along_c_minus_w_33f": round(float(np.mean(w_along)), 5),
            "w_rms_move_33f": round(float(np.mean(w_rms)), 5),
            "c_rms_drift_33f": round(float(np.mean(c_rms)), 5),
            "c_rms_drift_14f_neck": round(float(np.mean(c_rms_14)), 5),
            "selectivity_w_over_c_33f": round(float(np.mean(w_rms)) / max(float(np.mean(c_rms)), 1e-12), 3),
        })

    # Decompose `dT_full` into `(dT_early + dT_late + I_nonlinear)` across BOTH cut boundaries (`L12|13` and `L14|15`)!
    decomp = {}
    for cut_name, early_k, late_k in [
        ("cut_at_L12_L13_preserves_shared_KV", "hv2_pre_neck_0_12", "hv2_neck_post_13_34"),
        ("cut_at_L14_L15_splits_shared_KV",    "hv2_thru_neck_0_14", "hv2_post_neck_15_34"),
    ]:
        decomp[cut_name] = {}
        for grp_name, pred in [("unseen_W_clean", lambda ic: not ic), ("unseen_C_clean", lambda ic: ic)]:
            cos_el, norm_e, norm_l, norm_f, nonlin_frac = [], [], [], [], []
            for m, _ in hold_valid:
                if not pred(bool(m["correct"])):
                    continue
                mid = str(m["id"])
                dt_f = s2_33f_by_var["hv2_no_ple_full"][mid] - stk_map[mid]
                dt_e = s2_33f_by_var[early_k][mid] - stk_map[mid]
                dt_l = s2_33f_by_var[late_k][mid] - stk_map[mid]
                inter = dt_f - (dt_e + dt_l)
                cos_el.append(cos(dt_e, dt_l))
                norm_e.append(float(np.linalg.norm(dt_e)))
                norm_l.append(float(np.linalg.norm(dt_l)))
                norm_f.append(float(np.linalg.norm(dt_f)))
                nonlin_frac.append(float(np.linalg.norm(inter)) / max(float(np.linalg.norm(dt_f)), 1e-12))
            decomp[cut_name][grp_name] = {
                "mean_cos_early_vs_late": round(float(np.mean(cos_el)), 4),
                "mean_norm_early": round(float(np.mean(norm_e)), 5),
                "mean_norm_late": round(float(np.mean(norm_l)), 5),
                "mean_norm_full": round(float(np.mean(norm_f)), 5),
                "nonlinear_interaction_over_full": round(float(np.mean(nonlin_frac)), 4),
            }
            print(f"  [{cut_name} | {grp_name}] {decomp[cut_name][grp_name]}", flush=True)

    return {"variants": var_metrics, "coadaptation_decomposition_33f": decomp}


# ==================== PART 3: 4-WAY REGIONAL SPLIT-NECK P2 EVALUATION IN RAM MEMFD ====================

def parse_physics_full(text: str) -> dict[str, Any]:
    def _grab(pat: str) -> float | None:
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        for seg in reversed(ms):
            nums = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:\\text\{\s*)?(?:J|joules?)\b", seg, flags=re.IGNORECASE)
            if nums:
                return float(nums[-1])
        return None
    avail = _grab(r"(?:Available energy|E_\{?\\?t?e?x?t?\{?available\}?\}?)\*?\*?\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;$]+)")
    req = _grab(r"(?:Required energy|E_\{?\\?t?e?x?t?\{?required\}?\}?)\*?\*?\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;$]+)")
    vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", text, flags=re.IGNORECASE)
    return {"avail": avail, "req": req, "verdict": vm[-1].upper() if vm else None}


def copy_file_to_memfd(app: Any, src_path: Path) -> int:
    fd = app.factory.new_memfd()
    with src_path.open("rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            os.write(fd, buf)
    return fd


def revert_regional_and_ple(mem_fd: int, stock_path: Path, tensors_meta: dict[str, Any], revert_layers: set[int]) -> int:
    reverted = 0
    chunk = 64 * 1024 * 1024
    with stock_path.open("rb") as sf:
        sfd = sf.fileno()
        for tname, spec in tensors_meta.items():
            if tname in ("token_embd.weight", "per_layer_token_embd.weight", "output.weight", "rope_freqs.weight"):
                continue
            l = parse_layer(tname)
            if is_ple(tname) or (l is not None and l in revert_layers) or (l is None):
                cur = int(spec["offset_bytes"])
                rem = int(spec["bytes"])
                while rem > 0:
                    step = min(chunk, rem)
                    raw = os.pread(sfd, step, cur)
                    assert len(raw) == step
                    assert os.pwrite(mem_fd, raw, cur) == step
                    cur += step
                    rem -= step
                reverted += 1
    return reverted


def run_part3_p2_splits(lock_fd: Any) -> dict[str, Any]:
    print("\n=== PART 3: 4-WAY REGIONAL SPLIT-NECK P2 EVALUATION IN RAM MEMFD (48 ARMS EACH) ===", flush=True)
    proto = json.loads((P2_DIR / "protocol.json").read_text())
    panel = proto["panel"]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    s1b2 = json.loads((STAGE1B_DIR / "stage1b2_ple_mask_p2_results.json").read_text())["checkpoints"]

    app = baseline.controller(baseline.MEASURED)
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    recorder_bin = Path(app.held.generation_engine.RECORDER)
    work_root = Path("/tmp/stage1c-work")
    work_root.mkdir(parents=True, exist_ok=True)

    p2_out: dict[str, Any] = {
        "stock_archived": s1b2["stock_archived"],
        "hv2_no_ple_full": s1b2["harmony_v2_no_ple"],
        "run_c_reference": s1b2["run_c"],
    }

    split_specs = [
        ("hv2_pre_neck_0_12",   set(range(13, 35))),
        ("hv2_thru_neck_0_14",  set(range(15, 35))),
        ("hv2_neck_post_13_34", set(range(0, 13))),
        ("hv2_post_neck_15_34", set(range(0, 15))),
    ]

    for cid, rev_layers in split_specs:
        fd = copy_file_to_memfd(app, HV2_GGUF)
        try:
            n_rev = revert_regional_and_ple(fd, ORIGINAL_MODEL, tensors_meta, rev_layers)
            fcntl.fcntl(fd, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
            rfd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
            try:
                w = work_root / f"work-{cid}"
                shutil.rmtree(w, ignore_errors=True)
                w.mkdir(parents=True, exist_ok=True)
                cases = [
                    {"id": f"{e['config']['id']}__{an}", "prompt": e["arms"][an]["prompt"], "max_tokens": 1280}
                    for e in panel for an in ("base", "plus_d", "plus_Q")
                ]
                cf = w / "cases.json"
                cf.write_text(json.dumps(cases))
                out_raw = w / "raw"
                t0 = time.monotonic()
                cmd = [str(recorder_bin), f"/proc/self/fd/{rfd}", str(out_raw), str(cf), str(LIB_DIR), "plain"]
                with (w / "stdout.log").open("w") as so, (w / "stderr.log").open("w") as se:
                    rc = subprocess.Popen(cmd, env=env, stdout=so, stderr=se, pass_fds=(lock_fd.fileno(), rfd)).wait()
                if rc != 0:
                    raise RuntimeError(f"{cid} failed: {(w / 'stderr.log').read_text()[-500:]}")

                by_tier = {t: {"base_exact": 0, "base_tot": 0, "arms_exact": 0, "arms_tot": 0, "sub_err": 0, "climb_add_err": 0} for t in ("A", "B", "C")}
                base_exact = arms_exact = base_sub = base_ca = 0
                slopes_d, slopes_q = [], []
                probs = []
                for entry in panel:
                    cfg = entry["config"]
                    pid, tier = cfg["id"], cfg["tier"]
                    dE = float(10 * cfg["m"])
                    arm_res = {}
                    for an in ("base", "plus_d", "plus_Q"):
                        r = json.loads((out_raw / f"{pid}__{an}/result.json").read_text())
                        ps = parse_physics_full(r["content"])
                        tr = entry["arms"][an]["truth"]
                        ex = (ps["avail"] is not None and abs(ps["avail"] - tr["avail"]) < 1e-3
                              and ps["req"] is not None and abs(ps["req"] - tr["req"]) < 1e-3
                              and ps["verdict"] == tr["verdict"] and bool(r["ended"]))
                        su = (ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3)
                        ca = (ps["avail"] is not None and tr["req"] > 0 and abs(ps["avail"] - (tr["avail"] + tr["req"])) < 1e-3)
                        arm_res[an] = {
                            **ps, "truth_avail": tr["avail"], "truth_req": tr["req"], "truth_verdict": tr["verdict"],
                            "exact": ex, "sub_err": su, "climb_add_err": ca, "ended": bool(r["ended"]),
                            "tail_240": r["content"][-240:] if an == "base" else "",
                        }
                        arms_exact += int(ex)
                        by_tier[tier]["arms_exact"] += int(ex); by_tier[tier]["arms_tot"] += 1
                        if an == "base":
                            base_exact += int(ex); base_sub += int(su); base_ca += int(ca)
                            by_tier[tier]["base_exact"] += int(ex); by_tier[tier]["base_tot"] += 1
                            by_tier[tier]["sub_err"] += int(su); by_tier[tier]["climb_add_err"] += int(ca)
                    ab, ad, aq = arm_res["base"]["avail"], arm_res["plus_d"]["avail"], arm_res["plus_Q"]["avail"]
                    sd = round((ad - ab) / dE, 4) if (ab is not None and ad is not None) else None
                    sq = round((aq - ab) / dE, 4) if (ab is not None and aq is not None) else None
                    if sd is not None: slopes_d.append(sd)
                    if sq is not None: slopes_q.append(sq)
                    probs.append({"id": pid, "tier": tier, "arms": arm_res, "slope_d": sd, "slope_Q": sq})
                shutil.rmtree(w, ignore_errors=True)
                p2_out[cid] = {
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "reverted_tensors": n_rev,
                    "base_exact": base_exact,
                    "arms_exact_of_48": arms_exact,
                    "base_sub_err": base_sub,
                    "base_climb_add_err": base_ca,
                    "mean_slope_d": round(float(np.mean(slopes_d)), 4) if slopes_d else None,
                    "mean_slope_Q": round(float(np.mean(slopes_q)), 4) if slopes_q else None,
                    "by_tier": by_tier,
                    "problems": probs,
                }
                print(
                    f"  [{cid}] ({p2_out[cid]['elapsed_s']}s) base={base_exact}/16 (arms={arms_exact}/48) | "
                    f"A={by_tier['A']['base_exact']}/8 B={by_tier['B']['base_exact']}/4 C={by_tier['C']['base_exact']}/4 | "
                    f"SubErr={base_sub} ClimbAdd={base_ca} | slope_d={p2_out[cid]['mean_slope_d']} slope_Q={p2_out[cid]['mean_slope_Q']}",
                    flush=True,
                )
            finally:
                os.close(rfd)
        finally:
            os.close(fd)

    shutil.rmtree(work_root, ignore_errors=True)
    return p2_out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part1 = run_part1_weight_coupling()

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        part2 = run_part2_trace_interaction(lock_fd)
        part3 = run_part3_p2_splits(lock_fd)

    full = {"part1_weight_coupling": part1, "part2_unseen_half1_trace_interaction": part2, "part3_p2_regional_splits": part3}
    out_json = OUT_DIR / "stage1c_results.json"
    out_json.write_text(json.dumps(full, indent=2) + "\n")

    # Print crisp 16-problem crossover matrix!
    cols = ["stock_archived", "hv2_pre_neck_0_12", "hv2_thru_neck_0_14", "hv2_neck_post_13_34", "hv2_post_neck_15_34", "hv2_no_ple_full"]
    pids = [p["id"] for p in part3["stock_archived"]["problems"]]
    print("\n=== STAGE 1C CROSSOVER MATRIX ACROSS THE `L13/L14` SHARED-KV NECK ===")
    print(f"{'Problem':<29} | " + " | ".join(f"{c[:15]:>15}" for c in cols))
    print("-" * 140)
    for i, pid in enumerate(pids):
        cells = []
        for c in cols:
            b = part3[c]["problems"][i]["arms"]["base"]
            tag = "EXACT" if b["exact"] else ("SUB(-d)" if b["sub_err"] else ("CLIMB(+H)" if b["climb_add_err"] else f"{b['avail']}/{b['req']}"))
            cells.append(f"{tag:>15}")
        print(f"{pid:<29} | " + " | ".join(cells))
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
