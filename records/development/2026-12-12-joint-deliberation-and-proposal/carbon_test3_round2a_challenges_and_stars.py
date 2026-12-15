#!/usr/bin/env python3
"""Carbon Cross-Test 3 — Round 2A Joint Deliberation Empirical Cross-Tests & Counterexamples.

Directly answers `researcher-challenger`'s three Round-1B challenges (`LIVE-DELIBERATION.md` §2.3)
and tests our new co-adapted `0-PLE` + cross-domain right-whitened composition principle:

  Part A — Development-Only (`Clean-60-v2` Half 0, 15W + 15C, zero Half 1, zero labels, zero hand-picked sites):
    A1. Challenge 2 (Magnitude / Realized-Background-Drive Control):
        Compares `hv1_70mat_carrier_filtered` (`Delta W_k * lambda_k (M_{bg,k} + lambda_k I)^{-1}`) against:
          - `hv1_70mat_scalar_bg_matched`: `c_k^{bg} * Delta W_k^{hv1}` at IDENTICALLY EQUAL realized
            background drive (`1.0000x` per matrix), and
          - `hv1_70mat_scalar_frob_matched`: `c_k^{frob} * Delta W_k^{hv1}` at IDENTICALLY EQUAL Frobenius norm,
        in BOTH exact float32 AND actual BF16-rounded weight realization (`rounded_bf16_exact(W0 + dW) - W0`),
        measuring active localized diverging-step contrast drive on `Clean-60-v2` Half-0 wrong traces (`gamma > 0`
        from `io-influence-path/6`'s `localize_cohort_steps`).
    A2. Challenge 3 (Blind Disjoint-Fold Dependency-Contrast & Two Empirical Refutations, `Fold 0 -> Fold 1`):
        - Discovers in `Fold 0` (`8W + 8C`) ALONE (zero operation labels, zero answer parsing, zero preselected
          event) two orthogonal Stage-I pre-divergence setup perturbation axes `xi_rel` (maximizing Clean-minus-Wrong
          downstream Stage-II active-window JVP sensitivity) and `xi_irr` (minimizing Clean-minus-Wrong difference).
        - Evaluates out-of-fold on disjoint `Fold 1` (`7W + 7C`) across `Stock`, `Harmony v1 (538)`,
          `Harmony v2 (538)`, `hv2_433_no_ple`, `hv2_70mat_only`, and `hv1_70_carrier_filtered`:
            * Separates active rival / inverted coupling from missing response,
            * Shows `Harmony v1` collapses continuous upstream sensitivity,
            * COUNTEREXAMPLE 1 (Discrete Token-ID PLE Blindness): `Harmony v2 (538)` (`3/16` P2, `0/8` Stock kept)
              preserves continuous upstream state JVP `d(T_late)/d(b_14)` nearly identically to `hv2_433_no_ple`
              (`9/16` P2) because `d(per_l(tok_t))/d(b_14) == 0`, yet exhibits large spurious discrete token-ID PLE
              perturbation sensitivity when swapping natural `Fold-1` surface token embeddings `per_l`,
            * COUNTEREXAMPLE 2 (Co-Adapted Block Severance): `hv2_70mat_only` (`6/16` P2) vs `hv2_433_no_ple` (`9/16` P2)
              quantifies how stripping co-adapted `Q/K/V` and `gate/up` distorts Stage-II conditional response.
    A3. Challenge 1 BF16 Realization vs Exact Sum Audit:
        Measures `||BF16(W0 + dA + dB) - (W0 + dA_bf16 + dB_bf16)||_F` and ULP counts for both compositions.

  Part B — Live RAM `memfd` Generation Suite (60 prompts across 4 domains, 0 persistent `.gguf` writes):
    1. `hv1_70mat_scalar_bg_matched` (live behavioral verification of Challenge 2 magnitude control),
    2. `sym_clean_z23_standalone` (exact missing standalone cell completing `carbon_test2`'s 2x2 factorial),
    3. `hv2_433_no_ple_standalone` (all 417 changed non-PLE co-adapted tensors of `Harmony v2` across ALL 4 domains),
    4. `sym_xwhite_z23_standalone` (`sym_clean_z23` with `V` cross-whitened against unlabeled `Clean-60` Half-0 states),
    5. `composed_hv2_433_plus_sym_xwhite` (matched co-adapted `0-PLE` Physics + cross-whitened Symbolic composition).
"""
from __future__ import annotations

import fcntl
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import forward_ad
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import (
    final_experiment as baseline,
    harmony_experiment as hexp,
    io_influence_experiment as exp,
    io_influence_path as core,
)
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
PLE_SUBSTRINGS: tuple[str, ...] = ("inp_gate", "proj", "post_norm")


def tensor_name_of(l: int, ks: str) -> str:
    return f"blk.{l}.{'attn_output' if ks == 'a' else 'ffn_down'}.weight"


def parse_physics_dollar_safe(text: str) -> dict[str, Any]:
    """External comparison parser tolerant to inline `$` and `*` around numbers (`= $61 J`, `= **100** J`)."""
    cleaned = text.replace("$", " ").replace("*", "")

    def _grab(pat: str) -> float | None:
        ms = re.findall(pat, cleaned, flags=re.IGNORECASE)
        for seg in reversed(ms):
            nums = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:\\text\{\s*)?(?:J|joules?)\b", seg, flags=re.IGNORECASE)
            if nums:
                return float(nums[-1])
        return None

    avail = _grab(r"(?:Available energy|E_\{?\\?t?e?x?t?\{?available\}?\}?)\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;]+)")
    req = _grab(r"(?:Required energy|E_\{?\\?t?e?x?t?\{?required\}?\}?)\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;]+)")
    vm = re.findall(r"Verdict\s*[:=]\s*(YES|NO)\b", cleaned, flags=re.IGNORECASE)
    return {"avail": avail, "req": req, "verdict": vm[-1].upper() if vm else None}


def audit_p2_dollar_safe_and_transitions(
    p2_res: dict[str, Any],
    stock_p2_ids: set[str],
) -> dict[str, Any]:
    """External summary audit returning raw and dollar-safe P2 counts plus exact `kept / new / lost` IDs vs Stock."""
    raw_ids: set[str] = set()
    ds_ids: set[str] = set()
    ds_by_tier = {"A": 0, "B": 0, "C": 0}
    rescued_by_ds: list[str] = []

    for p in p2_res["problems"]:
        pid = str(p["id"])
        tier = str(p["tier"])
        if bool(p["exact"]):
            raw_ids.add(pid)
            ds_ids.add(pid)
            ds_by_tier[tier] += 1
        elif bool(p["ended"]):
            ps = parse_physics_dollar_safe(str(p.get("tail_200", "")))
            ex_ds = (
                ps["avail"] is not None
                and abs(ps["avail"] - float(p["truth_avail"])) < 1e-3
                and ps["req"] is not None
                and abs(ps["req"] - float(p["truth_req"])) < 1e-3
                and ps["verdict"] == str(p["truth_verdict"])
            )
            if ex_ds:
                ds_ids.add(pid)
                ds_by_tier[tier] += 1
                rescued_by_ds.append(pid)

    kept = sorted(stock_p2_ids & ds_ids)
    new = sorted(ds_ids - stock_p2_ids)
    lost = sorted(stock_p2_ids - ds_ids)
    return {
        "raw_exact_of_16": len(raw_ids),
        "dollar_safe_exact_of_16": len(ds_ids),
        "dollar_safe_by_tier": ds_by_tier,
        "rescued_by_dollar_safe": rescued_by_ds,
        "kept_of_8": len(kept),
        "new_of_8": len(new),
        "lost_of_8": len(lost),
        "kept_ids": kept,
        "new_ids": new,
        "lost_ids": lost,
    }


def collect_stock_bg_and_clean60_h0_inputs(
    tok: Tokenizer,
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    loc_full: dict[str, Any],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Collect on GPU 0 (Stock model, development Half 0 ONLY, zero Half 1):
      - `x_bg_by_mat`: 16 unlabeled Half-0 prefixes (`~1,760` rows, matching `carbon_test2`),
      - `x_act_w_by_mat`: active localized diverging steps (`gamma > 0`) across `Clean-60-v2` Half-0 wrong traces,
      - `x_intact_w_by_mat`: subsampled intact response steps (`gamma == 0`) across `Clean-60-v2` Half-0 wrong traces,
      - `x_c60_all_by_mat`: subsampled full-response steps across all 30 `Clean-60-v2` Half-0 answers (for cross-whitening `V_sym` on Z23).
    """
    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_h0 = [r for r in s48 if int(r["half"]) == 0 and r["scores"]["ended"]][:8]
    phy_h0_8 = fit_members[:8]

    bg_seqs: list[list[int]] = []
    active_toks: set[int] = set()
    for r in sym_h0:
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        seq = p_toks + [int(t) for t in r["gen_toks"][:96]]
        active_toks.update(seq)
        bg_seqs.append(seq)
    for m in phy_h0_8:
        seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"][:96]]
        active_toks.update(seq)
        bg_seqs.append(seq)

    c60_seqs: list[list[int]] = []
    for m in fit_members:
        seq = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(seq)
        c60_seqs.append(seq)

    model = Gemma4TraceModel(
        ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=True
    )

    x_bg_lists: dict[str, list[np.ndarray]] = {tensor_name_of(l, ks): [] for l, ks in ALL_70_SPECS}
    x_act_lists: dict[str, list[np.ndarray]] = {tensor_name_of(l, ks): [] for l, ks in ALL_70_SPECS}
    x_intact_lists: dict[str, list[np.ndarray]] = {tensor_name_of(l, ks): [] for l, ks in ALL_70_SPECS}
    z23_names = {tensor_name_of(l, ks) for l, ks in Z23_SPECS}
    x_c60_z23_lists: dict[str, list[np.ndarray]] = {tn: [] for tn in z23_names}

    def _run_seq_inputs(toks: list[int]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        L = len(toks)
        x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
        per = model.per_layer_input(x, toks)
        kc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        layer_io: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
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
            layer_io[l] = (mixed, hidden)
            c_out = b + model.third(l, b, per[:, l])
            x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out
        return layer_io

    with torch.no_grad():
        for toks in bg_seqs:
            keep_idx = list(range(4, len(toks), 3))
            lio = _run_seq_inputs(toks)
            for l in range(35):
                mixed, hidden = lio[l]
                x_bg_lists[tensor_name_of(l, "a")].append(mixed[keep_idx].float().cpu().numpy())
                x_bg_lists[tensor_name_of(l, "f")].append(hidden[keep_idx].float().cpu().numpy())
            del lio

        offsets = loc_full["offsets"]
        gamma = loc_full["gamma"]
        for mi, (m, toks) in enumerate(zip(fit_members, c60_seqs)):
            q_len = int(m["question"])
            s_len = int(m["steps"])
            sm, em = offsets[mi]
            gm = gamma[sm:em]
            lio = _run_seq_inputs(toks)

            # Subsample stride-3 response steps across all 30 Clean-60 Half-0 answers for cross-domain Z23 whitening
            resp_sub = [q_len + s for s in range(0, s_len, 3)]
            for l, ks in Z23_SPECS:
                tn = tensor_name_of(l, ks)
                arr_t = lio[l][0 if ks == "a" else 1]
                x_c60_z23_lists[tn].append(arr_t[resp_sub].float().cpu().numpy())

            if not bool(m["correct"]):
                act_pos = [q_len + int(s) for s in np.flatnonzero(gm > 0.0)]
                intact_all = [q_len + int(s) for s in np.flatnonzero(gm <= 0.0)]
                intact_sub = intact_all[::4]  # stride-4 intact wrong steps (`~1,200` rows total)
                for l in range(35):
                    mixed, hidden = lio[l]
                    if act_pos:
                        x_act_lists[tensor_name_of(l, "a")].append(mixed[act_pos].float().cpu().numpy())
                        x_act_lists[tensor_name_of(l, "f")].append(hidden[act_pos].float().cpu().numpy())
                    if intact_sub:
                        x_intact_lists[tensor_name_of(l, "a")].append(mixed[intact_sub].float().cpu().numpy())
                        x_intact_lists[tensor_name_of(l, "f")].append(hidden[intact_sub].float().cpu().numpy())
            del lio

    del model
    gc.collect()
    torch.cuda.empty_cache()

    x_bg = {k: np.concatenate(v, axis=0) for k, v in x_bg_lists.items()}
    x_act = {k: np.concatenate(v, axis=0) for k, v in x_act_lists.items()}
    x_intact = {k: np.concatenate(v, axis=0) for k, v in x_intact_lists.items()}
    x_c60_z23 = {k: np.concatenate(v, axis=0) for k, v in x_c60_z23_lists.items()}
    return x_bg, x_act, x_intact, x_c60_z23


def run_challenge2_magnitude_control(
    base_f32: dict[str, np.ndarray],
    hv1_70_raw: dict[str, np.ndarray],
    x_bg: dict[str, np.ndarray],
    x_act: dict[str, np.ndarray],
    x_intact: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Challenge 2: Compare `hv1_70_carrier_filtered` against `hv1_70_scalar_bg_matched` and `hv1_70_scalar_frob_matched`
    on development `Clean-60-v2` Half-0 localized diverging wrong steps (in both float32 and native BF16 realization).
    """
    hv1_70_filt: dict[str, np.ndarray] = {}
    hv1_70_scalar_bg: dict[str, np.ndarray] = {}
    per_matrix: dict[str, Any] = {}

    f32_gain_over_scalar_bg: list[float] = []
    bf16_gain_over_scalar_bg: list[float] = []
    selectivity_filt_list: list[float] = []
    selectivity_raw_list: list[float] = []
    bf16_changed_filt_list: list[int] = []
    bf16_changed_scalar_bg_list: list[int] = []

    for l, ks in ALL_70_SPECS:
        mk = f"{l}{ks}"
        tname = tensor_name_of(l, ks)
        dW = hv1_70_raw[tname]
        W0 = base_f32[tname]
        if float(np.linalg.norm(dW.ravel())) < 1e-10:
            hv1_70_filt[tname] = np.zeros_like(dW)
            hv1_70_scalar_bg[tname] = np.zeros_like(dW)
            continue

        Xb = torch.from_numpy(x_bg[tname]).to("cuda:0", dtype=torch.float32)
        Xa = torch.from_numpy(x_act[tname]).to("cuda:0", dtype=torch.float32)
        Xi = torch.from_numpy(x_intact[tname]).to("cuda:0", dtype=torch.float32)
        Xa_contrast = Xa - Xi.mean(dim=0, keepdim=True)  # Task-conditioned active shift from intact wrong mean

        n_bg, d_in = Xb.shape
        Xb_scaled = Xb / math.sqrt(float(n_bg))
        _, s_x, vh_x = torch.linalg.svd(Xb_scaled, full_matrices=False)
        s2 = s_x.double() ** 2
        lam = 0.08 * float(torch.sum(s2).item()) / float(d_in)
        w_wiener = (s2 / (s2 + max(lam, 1e-18))).float()

        dW_t = torch.from_numpy(dW).to("cuda:0", dtype=torch.float32)
        dW_filt_t = dW_t - ((dW_t @ vh_x.T) * w_wiener[None, :]) @ vh_x

        # Exact parameter-free realized-background-drive scale `c_k^{bg}` and Frobenius scale `c_k^{frob}`
        bg_raw = float(torch.linalg.norm(dW_t @ Xb_scaled.T).item())
        bg_filt = float(torch.linalg.norm(dW_filt_t @ Xb_scaled.T).item())
        c_bg = bg_filt / max(bg_raw, 1e-18)

        fn_raw = float(torch.linalg.norm(dW_t).item())
        fn_filt = float(torch.linalg.norm(dW_filt_t).item())
        c_frob = fn_filt / max(fn_raw, 1e-18)

        dW_sbg_t = dW_t * float(c_bg)
        dW_sfrob_t = dW_t * float(c_frob)

        # Float32 active contrast RMS drive (`||dW Xa_contrast^T||_F / sqrt(N_act)`)
        n_act = Xa_contrast.shape[0]
        Xa_c_scaled = Xa_contrast / math.sqrt(float(n_act))
        act_c_raw = float(torch.linalg.norm(dW_t @ Xa_c_scaled.T).item())
        act_c_filt = float(torch.linalg.norm(dW_filt_t @ Xa_c_scaled.T).item())
        act_c_sbg = float(torch.linalg.norm(dW_sbg_t @ Xa_c_scaled.T).item())
        act_c_sfrob = float(torch.linalg.norm(dW_sfrob_t @ Xa_c_scaled.T).item())

        # Native BF16 rounded realization (`rounded_bf16_exact(W0 + dW) - W0`)
        W0_t = torch.from_numpy(W0).to("cuda:0", dtype=torch.float32)
        dW_filt_bf16 = core.rounded_bf16_exact(W0_t + dW_filt_t) - W0_t
        dW_sbg_bf16 = core.rounded_bf16_exact(W0_t + dW_sbg_t) - W0_t

        ch_filt = int((dW_filt_bf16 != 0).sum().item())
        ch_sbg = int((dW_sbg_bf16 != 0).sum().item())
        bg_filt_bf16 = float(torch.linalg.norm(dW_filt_bf16 @ Xb_scaled.T).item())
        bg_sbg_bf16 = float(torch.linalg.norm(dW_sbg_bf16 @ Xb_scaled.T).item())
        act_c_filt_bf16 = float(torch.linalg.norm(dW_filt_bf16 @ Xa_c_scaled.T).item())
        act_c_sbg_bf16 = float(torch.linalg.norm(dW_sbg_bf16 @ Xa_c_scaled.T).item())

        f32_ratio = act_c_filt / max(act_c_sbg, 1e-18)
        bf16_ratio = act_c_filt_bf16 / max(act_c_sbg_bf16, 1e-12)
        sel_raw = act_c_raw / max(bg_raw, 1e-18)
        sel_filt = act_c_filt / max(bg_filt, 1e-18)

        if l >= 1:
            f32_gain_over_scalar_bg.append(f32_ratio)
            bf16_gain_over_scalar_bg.append(bf16_ratio)
            selectivity_raw_list.append(sel_raw)
            selectivity_filt_list.append(sel_filt)
            bf16_changed_filt_list.append(ch_filt)
            bf16_changed_scalar_bg_list.append(ch_sbg)

        hv1_70_filt[tname] = dW_filt_t.cpu().numpy().astype(np.float32)
        hv1_70_scalar_bg[tname] = dW_sbg_t.cpu().numpy().astype(np.float32)

        per_matrix[mk] = {
            "c_bg_scale": round(c_bg, 6),
            "c_frob_scale": round(c_frob, 4),
            "f32_bg_rms_raw": round(bg_raw, 5),
            "f32_bg_rms_filt_and_sbg": round(bg_filt, 5),
            "f32_active_contrast_rms_raw": round(act_c_raw, 5),
            "f32_active_contrast_rms_filt": round(act_c_filt, 5),
            "f32_active_contrast_rms_scalar_bg": round(act_c_sbg, 5),
            "f32_active_contrast_rms_scalar_frob": round(act_c_sfrob, 5),
            "f32_active_gain_filt_over_scalar_bg_x": round(f32_ratio, 2),
            "selectivity_task_over_bg_raw": round(sel_raw, 4),
            "selectivity_task_over_bg_filt": round(sel_filt, 4),
            "bf16_changed_entries_filt": ch_filt,
            "bf16_changed_entries_scalar_bg": ch_sbg,
            "bf16_bg_rms_filt": round(bg_filt_bf16, 5),
            "bf16_bg_rms_scalar_bg": round(bg_sbg_bf16, 5),
            "bf16_active_contrast_rms_filt": round(act_c_filt_bf16, 5),
            "bf16_active_contrast_rms_scalar_bg": round(act_c_sbg_bf16, 5),
        }

        del Xb, Xa, Xi, Xa_contrast, Xb_scaled, s_x, vh_x, dW_t, dW_filt_t, dW_sbg_t, dW_sfrob_t, W0_t, dW_filt_bf16, dW_sbg_bf16

    torch.cuda.empty_cache()
    summary = {
        "parameter_provenance": {
            "c_bg_scale": {
                "measured_from": "16 unlabeled Half-0 Stock prefixes (8 Clean-60 Half-0 + 8 Symbolic Half-0, stride-2 opening tokens)",
                "derivation": "c_k^{bg} = ||Delta W_{k,filt} X_{bg,k}^T||_F / ||Delta W_k^{hv1} X_{bg,k}^T||_F (identically matching realized background drive per matrix)",
                "scales_with": "unlabeled background spectrum of matrix k",
            },
            "lambda_k": {
                "measured_from": "same 16 unlabeled Half-0 Stock prefixes",
                "derivation": "0.08 * tr(M_{bg,k}) / D_{in,k}",
                "scales_with": "mean per-coordinate background input energy at matrix k",
            },
        },
        "median_c_bg_scale_69mat": round(float(np.median([per_matrix[f"{l}{ks}"]["c_bg_scale"] for l, ks in ALL_70_SPECS if l >= 1])), 6),
        "median_c_frob_scale_69mat": round(float(np.median([per_matrix[f"{l}{ks}"]["c_frob_scale"] for l, ks in ALL_70_SPECS if l >= 1])), 4),
        "median_f32_active_contrast_gain_filt_over_scalar_bg_x": round(float(np.median(f32_gain_over_scalar_bg)), 2),
        "q1_q3_f32_active_contrast_gain_x": [
            round(float(np.percentile(f32_gain_over_scalar_bg, 25)), 2),
            round(float(np.percentile(f32_gain_over_scalar_bg, 75)), 2),
        ],
        "median_selectivity_raw_vs_scalar": round(float(np.median(selectivity_raw_list)), 4),
        "median_selectivity_carrier_filtered": round(float(np.median(selectivity_filt_list)), 4),
        "total_bf16_changed_entries_filt": int(sum(bf16_changed_filt_list)),
        "total_bf16_changed_entries_scalar_bg": int(sum(bf16_changed_scalar_bg_list)),
        "per_matrix": per_matrix,
    }
    return hv1_70_filt, hv1_70_scalar_bg, summary


def run_challenge3_blind_fold_dependency_and_counterexamples(
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    cv_half: np.ndarray,
    loc_f0: dict[str, Any],
    loc_f1: dict[str, Any],
    hv1_gguf: Path,
    hv2_gguf: Path,
    hv1_70_filt: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Challenge 3: Disjoint development-fold (`Fold 0 [8W+8C] -> Fold 1 [7W+7C]`) blind dependency test
    + two empirical counterexamples refuting any pure fixed-history state-dependency criterion:
      (1) Token-ID PLE shortcut blindness (`Harmony v2` full 538 vs `hv2_433_no_ple`),
      (2) Intra-block co-adaptation severance (`hv2_433_no_ple` vs `hv2_70mat_only`).
    """
    f0_idx = [i for i in range(len(fit_members)) if bool(cv_half[i])]
    f1_idx = [i for i in range(len(fit_members)) if not bool(cv_half[i])]

    active_toks: set[int] = set()
    seqs_all: list[list[int]] = []
    for m in fit_members:
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        seqs_all.append(s)

    def _build_fold_windows(member_indices: list[int], loc_fold: dict[str, Any]) -> list[dict[str, Any]]:
        offs = loc_fold["offsets"]
        gam = loc_fold["gamma"]
        donors = loc_fold["donor_global_rows"]
        # Determine mean fractional onset of `gamma > 0` across wrong members in THIS fold alone (zero labels/sites)
        w_onsets_frac: list[float] = []
        w_spans_frac: list[float] = []
        for j_loc, mi in enumerate(member_indices):
            if not bool(fit_members[mi]["correct"]):
                sm, em = offs[j_loc]
                act = np.flatnonzero(gam[sm:em] > 0.0)
                s_len = max(em - sm, 1)
                if act.size > 0:
                    w_onsets_frac.append(float(act[0]) / float(s_len))
                    w_spans_frac.append(float(act[-1] - act[0] + 1) / float(s_len))
        mean_onset = float(np.median(w_onsets_frac)) if w_onsets_frac else 0.55
        mean_span = float(np.median(w_spans_frac)) if w_spans_frac else 0.12

        # Collect donor rows actually matched by active wrong steps in this fold for clean active window matching
        donor_hits_by_clean_loc: dict[int, list[int]] = {}
        c_locs = loc_fold["c_m"]
        for j_loc, mi in enumerate(member_indices):
            if not bool(fit_members[mi]["correct"]):
                sm, em = offs[j_loc]
                act = np.flatnonzero(gam[sm:em] > 0.0)
                if act.size > 0:
                    for c_col, c_j_loc in enumerate(c_locs):
                        sc, ec = offs[c_j_loc]
                        d_rows = donors[sm + act, c_col] - sc
                        valid = [int(r) for r in d_rows if 0 <= int(r) < (ec - sc)]
                        if valid:
                            donor_hits_by_clean_loc.setdefault(c_j_loc, []).extend(valid)

        win_list: list[dict[str, Any]] = []
        for j_loc, mi in enumerate(member_indices):
            m = fit_members[mi]
            q_len = int(m["question"])
            s_len = int(m["steps"])
            sm, em = offs[j_loc]
            is_c = bool(m["correct"])
            if not is_c:
                act = np.flatnonzero(gam[sm:em] > 0.0)
                if act.size > 0:
                    a0 = int(act[0])
                    act_steps = [q_len + int(r) for r in act[:24]]
                else:
                    a0 = int(round(mean_onset * s_len))
                    act_steps = [q_len + r for r in range(a0, min(s_len, a0 + max(4, int(round(mean_span * s_len)))))]
            else:
                hits = donor_hits_by_clean_loc.get(j_loc, [])
                if hits:
                    u_hits = sorted(set(hits))
                    a0 = int(np.percentile(u_hits, 15))
                    act_steps = [q_len + int(r) for r in u_hits[:24]]
                else:
                    a0 = int(round(mean_onset * s_len))
                    act_steps = [q_len + r for r in range(a0, min(s_len, a0 + max(4, int(round(mean_span * s_len)))))]
            p_start = max(4, int(0.10 * s_len))
            p_end = max(p_start + 4, min(a0, s_len - 2))
            pre_steps = [q_len + r for r in range(p_start, p_end, 2)]
            win_list.append({
                "mi": mi,
                "id": str(m["id"]),
                "correct": is_c,
                "tokens": seqs_all[mi],
                "pre_pos": pre_steps,
                "act_pos": act_steps,
            })
        return win_list

    fold0_wins = _build_fold_windows(f0_idx, loc_f0)
    fold1_wins = _build_fold_windows(f1_idx, loc_f1)

    model = Gemma4TraceModel(
        ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=True
    )
    stock_cpu = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in model.weights.items()}

    def _stage1_x13(win: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run blocks `0..12` up to `x_13` (entering Block 13, right before BOTH shared banks `KV_13` and `KV_14` are formed)."""
        toks = win["tokens"]
        L = len(toks)
        x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
        per = model.per_layer_input(x, toks)
        for l in range(13):
            kl, vl = model.keys(l, x, L)
            a = x + model.attention(l, x, L, kl, vl)
            b = a + model.feed_forward(l, a)
            c_out = b + model.third(l, b, per[:, l])
            x = c_out * model.w(f"blk.{l}.layer_output_scale.weight")
        return x, per

    def _stage2_late_turn_summary(
        x13: torch.Tensor,
        per: torch.Tensor,
        act_pos: list[int],
    ) -> torch.Tensor:
        """Run blocks `13..34` from `x_13` (forming live dual `KV_13` & `KV_14` + Stage-II readers `15..34`)
        and return stacked mean active unit-turn across `L20..34`.
        """
        L = x13.shape[0]
        x = x13
        kc_shared: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        idx_t = torch.tensor(act_pos, device=x13.device, dtype=torch.long)
        turns_late: list[torch.Tensor] = []
        for l in range(13, 35):
            if l < model.keys_from:
                kc_shared[l] = model.keys(l, x, L)
            k, v = kc_shared[model.keys_of(l)]
            a = x + model.attention(l, x, L, k, v)
            b = a + model.feed_forward(l, a)
            if l >= 20:
                xa = x.index_select(0, idx_t)
                ba = b.index_select(0, idx_t)
                u_in = xa / torch.linalg.norm(xa, dim=-1, keepdim=True).clamp_min(1e-12)
                u_out = ba / torch.linalg.norm(ba, dim=-1, keepdim=True).clamp_min(1e-12)
                turns_late.append((u_out - u_in).mean(dim=0))
            c_out = b + model.third(l, b, per[:, l])
            x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out
        return torch.cat(turns_late, dim=0)  # (15 * 1536 = 23040,)

    # 1. Blind Discovery strictly inside Fold 0 (`8W + 8C`) on Stock
    with torch.no_grad():
        pre_means_f0 = []
        for w in fold0_wins:
            x13, _ = _stage1_x13(w)
            p_idx = torch.tensor(w["pre_pos"], device="cuda:0", dtype=torch.long)
            pre_means_f0.append(x13.index_select(0, p_idx).mean(dim=0).float().cpu().numpy())
        P0 = np.stack(pre_means_f0, axis=0).astype(np.float64)  # (16, 1536)
        P0_centered = P0 - P0.mean(axis=0, keepdims=True)
        _, _, vt_p0 = np.linalg.svd(P0_centered, full_matrices=False)
        Xi = torch.from_numpy(vt_p0[:4].astype(np.float32)).to("cuda:0")  # Top-4 unlabeled setup variation axes (4, 1536)

    def _compute_jvp_basis_on_wins(wins: list[dict[str, Any]], basis: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact forward-mode JVP `d(T_late_active) / d(x13_pert)` along each row of `basis` (`K x 1536`),
        PLUS discrete token-ID PLE sensitivity (swapping `per[:, 13:]` at active positions to cyclic mate's `per`!).
        """
        k_b = basis.shape[0]
        jvp_mat = np.zeros((len(wins), k_b, 15 * 1536), dtype=np.float32)
        ple_swap_norms = np.zeros(len(wins), dtype=np.float32)

        with torch.no_grad():
            cached_stage1 = [_stage1_x13(w) for w in wins]
            for wi, w in enumerate(wins):
                x13, per = cached_stage1[wi]
                # Perturb `x13` uniformly across `pre_pos U act_pos` (`pert_mask`) — flows into `KV_13`, `KV_14`, AND `Q_15..34`!
                mask = torch.zeros((x13.shape[0], 1), device="cuda:0", dtype=torch.float32)
                u_pos = sorted(set(w["pre_pos"] + w["act_pos"]))
                mask[u_pos, 0] = 1.0
                for bi in range(k_b):
                    tang = mask * basis[bi : bi + 1, :]
                    with forward_ad.dual_level():
                        dual_x13 = forward_ad.make_dual(x13, tang)
                        dual_out = _stage2_late_turn_summary(dual_x13, per, w["act_pos"])
                        j_vec = forward_ad.unpack_dual(dual_out).tangent
                        jvp_mat[wi, bi] = (torch.zeros_like(dual_out) if j_vec is None else j_vec).float().cpu().numpy()

                # Discrete token-ID PLE swap sensitivity (holding `x13` 100% FIXED, swapping ONLY `per` on `act_pos`!)
                mate_i = (wi + 1) % len(wins)
                per_mate = cached_stage1[mate_i][1]
                per_swapped = per.clone()
                act_p = w["act_pos"]
                take_n = min(len(act_p), per_mate.shape[0] - 4)
                per_swapped[act_p[:take_n], 13:, :] = per_mate[4 : 4 + take_n, 13:, :]
                out_orig = _stage2_late_turn_summary(x13, per, act_p)
                out_swap = _stage2_late_turn_summary(x13, per_swapped, act_p)
                ple_swap_norms[wi] = float(torch.linalg.norm(out_swap - out_orig).item())
            del cached_stage1
        return jvp_mat, ple_swap_norms

    jvp_f0_4, _ = _compute_jvp_basis_on_wins(fold0_wins, Xi)
    c_f0 = np.array([w["correct"] for w in fold0_wins], dtype=bool)
    Jc0 = jvp_f0_4[c_f0].mean(axis=0).astype(np.float64)   # (4, 23040)
    Jw0 = jvp_f0_4[~c_f0].mean(axis=0).astype(np.float64)  # (4, 23040)
    D0 = Jc0 - Jw0                                         # (4, 23040)
    # Leading eigenvector of `D0 @ D0.T` in 4D setup subspace = `xi_rel`; trailing eigenvector = `xi_irr`!
    ev0, vec0 = np.linalg.eigh(D0 @ D0.T)
    a_rel = vec0[:, -1]  # max C-vs-W dependency divergence in Fold 0
    a_irr = vec0[:, 0]   # min C-vs-W dependency divergence in Fold 0 (orthogonal to `a_rel`!)
    Xi_np = Xi.float().cpu().numpy().astype(np.float64)
    xi_rel_np = (a_rel @ Xi_np).astype(np.float32)
    xi_irr_np = (a_irr @ Xi_np).astype(np.float32)
    xi_pair = torch.from_numpy(np.stack([xi_rel_np, xi_irr_np], axis=0)).to("cuda:0")  # (2, 1536)

    # Fold-0 reference clean response direction `u_star_rel` (`Jc0` along `a_rel`, strictly Fold-0 derived!)
    r_c0_rel = a_rel @ Jc0
    u_star_rel = r_c0_rel / max(float(np.linalg.norm(r_c0_rel)), 1e-12)
    r_c0_irr = a_irr @ Jc0
    u_star_irr = r_c0_irr / max(float(np.linalg.norm(r_c0_irr)), 1e-12)

    # Helper to load each checkpoint variant into `model.weights` on CPU/GPU and evaluate on disjoint `Fold 1`
    def _load_gguf_into_trace_model(gguf_path: Path, revert_ple: bool = False, only_70mat: bool = False) -> None:
        with torch.no_grad():
            for e in model.entries:
                if e.name not in model.weights:
                    continue
                use_stock = False
                if revert_ple and any(sub in e.name for sub in PLE_SUBSTRINGS):
                    use_stock = True
                if only_70mat and not (e.name.startswith("blk.") and e.name.endswith((".attn_output.weight", ".ffn_down.weight"))):
                    use_stock = True
                if use_stock:
                    model.weights[e.name].copy_(stock_cpu[e.name])
                else:
                    arr = read_gguf_tensor_f32(gguf_path, tensors_meta[e.name]) if e.name in tensors_meta else None
                    if arr is not None and e.row_ids is None:
                        model.weights[e.name].copy_(torch.from_numpy(arr).to(dtype=model.weights[e.name].dtype))
                    else:
                        model.weights[e.name].copy_(stock_cpu[e.name])

    def _load_delta_70_into_trace_model(delta_70: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            for k, v in stock_cpu.items():
                model.weights[k].copy_(v)
            for tname, dW in delta_70.items():
                if tname in model.weights:
                    w_new = stock_cpu[tname].float() + torch.from_numpy(dW).float()
                    w_bf16 = core.rounded_bf16_exact(w_new.to("cuda:0")).cpu().to(dtype=model.weights[tname].dtype)
                    model.weights[tname].copy_(w_bf16)

    c_f1 = np.array([w["correct"] for w in fold1_wins], dtype=bool)
    variants = [
        ("stock", lambda: _load_delta_70_into_trace_model({})),
        ("harmony_v1_538", lambda: _load_gguf_into_trace_model(hv1_gguf, revert_ple=False, only_70mat=False)),
        ("hv1_70mat_carrier_filtered", lambda: _load_delta_70_into_trace_model(hv1_70_filt)),
        ("harmony_v2_538", lambda: _load_gguf_into_trace_model(hv2_gguf, revert_ple=False, only_70mat=False)),
        ("hv2_433_no_ple", lambda: _load_gguf_into_trace_model(hv2_gguf, revert_ple=True, only_70mat=False)),
        ("hv2_70mat_only", lambda: _load_gguf_into_trace_model(hv2_gguf, revert_ple=True, only_70mat=True)),
    ]

    fold1_eval: dict[str, Any] = {}
    jvp_vectors_by_variant: dict[str, np.ndarray] = {}
    stock_ple_swap_mean: float = 1.0

    for vname, loader_fn in variants:
        loader_fn()
        jvp_f1, ple_swaps = _compute_jvp_basis_on_wins(fold1_wins, xi_pair)
        jvp_vectors_by_variant[vname] = jvp_f1[:, 0, :].copy()  # (14, 23040) response to `xi_rel`

        # Project each Fold-1 trace's JVP onto Fold-0-discovered `u_star_rel` and `u_star_irr`
        proj_rel = (jvp_f1[:, 0, :].astype(np.float64) @ u_star_rel)
        proj_irr = (jvp_f1[:, 1, :].astype(np.float64) @ u_star_irr)
        norms_rel = np.linalg.norm(jvp_f1[:, 0, :].astype(np.float64), axis=1)

        if vname == "stock":
            stock_ple_swap_mean = float(np.mean(ple_swaps))

        fold1_eval[vname] = {
            "fold1_clean_proj_on_fold0_rel_star": round(float(proj_rel[c_f1].mean()), 5),
            "fold1_wrong_proj_on_fold0_rel_star": round(float(proj_rel[~c_f1].mean()), 5),
            "fold1_rel_clean_minus_wrong_gap": round(float(proj_rel[c_f1].mean() - proj_rel[~c_f1].mean()), 5),
            "fold1_irr_clean_minus_wrong_gap": round(float(proj_irr[c_f1].mean() - proj_irr[~c_f1].mean()), 5),
            "fold1_clean_jvp_norm_rel": round(float(norms_rel[c_f1].mean()), 5),
            "fold1_wrong_jvp_norm_rel": round(float(norms_rel[~c_f1].mean()), 5),
            "fold1_wrong_neg_sign_count_of_7": int(np.sum(proj_rel[~c_f1] < 0.0)),
            "fold1_clean_pos_sign_count_of_7": int(np.sum(proj_rel[c_f1] > 0.0)),
            "discrete_token_ple_swap_rms": round(float(np.mean(ple_swaps)), 5),
            "discrete_token_ple_swap_vs_stock_x": round(float(np.mean(ple_swaps)) / max(stock_ple_swap_mean, 1e-12), 4),
        }

    # Direct pairwise continuous-JVP cosines on Fold 1 proving Counterexamples 1 & 2!
    def _mean_pair_cos(a: np.ndarray, b: np.ndarray) -> float:
        cs = []
        for i in range(a.shape[0]):
            na = max(float(np.linalg.norm(a[i])), 1e-12)
            nb = max(float(np.linalg.norm(b[i])), 1e-12)
            cs.append(float(np.dot(a[i], b[i])) / (na * nb))
        return round(float(np.mean(cs)), 5)

    ple_excess_hv2_vs_nople = float(
        np.linalg.norm(
            (fold1_eval["harmony_v2_538"]["discrete_token_ple_swap_rms"] - fold1_eval["hv2_433_no_ple"]["discrete_token_ple_swap_rms"])
        )
    )

    del model, stock_cpu
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "fold0_blind_eigenvalues_C_minus_W_sq": [round(float(x), 6) for x in ev0.tolist()],
        "fold0_rel_vs_irr_eigenvalue_ratio_x": round(float(ev0[-1] / max(ev0[0], 1e-18)), 2),
        "fold1_variants": fold1_eval,
        "counterexample_1_continuous_jvp_blind_to_ple": {
            "continuous_jvp_cosine_hv2_538_vs_hv2_433_no_ple": _mean_pair_cos(
                jvp_vectors_by_variant["harmony_v2_538"], jvp_vectors_by_variant["hv2_433_no_ple"]
            ),
            "continuous_jvp_cosine_hv2_538_vs_stock": _mean_pair_cos(
                jvp_vectors_by_variant["harmony_v2_538"], jvp_vectors_by_variant["stock"]
            ),
            "continuous_jvp_cosine_hv1_538_vs_stock": _mean_pair_cos(
                jvp_vectors_by_variant["harmony_v1_538"], jvp_vectors_by_variant["stock"]
            ),
            "discrete_ple_token_swap_delta_hv2_538_minus_no_ple": round(ple_excess_hv2_vs_nople, 5),
            "explanation": (
                "d(per_l(tok_t))/d(b_14) == 0 identically: continuous upstream-state JVP on fixed histories "
                "cannot see discrete token-ID PLE memorization (`Harmony v2 538` `3/16` P2, `0/8` Stock kept vs "
                "`hv2_433_no_ple` `9/16` P2), whereas discrete surface-token `per_l` swap exposes the PLE branch shift."
            ),
        },
        "counterexample_2_half_block_severance": {
            "continuous_jvp_cosine_hv2_70mat_vs_hv2_433_no_ple": _mean_pair_cos(
                jvp_vectors_by_variant["hv2_70mat_only"], jvp_vectors_by_variant["hv2_433_no_ple"]
            ),
            "continuous_jvp_cosine_hv2_70mat_vs_stock": _mean_pair_cos(
                jvp_vectors_by_variant["hv2_70mat_only"], jvp_vectors_by_variant["stock"]
            ),
            "explanation": (
                "Resetting co-adapted `Q/K/V` and `gate/up` to Stock (`hv2_70mat_only`, `6/16` P2, `0/4` Tier C) "
                "alters Stage-II conditional response relative to intact co-adapted `hv2_433_no_ple` (`9/16` P2, `3/4` Tier C)."
            ),
        },
    }


def build_symbolic_z23_clean_and_xwhite(
    tensors_meta: dict[str, Any],
    base_f32: dict[str, np.ndarray],
    x_c60_z23: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Build BOTH:
      1. `sym_clean_z23`: exact standalone 5-matrix `Z2_null_KV14 + Z3_FFN1340` (`alpha=0.02`) used in `carbon_test2`,
      2. `sym_xwhite_z23`: `sym_clean_z23` with `v_k` additionally whitened against unlabeled `Clean-60-v2` Half-0
         full-response inputs `x_c60_z23` (`lambda_x = 0.04 * tr(M)/D`), suppressing firing during Physics answers!
    """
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

    sym_clean: dict[str, np.ndarray] = {}
    sym_xwhite: dict[str, np.ndarray] = {}
    xwhite_stats: dict[str, Any] = {}

    for l, ks in Z23_SPECS:
        mk = f"{l}{ks}"
        tname = tensor_name_of(l, ks)
        npart = "post_attention_norm" if ks == "a" else "post_ffw_norm"
        gp = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{npart}.weight"]).astype(np.float64)
        w0_n = float(np.linalg.norm(base_f32[tname].astype(np.float64).ravel()))

        dW_s = z_pf[f"op__{tname}"].astype(np.float64)
        u, _, vt = np.linalg.svd(dW_s, full_matrices=False)
        u1, v1 = u[:, 0].copy(), vt[0, :].copy()
        se_sym = z_sm[f"se__{mk}"].astype(np.float64)
        if float(np.dot(v1, se_sym)) < 0.0:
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

        sym_clean[tname] = (np.outer(u_clean, v1) * (ALPHA * w0_n)).astype(np.float32)

        # Cross-domain right-whitening of `v1` against unlabeled Clean-60 Half-0 states `X_phy`
        X_phy = x_c60_z23[tname].astype(np.float64)
        n_p, d_in = X_phy.shape
        Xp_t = torch.from_numpy(X_phy).to("cuda:0", dtype=torch.float64) / math.sqrt(float(n_p))
        _, s_p, vh_p = torch.linalg.svd(Xp_t, full_matrices=False)
        s2_p = s_p ** 2
        lam_p = 0.04 * float(torch.sum(s2_p).item()) / float(d_in)
        w_p = s2_p / (s2_p + max(lam_p, 1e-18))
        v1_t = torch.from_numpy(v1).to("cuda:0", dtype=torch.float64)
        v_xw_t = v1_t - ((v1_t @ vh_p.T) * w_p) @ vh_p
        v_xw = v_xw_t.cpu().numpy()
        v_xw /= max(float(np.linalg.norm(v_xw)), 1e-12)
        if float(np.dot(v_xw, se_sym)) < 0.0:
            v_xw = -v_xw

        phy_rms_before = float(np.sqrt(np.mean((X_phy @ v1) ** 2)))
        phy_rms_after = float(np.sqrt(np.mean((X_phy @ v_xw) ** 2)))
        sym_dot_before = float(np.dot(v1, se_sym))
        sym_dot_after = float(np.dot(v_xw, se_sym))

        sym_xwhite[tname] = (np.outer(u_clean, v_xw) * (ALPHA * w0_n)).astype(np.float32)
        xwhite_stats[mk] = {
            "cos_v_clean_vs_v_xwhite": round(float(np.dot(v1, v_xw)), 4),
            "physics_h0_rms_firing_before": round(phy_rms_before, 5),
            "physics_h0_rms_firing_after": round(phy_rms_after, 5),
            "physics_firing_suppression_x": round(phy_rms_before / max(phy_rms_after, 1e-12), 2),
            "symbolic_prefork_dot_retained_ratio": round(sym_dot_after / max(sym_dot_before, 1e-12), 4),
        }
        del Xp_t, s_p, vh_p, v1_t, v_xw_t

    torch.cuda.empty_cache()
    return sym_clean, sym_xwhite, xwhite_stats


def audit_bf16_realization_vs_sum(
    base_map: dict[str, np.ndarray],
    delta_a: dict[str, np.ndarray],
    delta_b: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compare `BF16(W0 + dA + dB) - W0` against `(BF16(W0 + dA) - W0) + (BF16(W0 + dB) - W0)` on shared matrices."""
    shared = sorted(set(delta_a.keys()) & set(delta_b.keys()))
    per_mat: dict[str, Any] = {}
    for tname in shared:
        W0 = torch.from_numpy(base_map[tname]).to("cuda:0", dtype=torch.float32)
        dA = torch.from_numpy(delta_a[tname]).to("cuda:0", dtype=torch.float32)
        dB = torch.from_numpy(delta_b[tname]).to("cuda:0", dtype=torch.float32)
        r_joint = core.rounded_bf16_exact(W0 + dA + dB) - W0
        r_sum = (core.rounded_bf16_exact(W0 + dA) - W0) + (core.rounded_bf16_exact(W0 + dB) - W0)
        diff = r_joint - r_sum
        n_joint = max(float(torch.linalg.norm(r_joint).item()), 1e-12)
        n_sum = max(float(torch.linalg.norm(r_sum).item()), 1e-12)
        cos = float(torch.sum(r_joint * r_sum).item()) / (n_joint * n_sum)
        per_mat[tname] = {
            "frob_joint": round(n_joint, 5),
            "frob_sum_of_bf16": round(n_sum, 5),
            "rel_rounding_interaction_pct": round(100.0 * float(torch.linalg.norm(diff).item()) / n_joint, 4),
            "cosine_joint_vs_sum_of_bf16": round(cos, 6),
            "nonzero_interaction_entries_pct": round(100.0 * float((diff != 0).float().mean().item()), 3),
        }
        del W0, dA, dB, r_joint, r_sum, diff
    torch.cuda.empty_cache()
    return per_mat


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    tok = Tokenizer.from_file(str(TOK_PATH))
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    # Load Clean-60-v2 Half-0 development cohort & identical-token baseline turns (`0` Half 1!)
    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, index_c60 = exp.load_cohort(decl_mp)
    fit_members, _ = exp.split_halves(members_c60)
    order = list(exp.matrices(index_c60["layers"]))
    baseline_dir = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline"

    correct_fit = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
    steps_total = sum(int(m["steps"]) for m in fit_members)
    q_total = sum(int(m["question"]) for m in fit_members)
    fit_counts = [int(m["steps"]) for m in fit_members]

    cv_half = np.zeros(len(fit_members), dtype=bool)
    for grp in (~correct_fit, correct_fit):
        cv_half[np.flatnonzero(grp)[::2]] = True

    print("1. Reading Clean-60-v2 Half-0 baseline turns & running fold-isolated `localize_cohort_steps`...", flush=True)
    t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = exp._read_turn_prefix(
            baseline_dir / f"turn-{kind_i}-{layer_i}.f32",
            steps_total,
            expected_total_rows=steps_total + q_total,
        )

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        dev = torch.device("cuda:0")
        loc_full = core.localize_cohort_steps(t_h0, fit_counts, correct_fit, device=dev)
        h0_off = loc_full["offsets"]
        f0_m = [i for i in range(len(fit_members)) if cv_half[i]]
        f1_m = [i for i in range(len(fit_members)) if not cv_half[i]]
        t_f0 = np.concatenate([t_h0[h0_off[i][0] : h0_off[i][1]] for i in f0_m], axis=0)
        loc_f0 = core.localize_cohort_steps(t_f0, [fit_counts[i] for i in f0_m], correct_fit[f0_m], device=dev)
        del t_f0
        t_f1 = np.concatenate([t_h0[h0_off[i][0] : h0_off[i][1]] for i in f1_m], axis=0)
        loc_f1 = core.localize_cohort_steps(t_f1, [fit_counts[i] for i in f1_m], correct_fit[f1_m], device=dev)
        del t_h0, t_f1
        torch.cuda.empty_cache()

    hv1_gguf = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf"
    hv2_gguf = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"

    print("2. Streaming 70 core matrices & auditing BF16 realization...", flush=True)
    base_f32: dict[str, np.ndarray] = {}
    hv1_70_raw: dict[str, np.ndarray] = {}
    hv2_70_z23: dict[str, np.ndarray] = {}
    z23_set = {tensor_name_of(l, ks) for l, ks in Z23_SPECS}
    for l, ks in ALL_70_SPECS:
        tname = tensor_name_of(l, ks)
        w0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname])
        w_hv1 = read_gguf_tensor_f32(hv1_gguf, tensors_meta[tname])
        base_f32[tname] = w0
        hv1_70_raw[tname] = (w_hv1.astype(np.float64) - w0.astype(np.float64)).astype(np.float32)
        if tname in z23_set:
            w_hv2 = read_gguf_tensor_f32(hv2_gguf, tensors_meta[tname])
            hv2_70_z23[tname] = (w_hv2.astype(np.float64) - w0.astype(np.float64)).astype(np.float32)

    partA_path = OUT_DIR / "carbon_test3_partA_dev_controls_and_counterexamples.json"
    if partA_path.exists():
        print(f"3. Reusing verified {partA_path.name} on disk (rebuilding fast Z23 & scalar_bg overlays in ~5s)...", flush=True)
        partA_doc = json.loads(partA_path.read_text())
        ch2_pm = partA_doc["challenge2_magnitude_control_half0_dev"]["per_matrix"]
        hv1_70_scalar_bg = {}
        for l, ks in ALL_70_SPECS:
            mk = f"{l}{ks}"
            tn = tensor_name_of(l, ks)
            c_bg = float(ch2_pm[mk]["c_bg_scale"]) if mk in ch2_pm else 0.0
            hv1_70_scalar_bg[tn] = (hv1_70_raw[tn] * c_bg).astype(np.float32)
        del hv1_70_raw
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            _, _, _, x_c60_z23 = collect_stock_bg_and_clean60_h0_inputs(
                tok, tensors_meta, architecture, fit_members, loc_full
            )
            sym_clean_z23, sym_xwhite_z23, _ = build_symbolic_z23_clean_and_xwhite(
                tensors_meta, base_f32, x_c60_z23
            )
            del x_c60_z23
            gc.collect()
            torch.cuda.empty_cache()
    else:
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            print("3. Running Part A (Challenges 2 & 3 + BF16 Realization Audit on Development Half 0)...", flush=True)
            x_bg, x_act, x_intact, x_c60_z23 = collect_stock_bg_and_clean60_h0_inputs(
                tok, tensors_meta, architecture, fit_members, loc_full
            )
            hv1_70_filt, hv1_70_scalar_bg, ch2_summary = run_challenge2_magnitude_control(
                base_f32, hv1_70_raw, x_bg, x_act, x_intact
            )
            del hv1_70_raw, x_bg, x_act, x_intact
            gc.collect()
            sym_clean_z23, sym_xwhite_z23, xwhite_stats = build_symbolic_z23_clean_and_xwhite(
                tensors_meta, base_f32, x_c60_z23
            )
            del x_c60_z23
            ch3_summary = run_challenge3_blind_fold_dependency_and_counterexamples(
                tensors_meta, architecture, fit_members, cv_half, loc_f0, loc_f1, hv1_gguf, hv2_gguf, hv1_70_filt
            )
            del hv1_70_filt
            bf16_audit_70 = audit_bf16_realization_vs_sum(base_f32, hv2_70_z23, sym_clean_z23)
            bf16_audit_433 = audit_bf16_realization_vs_sum(base_f32, hv2_70_z23, sym_xwhite_z23)
            gc.collect()
            torch.cuda.empty_cache()

        partA_doc = {
            "elapsed_partA_s": round(time.monotonic() - t_start, 2),
            "challenge2_magnitude_control_half0_dev": ch2_summary,
            "challenge3_blind_fold_dependency_and_counterexamples": ch3_summary,
            "symbolic_cross_domain_whitening_half0": xwhite_stats,
            "challenge1_bf16_realization_vs_sum": {
                "hv2_70mat_plus_sym_clean_z23": bf16_audit_70,
                "hv2_433_no_ple_plus_sym_xwhite_z23": bf16_audit_433,
            },
        }
        partA_path.write_text(json.dumps(partA_doc, indent=2) + "\n")
        print(
            f"   Part A saved -> {partA_path.name} ({partA_doc['elapsed_partA_s']}s)",
            flush=True,
        )

    def _reset_memfd_from_gguf(mem_fd: int, src_gguf: Path, revert_ple_from_stock: bool) -> int:
        os.lseek(mem_fd, 0, os.SEEK_SET)
        with src_gguf.open("rb") as sf:
            while True:
                buf = sf.read(16 * 1024 * 1024)
                if not buf:
                    break
                os.write(mem_fd, buf)
        rev_cnt = 0
        if revert_ple_from_stock:
            with ORIGINAL_MODEL.open("rb") as f0:
                fd0 = f0.fileno()
                for tname, spec in tensors_meta.items():
                    if any(sub in tname for sub in PLE_SUBSTRINGS):
                        off, nb = int(spec["offset_bytes"]), int(spec["bytes"])
                        raw = os.pread(fd0, nb, off)
                        os.pwrite(mem_fd, raw, off)
                        rev_cnt += 1
        return rev_cnt

    composed_z23_over_hv2 = {
        tname: (hv2_70_z23[tname].astype(np.float64) + d_sym.astype(np.float64)).astype(np.float32)
        for tname, d_sym in sym_xwhite_z23.items()
    }

    # Part B — Live RAM `memfd` Generation Suite (`5` arms, releasing GPU 0 lock between every arm, < 2 GB Python RAM!)
    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [
        c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
    ]

    s4b = json.loads((STAGE4_DIR / "stage4b_zone_isolation_results.json").read_text())
    stock_p2_ids = {
        str(p["id"]) for p in s4b["stock"]["physics_p2_1792"]["problems"] if bool(p["exact"])
    }

    # Each tuple: `(arm_id, desc, base_gguf, revert_ple, delta_overlay_against_stock)`
    arms_spec = [
        (
            "hv1_70mat_scalar_bg_matched",
            "CHALLENGE 2 LIVE CONTROL: Unfiltered Harmony v1 70 matrices scaled per-matrix by c_k^{bg} to IDENTICAL 1.0000x background drive as hv1_70mat_carrier_filtered",
            ORIGINAL_MODEL,
            False,
            hv1_70_scalar_bg,
        ),
        (
            "sym_clean_z23_standalone",
            "CHALLENGE 1 MISSING FACTORIAL CELL: Standalone channel-clean Symbolic Zone 2+3 (Z2_null_KV14 + Z3_FFN1340, 5 matrices, alpha=0.02)",
            ORIGINAL_MODEL,
            False,
            sym_clean_z23,
        ),
        (
            "sym_xwhite_z23_standalone",
            "CROSS-DOMAIN WHITENED SYMBOLIC STANDALONE: Symbolic Zone 2+3 with V cross-whitened against unlabeled Clean-60 Half-0 states (alpha=0.02)",
            ORIGINAL_MODEL,
            False,
            sym_xwhite_z23,
        ),
        (
            "hv2_433_no_ple_standalone",
            "CO-ADAPTED 0-PLE PHYSICS STANDALONE: Harmony v2 with all PLE tensors reverted to Stock (417 co-adapted non-PLE tensors) across all 4 domains",
            hv2_gguf,
            True,
            {},
        ),
        (
            "composed_hv2_433_plus_sym_xwhite",
            "CO-ADAPTED MULTI-CAPABILITY COMPOSITION: hv2_433_no_ple (417 co-adapted non-PLE tensors) + sym_xwhite_z23 (cross-domain whitened Symbolic Zone 2+3)",
            hv2_gguf,
            True,
            composed_z23_over_hv2,
        ),
    ]

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    ct2_doc = json.loads((OUT_DIR / "carbon_test2_full70_rescue_and_composition.json").read_text())
    results_arms: dict[str, Any] = {
        "stock_reference": ct2_doc["arms"]["stock_reference"],
        "ct2_hv1_70mat_raw_audit": audit_p2_dollar_safe_and_transitions(
            ct2_doc["arms"]["hv1_70mat_raw"]["physics_p2_1792"], stock_p2_ids
        ),
        "ct2_hv1_70mat_carrier_filtered_audit": audit_p2_dollar_safe_and_transitions(
            ct2_doc["arms"]["hv1_70mat_carrier_filtered"]["physics_p2_1792"], stock_p2_ids
        ),
        "ct2_hv2_70mat_only_audit": audit_p2_dollar_safe_and_transitions(
            ct2_doc["arms"]["hv2_70mat_only"]["physics_p2_1792"], stock_p2_ids
        ),
        "ct2_composed_hv2_70_plus_sym_clean_audit": audit_p2_dollar_safe_and_transitions(
            ct2_doc["arms"]["composed_hv2_70_plus_sym_clean"]["physics_p2_1792"], stock_p2_ids
        ),
    }

    out_path = OUT_DIR / "carbon_test3_round2a_results.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text()).get("arms", {})
        results_arms.update(existing)

    app = baseline.controller(baseline.MEASURED)
    mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
    mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
    touched: set[str] = set()

    print("4. Running Part B (5 live RAM `memfd` arms across 60 prompts / 4 domains)...", flush=True)
    try:
        cur_base_gguf = ORIGINAL_MODEL
        cur_rev_ple = False
        for arm_id, desc, arm_base_gguf, arm_rev_ple, d_map in arms_spec:
            if arm_id in results_arms:
                print(f"  [{arm_id:32s}] (reusing saved arm result)", flush=True)
                continue
            tag = f"ct3-{arm_id}"
            with lock_path.open("a+") as lock_fd:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                t_a = time.monotonic()
                if arm_base_gguf != cur_base_gguf or arm_rev_ple != cur_rev_ple:
                    _reset_memfd_from_gguf(mem_fd, arm_base_gguf, arm_rev_ple)
                    touched.clear()
                    cur_base_gguf = arm_base_gguf
                    cur_rev_ple = arm_rev_ple
                w_info = write_tensors_to_memfd(mem_fd, arm_base_gguf, tensors_meta, base_f32, d_map, touched)
                sym_sum, p2_res, da_res = eval_unified_60_batch(
                    sym_h1_cases, p2_panel, dna_arith_cases, mem_arg, (mem_fd,), env, tag
                )
                dt = time.monotonic() - t_a
            shutil.rmtree(Path(f"/tmp/stage5b-{tag}"), ignore_errors=True)

            p2_audit = audit_p2_dollar_safe_and_transitions(p2_res, stock_p2_ids)
            dna_s = da_res["by_domain"]["antiparallel_dna_indel_frame"]
            ari_s = da_res["by_domain"]["nonframe_3digit_alternating_arith"]
            ds_t = p2_audit["dollar_safe_by_tier"]

            results_arms[arm_id] = {
                "description": desc,
                "elapsed_s": round(dt, 2),
                "write": w_info,
                "symbolic_unseen_half1": sym_sum,
                "physics_p2_1792": p2_res,
                "physics_p2_dollar_safe_audit": p2_audit,
                "dna_and_arith": da_res,
            }
            out_path.write_text(
                json.dumps(
                    {
                        "partA_summary_file": partA_path.name,
                        "arms": results_arms,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                f"  [{arm_id:32s}] ({dt:5.1f}s) | "
                f"SymH1: M_op={sym_sum['M_op_ok']:2d}/24 (full={sym_sum['task_exact']:2d}/24, M_time={sym_sum['M_time_live']:2d}/{sym_sum['M_time_denom']:2d}) | "
                f"PhysP2={p2_audit['dollar_safe_exact_of_16']:2d}/16 [raw={p2_res['exact_of_16']:2d}] "
                f"(A={ds_t['A']}/8 B={ds_t['B']}/4 C={ds_t['C']}/4 | kept={p2_audit['kept_of_8']} new={p2_audit['new_of_8']} lost={p2_audit['lost_of_8']}) | "
                f"DNA={dna_s['exact']}/10 | Arith3D={ari_s['exact']}/10",
                flush=True,
            )
    finally:
        os.close(mem_fd)

    print(f"\nCompleted Carbon Cross-Test 3 -> {out_path} in {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
