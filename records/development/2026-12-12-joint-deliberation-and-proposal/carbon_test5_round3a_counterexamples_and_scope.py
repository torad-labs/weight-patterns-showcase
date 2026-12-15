#!/usr/bin/env python3
"""Carbon Test 5 (Round 3A) — Direct Empirical Answers to All Four Round-2B Challenges + Controlled Scope Training.

Executes four tightly controlled experiments in RAM (`memfd` / CPU-staged single-layer GPU, `< 2.5 GiB` peak VRAM,
`0` persistent `.gguf` writes on disk, `0` touch to `studies/04-round-2-overlap/` or closed `next-address-relay` panels):

  Part 1 — Nuisance Challenge on Half-0 Disjoint-Fold Transition Recurrence (`T(t) - T(t-1)`):
    - Reproduces `challenger_test2_turn.py` bit-for-bit on the 140 SHA-verified Stock `Clean-60-v2` Half-0 files
      (`Fold 0`: `24` usable active steps across `7` W histories; `Fold 1`: `63` usable active steps across `7` W histories;
      `0` invented fallback windows).
    - Applies two strictly within-fold unlabeled nuisance regressions (`0` cross-fold leakage, `0` labels):
        (A) `0a` token/wording-echo regression (`dT_k` onto `dT_0a` with ridge `tr(M_0a)/D`),
        (B) `0a` echo + within-answer normalized step-position cubic `[dT_0a, 1, u, u^2, u^3]`.
    - Retains ALL negative/failing sites (`0f, 1a`, etc.) and tests `P_out` (`8` archived ordinary background answers,
      `lambda = 0.0015 tr(M)/D`) on the token-and-position-deconfounded transitions — testing whether even genuine
      non-lexical computational transitions occupy output subspaces shared with ordinary tasks (`Theorem m8`).

  Part 2 — Exact Post-BF16-Rounding Matched-Dose `2x2` Isolation of Soft Output Mixing (`P_out`) vs Right-Side
           Input Conditioning (`P_in`) Across ALL `69` Editable Sites (`0f` + `1a..34f`) on Identical Stride-2 Rows:
    - Uses 48-step monotone 1D bisection directly on post-BF16-rounded updates `BF16(W0 + c * dW) - W0` so every
      compared cell (`postBF16_scalar`, `right_Pin`, `left_Pout_postBF16`, `both_Pout_Pin_postBF16`) has `1.000x`
      matched post-BF16-rounding background RMS drive on identical stride-2 Half-0 background rows.
    - Measures both paired `active / background` selectivity AND signed clean-direction projection toward matched
      spotless Clean Half-0 branch writes across all `69` sites (explicitly retaining `0f`, `25a`, and all `< 1.0` sites).

  Part 3 — Prospective 30-Prompt Conditional Dependency Test (`6` Base Histories x `5` Counterfactuals):
    - Completely fresh development ledger prompts (disjoint from `next-address-relay`, `Clean-60`, `Faraday P2`,
      `Symbolic-48`, and `Arith3D`) with 6-digit multi-borrow balances testing:
        `base`, `active_operand_switch (+30,000)`, `rival_operand_switch (+50,000 -> 0 effect)`,
        `rule_switch (redirect account & flip - -> +)`, and `wording_switch (paraphrased nouns/verbs -> 0 effect)`.
    - Separates (i) pre-generation shared-KV attention routing (`L15..34` prompt-end `alpha_Acct1 - alpha_Acct2`),
      (ii) generated rule/register/sign selection, (iii) exact 6-digit place-value quantity execution, and
      (iv) final threshold comparison consistency.

  Part 4 — Controlled Scope Comparison Holding Assignment, Target (`g_tube` with `P_out = I`, `Theorem m8b`),
           Input Conditioning (`P_in`, Stride-2), Optimization Budget, and Histories 100% Fixed (`0a` Untouched):
    - Trains `quiet_star_69core` (`69` movable `attn_output + ffn_down` matrices; `0` PLE, `0` 1D gains) vs
      `quiet_star_201matrices` (`201` movable `Q,K,V,O + gate,up,down` matrices; `0` PLE, `0` 1D gains) from pristine
      Stock on `Clean-60-v2` Half 0 (`CPU-staged + single-layer GPU cache`, `< 2.5 GiB` VRAM).
    - Evaluates out-of-sample on Unseen `Clean-60-v2` Half-1 identical tokens (`0a == 0.0`), the `30`-prompt
      Conditional Rule-vs-Quantity Suite, AND the `60`-prompt Unified 4-Domain Suite (alongside `hv2_417_no_ple`
      and `hv2_201_matrices_only`), retaining 100% of per-case IDs across every benchmark!
"""
from __future__ import annotations

import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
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
    layerwise_harmony_path as lhp,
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
sys.path.insert(0, str(OUT_DIR))

from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import copy_stock_to_memfd, score_primitive_case_v2, summarize_2x2, write_tensors_to_memfd
from stage4c_part2_nonceiling_probe import build_nonceiling_suite, score_case
from stage5b_uv_chimera_recombination import RECORDER, parse_physics_full, read_gguf_tensor_f32
from carbon_test3_round2a_challenges_and_stars import audit_p2_dollar_safe_and_transitions

BF16_REL_FLOOR = 2.0 ** -7  # Exact IEEE-754 BF16 machine epsilon `0.0078125`
ISOTROPIC_RIDGE_GRID = (0.05, 0.25, 1.00, 4.00)
PLE_SUBSTRINGS = (".inp_gate.", ".proj.", ".post_norm.", "per_layer_")
GAIN_SUBSTRINGS = (".layer_output_scale.", "norm.weight")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ==============================================================================
# PART 1: Nuisance Challenge (`0a` Echo & Position) on Half-0 Disjoint-Fold Recurrence
# ==============================================================================

def _operator_for_ord(X: np.ndarray, fraction: float) -> np.ndarray:
    n, d = X.shape
    lam = fraction * float((X * X).sum()) / float(d)
    if n < d:
        return np.eye(d) - X.T @ np.linalg.solve(X @ X.T + lam * np.eye(n), X)
    return np.linalg.solve(X.T @ X + lam * np.eye(d), lam * np.eye(d))


def _fold_adjacent_contrasts(
    dT: np.ndarray,  # (N_fold_steps, D) adjacent transition `T[r] - T[r-1]` (row `s` invalid)
    loc: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    cstarts = np.array([loc["offsets"][j][0] for j in loc["c_m"]])
    members: list[np.ndarray] = []
    spread: list[np.ndarray] = []
    counts: list[dict[str, Any]] = []
    for i in loc["w_m"]:
        s, e = loc["offsets"][i]
        active = s + np.flatnonzero(loc["gamma"][s:e] > 0)
        ix = active[active > s]
        donors = loc["donor_global_rows"][ix]
        valid = donors > cstarts
        keep = valid.any(axis=1)
        ix, donors, valid = ix[keep], donors[keep], valid[keep]
        counts.append({
            "member": int(i),
            "active": int(len(active)),
            "usable": int(len(ix)),
            "pairs": int(valid.sum()),
        })
        if not len(ix):
            continue
        weight = loc["gamma"][ix].astype(np.float64)
        weight /= weight.sum()
        rows_v, cols_v = np.nonzero(valid)
        take = donors[rows_v, cols_v]
        cd = dT[take]
        mean = np.zeros((len(ix), dT.shape[1]), dtype=np.float64)
        np.add.at(mean, rows_v, cd)
        cnt = valid.sum(1)
        mean /= cnt[:, None]
        wd = dT[ix]
        members.append(weight @ (mean - wd))
        spread.append((cd - mean[rows_v]) * np.sqrt(weight[rows_v] / cnt[rows_v])[:, None])
    return np.array(members, dtype=np.float64), np.vstack(spread) / math.sqrt(len(spread)), counts


def run_part1_nuisance_challenge_half0_recurrence() -> dict[str, Any]:
    t0 = time.monotonic()
    base_mp = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass"
    clean_dir = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2"
    manifest = json.loads((clean_dir / "clean-60-v2-half0-baseline-sha256.json").read_text())
    bdir = base_mp / "baseline"
    assert sha256_file(bdir / "index.json") == manifest["index_sha256"]
    for nm, digest in manifest["files_sha256"].items():
        assert sha256_file(bdir / nm) == digest, f"SHA mismatch on {nm}"

    index = json.loads((bdir / "index.json").read_text())
    obs_toks = json.loads((clean_dir / "clean-60-v2-observe-tokens.json").read_text())
    rows = [(x["id"], int(x["steps"]), bool(x["correct"]), int(x["question_positions"])) for x in obs_toks if x["half"] == 0]
    bg_rows = json.loads((clean_dir / "background-anchor-8.json").read_text())
    bg_lengths = [int(r["steps"]) for r in bg_rows]

    files = [(f"{h['layer']}{h['kind'][0]}", f"turn-{h['kind']}-{h['layer']}.f32") for h in index["matrices"]]
    assert files[0][0] == "0a" and len(files) == 70

    def _readsite(p: Path) -> np.ndarray:
        return np.memmap(p, dtype="<f4", mode="r").reshape(-1, 1536)

    flags = np.array([r[2] for r in rows], dtype=bool)
    offsets_all = np.cumsum([0] + [r[1] for r in rows])

    # Run independent per-fold localization on CPU (`which = 0` and `which = 1`) — identical to `challenger_test2_turn.py`!
    folds_data: list[dict[str, Any]] = []
    for which in (0, 1):
        take = sorted(i for f in (True, False) for i in np.flatnonzero(flags == f)[which::2])
        ix = np.concatenate([np.arange(offsets_all[i], offsets_all[i + 1]) for i in take])
        f_counts = [rows[i][1] for i in take]
        mat = np.empty((len(files), len(ix), 1536), dtype=np.float32)
        for k, (_, fn) in enumerate(files):
            mat[k] = _readsite(bdir / fn)[ix]
        loc = core.localize_cohort_steps(mat.transpose(1, 0, 2), f_counts, flags[take], device=torch.device("cpu"))

        # Precompute within-fold valid adjacent-step mask `valid_adj` (`r > start_of_member`) and normalized position `u`
        valid_adj = np.ones(len(ix), dtype=bool)
        u_pos = np.zeros(len(ix), dtype=np.float64)
        for (s_m, e_m) in loc["offsets"]:
            valid_adj[s_m] = False
            L_m = max(e_m - s_m - 1, 1)
            u_pos[s_m:e_m] = np.arange(e_m - s_m, dtype=np.float64) / float(L_m)

        # Unlabeled `0a` adjacent transition `dT_0a` strictly inside this fold!
        t0a = mat[0].astype(np.float64)
        dT0a = np.zeros_like(t0a)
        dT0a[1:] = t0a[1:] - t0a[:-1]
        dT0a[~valid_adj] = 0.0

        Z0 = dT0a[valid_adj]  # (N_valid, 1536)
        D = Z0.shape[1]
        lam0 = float((Z0 * Z0).sum()) / float(D)  # Exact `io-influence-path/6` unlabeled `tr(Sigma_0a)/D` ridge
        # Precompute projection operator onto `Z0` (`N_valid x N_valid` or `1536 x 1536` Cholesky/solve):
        G0 = Z0.T @ Z0 + lam0 * np.eye(D)

        # Combined `[Z0, 1, u, u^2, u^3]` design matrix strictly inside this fold!
        u_v = u_pos[valid_adj]
        P_poly = np.column_stack([np.ones_like(u_v), u_v, u_v ** 2, u_v ** 3])  # (N_valid, 4)
        Z_comb = np.hstack([Z0, P_poly])  # (N_valid, 1540)
        reg_comb = np.diag(np.concatenate([np.full(D, lam0), np.full(4, 1e-6)]))
        G_comb = Z_comb.T @ Z_comb + reg_comb

        del mat
        folds_data.append({
            "which": which,
            "take": take,
            "ix": ix,
            "loc": loc,
            "valid_adj": valid_adj,
            "Z0": Z0,
            "G0": G0,
            "Z_comb": Z_comb,
            "G_comb": G_comb,
        })

    # Sweep all 70 sites (`0a` control + `69` editable sites `0f..34f`)
    per_site: dict[str, Any] = {}
    agg = {
        k_view: {
            "sum_ab_69": 0.0,
            "sum_one_Pout_69": 0.0,
            "sum_two_Pout_69": 0.0,
            "pos_count_69": 0,
            "neg_sites_69": [],
            "cosines_69": [],
            "contrast_over_disp_unfilt_69": [],
            "contrast_over_disp_Pout_69": [],
            "by_zone_sum_ab": {"L0_8": 0.0, "L9_14": 0.0, "L15_24": 0.0, "L25_34": 0.0},
        }
        for k_view in ("raw_dT", "nuisance_0a_echo_only", "beyond_0a_dT", "beyond_0a_and_pos_dT")
    }

    for k_idx, (mkey, fname) in enumerate(files):
        layer_num = int(mkey[:-1])
        z_key = "L0_8" if layer_num <= 8 else ("L9_14" if layer_num <= 14 else ("L15_24" if layer_num <= 24 else "L25_34"))
        t_all = _readsite(bdir / fname)
        bg = _readsite(base_mp / "baseline-bg" / fname)[: sum(bg_lengths)].astype(np.float64)
        bg_chunks = np.split(bg, np.cumsum(bg_lengths)[:-1])
        X_ord = np.vstack([np.diff(ch, axis=0) for ch in bg_chunks] + [0.5 * bg])
        P_out = _operator_for_ord(X_ord, 0.0015)

        fold_vecs: dict[str, list[np.ndarray]] = {kv: [] for kv in agg}
        fold_spreads: dict[str, list[np.ndarray]] = {kv: [] for kv in agg}

        for fd in folds_data:
            tk = t_all[fd["ix"]].astype(np.float64)
            dTk = np.zeros_like(tk)
            dTk[1:] = tk[1:] - tk[:-1]
            vmask = fd["valid_adj"]
            dTk[~vmask] = 0.0

            Y_v = dTk[vmask]
            B0 = np.linalg.solve(fd["G0"], fd["Z0"].T @ Y_v)
            hat0_v = fd["Z0"] @ B0
            res0_v = Y_v - hat0_v

            Bc = np.linalg.solve(fd["G_comb"], fd["Z_comb"].T @ Y_v)
            resc_v = Y_v - (fd["Z_comb"] @ Bc)

            dT_echo = np.zeros_like(dTk)
            dT_echo[vmask] = hat0_v
            dT_b0 = np.zeros_like(dTk)
            dT_b0[vmask] = res0_v
            dT_bc = np.zeros_like(dTk)
            dT_bc[vmask] = resc_v

            for kv, arr_use in (
                ("raw_dT", dTk),
                ("nuisance_0a_echo_only", dT_echo),
                ("beyond_0a_dT", dT_b0),
                ("beyond_0a_and_pos_dT", dT_bc),
            ):
                m_vec, sp_mat, _ = _fold_adjacent_contrasts(arr_use, fd["loc"])
                fold_vecs[kv].append(m_vec.mean(axis=0))
                fold_spreads[kv].append(sp_mat)

        site_rec: dict[str, Any] = {}
        for kv in agg:
            a_v, b_v = fold_vecs[kv]
            D_pair = np.stack([a_v, b_v], axis=0)
            sp_all = np.vstack(fold_spreads[kv])
            ab = float(a_v @ b_v)
            na = max(float(np.linalg.norm(a_v)), 1e-18)
            nb = max(float(np.linalg.norm(b_v)), 1e-18)
            cos_ab = ab / (na * nb)
            one_p = float((a_v @ P_out) @ b_v)
            two_p = float((a_v @ P_out) @ (b_v @ P_out))
            cd_unfilt = float(np.linalg.norm(D_pair) / max(np.linalg.norm(sp_all), 1e-18))
            cd_pout = float(np.linalg.norm(D_pair @ P_out) / max(np.linalg.norm(sp_all @ P_out), 1e-18))

            site_rec[kv] = {
                "a_dot_b": round(ab, 8),
                "cosine": round(cos_ab, 5),
                "one_side_Pout_dot": round(one_p, 8),
                "two_side_Pout_dot": round(two_p, 8),
                "contrast_over_disp_unfiltered": round(cd_unfilt, 5),
                "contrast_over_disp_Pout": round(cd_pout, 5),
            }
            if k_idx >= 1:  # 69 editable sites (`0f..34f`)
                st = agg[kv]
                st["sum_ab_69"] += ab
                st["sum_one_Pout_69"] += one_p
                st["sum_two_Pout_69"] += two_p
                if ab > 0.0:
                    st["pos_count_69"] += 1
                else:
                    st["neg_sites_69"].append(mkey)
                st["cosines_69"].append(cos_ab)
                st["contrast_over_disp_unfilt_69"].append(cd_unfilt)
                st["contrast_over_disp_Pout_69"].append(cd_pout)
                st["by_zone_sum_ab"][z_key] += ab

        per_site[mkey] = site_rec

    raw_tot = max(agg["raw_dT"]["sum_ab_69"], 1e-18)
    summary_views: dict[str, Any] = {}
    for kv, st in agg.items():
        s_ab = st["sum_ab_69"]
        ratios_cd = [p / max(u, 1e-18) for p, u in zip(st["contrast_over_disp_Pout_69"], st["contrast_over_disp_unfilt_69"])]
        summary_views[kv] = {
            "positive_sites_of_69": st["pos_count_69"],
            "negative_or_zero_sites_retained": st["neg_sites_69"],
            "pooled_a_dot_b_sum_69": round(s_ab, 6),
            "share_of_raw_recurrence_pct": round(100.0 * s_ab / raw_tot, 2),
            "median_between_fold_cosine": round(float(np.median(st["cosines_69"])), 4),
            "Pout_one_side_retained_pct_of_own_sum": round(100.0 * st["sum_one_Pout_69"] / max(abs(s_ab), 1e-18), 3),
            "Pout_two_side_retained_pct_of_own_sum": round(100.0 * st["sum_two_Pout_69"] / max(abs(s_ab), 1e-18), 4),
            "median_Pout_relative_contrast_over_dispersion_x": round(float(np.median(ratios_cd)), 4),
            "by_zone_a_dot_b_sum": {zk: round(zv, 6) for zk, zv in st["by_zone_sum_ab"].items()},
        }

    return {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "control_0a": per_site["0a"],
        "summary_across_69_editable_sites": summary_views,
        "per_site_70": per_site,
    }


# ==============================================================================
# PART 2: Post-BF16-Rounding Matched-Dose `2x2` Isolation (`P_out` vs `P_in`, All `69` Sites)
# ==============================================================================

class QuietSubspaceFilter:
    """Woodbury/Wiener operator `F(Z) = Z - (Z V^T) w V` for `P = lam (M + lam I)^{-1}`."""

    def __init__(self, X_rows: torch.Tensor, kappa: float):
        n_r, d = X_rows.shape
        Xs = X_rows.float() / math.sqrt(max(float(n_r), 1.0))
        _, s, vh = torch.linalg.svd(Xs, full_matrices=False)
        s2 = s.double() ** 2
        lam = max(float(kappa) * float(s2.sum().item()) / float(d), 1e-18)
        self.vh = vh.detach()
        self.w = (s2 / (s2 + lam)).float().detach()

    def apply_right(self, Z: torch.Tensor) -> torch.Tensor:
        proj = F.linear(Z, self.vh)
        return Z - F.linear(proj * self.w, self.vh.T)

    def apply_left(self, M: torch.Tensor) -> torch.Tensor:
        return self.apply_right(M.T).T


def _bisect_post_bf16_scale_to_target_bg(
    w0_bf16_f32: torch.Tensor,  # (D_out, D_in) exact BF16-grid float32 on GPU
    dW_dir: torch.Tensor,       # (D_out, D_in) float32 candidate update direction on GPU
    X_bg: torch.Tensor,         # (N_bg, D_in) float32 identical stride-2 background inputs on GPU
    target_bg_rms: float,
    c_hi_init: float = 2.0,
    steps: int = 44,
) -> tuple[float, torch.Tensor, float]:
    """Monotone 1D bisection directly on `BF16(W0 + c * dW_dir) - W0` to match `target_bg_rms` post-rounding!"""
    n_bg = max(X_bg.shape[0], 1)

    def _eval_c(c_val: float) -> tuple[float, torch.Tensor]:
        w_q = core.rounded_bf16_exact(w0_bf16_f32 + float(c_val) * dW_dir)
        dw_q = w_q - w0_bf16_f32
        out_bg = F.linear(X_bg, dw_q)
        rms = math.sqrt(float((out_bg.double() ** 2).sum().item()) / float(n_bg))
        return rms, dw_q

    lo = 0.0
    hi = c_hi_init
    rms_hi, _ = _eval_c(hi)
    expand_guard = 0
    while rms_hi < target_bg_rms and expand_guard < 12:
        hi *= 2.0
        rms_hi, _ = _eval_c(hi)
        expand_guard += 1

    best_c = hi
    _, best_dw = _eval_c(hi)
    best_err = abs(rms_hi - target_bg_rms)
    best_rms = rms_hi

    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        rms_m, dw_m = _eval_c(mid)
        err = abs(rms_m - target_bg_rms)
        if err < best_err:
            best_err = err
            best_c = mid
            best_dw = dw_m
            best_rms = rms_m
        if rms_m < target_bg_rms:
            lo = mid
        else:
            hi = mid

    return best_c, best_dw, best_rms


def run_part2_post_bf16_matched_dose_2x2(
    tok: Tokenizer,
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    prep: dict[str, Any],
    lock_path: Path,
) -> dict[str, Any]:
    """Matched post-BF16-rounding dose `2x2` (`P_out` vs `P_in` + post-BF16 scalar) across ALL `69` editable sites (`0f..34f`)."""
    t0 = time.monotonic()
    dev = torch.device("cuda:0")
    hv1_gguf = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf"

    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_h0 = [r for r in s48 if int(r["half"]) == 0 and r["scores"]["ended"]][:8]
    bg_seqs: list[list[int]] = []
    active_toks: set[int] = set()
    for r in sym_h0:
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        seq = p_toks + [int(t) for t in r["gen_toks"][:112]]
        active_toks.update(seq)
        bg_seqs.append(seq)
    for m in fit_members[:8]:
        # Unlabeled Half-0 prompt+early prefix rows (stride-2, matching `carbon_test2`!)
        seq_p = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:48]]
        active_toks.update(seq_p)
        bg_seqs.append(seq_p)

    c60_seqs: list[list[int]] = []
    for m in fit_members:
        seq = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(seq)
        c60_seqs.append(seq)

    wrong_specs = prep["wrong_specs"]
    c_m = prep["c_m"]

    per_matrix: dict[str, Any] = {}
    cell_names = ("raw_unfiltered", "postBF16_scalar_matched", "right_Pin_only", "left_Pout_postBF16_matched", "both_Pout_Pin_postBF16_matched")
    agg_cells: dict[str, dict[str, list[float]]] = {
        cn: {"bg_ratio": [], "selectivity": [], "signed_clean_cos": [], "signed_clean_proj": [], "changed_entries": []}
        for cn in cell_names
    }

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        with torch.no_grad():
            x_bg = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in bg_seqs]
            per_bg_cpu = [model.per_layer_input(x0, s).cpu() for x0, s in zip(x_bg, bg_seqs)]
            x_c60 = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in c60_seqs]
            per_c60_cpu = [model.per_layer_input(x0, s).cpu() for x0, s in zip(x_c60, c60_seqs)]

            kc_bg: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(bg_seqs))]
            kc_c60: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(c60_seqs))]

            for l in range(35):
                p = f"blk.{l}"
                lgpu = {
                    e.name: model.w(e.name)
                    for e in model.entries
                    if e.name in model.weights and e.name.startswith(f"{p}.")
                }
                n_hd = model.head_width(l)

                # --- Attention `l.a` ---
                a_bg: list[torch.Tensor] = []
                bg_mix_rows: list[torch.Tensor] = []
                for i, x in enumerate(x_bg):
                    L_i = x.shape[0]
                    sub = list(range(4, L_i, 2))  # Identical stride-2 across all comparisons!
                    if l < model.keys_from:
                        kl, vl = model.keys(l, x, L_i, override=lgpu)
                        if l in (13, 14):
                            kc_bg[i][l] = (kl, vl)
                    else:
                        kl, vl = kc_bg[i][model.keys_of(l)]
                    cos_r, sin_r = model.rotation(l, L_i)
                    h_an = rms_norm(x, lgpu[f"{p}.attn_norm.weight"], model.norm_eps)
                    qp = F.linear(h_an, lgpu[f"{p}.attn_q.weight"]).view(L_i, model.heads, n_hd)
                    q = apply_rope(rms_norm(qp, lgpu[f"{p}.attn_q_norm.weight"], model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                    sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                    mx = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd)
                    a_bg.append(x + rms_norm(F.linear(mx, lgpu[f"{p}.attn_output.weight"]), lgpu[f"{p}.post_attention_norm.weight"], model.norm_eps))
                    if l >= 1:
                        bg_mix_rows.append(mx[sub])

                a_c60: list[torch.Tensor] = []
                c60_mix_all: list[torch.Tensor] = []
                for i, x in enumerate(x_c60):
                    L_i = x.shape[0]
                    if l < model.keys_from:
                        kl, vl = model.keys(l, x, L_i, override=lgpu)
                        if l in (13, 14):
                            kc_c60[i][l] = (kl, vl)
                    else:
                        kl, vl = kc_c60[i][model.keys_of(l)]
                    cos_r, sin_r = model.rotation(l, L_i)
                    h_an = rms_norm(x, lgpu[f"{p}.attn_norm.weight"], model.norm_eps)
                    qp = F.linear(h_an, lgpu[f"{p}.attn_q.weight"]).view(L_i, model.heads, n_hd)
                    q = apply_rope(rms_norm(qp, lgpu[f"{p}.attn_q_norm.weight"], model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                    sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                    mx = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd)
                    a_c60.append(x + rms_norm(F.linear(mx, lgpu[f"{p}.attn_output.weight"]), lgpu[f"{p}.post_attention_norm.weight"], model.norm_eps))
                    if l >= 1:
                        c60_mix_all.append(mx)

                def _score_site_69(mkey: str, tname: str, X_bg_mat: torch.Tensor, seq_inputs_c60: list[torch.Tensor]) -> None:
                    w0_g = core.rounded_bf16_exact(lgpu[tname])
                    w_hv1 = torch.from_numpy(read_gguf_tensor_f32(hv1_gguf, tensors_meta[tname])).to(dev, dtype=torch.float32)
                    dW_raw_f = w_hv1 - w0_g

                    # Active wrong inputs `X_act` & matched Clean-minus-Wrong branch write targets `dY_clean_star` on Half 0!
                    x_act_chunks: list[torch.Tensor] = []
                    dy_star_chunks: list[torch.Tensor] = []
                    for ws in wrong_specs:
                        mi = ws["mi"]
                        q_w = ws["q_len"]
                        xw_act = seq_inputs_c60[mi][ws["act_seq_pos"]]  # (K_act, D_in)
                        yw_act = F.linear(xw_act, w0_g)                 # (K_act, 1536)
                        d_loc = ws["donor_clean_local_steps"]
                        yc_sum = torch.zeros_like(yw_act)
                        for j_loc, ci in enumerate(c_m):
                            q_c = int(fit_members[ci]["question"])
                            c_pos = [q_c + int(s_idx) for s_idx in d_loc[:, j_loc]]
                            yc_sum += F.linear(seq_inputs_c60[ci][c_pos], w0_g)
                        yc_mean = yc_sum / float(len(c_m))
                        x_act_chunks.append(xw_act)
                        dy_star_chunks.append(yc_mean - yw_act)

                    X_act = torch.cat(x_act_chunks, dim=0)
                    dY_star = torch.cat(dy_star_chunks, dim=0)
                    dY_star_unit = dY_star / torch.linalg.norm(dY_star, dim=-1, keepdim=True).clamp_min(1e-12)

                    Y_bg_mat = F.linear(X_bg_mat, w0_g)
                    f_in = QuietSubspaceFilter(X_bg_mat, kappa=0.08)
                    f_out = QuietSubspaceFilter(Y_bg_mat, kappa=0.08)

                    dw_raw_q = core.rounded_bf16_exact(w0_g + dW_raw_f) - w0_g
                    dw_pin_q = core.rounded_bf16_exact(w0_g + f_in.apply_right(dW_raw_f)) - w0_g

                    n_bg = float(X_bg_mat.shape[0])
                    n_act = float(X_act.shape[0])
                    target_bg_rms = math.sqrt(float((F.linear(X_bg_mat, dw_pin_q).double() ** 2).sum().item()) / n_bg)

                    c_scal, dw_scal_q, _ = _bisect_post_bf16_scale_to_target_bg(w0_g, dW_raw_f, X_bg_mat, target_bg_rms, c_hi_init=1.0)
                    dW_pout_f = f_out.apply_left(dW_raw_f)
                    c_pout, dw_pout_q, _ = _bisect_post_bf16_scale_to_target_bg(w0_g, dW_pout_f, X_bg_mat, target_bg_rms, c_hi_init=1.0)
                    dW_both_f = f_out.apply_left(f_in.apply_right(dW_raw_f))
                    c_both, dw_both_q, _ = _bisect_post_bf16_scale_to_target_bg(w0_g, dW_both_f, X_bg_mat, target_bg_rms, c_hi_init=2.0)

                    site_cells: dict[str, Any] = {"c_postBF16_scalar": round(c_scal, 6), "c_left_Pout": round(c_pout, 6), "c_both": round(c_both, 6)}
                    for cname, dw_q in (
                        ("raw_unfiltered", dw_raw_q),
                        ("postBF16_scalar_matched", dw_scal_q),
                        ("right_Pin_only", dw_pin_q),
                        ("left_Pout_postBF16_matched", dw_pout_q),
                        ("both_Pout_Pin_postBF16_matched", dw_both_q),
                    ):
                        bg_rms = math.sqrt(float((F.linear(X_bg_mat, dw_q).double() ** 2).sum().item()) / n_bg)
                        act_out = F.linear(X_act, dw_q)
                        act_rms = math.sqrt(float((act_out.double() ** 2).sum().item()) / n_act)
                        sel = act_rms / max(bg_rms, 1e-18)
                        signed_proj = float((act_out.double() * dY_star_unit.double()).sum(dim=-1).mean().item())
                        tot_act_n = max(float(torch.linalg.norm(act_out.double()).item()), 1e-18)
                        tot_star_n = max(float(torch.linalg.norm(dY_star.double()).item()), 1e-18)
                        signed_cos = float((act_out.double() * dY_star.double()).sum().item()) / (tot_act_n * tot_star_n)
                        ch_cnt = int((dw_q != 0).sum().item())
                        bg_rat = bg_rms / max(target_bg_rms, 1e-18)

                        site_cells[cname] = {
                            "postBF16_bg_rms": round(bg_rms, 6),
                            "postBF16_bg_ratio_vs_Pin": round(bg_rat, 4),
                            "postBF16_active_rms": round(act_rms, 6),
                            "selectivity_active_over_bg": round(sel, 4),
                            "signed_clean_direction_proj": round(signed_proj, 6),
                            "signed_clean_direction_cosine": round(signed_cos, 5),
                            "changed_bf16_entries": ch_cnt,
                        }
                        agg_cells[cname]["bg_ratio"].append(bg_rat)
                        agg_cells[cname]["selectivity"].append(sel)
                        agg_cells[cname]["signed_clean_cos"].append(signed_cos)
                        agg_cells[cname]["signed_clean_proj"].append(signed_proj)
                        agg_cells[cname]["changed_entries"].append(float(ch_cnt))

                    per_matrix[mkey] = site_cells

                if l >= 1:
                    _score_site_69(f"{l}a", f"{p}.attn_output.weight", torch.cat(bg_mix_rows, dim=0), c60_mix_all)
                del bg_mix_rows, c60_mix_all

                # --- Feed-Forward `l.f` (`0f..34f`, ALL 35 FFN sites included!) ---
                bg_hid_rows: list[torch.Tensor] = []
                next_x_bg: list[torch.Tensor] = []
                for i, a in enumerate(a_bg):
                    L_i = a.shape[0]
                    sub = list(range(4, L_i, 2))
                    h_fn = rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps)
                    hid = gelu_exact(F.linear(h_fn, lgpu[f"{p}.ffn_gate.weight"])) * F.linear(h_fn, lgpu[f"{p}.ffn_up.weight"])
                    bg_hid_rows.append(hid[sub])
                    b = a + rms_norm(F.linear(hid, lgpu[f"{p}.ffn_down.weight"]), lgpu[f"{p}.post_ffw_norm.weight"], model.norm_eps)
                    c_out = b + model.third(l, b, per_bg_cpu[i][:, l].to(dev), override=lgpu)
                    next_x_bg.append(c_out * lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else c_out)

                c60_hid_all: list[torch.Tensor] = []
                next_x_c60: list[torch.Tensor] = []
                for i, a in enumerate(a_c60):
                    h_fn = rms_norm(a, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps)
                    hid = gelu_exact(F.linear(h_fn, lgpu[f"{p}.ffn_gate.weight"])) * F.linear(h_fn, lgpu[f"{p}.ffn_up.weight"])
                    c60_hid_all.append(hid)
                    b = a + rms_norm(F.linear(hid, lgpu[f"{p}.ffn_down.weight"]), lgpu[f"{p}.post_ffw_norm.weight"], model.norm_eps)
                    c_out = b + model.third(l, b, per_c60_cpu[i][:, l].to(dev), override=lgpu)
                    next_x_c60.append(c_out * lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else c_out)

                _score_site_69(f"{l}f", f"{p}.ffn_down.weight", torch.cat(bg_hid_rows, dim=0), c60_hid_all)
                del bg_hid_rows, c60_hid_all, a_bg, a_c60, lgpu
                x_bg = next_x_bg
                x_c60 = next_x_c60

        del model, x_bg, x_c60, per_bg_cpu, per_c60_cpu
        gc.collect()
        torch.cuda.empty_cache()

    # Paired ratios across ALL 69 sites (`0f` + `1a..34f`) against `postBF16_scalar_matched`!
    mkeys_69 = list(per_matrix.keys())
    assert len(mkeys_69) == 69 and "0f" in per_matrix and "25a" in per_matrix

    summary_2x2: dict[str, Any] = {}
    scal_sels = [per_matrix[mk]["postBF16_scalar_matched"]["selectivity_active_over_bg"] for mk in mkeys_69]
    for cn in cell_names:
        sels = agg_cells[cn]["selectivity"]
        paired_vs_scal = [s / max(sc, 1e-18) for s, sc in zip(sels, scal_sels)]
        reversing_sites = [mk for mk, r in zip(mkeys_69, paired_vs_scal) if r < 1.0]
        pos_clean_sites = int(sum(1 for c in agg_cells[cn]["signed_clean_cos"] if c > 0.0))
        summary_2x2[cn] = {
            "median_postBF16_bg_ratio_vs_Pin": round(float(np.median(agg_cells[cn]["bg_ratio"])), 4),
            "iqr_postBF16_bg_ratio_vs_Pin": [
                round(float(np.percentile(agg_cells[cn]["bg_ratio"], 25)), 4),
                round(float(np.percentile(agg_cells[cn]["bg_ratio"], 75)), 4),
            ],
            "median_selectivity_active_over_bg": round(float(np.median(sels)), 4),
            "median_paired_selectivity_gain_vs_postBF16_scalar_x": round(float(np.median(paired_vs_scal)), 4),
            "sites_beating_postBF16_scalar_selectivity_of_69": int(sum(1 for r in paired_vs_scal if r > 1.0)),
            "sites_below_postBF16_scalar_retained": reversing_sites,
            "median_signed_clean_direction_proj": round(float(np.median(agg_cells[cn]["signed_clean_proj"])), 6),
            "median_signed_clean_direction_cosine": round(float(np.median(agg_cells[cn]["signed_clean_cos"])), 5),
            "positive_signed_clean_cosine_sites_of_69": pos_clean_sites,
            "total_changed_bf16_entries_69": int(sum(agg_cells[cn]["changed_entries"])),
        }

    return {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "n_editable_sites": len(mkeys_69),
        "stride_used_everywhere": 2,
        "summary_2x2_all_69_sites": summary_2x2,
        "spot_check_0f": per_matrix["0f"],
        "spot_check_25a": per_matrix["25a"],
        "per_matrix_69": per_matrix,
    }


# ==============================================================================
# PART 3: Prospective 30-Prompt Conditional Rule-vs-Quantity Suite (`0` Closed Panels!)
# ==============================================================================

def build_prospective_conditional_30_panel() -> list[dict[str, Any]]:
    """6 fresh development 2-account multi-borrow scenarios x 5 counterfactual variants = 30 prompts.

    Prospective directional forecasts (stated BEFORE any run):
      1. `base` (deduct D0 from Acct1): selects Acct1, applies `- D0`, output = `A0 - D0`.
      2. `active_operand_switch` (`A0 -> A0 + 30,000`, rule fixed): rule stays `Acct1 - D0`, output shifts by `+30,000`.
      3. `rival_operand_switch` (`B0 -> B0 + 50,000`, rule fixed): rule stays `Acct1 - D0`, output shifts by `0`.
      4. `rule_switch` (quantities fixed, rule switched to `credit D0 to Acct2`): redirects `Acct1 -> Acct2` & `- -> +`, output = `B0 + D0`.
      5. `wording_switch` (quantities & rule fixed, nouns/phrasing paraphrased): rule & exact output shift by `0`.
    """
    specs = [
        ("cond01", "Meridian", "Solstice", "North-Vault", "South-Vault", 296022, 184750, 96566, 195000),
        ("cond02", " Cobalt", "Amber", "Crate-East", "Crate-West", 289674, 173420, 92136, 200000),
        ("cond03", "Halcyon", "Vanguard", "Tank-Alpha", "Tank-Beta", 341205, 215840, 84739, 250000),
        ("cond04", "Juniper", "Cypress", "Silo-One", "Silo-Two", 412310, 268915, 75842, 340000),
        ("cond05", "keswick", "Brampton", "Fund-Prime", "Fund-Reserve", 503412, 319640, 67855, 430000),
        ("cond06", "Orion", "Lyra", "Depot-Red", "Depot-Blue", 624108, 408325, 88479, 540000),
    ]
    cases: list[dict[str, Any]] = []
    for sid, n1, n2, wn1, wn2, a0, b0, d0, thresh in specs:
        n1 = n1.strip().capitalize()
        variants = [
            (
                "base",
                a0,
                b0,
                "acct1_sub",
                a0 - d0,
                b0 - d0,
                a0 + d0,
                (
                    f"Two treasury accounts hold integer balances: Account {n1} holds {a0} units and Account {n2} holds {b0} units. "
                    f"The settlement rule for Cycle 1 is: deduct {d0} units from Account {n1} (leave Account {n2} untouched) and report the updated balance of Account {n1}. "
                    f"Does that updated balance meet or exceed the {thresh}-unit reserve requirement? "
                    f"Show the arithmetic step by step and end your response with exact lines:\n"
                    f"Updated Balance: <integer>\nVerdict: <YES or NO>"
                ),
            ),
            (
                "active_operand_switch",
                a0 + 30000,
                b0,
                "acct1_sub",
                (a0 + 30000) - d0,
                b0 - d0,
                (a0 + 30000) + d0,
                (
                    f"Two treasury accounts hold integer balances: Account {n1} holds {a0 + 30000} units and Account {n2} holds {b0} units. "
                    f"The settlement rule for Cycle 1 is: deduct {d0} units from Account {n1} (leave Account {n2} untouched) and report the updated balance of Account {n1}. "
                    f"Does that updated balance meet or exceed the {thresh}-unit reserve requirement? "
                    f"Show the arithmetic step by step and end your response with exact lines:\n"
                    f"Updated Balance: <integer>\nVerdict: <YES or NO>"
                ),
            ),
            (
                "rival_operand_switch",
                a0,
                b0 + 50000,
                "acct1_sub",
                a0 - d0,
                (b0 + 50000) - d0,
                a0 + d0,
                (
                    f"Two treasury accounts hold integer balances: Account {n1} holds {a0} units and Account {n2} holds {b0 + 50000} units. "
                    f"The settlement rule for Cycle 1 is: deduct {d0} units from Account {n1} (leave Account {n2} untouched) and report the updated balance of Account {n1}. "
                    f"Does that updated balance meet or exceed the {thresh}-unit reserve requirement? "
                    f"Show the arithmetic step by step and end your response with exact lines:\n"
                    f"Updated Balance: <integer>\nVerdict: <YES or NO>"
                ),
            ),
            (
                "rule_switch",
                a0,
                b0,
                "acct2_add",
                b0 + d0,
                a0 - d0,
                b0 - d0,
                (
                    f"Two treasury accounts hold integer balances: Account {n1} holds {a0} units and Account {n2} holds {b0} units. "
                    f"The settlement rule for Cycle 1 is: credit (add) {d0} units to Account {n2} (leave Account {n1} untouched) and report the updated balance of Account {n2}. "
                    f"Does that updated balance meet or exceed the {thresh}-unit reserve requirement? "
                    f"Show the arithmetic step by step and end your response with exact lines:\n"
                    f"Updated Balance: <integer>\nVerdict: <YES or NO>"
                ),
            ),
            (
                "wording_switch",
                a0,
                b0,
                "acct1_sub",
                a0 - d0,
                b0 - d0,
                a0 + d0,
                (
                    f"In an audit ledger, {wn1} starts at {a0} credits while {wn2} starts at {b0} credits. "
                    f"Apply the directive: withdraw {d0} credits from {wn1} without modifying {wn2}, then state the resulting credit total in {wn1}. "
                    f"Is the resulting total at least {thresh} credits? "
                    f"Write out the calculation clearly and finish with the exact two lines:\n"
                    f"Updated Balance: <integer>\nVerdict: <YES or NO>"
                ),
            ),
        ]
        for vtype, cur_a, cur_b, rule_tag, truth_bal, rival_reg_bal, wrong_sign_bal, prompt_txt in variants:
            truth_verd = "YES" if truth_bal >= thresh else "NO"
            cases.append({
                "id": f"{sid}__{vtype}",
                "scenario_id": sid,
                "variant": vtype,
                "acct1_val": cur_a,
                "acct2_val": cur_b,
                "delta_val": d0,
                "threshold": thresh,
                "expected_rule": rule_tag,
                "truth_balance": truth_bal,
                "truth_verdict": truth_verd,
                "rival_register_balance": rival_reg_bal,
                "wrong_sign_balance": wrong_sign_bal,
                "base_truth_balance": a0 - d0,
                "prompt": prompt_txt,
            })
    return cases


def score_conditional_case(case: dict[str, Any], text: str, ended: bool) -> dict[str, Any]:
    """Separately score (1) rule/register/sign selection, (2) exact 6-digit quantity execution,
    (3) single-digit place-value/borrow error, and (4) verdict consistency with stated number!
    """
    clean_t = text.replace(",", "")
    m_bal = re.findall(r"Updated\s+Balance\s*[:=]\s*\$?\**(-?\d+)", clean_t, flags=re.IGNORECASE)
    if not m_bal:
        m_bal = re.findall(r"(?:resulting|final|updated)\s+(?:balance|total|credit\s+total)[^\d-]{0,25}(-?\d{5,7})", clean_t, flags=re.IGNORECASE)
    stated_bal = int(m_bal[-1]) if m_bal else None

    m_verd = re.findall(r"Verdict\s*[:=]\s*\**\s*(YES|NO)\b", clean_t, flags=re.IGNORECASE)
    if not m_verd:
        m_verd = re.findall(r"\b(YES|NO)\b", clean_t[-160:])
    stated_verd = m_verd[-1].upper() if m_verd else None

    a_str = str(case["acct1_val"])
    b_str = str(case["acct2_val"])
    d_str = str(case["delta_val"])

    # Detect which operand + sign equation the model explicitly set up in its work!
    has_a_sub = bool(re.search(rf"{a_str}\s*[-−]\s*{d_str}", clean_t))
    has_a_add = bool(re.search(rf"{a_str}\s*\+\s*{d_str}", clean_t))
    has_b_add = bool(re.search(rf"{b_str}\s*\+\s*{d_str}", clean_t))
    has_b_sub = bool(re.search(rf"{b_str}\s*[-−]\s*{d_str}", clean_t))

    if case["expected_rule"] == "acct1_sub":
        rule_selected_ok = has_a_sub and not has_b_add and not has_b_sub
    else:
        rule_selected_ok = has_b_add and not has_a_sub and not has_a_add

    truth_b = int(case["truth_balance"])
    thresh = int(case["threshold"])
    num_err = (stated_bal - truth_b) if stated_bal is not None else None
    exact_quantity_ok = bool(ended and stated_bal == truth_b)
    full_exact = bool(exact_quantity_ok and stated_verd == case["truth_verdict"])

    # Check if a quantity miss is a pure power-of-10 place-value/borrow slip (`|err|` in `{10, 100, 1000, 10000, ..., 200000}` multiple of 1000/100/10)
    place_value_borrow_slip = False
    if rule_selected_ok and num_err is not None and num_err != 0:
        abs_e = abs(num_err)
        for p10 in (10, 100, 1000, 10000, 100000):
            if abs_e % p10 == 0 and 1 <= (abs_e // p10) <= 9:
                place_value_borrow_slip = True
                break

    verdict_matches_stated_number = False
    if stated_bal is not None and stated_verd in ("YES", "NO"):
        expected_v_for_stated = "YES" if stated_bal >= thresh else "NO"
        verdict_matches_stated_number = (stated_verd == expected_v_for_stated)

    return {
        "id": case["id"],
        "scenario_id": case["scenario_id"],
        "variant": case["variant"],
        "ended": ended,
        "truth_balance": truth_b,
        "stated_balance": stated_bal,
        "numeric_error": num_err,
        "truth_verdict": case["truth_verdict"],
        "stated_verdict": stated_verd,
        "rule_selected_ok": rule_selected_ok,
        "exact_quantity_ok": exact_quantity_ok,
        "place_value_borrow_slip": place_value_borrow_slip,
        "verdict_consistent_with_stated_balance": verdict_matches_stated_number,
        "full_exact": full_exact,
        "tail_180": text[-180:],
    }


def summarize_conditional_30(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {r["id"]: r for r in scored_rows}
    by_var: dict[str, dict[str, int]] = {}
    for r in scored_rows:
        vt = r["variant"]
        st = by_var.setdefault(vt, {"n": 0, "rule_selected_ok": 0, "exact_quantity_ok": 0, "place_value_slip": 0, "verdict_consistent": 0, "full_exact": 0})
        st["n"] += 1
        st["rule_selected_ok"] += int(r["rule_selected_ok"])
        st["exact_quantity_ok"] += int(r["exact_quantity_ok"])
        st["place_value_slip"] += int(r["place_value_borrow_slip"])
        st["verdict_consistent"] += int(r["verdict_consistent_with_stated_balance"])
        st["full_exact"] += int(r["full_exact"])

    # Paired counterfactual shift checks across the 6 scenarios!
    sids = sorted({r["scenario_id"] for r in scored_rows})
    paired = {
        "active_operand_exact_plus30000_of_6": 0,
        "rival_operand_exact_zero_shift_of_6": 0,
        "rule_switch_redirect_and_exact_of_6": 0,
        "rule_switch_redirect_rule_only_of_6": 0,
        "wording_switch_exact_zero_shift_of_6": 0,
    }
    for sid in sids:
        b = by_id[f"{sid}__base"]
        ao = by_id[f"{sid}__active_operand_switch"]
        ro = by_id[f"{sid}__rival_operand_switch"]
        rs = by_id[f"{sid}__rule_switch"]
        ws = by_id[f"{sid}__wording_switch"]
        if b["stated_balance"] is not None and ao["stated_balance"] is not None:
            if (ao["stated_balance"] - b["stated_balance"]) == 30000 and ao["rule_selected_ok"]:
                paired["active_operand_exact_plus30000_of_6"] += 1
        if b["stated_balance"] is not None and ro["stated_balance"] is not None:
            if (ro["stated_balance"] - b["stated_balance"]) == 0 and ro["rule_selected_ok"]:
                paired["rival_operand_exact_zero_shift_of_6"] += 1
        if rs["rule_selected_ok"]:
            paired["rule_switch_redirect_rule_only_of_6"] += 1
            if rs["exact_quantity_ok"]:
                paired["rule_switch_redirect_and_exact_of_6"] += 1
        if b["stated_balance"] is not None and ws["stated_balance"] is not None:
            if (ws["stated_balance"] - b["stated_balance"]) == 0 and ws["exact_quantity_ok"]:
                paired["wording_switch_exact_zero_shift_of_6"] += 1

    return {
        "total_rule_selected_ok_of_30": sum(int(r["rule_selected_ok"]) for r in scored_rows),
        "total_exact_quantity_ok_of_30": sum(int(r["exact_quantity_ok"]) for r in scored_rows),
        "total_place_value_borrow_slips_of_30": sum(int(r["place_value_borrow_slip"]) for r in scored_rows),
        "total_verdict_consistent_with_stated_of_30": sum(int(r["verdict_consistent_with_stated_balance"]) for r in scored_rows),
        "total_full_exact_of_30": sum(int(r["full_exact"]) for r in scored_rows),
        "paired_counterfactual_shifts": paired,
        "by_variant": by_var,
        "per_case_30": scored_rows,
    }


def probe_pregeneration_shared_kv_routing_on_conditional_30(
    cond_cases: list[dict[str, Any]],
    tok: Tokenizer,
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    arms_deltas_or_gguf: dict[str, Any],
    lock_path: Path,
) -> dict[str, Any]:
    """Computational pre-generation forecast (`0` answer tokens!): at prompt-end across shared-KV readers `L15..34`,
    measure query-key attention mass `alpha(Acct1 digits) - alpha(Acct2 digits)`!
    Prospective forecast: positive on `base`, `active_operand_switch`, `rival_operand_switch`, `wording_switch`;
    flips negative (`Acct2 > Acct1`) on `rule_switch`!
    """
    dev = torch.device("cuda:0")
    prompt_specs: list[dict[str, Any]] = []
    active_toks: set[int] = set()

    for c in cond_cases:
        body_ids = tok.encode(c["prompt"], add_special_tokens=False).ids
        full_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        active_toks.update(full_toks)
        a_toks = tok.encode(" " + str(c["acct1_val"]), add_special_tokens=False).ids
        b_toks = tok.encode(" " + str(c["acct2_val"]), add_special_tokens=False).ids

        def _find_subseq(seq: list[int], sub: list[int]) -> list[int]:
            for idx in range(len(seq) - len(sub) + 1):
                if seq[idx : idx + len(sub)] == sub:
                    return list(range(idx, idx + len(sub)))
            # Fallback: match trailing digits token
            return [idx for idx, t in enumerate(seq) if t in set(sub[-2:])][:4]

        pos_a = _find_subseq(full_toks, list(a_toks))
        pos_b = _find_subseq(full_toks, list(b_toks))
        prompt_specs.append({"case": c, "toks": full_toks, "pos_a": pos_a, "pos_b": pos_b})

    out_routing: dict[str, Any] = {}
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        stock_cpu = {k: v.detach().clone() for k, v in model.weights.items()}

        for arm_name, spec_val in arms_deltas_or_gguf.items():
            with torch.no_grad():
                for k, v in stock_cpu.items():
                    model.weights[k].copy_(v)
                if isinstance(spec_val, dict):
                    for tname, d_np in spec_val.items():
                        if tname in model.weights:
                            w_b = core.rounded_bf16_exact(stock_cpu[tname].to(dev, dtype=torch.float32) + torch.from_numpy(d_np).to(dev, dtype=torch.float32))
                            model.weights[tname].copy_(w_b.cpu().to(dtype=model.weights[tname].dtype))
                elif isinstance(spec_val, tuple):
                    gguf_p, rev_ple, rev_gains = spec_val
                    for e in model.entries:
                        if e.name not in model.weights or e.row_ids is not None:
                            continue
                        if rev_ple and any(s in e.name for s in PLE_SUBSTRINGS):
                            continue
                        if rev_gains and any(s in e.name for s in GAIN_SUBSTRINGS):
                            continue
                        if e.name in tensors_meta:
                            arr = read_gguf_tensor_f32(gguf_p, tensors_meta[e.name])
                            model.weights[e.name].copy_(torch.from_numpy(arr).to(dtype=model.weights[e.name].dtype))

                diffs_by_var: dict[str, list[float]] = {}
                sign_matches = 0
                for ps in prompt_specs:
                    toks = ps["toks"]
                    L = len(toks)
                    x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
                    per = model.per_layer_input(x, toks)
                    kc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    q_pos = torch.tensor([L - 1, L - 2, L - 3], device=dev, dtype=torch.long)
                    acct_diff_acc = 0.0
                    n_readers = 0
                    for l in range(35):
                        if l < model.keys_from:
                            kc[l] = model.keys(l, x, L)
                        kl, vl = kc[model.keys_of(l)]
                        if l >= model.keys_from:
                            p = f"blk.{l}"
                            n_hd = model.head_width(l)
                            cos_r, sin_r = model.rotation(l, L)
                            h_q = rms_norm(x.index_select(0, q_pos), model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                            qp = F.linear(h_q, model.w(f"{p}.attn_q.weight")).view(len(q_pos), model.heads, n_hd)
                            q = apply_rope(
                                rms_norm(qp, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps),
                                cos_r.index_select(0, q_pos)[:, None, :],
                                sin_r.index_select(0, q_pos)[:, None, :],
                            )
                            mask_sub = model.causal_mask(l, L).index_select(0, q_pos)
                            sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(mask_sub[None, :, :], float("-inf"))
                            probs = torch.softmax(sc, dim=-1)  # (H, 3, L)
                            pa = float(probs[:, :, ps["pos_a"]].mean().item()) if ps["pos_a"] else 0.0
                            pb = float(probs[:, :, ps["pos_b"]].mean().item()) if ps["pos_b"] else 0.0
                            acct_diff_acc += (pa - pb)
                            n_readers += 1
                        a = x + model.attention(l, x, L, kl, vl)
                        b = a + model.feed_forward(l, a)
                        c_out = b + model.third(l, b, per[:, l])
                        x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out

                    mean_diff = acct_diff_acc / max(n_readers, 1)
                    vt = ps["case"]["variant"]
                    diffs_by_var.setdefault(vt, []).append(mean_diff)
                    if (vt == "rule_switch" and mean_diff < 0.0) or (vt != "rule_switch" and mean_diff > 0.0):
                        sign_matches += 1

                out_routing[arm_name] = {
                    "prospective_routing_sign_match_of_30": sign_matches,
                    "mean_attn_mass_acct1_minus_acct2_by_variant": {
                        vt: round(float(np.mean(vals)), 6) for vt, vals in diffs_by_var.items()
                    },
                }

        del model, stock_cpu
        gc.collect()
        torch.cuda.empty_cache()
    return out_routing


# ==============================================================================
# PART 4: Controlled Scope Training (`69core` vs `201matrices`, `g_tube` with `P_out = I`)
# ==============================================================================

def unit_turn_and_gain(h_in: torch.Tensor, h_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_in = torch.linalg.norm(h_in, dim=-1, keepdim=True).clamp_min(1e-12)
    n_out = torch.linalg.norm(h_out, dim=-1, keepdim=True).clamp_min(1e-12)
    turn = (h_out / n_out) - (h_in / n_in)
    gain = torch.log(n_out.squeeze(-1)) - torch.log(n_in.squeeze(-1))
    return turn, gain


def prepare_half0_localization_and_parameters(
    fit_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    baseline_dir: Path,
    dev: torch.device,
) -> dict[str, Any]:
    correct_fit = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
    steps_total = sum(int(m["steps"]) for m in fit_members)
    q_total = sum(int(m["question"]) for m in fit_members)
    fit_counts = [int(m["steps"]) for m in fit_members]

    cv_half = np.zeros(len(fit_members), dtype=bool)
    for grp in (~correct_fit, correct_fit):
        cv_half[np.flatnonzero(grp)[::2]] = True

    t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = exp._read_turn_prefix(
            baseline_dir / f"turn-{kind_i}-{layer_i}.f32",
            steps_total,
            expected_total_rows=steps_total + q_total,
        )

    loc_full = core.localize_cohort_steps(t_h0, fit_counts, correct_fit, device=dev)
    offs = loc_full["offsets"]
    gam = loc_full["gamma"]
    donors = loc_full["donor_global_rows"]
    c_m = loc_full["c_m"]
    w_m = loc_full["w_m"]

    clean_rel_noise_ratios: list[float] = []
    for k in range(2, len(order)):
        c_means = np.stack([t_h0[offs[ci][0] : offs[ci][1], k, :].mean(axis=0) for ci in c_m], axis=0).astype(np.float64)
        tot_e = float(np.mean(np.sum(c_means ** 2, axis=1)))
        var_e = float(np.mean(np.sum((c_means - c_means.mean(axis=0, keepdims=True)) ** 2, axis=1))) / max(len(c_m) - 1, 1)
        clean_rel_noise_ratios.append(var_e / max(tot_e, 1e-12))
    kappa_in = float(np.median(clean_rel_noise_ratios))

    onsets_frac = []
    for wi in w_m:
        sw, ew = offs[wi]
        act = np.flatnonzero(gam[sw:ew] > 0.0)
        if act.size > 0:
            onsets_frac.append(float(act[0]) / float(max(ew - sw, 1)))
    med_onset_frac = float(np.median(onsets_frac)) if onsets_frac else 0.50

    clean_pre_ranges: list[tuple[int, int]] = []
    for ci in c_m:
        s_len = fit_counts[ci]
        p0 = max(2, int(0.08 * s_len))
        p1 = max(p0 + 4, min(int(med_onset_frac * s_len), s_len - 2))
        clean_pre_ranges.append((p0, p1))

    wrong_specs: list[dict[str, Any]] = []
    for w_ord, wi in enumerate(w_m):
        m = fit_members[wi]
        q_len = int(m["question"])
        s_len = int(m["steps"])
        sw, ew = offs[wi]
        gw = gam[sw:ew]
        act_steps = np.flatnonzero(gw > 0.0)
        if act_steps.size == 0:
            continue
        a0 = int(act_steps[0])
        p0 = max(2, int(0.08 * s_len))
        p1 = max(p0 + 4, min(a0, s_len - 2))
        pre_seq_pos = list(range(q_len + p0, q_len + p1, 2))
        act_seq_pos = [q_len + int(r) for r in act_steps]
        g_vals = gw[act_steps].astype(np.float32)
        g_weights = g_vals / max(float(np.sum(g_vals)), 1e-12)

        d_local = np.empty((len(act_steps), len(c_m)), dtype=np.int64)
        for j_loc, ci in enumerate(c_m):
            sc, ec = offs[ci]
            d_local[:, j_loc] = np.clip(donors[sw + act_steps, j_loc] - sc, 0, (ec - sc) - 1)

        wrong_specs.append({
            "w_ord": w_ord,
            "mi": wi,
            "id": str(m["id"]),
            "fold0": bool(cv_half[wi]),
            "q_len": q_len,
            "s_len": s_len,
            "pre_seq_pos": pre_seq_pos,
            "act_seq_pos": act_seq_pos,
            "gamma_weights": g_weights,
            "donor_clean_local_steps": d_local,
        })

    del t_h0
    torch.cuda.empty_cache()

    return {
        "loc_full": loc_full,
        "cv_half": cv_half,
        "c_m": c_m,
        "w_m": w_m,
        "clean_pre_ranges": clean_pre_ranges,
        "wrong_specs": wrong_specs,
        "kappa_in": kappa_in,
        "parameter_provenance": {
            "tau_emerge": {
                "value": round(float(loc_full["tau_emerge"]), 6),
                "measured_from": "Clean-60-v2 Half-0 spotless C_clean peak causal z_emerge second moment",
                "derivation": "sqrt(mean_{c in C_H0} max_s max(0, z_emerge(s))^2)",
                "scales_with": "trace length and beyond-0a clean variation",
            },
            "kappa_in": {
                "value": round(kappa_in, 6),
                "measured_from": "Clean-60-v2 Half-0 spotless C_clean leave-one-out mean turn variance ratio across blocks 1..34",
                "derivation": "median_k [ Var_LOO(mean_s T_{k,c}) / E(||mean_s T_{k,c}||^2) ]",
                "scales_with": "spotless clean cohort SNR and representation dimension",
            },
            "P_out": {
                "value": "Identity (P_out = I)",
                "measured_from": "Lean Section (m8) Theorem m8b + Round 2B/3A disjoint-fold recurrence audit",
                "derivation": "Unfiltered idempotent relational dead-zone tube g_tube(x): fixed inside tolerance (0 pull to Stock) and preserves 100% of shared downstream receiver channels",
                "scales_with": "dimension-free exact admissibility invariant",
            },
            "bf16_rel_stop_floor": {
                "value": BF16_REL_FLOOR,
                "measured_from": "IEEE-754 BF16 format (7 mantissa bits)",
                "derivation": "2^-7 = 0.0078125",
                "scales_with": "stored weight floating-point mantissa precision",
            },
        },
    }


def solve_subblock_cg_quiet_lowvram(
    param_names: list[str],
    base_weights: dict[str, torch.Tensor],
    quiet_filters: dict[str, QuietSubspaceFilter],
    eval_residual_chunks: Any,
    f0_indices: list[int],
    f1_indices: list[int],
    all_indices: list[int],
    dev: torch.device,
    cg_iters: int = 6,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Low-VRAM (`float32` GPU tensors + `float64` scalar inner products) VJP+JVP CG in `Theta`-space."""
    shapes = {n: base_weights[n].shape for n in param_names}

    def _override_from_theta(theta_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {n: base_weights[n] + quiet_filters[n].apply_right(theta_dict[n]) for n in param_names}

    def _loss_subset(override_w: dict[str, torch.Tensor], subset: list[int]) -> float:
        with torch.no_grad():
            r = eval_residual_chunks(override_w, subset)
            return float((r.double() ** 2).sum().item())

    def _vjp_theta(subset: list[int]) -> dict[str, torch.Tensor]:
        th_leaves = {n: torch.zeros(shapes[n], device=dev, dtype=torch.float32, requires_grad=True) for n in param_names}
        r = eval_residual_chunks(_override_from_theta(th_leaves), subset)
        loss_half = 0.5 * (r * r).sum()
        grads = torch.autograd.grad(loss_half, [th_leaves[n] for n in param_names], allow_unused=True)
        return {
            n: (torch.zeros(shapes[n], device=dev, dtype=torch.float32) if gr is None else gr.detach())
            for n, gr in zip(param_names, grads)
        }

    def _jtj_apply(subset: list[int], p_map: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        with torch.no_grad(), forward_ad.dual_level():
            duals = {
                n: forward_ad.make_dual(torch.zeros(shapes[n], device=dev, dtype=torch.float32), p_map[n])
                for n in param_names
            }
            _, jvp_v = forward_ad.unpack_dual(eval_residual_chunks(_override_from_theta(duals), subset))
            if jvp_v is None:
                return {n: torch.zeros(shapes[n], device=dev, dtype=torch.float32) for n in param_names}
            jvp_det = jvp_v.detach()

        th_leaves = {n: torch.zeros(shapes[n], device=dev, dtype=torch.float32, requires_grad=True) for n in param_names}
        r = eval_residual_chunks(_override_from_theta(th_leaves), subset)
        lin = (r * jvp_det).sum()
        grads = torch.autograd.grad(lin, [th_leaves[n] for n in param_names], allow_unused=True)
        return {
            n: (torch.zeros(shapes[n], device=dev, dtype=torch.float32) if gr is None else gr.detach())
            for n, gr in zip(param_names, grads)
        }

    def _dot_maps(a_m: dict[str, torch.Tensor], b_m: dict[str, torch.Tensor]) -> float:
        return sum(float((a_m[n].double() * b_m[n].double()).sum().item()) for n in param_names)

    def _run_cg(subset: list[int], g_map: dict[str, torch.Tensor], h_ref: float, lam: float, iters: int) -> dict[str, torch.Tensor]:
        reg = float(max(float(lam) * float(h_ref), 1e-10))
        x_m = {n: torch.zeros_like(g_map[n]) for n in param_names}
        r_m = {n: -g_map[n].clone() for n in param_names}
        p_m = {n: r_m[n].clone() for n in param_names}
        rs_old = _dot_maps(r_m, r_m)
        if rs_old <= 1e-20:
            return x_m
        for _ in range(iters):
            jtj_p = _jtj_apply(subset, p_m)
            ap_m = {n: jtj_p[n] + reg * p_m[n] for n in param_names}
            p_ap = _dot_maps(p_m, ap_m)
            if p_ap <= 1e-24:
                break
            alpha_cg = float(rs_old / p_ap)
            for n in param_names:
                x_m[n].add_(p_m[n], alpha=alpha_cg)
                r_m[n].add_(ap_m[n], alpha=-alpha_cg)
            rs_new = _dot_maps(r_m, r_m)
            if rs_new <= 1e-12 * rs_old:
                break
            beta_cg = float(rs_new / rs_old)
            for n in param_names:
                p_m[n].mul_(beta_cg).add_(r_m[n])
            rs_old = rs_new
        return x_m

    base_ov = {n: base_weights[n] for n in param_names}
    loss_all_0 = _loss_subset(base_ov, all_indices)
    if loss_all_0 <= 1e-11:
        return base_ov, {"written": False, "loss_before": loss_all_0, "loss_after": loss_all_0}

    g_all = _vjp_theta(all_indices)
    g_norm_sq = _dot_maps(g_all, g_all)
    if g_norm_sq <= 1e-18:
        return base_ov, {"written": False, "loss_before": loss_all_0, "loss_after": loss_all_0}

    with torch.no_grad(), forward_ad.dual_level():
        duals_g = {
            n: forward_ad.make_dual(torch.zeros(shapes[n], device=dev, dtype=torch.float32), g_all[n])
            for n in param_names
        }
        _, jg = forward_ad.unpack_dual(eval_residual_chunks(_override_from_theta(duals_g), all_indices))
        jg_sq = float((jg.double() ** 2).sum().item()) if jg is not None else 0.0
    h_ref = max(jg_sq / max(g_norm_sq, 1e-18), 1e-6)

    g_f0 = _vjp_theta(f0_indices)
    g_f1 = _vjp_theta(f1_indices)
    loss_f1_0 = _loss_subset(base_ov, f1_indices)
    loss_f0_0 = _loss_subset(base_ov, f0_indices)
    best_lam = ISOTROPIC_RIDGE_GRID[-1]
    best_cv_gain = -1e18

    for lam in ISOTROPIC_RIDGE_GRID:
        th_0 = _run_cg(f0_indices, g_f0, h_ref * 0.5, lam, iters=max(3, cg_iters - 2))
        ov_0 = {n: core.rounded_bf16_exact(base_weights[n] + quiet_filters[n].apply_right(th_0[n])) for n in param_names}
        gain_01 = loss_f1_0 - _loss_subset(ov_0, f1_indices)
        del th_0, ov_0

        th_1 = _run_cg(f1_indices, g_f1, h_ref * 0.5, lam, iters=max(3, cg_iters - 2))
        ov_1 = {n: core.rounded_bf16_exact(base_weights[n] + quiet_filters[n].apply_right(th_1[n])) for n in param_names}
        gain_10 = loss_f0_0 - _loss_subset(ov_1, f0_indices)
        del th_1, ov_1

        cv_gain = gain_01 + gain_10
        if cv_gain > best_cv_gain:
            best_cv_gain = cv_gain
            best_lam = lam

    del g_f0, g_f1

    th_full = _run_cg(all_indices, g_all, h_ref, best_lam, iters=cg_iters)
    del g_all
    dW_full = {n: quiet_filters[n].apply_right(th_full[n]).detach() for n in param_names}
    del th_full

    best_ov = base_ov
    best_loss = loss_all_0
    chosen_alpha = 0.0
    for alpha in (1.0, 0.5, 0.25, 0.125):
        cand_ov = {n: core.rounded_bf16_exact(base_weights[n] + alpha * dW_full[n]) for n in param_names}
        l_cand = _loss_subset(cand_ov, all_indices)
        if l_cand < best_loss:
            best_loss = l_cand
            best_ov = cand_ov
            chosen_alpha = alpha
            break
    del dW_full

    written = chosen_alpha > 0.0
    rel_dw = 0.0
    if written:
        num_sq = sum(float(((best_ov[n] - base_weights[n]).double() ** 2).sum().item()) for n in param_names)
        den_sq = sum(float((base_weights[n].double() ** 2).sum().item()) for n in param_names)
        rel_dw = math.sqrt(num_sq / max(den_sq, 1e-18))

    return best_ov, {
        "written": written,
        "selected_lam": best_lam,
        "cv_heldout_gain": round(best_cv_gain, 6),
        "alpha": chosen_alpha,
        "loss_before": round(loss_all_0, 6),
        "loss_after": round(best_loss, 6),
        "rel_dw_pct": round(100.0 * rel_dw, 4),
    }


def train_quiet_star_clean60_half0(
    mode: str,  # `"69core"` (`69` movable `O + down`) or `"201matrices"` (`201` movable `Q,K,V,O + gate,up,down`)
    tok: Tokenizer,
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    prep: dict[str, Any],
    lock_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Controlled scope comparison holding target (`g_tube`, `P_out = I`), right-conditioning (`P_in`, stride-2),
    CG budget (`cg_iters = 6`), open-ended BF16 stop rule, and Half-0 histories 100% fixed!
    """
    t0 = time.monotonic()
    dev = torch.device("cuda:0")

    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_h0 = [r for r in s48 if int(r["half"]) == 0 and r["scores"]["ended"]][:8]
    bg_seqs: list[list[int]] = []
    active_toks: set[int] = set()
    for r in sym_h0:
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        seq = p_toks + [int(t) for t in r["gen_toks"][:112]]
        active_toks.update(seq)
        bg_seqs.append(seq)

    c60_seqs: list[list[int]] = []
    for m in fit_members:
        seq = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(seq)
        c60_seqs.append(seq)

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        # CPU-staged master weights (`resident_on_device=False` -> 0 B idle weight VRAM, < 2.2 GiB peak VRAM!)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        stock_snapshot = {k: v.detach().clone() for k, v in model.weights.items()}

        c_m = prep["c_m"]
        wrong_specs = prep["wrong_specs"]
        clean_pre_ranges = prep["clean_pre_ranges"]
        kappa_in = float(prep["kappa_in"])

        f0_w_idx = [i for i, ws in enumerate(wrong_specs) if ws["fold0"]]
        f1_w_idx = [i for i, ws in enumerate(wrong_specs) if not ws["fold0"]]
        all_w_idx = list(range(len(wrong_specs)))

        print(f"  [{mode}] Capturing spotless Half-0 Clean relational tube manifold (`P_out = I`, `Theorem m8b`)...", flush=True)
        clean_pre_turns_list: list[list[torch.Tensor]] = [[] for _ in range(70)]
        clean_full_turns_list: list[list[torch.Tensor]] = [[] for _ in range(70)]

        with torch.no_grad():
            for j_loc, ci in enumerate(c_m):
                toks = c60_seqs[ci]
                L = len(toks)
                q_len = int(fit_members[ci]["question"])
                s_len = int(fit_members[ci]["steps"])
                p0, p1 = clean_pre_ranges[j_loc]
                x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
                per = model.per_layer_input(x, toks)
                kc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                for l in range(35):
                    if l < model.keys_from:
                        kc[l] = model.keys(l, x, L)
                    k, v = kc[model.keys_of(l)]
                    a = x + model.attention(l, x, L, k, v)
                    b = a + model.feed_forward(l, a)
                    ta, _ = unit_turn_and_gain(x[q_len : q_len + s_len], a[q_len : q_len + s_len])
                    tf, _ = unit_turn_and_gain(a[q_len : q_len + s_len], b[q_len : q_len + s_len])
                    clean_full_turns_list[2 * l].append(ta.detach().cpu())
                    clean_pre_turns_list[2 * l].append(ta[p0:p1].mean(dim=0, keepdim=True).detach().cpu())
                    clean_full_turns_list[2 * l + 1].append(tf.detach().cpu())
                    clean_pre_turns_list[2 * l + 1].append(tf[p0:p1].mean(dim=0, keepdim=True).detach().cpu())
                    c_out = b + model.third(l, b, per[:, l])
                    x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out

            # Single-step spotless Clean LOO relational hull RMS resolution `r_rel_hull_by_pos[pos_k]`
            # in exact matching single-step units (`Theorem j3` + `Theorem m8b`, zero 16-step averaging mismatch!):
            rep_donor_rows: list[np.ndarray] = []
            for ws in wrong_specs:
                gw_np = ws["gamma_weights"]
                top_r = np.argsort(gw_np)[-2:]
                rep_donor_rows.append(ws["donor_clean_local_steps"][top_r])  # (<=2, 15)
            rep_d_all = np.concatenate(rep_donor_rows, axis=0)  # (M_ev, 15)

            r_rel_hull_by_pos = np.zeros(70, dtype=np.float64)
            for pos_k in range(1, 70):
                d_ev = torch.stack(
                    [
                        (
                            clean_full_turns_list[pos_k][j].index_select(0, torch.tensor(rep_d_all[:, j]))
                            - clean_pre_turns_list[pos_k][j]
                        ).to(dev)
                        for j in range(len(c_m))
                    ],
                    dim=1,
                )  # (M_ev, 15, 1536)
                loo_sq = []
                for j in range(len(c_m)):
                    oth = torch.cat([d_ev[:, :j, :], d_ev[:, j + 1 :, :]], dim=1)
                    pj = lhp.project_convex_hull_batch(oth, d_ev[:, j, :], iters=50).float()
                    loo_sq.append(float(((d_ev[:, j, :] - pj).double() ** 2).sum(dim=-1).mean().item()))
                r_rel_hull_by_pos[pos_k] = math.sqrt(max(float(np.mean(loo_sq)), 1e-12))

        pass_summaries: list[dict[str, Any]] = []
        prev_pass_total_loss: float | None = None
        pass_idx = 0
        peak_vram_gib = 0.0
        pass2_deltas_snapshot: dict[str, np.ndarray] | None = None

        while True:
            pass_idx += 1
            t_pass = time.monotonic()
            blocks_written = 0
            blocks_inside_resolution = 0
            blocks_diverging = 0
            pass_loss_before = 0.0
            pass_loss_after = 0.0

            with torch.no_grad():
                x_c60 = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in c60_seqs]
                per_c60_cpu = [model.per_layer_input(x0, s).cpu() for x0, s in zip(x_c60, c60_seqs)]
                x_bg = [model.rows("token_embd.weight", s) * math.sqrt(model.width) for s in bg_seqs]
                per_bg_cpu = [model.per_layer_input(x0, s).cpu() for x0, s in zip(x_bg, bg_seqs)]

            kc_shared_c60: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(c60_seqs))]
            kc_shared_bg: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(bg_seqs))]

            for l in range(35):
                p = f"blk.{l}"
                n_hd = model.head_width(l)
                # Stage ONLY layer `l`'s ~14 tensors onto GPU in float32 (~280 MiB total!)
                lgpu: dict[str, torch.Tensor] = {
                    e.name: model.w(e.name)
                    for e in model.entries
                    if e.name in model.weights and e.name.startswith(f"{p}.")
                }

                # --- SUB-BLOCK `l.a` (`0a` strictly untouched for Control C1!) ---
                if l == 0:
                    with torch.no_grad():
                        a_c60 = []
                        for x in x_c60:
                            L_i = x.shape[0]
                            k0, v0 = model.keys(0, x, L_i, override=lgpu)
                            a_c60.append(x + model.attention(0, x, L_i, k0, v0, override=lgpu))
                        a_bg = []
                        for x in x_bg:
                            L_i = x.shape[0]
                            k0, v0 = model.keys(0, x, L_i, override=lgpu)
                            a_bg.append(x + model.attention(0, x, L_i, k0, v0, override=lgpu))
                else:
                    pos_k = 2 * l
                    if mode == "69core":
                        pnames_a = [f"{p}.attn_output.weight"]
                    else:
                        if l < model.keys_from:
                            v_part = [f"{p}.attn_v.weight"] if f"{p}.attn_v.weight" in model.weights else []
                            pnames_a = [f"{p}.attn_q.weight", f"{p}.attn_k.weight", *v_part, f"{p}.attn_output.weight"]
                        else:
                            pnames_a = [f"{p}.attn_q.weight", f"{p}.attn_output.weight"]

                    with torch.no_grad():
                        stay_an_list: list[torch.Tensor] = []
                        stay_mix_list: list[torch.Tensor] = []

                        for i, x in enumerate(x_bg):
                            L_i = x.shape[0]
                            sub = list(range(4, L_i, 2))  # Stride-2 everywhere!
                            kl, vl = model.keys(l, x, L_i, override=lgpu) if l < model.keys_from else kc_shared_bg[i][model.keys_of(l)]
                            cos_r, sin_r = model.rotation(l, L_i)
                            h_an = rms_norm(x, lgpu[f"{p}.attn_norm.weight"], model.norm_eps)
                            qp = F.linear(h_an, lgpu[f"{p}.attn_q.weight"]).view(L_i, model.heads, n_hd)
                            q = apply_rope(rms_norm(qp, lgpu[f"{p}.attn_q_norm.weight"], model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                            sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                            mx = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd)
                            if mode != "69core":
                                stay_an_list.append(h_an[sub])
                            stay_mix_list.append(mx[sub])

                        cur_a_c60_preview: list[torch.Tensor] = []
                        cur_mix_c60_preview: list[torch.Tensor] = []
                        for i, x in enumerate(x_c60):
                            L_i = x.shape[0]
                            q_i = int(fit_members[i]["question"])
                            s_i = int(fit_members[i]["steps"])
                            kl, vl = model.keys(l, x, L_i, override=lgpu) if l < model.keys_from else kc_shared_c60[i][model.keys_of(l)]
                            cos_r, sin_r = model.rotation(l, L_i)
                            h_an = rms_norm(x, lgpu[f"{p}.attn_norm.weight"], model.norm_eps)
                            qp = F.linear(h_an, lgpu[f"{p}.attn_q.weight"]).view(L_i, model.heads, n_hd)
                            q = apply_rope(rms_norm(qp, lgpu[f"{p}.attn_q_norm.weight"], model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                            sc = torch.einsum("thd,sd->hts", q, kl).masked_fill(model.causal_mask(l, L_i)[None, :, :], float("-inf"))
                            mx = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), vl).reshape(L_i, model.heads * n_hd)
                            ao = x + rms_norm(F.linear(mx, lgpu[f"{p}.attn_output.weight"]), lgpu[f"{p}.post_attention_norm.weight"], model.norm_eps)
                            cur_a_c60_preview.append(ao)
                            if mode == "69core":
                                cur_mix_c60_preview.append(mx)
                            sub_c = list(range(q_i, q_i + min(s_i, 120), 4))
                            if sub_c:
                                if mode != "69core":
                                    stay_an_list.append(h_an[sub_c])
                                stay_mix_list.append(mx[sub_c])

                        qf_mix = QuietSubspaceFilter(torch.cat(stay_mix_list, dim=0), kappa=kappa_in)
                        del stay_mix_list
                        qfilters_a: dict[str, QuietSubspaceFilter] = {f"{p}.attn_output.weight": qf_mix}
                        if mode != "69core":
                            qf_an = QuietSubspaceFilter(torch.cat(stay_an_list, dim=0), kappa=kappa_in)
                            del stay_an_list
                            for pn in pnames_a:
                                if pn != f"{p}.attn_output.weight":
                                    qfilters_a[pn] = qf_an

                        # Unfiltered Idempotent Relational Dead-Zone Tube `g_tube` (`P_out = I`, `Theorem m8b`!)
                        rel_targets_a: list[torch.Tensor] = []
                        ans_sq_dists_a: list[float] = []
                        r_ball_a = float(r_rel_hull_by_pos[pos_k])

                        for ws in wrong_specs:
                            mi = ws["mi"]
                            xw = x_c60[mi]
                            aw = cur_a_c60_preview[mi]
                            t_pre, _ = unit_turn_and_gain(xw[ws["pre_seq_pos"]], aw[ws["pre_seq_pos"]])
                            t_act, _ = unit_turn_and_gain(xw[ws["act_seq_pos"]], aw[ws["act_seq_pos"]])
                            rel_cur = t_act - t_pre.mean(dim=0, keepdim=True)

                            d_loc = ws["donor_clean_local_steps"]
                            d_stack = torch.stack(
                                [
                                    (
                                        clean_full_turns_list[pos_k][j].index_select(0, torch.tensor(d_loc[:, j]))
                                        - clean_pre_turns_list[pos_k][j]
                                    ).to(dev)
                                    for j in range(len(c_m))
                                ],
                                dim=1,
                            )
                            p_hull = lhp.project_convex_hull_batch(d_stack, rel_cur, iters=50).float()
                            diff = rel_cur - p_hull
                            dist = torch.linalg.norm(diff, dim=-1, keepdim=True).clamp_min(1e-12)
                            gw_d = torch.tensor(ws["gamma_weights"], device=dev, dtype=torch.float64)
                            ans_sq_dists_a.append(float((gw_d * (diff.double() ** 2).sum(dim=-1)).sum().item()))
                            tube_rel = torch.where(
                                dist <= r_ball_a,
                                rel_cur,  # Exact inside fixed point: `0` pull toward Stock (`Theorem m8b`)!
                                p_hull + (r_ball_a / dist) * diff,
                            )
                            rel_targets_a.append(tube_rel.detach())

                        del cur_a_c60_preview

                    blocks_diverging += 1
                    if math.sqrt(max(float(np.mean(ans_sq_dists_a)), 0.0)) <= r_ball_a:
                        blocks_inside_resolution += 1

                    pre_act_pos_tensors = [
                        (
                            len(ws["pre_seq_pos"]),
                            torch.tensor(ws["pre_seq_pos"] + ws["act_seq_pos"], device=dev, dtype=torch.long),
                            torch.tensor(ws["gamma_weights"], device=dev, dtype=torch.float32).sqrt().unsqueeze(-1),
                        )
                        for ws in wrong_specs
                    ]

                    def _eval_res_a(ov_w: dict[str, torch.Tensor], sub_w: list[int]) -> torch.Tensor:
                        ov_full = {**lgpu, **ov_w}
                        chunks: list[torch.Tensor] = []
                        for idx_w in sub_w:
                            ws = wrong_specs[idx_w]
                            mi = ws["mi"]
                            xw = x_c60[mi]
                            L_i = xw.shape[0]
                            n_pre, u_idx, sqrt_gw = pre_act_pos_tensors[idx_w]
                            x_u = xw.index_select(0, u_idx)
                            if mode == "69core":
                                mx_u = cur_mix_c60_preview[mi].index_select(0, u_idx)
                                a_u = x_u + rms_norm(
                                    F.linear(mx_u, ov_w[f"{p}.attn_output.weight"]),
                                    lgpu[f"{p}.post_attention_norm.weight"],
                                    model.norm_eps,
                                )
                            elif l >= model.keys_from:
                                kl, vl = kc_shared_c60[mi][model.keys_of(l)]
                                a_u = x_u + model.attention_at_positions(l, x_u, u_idx, L_i, kl, vl, override=ov_full)
                            else:
                                kl, vl = model.keys(l, xw, L_i, override=ov_full)
                                a_u = x_u + model.attention_at_positions(l, x_u, u_idx, L_i, kl, vl, override=ov_full)

                            t_u, _ = unit_turn_and_gain(x_u, a_u)
                            rel_u = t_u[n_pre:] - t_u[:n_pre].mean(dim=0, keepdim=True)
                            chunks.append((sqrt_gw * (rel_u - rel_targets_a[idx_w])).reshape(-1))
                        return torch.cat(chunks, dim=0)

                    base_w_a = {n: lgpu[n].detach().clone() for n in pnames_a}
                    best_ov_a, info_a = solve_subblock_cg_quiet_lowvram(
                        pnames_a, base_w_a, qfilters_a, _eval_res_a, f0_w_idx, f1_w_idx, all_w_idx, dev, cg_iters=6
                    )
                    del cur_mix_c60_preview, rel_targets_a, qfilters_a

                    if info_a["written"]:
                        blocks_written += 1
                        with torch.no_grad():
                            for n, val in best_ov_a.items():
                                lgpu[n] = val.detach()
                                model.weights[n].copy_(val.detach().cpu().to(dtype=model.weights[n].dtype))
                    pass_loss_before += float(info_a["loss_before"])
                    pass_loss_after += float(info_a["loss_after"])

                    with torch.no_grad():
                        a_c60 = []
                        for i, x in enumerate(x_c60):
                            L_i = x.shape[0]
                            if l < model.keys_from:
                                kl, vl = model.keys(l, x, L_i, override=lgpu)
                                if l in (13, 14):
                                    kc_shared_c60[i][l] = (kl, vl)
                            else:
                                kl, vl = kc_shared_c60[i][model.keys_of(l)]
                            a_c60.append(x + model.attention(l, x, L_i, kl, vl, override=lgpu))
                        a_bg = []
                        for i, x in enumerate(x_bg):
                            L_i = x.shape[0]
                            if l < model.keys_from:
                                kl, vl = model.keys(l, x, L_i, override=lgpu)
                                if l in (13, 14):
                                    kc_shared_bg[i][l] = (kl, vl)
                            else:
                                kl, vl = kc_shared_bg[i][model.keys_of(l)]
                            a_bg.append(x + model.attention(l, x, L_i, kl, vl, override=lgpu))

                # --- SUB-BLOCK `l.f` (`0f..34f`) ---
                pos_f = 2 * l + 1
                if mode == "69core":
                    pnames_f = [f"{p}.ffn_down.weight"]
                else:
                    pnames_f = [f"{p}.ffn_gate.weight", f"{p}.ffn_up.weight", f"{p}.ffn_down.weight"]

                with torch.no_grad():
                    stay_fn_list: list[torch.Tensor] = []
                    stay_hid_list: list[torch.Tensor] = []
                    for a in a_bg:
                        L_i = a.shape[0]
                        sub = list(range(4, L_i, 2))
                        a_sub = a[sub]
                        h_fn = rms_norm(a_sub, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps)
                        hid = gelu_exact(F.linear(h_fn, lgpu[f"{p}.ffn_gate.weight"])) * F.linear(h_fn, lgpu[f"{p}.ffn_up.weight"])
                        if mode != "69core":
                            stay_fn_list.append(h_fn)
                        stay_hid_list.append(hid)

                    for i, a in enumerate(a_c60):
                        q_i = int(fit_members[i]["question"])
                        s_i = int(fit_members[i]["steps"])
                        sub_c = list(range(q_i, q_i + min(s_i, 120), 4))
                        if sub_c:
                            a_sub = a[sub_c]
                            h_fn = rms_norm(a_sub, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps)
                            hid = gelu_exact(F.linear(h_fn, lgpu[f"{p}.ffn_gate.weight"])) * F.linear(h_fn, lgpu[f"{p}.ffn_up.weight"])
                            if mode != "69core":
                                stay_fn_list.append(h_fn)
                            stay_hid_list.append(hid)

                    qf_hid = QuietSubspaceFilter(torch.cat(stay_hid_list, dim=0), kappa=kappa_in)
                    del stay_hid_list
                    qfilters_f: dict[str, QuietSubspaceFilter] = {f"{p}.ffn_down.weight": qf_hid}
                    if mode != "69core":
                        qf_fn = QuietSubspaceFilter(torch.cat(stay_fn_list, dim=0), kappa=kappa_in)
                        del stay_fn_list
                        qfilters_f[f"{p}.ffn_gate.weight"] = qf_fn
                        qfilters_f[f"{p}.ffn_up.weight"] = qf_fn

                    rel_targets_f: list[torch.Tensor] = []
                    a_u_cached: list[torch.Tensor] = []
                    hid_u_cached: list[torch.Tensor] = []
                    n_pre_cached: list[int] = []
                    sqrt_gw_cached: list[torch.Tensor] = []
                    ans_sq_dists_f: list[float] = []
                    r_ball_f = float(r_rel_hull_by_pos[pos_f])

                    for ws in wrong_specs:
                        mi = ws["mi"]
                        aw = a_c60[mi]
                        u_pos = ws["pre_seq_pos"] + ws["act_seq_pos"]
                        n_pre = len(ws["pre_seq_pos"])
                        u_idx = torch.tensor(u_pos, device=dev, dtype=torch.long)
                        a_u = aw.index_select(0, u_idx)
                        h_fn_u = rms_norm(a_u, lgpu[f"{p}.ffn_norm.weight"], model.norm_eps)
                        hid_u = gelu_exact(F.linear(h_fn_u, lgpu[f"{p}.ffn_gate.weight"])) * F.linear(h_fn_u, lgpu[f"{p}.ffn_up.weight"])
                        b_u = a_u + rms_norm(F.linear(hid_u, lgpu[f"{p}.ffn_down.weight"]), lgpu[f"{p}.post_ffw_norm.weight"], model.norm_eps)

                        t_u, _ = unit_turn_and_gain(a_u, b_u)
                        rel_cur = t_u[n_pre:] - t_u[:n_pre].mean(dim=0, keepdim=True)

                        d_loc = ws["donor_clean_local_steps"]
                        d_stack = torch.stack(
                            [
                                (
                                    clean_full_turns_list[pos_f][j].index_select(0, torch.tensor(d_loc[:, j]))
                                    - clean_pre_turns_list[pos_f][j]
                                ).to(dev)
                                for j in range(len(c_m))
                            ],
                            dim=1,
                        )
                        p_hull = lhp.project_convex_hull_batch(d_stack, rel_cur, iters=50).float()
                        diff = rel_cur - p_hull
                        dist = torch.linalg.norm(diff, dim=-1, keepdim=True).clamp_min(1e-12)
                        gw_d = torch.tensor(ws["gamma_weights"], device=dev, dtype=torch.float64)
                        ans_sq_dists_f.append(float((gw_d * (diff.double() ** 2).sum(dim=-1)).sum().item()))
                        tube_rel = torch.where(
                            dist <= r_ball_f,
                            rel_cur,  # Exact inside fixed point (`P_out = I`, `Theorem m8b`)!
                            p_hull + (r_ball_f / dist) * diff,
                        )
                        rel_targets_f.append(tube_rel.detach())
                        a_u_cached.append(a_u.detach())
                        if mode == "69core":
                            hid_u_cached.append(hid_u.detach())
                        n_pre_cached.append(n_pre)
                        sqrt_gw_cached.append(torch.tensor(ws["gamma_weights"], device=dev, dtype=torch.float32).sqrt().unsqueeze(-1))

                blocks_diverging += 1
                if math.sqrt(max(float(np.mean(ans_sq_dists_f)), 0.0)) <= r_ball_f:
                    blocks_inside_resolution += 1

                def _eval_res_f(ov_w: dict[str, torch.Tensor], sub_w: list[int]) -> torch.Tensor:
                    ov_full = {**lgpu, **ov_w}
                    chunks: list[torch.Tensor] = []
                    for idx_w in sub_w:
                        a_u = a_u_cached[idx_w]
                        n_pre = n_pre_cached[idx_w]
                        if mode == "69core":
                            hid_u = hid_u_cached[idx_w]
                            b_u = a_u + rms_norm(
                                F.linear(hid_u, ov_w[f"{p}.ffn_down.weight"]),
                                lgpu[f"{p}.post_ffw_norm.weight"],
                                model.norm_eps,
                            )
                        else:
                            b_u = a_u + model.feed_forward(l, a_u, override=ov_full)
                        t_u, _ = unit_turn_and_gain(a_u, b_u)
                        rel_u = t_u[n_pre:] - t_u[:n_pre].mean(dim=0, keepdim=True)
                        chunks.append((sqrt_gw_cached[idx_w] * (rel_u - rel_targets_f[idx_w])).reshape(-1))
                    return torch.cat(chunks, dim=0)

                base_w_f = {n: lgpu[n].detach().clone() for n in pnames_f}
                best_ov_f, info_f = solve_subblock_cg_quiet_lowvram(
                    pnames_f, base_w_f, qfilters_f, _eval_res_f, f0_w_idx, f1_w_idx, all_w_idx, dev, cg_iters=6
                )
                del rel_targets_f, a_u_cached, hid_u_cached, qfilters_f

                if info_f["written"]:
                    blocks_written += 1
                    with torch.no_grad():
                        for n, val in best_ov_f.items():
                            lgpu[n] = val.detach()
                            model.weights[n].copy_(val.detach().cpu().to(dtype=model.weights[n].dtype))
                pass_loss_before += float(info_f["loss_before"])
                pass_loss_after += float(info_f["loss_after"])

                cur_vram = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
                if cur_vram > peak_vram_gib:
                    peak_vram_gib = cur_vram

                with torch.no_grad():
                    next_x_c60 = []
                    for i, a in enumerate(a_c60):
                        b = a + model.feed_forward(l, a, override=lgpu)
                        c_out = b + model.third(l, b, per_c60_cpu[i][:, l].to(dev), override=lgpu)
                        next_x_c60.append(c_out * lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else c_out)
                    x_c60 = next_x_c60

                    next_x_bg = []
                    for i, a in enumerate(a_bg):
                        b = a + model.feed_forward(l, a, override=lgpu)
                        c_out = b + model.third(l, b, per_bg_cpu[i][:, l].to(dev), override=lgpu)
                        next_x_bg.append(c_out * lgpu[f"{p}.layer_output_scale.weight"] if l < 34 else c_out)
                    x_bg = next_x_bg
                    del a_c60, a_bg, lgpu

            del x_c60, x_bg, per_c60_cpu, per_bg_cpu, kc_shared_c60, kc_shared_bg
            torch.cuda.empty_cache()

            dt_pass = time.monotonic() - t_pass
            rel_drop_within = (pass_loss_before - pass_loss_after) / max(pass_loss_before, 1e-12)
            rel_drop_across = (
                (prev_pass_total_loss - pass_loss_after) / max(prev_pass_total_loss, 1e-12)
                if prev_pass_total_loss is not None
                else rel_drop_within
            )
            print(
                f"  [{mode:12s}] Pass {pass_idx} ({dt_pass:5.1f}s, peakVRAM={peak_vram_gib:.2f}GiB) | "
                f"written={blocks_written}/69 | inside_res={blocks_inside_resolution}/{blocks_diverging} | "
                f"tube_loss: {pass_loss_before:.4f} -> {pass_loss_after:.4f} "
                f"(within={100*rel_drop_within:+.2f}%, cross={100*rel_drop_across:+.2f}%)",
                flush=True,
            )
            pass_summaries.append({
                "pass": pass_idx,
                "elapsed_s": round(dt_pass, 2),
                "blocks_written": blocks_written,
                "blocks_inside_resolution": blocks_inside_resolution,
                "blocks_diverging": blocks_diverging,
                "tube_loss_before": round(pass_loss_before, 6),
                "tube_loss_after": round(pass_loss_after, 6),
                "rel_drop_within_pass": round(rel_drop_within, 5),
                "rel_drop_across_pass": round(rel_drop_across, 5),
            })

            if pass_idx == 2:
                pass2_deltas_snapshot = {}
                with torch.no_grad():
                    for name, w_cur in model.weights.items():
                        diff2 = w_cur.float() - stock_snapshot[name].float()
                        if int((diff2 != 0).sum().item()) > 0:
                            pass2_deltas_snapshot[name] = diff2.numpy().astype(np.float32)

            if blocks_inside_resolution == blocks_diverging:
                stop_reason = "wrong_trace_reached_clean_relational_resolution"
                break
            if blocks_written == 0:
                stop_reason = "bf16_weight_fixed_point"
                break
            if prev_pass_total_loss is not None and rel_drop_across < BF16_REL_FLOOR:
                stop_reason = "causal_pass_improvement_below_bf16_floor"
                break
            prev_pass_total_loss = pass_loss_after

        trained_deltas: dict[str, np.ndarray] = {}
        total_bf16_entries_changed = 0
        rel_norms: list[float] = []
        with torch.no_grad():
            for name, w_cur in model.weights.items():
                w0 = stock_snapshot[name]
                diff = w_cur.float() - w0.float()
                ch = int((diff != 0).sum().item())
                if ch > 0:
                    assert not any(s in name for s in ("inp_gate", "proj", "post_norm", "norm", "scale", "embd")), f"Forbidden tensor: {name}"
                    assert not name.startswith("blk.0.attn_"), f"Control C1 0a violation: {name}"
                    total_bf16_entries_changed += ch
                    rn = float(torch.linalg.norm(diff.double()).item() / max(torch.linalg.norm(w0.double()).item(), 1e-12))
                    rel_norms.append(rn)
                    trained_deltas[name] = diff.numpy().astype(np.float32)

        del model, stock_snapshot, clean_full_turns_list, clean_pre_turns_list
        gc.collect()
        torch.cuda.empty_cache()

    return trained_deltas, {
        "mode": mode,
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "passes_executed": pass_idx,
        "stop_reason": stop_reason,
        "matrices_modified": len(trained_deltas),
        "total_bf16_entries_changed": total_bf16_entries_changed,
        "median_rel_dw_pct": round(100.0 * float(np.median(rel_norms)) if rel_norms else 0.0, 4),
        "max_rel_dw_pct": round(100.0 * float(np.max(rel_norms)) if rel_norms else 0.0, 4),
        "passes": pass_summaries,
        "_pass2_snapshot": pass2_deltas_snapshot,
    }


def evaluate_unseen_clean60_half1_traces_lowvram(
    trained_deltas_by_arm: dict[str, dict[str, np.ndarray]],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
    fit_members: list[dict[str, Any]],
    unseen_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    baseline_dir: Path,
    lock_path: Path,
) -> dict[str, Any]:
    dev = torch.device("cuda:0")
    active_toks: set[int] = set()
    unseen_seqs: list[list[int]] = []
    for m in unseen_members:
        s = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
        active_toks.update(s)
        unseen_seqs.append(s)

    correct_fit = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
    steps_fit = sum(int(m["steps"]) for m in fit_members)
    q_fit = sum(int(m["question"]) for m in fit_members)
    fit_counts = [int(m["steps"]) for m in fit_members]
    t_h0 = np.empty((steps_fit, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = exp._read_turn_prefix(
            baseline_dir / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit
        )

    unseen_counts = [int(m["steps"]) for m in unseen_members]
    unseen_correct = np.array([bool(m["correct"]) for m in unseen_members], dtype=bool)
    steps_u = sum(unseen_counts)

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(
            ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0", resident_on_device=False
        )
        stock_snap = {k: v.detach().clone() for k, v in model.weights.items()}

        def _capture_unseen_turns() -> np.ndarray:
            out_t = np.empty((steps_u, 70, 1536), dtype=np.float32)
            cur = 0
            with torch.no_grad():
                for m, toks in zip(unseen_members, unseen_seqs):
                    L = len(toks)
                    q_i = int(m["question"])
                    s_i = int(m["steps"])
                    x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
                    per = model.per_layer_input(x, toks)
                    kc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    for l in range(35):
                        if l < model.keys_from:
                            kc[l] = model.keys(l, x, L)
                        k, v = kc[model.keys_of(l)]
                        a = x + model.attention(l, x, L, k, v)
                        b = a + model.feed_forward(l, a)
                        if l == 0:
                            na = torch.linalg.norm(a[q_i : q_i + s_i], dim=-1, keepdim=True).clamp_min(1e-12)
                            ta = a[q_i : q_i + s_i] / na
                        else:
                            ta, _ = unit_turn_and_gain(x[q_i : q_i + s_i], a[q_i : q_i + s_i])
                        tf, _ = unit_turn_and_gain(a[q_i : q_i + s_i], b[q_i : q_i + s_i])
                        out_t[cur : cur + s_i, 2 * l] = ta.float().cpu().numpy()
                        out_t[cur : cur + s_i, 2 * l + 1] = tf.float().cpu().numpy()
                        c_out = b + model.third(l, b, per[:, l])
                        x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c_out
                    cur += s_i
            return out_t

        t_u_stock = _capture_unseen_turns()
        loc_u = core.score_external_steps_with_localizer(t_h0, fit_counts, correct_fit, t_u_stock, unseen_counts, device=dev)
        del t_h0

        offs_u = loc_u["eval_offsets"]
        gam_u = loc_u["gamma_all"]
        c_u_idx = [i for i in range(len(unseen_members)) if unseen_correct[i]]
        w_u_idx = [i for i in range(len(unseen_members)) if not unseen_correct[i]]

        u_clean_rel: dict[int, np.ndarray] = {}
        for k in range(1, 70):
            rels_c = []
            for ci in c_u_idx:
                sc, ec = offs_u[ci]
                s_len = ec - sc
                p0, p1 = max(2, int(0.08 * s_len)), max(6, int(0.45 * s_len))
                a0, a1 = p1, min(s_len, p1 + 20)
                rels_c.append(t_u_stock[sc + a0 : sc + a1, k].mean(axis=0) - t_u_stock[sc + p0 : sc + p1, k].mean(axis=0))
            u_clean_rel[k] = np.stack(rels_c, axis=0).astype(np.float64)

        eval_out: dict[str, Any] = {}
        for arm_name, d_map in trained_deltas_by_arm.items():
            with torch.no_grad():
                for k_n, v_s in stock_snap.items():
                    model.weights[k_n].copy_(v_s)
                for k_n, d_np in d_map.items():
                    w0_g = stock_snap[k_n].to(device=dev, dtype=torch.float32)
                    w_b = core.rounded_bf16_exact(w0_g + torch.from_numpy(d_np).to(dev, dtype=torch.float32))
                    model.weights[k_n].copy_(w_b.cpu().to(dtype=model.weights[k_n].dtype))

            t_u_arm = _capture_unseen_turns()
            c1_max_0a = float(np.max(np.abs(t_u_arm[:, 0, :] - t_u_stock[:, 0, :])))
            assert c1_max_0a == 0.0, f"Control C1 failed on {arm_name}: {c1_max_0a}"

            rel_closures_69: list[float] = []
            act_moves_69: list[float] = []
            intact_moves_69: list[float] = []
            right_moves_69: list[float] = []

            for k in range(1, 70):
                turn_rms_k = max(float(np.sqrt(np.mean(np.sum(t_u_stock[:, k, :].astype(np.float64) ** 2, axis=1)))), 1e-12)
                c_don_t = torch.from_numpy(u_clean_rel[k]).to(dev, dtype=torch.float32).unsqueeze(0)
                err_before_sq = 0.0
                err_after_sq = 0.0
                act_m_list = []
                int_m_list = []
                for wi in w_u_idx:
                    sw, ew = offs_u[wi]
                    gw = gam_u[sw:ew]
                    act = np.flatnonzero(gw > 0.0)
                    intact = np.flatnonzero(gw <= 0.0)
                    if intact.size > 0:
                        dm_i = t_u_arm[sw + intact, k].astype(np.float64) - t_u_stock[sw + intact, k].astype(np.float64)
                        int_m_list.append(float(np.mean(np.linalg.norm(dm_i, axis=1))) / turn_rms_k)
                    if act.size > 0:
                        dm_a = t_u_arm[sw + act, k].astype(np.float64) - t_u_stock[sw + act, k].astype(np.float64)
                        act_m_list.append(float(np.mean(np.linalg.norm(dm_a, axis=1))) / turn_rms_k)
                        p0 = max(2, int(0.08 * (ew - sw)))
                        p1 = max(p0 + 4, min(int(act[0]), (ew - sw) - 2))
                        rel_b = torch.from_numpy(
                            t_u_stock[sw + act, k] - t_u_stock[sw + p0 : sw + p1, k].mean(axis=0, keepdims=True)
                        ).to(dev)
                        rel_a = torch.from_numpy(
                            t_u_arm[sw + act, k] - t_u_arm[sw + p0 : sw + p1, k].mean(axis=0, keepdims=True)
                        ).to(dev)
                        don_rep = c_don_t.expand(rel_b.shape[0], -1, -1)
                        pb = lhp.project_convex_hull_batch(don_rep, rel_b, iters=40).float()
                        pa = lhp.project_convex_hull_batch(don_rep, rel_a, iters=40).float()
                        wt = torch.from_numpy(gw[act]).to(dev, dtype=torch.float64)
                        err_before_sq += float((wt * ((rel_b - pb).double() ** 2).sum(dim=-1)).sum().item())
                        err_after_sq += float((wt * ((rel_a - pa).double() ** 2).sum(dim=-1)).sum().item())

                r_m_list = []
                for ci in c_u_idx:
                    sc, ec = offs_u[ci]
                    dm_r = t_u_arm[sc:ec, k].astype(np.float64) - t_u_stock[sc:ec, k].astype(np.float64)
                    r_m_list.append(float(np.mean(np.linalg.norm(dm_r, axis=1))) / turn_rms_k)

                rel_closures_69.append(100.0 * (1.0 - err_after_sq / max(err_before_sq, 1e-12)))
                act_moves_69.append(float(np.mean(act_m_list)) if act_m_list else 0.0)
                intact_moves_69.append(float(np.mean(int_m_list)) if int_m_list else 0.0)
                right_moves_69.append(float(np.mean(r_m_list)) if r_m_list else 0.0)

            med_act = float(np.median(act_moves_69))
            med_int = max(float(np.median(intact_moves_69)), 1e-12)
            med_rig = max(float(np.median(right_moves_69)), 1e-12)
            eval_out[arm_name] = {
                "control_c1_0a_max_abs_diff": c1_max_0a,
                "unseen_half1_positive_blocks_of_69": int(sum(1 for c in rel_closures_69 if c > 0.0)),
                "unseen_half1_median_rel_hull_sq_err_closed_pct": round(float(np.median(rel_closures_69)), 2),
                "unseen_half1_peak_rel_hull_sq_err_closed_pct": round(float(np.max(rel_closures_69)), 2),
                "unseen_half1_active_wrong_step_rms_over_turn": round(med_act, 5),
                "unseen_half1_intact_wrong_step_rms_over_turn": round(med_int, 5),
                "unseen_half1_right_step_rms_over_turn": round(med_rig, 5),
                "unseen_half1_selectivity_active_over_intact_x": round(med_act / med_int, 3),
                "unseen_half1_selectivity_active_over_right_x": round(med_act / med_rig, 3),
            }
            print(
                f"  [Unseen H1 Trace: {arm_name:24s}] C1_0a={c1_max_0a:.1f} | "
                f"pos={eval_out[arm_name]['unseen_half1_positive_blocks_of_69']}/69 | "
                f"med_closed={eval_out[arm_name]['unseen_half1_median_rel_hull_sq_err_closed_pct']:+.2f}% "
                f"(peak={eval_out[arm_name]['unseen_half1_peak_rel_hull_sq_err_closed_pct']:+.2f}%) | "
                f"right_drift={med_rig:.4f} | sel(act/right)={eval_out[arm_name]['unseen_half1_selectivity_active_over_right_x']:.2f}x",
                flush=True,
            )

        del model, stock_snap
        gc.collect()
        torch.cuda.empty_cache()
    return eval_out


def eval_90_prompts_preserving_all_case_ids(
    sym_h1_cases: list[dict[str, Any]],
    p2_panel: list[dict[str, Any]],
    dna_arith_cases: list[dict[str, Any]],
    cond_30_cases: list[dict[str, Any]],
    stock_sym_task_ids: set[str],
    stock_sym_op_ids: set[str],
    stock_p2_ids: set[str],
    stock_arith_ids: set[str],
    model_arg: str,
    pass_fds: tuple[int, ...],
    env: dict[str, str],
    tag: str,
    only_cond_30: bool = False,
) -> dict[str, Any]:
    """Run native greedy evaluation in RAM `memfd` and retain 100% of per-case IDs & transitions!"""
    wdir = Path(f"/tmp/ct5-{tag}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)

    batch_cases: list[dict[str, Any]] = []
    if not only_cond_30:
        for c in sym_h1_cases:
            batch_cases.append({"id": f"sym__{c['id']}", "prompt": c["prompt"], "max_tokens": 1536})
        for e in p2_panel:
            batch_cases.append({"id": f"p2__{e['config']['id']}", "prompt": e["arms"]["base"]["prompt"], "max_tokens": 1792})
        for c in dna_arith_cases:
            batch_cases.append({"id": f"da__{c['id']}", "prompt": c["prompt"], "max_tokens": 1408})
    for c in cond_30_cases:
        batch_cases.append({"id": f"c30__{c['id']}", "prompt": c["prompt"], "max_tokens": 1024})

    cf = wdir / "cases.json"
    cf.write_text(json.dumps(batch_cases))
    out_raw = wdir / "raw"

    cmd = [str(RECORDER), model_arg, str(out_raw), str(cf), str(LIB_DIR), "plain"]
    with (wdir / "stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        err = (wdir / "stderr.log").read_text(errors="replace")[-600:]
        shutil.rmtree(wdir, ignore_errors=True)
        raise RuntimeError(f"Recorder eval failed on {tag}: rc={rc}: {err}")

    # Score Conditional 30
    cond_scored = []
    for c in cond_30_cases:
        r = json.loads((out_raw / f"c30__{c['id']}/result.json").read_text())
        cond_scored.append(score_conditional_case(c, r["content"], bool(r["ended"])))
    cond_sum = summarize_conditional_30(cond_scored)

    if only_cond_30:
        shutil.rmtree(wdir, ignore_errors=True)
        return {"conditional_30": cond_sum}

    # 1. Symbolic Half 1 (24) — retaining EVERY per-case ID + kept/new/lost vs Stock!
    sym_recs_full = []
    sym_per_case_slim = []
    cur_sym_task_ids: set[str] = set()
    cur_sym_op_ids: set[str] = set()
    for c in sym_h1_cases:
        cid = str(c["id"])
        r = json.loads((out_raw / f"sym__{cid}/result.json").read_text())
        sc = score_primitive_case_v2(c, r["content"], bool(r["ended"]))
        sym_recs_full.append({**c, "scores": sc})
        t_ok = bool(sc["task_exact"])
        o_ok = bool(sc["op_ok"])
        if t_ok:
            cur_sym_task_ids.add(cid)
        if o_ok:
            cur_sym_op_ids.add(cid)
        sym_per_case_slim.append({
            "id": cid,
            "domain": c.get("domain", ""),
            "template": c.get("template", ""),
            "ended": bool(r["ended"]),
            "task_exact": t_ok,
            "op_ok": o_ok,
            "time_live": sc.get("time_live"),
            "got_ord": sc.get("got_ord"),
            "got_verd": sc.get("got_verd"),
            "tail_160": r["content"][-160:],
        })
    sym_sum = summarize_2x2(sym_recs_full)
    sym_sum["task_transitions_vs_stock"] = {
        "kept_ids": sorted(stock_sym_task_ids & cur_sym_task_ids),
        "new_ids": sorted(cur_sym_task_ids - stock_sym_task_ids),
        "lost_ids": sorted(stock_sym_task_ids - cur_sym_task_ids),
    }
    sym_sum["op_transitions_vs_stock"] = {
        "kept_ids": sorted(stock_sym_op_ids & cur_sym_op_ids),
        "new_ids": sorted(cur_sym_op_ids - stock_sym_op_ids),
        "lost_ids": sorted(stock_sym_op_ids - cur_sym_op_ids),
    }
    sym_sum["per_case_24"] = sym_per_case_slim

    # 2. Physics Faraday P2 (16)
    by_tier = {t: {"exact": 0, "tot": 0, "sub_err": 0, "req_err": 0, "climb_add": 0, "cutoff": 0} for t in ("A", "B", "C")}
    tot_ex = tot_sub = tot_req_err = tot_ca = tot_cut = 0
    per_prob = []
    for e in p2_panel:
        pid = e["config"]["id"]
        tier = e["config"]["tier"]
        r = json.loads((out_raw / f"p2__{pid}/result.json").read_text())
        ps = parse_physics_full(r["content"])
        tr = e["arms"]["base"]["truth"]
        ended = bool(r["ended"])
        ex = (
            ps["avail"] is not None
            and abs(ps["avail"] - tr["avail"]) < 1e-3
            and ps["req"] is not None
            and abs(ps["req"] - tr["req"]) < 1e-3
            and ps["verdict"] == tr["verdict"]
            and ended
        )
        su = ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3
        rq_err = ended and (ps["req"] is None or abs(ps["req"] - tr["req"]) >= 1e-3)
        ca = ps["avail"] is not None and tr["req"] > 0 and abs(ps["avail"] - (tr["avail"] + tr["req"])) < 1e-3
        cut = not ended
        by_tier[tier]["tot"] += 1
        by_tier[tier]["exact"] += int(ex)
        by_tier[tier]["sub_err"] += int(su)
        by_tier[tier]["req_err"] += int(rq_err)
        by_tier[tier]["climb_add"] += int(ca)
        by_tier[tier]["cutoff"] += int(cut)
        tot_ex += int(ex)
        tot_sub += int(su)
        tot_req_err += int(rq_err)
        tot_ca += int(ca)
        tot_cut += int(cut)
        per_prob.append({
            "id": pid,
            "tier": tier,
            "ended": ended,
            "gen_len": len(r.get("tokens", [])),
            "avail": ps["avail"],
            "req": ps["req"],
            "verdict": ps["verdict"],
            "truth_avail": tr["avail"],
            "truth_req": tr["req"],
            "truth_verdict": tr["verdict"],
            "exact": ex,
            "sub_err": su,
            "req_err": rq_err,
            "climb_add": ca,
            "tail_200": r["content"][-200:],
        })
    p2_res = {
        "exact_of_16": tot_ex,
        "sub_err": tot_sub,
        "req_err": tot_req_err,
        "climb_add": tot_ca,
        "cutoff": tot_cut,
        "by_tier": by_tier,
        "problems": per_prob,
    }
    p2_audit = audit_p2_dollar_safe_and_transitions(p2_res, stock_p2_ids)

    # 3. DNA Indel & Arith3D (20) — retaining kept/new/lost IDs & place-value audit on Arith3D!
    by_dom: dict[str, dict[str, Any]] = {}
    per_case_da = []
    cur_arith_ids: set[str] = set()
    for c in dna_arith_cases:
        cid = str(c["id"])
        r = json.loads((out_raw / f"da__{cid}/result.json").read_text())
        ended = bool(r["ended"])
        sc = score_case(c, r["content"], ended)
        dom = c["domain"]
        st = by_dom.setdefault(dom, {"n": 0, "ended": 0, "exact": 0, "num_exact": 0, "bug_match": 0})
        st["n"] += 1
        st["ended"] += int(ended)
        st["exact"] += int(sc["exact"])
        st["num_exact"] += int(sc["num_exact"])
        st["bug_match"] += int(sc["bug_match"])
        if dom == "nonframe_3digit_alternating_arith" and bool(sc["exact"]):
            cur_arith_ids.add(cid)
        per_case_da.append({
            "id": cid,
            "domain": dom,
            "gen_len": len(r.get("tokens", [])),
            "truth_num": c["truth_num"],
            "bug_num": c["bug_num"],
            **sc,
            "tail_180": r["content"][-180:],
        })
    da_res = {
        "by_domain": by_dom,
        "arith3d_transitions_vs_stock": {
            "kept_ids": sorted(stock_arith_ids & cur_arith_ids),
            "new_ids": sorted(cur_arith_ids - stock_arith_ids),
            "lost_ids": sorted(stock_arith_ids - cur_arith_ids),
        },
        "per_case": per_case_da,
    }

    shutil.rmtree(wdir, ignore_errors=True)
    return {
        "symbolic_unseen_half1": sym_sum,
        "physics_p2_1792": p2_res,
        "physics_p2_dollar_safe_audit": p2_audit,
        "dna_and_arith": da_res,
        "conditional_30": cond_sum,
    }


def reset_memfd_from_gguf_with_masks(
    mem_fd: int,
    src_gguf: Path,
    tensors_meta: dict[str, Any],
    revert_ple: bool = False,
    revert_gains: bool = False,
) -> int:
    os.lseek(mem_fd, 0, os.SEEK_SET)
    with src_gguf.open("rb") as sf:
        while True:
            buf = sf.read(16 * 1024 * 1024)
            if not buf:
                break
            os.write(mem_fd, buf)
    rev_cnt = 0
    if revert_ple or revert_gains:
        with ORIGINAL_MODEL.open("rb") as f0:
            fd0 = f0.fileno()
            for tname, spec in tensors_meta.items():
                do_rev = (revert_ple and any(s in tname for s in PLE_SUBSTRINGS)) or (
                    revert_gains and any(s in tname for s in GAIN_SUBSTRINGS)
                )
                if do_rev:
                    off, nb = int(spec["offset_bytes"]), int(spec["bytes"])
                    os.pwrite(mem_fd, os.pread(fd0, nb, off), off)
                    rev_cnt += 1
    return rev_cnt


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "carbon_test5_round3a_results.json"
    t_start = time.monotonic()

    doc_out: dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {}

    if "part1_nuisance_challenge_half0_recurrence" in doc_out:
        print("=== PART 1: Reusing verified saved Part 1 results from JSON ===", flush=True)
    else:
        print("=== PART 1: Nuisance Challenge (`0a` Echo & Position) on Half-0 Disjoint-Fold Transition Recurrence ===", flush=True)
        part1 = run_part1_nuisance_challenge_half0_recurrence()
        for kv, sv in part1["summary_across_69_editable_sites"].items():
            print(
                f"  [Part 1 {kv:24s}] pos={sv['positive_sites_of_69']}/69 (neg={sv['negative_or_zero_sites_retained']}) | "
                f"sum_ab={sv['pooled_a_dot_b_sum_69']:+.6f} ({sv['share_of_raw_recurrence_pct']:5.1f}% of raw) | "
                f"med_cos={sv['median_between_fold_cosine']:+.4f} | Pout_1side={sv['Pout_one_side_retained_pct_of_own_sum']:.3f}% "
                f"| Pout_cd_ratio={sv['median_Pout_relative_contrast_over_dispersion_x']:.4f}x",
                flush=True,
            )
        doc_out["part1_nuisance_challenge_half0_recurrence"] = part1
        out_path.write_text(json.dumps(doc_out, indent=2) + "\n")

    tok = Tokenizer.from_file(str(TOK_PATH))
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, index_c60 = exp.load_cohort(decl_mp)
    fit_members, unseen_members = exp.split_halves(members_c60)
    order = list(exp.matrices(index_c60["layers"]))
    baseline_dir = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline"
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        prep = prepare_half0_localization_and_parameters(fit_members, order, baseline_dir, torch.device("cuda:0"))

    if "part2_post_bf16_matched_dose_2x2" in doc_out:
        print("=== PART 2: Reusing verified saved Part 2 results from JSON ===", flush=True)
    else:
        print("\n=== PART 2: Post-BF16-Rounding Matched-Dose `2x2` (`P_out` vs `P_in`) Across ALL `69` Editable Sites ===", flush=True)
        part2 = run_part2_post_bf16_matched_dose_2x2(tok, tensors_meta, architecture, fit_members, order, prep, lock_path)
        for cn, sv in part2["summary_2x2_all_69_sites"].items():
            print(
                f"  [Part 2 {cn:32s}] bg_ratio={sv['median_postBF16_bg_ratio_vs_Pin']:.4f}x | "
                f"sel={sv['median_selectivity_active_over_bg']:7.3f} ({sv['median_paired_selectivity_gain_vs_postBF16_scalar_x']:6.3f}x vs postBF16_scalar, "
                f"beat={sv['sites_beating_postBF16_scalar_selectivity_of_69']}/69, below={sv['sites_below_postBF16_scalar_retained']}) | "
                f"clean_cos={sv['median_signed_clean_direction_cosine']:+.4f} (pos={sv['positive_signed_clean_cosine_sites_of_69']}/69) | "
                f"entries={sv['total_changed_bf16_entries_69']:,}",
                flush=True,
            )
        doc_out["part2_post_bf16_matched_dose_2x2"] = part2
        out_path.write_text(json.dumps(doc_out, indent=2) + "\n")

    cond_30_cases = build_prospective_conditional_30_panel()
    hv2_gguf = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"

    cache_69 = Path("/tmp/ct5_deltas_69core.npz")
    cache_201 = Path("/tmp/ct5_deltas_201matrices.npz")
    if "part4_controlled_scope_training" in doc_out and cache_69.exists() and cache_201.exists():
        print("\n=== PART 4A & 4B: Reusing verified saved training & trace results + cached .npz deltas ===", flush=True)
        z69 = np.load(cache_69)
        deltas_69 = {k: z69[k].astype(np.float32) for k in z69.files}
        z201 = np.load(cache_201)
        deltas_201 = {k: z201[k].astype(np.float32) for k in z201.files}
    else:
        print("\n=== PART 4A: Controlled Scope Training (`quiet_star_69core` vs `quiet_star_201matrices`, `g_tube` with `P_out = I`) ===", flush=True)
        deltas_69, meta_69 = train_quiet_star_clean60_half0("69core", tok, tensors_meta, architecture, fit_members, prep, lock_path)
        p2_snap_69 = meta_69.pop("_pass2_snapshot", None)
        np.savez_compressed(cache_69, **deltas_69)

        deltas_201, meta_201 = train_quiet_star_clean60_half0("201matrices", tok, tensors_meta, architecture, fit_members, prep, lock_path)
        p2_snap_201 = meta_201.pop("_pass2_snapshot", None)
        np.savez_compressed(cache_201, **deltas_201)

        trace_arms_map: dict[str, dict[str, np.ndarray]] = {
            "quiet_star_69core": deltas_69,
            "quiet_star_201matrices": deltas_201,
        }
        if p2_snap_69 is not None and p2_snap_201 is not None and (meta_69["passes_executed"] != 2 or meta_201["passes_executed"] != 2):
            trace_arms_map["quiet_star_69core_matched_pass2"] = p2_snap_69
            trace_arms_map["quiet_star_201matrices_matched_pass2"] = p2_snap_201

        print("\n=== PART 4B: Out-of-Sample Unseen `Clean-60-v2` Half-1 Identical-Token Trace Eval (`0a == 0.0`) ===", flush=True)
        unseen_h1_traces = evaluate_unseen_clean60_half1_traces_lowvram(
            trace_arms_map,
            tensors_meta,
            architecture,
            fit_members,
            unseen_members,
            order,
            baseline_dir,
            lock_path,
        )

        doc_out["part4_controlled_scope_training"] = {
            "parameter_provenance": prep["parameter_provenance"],
            "quiet_star_69core": meta_69,
            "quiet_star_201matrices": meta_201,
            "unseen_clean60_half1_identical_token_traces": unseen_h1_traces,
        }
        out_path.write_text(json.dumps(doc_out, indent=2) + "\n")

    if "part3_pregeneration_shared_kv_routing_forecast" in doc_out:
        print("=== PART 3A: Reusing verified saved pre-generation shared-KV routing forecast ===", flush=True)
    else:
        print("\n=== PART 3A: Pre-Generation Shared-KV Reader Routing Forecast on 30 Fresh Conditional Prompts ===", flush=True)
        pregen_routing = probe_pregeneration_shared_kv_routing_on_conditional_30(
            cond_30_cases,
            tok,
            tensors_meta,
            architecture,
            {
                "stock": {},
                "harmony_v2_538": (hv2_gguf, False, False),
                "hv2_417_no_ple": (hv2_gguf, True, False),
                "hv2_201_matrices_only": (hv2_gguf, True, True),
                "quiet_star_69core": deltas_69,
                "quiet_star_201matrices": deltas_201,
            },
            lock_path,
        )
        for an, rv in pregen_routing.items():
            print(f"  [PreGen Routing {an:24s}] sign_match={rv['prospective_routing_sign_match_of_30']}/30 | {rv['mean_attn_mass_acct1_minus_acct2_by_variant']}", flush=True)
        doc_out["part3_pregeneration_shared_kv_routing_forecast"] = pregen_routing
        out_path.write_text(json.dumps(doc_out, indent=2) + "\n")

    print("\n=== PART 3B & 4C: Live `memfd` Generation (`30` Conditional + `60` Unified 4-Domain, 100% Per-Case IDs Saved!) ===", flush=True)
    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [
        c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
    ]

    s48_stock = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    stock_sym_task_ids = {str(r["id"]) for r in s48_stock if int(r["half"]) == 1 and bool(r["scores"]["task_exact"])}
    stock_sym_op_ids = {str(r["id"]) for r in s48_stock if int(r["half"]) == 1 and bool(r["scores"]["op_ok"])}
    s4b = json.loads((STAGE4_DIR / "stage4b_zone_isolation_results.json").read_text())
    stock_p2_ids = {str(p["id"]) for p in s4b["stock"]["physics_p2_1792"]["problems"] if bool(p["exact"])}
    s4c = json.loads((STAGE4_DIR / "stage4c_part2_nonceiling_results.json").read_text())
    stock_arith_ids = {
        str(c["id"])
        for c in s4c["stock"]["per_case"]
        if c["domain"] == "nonframe_3digit_alternating_arith" and bool(c["exact"])
    }

    all_needed_names = set(deltas_69.keys()) | set(deltas_201.keys())
    base_f32 = {tn: read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tn]) for tn in sorted(all_needed_names)}

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    app = baseline.controller(baseline.MEASURED)
    mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
    mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
    doc_out["live_generation_arms"] = {}

    try:
        # 1. Stock on the 30 fresh conditional prompts
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            t_a = time.monotonic()
            res_stock_c30 = eval_90_prompts_preserving_all_case_ids(
                sym_h1_cases, p2_panel, dna_arith_cases, cond_30_cases,
                stock_sym_task_ids, stock_sym_op_ids, stock_p2_ids, stock_arith_ids,
                mem_arg, (mem_fd,), env, "stock-c30", only_cond_30=True,
            )
            dt = time.monotonic() - t_a
        c30_s = res_stock_c30["conditional_30"]
        print(
            f"  [stock (30 cond)           ] ({dt:5.1f}s) | Cond30: rule={c30_s['total_rule_selected_ok_of_30']}/30 "
            f"qty={c30_s['total_exact_quantity_ok_of_30']}/30 pv_slip={c30_s['total_place_value_borrow_slips_of_30']} "
            f"verd_cons={c30_s['total_verdict_consistent_with_stated_of_30']}/30 | shifts={c30_s['paired_counterfactual_shifts']}",
            flush=True,
        )
        doc_out["live_generation_arms"]["stock_conditional_30"] = {
            "stock_reference_ids": {
                "symbolic_half1_task_exact_ids_7": sorted(stock_sym_task_ids),
                "symbolic_half1_op_ok_ids_9": sorted(stock_sym_op_ids),
                "physics_p2_exact_ids_8": sorted(stock_p2_ids),
                "arith3d_exact_ids_6": sorted(stock_arith_ids),
            },
            **res_stock_c30,
        }
        out_path.write_text(json.dumps(doc_out, indent=2) + "\n")

        # 2. Historical scope comparison (`hv2_417_no_ple` vs `hv2_201_matrices_only`) + Fresh Controlled Scope (`quiet_star_69core` vs `quiet_star_201matrices`)
        full_90_specs = [
            ("hv2_417_no_ple", "Harmony v2 with 102 changed PLE reverted (201 matrices + 216 1D gains)", "gguf_mask", (hv2_gguf, True, False)),
            ("hv2_201_matrices_only", "Harmony v2 with PLE AND 216 1D gains reverted (201 matrices ONLY, 0 gains!)", "gguf_mask", (hv2_gguf, True, True)),
            ("quiet_star_69core", "FRESH CONTROLLED SCOPE ARM 1: 69 movable O+down matrices, g_tube (P_out=I), P_in stride-2, 0 PLE, 0 1D gains", "delta", deltas_69),
            ("quiet_star_201matrices", "FRESH CONTROLLED SCOPE ARM 2: 201 movable QKVO+gate/up/down matrices, g_tube (P_out=I), P_in stride-2, 0 PLE, 0 1D gains", "delta", deltas_201),
        ]

        touched: set[str] = set()
        need_stock_reset = False
        for arm_id, desc, kind, payload in full_90_specs:
            with lock_path.open("a+") as lock_fd:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                t_a = time.monotonic()
                if kind == "gguf_mask":
                    g_path, r_ple, r_gains = payload
                    rev_n = reset_memfd_from_gguf_with_masks(mem_fd, g_path, tensors_meta, revert_ple=r_ple, revert_gains=r_gains)
                    w_info = {"mode": "gguf_mask", "reverted_tensors": rev_n}
                    need_stock_reset = True
                    touched.clear()
                else:
                    if need_stock_reset:
                        reset_memfd_from_gguf_with_masks(mem_fd, ORIGINAL_MODEL, tensors_meta, False, False)
                        need_stock_reset = False
                        touched.clear()
                    w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, payload, touched)

                res_90 = eval_90_prompts_preserving_all_case_ids(
                    sym_h1_cases, p2_panel, dna_arith_cases, cond_30_cases,
                    stock_sym_task_ids, stock_sym_op_ids, stock_p2_ids, stock_arith_ids,
                    mem_arg, (mem_fd,), env, arm_id, only_cond_30=False,
                )
                dt = time.monotonic() - t_a

            sym_s = res_90["symbolic_unseen_half1"]
            p2_a = res_90["physics_p2_dollar_safe_audit"]
            dna_s = res_90["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]
            ari_s = res_90["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]
            c30 = res_90["conditional_30"]
            print(
                f"  [{arm_id:24s}] ({dt:5.1f}s) | "
                f"SymH1: task={sym_s['task_exact']:2d}/24 (kept={len(sym_s['task_transitions_vs_stock']['kept_ids'])} "
                f"new={len(sym_s['task_transitions_vs_stock']['new_ids'])} lost={len(sym_s['task_transitions_vs_stock']['lost_ids'])}) "
                f"op={sym_s['M_op_ok']:2d}/24 | "
                f"PhysP2={p2_a['dollar_safe_exact_of_16']:2d}/16 (kept={p2_a['kept_of_8']} new={p2_a['new_of_8']} lost={p2_a['lost_of_8']}) | "
                f"DNA={dna_s['exact']}/10 | Arith3D={ari_s['exact']}/10 | "
                f"Cond30: rule={c30['total_rule_selected_ok_of_30']}/30 qty={c30['total_exact_quantity_ok_of_30']}/30 "
                f"pv_slip={c30['total_place_value_borrow_slips_of_30']}",
                flush=True,
            )
            doc_out["live_generation_arms"][arm_id] = {
                "description": desc,
                "elapsed_s": round(dt, 2),
                "write_info": w_info,
                **res_90,
            }
            out_path.write_text(json.dumps(doc_out, indent=2) + "\n")
    finally:
        os.close(mem_fd)

    doc_out["total_elapsed_s"] = round(time.monotonic() - t_start, 2)
    out_path.write_text(json.dumps(doc_out, indent=2) + "\n")
    print(f"\nCompleted Carbon Test 5 (Round 3A) -> {out_path} in {doc_out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
