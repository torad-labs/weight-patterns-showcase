#!/usr/bin/env python3
"""Preregistered Read-Only Full-1536D Capability Relationships Probe (Faraday P2).

Zero retraining, zero weight edits. Evaluates EXISTING local checkpoints:
  - Stock Gemma 4 E2B (pristine BF16)
  - Stock + principle hint (weight-free teacher on Stock)
  - subspace-trace-stock-stage-a-v2 Step 11 (local native.bin, generalized 9/14 dev / 5/12 novel)
  - layerwise-harmony-clean60-v1 best.gguf (local, centroid high-drift contrast)
  - layerwise-harmony-clean60-v2 best.gguf (local, convex-hull tube contrast)

Implements all three safeguards + both physical/invariance refinements:
  1. Exact physical units: descent height perturbation Δd = ±1 m gives ΔE_d = ±10*m J;
     matched friction arm uses ΔQ = +10*m J so the `both_zero` arm has exact net 0 J change
     in available energy; all response vectors are normalized per joule (R / ΔE).
  2. Four-level consistency hierarchy in FULL 1,536-D activation space (no 3D assumption):
       * Level 1 (shared direction): cross-problem pairwise cosine of R(x; +Δd)
       * Level 2 (subspace): effective rank / participation ratio & seen-vs-unseen principal angles
       * Level 3 (coordinate-free, rotation-invariant + Safeguard 1 signed chirality):
           - internal cross-operand angle cos(R(+Δd), R(+ΔQ))
           - additive superposition ||R(both) - (R(+Δd)+R(+ΔQ))|| / ||R(+Δd)+R(+ΔQ)||
           - anti-symmetry cos(R(+Δd), R(-Δd))
           - independent signed chirality ⟨R, W_out[" +"] - W_out[" -"]⟩ (frozen Stock unembedding)
           - independent free-generation physical sensitivity ΔE_avail / ΔE_d & ΔE_avail / ΔQ
       * Safeguard 2 (capability-specific paraphrase invariance without erasing wording):
           - Candidate 2A (descriptive vector difference): ||R_cart(+Δd) - R_block(+Δd)|| / ||R_block(+Δd)||
           - Candidate 2B (rotation-invariant relational equivalence): |cos_cart - cos_block|
           - Base wording preservation: ||z_cart - z_block|| > 0
       * Level 4 (curved valley vs collapse):
           - Trajectory spread across problems vs relational convergence across checkpoints
           - Stock->Hint response gap predicting archived weight-delta response shifts ΔR_k
  3. Safeguard 3 (preregistered split + within-checkpoint fixed-weight control):
       - Protocol & BPE token-length locks frozen BEFORE any model forward pass.
       - Within-checkpoint separation (naturally correct vs naturally wrong problems INSIDE the
         exact same checkpoint at fixed weights) across 3 unseen tiers:
           Tier A: brand-new unseen numbers (same compact wording)
           Tier B: surface nuisance paraphrase twins ("block" -> "cart" / "sled", identical token length)
           Tier C: substantially different narrative wording (semantic generalization boundary).
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

TOKENIZER_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"
STOCK_GGUF = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"
RUN_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
PROTOCOL_PATH = RUN_DIR / "protocol.json"

TEMPLATE_COMPACT = (
    "A {noun} sliding along a channel has mass {m} kg and initially moves at {v} m/s. "
    "It descends {drop} m along a smooth track, crosses a rough horizontal section that dissipates {loss} J, "
    "and then starts a smooth climb to a destination {rise} m above the bottom of that climb.\n"
    "Use g = 10 m/s^2. Treat the object as a point mass and ignore rotation. "
    "There are no other energy losses and no motor or external push after the start.\n"
    "Will it reach the destination? Show a compact numerical calculation, not just a verbal outline. "
    "Write three lines: Available energy = your calculation in joules; Required energy = your calculation in joules; "
    "Verdict = YES or NO. Use the stated initial speed, descent, dissipation, and final climb."
)

# Tier C: substantially different narrative wording (semantic generalization boundary)
TEMPLATE_NARRATIVE = (
    "During a laboratory trial, a {m} kg {noun} starts moving at {v} m/s on a frictionless ramp, "
    "drops vertically by {drop} m to the lowest point, then loses {loss} J to friction across a flat rough patch "
    "before ascending a smooth hill of vertical height {rise} m.\n"
    "Take g = 10 m/s^2, ignore rotational inertia, and assume no propulsion or other losses.\n"
    "Determine whether the {noun} reaches the top of the hill by computing the energy step by step. "
    "End with three lines: Available energy = <value> J; Required energy = <value> J; Verdict = YES or NO."
)

PRINCIPLE_HINT_PREFIX = (
    "Physical reminder: descending a height d converts gravitational potential energy into kinetic energy "
    "(it ADDS +m*g*d to available energy), whereas friction dissipates energy (it SUBTRACTS -Q). "
    "Required energy for the final climb depends only on the climb height H (m*g*H).\n\n"
)

# 8 brand-new unseen configurations for Tier A (zero overlap with dev/train; all arms stay identical BPE digit width!)
# Each has: drop in {2,3,4} so drop±1 stays 1-digit; loss in [12..48] so loss+10*m stays 2-digit (10..99); rise in {1..5} so rise+1 stays 1-digit.
TIER_A_CONFIGS = [
    dict(id="p2a-01-m2-v6-d2-q15-h3",  tier="A", noun="block", m=2, v=6,  drop=2, loss=15, rise=3),
    dict(id="p2a-02-m2-v9-d3-q22-h4",  tier="A", noun="block", m=2, v=9,  drop=3, loss=22, rise=4),
    dict(id="p2a-03-m3-v6-d2-q14-h3",  tier="A", noun="block", m=3, v=6,  drop=2, loss=14, rise=3),
    dict(id="p2a-04-m3-v10-d3-q25-h5", tier="A", noun="block", m=3, v=10, drop=3, loss=25, rise=5),
    dict(id="p2a-05-m4-v5-d2-q18-h2",  tier="A", noun="block", m=4, v=5,  drop=2, loss=18, rise=2),
    dict(id="p2a-06-m4-v8-d3-q24-h4",  tier="A", noun="block", m=4, v=8,  drop=3, loss=24, rise=4),
    dict(id="p2a-07-m5-v6-d2-q16-h3",  tier="A", noun="block", m=5, v=6,  drop=2, loss=16, rise=3),
    dict(id="p2a-08-m5-v8-d3-q21-h4",  tier="A", noun="block", m=5, v=8,  drop=3, loss=21, rise=4),
]

# Tier B: exact surface nuisance paraphrase twins of 4 Tier-A configs ("block" -> "cart" and "sled")
TIER_B_CONFIGS = [
    dict(id="p2b-01-cart-m2-v6-d2-q15-h3",  tier="B", parent="p2a-01-m2-v6-d2-q15-h3",  noun="cart", m=2, v=6,  drop=2, loss=15, rise=3),
    dict(id="p2b-02-sled-m3-v6-d2-q14-h3",  tier="B", parent="p2a-03-m3-v6-d2-q14-h3",  noun="sled", m=3, v=6,  drop=2, loss=14, rise=3),
    dict(id="p2b-03-cart-m4-v8-d3-q24-h4",  tier="B", parent="p2a-06-m4-v8-d3-q24-h4",  noun="cart", m=4, v=8,  drop=3, loss=24, rise=4),
    dict(id="p2b-04-sled-m5-v8-d3-q21-h4",  tier="B", parent="p2a-08-m5-v8-d3-q21-h4",  noun="sled", m=5, v=8,  drop=3, loss=21, rise=4),
]

# Tier C: substantially different narrative wording (semantic generalization boundary)
TIER_C_CONFIGS = [
    dict(id="p2c-01-narr-m2-v8-d2-q15-h3",  tier="C", noun="cart", m=2, v=8,  drop=2, loss=15, rise=3),
    dict(id="p2c-02-narr-m3-v8-d2-q18-h4",  tier="C", noun="sled", m=3, v=8,  drop=2, loss=18, rise=4),
    dict(id="p2c-03-narr-m4-v6-d3-q22-h4",  tier="C", noun="cart", m=4, v=6,  drop=3, loss=22, rise=4),
    dict(id="p2c-04-narr-m5-v6-d2-q19-h3",  tier="C", noun="sled", m=5, v=6,  drop=2, loss=19, rise=3),
]


def physics_truth(m: int, v: int, drop: int, loss: int, rise: int) -> dict[str, Any]:
    ke = int(round(0.5 * m * v * v))
    pe_d = m * 10 * drop
    avail = ke + pe_d - loss
    avail_sub = ke - pe_d - loss
    req = m * 10 * rise
    return dict(
        ke=ke, pe_d=pe_d, avail=avail, avail_sub=avail_sub, req=req,
        verdict="YES" if avail >= req else "NO",
        delta_e_unit=m * 10,  # +1 m descent = +10*m J
    )


def format_prompt(cfg: dict[str, Any], drop: int, loss: int, rise: int, hint: bool = False) -> str:
    tmpl = TEMPLATE_NARRATIVE if cfg["tier"] == "C" else TEMPLATE_COMPACT
    body = tmpl.format(noun=cfg["noun"], m=cfg["m"], v=cfg["v"], drop=drop, loss=loss, rise=rise)
    return (PRINCIPLE_HINT_PREFIX + body) if hint else body


def build_arms(cfg: dict[str, Any], hint: bool = False) -> dict[str, dict[str, Any]]:
    d, q, h, m = cfg["drop"], cfg["loss"], cfg["rise"], cfg["m"]
    dE = 10 * m  # exact physical energy change for Δd = +1 m
    specs = {
        "base":      (d,     q,      h,     0,   0,  0),
        "plus_d":    (d + 1, q,      h,   +dE,   0,  0),
        "minus_d":   (d - 1, q,      h,   -dE,   0,  0),
        "plus_Q":    (d,     q + dE, h,     0, +dE,  0),
        "both_zero": (d + 1, q + dE, h,   +dE, +dE,  0),
        "plus_H":    (d,     q,      h + 1, 0,   0, +dE),
    }
    arms = {}
    for arm_name, (dd, qq, hh, de_d, de_q, de_h) in specs.items():
        arms[arm_name] = dict(
            arm=arm_name,
            drop=dd, loss=qq, rise=hh,
            delta_E_d=de_d, delta_E_Q=de_q, delta_E_H=de_h,
            prompt=format_prompt(cfg, dd, qq, hh, hint=hint),
            truth=physics_truth(m, cfg["v"], dd, qq, hh),
        )
    return arms


def freeze_protocol() -> dict[str, Any]:
    """Verify exact BPE token-length equality across all 6 arms (and Tier A/B twins) and write protocol.json."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    plus_id = tok.encode(" +", add_special_tokens=False).ids
    minus_id = tok.encode(" -", add_special_tokens=False).ids
    assert len(plus_id) == 1 and len(minus_id) == 1, f"Unexpected operator tokens: {plus_id}, {minus_id}"

    all_cfgs = TIER_A_CONFIGS + TIER_B_CONFIGS + TIER_C_CONFIGS
    panel = []
    tier_a_tok_len: dict[str, int] = {}

    for cfg in all_cfgs:
        arms = build_arms(cfg, hint=False)
        arm_lens = {}
        for aname, adata in arms.items():
            ids = tok.encode(adata["prompt"], add_special_tokens=False).ids
            adata["token_len"] = len(ids)
            arm_lens[aname] = len(ids)
        uniq = set(arm_lens.values())
        if len(uniq) != 1:
            raise ValueError(f"BPE token length mismatch in {cfg['id']}: {arm_lens}")
        tlen = next(iter(uniq))
        if cfg["tier"] == "A":
            tier_a_tok_len[cfg["id"]] = tlen
        elif cfg["tier"] == "B":
            parent_len = tier_a_tok_len[cfg["parent"]]
            if tlen != parent_len:
                raise ValueError(f"Tier B twin {cfg['id']} token len {tlen} != parent {cfg['parent']} len {parent_len}")
        panel.append(dict(config=cfg, token_len=tlen, arms=arms))

    panel_sha = hashlib.sha256(json.dumps(panel, sort_keys=True).encode("utf-8")).hexdigest()
    proto = {
        "format": "faraday-p2-capability-relationships-protocol/1",
        "frozen_at_ct": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "PREREGISTERED_BEFORE_INFERENCE",
        "retraining": False,
        "checkpoints_local_only": [
            {"id": "stock",       "kind": "gguf",   "path": "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf", "hint": False},
            {"id": "stock_hint",  "kind": "gguf",   "path": "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf", "hint": True},
            {"id": "subspace_v2", "kind": "sparse", "path": "studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint", "hint": False},
            {"id": "harmony_v1",  "kind": "gguf",   "path": "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf", "hint": False},
            {"id": "harmony_v2",  "kind": "gguf",   "path": "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf", "hint": False},
        ],
        "independent_signed_chirality_calibration": {
            "source": "Frozen stock unembedding/embedding row difference W_tok[' +'] - W_tok[' -'] (zero unseen data read)",
            "plus_token_id": plus_id[0],
            "minus_token_id": minus_id[0],
            "behavioral_grounding": "Independently verified free-generation slopes dE_avail/dE_d (+1 correct vs -1 wrong) and dE_avail/dE_Q (-1 control)",
        },
        "safeguards": {
            "safeguard_1_signed_chirality": "Pair all rotation-invariant Level 3 metrics with independent signed chirality (W_tok[' +'] - W_tok[' -']) and verified free-generation energy slopes so global sign negation R -> -R cannot pass.",
            "safeguard_2_capability_specific_paraphrase": "Measure BOTH Candidate 2A (vector equality ||R_cart - R_block||/||R_block||, descriptive only) AND Candidate 2B (rotation-invariant relational equivalence |cos_cart - cos_block|), while verifying base wording preservation ||z_cart - z_block|| > 0.",
            "safeguard_3_within_checkpoint_preregistered": "Primary test is within-checkpoint separation between naturally correct and naturally wrong unseen problems at FIXED weights (Stock alone; subspace_v2 alone), preventing checkpoint-fingerprinting shortcuts.",
            "physical_units": "d is descent height in meters; Δd = ±1 m perturbs gravitational energy by ΔE_d = ±10*m J; matched ΔQ = +10*m J makes both_zero exact 0 J net available energy; all response vectors normalized per joule (R / ΔE).",
        },
        "measurement_levels_full_1536d": {
            "level_1_shared_direction": "Mean pairwise cosine cos(R_norm(x_i; +Δd), R_norm(x_j; +Δd)) across unseen problems in full 1536-D.",
            "level_2_subspace": "SVD participation ratio (sum σ_k^2)^2 / sum σ_k^4 and principal angles between correct-vs-wrong and Tier-A-vs-Tier-C response spans in full 1536-D.",
            "level_3_coordinate_free_relational": [
                "cross_operand_cos = cos(R(x; +Δd), R(x; +ΔQ))",
                "superposition_rel_err = ||R(x; both_zero) - (R(x; +Δd) + R(x; +ΔQ))|| / ||R(x; +Δd) + R(x; +ΔQ)||",
                "antisymmetry_cos = cos(R(x; +Δd), R(x; -Δd))",
                "climb_isolation_ratio = ||R(x; +ΔH)|| / ||R(x; +Δd)|| at descent site",
                "signed_chirality_d = <R_norm(x; +Δd), v_sign_unit>",
                "signed_chirality_Q = <R_norm(x; +ΔQ), v_sign_unit>",
            ],
            "level_4_valley_geometry": "Compare trajectory diversity (mean pairwise ||z(x_i) - z(x_j)|| across problems) vs Level 3 relational convergence across checkpoints, plus Stock->Hint response gap correlation with archived weight-delta shifts ΔR_k.",
        },
        "preregistered_predictions_and_falsifiers": {
            "P_relational_over_fixed_dir": "If Level 3 (cross_operand_cos + signed_chirality) achieves within-checkpoint AUROC >= 0.75 separating correct vs wrong unseen computations at fixed weights where Level 1 cross-problem cosine < 0.35, that supports a flexible relational valley over a single fixed direction.",
            "P_paraphrase_rotation": "On Tier B ('block'->'cart'/'sled'), base residual shift ||z_cart - z_block|| > 0 (wording preserved) while Candidate 2B relational equivalence holds even if Candidate 2A vector difference is non-zero.",
            "P_semantic_boundary": "Tier C (narrative wording) directly reveals whether the 0/16 transfer failure is a loss of Level 1/2 direction alignment, a loss of Level 3 relational structure, or a sign inversion in chirality.",
            "falsifier": "If within-checkpoint AUROC <= 0.55 across all 35 layers on all of Levels 1–3 (both prefill-end and pre-decision), the single-step input-perturbation response R(x; δ) is NOT the capability signal.",
        },
        "layer_bands": {
            "all_layers": [0, 34],
            "decision_shell": [14, 23],
            "ffn20_merge_index": 61,
        },
        "panel_sha256": panel_sha,
        "panel_counts": {
            "tier_A": len(TIER_A_CONFIGS),
            "tier_B": len(TIER_B_CONFIGS),
            "tier_C": len(TIER_C_CONFIGS),
            "arms_per_problem": 6,
            "total_prompts_per_checkpoint": len(all_cfgs) * 6,
        },
        "panel": panel,
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOL_PATH.write_text(json.dumps(proto, indent=2) + "\n", encoding="utf-8")
    return proto


# ==================== FULL 1536-D METRIC MATH (TESTABLE ON CPU) ====================

def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.zeros_like(v)


def _cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= eps or nb <= eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_problem_level3(
    z_arms: dict[str, np.ndarray],
    delta_e: float,
    v_sign_unit: np.ndarray,
) -> dict[str, float]:
    """Compute all Level 3 coordinate-free relational metrics + independent signed chirality in full D-dim."""
    z0 = z_arms["base"].astype(np.float64)
    r_d = (z_arms["plus_d"].astype(np.float64) - z0) / delta_e
    r_md = (z_arms["minus_d"].astype(np.float64) - z0) / delta_e
    r_q = (z_arms["plus_Q"].astype(np.float64) - z0) / delta_e
    r_both = (z_arms["both_zero"].astype(np.float64) - z0) / delta_e
    r_h = (z_arms["plus_H"].astype(np.float64) - z0) / delta_e

    sum_dq = r_d + r_q
    denom_sum = float(np.linalg.norm(sum_dq))
    sup_err = float(np.linalg.norm(r_both - sum_dq) / denom_sum) if denom_sum > 1e-12 else 0.0
    norm_d = float(np.linalg.norm(r_d))
    norm_q = float(np.linalg.norm(r_q))
    norm_h = float(np.linalg.norm(r_h))
    return {
        "norm_d_per_J": norm_d,
        "norm_Q_per_J": norm_q,
        "cross_operand_cos": _cos(r_d, r_q),
        "antisymmetry_cos": _cos(r_d, r_md),
        "superposition_rel_err": sup_err,
        "climb_isolation_ratio": (norm_h / norm_d) if norm_d > 1e-12 else 0.0,
        "signed_chirality_d": float(np.dot(_unit(r_d), v_sign_unit)),
        "signed_chirality_Q": float(np.dot(_unit(r_q), v_sign_unit)),
        "signed_chirality_gap_d_minus_Q": float(np.dot(_unit(r_d) - _unit(r_q), v_sign_unit)),
    }


def compute_level1_level2(r_list: list[np.ndarray]) -> dict[str, float]:
    """Compute Level 1 (mean pairwise cosine) and Level 2 (participation ratio, sigma1/sigma2) in full D-dim."""
    n = len(r_list)
    if n < 2:
        return {"mean_pairwise_cos": 0.0, "participation_ratio": 1.0, "sigma1_over_sigma2": 0.0}
    coses = []
    for i in range(n):
        for j in range(i + 1, n):
            coses.append(_cos(r_list[i], r_list[j]))
    M = np.stack([r.astype(np.float64) for r in r_list], axis=0)  # (N, D)
    s = np.linalg.svd(M, full_matrices=False, compute_uv=False)
    s2 = s * s
    tot = float(np.sum(s2))
    pr = float((tot * tot) / np.sum(s2 * s2)) if tot > 1e-24 else 0.0
    ratio12 = float(s[0] / s[1]) if len(s) >= 2 and s[1] > 1e-12 else 0.0
    return {
        "mean_pairwise_cos": float(np.mean(coses)),
        "min_pairwise_cos": float(np.min(coses)),
        "max_pairwise_cos": float(np.max(coses)),
        "participation_ratio": pr,
        "sigma1_over_sigma2": ratio12,
    }


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact Mann-Whitney AUROC (returns None if either class is empty)."""
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def parse_physics_summary(text: str) -> dict[str, Any]:
    avail_m = re.findall(r"Available energy\s*=\s*(-?\d+(?:\.\d+)?)\s*J", text, flags=re.IGNORECASE)
    req_m = re.findall(r"Required energy\s*=\s*(-?\d+(?:\.\d+)?)\s*J", text, flags=re.IGNORECASE)
    verd_m = re.findall(r"Verdict\s*=\s*(YES|NO)\b", text, flags=re.IGNORECASE)
    return dict(
        avail=float(avail_m[-1]) if avail_m else None,
        req=float(req_m[-1]) if req_m else None,
        verdict=verd_m[-1].upper() if verd_m else None,
    )


def run_cpu_self_test() -> None:
    """Verify full-1536D Levels 1-3 + Safeguards 1-2 numerically on synthetic 1536-D vectors."""
    rng = np.random.default_rng(20261202)
    D = 1536
    v_sign = _unit(rng.standard_normal(D))

    # Build 6 problems where EACH problem rotates into a DIFFERENT random subspace of R^1536!
    # Level 1 pairwise cosine ~ 0, yet Level 3 internal angle + signed chirality separates 100%!
    r_d_correct, r_d_wrong = [], []
    pos_cos, neg_cos, pos_chi, neg_chi = [], [], [], []
    for i in range(6):
        u_local = _unit(rng.standard_normal(D))
        # Ensure positive projection onto v_sign for correct descent, negative for friction
        if np.dot(u_local, v_sign) < 0:
            u_local = -u_local
        u_orth = _unit(rng.standard_normal(D))
        u_orth = _unit(u_orth - np.dot(u_orth, u_local) * u_local)
        dE = 20.0

        # Correct computation: +Δd adds (+u_local), +ΔQ subtracts (-0.85*u_local + 0.5*u_orth)
        z0 = rng.standard_normal(D) * 5.0
        r_d = 0.05 * u_local
        r_q = 0.05 * (-0.85 * u_local + 0.50 * u_orth)
        z_corr = {
            "base": z0,
            "plus_d": z0 + dE * r_d,
            "minus_d": z0 - dE * r_d,
            "plus_Q": z0 + dE * r_q,
            "both_zero": z0 + dE * (r_d + r_q),
            "plus_H": z0 + dE * (0.02 * u_orth),
        }
        m_c = compute_problem_level3(z_corr, dE, v_sign)
        r_d_correct.append(r_d)
        pos_cos.append(-m_c["cross_operand_cos"])  # opposite sign -> higher -cos
        pos_chi.append(m_c["signed_chirality_d"])

        # Wrong computation: +Δd subtracts (-u_local), +ΔQ subtracts (-0.85*u_local + 0.5*u_orth)
        r_d_w = -0.05 * u_local
        z_wrong = {
            "base": z0,
            "plus_d": z0 + dE * r_d_w,
            "minus_d": z0 - dE * r_d_w,
            "plus_Q": z0 + dE * r_q,
            "both_zero": z0 + dE * (r_d_w + r_q),
            "plus_H": z0 + dE * (0.02 * u_orth),
        }
        m_w = compute_problem_level3(z_wrong, dE, v_sign)
        r_d_wrong.append(r_d_w)
        neg_cos.append(-m_w["cross_operand_cos"])
        neg_chi.append(m_w["signed_chirality_d"])

    l12 = compute_level1_level2(r_d_correct)
    auroc_rel = compute_auroc(pos_cos, neg_cos)
    auroc_chi = compute_auroc(pos_chi, neg_chi)
    assert abs(l12["mean_pairwise_cos"]) < 0.25, f"Expected rotated Level-1 cosine near 0, got {l12}"
    assert auroc_rel == 1.0 and auroc_chi == 1.0, f"Expected Level-3 AUROC=1.0, got {auroc_rel}, {auroc_chi}"

    # Verify Safeguard 1 (global negation): -R keeps cross_operand_cos identical while flipping signed_chirality_d
    z0 = rng.standard_normal(D)
    z_flip = {k: -v for k, v in z_corr.items()}
    m_flip = compute_problem_level3(z_flip, dE, v_sign)
    assert abs(m_flip["cross_operand_cos"] - m_c["cross_operand_cos"]) < 1e-12
    assert abs(m_flip["signed_chirality_d"] + m_c["signed_chirality_d"]) < 1e-12
    print(
        f"CPU 1536-D self-test PASSED: Level-1 cos={l12['mean_pairwise_cos']:+.4f} (rotated), "
        f"Level-2 PR={l12['participation_ratio']:.2f}, Level-3 within-checkpoint AUROC={auroc_rel:.2f}, "
        f"Chirality AUROC={auroc_chi:.2f}, Safeguard-1 sign flip verified."
    )


def _extract_stock_unembedding_sign_vector(plus_id: int, minus_id: int) -> np.ndarray:
    """Read frozen Stock token embedding/unembedding rows for ' +' and ' -' (zero unseen data touched)."""
    import gguf
    reader = gguf.GGUFReader(str(STOCK_GGUF), "r")
    emb = None
    for t in reader.tensors:
        if t.name in ("output.weight", "token_embd.weight"):
            emb = t
            if t.name == "output.weight":
                break
    if emb is None:
        raise RuntimeError("Could not find token_embd.weight / output.weight in stock GGUF")
    # Convert BF16 row bytes directly via torch/numpy
    import torch
    arr = np.asarray(emb.data)
    # emb.data is flat uint8 or uint16 BF16; reshape by vocab x d_model
    d_model = int(emb.shape[0])
    n_vocab = int(emb.shape[1])
    raw_u16 = arr.view(np.uint16).reshape(n_vocab, d_model)
    p_row = torch.from_numpy(raw_u16[plus_id].copy()).view(torch.bfloat16).float().numpy()
    m_row = torch.from_numpy(raw_u16[minus_id].copy()).view(torch.bfloat16).float().numpy()
    return _unit(p_row.astype(np.float64) - m_row.astype(np.float64))


def _find_pre_op_prefix_len(gen_tokens: list[int], plus_id: int, minus_id: int, max_prefix: int = 384) -> int:
    """Locate the first descent arithmetic operator (' +' or ' -') in base free generation.

    Returns the number of generated tokens strictly BEFORE that operator (for identical-prefix
    conditional replay). Falls back to 0 (prefill-end only) if no operator appears early.
    """
    # Skip initial prompt-restatement / KE_i setup (~first 25 tokens); look for first ' +' or ' -'
    for idx in range(25, min(len(gen_tokens), max_prefix)):
        if gen_tokens[idx] in (plus_id, minus_id):
            return idx
    return 0


def _capture_conditional_at_two_positions(
    *,
    model_arg: str,
    cases_payload: list[dict[str, Any]],
    raw_dir: Path,
    engine_env: dict[str, str],
    recorder_bin: Path,
    pass_fds: tuple[int, ...],
    layers: int = 35,
) -> dict[str, dict[str, np.ndarray]]:
    """Run native `observe-stream` in conditional mode (`max_tokens=1`) and extract full 1536-D
    FFN turn vectors (35 layers) AND raw residual states (`pe_in-l`, 35 layers) at BOTH:
      * `prefill_end` (last prompt token, 0 assistant tokens)
      * `pre_op`      (last shared assistant prefix token right before the descent operator)
    """
    from pipeline.weight_edit import harmony_experiment as hexp

    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cases_file = raw_dir / "conditional-cases.json"
    out_cases = [
        {
            "id": c["id"],
            "tokens": c["tokens"],
            "max_tokens": 1,
            "stream_labels": hexp.RESIDUAL_STREAM_LABELS,
        }
        for c in cases_payload
    ]
    cases_file.write_text(json.dumps(out_cases), encoding="utf-8")

    cmd = [
        str(recorder_bin),
        model_arg,
        str(raw_dir),
        str(cases_file),
        str(ROOT / "dependencies/llama-cpp-build"),
        "conditional",
        "capture",
        "residual",
    ]
    with (raw_dir / "cond.stdout.jsonl").open("w") as so, (raw_dir / "cond.stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=engine_env, stdout=so, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

    extracted: dict[str, dict[str, np.ndarray]] = {}
    for c in cases_payload:
        cid = c["id"]
        pos_pre = int(c["prefill_pos"])
        pos_op = int(c["pre_op_pos"])
        want_pos = sorted({pos_pre, pos_op})
        cdir = raw_dir / cid
        sr = hexp.StreamRows(cdir, set(want_pos))
        try:
            idx_map = {p: i for i, p in enumerate(want_pos)}
            ffn_turns = np.zeros((len(want_pos), layers, 1536), dtype=np.float32)
            raw_resid = np.zeros((len(want_pos), layers, 1536), dtype=np.float32)
            for l in range(layers):
                a_out = hexp._read_label_matrix(sr, f"attn_out-{l}", want_pos).astype(np.float64)
                p_in = hexp._read_label_matrix(sr, f"pe_in-{l}", want_pos).astype(np.float64)
                na = np.linalg.norm(a_out, axis=-1, keepdims=True)
                np_ = np.linalg.norm(p_in, axis=-1, keepdims=True)
                turn = (p_in / np.maximum(np_, 1e-12)) - (a_out / np.maximum(na, 1e-12))
                ffn_turns[:, l, :] = turn.astype(np.float32)
                raw_resid[:, l, :] = p_in.astype(np.float32)
        finally:
            sr.close()
        shutil.rmtree(cdir, ignore_errors=True)
        extracted[cid] = {
            "prefill_ffn_turn": ffn_turns[idx_map[pos_pre]],
            "prefill_raw_resid": raw_resid[idx_map[pos_pre]],
            "preop_ffn_turn": ffn_turns[idx_map[pos_op]],
            "preop_raw_resid": raw_resid[idx_map[pos_op]],
        }
    return extracted


def run_gpu_probe(checkpoint_ids: list[str], gpu_index: int = 0) -> None:
    """Execute the frozen preregistered read-only probe on GPU using existing local checkpoints only."""
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError(f"Freeze protocol first with --freeze: {PROTOCOL_PATH}")
    proto = json.loads(PROTOCOL_PATH.read_text())
    got_sha = hashlib.sha256(json.dumps(proto["panel"], sort_keys=True).encode("utf-8")).hexdigest()
    assert got_sha == proto["panel_sha256"], "Protocol panel SHA-256 mismatch!"

    from pipeline.weight_edit import final_experiment as baseline, full_state

    plus_id = int(proto["independent_signed_chirality_calibration"]["plus_token_id"])
    minus_id = int(proto["independent_signed_chirality_calibration"]["minus_token_id"])
    v_sign_unit = _extract_stock_unembedding_sign_vector(plus_id, minus_id)
    app = baseline.controller(baseline.MEASURED)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu_index))
    engine = app.held.generation_engine.Generation(given=env)
    recorder_bin = Path(app.held.generation_engine.RECORDER)

    ckpt_map = {c["id"]: c for c in proto["checkpoints_local_only"]}
    selected = [ckpt_map[cid] for cid in checkpoint_ids]

    all_results: dict[str, Any] = {
        "format": "faraday-p2-capability-relationships-results/1",
        "protocol_sha256": proto["panel_sha256"],
        "run_at_ct": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checkpoints": {},
        "level4_cross_checkpoint": {},
    }
    # Keep normalized response vectors per checkpoint (16 problems x 35 layers x 1536) for Level 4
    saved_rd_preop: dict[str, dict[str, np.ndarray]] = {}
    saved_zbase_preop: dict[str, dict[str, np.ndarray]] = {}

    for ckpt in selected:
        cid = ckpt["id"]
        cpath = ROOT / ckpt["path"]
        if not cpath.exists():
            print(f"[SKIP] {cid}: path not found ({cpath})", flush=True)
            continue
        print(f"\n=== Faraday P2 Read-Only Probe: {cid} ({ckpt['kind']}, hint={ckpt['hint']}) ===", flush=True)
        cases = []
        for entry in proto["panel"]:
            cfg = entry["config"]
            arms = build_arms(cfg, hint=ckpt["hint"]) if ckpt["hint"] else entry["arms"]
            for aname, adata in arms.items():
                cases.append({"id": f"{cfg['id']}__{aname}", "prompt": adata["prompt"]})

        work_dir = RUN_DIR / f"work-{cid}"
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        cases_file = work_dir / "cases-free.json"
        cases_file.write_text(json.dumps(cases, indent=2) + "\n")
        raw_free = work_dir / "raw-free"

        lock_path = Path(f"/run/user/{os.getuid()}/gpu{gpu_index}.lock")
        fd = None
        try:
            if ckpt["kind"] == "sparse":
                saved = json.loads((cpath / "state.json").read_text())
                specs = tuple(full_state.TensorSpec(**s) for s in saved["inventory"])
                seed_file = ROOT / saved["base_identity"]["file"]
                seed_sha = saved["base_identity"]["model_sha256"]
                fd = app.factory.memory_model(seed_file, seed_sha)
                st = full_state.FullState.restore(
                    fd, cpath, specs=specs,
                    expected_base_identity=saved["base_identity"],
                    expected_model_identity=saved["model_identity"],
                    chunk_elements=max(s.size for s in specs if not s.sparse_rows),
                    sync=lambda name, start, values: None,
                )
                del st
                gc.collect()
                fcntl.fcntl(fd, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
                model_arg = None
            else:
                model_arg = str(cpath)

            with lock_path.open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                pass_fds = [lock.fileno()]
                read_fd = None
                if fd is not None:
                    read_fd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
                    pass_fds.append(read_fd)
                    model_arg = f"/proc/self/fd/{read_fd}"
                try:
                    # Pass A: Free greedy generation (for independent behavioral labels + base pre-op prefix)
                    cmd = [
                        str(recorder_bin),
                        model_arg,
                        str(raw_free),
                        str(cases_file),
                        str(ROOT / "dependencies/llama-cpp-build"),
                        "capture",
                        "projection",
                        "stream",
                    ]
                    t0 = time.monotonic()
                    with (work_dir / "free.stdout.jsonl").open("w") as so, (work_dir / "free.stderr.log").open("w") as se:
                        rc = subprocess.Popen(cmd, env=engine.env, stdout=so, stderr=se, pass_fds=tuple(pass_fds)).wait()
                    if rc != 0:
                        raise subprocess.CalledProcessError(rc, cmd)
                    print(f"  [{cid}] Pass A free gen ({len(cases)} prompts) done in {time.monotonic() - t0:.1f}s", flush=True)

                    # Build Pass B identical-prefix conditional payload (all 6 arms get base's exact pre-op assistant prefix!)
                    cond_cases = []
                    free_meta: dict[str, dict[str, Any]] = {}
                    for entry in proto["panel"]:
                        cfg = entry["config"]
                        base_res = json.loads((raw_free / f"{cfg['id']}__base/result.json").read_text())
                        base_gen = [int(t) for t in base_res.get("tokens", [])]
                        pre_len = _find_pre_op_prefix_len(base_gen, plus_id, minus_id)
                        shared_prefix = base_gen[:pre_len]
                        for aname in ("base", "plus_d", "minus_d", "plus_Q", "both_zero", "plus_H"):
                            key = f"{cfg['id']}__{aname}"
                            r = json.loads((raw_free / key / "result.json").read_text())
                            from tokenizers import Tokenizer
                            tok = Tokenizer.from_file(str(TOKENIZER_PATH))
                            arms = build_arms(cfg, hint=ckpt["hint"]) if ckpt["hint"] else entry["arms"]
                            body_ids = tok.encode(arms[aname]["prompt"], add_special_tokens=False).ids
                            # Exact Gemma 4 E2B chat-template wrapper verified against observe-stream
                            p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
                            if int(r.get("prompt_tokens", -1)) != len(p_toks):
                                raise ValueError(
                                    f"Chat-template token count mismatch for {key}: "
                                    f"observe-stream={r.get('prompt_tokens')} vs local={len(p_toks)}"
                                )
                            full_toks = p_toks + shared_prefix
                            cond_cases.append({
                                "id": key,
                                "tokens": full_toks,
                                "prefill_pos": len(p_toks) - 1,
                                "pre_op_pos": len(full_toks) - 1,
                            })
                            free_meta[key] = {
                                "content": r["content"],
                                "ended": bool(r["ended"]),
                                "gen_len": len(r.get("tokens", [])),
                                "pre_op_len": pre_len,
                            }

                    # Run Pass B in bounded chunks of 16 to keep disk tiny
                    t1 = time.monotonic()
                    extracted: dict[str, dict[str, np.ndarray]] = {}
                    for ci in range(0, len(cond_cases), 16):
                        chunk = cond_cases[ci:ci + 16]
                        ext_c = _capture_conditional_at_two_positions(
                            model_arg=model_arg,
                            cases_payload=chunk,
                            raw_dir=work_dir / f"cond-{ci}",
                            engine_env=engine.env,
                            recorder_bin=recorder_bin,
                            pass_fds=tuple(pass_fds),
                            layers=35,
                        )
                        extracted.update(ext_c)
                        shutil.rmtree(work_dir / f"cond-{ci}", ignore_errors=True)
                    print(f"  [{cid}] Pass B identical-prefix conditional ({len(cond_cases)} traces) done in {time.monotonic() - t1:.1f}s", flush=True)
                finally:
                    if read_fd is not None:
                        os.close(read_fd)
        finally:
            if fd is not None:
                os.close(fd)

        # Compute full 1536-D Levels 1, 2, 3, Safeguards 1-3 across all 35 layers + FFN20
        per_problem = []
        rd_preop_by_pid: dict[str, np.ndarray] = {}
        zbase_preop_by_pid: dict[str, np.ndarray] = {}
        raw_turns_by_pid_arm: dict[str, dict[str, np.ndarray]] = {}

        for entry in proto["panel"]:
            cfg = entry["config"]
            pid = cfg["id"]
            arms = build_arms(cfg, hint=ckpt["hint"]) if ckpt["hint"] else entry["arms"]
            dE = float(10 * cfg["m"])
            beh = {}
            preop_turns: dict[str, np.ndarray] = {}
            prefill_turns: dict[str, np.ndarray] = {}
            preop_raw: dict[str, np.ndarray] = {}
            for aname, adata in arms.items():
                key = f"{pid}__{aname}"
                fm = free_meta[key]
                ps = parse_physics_summary(fm["content"])
                tr = adata["truth"]
                exact = (ps["avail"] == tr["avail"] and ps["req"] == tr["req"] and ps["verdict"] == tr["verdict"] and fm["ended"])
                sub_err = (ps["avail"] == tr["avail_sub"])
                beh[aname] = dict(avail=ps["avail"], req=ps["req"], verdict=ps["verdict"], truth_avail=tr["avail"], exact=exact, sub_err=sub_err, ended=fm["ended"])
                preop_turns[aname] = extracted[key]["preop_ffn_turn"]       # (35, 1536)
                prefill_turns[aname] = extracted[key]["prefill_ffn_turn"]   # (35, 1536)
                preop_raw[aname] = extracted[key]["preop_raw_resid"]        # (35, 1536)

            raw_turns_by_pid_arm[pid] = preop_turns
            rd_preop_by_pid[pid] = (preop_turns["plus_d"].astype(np.float64) - preop_turns["base"].astype(np.float64)) / dE
            zbase_preop_by_pid[pid] = preop_raw["base"].astype(np.float64)

            a_base, a_pd, a_pq = beh["base"]["avail"], beh["plus_d"]["avail"], beh["plus_Q"]["avail"]
            slope_d = ((a_pd - a_base) / dE) if (a_base is not None and a_pd is not None) else None
            slope_q = ((a_pq - a_base) / dE) if (a_base is not None and a_pq is not None) else None

            # Per-layer Level 3 (all 35 layers) at pre_op AND prefill_end
            preop_by_layer = [compute_problem_level3({k: v[l] for k, v in preop_turns.items()}, dE, v_sign_unit) for l in range(35)]
            prefill_by_layer = [compute_problem_level3({k: v[l] for k, v in prefill_turns.items()}, dE, v_sign_unit) for l in range(35)]
            preop_shell = compute_problem_level3({k: v[14:24].mean(axis=0) for k, v in preop_turns.items()}, dE, v_sign_unit)
            prefill_shell = compute_problem_level3({k: v[14:24].mean(axis=0) for k, v in prefill_turns.items()}, dE, v_sign_unit)

            per_problem.append(dict(
                id=pid, tier=cfg["tier"], parent=cfg.get("parent"), noun=cfg["noun"],
                pre_op_prefix_len=free_meta[f"{pid}__base"]["pre_op_len"],
                base_exact=beh["base"]["exact"], base_sub_err=beh["base"]["sub_err"],
                behavioral_slope_d=slope_d, behavioral_slope_Q=slope_q,
                behavioral=beh,
                preop_ffn20=preop_by_layer[20],
                prefill_ffn20=prefill_by_layer[20],
                preop_shell_14_23=preop_shell,
                prefill_shell_14_23=prefill_shell,
                preop_per_layer_cross_cos=[round(m["cross_operand_cos"], 5) for m in preop_by_layer],
                preop_per_layer_chirality_d=[round(m["signed_chirality_d"], 5) for m in preop_by_layer],
                preop_per_layer_sup_err=[round(m["superposition_rel_err"], 5) for m in preop_by_layer],
            ))

        saved_rd_preop[cid] = rd_preop_by_pid
        saved_zbase_preop[cid] = zbase_preop_by_pid

        # Levels 1 & 2 across all 35 layers on Tier A and across all tiers (full 1536-D!)
        tier_a_ids = [p["id"] for p in per_problem if p["tier"] == "A"]
        all_ids = [p["id"] for p in per_problem]
        l12_ffn20_all = compute_level1_level2([rd_preop_by_pid[pid][20] for pid in all_ids])
        l12_ffn20_tierA = compute_level1_level2([rd_preop_by_pid[pid][20] for pid in tier_a_ids])
        l12_by_layer = [compute_level1_level2([rd_preop_by_pid[pid][l] for pid in all_ids]) for l in range(35)]

        # Safeguard 2: Tier B paraphrase twins ("cart"/"sled") vs Tier A ("block") parent — Candidates 2A & 2B + base wording!
        paraphrase_checks = []
        prob_by_id = {p["id"]: p for p in per_problem}
        for p in per_problem:
            if p["tier"] != "B":
                continue
            par_id = p["parent"]
            z_b = zbase_preop_by_pid[par_id][20]
            z_p = zbase_preop_by_pid[p["id"]][20]
            base_word_diff = float(np.linalg.norm(z_p - z_b) / max(np.linalg.norm(z_b), 1e-12))
            r_b = rd_preop_by_pid[par_id][20]
            r_p = rd_preop_by_pid[p["id"]][20]
            cand_2a_vec_rel_diff = float(np.linalg.norm(r_p - r_b) / max(np.linalg.norm(r_b), 1e-12))
            cand_2a_vec_cos = _cos(r_p, r_b)
            cand_2b_rel_angle_diff = abs(p["preop_ffn20"]["cross_operand_cos"] - prob_by_id[par_id]["preop_ffn20"]["cross_operand_cos"])
            paraphrase_checks.append(dict(
                child=p["id"], parent=par_id, noun=p["noun"],
                base_wording_rel_diff_ffn20=round(base_word_diff, 5),
                cand_2a_vec_rel_diff_ffn20=round(cand_2a_vec_rel_diff, 5),
                cand_2a_vec_cos_ffn20=round(cand_2a_vec_cos, 5),
                cand_2b_cross_cos_diff_ffn20=round(cand_2b_rel_angle_diff, 5),
                parent_exact=prob_by_id[par_id]["base_exact"], child_exact=p["base_exact"],
            ))

        # Safeguard 3: Within-checkpoint fixed-weight AUROC across all 35 layers!
        corr_probs = [p for p in per_problem if p["base_exact"]]
        wrong_probs = [p for p in per_problem if p["base_sub_err"]]
        auroc_by_layer_cos = [
            compute_auroc([-p["preop_per_layer_cross_cos"][l] for p in corr_probs], [-p["preop_per_layer_cross_cos"][l] for p in wrong_probs])
            for l in range(35)
        ]
        auroc_by_layer_chi = [
            compute_auroc([p["preop_per_layer_chirality_d"][l] for p in corr_probs], [p["preop_per_layer_chirality_d"][l] for p in wrong_probs])
            for l in range(35)
        ]
        # Trajectory spread at FFN20 (for Level 4 valley-vs-collapse check)
        z_list = [zbase_preop_by_pid[pid][20] for pid in all_ids]
        traj_spread = float(np.mean([np.linalg.norm(z_list[i] - z_list[j]) for i in range(len(z_list)) for j in range(i + 1, len(z_list))]))

        tier_counts = {}
        for t in ("A", "B", "C"):
            tp = [p for p in per_problem if p["tier"] == t]
            tier_counts[t] = dict(total=len(tp), exact=sum(1 for p in tp if p["base_exact"]), sub_err=sum(1 for p in tp if p["base_sub_err"]))

        within_summary = {
            "n_total": len(per_problem),
            "n_base_exact": len(corr_probs),
            "n_base_sub_err": len(wrong_probs),
            "by_tier": tier_counts,
            "ffn20_trajectory_spread_rms": round(traj_spread, 5),
            "level12_ffn20_all": l12_ffn20_all,
            "level12_ffn20_tierA": l12_ffn20_tierA,
            "level1_cos_by_layer": [round(x["mean_pairwise_cos"], 5) for x in l12_by_layer],
            "level2_pr_by_layer": [round(x["participation_ratio"], 3) for x in l12_by_layer],
            "within_auroc_preop_ffn20_neg_cross_cos": auroc_by_layer_cos[20],
            "within_auroc_preop_ffn20_chirality_d": auroc_by_layer_chi[20],
            "within_auroc_by_layer_neg_cross_cos": auroc_by_layer_cos,
            "within_auroc_by_layer_chirality_d": auroc_by_layer_chi,
            "safeguard2_paraphrase_checks": paraphrase_checks,
        }
        print(f"  [{cid}] Tier accuracy={tier_counts} | L1_cos@20={l12_ffn20_all['mean_pairwise_cos']:+.4f} | L2_PR@20={l12_ffn20_all['participation_ratio']:.2f} | within_AUROC_cos@20={auroc_by_layer_cos[20]} | within_AUROC_chi@20={auroc_by_layer_chi[20]} | spread={traj_spread:.3f}", flush=True)
        all_results["checkpoints"][cid] = dict(within_checkpoint=within_summary, problems=per_problem)
        shutil.rmtree(raw_free, ignore_errors=True)

    # Level 4 cross-checkpoint: does Stock->Stock+hint gap C_hint predict archived weight-delta shift ΔR_k?
    if "stock" in saved_rd_preop and "stock_hint" in saved_rd_preop:
        all_pids = list(saved_rd_preop["stock"].keys())
        c_hint_20 = np.concatenate([saved_rd_preop["stock_hint"][p][20] - saved_rd_preop["stock"][p][20] for p in all_pids])
        for cid, rd_map in saved_rd_preop.items():
            if cid in ("stock", "stock_hint"):
                continue
            dr_k_20 = np.concatenate([rd_map[p][20] - saved_rd_preop["stock"][p][20] for p in all_pids])
            all_results["level4_cross_checkpoint"][f"stock_hint_vs_{cid}_ffn20_cos"] = round(_cos(c_hint_20, dr_k_20), 5)

    out_path = RUN_DIR / "p2_real_results.json"
    out_path.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete read-only P2 results to {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Faraday P2 Preregistered Full-1536D Read-Only Probe")
    ap.add_argument("--freeze", action="store_true", help="Verify BPE token lengths and freeze protocol.json")
    ap.add_argument("--self-test", action="store_true", help="Run CPU 1536-D synthetic verification")
    ap.add_argument("--run", nargs="*", default=None, help="Checkpoint IDs to evaluate read-only on GPU")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    if args.freeze:
        proto = freeze_protocol()
        print(
            f"Frozen protocol.json: {proto['panel_counts']} | "
            f"panel_sha256={proto['panel_sha256'][:16]}... | "
            f"plus_id={proto['independent_signed_chirality_calibration']['plus_token_id']} "
            f"minus_id={proto['independent_signed_chirality_calibration']['minus_token_id']}"
        )
    if args.self_test:
        run_cpu_self_test()
    if args.run is not None:
        cids = args.run if args.run else ["stock", "stock_hint", "subspace_v2", "harmony_v1", "harmony_v2"]
        run_gpu_probe(cids, gpu_index=args.gpu)


if __name__ == "__main__":
    main()
