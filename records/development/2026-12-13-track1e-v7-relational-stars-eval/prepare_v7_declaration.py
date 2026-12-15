#!/usr/bin/env python3
"""Generate prospective declaration.json for Front 2 (layerwise-harmony-clean60-v7-69core-relational-stars)
after Track I-D (v6) completes and determines the empirical clean_bg_anchor_mode choice."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V6_DECL = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz/declaration.json"
V7_RUN = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v7-69core-relational-stars"
STAR_MANIFEST_REL = "records/development/2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json"
ELI_REVIEW_REL = "records/retrospectives/2026-12-13-independent-harmony-69core-relational-stars-launch-review.md"


def sha256_file(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def build_v7_declaration(anchor_mode: str, track1d_note: str) -> dict:
    assert anchor_mode in ("stock_zero_deadzone", "stock_loo_deadzone"), anchor_mode
    v6 = json.loads(V6_DECL.read_text(encoding="utf-8"))

    star_manifest_sha = sha256_file(ROOT / STAR_MANIFEST_REL)
    reviewer_sha = sha256_file(ROOT / ELI_REVIEW_REL)
    stars_path_rel = "code/signal-trace/pipeline/weight_edit/layerwise_harmony_stars_path.py"
    stars_exp_rel = "code/signal-trace/pipeline/weight_edit/layerwise_harmony_stars_experiment.py"
    stars_path_sha = sha256_file(ROOT / stars_path_rel)
    stars_exp_sha = sha256_file(ROOT / stars_exp_rel)

    impl_map = {item["record"]: sha256_file(ROOT / item["record"]) for item in v6["implementation"]}
    impl_map[stars_path_rel] = stars_path_sha
    impl_map[stars_exp_rel] = stars_exp_sha
    impl_map[STAR_MANIFEST_REL] = star_manifest_sha
    implementation = [{"record": k, "sha256": impl_map[k]} for k in sorted(impl_map)]

    obs_map = {item["record"]: sha256_file(ROOT / item["record"]) for item in v6["observability"]["sources"]}
    obs_map[stars_path_rel] = stars_path_sha
    obs_map[stars_exp_rel] = stars_exp_sha
    obs_sources = [{"record": k, "sha256": obs_map[k]} for k in sorted(obs_map)]

    if anchor_mode == "stock_zero_deadzone":
        clean_dz_param = v6["parameters"]["clean_stock_deadzone_radii"]
        bg_dz_param = v6["parameters"]["bg_stock_deadzone_radii"]
        anchor_desc = "Pass-0 Stock-Anchored Zero-Dead-Zone (r_dz,c == 0.0, r_dz,bg == 0.0)"
    else:
        v5_decl = json.loads(
            (
                ROOT
                / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge/declaration.json"
            ).read_text(encoding="utf-8")
        )
        clean_dz_param = v5_decl["parameters"]["clean_stock_deadzone_radii"]
        bg_dz_param = v5_decl["parameters"]["bg_stock_deadzone_radii"]
        anchor_desc = "Pass-0 Stock-Anchored LOO Dead-Zone (r_dz,c = r_hull / sqrt(N_c), r_dz,bg = sqrt(V_bg / N_bg))"

    parameters = dict(v6["parameters"])
    parameters["clean_stock_deadzone_radii"] = clean_dz_param
    parameters["bg_stock_deadzone_radii"] = bg_dz_param
    parameters["kar_relational_star_unit_weight"] = {
        "value": "gamma_kar = 1.0, om_kar_rel = gamma_kar / (7 * N_{C,scope}) weighted by 1 / (2 * S_k) on 6 difference channels and 1 / S_k on 00_K level",
        "measured_from": "spec/lean/StockZeroDzAndReceiverStars.lean",
        "derivation": "Dimensionless natural-variance unit weighting (Lean Theorems t4-t6 and simulation_results.json front2_natural_unit_stars): across the 15 Half-0 C_clean templates (N_{C,Half0} = 15; 8 in Fold 0, 7 in Fold 1), each template contributes 6 difference-of-differences channels C_{e,delta}(W_k) = Delta_delta z_e(W_k) - Delta_delta z_e(W_0) normalized by two-endpoint clean difference variance 2 * S_k (Lean e2) plus 1 initial-KE level anchor z_{00_K}(W_k) - z_{00_K}(W_0) normalized by single-endpoint variance S_k, summing to gamma_kar = 1.0 natural trajectory unit with zero 1 / tr(J_s^T J_s) inverse-leverage blowup (0 borrowed constants).",
        "scales_with": "Clean Half-0 template count N_{C,scope}, 7 K/A/R relational channels per template, and per-block spotless clean LOO variance S_k.",
    }
    parameters["symbolic_relational_star_unit_weight"] = {
        "value": "gamma_sym = 1.0, om_sym_rel = (gamma_sym * gamma_emerge(k)) / (2 * N_{SymW,scope}) weighted by 1 / max(S_{sym,LOO}(k), 2 * S_k)",
        "measured_from": STAR_MANIFEST_REL,
        "derivation": "Dimensionless natural-variance unit weighting with parameter-free beyond-0a Welch F-ratio Wiener shrinkage gamma_emerge(k) = max(0, 1 - max(F_0a, 1.0) / F_k) computed strictly inside Full Half-0 (13W + 10C), Fold 0 (7W + 5C), and Fold 1 (6W + 5C) over intra-trajectory operational differences (z_fork - z_op2, z_op3 - z_op2) (Lean Theorems t4, t6, t7): cancels shared prompt/entity offsets coordinate-by-coordinate, abstains automatically (gamma_emerge == 0) where operational separation does not exceed untouched 0a, and normalizes by subset-isolated clean Symbolic LOO difference spread floored at 2 * S_k (0 borrowed constants).",
        "scales_with": "Half-0 wrong Symbolic trajectory count N_{SymW,scope}, beyond-0a Welch F-ratio shrinkage gamma_emerge(k), and clean Symbolic LOO operational difference spread.",
    }
    parameters["joint_drive_fisher_trace_ratios"] = {
        "value": "beta_eff = tr_drive / tr(J_c^T J_c), beta_bg_eff = tr_drive / tr(J_bg^T J_bg) where tr_drive = tr(J_w^T J_w) + gamma_kar * tr(J_kar^T J_kar) + gamma_sym * tr(J_sym^T J_sym)",
        "measured_from": "spec/lean/StockZeroDzAndReceiverStars.lean",
        "derivation": "Exact stacked-residual Hutchinson trace-ratio identity (Lean Theorem t6, K = 8 seeded Rademacher probes): stacking [r_w; sqrt(gamma_kar) r_kar; sqrt(gamma_sym) r_sym] automatically scales clean physics + clean symbolic (15 + 10 = 25 Half-0 clean sequences) and Prose-8 background Fisher metrics against the combined multi-objective drive Jacobian trace with zero manual multiplier.",
        "scales_with": "Per-block ratio of combined drive Jacobian Frobenius norm squared to clean and background Jacobian Frobenius norms squared.",
    }

    rule = dict(v6["rule"])
    rule["method"] = "layerwise-harmony/7"
    rule["objective_mode"] = f"equivariant_relational_stars_{anchor_mode}_fisher_69core"
    rule["clean_bg_anchor_mode"] = anchor_mode
    rule["relational_star_manifest"] = STAR_MANIFEST_REL
    rule["relational_star_manifest_sha256"] = star_manifest_sha
    rule["gamma_kar"] = 1.0
    rule["gamma_sym"] = 1.0
    rule["hutchinson_seed"] = 20261213
    rule["observable"] = (
        "Exact post-merge directional turn T_k(theta) = m_k/||m_k|| - h_k/||h_k|| and radial log-gain "
        "L_k(theta) = log||m_k|| - log||h_k|| across all 70 attention+FFN blocks on identical fixed conditional "
        "tokens across 5 Half-0 streams: Clean-60-v2 wrong (15), Clean-60-v2 spotless right (15), Prose-8 ordinary "
        "background (8), 15x9 = 135 Half-0 C_clean K/A/R receiver-perturbation prefixes, and 23 Half-0 Symbolic "
        "ordering trajectories (13 wrong + 10 clean)."
    )
    rule["objective"] = (
        f"Joint Equivariant Multi-Receiver & Cross-Domain Relational-Star 69-Core Harmony objective "
        f"J_stars(W_k) = ||r_w(W_k)||^2 + gamma_kar * ||r_kar(W_k)||^2 + gamma_sym * ||r_sym(W_k)||^2 "
        f"+ beta_eff * ||r_c^dz(W_k)||^2 + beta_bg_eff * ||r_bg^dz(W_k)||^2 over core69_output_only "
        f"({anchor_desc}): r_w is the wrong-only convex-hull + LOO resolution-ball manifold tube discrepancy; "
        f"r_kar enforces the 6 difference-of-differences K/A/R height-perturbation channels (drop->K, rise->K, "
        f"drop->R, rise->A climb_add, drop->A, rise->R) plus 00_K Stock level anchor across all 15 Half-0 C_clean "
        f"templates (r_kar(W_0) == 0 identically, Lean t4-t5); r_sym aligns Half-0 wrong Symbolic intra-trajectory "
        f"operational differences (fork - op2, op3 - op2) to subset-isolated clean Symbolic donor differences "
        f"gated by beyond-0a Welch F-ratio Wiener shrinkage (Lean t4, t7); and r_c^dz combines Clean-60-v2 Half-0 "
        f"clean steps with zero-radius Stock difference-of-differences anchoring on the 10 Half-0 clean Symbolic donors."
    )
    rule["solver"] = (
        "Causal layer-by-layer forward sweep (0a untouched Control C1 -> 0f -> 1a -> ... -> 34f) over the 69 "
        "disjoint 2D BF16 block-output matrices (core69_output_only) via Single-Answer-Floored Stacked-Drive "
        "Multi-Context Fisher Gauss-Newton PCG (J_drive^T J_drive + beta_eff * J_c^T J_c + beta_bg_eff * J_bg^T J_bg "
        "+ lam D_floor^-1) d = -g_stars (K=8 seeded Rademacher Hutchinson probes, strict template/answer-isolated "
        "2-fold CV across all 5 streams over ridge_grid=[0.1, 1.0, 10.0, 100.0], cg_iters=8, fast 0-ULP GPU BF16 "
        "preview, exact post-BF16 nonlinear descent line search, F64 BF16 error-feedback conservation, immediate "
        "5-stream causal forward propagation into block b+1, and fresh native observe-stream re-anchoring between passes)."
    )

    out_prefix = "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v7-69core-relational-stars"
    outputs = [
        out_prefix,
        f"{out_prefix}/baseline-bg",
        f"{out_prefix}/passes",
        f"{out_prefix}/working",
        f"{out_prefix}/harmony-targets-meta.json",
        f"{out_prefix}/observability",
        f"{out_prefix}/working/best.gguf",
        f"{out_prefix}/result.json",
        f"{out_prefix}/live-progress.json",
    ]

    decl = {
        "method_step": [5],
        "operation": "layerwise-harmony-stars-pass",
        "run_by": (
            f"weight-research peer: Front 2 Equivariant Multi-Receiver K/A/R & Cross-Domain Symbolic Relational-Star "
            f"69-Core Harmony v7 (layerwise-harmony/7, 0a -> 0f -> 1a -> ... -> 34f, 0a == 0.0 exact Control C1, "
            f"strict 1-variable addition of Half-0 equivariant K/A/R difference-of-differences + 00_K level stars "
            f"[gamma_kar=1.0, 15 Half-0 C_clean templates = 135 prefixes] and Half-0 Symbolic intra-trajectory "
            f"operational-difference stars [gamma_sym=1.0, 23 Half-0 Symbolic trajectories with 0a-subtracted Wiener "
            f"shrinkage] in natural variance units on top of clean_bg_anchor_mode={anchor_mode!r}, "
            f"tensor_scope='core69_output_only', ridge_grid=[0.1, 1.0, 10.0, 100.0], strict_fold_isolated_cv=True, "
            f"ZERO intact-wrong pinning, ZERO separate protection veto gates), derived from Lean 4 "
            f"StockZeroDzAndReceiverStars.lean Theorems t4-t7 (100 total kernel-audited 0-sorry theorems) and "
            f"952-path Four-Mate Receiver Readout (2026-12-13-four-mate-receiver-readout/README.md)."
        ),
        "model_sha256": v6["model_sha256"],
        "target_source": v6["target_source"],
        "hypothesis": (
            f"Adding explicit Half-0 equivariant multi-receiver K/A/R difference-of-differences + 00_K level stars "
            f"(r_kar, gamma_kar = 1.0, r_kar(W_0) == 0 identically across 15 Half-0 C_clean templates) and Half-0 "
            f"Symbolic intra-trajectory operational-difference stars (r_sym, gamma_sym = 1.0, gated by beyond-0a "
            f"Welch F-ratio Wiener shrinkage across 23 Half-0 Symbolic trajectories) in natural variance units on top "
            f"of clean_bg_anchor_mode={anchor_mode!r} (StockZeroDzAndReceiverStars.lean Theorems t4-t7) directly "
            f"constrains the incoming-residual X -> FFN20..26 multi-receiver cross-talk and K-level drift exposed by "
            f"the 952-path Four-Mate Receiver Readout while aligning shared operational differences across domains "
            f"\u2014 holding K/A/R cross-talk strictly calmer, lifting unseen Symbolic Half-1 pair accuracy above "
            f"single-domain physics Harmony (>= 4/12 complete pairs vs 1/12 Stock and 3/12 Track I-C) and Faraday P2 "
            f">= 10/16 with <= 1 climb_add while preserving >= +30% unseen Clean-60-v2 Half-1 identical-token tube "
            f"closure, 18/18 Ordinary-30, and 30/30 Conditional-30."
        ),
        "what_went_wrong_before": (
            f"(1) Single-domain trajectory tube training across Tracks I-A..I-C (and Track I-D: {track1d_note}) fits "
            f"only unperturbed Half-0 CoT states without observing how a weight edit changes the three competing "
            f"receiver responses (K: Initial kinetic energy =, A: Available energy =, R: Required energy =) under "
            f"(drop, rise) height perturbations. The 952-path Four-Mate Receiver Readout "
            f"(records/development/2026-12-13-four-mate-receiver-readout/README.md) proved that while shared prompt "
            f"memory (010) separates drop->A and rise->R at 22a..32a across all 7 checkpoints, the incoming residual X "
            f"through FFN20..26 overrides that separation at 70/70 merges via a coupled 01-corner regime shift at R "
            f"and 35x-45x larger K-level drift than height-edge shifts (driving A02 729->789->767 and B02 100+90=190). "
            f"(2) Simulator ablation front2_inv_trace_blown_stars proved that normalizing relational stars by inverse "
            f"Jacobian trace 1 / tr(J_s^T J_s) explodes early/token-local matrices where tr(J_s^T J_s) -> 0, whereas "
            f"natural clean LOO variance units (front2_natural_unit_stars) achieve 0.0049 receiver cross-talk (8x lower "
            f"than single-domain 0.0419) and +96.4% unseen symbolic star closure."
        ),
        "why_this_direction": (
            f"Direct test of the core Influence Organization hypothesis (Lean StockZeroDzAndReceiverStars.lean "
            f"Theorems t4-t7 + CapabilityRelationships.lean Theorems k1-k6b) building 1-variable forward from the "
            f"empirically evaluated anchor baseline ({anchor_mode}: {track1d_note}): instead of matching single-domain "
            f"state trajectories alone, train the shared 69-core sublayer-output influence organization simultaneously "
            f"on (a) Clean-60-v2 Half-0 diverging manifold-tube states r_w, (b) equivariant K/A/R difference-of-"
            f"differences + 00_K Stock level stars r_kar across the 15 Half-0 C_clean templates (r_kar(W_0) == 0 so "
            f"early prompt readers 1a..14a remain unblinded while edit-induced rise->A / drop->R / K-level cross-talk "
            f"is penalized), and (c) Half-0 Symbolic operational-difference stars r_sym (fork - op2, op3 - op2) with "
            f"0a-subtracted Wiener shrinkage and zero holdout access."
        ),
        "repeating_pattern_check": (
            "(1) Multi-receiver cross-talk and K-level drift under unperturbed CoT fitting (A02 00_K shift, B02 "
            "rise->A climb_add, and X-override of prompt-memory drop->A / rise->R separation across 70/70 merges in "
            "the 952-path Four-Mate Readout): addressed directly by r_kar's 6 difference-of-differences channels plus "
            "00_K Stock level anchor (Lean t5). (2) Inverse-leverage blowup on low-sensitivity blocks: prevented by "
            "natural clean LOO variance units (1/(2*S_k) and 1/S_k, zero 1/tr_s division) plus beyond-0a Welch F-ratio "
            "Wiener shrinkage on r_sym. (3) Sub-single-answer ridge amplification and PLE/inner-factor twist: prevented "
            "by holding tensor_scope='core69_output_only', ridge_grid=[0.1, 1.0, 10.0, 100.0], and strict 5-stream "
            "2-fold template/answer-isolated CV."
        ),
        "rule": rule,
        "parameters": parameters,
        "prediction": {
            "controls": (
                "(C1) Identical fixed Clean-60-v2 + background-anchor-8.json + half0_relational_star_manifest.json "
                "token histories verified by SHA-256 across all 38 + 135 + 23 = 196 Half-0 sequences AND exact "
                "untouched 0a (max |turn diff| <= 1e-5, max |gain diff| <= 1e-5) on every pass. (C2) Exact r_kar(W_0) "
                "== 0.0 and r_sym_clean(W_0) == 0.0 at Pass-1 initialization, 69/69 strictly disjoint Fold-0 and "
                "Fold-1 template/answer sets across all 5 streams, zero sub-0.1 ridge selections, zero Half-1 / "
                "Faraday P2 / DNA / reserved-40b access during fitting or stopping. (C3) Byte-exact preservation of "
                "all 532 non-core69 GGUF tensors, Lean (h3) F64 error-feedback conservation err < 1e-10, 0 NaN/Inf."
            ),
            "expected_observation": (
                "(P1) Multi-receiver K/A/R cross-talk stays bounded across passes (median kar_crosstalk_after_rms "
                "< 0.035) while unseen Clean-60-v2 Half-1 identical-token (Turn, Gain) tube excess closure exceeds "
                "+30% (word-conditioned permutation p <= 0.001) with >= 17/30 unseen Clean-60-v2 greedy completion. "
                "(P2) Cross-domain Symbolic unseen Half-1 complete-pair accuracy improves over Stock (1/12) and "
                "single-domain physics Harmony (3/12) to >= 4/12 complete pairs (>= 12/24 individual tasks) with zero "
                "Symbolic Half-1 access during fitting. (P3) Faraday P2 achieves >= 10/16 with <= 1 climb_add while "
                "preserving 18/18 Ordinary-30 and 30/30 Conditional-30."
            ),
            "failures_only": (
                "Report every pass distance_to_correct, distance_to_wrong, closed_pct, sq_closed_pct, "
                "inside_resolution count, control_0a_turn, read-only right/intact/prompt/bg RMS, "
                "median_kar_crosstalk_after_rms, median beta_eff and beta_bg_eff, dz_restoring_blocks, "
                "blocks_written, med/max dW/W, median trust_ratio_rho, and full post-run unseen Half-1 + Cross-90 "
                "exact unrounded numbers."
            ),
        },
        "would_weaken_it": (
            "If joint Half-0 K/A/R + Symbolic relational-star training in core69_output_only either (a) fails to "
            "lift unseen Symbolic Half-1 above single-domain physics Harmony (<= 3/12 pairs) and fails to reduce "
            "Faraday P2 climb_add / K-level errors (< 10/16 Faraday P2), OR (b) creates destructive gradient "
            "interference against Clean-60-v2 Half-1 tube closure (< +25% tube excess or < 15/30 unseen Clean-60-v2 "
            "greedy) or damages Ordinary-30 (< 18/18) / Conditional-30 (< 30/30) \u2014 showing sublayer-output "
            "projections alone cannot jointly align physics K/A/R receiver routing and cross-domain symbolic "
            "operational differences without upstream query/key receiver coordination."
        ),
        "implementation": implementation,
        "inputs": list(v6["inputs"]),
        "outputs": outputs,
        "program": {
            "record": stars_exp_rel,
            "sha256": stars_exp_sha,
        },
        "observability": {
            "format": "weight-patterns-observability/1",
            "entrypoint": "pipeline.weight_edit.layerwise_harmony_stars_experiment",
            "events": "observability/events.jsonl",
            "sources": obs_sources,
        },
        "whole_build_review": {
            "accepted": True,
            "status": "accepted_launch_review",
            "record": ELI_REVIEW_REL,
            "sha256": reviewer_sha,
        },
    }
    return decl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-mode", required=True, choices=["stock_zero_deadzone", "stock_loo_deadzone"])
    ap.add_argument("--track1d-note", required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    decl = build_v7_declaration(args.anchor_mode, args.track1d_note)
    text = json.dumps(decl, indent=1) + "\n"
    if args.write:
        V7_RUN.mkdir(parents=True, exist_ok=True)
        out = V7_RUN / "declaration.json"
        out.write_text(text, encoding="utf-8")
        print(f"Wrote {out} (sha256={sha256_file(out)})")
    else:
        print(f"Dry-run OK: {len(decl['implementation'])} implementation bindings, anchor={args.anchor_mode}")


if __name__ == "__main__":
    main()
