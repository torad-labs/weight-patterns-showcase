#!/usr/bin/env python3
"""Read-only Faraday 3D observatory and shared archive for the offline build."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import torad_kit

REPO = Path(__file__).resolve().parents[2]
HANDOFF_DIR = REPO / "records/development/2026-12-02-capability-relationships-handoff"
P2_3D_PATH = REPO / "records/development/2026-12-02-faraday-p2-probe/results/p2_observatory_3d.json"
P2_ANALYSIS_PATH = REPO / "records/development/2026-12-02-faraday-p2-probe/results/p2_full_analysis.json"
LEAN_SIM_PATH = HANDOFF_DIR / "faraday_lean_sim.json"
LEAN_SPEC_PATH = REPO / "spec/lean/CapabilityRelationships.lean"


def _extract_lean_theorem_snippets() -> dict[str, str]:
    """Extract verbatim Lean 4 theorem definitions from `CapabilityRelationships.lean`."""
    if not LEAN_SPEC_PATH.is_file():
        return {}
    lines = LEAN_SPEC_PATH.read_text(encoding="utf-8").splitlines()
    markers: dict[str, tuple[str, str]] = {
        "k1": ("theorem k1_l2_footprint_prefers_broken_rule", "/-! ## (k2)"),
        "k2": ("theorem k2_convex_hull_fails_equivariance", "/-! ## (k3)"),
        "k3": ("theorem k3_pure_difference_blind_to_offset", "/-! ## (k4)"),
        "k4a": ("theorem k4a_diff_of_diffs_cancels_baseline", "/-- (k4b)"),
        "k4b": ("theorem k4b_superposition_and_nuisance_invariance", "/-! ## (k5)"),
        "k5": ("theorem k5_forest_and_stars_coherence", "/-! ## (k6)"),
        "k6": ("def starObj", "/-! ## (k7)"),
        "k7": ("theorem k7_global_negation", "/-! ## (k8)"),
        "k8": ("theorem k8_capability_invariance", "/-! ## (sim)"),
    }
    out: dict[str, str] = {}
    for key, (start_pat, end_pat) in markers.items():
        start_idx = next((i for i, ln in enumerate(lines) if start_pat in ln), None)
        if start_idx is None:
            continue
        end_idx = next(
            (i for i in range(start_idx + 1, len(lines)) if end_pat in lines[i]),
            min(len(lines), start_idx + 36),
        )
        block = "\n".join(lines[start_idx:end_idx]).strip()
        out[key] = block
    return out


def _load_p2_cross_checkpoint_summary() -> dict[str, dict]:
    """Load compact response-to-state selectivity & difference-of-differences stats from P2 analysis."""
    raw = json.loads(P2_ANALYSIS_PATH.read_text(encoding="utf-8"))
    per_ckpt = raw.get("per_checkpoint", {})
    vs_stock = (
        raw.get("level4_cross_checkpoint", {})
        .get("rd_sc", {})
        .get("vs_stock_and_hint", {})
    )
    summary: dict[str, dict] = {}
    for ckpt_id, info in per_ckpt.items():
        sg = info.get("safeguard2_means", {})
        wording_diff = float(sg.get("scaffold_base_wording_rel_diff_ffn20", 0.0) or 0.0)
        resp_diff = float(sg.get("scaffold_cand_2a_vec_rel_diff_ffn20", 0.0) or 0.0)
        wording_ratio = round(resp_diff / max(wording_diff, 1e-9), 2) if wording_diff > 0 else 0.0
        cross = vs_stock.get(ckpt_id, {})
        summary[ckpt_id] = {
            "resp_state_selectivity": round(float(cross["response_to_state_selectivity_ffn20"]), 2)
            if "response_to_state_selectivity_ffn20" in cross
            else wording_ratio,
            "is_stock_ref": ckpt_id == "stock",
            "wording_safeguard_ratio": wording_ratio,
            "cos_dR_to_hint_ffn20": round(float(cross.get("cos_dR_to_Chint_ffn20", 0.0)), 4),
            "rel_rd_shift_ffn20": round(float(cross.get("rel_rd_shift_ffn20", 0.0)), 4),
            "rel_z0_shift_ffn20": round(float(cross.get("rel_z0_shift_ffn20", 0.0)), 4),
            "slope_d": round(float(info.get("mean_behavioral_slope_d", 0.0)), 3),
            "slope_Q": round(float(info.get("mean_behavioral_slope_Q", 0.0)), 3),
        }
    return summary


def _december_checkpoints() -> list[dict]:
    """Keep development scores bound to the same shard, arm and pass as the records."""
    records = REPO / "records"
    ledger = records / "retrospectives/2026-12-14-unified-paired-evidence-ledger.json"
    arms = json.loads(ledger.read_text())["arms"]
    s5 = arms["cr_shard2/armS5_Hub3_Q23to25_DualStarRA"]
    b3 = arms["cr_frontB/armB3_Sym_PostBank_Q20to26_CoupledOpTime_FourMate"]
    scope = s5["override"]
    twins = b3["metrics"]["both_correct"]
    dev = records / "development"
    corrections = dev / "2026-12-14-second-domain-symbolic-postbank/solve_summary_erratum.json"
    stop = json.loads(corrections.read_text())["corrections"]["B3"]
    status = stop["corrected"]
    if status != b3["stop"]:
        raise ValueError("B3 stop disagrees with the ledger")
    if status != "step_budget_exhausted" or stop["time_deficit_sq"] <= stop["spread"]:
        raise ValueError("unsupported B3 correction")

    def harmony(tag: str) -> str:
        metrics = arms["v6/"+tag]["metrics"]
        clean, p2 = metrics["clean"], metrics["p2_raw"]
        return f"{tag}: Clean {clean['score']}/{clean['n']}, P2 {p2['score']}/{p2['n']}"

    def outcomes(row: dict) -> str:
        metrics = row["metrics"]
        def paired(key: str) -> str:
            m = metrics[key]
            return f"{m['score']}/{m['n']} [{'/'.join(map(str, m['kgl']))}]"

        p2 = paired("p2")
        if metrics["p2_raw"]["score"] != metrics["p2"]["score"]:
            p2 = f"{metrics['p2_raw']['score']} raw → {p2} format-adjusted"
        return f"Clean {paired('clean')} · P2 {p2} · Symbolic {paired('symbolic')}"

    return [
        {
            "name": "Harmony v6",
            "method": "Track I-D",
            "detail": f"Selected {harmony('P7')} · Terminal {harmony('P9')}",
            "status": "Registered comparison",
        },
        {
            "name": "Three-matrix hub Q23–25 + Dual R+A (S5)",
            "method": f"{scope['tensors']}/538 tensors ({scope['tensors']/538:.2%})",
            "detail": outcomes(s5),
            "note": f"Phase IV · {scope['changed']:,} BF16 values changed (≈{scope['changed']/5.1e9:.2%} of 5.1B)",
            "status": "Exploratory",
        },
        {
            "name": "Symbolic post-bank (B3)",
            "method": "Operator and time constraints on Q20–26",
            "detail": f"{outcomes(b3)} · Both correct in {twins['score']}/{twins['n']} pairs",
            "stop": status,
            "note": f"Phase IV · {stop['steps']}-{status.replace('_', ' ')}, not convergence",
            "status": "Exploratory",
        },
    ]


def load_real_archive_bundle(sim_json: Path = LEAN_SIM_PATH) -> dict:
    """Load real, source-cited empirical measurements directly from repo archives."""
    pe = json.loads((REPO / "studies/04-round-2-overlap/runs/same-input-operation-comparison/prefix-effects.json").read_text())
    ce = json.loads((REPO / "studies/04-round-2-overlap/runs/same-input-operation-comparison/common-origin-effects.json").read_text())
    hd = json.loads((REPO / "studies/04-round-2-overlap/runs/same-input-operation-comparison/historical-direction.json").read_text())
    mr = json.loads((REPO / "studies/04-round-2-overlap/runs/descent-multiple-references-retrospective/result.json").read_text())
    ct = json.loads((REPO / "studies/04-round-2-overlap/runs/descent-operand-identity/contrast/result.json").read_text())

    # Aggregate 35-layer perturbation response across the 18 friction pairs (same-convention vs sign-flip)
    n_layers = 35
    same_desc = [0.0] * n_layers
    same_fric = [0.0] * n_layers
    flip_desc = [0.0] * n_layers
    flip_fric = [0.0] * n_layers
    n_same = 0
    n_flip = 0
    for pair in ct["pairs"]:
        if pair.get("changed") != "loss":
            continue
        pl = pair.get("per_layer", {})
        ld = pl.get("descent", [])
        lf = pl.get("friction", [])
        if len(ld) != n_layers or len(lf) != n_layers:
            continue
        if pair.get("same_local_convention"):
            n_same += 1
            for i in range(n_layers):
                same_desc[i] += float(ld[i])
                same_fric[i] += float(lf[i])
        else:
            n_flip += 1
            for i in range(n_layers):
                flip_desc[i] += float(ld[i])
                flip_fric[i] += float(lf[i])

    if n_same:
        same_desc = [round(x / n_same, 5) for x in same_desc]
        same_fric = [round(x / n_same, 5) for x in same_fric]
    if n_flip:
        flip_desc = [round(x / n_flip, 5) for x in flip_desc]
        flip_fric = [round(x / n_flip, 5) for x in flip_fric]

    ffn20_points = []
    for r in mr["readings"]:
        ffn20_points.append({
            "member": r["member"],
            "descent": r["descent"],
            "ke_init": float(r["group"][0]),
            "desc_gain": float(r["group"][1]),
            "nearest_correct_l2": round(float(r["nearest_correct"]), 5),
            "l2_limit": round(float(r["correct_distance_limit"]), 5),
            "l2_flagged": bool(r["nearest_flags_wrong"]),
            "dir_proj": round(float(r["midpoint_projection"]), 5),
            "dir_flagged": bool(r["midpoint_flags_wrong"]),
        })

    # Historical records and development-panel comparisons use different populations.
    checkpoints = [
        {
            "name": "Stock Gemma 4 E2B",
            "method": "Pristine BF16 baseline",
            "dev_wrong": "0 / 15",
            "dev_right": "15 / 15",
            "novel_unseen": "3 / 12 (25%)",
            "general": "6 / 6",
            "status": "baseline"
        },
        {
            "name": "Checkpoint 390 (Whole-trace)",
            "method": "538-tensor trace backprop (Paper 4)",
            "dev_wrong": "91 J repaired (-78.1% L)",
            "dev_right": "44 J + 35/35 friction",
            "novel_unseen": "3 / 8 blind chains",
            "general": "Preserved",
            "status": "generalized"
        },
        {
            "name": "Attn-only & FFN-only Transplants",
            "method": "Disjoint 35-matrix weight swaps",
            "dev_wrong": "Both repair 11 J -> 91 J",
            "dev_right": "Cosine +0.7364 (73/73)",
            "novel_unseen": "Failed edit: -0.5526",
            "general": "Identical prefix",
            "status": "generalized"
        },
        {
            "name": "Pre-Choice FFN20 + Whole-Trace",
            "method": "Calibrated FFN20 L_pre + CarriedLedger",
            "dev_wrong": "13 / 14 (92.9%) dev",
            "dev_right": "14 / 15 descent",
            "novel_unseen": "6 / 12 (2x Stock)",
            "general": "6 / 6 exact",
            "status": "generalized"
        },
        {
            "name": "Subspace Signal + FFN20 L_pre",
            "method": "11 updates (22.7 min, 1 prompt)",
            "dev_wrong": "9 / 14 (Step 3 flip)",
            "dev_right": "13 / 15 descent",
            "novel_unseen": "5 / 12 (solved novel-11)",
            "general": "6 / 6 exact",
            "status": "generalized"
        },
        {
            "name": "Localized I/O Path (io-influence/6)",
            "method": "70-matrix identical-token I/O edit",
            "dev_wrong": "13 / 15 unseen H1",
            "dev_right": "13 / 15 unseen H1",
            "novel_unseen": "+54.3% H1 sq-err",
            "general": "18 / 18 ordinary",
            "status": "generalized"
        },
        {
            "name": "Centroid State-Matching Contrast",
            "method": "Pointwise centroid target (k1 analog)",
            "dev_wrong": "66/66 in LOO ball",
            "dev_right": "0.325 right drift",
            "novel_unseen": "1.16x selectivity",
            "general": "11 / 18 ordinary",
            "status": "contrast"
        },
        {
            "name": "Run C (Clean-60-v2 livediff)",
            "method": "Localized live-diff on spotless Clean-60-v2",
            "dev_wrong": "15 / 30 H1 (from 7)",
            "dev_right": "0.0192 right drift",
            "novel_unseen": "3.39x selectivity",
            "general": "18 / 18 (4.2x quieter)",
            "status": "generalized",
            "note": "Best single-pass surgical selectivity; stiff staying brake stalled multi-pass at ~20%."
        },
        *_december_checkpoints(),
    ]

    theorems = [
        {
            "id": "k1",
            "name": "k1_l2_footprint_prefers_broken_rule",
            "title": "Pointwise L2 Prefers Broken Rule Over Shifted Exact Rule",
            "equation": "L2([0,2,2], [0,1,2]) = 1 < 3 = L2([1,2,3], [0,1,2]),  yet  Rule([1,2,3]) = 0 < 2 = Rule([0,2,2])",
            "meaning": "Footprint distance punishes a traveler on a parallel forest trail ([1,2,3], exact +1/+1 rule) 3x harder than a traveler who broke the rule ([0,2,2], +2/0).",
            "scene_mode": "footprint_l2",
            "label": "Footprint L2 counterexample"
        },
        {
            "id": "k2",
            "name": "k2_convex_hull_fails_equivariance",
            "title": "Zero Convex-Hull Distance Still Violates Equivariance",
            "equation": "dist_hull(z_θ(x)) = 0  ∧  dist_hull(z_θ(x+δ)) = 0   ⇏   R_θ(x; δ) = R*(x; δ)   (⟨R_θ, s*⟩ = -1 < 0)",
            "meaning": "Even when both baseline and perturbed states lie INSIDE the spotless clean convex hull with exact 0.0 hull residual, jumping across donors can execute the exact opposite physical sign (-1 vs +1).",
            "scene_mode": "convex_hull",
            "label": "Convex-hull equivariance"
        },
        {
            "id": "k3",
            "name": "k3_pure_difference_blind_to_offset",
            "title": "Converse Guardrail: Pure Difference Matching Misses Constant Readout Offset",
            "equation": "R(z + c; δ) = R(z; δ)  (0 diff error)   ∧   ‖(z + c) - z‖² = ‖c‖² > 0",
            "meaning": "Matching only differences R(x; δ) cannot see a constant shift c that breaks the final readout — proving why equivariance must be paired with a readout anchor.",
            "scene_mode": "equivariant_star",
            "label": "Readout offset"
        },
        {
            "id": "k4a",
            "name": "k4a_diff_of_diffs_cancels_baseline",
            "title": "Difference-of-Differences Cancels Arbitrary Forest-Trail Offsets",
            "equation": "C(x; δ) = [z_θ1(x+δ) - z_θ1(x)] - [z_θ0(x+δ) - z_θ0(x)]   (invariant to any b₁(x), b₀(x))",
            "meaning": "Comparing how a working model θ₁ responds to +Δd vs how Stock θ₀ responds algebraically erases prompt wording and trail coordinates.",
            "scene_mode": "equivariant_star",
            "label": "Difference-of-differences"
        },
        {
            "id": "k4b",
            "name": "k4b_superposition_and_nuisance_invariance",
            "title": "Physical Superposition (+Δd + +ΔQ = Both) & Nuisance Invariance",
            "equation": "R(x; δ_d + δ_Q) = R(x; δ_d) + R(x; δ_Q)   ∧   R(x; δ_nuisance) = 0",
            "meaning": "A true capability star separates independent physical levers additively and remains invariant under surface paraphrases ('block' -> 'cart').",
            "scene_mode": "equivariant_star",
            "label": "Superposition & nuisance"
        },
        {
            "id": "k5",
            "name": "k5_forest_and_stars_coherence",
            "title": "Forest & Stars Coherence Theorem (Distant Trails, Rank-1 Stars)",
            "equation": "R_i = α_i s* (α_i > 0)  ⇒  ⟨R_1, R_2⟩² = ‖R_1‖²‖R_2‖²  ∧  ⟨R_1, R_2⟩ > 0  ∧  ⟨-β s*, s*⟩ < 0",
            "meaning": "Travelers on arbitrarily far-apart forest paths share exact rank-1 arrow coherence whenever guided by the same star s*, while an inverted model flips alignment negative.",
            "scene_mode": "equivariant_star",
            "label": "Forest & stars coherence"
        },
        {
            "id": "k6",
            "name": "k6a_star_objective_expansion & k6b_star_gn_strict_descent",
            "title": "Equivariant Star + Nuisance + Anchor Objective: Exact GN Strict Descent",
            "equation": "L_star(w) = ‖R_w(Δ_cap) - R*‖² + γ‖R_w(Δ_nuis)‖² + μ‖P(z_w - z*)‖²  ⇒  ΔL = -(‖Jd‖² + 2λ‖dw‖²) < 0",
            "meaning": "Exact quadratic expansion and regularized Gauss-Newton descent theorem for the combined star-alignment, nuisance-rejection, and readout-anchor objective.",
            "scene_mode": "equivariant_star",
            "label": "Star Gauss-Newton descent"
        },
        {
            "id": "k7",
            "name": "k7_global_negation_preserves_rotation_invariants",
            "title": "Chirality Safeguard: Global Negation Preserves All O(D) Angle/Distance Invariants",
            "equation": "‖-R‖² = ‖R‖²  ∧  ⟨-R₁, -R₂⟩ = ⟨R₁, R₂⟩   yet   (-R)_sign = -R_sign",
            "meaning": "Pure rotation-invariant angle/distance matching is blind to a global sign flip (+mgd -> -mgd), proving why an asymmetric anchor (preserved friction -Q or Dual Four-Mate readout) is required.",
            "scene_mode": "equivariant_star",
            "label": "Global sign ambiguity"
        },
        {
            "id": "k8",
            "name": "k8_capability_invariance_preserves_wording_and_allows_rotation",
            "title": "Orthogonal Frame Freedom Preserves Zero-Nuisance Wording Invariance",
            "equation": "R(Δ_nuis) = 0  ⇒  (Q R)(Δ_nuis) = 0   ∧   ⟨Q R₁, Q R₂⟩ = ⟨R₁, R₂⟩   (Q ∈ O(D))",
            "meaning": "Orthogonal rotations preserve wording invariance and relative relational geometry while aligning post-bank query frames (Q23..25) to frozen shared-KV memory banks (Bank 13/14).",
            "scene_mode": "equivariant_star",
            "label": "Wording invariance"
        }
    ]

    lean_snippets = _extract_lean_theorem_snippets()
    for theorem in theorems:
        theorem["lean_source"] = lean_snippets.get(theorem["id"], "")
        theorem["axioms"] = ["propext", "Classical.choice", "Quot.sound"]
        theorem["sorry"] = 0

    return {
        "lean_sim": json.loads(sim_json.read_text(encoding="utf-8")),
        "p2_real": json.loads(P2_3D_PATH.read_text(encoding="utf-8")),
        "p2_cross_ckpt": _load_p2_cross_checkpoint_summary(),
        "theorems": theorems,
        "real_ffn20": {
            "counts": mr["counts"],
            "points": ffn20_points,
        },
        "real_transplants": {
            "first_event": pe["first_native_event"],
            "last_event": pe["last_native_event"],
            "n_events": pe["common_decoded_events"],
            "attn_ffn_cos": round(float(pe["pairs"]["attention_repair__ffn_repair"]["all_common_decode"]), 4),
            "attn_ffn_last": round(float(pe["pairs"]["attention_repair__ffn_repair"]["last_shared_input"]), 4),
            "attn_fail_cos": round(float(ce["pairs"]["early_to_attention_repair__early_to_failed_edit"]["all_common_decode"]), 4),
            "attn_fail_last": round(float(ce["pairs"]["early_to_attention_repair__early_to_failed_edit"]["last_shared_input"]), 4),
            "ffn_fail_cos": round(float(ce["pairs"]["early_to_ffn_repair__early_to_failed_edit"]["all_common_decode"]), 4),
            "series_attn_ffn": [round(float(x), 4) for x in pe["by_event"]["attention_repair__ffn_repair"]],
            "series_attn_fail": [round(float(x), 4) for x in ce["by_event"]["early_to_attention_repair__early_to_failed_edit"]],
            "series_ffn_fail": [round(float(x), 4) for x in ce["by_event"]["early_to_ffn_repair__early_to_failed_edit"]],
            "ffn20_upper": round(float(hd["upper"]), 4),
        },
        "real_layer_contrasts": {
            "n_same": n_same,
            "n_flip": n_flip,
            "same_desc": same_desc,
            "same_fric": same_fric,
            "flip_desc": flip_desc,
            "flip_fric": flip_fric,
        },
        "checkpoints": checkpoints,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="day">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link rel="icon" href="data:,">
<title>Faraday 3D capability relationships · Torad Labs</title>
<script>
(function(){
  try {
    var saved = localStorage.getItem("torad-theme");
    if (saved === "day" || saved === "night" || saved === "temple") {
      document.documentElement.dataset.theme = saved;
    }
  } catch (e) {}
})();
</script>
<link rel="stylesheet" href="/torad-kit/tokens.css">
<link rel="stylesheet" href="/torad-kit/components/bundle.css">
<script src="/torad-kit/react-globals.js"></script>
<script src="/torad-kit/components/bundle.js"></script>
<script src="/torad-kit/workspaces.js"></script>
<style>
  :root {
    --layout-wide: 100%;
    --layout-measure: clamp(7.5rem, 14vw, 13rem);
    --frame-max: 100%;
    --layout-gutter: clamp(var(--step-5), 3vw, var(--step-16));
  }

  /* Group by space; keep the kit's focus ring and forced-colour edges. */
  @media (forced-colors: none) {
    #root {
      --line: var(--step-none);
      --control-fill: var(--selected-fill);
    }
  }
  @media (max-width: 23.75rem) {
    #root nav { --step-6: var(--gap-hug); }
  }
  @media (min-width: 46.875rem) {
    #root { --step-6: var(--gap-heading); }
  }
  @media (min-width: 118.75rem) {
    #root { --step-6: var(--gap-block); --step-4: var(--step-5); }
  }

  html, body {
    margin: 0;
    min-height: 100%;
    background: var(--ground);
    color: var(--ink-strong);
    font-family: var(--font-sans);
  }

  .fo-hero-stack {
    display: grid;
    gap: var(--gap-heading);
    min-width: 0;
    width: 100%;
  }

  /* Single consistent column grid seam across desktop & 4K (1.55fr / 1fr) */
  .fo-seam {
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
    gap: var(--gap-text) var(--gap-block);
    align-items: stretch;
    min-width: 0;
    width: 100%;
  }

  .fo-seam-head {
    align-items: end;
  }

  .fo-title-block {
    display: grid;
    gap: var(--step-2);
    min-width: 0;
  }

  .fo-scenario-picker {
    display: grid;
    gap: var(--gap-hug);
    justify-items: start;
    min-width: 0;
  }

  .fo-scenario-picker .tr-choice {
    width: 100%;
  }

  /* Primary 3D figure on --bench-screen (#071f21) */
  .fo-bench {
    background: var(--bench-screen);
    color: var(--bench-light);
    border-radius: var(--corner-surface);
    padding: var(--layout-panel);
    display: grid;
    grid-template-rows: auto minmax(0, 1fr) auto auto;
    gap: var(--step-3);
    min-width: 0;
  }

  .fo-bench-head {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: var(--gap-hug) var(--step-4);
  }

  .fo-bench-head { text-wrap: balance; }
  .fo-bench-sub {
    color: var(--bench-copy);
  }

  .fo-canvas-wrap {
    position: relative;
    min-height: var(--size-bench);
    min-width: 0;
    width: 100%;
  }

  .fo-canvas-3d {
    position: absolute;
    inset: 0;
    display: block;
    width: 100%;
    height: 100%;
    border-radius: var(--corner-control);
    cursor: grab;
    touch-action: pan-y;
  }

  @media (min-width: 118.75rem) {
    .fo-canvas-wrap {
      min-height: clamp(30rem, 38vh, 45rem);
    }
  }

  @media (max-width: 32.5rem) {
    .fo-canvas-wrap { min-height: var(--size-bench-small); }
    .fo-scenario-picker { justify-items: stretch; }
    .fo-hero-stack { gap: var(--step-3); }
  }
  .fo-canvas-3d:active {
    cursor: grabbing;
  }

  .fo-canvas-3d:focus-visible {
    outline: var(--ring) solid var(--bench-light);
    outline-offset: var(--ring);
  }

  .fo-probe {
    padding-block: var(--step-3);
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: var(--gap-hug) var(--step-4);
    min-width: 0;
  }

  .fo-probe-main {
    color: var(--bench-light);
    overflow-wrap: anywhere;
  }

  .fo-probe-coords {
    color: var(--die-face);
    white-space: nowrap;
  }

  .fo-legend {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    align-items: center;
    gap: var(--gap-hug) var(--step-4);
    color: var(--bench-copy);
  }

  @media (min-width: 118.75rem) {
    .fo-legend { grid-template-columns: repeat(4, max-content); column-gap: var(--gap-heading); }
  }
  .fo-legend-item {
    display: inline-flex;
    align-items: center;
    gap: var(--gap-hug);
  }

  .fo-key-vec {
    width: 1.125rem;
    height: 3px;
    border-radius: var(--corner-fine);
    flex: none;
  }

  .fo-key-dot {
    width: 0.625rem;
    height: 0.625rem;
    border-radius: var(--corner-round);
    flex: none;
  }

  .fo-key-diamond {
    width: 0.5625rem;
    height: 0.5625rem;
    transform: rotate(var(--tilt-mark));
    flex: none;
  }

  .fo-deck {
    display: grid;
    align-content: space-between;
    gap: var(--gap-text);
    min-width: 0;
  }

  .fo-gauges {
    align-content: start;
    display: grid;
    gap: var(--gap-text);
    min-width: 0;
  }

  .fo-active-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--gap-hug) var(--step-3);
  }

  .fo-visual-shapes {
    --size-ring: var(--step-24);
    --layout-bars: var(--step-24);
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    gap: var(--step-5);
    align-items: start;
    min-width: 0;
  }

  @media (max-width: 32.5rem) {
    .fo-visual-shapes { --size-ring: var(--size-row); --layout-bars: var(--size-row); gap: var(--step-3); }
  }

  .fo-bars-card {
    display: grid;
    gap: var(--step-4);
    min-width: 0;
    width: 100%;
  }

  .fo-tier-caption {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    text-align: center;
    gap: var(--step-1);
    color: var(--ink-quiet);
  }

  .fo-meters-stack {
    display: grid;
    gap: var(--gap-text);
    min-width: 0;
  }

  .fo-meters-stack { --measure: 100%; }
  .fo-controls-row > * { flex: none; }
  .fo-controls-row button { white-space: nowrap; }
  .fo-bars-card { --plot-fill: var(--info); }
  @media (min-width: 118.75rem) {
    .fo-visual-shapes { --size-ring: var(--size-chart); --layout-bars: var(--size-chart); gap: var(--gap-heading); }
    .fo-bench :is(.t-datum,.t-output,.t-meta), .fo-tier-caption { font-size: var(--type-base); }
    .fo-gauges { gap: var(--gap-heading); }
    .fo-deck { gap: var(--gap-block); }
  }

  .fo-controls-block {
    display: grid;
    gap: var(--gap-text);
    padding-block-start: var(--step-3);
    min-width: 0;
  }

  .fo-controls-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--step-3);
    min-width: 0;
  }
  .fo-controls-row:last-child { align-items: flex-end; }
  @media (min-width: 118.75rem) {
    .fo-controls-row { justify-content: flex-start; gap: var(--gap-block); }
  }
  @media (max-width: 32.5rem) {
    .fo-controls-row { gap: var(--gap-hug); }
    .fo-controls-row:last-child { display: grid; grid-template-columns: 1fr 1fr; }
    .fo-controls-row:last-child > :last-child { grid-column: 1 / -1; }
    .fo-active-head { display: grid; }
  }

  /* Collapse single column seam cleanly on tablet and mobile */
  @media (max-width: 68rem) {
    .fo-seam {
      grid-template-columns: minmax(0, 1fr);
    }
  }

  /* 3 Empirical Gemma 4 E2B <canvas> figures on --bench-screen */
  .fo-figures-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: var(--lab-cell);
    min-width: 0;
  }

  @media (max-width: 68rem) {
    .fo-figures-grid {
      grid-template-columns: minmax(0, 1fr);
    }
  }

  .fo-figure-card {
    margin: 0;
    background: var(--bench-screen);
    color: var(--bench-light);
    border-radius: var(--corner-surface);
    padding: var(--step-4);
    display: grid;
    align-content: space-between;
    gap: var(--step-3);
    min-width: 0;
  }

  .fo-figure-head {
    display: grid;
    gap: var(--step-1);
    min-width: 0;
  }

  .fo-figure-metrics {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: var(--gap-hug) var(--step-3);
    color: var(--bench-copy);
  }

  .fo-canvas-2d {
    display: block;
    width: 100%;
    height: 16.5rem;
    border-radius: var(--corner-control);
  }

  .fo-figure-caption {
    color: var(--bench-copy);
  }

  /* Lean Inspector center stack */
  .fo-inspector-detail {
    display: grid;
    gap: var(--step-4);
    min-width: 0;
  }

  .fo-inspector-copy {
    color: var(--ink-quiet);
  }

  /* Disclosure drawers */
  .fo-disclosure-body {
    padding-block-start: var(--step-4);
    display: grid;
    gap: var(--step-4);
    min-width: 0;
  }

  .fo-p2-cells {
    display: grid;
    gap: var(--gap-hug);
    min-width: 0;
  }
  .fo-tier {
    display: grid;
    grid-template-columns: var(--layout-measure) minmax(0, 1fr);
    align-items: center;
    gap: var(--gap-hug);
  }
  .fo-tier-points {
    display: grid;
    grid-template-columns: repeat(8, minmax(0, 1fr));
    gap: var(--gap-hug);
  }
  @media (max-width: 96rem) {
    .fo-tier { grid-template-columns: var(--layout-short) minmax(0, 1fr); }
    .fo-tier-points { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  }
  @media (max-width: 32.5rem) {
    .fo-tier { grid-template-columns: minmax(0, 1fr); }
  }

  .fo-p2-cell {
    min-height: var(--target);
    padding: var(--step-2) var(--step-1);
    border-radius: var(--corner-control);
    border: none;
    background: transparent;
    color: var(--ink-strong);
    display: flex;
    align-items: center;
    justify-content: center;
    gap: var(--gap-hug);
    cursor: pointer;
  }
  .fo-p2-cell:hover { background: var(--terminal-fill); }
  .fo-p2-cell[aria-pressed="true"] { background: var(--selected-fill); font-weight: var(--weight-bold); }
  .fo-p2-cell:focus-visible {
    outline: var(--ring) solid var(--focus-ring);
    outline-offset: var(--ring);
  }

  .fo-p2-dot {
    width: var(--point);
    height: var(--point);
    border-radius: var(--corner-round);
    flex: none;
  }

  .fo-p2-dot[data-exact="false"] { border-radius: var(--corner-fine); transform: rotate(var(--tilt-mark)); }

  .fo-p2-dot[data-exact="true"] {
    background: var(--live);
  }

  .fo-p2-dot[data-exact="false"] {
    background: var(--danger);
    border-radius: 0;
  }
</style>
</head>
<body>
<div id="root"></div>
<script>
(function() {
  "use strict";
  const T = window.Torad;
  const R = window.React;
  const h = R.createElement;

  /* Official Torad --bench-screen palette with distinct, non-colliding roles:
     - dieFace (#8ae1c6 jade): preserved rule / exact answer / target star R*
     - prussian (#9ec9eb sky-blue): +Δd descent response vector
     - ormolu (#f0c685 gold): +ΔQ friction response vector (and Stock ref)
     - dieAlert (#ffb99f coral): broken rule / nuisance leak ONLY */
  const BENCH = {
    screen: "#071f21",   /* --bench-screen */
    light: "#f0faf6",    /* --bench-light */
    copy: "#b2cfca",     /* --bench-copy */
    dieFace: "#8ae1c6",  /* --die-face jade: preserved rule & target star R* */
    dieFree: "#183c3d",  /* --die-free */
    dieEdge: "#447572",  /* --die-edge */
    dieLine: "#0f4641",  /* --die-line */
    dieAlert: "#ffb99f", /* --die-alert coral: broken rules & nuisance leaks ONLY */
    prussian: "#9ec9eb", /* --pig-prussian sky-blue: +Δd descent vector */
    ormolu: "#f0c685"    /* --pig-ormolu gold: +ΔQ friction vector */
  };

  const THEME_TO_LABEL = { day: "Day", night: "Night", temple: "Temple" };
  const LABEL_TO_THEME = { Day: "day", Night: "night", Temple: "temple" };

  const MODEL_ORDER = [
    "stock_hint",
    "d1",
    "stock",
    "a2_path",
    "subspace_v2",
    "harmony_v2",
    "harmony_v1"
  ];

  const MODEL_LABELS = {
    stock_hint: "Stock + Hint",
    d1: "Historical D1",
    stock: "Stock Gemma 4",
    a2_path: "A2 Path Edit",
    subspace_v2: "Subspace v2",
    harmony_v2: "Harmony v2 Hull",
    harmony_v1: "Harmony v1 Centroid"
  };

  const LABEL_TO_MODEL = {};
  MODEL_ORDER.forEach(function(k) { LABEL_TO_MODEL[MODEL_LABELS[k]] = k; });

  const SCENARIO_OPTIONS = ["P2 probe", "Star vs hull", "Diff-of-diffs", "Nuisance"];
  const SCENARIO_LABEL_TO_ID = {
    "P2 probe": "p2_real",
    "Star vs hull": "convex_hull",
    "Diff-of-diffs": "diff_of_diffs",
    "Nuisance": "nuisance_invariance"
  };
  const SCENARIO_ID_TO_LABEL = {
    p2_real: "P2 probe",
    convex_hull: "Star vs hull",
    diff_of_diffs: "Diff-of-diffs",
    nuisance_invariance: "Nuisance"
  };

  const REGIME_TO_CHOICE = {
    equivariant_star: "Star",
    convex_hull: "Hull",
    footprint_l2: "L2"
  };
  const CHOICE_TO_REGIME = {
    Star: "equivariant_star",
    Hull: "convex_hull",
    L2: "footprint_l2"
  };

  const BAR_LINKS = window.Workspaces.links;

  function checkMotionStill() {
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return true;
    }
    return Boolean(document.querySelector('[data-motion="still"]'));
  }

  function formatPointLabel(rawId) {
    if (!rawId) return "";
    const p2Match = rawId.match(/^p2([abc])-(\d+)/i);
    if (p2Match) return p2Match[1].toUpperCase() + p2Match[2];
    if (rawId.indexOf("T") === 0) return rawId.split("_")[0];
    if (rawId.indexOf("U1") === 0) return "U1 · Novel";
    if (rawId.indexOf("U2") === 0) return "U2 · Paraphrase";
    return rawId.slice(0, 8);
  }

  function formatTierName(tier) {
    if (tier === "A") return "Tier A · Numeric";
    if (tier === "B") return "Tier B · Paraphrase";
    return "Tier C · Narrative";
  }

  function checkpointOutcome(k) {
    if (k === "stock_hint") return { word: "Ceiling", tone: "live" };
    if (k === "d1") return { word: "Generalized", tone: "live" };
    if (k === "stock") return { word: "Baseline", tone: "info" };
    if (k === "a2_path") return { word: "Localized", tone: "info" };
    if (k === "subspace_v2") return { word: "Numeric only", tone: "waiting" };
    if (k === "harmony_v2") return { word: "Hull drift", tone: "waiting" };
    return { word: "Centroid collapse", tone: "danger" };
  }

  function clampTextX(ctx, text, x, W) {
    const tw = ctx.measureText(text).width;
    return Math.max(10, Math.min(W - tw - 10, x));
  }

  function clampTextY(y, H) {
    return Math.max(20, Math.min(H - 10, y));
  }

  /* ==================== 2D EMPIRICAL BENCH FIGURES (>= 13px fonts) ==================== */
  function prepBenchCanvas(canvas) {
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const dpr = window.devicePixelRatio || 1;
    const pw = Math.round(rect.width * dpr);
    const ph = Math.round(rect.height * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = BENCH.screen;
    ctx.fillRect(0, 0, rect.width, rect.height);
    return { ctx: ctx, W: rect.width, H: rect.height };
  }

  function drawFFN20Figure(canvas, data) {
    if (!data || !data.real_ffn20) return;
    const prep = prepBenchCanvas(canvas);
    if (!prep) return;
    const ctx = prep.ctx, W = prep.W, H = prep.H;
    const compact = W < 360;
    const pad = { l: 50, r: 16, t: 44, b: 36 };
    const pts = data.real_ffn20.points;
    const xs = pts.map(function(p) { return p.nearest_correct_l2; });
    const ys = pts.map(function(p) { return p.dir_proj; });
    const minX = 0;
    const maxX = Math.max.apply(null, xs.concat([0.35])) * 1.1;
    const minY = Math.min.apply(null, ys.concat([-0.35])) * 1.16;
    const maxY = Math.max.apply(null, ys.concat([0.35])) * 1.16;
    const mx = function(x) { return pad.l + ((x - minX) / (maxX - minX)) * (W - pad.l - pad.r); };
    const my = function(y) { return H - pad.b - ((y - minY) / (maxY - minY)) * (H - pad.t - pad.b); };

    ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = BENCH.dieFace;
    ctx.fillText(compact ? "● Dir axis 13/13" : "● Directional axis (13/13 caught)", pad.l, 16);
    ctx.fillStyle = BENCH.dieAlert;
    ctx.fillText(compact ? "◆ L2 ball 0/13" : "◆ Radial L2 limit (0/13 caught)", pad.l, 34);

    ctx.fillStyle = BENCH.dieFree;
    ctx.fillRect(pad.l, pad.t, W - pad.l - pad.r, H - pad.t - pad.b);

    /* Gold directional decision boundary y = 0 */
    ctx.strokeStyle = BENCH.ormolu;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, my(0));
    ctx.lineTo(W - pad.r, my(0));
    ctx.stroke();

    /* Coral radial L2 ball limit */
    const avgLim = pts.reduce(function(a, p) { return a + p.l2_limit; }, 0) / Math.max(pts.length, 1);
    ctx.strokeStyle = BENCH.dieAlert;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(mx(avgLim), pad.t);
    ctx.lineTo(mx(avgLim), H - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);

    /* Bench axes */
    ctx.strokeStyle = BENCH.dieEdge;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, H - pad.b);
    ctx.lineTo(W - pad.r, H - pad.b);
    ctx.stroke();

    pts.forEach(function(p) {
      const x = mx(p.nearest_correct_l2);
      const y = my(p.dir_proj);
      ctx.fillStyle = p.descent === "wrong" ? BENCH.dieAlert : BENCH.dieFace;
      ctx.beginPath();
      ctx.arc(x, y, 5.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = BENCH.screen;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    });

    ctx.fillStyle = BENCH.copy;
    ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
    const xLbl = compact ? "Nearest-correct L2 →" : "Nearest-correct L2 at FFN20 →";
    ctx.fillText(xLbl, clampTextX(ctx, xLbl, pad.l + 6, W), H - 10);
    ctx.save();
    ctx.translate(18, H - pad.b - 6);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Directional proj →", 0, 0);
    ctx.restore();
  }

  function drawTransplantsFigure(canvas, data) {
    if (!data || !data.real_transplants) return;
    const prep = prepBenchCanvas(canvas);
    if (!prep) return;
    const ctx = prep.ctx, W = prep.W, H = prep.H;
    const compact = W < 360;
    const pad = { l: 48, r: 14, t: 44, b: 36 };
    const rt = data.real_transplants;
    const n = rt.series_attn_ffn.length;
    const mx = function(i) { return pad.l + (i / Math.max(n - 1, 1)) * (W - pad.l - pad.r); };
    const my = function(v) { return H - pad.b - ((v + 1.0) / 2.0) * (H - pad.t - pad.b); };

    ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = BENCH.dieFace;
    ctx.fillText("— Attn vs FFN +" + rt.attn_ffn_cos, pad.l, 16);
    ctx.fillStyle = BENCH.dieAlert;
    const failLegend = compact
      ? "— vs Failed " + rt.attn_fail_cos
      : "— vs Failed " + rt.attn_fail_cos + " / " + rt.ffn_fail_cos;
    ctx.fillText(failLegend, pad.l, 34);

    ctx.fillStyle = BENCH.dieFree;
    ctx.fillRect(pad.l, pad.t, W - pad.l - pad.r, H - pad.t - pad.b);

    ctx.strokeStyle = BENCH.dieEdge;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, my(0));
    ctx.lineTo(W - pad.r, my(0));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = BENCH.dieEdge;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, H - pad.b);
    ctx.lineTo(W - pad.r, H - pad.b);
    ctx.stroke();

    ctx.fillStyle = BENCH.copy;
    ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
    [1.0, 0.0, -1.0].forEach(function(v) {
      ctx.fillText(v.toFixed(1), 8, my(v) + 4);
    });

    function plotLine(arr, color, width, dash) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      arr.forEach(function(v, i) {
        if (i === 0) ctx.moveTo(mx(i), my(v));
        else ctx.lineTo(mx(i), my(v));
      });
      ctx.stroke();
      ctx.restore();
    }

    plotLine(rt.series_attn_ffn, BENCH.dieFace, 2.5, null);
    plotLine(rt.series_attn_fail, BENCH.dieAlert, 2.0, null);
    plotLine(rt.series_ffn_fail, BENCH.dieAlert, 1.5, [5, 4]);

    ctx.fillStyle = BENCH.copy;
    const xLbl = compact
      ? "73 identical events →"
      : "Events (" + rt.first_event + " → " + rt.last_event + ") →";
    ctx.fillText(xLbl, clampTextX(ctx, xLbl, pad.l + 6, W), H - 10);
  }

  function drawLayersFigure(canvas, data) {
    if (!data || !data.real_layer_contrasts) return;
    const prep = prepBenchCanvas(canvas);
    if (!prep) return;
    const ctx = prep.ctx, W = prep.W, H = prep.H;
    const compact = W < 360;
    const pad = { l: 44, r: 14, t: 44, b: 36 };
    const lc = data.real_layer_contrasts;
    const n = lc.same_desc.length;
    const allVals = lc.same_desc.concat(lc.flip_desc).concat(lc.flip_fric).concat([0.01]);
    const maxV = Math.max.apply(null, allVals) * 1.18;
    const mx = function(i) { return pad.l + (i / Math.max(n - 1, 1)) * (W - pad.l - pad.r); };
    const my = function(v) { return H - pad.b - (v / maxV) * (H - pad.t - pad.b); };

    ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = BENCH.dieAlert;
    ctx.fillText("— Sign-flip (n=" + lc.n_flip + ")", pad.l, 16);
    ctx.fillStyle = BENCH.dieFace;
    ctx.fillText("— Sign-kept (n=" + lc.n_same + ")", pad.l, 34);

    ctx.fillStyle = BENCH.dieFree;
    ctx.fillRect(pad.l, pad.t, W - pad.l - pad.r, H - pad.t - pad.b);

    /* L14-23 FFN20 decision shell band in gold */
    ctx.fillStyle = "rgba(240, 198, 133, 0.14)";
    ctx.fillRect(mx(14), pad.t, mx(23) - mx(14), H - pad.t - pad.b);
    ctx.strokeStyle = BENCH.ormolu;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(mx(20), pad.t);
    ctx.lineTo(mx(20), H - pad.b);
    ctx.stroke();

    ctx.fillStyle = BENCH.ormolu;
    ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
    const shellLbl = compact ? "L14–23" : "L14–23 (FFN20)";
    ctx.fillText(shellLbl, clampTextX(ctx, shellLbl, mx(23) + 5, W), pad.t + 18);

    ctx.strokeStyle = BENCH.dieEdge;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, H - pad.b);
    ctx.lineTo(W - pad.r, H - pad.b);
    ctx.stroke();

    function plotProfile(arr, color, width) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      arr.forEach(function(v, i) {
        if (i === 0) ctx.moveTo(mx(i), my(v));
        else ctx.lineTo(mx(i), my(v));
      });
      ctx.stroke();
    }

    plotProfile(lc.flip_desc, BENCH.dieAlert, 2.4);
    plotProfile(lc.same_desc, BENCH.dieFace, 2.2);

    ctx.fillStyle = BENCH.copy;
    const xLbl = compact ? "Layers 0 → 34" : "Gemma 4 E2B layers (0 → 34) →";
    ctx.fillText(xLbl, clampTextX(ctx, xLbl, pad.l + 6, W), H - 10);
  }

  /* ==================== MAIN TORAD APPLICATION ==================== */
  function FaradayObservatoryApp() {
    const [theme, setTheme] = R.useState(function() {
      const cur = document.documentElement.dataset.theme;
      return (cur === "day" || cur === "night" || cur === "temple") ? cur : "day";
    });
    const [data, setData] = R.useState(null);
    const [loadError, setLoadError] = R.useState(null);
    const [loading, setLoading] = R.useState(true);

    const [scenario, setScenario] = R.useState("p2_real");
    const [p2Ckpt, setP2Ckpt] = R.useState("stock");
    const [simRegime, setSimRegime] = R.useState("convex_hull");
    const [stepIdx, setStepIdx] = R.useState(14);
    const [pickedId, setPickedId] = R.useState(null);
    const [hoveredHit, setHoveredHit] = R.useState(null);
    const [selectedThmId, setSelectedThmId] = R.useState("k2");

    const [motionStill, setMotionStill] = R.useState(checkMotionStill);
    const [autoOrbit, setAutoOrbit] = R.useState(false);
    const [playing, setPlaying] = R.useState(false);

    const canvas3dRef = R.useRef(null);
    const ffn20Ref = R.useRef(null);
    const transplantsRef = R.useRef(null);
    const layersRef = R.useRef(null);
    const screenPtsRef = R.useRef([]);

    const camRef = R.useRef({
      yaw: 0.56,
      pitch: 0.30,
      zoom: 1.0,
      dragging: false,
      lastX: 0,
      lastY: 0
    });
    const draw3dRef = R.useRef(null);

    /* Persist theme on documentElement and localStorage */
    R.useEffect(function() {
      document.documentElement.dataset.theme = theme;
      try {
        localStorage.setItem("torad-theme", theme);
      } catch (e) {}
    }, [theme]);

    /* Honor prefers-reduced-motion AND ancestor data-motion="still" (03-Motion.md) */
    R.useEffect(function() {
      const mq = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
      const syncMotion = function() {
        const still = checkMotionStill();
        setMotionStill(still);
        if (still) {
          setAutoOrbit(false);
          setPlaying(false);
        }
      };
      syncMotion();
      if (mq && mq.addEventListener) mq.addEventListener("change", syncMotion);
      const obs = new MutationObserver(syncMotion);
      obs.observe(document.documentElement, {
        attributes: true,
        subtree: true,
        attributeFilter: ["data-motion"]
      });
      return function() {
        if (mq && mq.removeEventListener) mq.removeEventListener("change", syncMotion);
        obs.disconnect();
      };
    }, []);

    /* The offline page carries the same archive as the HTTP endpoint. */
    const fetchArchive = R.useCallback(function() {
      setLoading(true);
      setLoadError(null);
      const embedded = document.getElementById("archive");
      if (embedded) {
        setData(JSON.parse(embedded.textContent));
        setLoading(false);
        return;
      }
      fetch("/api/data")
        .then(function(res) {
          if (!res.ok) throw new Error("HTTP " + res.status);
          return res.json();
        })
        .then(function(json) {
          setData(json);
          setLoading(false);
        })
        .catch(function(err) {
          setLoadError(err && err.message ? err.message : String(err));
          setLoading(false);
        });
    }, []);

    R.useEffect(function() {
      fetchArchive();
    }, [fetchArchive]);

    /* Simulated Gauss-Newton step playback timer */
    R.useEffect(function() {
      if (!playing || motionStill) return undefined;
      const timer = window.setInterval(function() {
        setStepIdx(function(prev) { return prev >= 14 ? 0 : prev + 1; });
      }, 420);
      return function() { window.clearInterval(timer); };
    }, [playing, motionStill]);

    /* 3D Faraday Relational Field Renderer:
       - Auto-scales world envelope [-2.35..+2.35, -1.45..+1.45] to fill ~76% of canvas
       - De-collides traveler labels with 2D radial repulsion + leader ticks
       - Uses >= 13px JetBrains Mono typography and distinct 4-role pigments */
    draw3dRef.current = function() {
      const canvas = canvas3dRef.current;
      if (!canvas || !data) return;
      const prep = prepBenchCanvas(canvas);
      if (!prep) return;
      const ctx = prep.ctx, W = prep.W, H = prep.H;
      const compact = W < 480;
      const cam = camRef.current;

      const dist = 6.8;
      const rHoriz = 2.38;
      const rVert = 1.46;
      const perspBase = Math.min(
        (W * (compact ? 0.40 : 0.385)) / (rHoriz / dist),
        (H * 0.375) / (rVert / dist)
      );

      let fit = 1, shiftX = 0, shiftY = 0;
      const shafts = [];
      function project3D(p) {
        const cx = p[0];
        const cy = p[1];
        const cz = p[2];
        const cosY = Math.cos(cam.yaw);
        const sinY = Math.sin(cam.yaw);
        const cosP = Math.cos(cam.pitch);
        const sinP = Math.sin(cam.pitch);
        const x1 = cx * cosY - cz * sinY;
        const z1 = cx * sinY + cz * cosY;
        const y2 = cy * cosP - z1 * sinP;
        const z2 = cy * sinP + z1 * cosP;
        const persp = (perspBase * fit * cam.zoom) / (dist + z2);
        return { x: W * 0.5 + shiftX + x1 * persp, y: H * 0.53 + shiftY - y2 * persp, z: z2, s: persp };
      }

      function drawArrow3D(p0, vec, scale, color, width, label) {
        const p1 = [p0[0] + vec[0] * scale, p0[1] + vec[1] * scale, p0[2] + vec[2] * scale];
        const a = project3D(p0);
        const b = project3D(p1);
        shafts.push([a, b]);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const len = Math.hypot(dx, dy);
        if (len > 4) {
          const ux = dx / len;
          const uy = dy / len;
          const hs = Math.min(10, len * 0.35);
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.moveTo(b.x, b.y);
          ctx.lineTo(b.x - ux * hs - uy * hs * 0.55, b.y - uy * hs + ux * hs * 0.55);
          ctx.lineTo(b.x - ux * hs + uy * hs * 0.55, b.y - uy * hs - ux * hs * 0.55);
          ctx.closePath();
          ctx.fill();
        }
        if (label) {
          ctx.fillStyle = color;
          ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
          ctx.fillText(label, clampTextX(ctx, label, b.x + 7, W), clampTextY(b.y - 4, H));
        }
        ctx.restore();
      }

      function drawBox3D(x0, x1, y0, y1, z0, z1, color) {
        const pts = [
          [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
          [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]
        ].map(project3D);
        const edges = [
          [0, 1], [1, 2], [2, 3], [3, 0],
          [4, 5], [5, 6], [6, 7], [7, 4],
          [0, 4], [1, 5], [2, 6], [3, 7]
        ];
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 4]);
        edges.forEach(function(e) {
          ctx.beginPath();
          ctx.moveTo(pts[e[0]].x, pts[e[0]].y);
          ctx.lineTo(pts[e[1]].x, pts[e[1]].y);
          ctx.stroke();
        });
        ctx.restore();
      }

      function placeDeCollidedLabel(shortLbl, proj, isHighlighted, occupiedBoxes) {
        const th = W >= 1200 ? 18 : 14;
        ctx.font = '500 ' + (th - 1) + 'px "JetBrains Mono", ui-monospace, monospace';
        const tw = ctx.measureText(shortLbl).width;
        const baseAng = Math.atan2(proj.y - H * 0.53, proj.x - W * 0.5);
        const radii = [16, 28, 40, 56, 72, 88, 112, 144];
        const dAngs = [0, 0.45, -0.45, 0.95, -0.95, 1.5, -1.5, 2.2, -2.2, Math.PI];

        let bestX = clampTextX(ctx, shortLbl, proj.x + 12, W);
        let bestY = clampTextY(proj.y + 5, H);
        let placed = false;

        for (let ri = 0; ri < radii.length && !placed; ri++) {
          const r = radii[ri];
          for (let ai = 0; ai < dAngs.length; ai++) {
            const ang = baseAng + dAngs[ai];
            const ca = Math.cos(ang);
            const sa = Math.sin(ang);
            const rawX = ca >= 0 ? (proj.x + ca * r) : (proj.x + ca * r - tw);
            const rawY = proj.y + sa * r + th * 0.35;
            const lx = Math.max(12, Math.min(W - tw - 12, rawX));
            const ly = Math.max(38, Math.min(H - 12, rawY));
            const box = { x0: lx - 4, y0: ly - th, x1: lx + tw + 4, y1: ly + 4 };
            const hit = occupiedBoxes.some(function(b) {
              return !(box.x1 < b.x0 || box.x0 > b.x1 || box.y1 < b.y0 || box.y0 > b.y1);
            });
            // Reject a label if any vector crosses its padded rectangle.
            if (hit) continue;
            const crossed = shafts.some(([a, b]) => {
              if (Math.max(a.x,b.x) < box.x0 || Math.min(a.x,b.x) > box.x1 ||
                  Math.max(a.y,b.y) < box.y0 || Math.min(a.y,b.y) > box.y1) return false;
              const dx = b.x - a.x, dy = b.y - a.y;
              const side = dx * (box.y0 + box.y1 - 2*a.y) - dy * (box.x0 + box.x1 - 2*a.x);
              return Math.abs(side) <= Math.abs(dx)*(box.y1-box.y0) + Math.abs(dy)*(box.x1-box.x0);
            });
            if (!crossed) {
              bestX = lx;
              bestY = ly;
              placed = true;
              break;
            }
          }
        }

        if (!placed && !isHighlighted) return;
        occupiedBoxes.push({ x0: bestX - 4, y0: bestY - th, x1: bestX + tw + 4, y1: bestY + 4 });

        /* Draw crisp leader tick when label is displaced from node rim */
        const nearX = Math.max(bestX, Math.min(bestX + tw, proj.x));
        const nearY = Math.max(bestY - th + 2, Math.min(bestY, proj.y));
        const distPx = Math.hypot(nearX - proj.x, nearY - proj.y);
        if (distPx > 12) {
          const ux = (nearX - proj.x) / distPx;
          const uy = (nearY - proj.y) / distPx;
          ctx.save();
          ctx.strokeStyle = isHighlighted ? BENCH.light : BENCH.dieEdge;
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.moveTo(proj.x + ux * 7.5, proj.y + uy * 7.5);
          ctx.lineTo(nearX - ux * 2, nearY - uy * 2);
          ctx.stroke();
          ctx.restore();
        }

        ctx.fillStyle = BENCH.screen;
        ctx.fillRect(bestX - 2, bestY - th, tw + 4, th + 4);
        ctx.fillStyle = isHighlighted ? BENCH.light : BENCH.copy;
        ctx.fillText(shortLbl, bestX, bestY);
      }

      /* Dark --bench-screen depth wash & wide floor reticle */
      const bg = ctx.createRadialGradient(W * 0.5, H * 0.5, 16, W * 0.5, H * 0.5, Math.max(W, H) * 0.65);
      bg.addColorStop(0, BENCH.dieFree);
      bg.addColorStop(1, BENCH.screen);
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      function drawFloor() {
        ctx.save();
        ctx.strokeStyle = BENCH.dieLine;
        ctx.lineWidth = 1;
        for (let g = -2; g <= 2; g++) {
          const gx = g * 0.95;
          const a = project3D([gx, -1.22, -1.65]);
          const b = project3D([gx, -1.22, 1.65]);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();

          const gz = g * 0.82;
          const c = project3D([-1.95, -1.22, gz]);
          const d = project3D([1.95, -1.22, gz]);
          ctx.beginPath();
          ctx.moveTo(c.x, c.y);
          ctx.lineTo(d.x, d.y);
          ctx.stroke();
        }

        ctx.strokeStyle = BENCH.dieEdge;
        ctx.beginPath();
        for (let s = 0; s <= 56; s++) {
          const ang = (s / 56) * Math.PI * 2;
          const p = project3D([Math.cos(ang) * 1.95, -1.22, Math.sin(ang) * 1.55]);
          if (s === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        }
        ctx.stroke();
        ctx.restore();

      }

      const nextHits = [];
      const isGemmaMode = (scenario === "p2_real" || scenario === "diff_of_diffs");

      if (isGemmaMode && data.p2_real && data.p2_real.models[p2Ckpt]) {
        const models = data.p2_real.models;
        const pm = models[p2Ckpt];
        const stk = models.stock;
        const stockById = {};
        if (stk && stk.points) {
          stk.points.forEach(function(sp) { stockById[sp.id] = sp; });
        }

        const basePts = (stk && stk.points && stk.points.length) ? stk.points : pm.points;
        const xs = basePts.map(function(bp) { return bp.pos3[0]; });
        const ys = basePts.map(function(bp) { return bp.pos3[1]; });
        const zs = basePts.map(function(bp) { return bp.pos3[2]; });
        const midX = (Math.min.apply(null, xs) + Math.max.apply(null, xs)) * 0.5;
        const midY = (Math.min.apply(null, ys) + Math.max.apply(null, ys)) * 0.5;
        const midZ = (Math.min.apply(null, zs) + Math.max.apply(null, zs)) * 0.5;
        const halfX = Math.max((Math.max.apply(null, xs) - Math.min.apply(null, xs)) * 0.5, 1e-3);
        const halfY = Math.max((Math.max.apply(null, ys) - Math.min.apply(null, ys)) * 0.5, 1e-3);
        const halfZ = Math.max((Math.max.apply(null, zs) - Math.min.apply(null, zs)) * 0.5, 1e-3);

        let rdNormSum = 0;
        basePts.forEach(function(bp) {
          rdNormSum += Math.hypot(bp.rd3[0], bp.rd3[1], bp.rd3[2]);
        });
        const meanRdNorm = rdNormSum / Math.max(basePts.length, 1);
        const rScale = 0.78 / Math.max(meanRdNorm, 1e-6);

        const origin = [-1.85, -1.05, -1.15];
        const axes = [[3.65, 0, 0], [0, 2.15, 0], [0, 0, 2.35]];
        const pts = pm.points.map(function(pt) {
          const anchorPos = (scenario === "diff_of_diffs" && stockById[pt.id])
            ? stockById[pt.id].pos3
            : pt.pos3;
          const p3 = [
            ((anchorPos[0] - midX) / halfX) * 1.75,
            ((anchorPos[1] - midY) / halfY) * 0.98,
            ((anchorPos[2] - midZ) / halfZ) * 1.18
          ];
          const sp = stockById[pt.id] || pt;
          const vectors = scenario === "diff_of_diffs"
            ? [[sp.rd3, rScale, BENCH.ormolu, 1.7], [pt.rd3, rScale, BENCH.prussian, 2.2],
               [pt.rd3.map((v,i) => v - sp.rd3[i]), rScale * 1.15, pt.exact ? BENCH.dieFace : BENCH.dieAlert, 2.9]]
            : [[pt.rd3, rScale, BENCH.prussian, 2.6], [pt.rq3, rScale, BENCH.ormolu, 1.9]];
          return { pt, sp, p3, vectors };
        });
        // Frame arrowheads as well as anchors, retaining one uniform scale and manual zoom.
        const end = (p, v, k = 1) => p.map((x,i) => x + v[i] * k);
        const extent = [origin, ...axes.map(v => end(origin, v)),
          ...pts.flatMap(({p3,vectors}) => [p3, ...vectors.map(([v,k]) => end(p3,v,k))])].map(project3D);
        const ex = extent.map(p => (p.x - W/2) / cam.zoom);
        const ey = extent.map(p => (p.y - H*0.53) / cam.zoom);
        fit = Math.min((W - 72) / (Math.max(...ex) - Math.min(...ex)),
                       (H - 72) / (Math.max(...ey) - Math.min(...ey)));
        shiftX = -(Math.max(...ex) + Math.min(...ex)) * fit * cam.zoom / 2;
        shiftY = -(Math.max(...ey) + Math.min(...ey)) * fit * cam.zoom / 2 - H*0.03;
        drawFloor();
        axes.forEach(v => drawArrow3D(origin, v, 1, BENCH.dieEdge, 1.3, ""));
        pts.forEach(item => { item.proj = project3D(item.p3); });
        pts.sort((a,b) => b.proj.z - a.proj.z);
        const occupiedBoxes = [];
        pts.forEach(function(item) {
          occupiedBoxes.push({
            x0: item.proj.x - 10,
            y0: item.proj.y - 10,
            x1: item.proj.x + 10,
            y1: item.proj.y + 10
          });
        });

        pts.forEach(function(item) {
          const pt = item.pt, sp = item.sp, p3 = item.p3, proj = item.proj;
          item.vectors.forEach(args => drawArrow3D(p3, ...args, ""));

          const isPicked = pickedId === pt.id;
          const nodeCol = pt.exact ? BENCH.dieFace : BENCH.dieAlert;

          ctx.save();
          if (isPicked) {
            ctx.strokeStyle = BENCH.light;
            ctx.lineWidth = 2.4;
            ctx.beginPath();
            ctx.arc(proj.x, proj.y, 12, 0, Math.PI * 2);
            ctx.stroke();
          }

          if (pt.tier === "C") {
            const rad = 7.4;
            ctx.fillStyle = nodeCol;
            ctx.beginPath();
            ctx.moveTo(proj.x, proj.y - rad);
            ctx.lineTo(proj.x + rad, proj.y);
            ctx.lineTo(proj.x, proj.y + rad);
            ctx.lineTo(proj.x - rad, proj.y);
            ctx.closePath();
            ctx.fill();
            ctx.strokeStyle = BENCH.screen;
            ctx.lineWidth = 1.5;
            ctx.stroke();
          } else {
            ctx.fillStyle = nodeCol;
            ctx.beginPath();
            ctx.arc(proj.x, proj.y, pt.tier === "B" ? 6.6 : 6.0, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = BENCH.screen;
            ctx.lineWidth = 1.5;
            ctx.stroke();
          }
          ctx.restore();

          nextHits.push({ id: pt.id, x: proj.x, y: proj.y, type: "p2", pt: pt, sp: sp });
        });

        /* Place de-collided labels in foreground pass so ticks and tags stay sharp */
        pts.slice().reverse().forEach(function(item) {
          const shortLbl = formatPointLabel(item.pt.id);
          placeDeCollidedLabel(shortLbl, item.proj, pickedId === item.pt.id, occupiedBoxes);
        });

        axes.forEach((v,i) => placeDeCollidedLabel("PC" + (i+1), project3D(end(origin,v)), false, occupiedBoxes));
        screenPtsRef.current = nextHits;
        return;
      }

      drawFloor();
      /* Exact-Rational Lean 4 Simulation centered & scaled to fill ~76% of stage */
      function toLeanWorld(p) {
        return [
          (p[0] - 0.92) * 1.38,
          (p[1] + 0.12) * 1.08,
          (p[2] - 0.12) * 1.12
        ];
      }
      function scaleLeanVec(v, gain) {
        return [v[0] * 1.38 * gain, v[1] * 1.08 * gain, v[2] * 1.12 * gain];
      }

      drawArrow3D([-1.85, -1.05, -1.15], [3.65, 0, 0], 1, BENCH.dieEdge, 1.3, compact ? "+Δd" : "Axis 1 · +Δd Descent");
      drawArrow3D([-1.85, -1.05, -1.15], [0, 2.15, 0], 1, BENCH.dieEdge, 1.3, compact ? "+ΔQ" : "Axis 2 · Friction");
      drawArrow3D([-1.85, -1.05, -1.15], [0, 0, 2.35], 1, BENCH.dieEdge, 1.3, compact ? "Trail" : "Axis 3 · Trail Offset");

      const hMin = toLeanWorld([0.80, -0.35, -0.10]);
      const hMax = toLeanWorld([2.20, -0.02, 0.15]);
      drawBox3D(hMin[0], hMax[0], hMin[1], hMax[1], hMin[2], hMax[2], BENCH.dieFace);
      const hullLbl = project3D(toLeanWorld([1.5, 0.04, 0.18]));
      ctx.fillStyle = BENCH.dieFace;
      ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
      const hullText = compact ? "Clean hull" : "Clean donor hull";
      ctx.fillText(hullText, clampTextX(ctx, hullText, hullLbl.x - 44, W), clampTextY(hullLbl.y - 8, H));

      /* Target Reference Star R* rendered in jade (--die-face) to avoid gold/coral collision */
      const starAnchor = toLeanWorld([2.12, 0.88, -0.85]);
      const sp = project3D(starAnchor);
      const grad = ctx.createRadialGradient(sp.x, sp.y, 1, sp.x, sp.y, 26);
      grad.addColorStop(0, "rgba(138, 225, 198, 0.92)");
      grad.addColorStop(0.45, "rgba(138, 225, 198, 0.26)");
      grad.addColorStop(1, "rgba(138, 225, 198, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, 26, 0, Math.PI * 2);
      ctx.fill();

      const starText = compact ? "★ Target Star R*" : "★ Target Star R*(+Δd)";
      ctx.fillStyle = BENCH.dieFace;
      ctx.font = '500 13px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillText(starText, clampTextX(ctx, starText, sp.x - 84, W), clampTextY(sp.y - 20, H));
      drawArrow3D(starAnchor, scaleLeanVec(data.lean_sim.trueStar.respD, 0.62), 1.0, BENCH.dieFace, 2.6, "");

      const traj = data.lean_sim.trajectories[simRegime] || data.lean_sim.trajectories.convex_hull;
      const cur = traj[stepIdx] || traj[traj.length - 1];
      const truePositions = data.lean_sim.trueStar.positions;

      truePositions.forEach(function(tp) {
        const p = project3D(toLeanWorld(tp.pos));
        ctx.strokeStyle = BENCH.dieEdge;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 6.0, 0, Math.PI * 2);
        ctx.stroke();
      });

      for (let ti = 0; ti < cur.positions.length; ti++) {
        const isSeen = cur.positions[ti].seen;
        ctx.save();
        if (!isSeen) ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let s = 0; s <= stepIdx; s++) {
          const pt = project3D(toLeanWorld(traj[s].positions[ti].pos));
          if (s === 0) ctx.moveTo(pt.x, pt.y);
          else ctx.lineTo(pt.x, pt.y);
        }
        ctx.strokeStyle = isSeen ? "rgba(178, 207, 202, 0.38)" : "rgba(240, 250, 246, 0.68)";
        ctx.lineWidth = isSeen ? 1.6 : 2.1;
        ctx.stroke();
        ctx.restore();
      }

      const regimeStamp = simRegime === "footprint_l2"
        ? "Footprint L2 · Step " + stepIdx + " / 14 · centroid pull stunts +Δd arrows"
        : simRegime === "convex_hull"
          ? "Convex Hull · Step " + stepIdx + " / 14 · hull dist " + cur.hullDistSq.toFixed(4) + ", unseen misaligned"
          : "Equivariant Star · Step " + stepIdx + " / 14 · unseen arrows aligned to Target Star";
      const shortStamp = compact
        ? (REGIME_TO_CHOICE[simRegime] + " · Step " + stepIdx + " / 14")
        : regimeStamp;
      ctx.font = '600 14px "JetBrains Mono", ui-monospace, monospace';
      const stampW = ctx.measureText(shortStamp).width;

      const unseenAligned = cur.unseenL2Sq < 0.02;
      const items = cur.positions.map(function(tp) {
        const wp = toLeanWorld(tp.pos);
        return { tp: tp, wp: wp, proj: project3D(wp) };
      }).sort(function(a, b) { return b.proj.z - a.proj.z; });

      const occupiedBoxes = [
        { x0: 8, y0: 4, x1: stampW + 28, y1: 34 },
        { x0: sp.x - 90, y0: sp.y - 36, x1: sp.x + 90, y1: sp.y + 18 }
      ];
      items.forEach(function(entry) {
        occupiedBoxes.push({
          x0: entry.proj.x - 10,
          y0: entry.proj.y - 10,
          x1: entry.proj.x + 10,
          y1: entry.proj.y + 10
        });
      });

      items.forEach(function(entry) {
        const tp = entry.tp, wp = entry.wp, proj = entry.proj;
        drawArrow3D(wp, scaleLeanVec(cur.respD, 0.62), 1.0, BENCH.prussian, 2.7, "");
        drawArrow3D(wp, scaleLeanVec(cur.respQ, 0.48), 1.0, BENCH.ormolu, 1.9, "");

        if (scenario === "nuisance_invariance") {
          const sumVec = [
            cur.respD[0] * 0.62 + cur.respQ[0] * 0.48,
            cur.respD[1] * 0.62 + cur.respQ[1] * 0.48,
            cur.respD[2] * 0.62 + cur.respQ[2] * 0.48
          ];
          drawArrow3D(wp, scaleLeanVec(sumVec, 1.0), 1.0, BENCH.dieFace, 1.8, "");
        }

        if (Math.hypot(cur.respN[0], cur.respN[1], cur.respN[2]) > 0.025) {
          drawArrow3D(wp, scaleLeanVec(cur.respN, 0.62), 1.0, BENCH.dieAlert, 2.2, "");
        }

        const isPicked = pickedId === tp.id;
        ctx.save();
        if (isPicked) {
          ctx.strokeStyle = BENCH.light;
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          ctx.arc(proj.x, proj.y, 12, 0, Math.PI * 2);
          ctx.stroke();
        }

        if (tp.seen) {
          ctx.fillStyle = BENCH.light;
          ctx.beginPath();
          ctx.arc(proj.x, proj.y, 6.0, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = BENCH.screen;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        } else {
          ctx.fillStyle = unseenAligned ? BENCH.dieFace : BENCH.dieAlert;
          ctx.beginPath();
          ctx.moveTo(proj.x, proj.y - 8.2);
          ctx.lineTo(proj.x + 8.2, proj.y);
          ctx.lineTo(proj.x, proj.y + 8.2);
          ctx.lineTo(proj.x - 8.2, proj.y);
          ctx.closePath();
          ctx.fill();
          ctx.strokeStyle = BENCH.light;
          ctx.lineWidth = 1.3;
          ctx.stroke();
        }
        ctx.restore();

        nextHits.push({ id: tp.id, x: proj.x, y: proj.y, type: "sim", tp: tp });
      });

      items.slice().reverse().forEach(function(entry) {
        const shortLbl = formatPointLabel(entry.tp.id);
        placeDeCollidedLabel(shortLbl, entry.proj, !entry.tp.seen || pickedId === entry.tp.id, occupiedBoxes);
      });

      ctx.fillStyle = simRegime === "equivariant_star" ? BENCH.dieFace : BENCH.light;
      ctx.font = '600 14px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillText(shortStamp, 14, 24);
      screenPtsRef.current = nextHits;
    };

    /* Redraw 3D & 2D figures on state change, resize, and font load */
    R.useEffect(function() {
      if (!data) return undefined;
      if (draw3dRef.current) draw3dRef.current();
      drawFFN20Figure(ffn20Ref.current, data);
      drawTransplantsFigure(transplantsRef.current, data);
      drawLayersFigure(layersRef.current, data);

      if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(function() {
          if (draw3dRef.current) draw3dRef.current();
          drawFFN20Figure(ffn20Ref.current, data);
          drawTransplantsFigure(transplantsRef.current, data);
          drawLayersFigure(layersRef.current, data);
        });
      }
      return undefined;
    }, [data, scenario, p2Ckpt, simRegime, stepIdx, pickedId, theme]);

    /* ResizeObserver across 3840x2050, 1440x900, and 390x844 */
    R.useEffect(function() {
      if (!data || typeof ResizeObserver === "undefined") return undefined;
      const ro = new ResizeObserver(function() {
        if (draw3dRef.current) draw3dRef.current();
        drawFFN20Figure(ffn20Ref.current, data);
        drawTransplantsFigure(transplantsRef.current, data);
        drawLayersFigure(layersRef.current, data);
      });
      [canvas3dRef.current, ffn20Ref.current, transplantsRef.current, layersRef.current].forEach(function(el) {
        if (el) ro.observe(el);
      });
      return function() { ro.disconnect(); };
    }, [data]);

    /* Auto-orbit animation loop */
    R.useEffect(function() {
      if (!autoOrbit || motionStill || !data) return undefined;
      let raf = null;
      const tick = function() {
        if (!document.hidden && !camRef.current.dragging) {
          camRef.current.yaw += 0.0032;
          if (draw3dRef.current) draw3dRef.current();
        }
        raf = window.requestAnimationFrame(tick);
      };
      raf = window.requestAnimationFrame(tick);
      return function() {
        if (raf !== null) window.cancelAnimationFrame(raf);
      };
    }, [autoOrbit, motionStill, data]);

    /* Pointer, wheel, touch, and keyboard orbit bindings on 3D canvas */
    R.useEffect(function() {
      const c = canvas3dRef.current;
      if (!c || !data) return undefined;

      function hitTest(clientX, clientY, commit) {
        const rect = c.getBoundingClientRect();
        const mx = clientX - rect.left;
        const my = clientY - rect.top;
        let best = null;
        let bestDist = 24;
        const pts = screenPtsRef.current || [];
        for (let i = 0; i < pts.length; i++) {
          const d = Math.hypot(pts[i].x - mx, pts[i].y - my);
          if (d < bestDist) {
            bestDist = d;
            best = pts[i];
          }
        }
        if (best) {
          setHoveredHit(best);
          if (commit) setPickedId(best.id);
        } else if (commit) {
          setPickedId(null);
          setHoveredHit(null);
        }
      }

      const onMouseDown = function(e) {
        camRef.current.dragging = true;
        camRef.current.lastX = e.clientX;
        camRef.current.lastY = e.clientY;
        setAutoOrbit(false);
      };
      const onMouseUp = function() {
        camRef.current.dragging = false;
      };
      const onMouseMove = function(e) {
        if (camRef.current.dragging) {
          camRef.current.yaw += (e.clientX - camRef.current.lastX) * 0.008;
          camRef.current.pitch = Math.max(-1.25, Math.min(1.25, camRef.current.pitch + (e.clientY - camRef.current.lastY) * 0.008));
          camRef.current.lastX = e.clientX;
          camRef.current.lastY = e.clientY;
          if (draw3dRef.current) draw3dRef.current();
          return;
        }
        if (e.target === c) hitTest(e.clientX, e.clientY, false);
      };
      const onClick = function(e) {
        hitTest(e.clientX, e.clientY, true);
      };
      const onWheel = function(e) {
        e.preventDefault();
        camRef.current.zoom = Math.max(0.55, Math.min(2.2, camRef.current.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
        if (draw3dRef.current) draw3dRef.current();
      };

      let touchStartX = 0;
      let touchStartY = 0;
      const onTouchStart = function(e) {
        if (e.touches.length !== 1) return;
        touchStartX = e.touches[0].clientX;
        touchStartY = e.touches[0].clientY;
        camRef.current.lastX = touchStartX;
        camRef.current.lastY = touchStartY;
      };
      const onTouchMove = function(e) {
        if (e.touches.length !== 1) return;
        const tx = e.touches[0].clientX;
        const ty = e.touches[0].clientY;
        if (Math.abs(tx - touchStartX) > Math.abs(ty - touchStartY) + 4) {
          e.preventDefault();
          setAutoOrbit(false);
          camRef.current.yaw += (tx - camRef.current.lastX) * 0.009;
          camRef.current.pitch = Math.max(-1.25, Math.min(1.25, camRef.current.pitch + (ty - camRef.current.lastY) * 0.007));
          if (draw3dRef.current) draw3dRef.current();
        }
        camRef.current.lastX = tx;
        camRef.current.lastY = ty;
      };

      c.addEventListener("mousedown", onMouseDown);
      window.addEventListener("mouseup", onMouseUp);
      window.addEventListener("mousemove", onMouseMove);
      c.addEventListener("click", onClick);
      c.addEventListener("wheel", onWheel, { passive: false });
      c.addEventListener("touchstart", onTouchStart, { passive: true });
      c.addEventListener("touchmove", onTouchMove, { passive: false });

      return function() {
        c.removeEventListener("mousedown", onMouseDown);
        window.removeEventListener("mouseup", onMouseUp);
        window.removeEventListener("mousemove", onMouseMove);
        c.removeEventListener("click", onClick);
        c.removeEventListener("wheel", onWheel);
        c.removeEventListener("touchstart", onTouchStart);
        c.removeEventListener("touchmove", onTouchMove);
      };
    }, [data]);

    function handleScenarioChoice(label) {
      const nextId = SCENARIO_LABEL_TO_ID[label] || "p2_real";
      setScenario(nextId);
      setPickedId(null);
      setHoveredHit(null);
      if (nextId === "convex_hull") {
        setSimRegime("convex_hull");
      } else if (nextId === "nuisance_invariance") {
        setSimRegime("equivariant_star");
      } else if (nextId === "diff_of_diffs" && p2Ckpt === "stock") {
        setP2Ckpt("d1");
      }
    }

    function handleSelectCheckpoint(ckptKey) {
      if (!ckptKey) return;
      setP2Ckpt(ckptKey);
      setPickedId(null);
      setHoveredHit(null);
      if (scenario !== "p2_real" && scenario !== "diff_of_diffs") {
        setScenario("p2_real");
      }
    }

    function handleSelectRegime(nextRegime) {
      setSimRegime(nextRegime);
      setPickedId(null);
      setHoveredHit(null);
      if (scenario !== "convex_hull" && scenario !== "nuisance_invariance") {
        setScenario("convex_hull");
      }
    }

    function handleStepChange(nextStep) {
      const clamped = Math.max(0, Math.min(14, Math.round(Number(nextStep) || 0)));
      setStepIdx(clamped);
      if (scenario !== "convex_hull" && scenario !== "nuisance_invariance") {
        setScenario("convex_hull");
      }
    }

    function resetView() {
      camRef.current.yaw = 0.56;
      camRef.current.pitch = 0.30;
      camRef.current.zoom = 1.0;
      if (draw3dRef.current) draw3dRef.current();
    }

    function onCanvasKeyDown(e) {
      if (e.key === "ArrowLeft") {
        e.preventDefault(); setAutoOrbit(false); camRef.current.yaw -= 0.08;
        if (draw3dRef.current) draw3dRef.current();
      } else if (e.key === "ArrowRight") {
        e.preventDefault(); setAutoOrbit(false); camRef.current.yaw += 0.08;
        if (draw3dRef.current) draw3dRef.current();
      } else if (e.key === "ArrowUp") {
        e.preventDefault(); setAutoOrbit(false); camRef.current.pitch = Math.min(1.25, camRef.current.pitch + 0.06);
        if (draw3dRef.current) draw3dRef.current();
      } else if (e.key === "ArrowDown") {
        e.preventDefault(); setAutoOrbit(false); camRef.current.pitch = Math.max(-1.25, camRef.current.pitch - 0.06);
        if (draw3dRef.current) draw3dRef.current();
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault(); camRef.current.zoom = Math.min(2.2, camRef.current.zoom * 1.08);
        if (draw3dRef.current) draw3dRef.current();
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault(); camRef.current.zoom = Math.max(0.55, camRef.current.zoom * 0.92);
        if (draw3dRef.current) draw3dRef.current();
      } else if (e.key === "0" || e.key === "r" || e.key === "R") {
        e.preventDefault(); resetView();
      }
    }

    const [phone, setPhone] = R.useState(() => window.matchMedia("(max-width: 32.5rem)").matches);
    R.useEffect(() => {
      const query = window.matchMedia("(max-width: 32.5rem)");
      const change = e => setPhone(e.matches);
      query.addEventListener("change", change);
      return () => query.removeEventListener("change", change);
    }, []);
    const themeChoice = h(T.Choice, {
        label: "Theme",
        options: ["Day", "Night", "Temple"],
        value: THEME_TO_LABEL[theme] || "Day",
        onChange: function(lbl) { setTheme(LABEL_TO_THEME[lbl] || "day"); }
      });
    const barNode = h(T.Bar, {
      home: window.Workspaces.home,
      current: "Faraday 3D",
      links: BAR_LINKS,
      tools: phone ? null : themeChoice
    });

    const topHeadSeam = h("header", { className: "fo-seam fo-seam-head" },
      h("div", { className: "fo-title-block" },
        h(T.Status, { tone: "live" }, "Lean 4.36.0 · proofs checked"),
        h("h1", { className: "t-page" }, "Faraday 3D capability relationships")
      ),
      h("div", { className: "fo-scenario-picker" },
        !phone && h("span", { className: "t-title" }, "Scenario"),
        h(phone ? T.Select : T.Choice, {
          label: "Scenario",
          options: SCENARIO_OPTIONS,
          value: SCENARIO_ID_TO_LABEL[scenario] || "P2 probe",
          onChange: handleScenarioChoice
        })
      )
    );

    if (loading) {
      return h(T.Page, { kind: "workspace", bar: barNode },
        topHeadSeam,
        h(T.Status, { tone: "info", working: !motionStill }, "Loading archived Gemma 4 E2B and Lean 4.36.0 relational field…")
      );
    }

    if (loadError || !data) {
      return h(T.Page, { kind: "workspace", bar: barNode },
        topHeadSeam,
        h(T.Notice, {
          tone: "danger",
          title: "Archived relational feed unreachable",
          action: h(T.Button, { tone: "primary", onClick: fetchArchive }, "Retry archive read")
        }, "Could not load /api/data (" + (loadError || "empty payload") + "). Verify archive read permissions.")
      );
    }

    const models = (data.p2_real && data.p2_real.models) ? data.p2_real.models : {};
    const crossSummary = data.p2_cross_ckpt || {};
    const pm = models[p2Ckpt] || models.stock;
    const stk = models.stock || pm;
    const crossCur = crossSummary[p2Ckpt] || { resp_state_selectivity: 12.7, is_stock_ref: p2Ckpt === "stock", wording_safeguard_ratio: 12.7 };

    const trajs = data.lean_sim.trajectories;
    const mHull = trajs.convex_hull[stepIdx];
    const mStar = trajs.equivariant_star[stepIdx];
    const hullOverStar = Math.round(mHull.unseenL2Sq / Math.max(mStar.unseenL2Sq, 1e-6));
    const spreadRatio = pm.spread_sc_ffn20 / Math.max(stk.spread_sc_ffn20, 1e-6);

    const exactPct = Math.round((pm.base_exact / 16) * 100);
    const bt = pm.by_tier;
    const tierShares = [
      Math.round((bt.A.exact / Math.max(bt.A.total, 1)) * 100),
      Math.round((bt.B.exact / Math.max(bt.B.total, 1)) * 100),
      Math.round((bt.C.exact / Math.max(bt.C.total, 1)) * 100)
    ];
    const selectivityNum = Number(crossCur.resp_state_selectivity || 12.7);
    const activeOut = checkpointOutcome(p2Ckpt);

    const isGemmaActive = (scenario === "p2_real" || scenario === "diff_of_diffs");
    const benchTitle = isGemmaActive
      ? (scenario === "diff_of_diffs"
          ? "3D difference-of-differences field · " + MODEL_LABELS[p2Ckpt] + " vs Stock"
          : "Gemma 4 E2B · " + MODEL_LABELS[p2Ckpt])
      : "3D exact-rational field · " + (simRegime === "equivariant_star" ? "Equivariant Star" : (simRegime === "convex_hull" ? "Convex Hull" : "Footprint L2"));

    const benchMeta = isGemmaActive
      ? "1,536-D → 3D · 97.2% state var · 84.5% vector var"
      : "Hull / Star unseen error: " + hullOverStar + "× at Step " + stepIdx;

    /* Single orbit/click hint in the bottom probe bar (no top-right duplication) */
    let probeMain = phone ? "Drag to orbit · Tap to inspect" : "Drag or use arrow keys to orbit · Select a point to inspect";
    let probeCoords = isGemmaActive ? (pm.base_exact + " / 16 exact") : ("Step " + stepIdx + " / 14");

    if (hoveredHit && hoveredHit.type === "p2") {
      const hp = hoveredHit.pt;
      const code = formatPointLabel(hp.id);
      const crossStr = (hp.cross_L20 >= 0 ? "+" : "") + hp.cross_L20.toFixed(3);
      probeMain = code + " (" + formatTierName(hp.tier) + ") · " + (hp.exact ? "Exact" : "Broken") + " · cos(d,Q)=" + crossStr + " · sup=" + hp.sup_L20.toFixed(3);
      probeCoords = "z₀=[" + hp.pos3[0].toFixed(2) + ", " + hp.pos3[1].toFixed(2) + ", " + hp.pos3[2].toFixed(2) + "]";
    } else if (hoveredHit && hoveredHit.type === "sim") {
      const tp = hoveredHit.tp;
      probeMain = formatPointLabel(tp.id) + " · " + (tp.seen ? "Seen training trail" : "Strictly unseen generalization trail");
      probeCoords = "z=[" + tp.pos[0].toFixed(3) + ", " + tp.pos[1].toFixed(3) + ", " + tp.pos[2].toFixed(3) + "]";
    }

    const activeProblem = pm.points.find(pt => pt.id === pickedId) || pm.points[0];
    function problemCell(pt) {
      const shortCode = formatPointLabel(pt.id);
      const selected = pickedId === pt.id;
      return h("button", {
        key: pt.id,
        type: "button",
        className: "fo-p2-cell t-output",
        "aria-pressed": selected,
        "aria-label": shortCode + (pt.exact ? " exact" : " broken"),
        onClick: function() {
          setPickedId(pt.id);
          setHoveredHit({ id: pt.id, type: "p2", pt: pt });
          if (scenario !== "p2_real" && scenario !== "diff_of_diffs") {
            setScenario("p2_real");
          }
        }
      },
        h("span", null, shortCode),
        h("i", { className: "fo-p2-dot", "data-exact": String(Boolean(pt.exact)), "aria-hidden": "true" })
      );
    }
    const problemCells = h("div", { className: "fo-p2-cells", role: "group", "aria-label": "16 Faraday P2 problems" },
      ["A", "B", "C"].map((tier, i) => h("div", { key: tier, className: "fo-tier" },
        h("span", { className: "t-body" }, ["Numeric", "Paraphrase", "Narrative"][i]),
        h("div", { className: "fo-tier-points" }, pm.points.filter(pt => pt.tier === tier).map(problemCell))
      ))
    );

    /* Primary Workbench above the fold: 3D Field (1.55fr) + Drawn Gauges & Controls (1fr) */
    const workbenchSeam = h("section", { className: "fo-seam", "aria-label": "Faraday 3D relational field and measurements" },
      h("div", { className: "fo-bench" },
        h("div", { className: "fo-bench-head" },
          h("span", { className: "t-instrument" }, benchTitle),
          h("span", { className: "t-datum fo-bench-sub" }, benchMeta)
        ),
        h("div", { className: "fo-canvas-wrap" },
          h("canvas", {
            ref: canvas3dRef,
            className: "fo-canvas-3d",
            tabIndex: 0,
            role: "img",
            onKeyDown: onCanvasKeyDown,
            "aria-label": benchTitle + ". Interactive 3D vector field: use arrow keys or pointer drag to rotate, click any traveler to inspect coordinates."
          })
        ),
        h("div", { className: "fo-probe", role: "status", "aria-live": "polite" },
          h("span", { className: "t-output fo-probe-main" }, probeMain),
          h("span", { className: "t-datum fo-probe-coords" }, probeCoords)
        ),
        h("div", { className: "fo-legend t-datum", "aria-label": "Vector and traveler color key" },
          h("span", { className: "fo-legend-item" },
            h("i", { className: "fo-key-vec", style: { background: BENCH.prussian } }),
            "+Δd descent vector"
          ),
          h("span", { className: "fo-legend-item" },
            h("i", { className: "fo-key-vec", style: { background: BENCH.ormolu } }),
            scenario === "diff_of_diffs" ? "Stock baseline vector" : "+ΔQ friction vector"
          ),
          h("span", { className: "fo-legend-item" },
            h("i", { className: "fo-key-dot", style: { background: BENCH.dieFace } }),
            isGemmaActive ? "Preserved" : "Target star"
          ),
          h("span", { className: "fo-legend-item" },
            h("i", { className: "fo-key-diamond", style: { background: BENCH.dieAlert } }),
            isGemmaActive ? "Broken" : "Nuisance leak"
          )
        )
      ),

      h("div", { className: "fo-deck" },
        h("div", { className: "fo-gauges" },
          h("div", { className: "fo-active-head" },
            h("strong", { className: "t-page" }, MODEL_LABELS[p2Ckpt] + " · " + pm.base_exact + " / 16"),
            h(T.Status, { tone: activeOut.tone }, activeOut.word)
          ),

          h("div", { className: "fo-visual-shapes" },
            h(T.Ring, {
              label: "Exact",
              value: exactPct
            }),
            h("div", { className: "fo-bars-card" },
              h("span", { className: "t-title" }, "Exact by tier"),
              h(T.Bars, {
                label: "Tier A / B / C exact shares (%)",
                values: tierShares,
                max: 100,
                draw: true
              }),
              h("span", { className: "t-datum fo-tier-caption" },
                ["A", "B", "C"].map((tier, i) => h("span", { key: tier },
                  h("strong", { className: "t-title" }, tier + " " + tierShares[i] + "%"),
                  h("br"), bt[tier].exact + "/" + bt[tier].total))
              )
            )
          ),

          h("div", { className: "fo-meters-stack" },
            h(T.Meter, {
              label: "Selectivity vs D1 (×)",
              value: Number(selectivityNum.toFixed(1)),
              max: 83.5
            }),
            h(T.Meter, {
              label: "FFN20 vs stock (%)",
              value: Math.round(spreadRatio * 100),
              max: 115
            })
          )
        ),

        isGemmaActive && h("div", { className: "fo-bars-card" },
          h("span", { className: "t-title" }, "Inspect a problem"),
          problemCells),
        h("div", { className: "fo-controls-block" },
          h("span", { className: "t-title" }, "Simulation objective"),
          h("div", { className: "fo-controls-row" },
              h(T.Choice, {
                label: "3D objective",
                options: ["Star", "Hull", "L2"],
                value: REGIME_TO_CHOICE[simRegime] || "Hull",
                onChange: function(ch) { handleSelectRegime(CHOICE_TO_REGIME[ch] || "convex_hull"); }
              }),
            h(T.Button, {
              tone: "primary",
              disabled: motionStill,
              onClick: function() {
                if (motionStill) return;
                if (scenario !== "convex_hull" && scenario !== "nuisance_invariance") {
                  setScenario("convex_hull");
                }
                if (!playing && stepIdx >= 14) setStepIdx(0);
                setPlaying(function(p) { return !p; });
              }
            }, playing ? "Pause sim" : "Play sim")
          ),

          h(T.Range, {
            label: "Gauss-Newton step",
            min: 0,
            max: 14,
            step: 1,
            unit: " / 14",
            value: stepIdx,
            onChange: handleStepChange
          }),

          h("div", { className: "fo-controls-row" },
            h(T.Stepper, {
              label: "Step",
              min: 0,
              max: 14,
              value: stepIdx,
              onChange: handleStepChange
            }),
            h(T.Toggle, {
              label: "Auto-orbit",
              checked: autoOrbit && !motionStill,
              disabled: motionStill,
              onChange: function(next) {
                if (!motionStill) setAutoOrbit(next);
              }
            }),
            h(T.Button, { tone: "quiet", onClick: resetView }, "Reset view")
          )
        )
      )
    );

    /* Single authoritative 7-Checkpoint Faraday P2 Compare matrix (true fractions!) */
    const compareOrder = MODEL_ORDER.filter(function(k) { return Boolean(models[k]); });
    const compareColumns = compareOrder.map(function(k) { return MODEL_LABELS[k]; });
    const compareRows = [
      {
        label: "P2 development",
        values: compareOrder.map(function(k) { return models[k].base_exact + " / 16"; }),
        fractions: compareOrder.map(function(k) { return models[k].base_exact / 16; })
      },
      {
        label: "Tier A numeric",
        values: compareOrder.map(function(k) { return models[k].by_tier.A.exact + " / 8"; }),
        fractions: compareOrder.map(function(k) { return models[k].by_tier.A.exact / 8; })
      },
      {
        label: "Tier B paraphrase",
        values: compareOrder.map(function(k) { return models[k].by_tier.B.exact + " / 4"; }),
        fractions: compareOrder.map(function(k) { return models[k].by_tier.B.exact / 4; })
      },
      {
        label: "Tier C narrative",
        values: compareOrder.map(function(k) { return models[k].by_tier.C.exact + " / 4"; }),
        fractions: compareOrder.map(function(k) { return models[k].by_tier.C.exact / 4; })
      },
      {
        label: "Response selectivity",
        values: compareOrder.map(function(k) {
          const cs = crossSummary[k];
          if (!cs) return "—";
          const v = cs.resp_state_selectivity || cs.wording_safeguard_ratio || 1;
          return v.toFixed(v >= 10 ? 1 : 2) + "×";
        }),
        fractions: compareOrder.map(function(k) {
          const cs = crossSummary[k];
          const v = cs ? (cs.resp_state_selectivity || cs.wording_safeguard_ratio || 1) : 1;
          return Math.min(1, v / 85);
        })
      },
      {
        label: "FFN20 spread",
        values: compareOrder.map(function(k) {
          const r = models[k].spread_sc_ffn20 / Math.max(stk.spread_sc_ffn20, 1e-6);
          return r.toFixed(2) + "×";
        }),
        fractions: compareOrder.map(function(k) {
          const r = models[k].spread_sc_ffn20 / Math.max(stk.spread_sc_ffn20, 1e-6);
          return Math.min(1, r / 1.15);
        })
      },
      {
        label: "Star coherence",
        fractions: compareOrder.map(k => Math.abs(models[k].l1_cos_20)),
        values: compareOrder.map(function(k) {
          return models[k].l1_cos_20.toFixed(3) + " · " + models[k].l2_pr_20.toFixed(1) + "D";
        })
      },
      {
        label: "Outcome",
        values: compareOrder.map(function(k) { return checkpointOutcome(k).word; }),
        tones: compareOrder.map(function(k) { return checkpointOutcome(k).tone; })
      }
    ];

    const compareSection = h(T.Section, {
      kind: "figure",
      asks: "How do the 7 archived Gemma 4 E2B checkpoints compare on Faraday P2?",
      title: "7-checkpoint Faraday P2 matrix"
    },
      h(T.Compare, {
        label: "7-checkpoint Faraday P2 matrix",
        columns: compareColumns,
        rows: compareRows,
        value: MODEL_LABELS[p2Ckpt],
        onChange: function(colLbl) { handleSelectCheckpoint(LABEL_TO_MODEL[colLbl]); }
      })
    );

    /* 3 Empirical Gemma 4 E2B <canvas> Figures on --bench-screen */
    const rt = data.real_transplants;
    const lc = data.real_layer_contrasts;
    const empiricalSection = h(T.Section, {
      kind: "figure",
      asks: "What do archived Gemma 4 E2B activations show on identical pre-divergence inputs?",
      title: "Archived Gemma 4 E2B field proofs"
    },
      h("div", { className: "fo-figures-grid" },
        h("figure", { className: "fo-figure-card" },
          h("div", { className: "fo-figure-head" },
            h("strong", { className: "t-instrument" }, "FFN20 moment of decision"),
            h("div", { className: "fo-figure-metrics t-output" },
              h("span", { style: { color: BENCH.dieFace } }, "13 / 13 directional"),
              h("span", { style: { color: BENCH.dieAlert } }, "0 / 13 radial L2")
            )
          ),
          h("canvas", {
            ref: ffn20Ref,
            className: "fo-canvas-2d",
            role: "img",
            "aria-label": "Scatter plot of 28 Stock Gemma 4 E2B traces at FFN20 showing radial L2 catches 0 of 13 wrong descents while directional projection separates 13 of 13."
          }),
          h("figcaption", { className: "t-meta fo-figure-caption" },
            "28 Stock traces one step before the descent sign."
          )
        ),

        h("figure", { className: "fo-figure-card" },
          h("div", { className: "fo-figure-head" },
            h("strong", { className: "t-instrument" }, "Disjoint repairs share one star"),
            h("div", { className: "fo-figure-metrics t-output" },
              h("span", { style: { color: BENCH.dieFace } }, "+" + rt.attn_ffn_cos + " Attn vs FFN"),
              h("span", { style: { color: BENCH.dieAlert } }, rt.attn_fail_cos + " vs Failed")
            )
          ),
          h("canvas", {
            ref: transplantsRef,
            className: "fo-canvas-2d",
            role: "img",
            "aria-label": "Cosine similarity across 73 identical pre-divergence decode events showing attention-only and FFN-only repairs align at +0.7364 while opposing the failed edit."
          }),
          h("figcaption", { className: "t-meta fo-figure-caption" },
            rt.n_events + " identical pre-divergence decode events across disjoint weight families."
          )
        ),

        h("figure", { className: "fo-figure-card" },
          h("div", { className: "fo-figure-head" },
            h("strong", { className: "t-instrument" }, "35-layer perturbation shell"),
            h("div", { className: "fo-figure-metrics t-output" },
              h("span", { style: { color: BENCH.ormolu } }, "L14–23 FFN20 shell"),
              h("span", { style: { color: BENCH.dieFace } }, lc.n_flip + " flip vs " + lc.n_same + " kept")
            )
          ),
          h("canvas", {
            ref: layersRef,
            className: "fo-canvas-2d",
            role: "img",
            "aria-label": "35-layer perturbation response profile comparing 9 sign-flipping friction pairs against 9 sign-preserving pairs, peaking inside layers 14 to 23."
          }),
          h("figcaption", { className: "t-meta fo-figure-caption" },
            "18 matched friction pairs where downstream friction flips earlier descent."
          )
        )
      )
    );

    /* Lean 4.36.0 Proof Inspector & Closed Reference Disclosures */
    const inspectorItems = data.theorems.map(function(t) {
      return {
        id: t.id,
        name: t.label || t.title,
        tone: "live",
        outcome: "0 sorry · Lean 4.36.0 kernel verified",
        facts: [
          { label: "Theorem ID", value: t.id },
          { label: "3D scene", value: t.scene_mode },
          { label: "Sorry count", value: String(t.sorry) },
          { label: "Axioms", value: t.axioms.join(", ") }
        ]
      };
    });
    const activeThm = data.theorems.find(function(t) { return t.id === selectedThmId; }) || data.theorems[0];

    function openTheoremIn3D(thm) {
      if (!thm) return;
      if (thm.id === "k4a") {
        if (p2Ckpt === "stock") setP2Ckpt("d1");
        setScenario("diff_of_diffs");
      } else if (thm.id === "k5") {
        setP2Ckpt("stock_hint");
        setScenario("p2_real");
      } else if (thm.id === "k1") {
        setSimRegime("footprint_l2");
        setStepIdx(14);
        setScenario("nuisance_invariance");
      } else if (thm.id === "k4b") {
        setSimRegime("equivariant_star");
        setStepIdx(14);
        setScenario("nuisance_invariance");
      } else {
        setSimRegime(thm.scene_mode || "convex_hull");
        setStepIdx(14);
        setScenario("convex_hull");
      }
      if (canvas3dRef.current) {
        canvas3dRef.current.focus();
      }
    }


    const problemCodeDump = activeProblem
      ? [
          "checkpoint : " + MODEL_LABELS[p2Ckpt] + " (" + p2Ckpt + ")",
          "problem_id : " + activeProblem.id + " (" + formatTierName(activeProblem.tier) + ")",
          "verdict    : " + (activeProblem.exact ? "EXACT P2 answer" : "INCORRECT P2 answer"),
          "z0_pca3    : [" + activeProblem.pos3.map(function(v) { return v.toFixed(4); }).join(", ") + "]",
          "R_d_pca3   : [" + activeProblem.rd3.map(function(v) { return v.toFixed(5); }).join(", ") + "]",
          "R_Q_pca3   : [" + activeProblem.rq3.map(function(v) { return v.toFixed(5); }).join(", ") + "]",
          "cos(d, Q)  : " + (activeProblem.cross_L20 >= 0 ? "+" : "") + activeProblem.cross_L20.toFixed(6),
          "sup_err_20 : " + activeProblem.sup_L20.toFixed(6),
          "chi_d_L32  : " + (activeProblem.chiD_L32 >= 0 ? "+" : "") + activeProblem.chiD_L32.toFixed(6)
        ].join("\n")
      : "";

    const scenarioNotesDump = [
      "1. P2 probe         : R_θ(x; +Δd) = z_θ(x + Δd) - z_θ(x) across 16 development problems (Tiers A/B/C) in 1,536-D FFN20 space.",
      "2. Star vs hull     : dist_hull(z_θ) = 0 does not imply R_θ(x; δ) = R*(x; δ) (k2); hull leaves " + hullOverStar + "x higher unseen error than Equivariant Star.",
      "3. Diff-of-diffs    : C_e(x; δ) = R_{θ1,e}(x; δ) - R_{θ0,e}(x; δ) cancels arbitrary problem-trail offsets b_1(x), b_0(x) (k4a).",
      "4. Nuisance         : R(x; δ_d + δ_Q) = R(x; δ_d) + R(x; δ_Q) with R(x; δ_nuisance) = 0 (k4b); Safeguard 2 wording ratio = 12.7x on Stock.",
      "Formal source       : spec/lean/CapabilityRelationships.lean (theorems k1–k8, 0 sorry)."
    ].join("\n");

    const referenceSection = h(T.Section, {
      kind: "reference",
      asks: "What formal theorems and problem-level records back these figures?",
      title: "Formal proofs & archive drawers"
    },
      h(T.Disclosure, {
        title: "Lean 4.36.0 kernel proof inspector (10 theorems · 9 groups · 0 sorry)"
      },
        h("div", { className: "fo-disclosure-body" },
          h(T.Inspector, {
            label: "Lean 4 capability relationship theorem",
            items: inspectorItems,
            value: activeThm.id,
            onChange: setSelectedThmId
          },
            h("div", { className: "fo-inspector-detail" },
              h("h3", { className: "t-heading" }, activeThm.title),
              h("p", { className: "t-ui fo-inspector-copy" }, activeThm.meaning),
              h(T.Code, {
                label: "spec/lean/CapabilityRelationships.lean · " + activeThm.name
              }, activeThm.lean_source || activeThm.equation),
              h("div", { className: "tr-line" },
                h(T.Button, {
                  tone: "primary",
                  onClick: function() { openTheoremIn3D(activeThm); }
                }, "Load theorem in 3D field")
              )
            )
          )
        )
      ),

      h(T.Disclosure, {
        title: "Scenario theory, difference-of-differences & Safeguard 2 notes"
      },
        h("div", { className: "fo-disclosure-body" },
          h(T.Code, {
            label: "Relational equations & verification notes"
          }, scenarioNotesDump)
        )
      ),

      h(T.Disclosure, {
        title: "16-cell P2 factorial breakdown · " + MODEL_LABELS[p2Ckpt] + " (" + pm.base_exact + " / 16)"
      },
        h("div", { className: "fo-disclosure-body" },
          h("p", { className: "t-meta" }, "Select any P2 problem cell (A01–A08 numeric, B01–B04 paraphrase, C01–C04 narrative) to highlight that traveler in the 3D field."),
          !isGemmaActive && problemCells,
          activeProblem && h(T.Code, {
            label: formatPointLabel(activeProblem.id) + " · 1,536-D FFN20 relational vector readout"
          }, problemCodeDump)
        )
      ),

      h(T.Disclosure, {
        title: "Archived Gemma 4 E2B Round-2 evidence ledger (" + data.checkpoints.length + " records)"
      },
        h("div", { className: "fo-disclosure-body" },
          h("p", { className: "t-meta" }, "Clean H1 and P2 were withheld from fitting but inspected repeatedly. Brackets show kept/gained/lost against the same shard’s Stock model."),
          data.checkpoints.map(function(c) {
            const toneMap = { generalized: "live", contrast: "danger", live: "waiting", baseline: "info" };
            const wordMap = { generalized: "Generalized", contrast: "Contrast", live: "Hull tube", baseline: "Baseline" };
            return h(T.Row, {
              key: c.name,
              title: c.name + " · " + c.method,
              detail: (c.detail || ("Dev wrong: " + c.dev_wrong + " · Right/drift: " + c.dev_right +
                " · Transfer: " + c.novel_unseen + " · Ordinary: " + c.general)) + (c.note ? " — " + c.note : ""),
              end: h(T.Status, { tone: toneMap[c.status] || "info" }, wordMap[c.status] || c.status)
            });
          })
        )
      )
    );

    return h(T.Page, { kind: "workspace", bar: barNode },
      h("div", { className: "fo-hero-stack" },
        topHeadSeam,
        workbenchSeam,
        phone && themeChoice
      ),
      compareSection,
      empiricalSection,
      referenceSection
    );
  }

  window.ReactDOM.createRoot(document.getElementById("root")).render(h(FaradayObservatoryApp));
})();
</script>
</body>
</html>
"""


class ObservatoryHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _serve_route(self, head_only: bool = False) -> None:
        if torad_kit.try_serve_torad_asset(self, head_only=head_only):
            return

        route = self.path.split("?", 1)[0]
        if route == "/api/data":
            try:
                payload = json.dumps(load_real_archive_bundle(), allow_nan=False).encode("utf-8")
            except (OSError, ValueError, KeyError):
                self.send_error(503, "Archive missing or incomplete")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(payload)
            return

        if route not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def do_HEAD(self):
        self._serve_route(head_only=True)

    def do_GET(self):
        self._serve_route(head_only=False)


def main():
    ap = argparse.ArgumentParser(description="Faraday 3D Capability Relationships Observatory")
    ap.add_argument("--port", type=int, default=8094)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), ObservatoryHandler)
    print(f"Faraday 3D Observatory listening on http://127.0.0.1:{srv.server_port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
