#!/usr/bin/env python3
"""Rebuild the standalone offline 3D Faraday Observatory HTML (`index.html`).

Reads:
  1. Exact-rational 3D simulation directly from `lean --run spec/lean/CapabilityRelationships.lean`
     (falls back to `--sim-json <path>` if Lean is not installed on the caller's machine).
  2. Real archived Gemma 4 E2B measurements committed in this repository:
     - `studies/04-round-2-overlap/runs/descent-multiple-references-retrospective/result.json`
     - `studies/04-round-2-overlap/runs/same-input-operation-comparison/{prefix-effects,common-origin-effects,historical-direction}.json`
     - `studies/04-round-2-overlap/runs/descent-operand-identity/contrast/result.json`

Outputs a zero-dependency, zero-CDN, single-file `apps/faraday-observatory/index.html`
that opens directly via `file://` in any modern browser.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

REPO = Path(__file__).resolve().parents[2]
SPEC = REPO / "spec/lean/CapabilityRelationships.lean"
OUT_HTML = Path(__file__).resolve().parent / "index.html"


def run_lean_sim(sim_json: Path | None) -> dict:
    if sim_json is not None:
        return json.loads(sim_json.read_text(encoding="utf-8"))
    lean_bin = shutil.which("lean") or str(Path.home() / ".elan/bin/lean")
    r = subprocess.run([lean_bin, "--run", str(SPEC)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def build_bundle(lean_sim: dict) -> dict:
    pe = json.loads((REPO / "studies/04-round-2-overlap/runs/same-input-operation-comparison/prefix-effects.json").read_text())
    ce = json.loads((REPO / "studies/04-round-2-overlap/runs/same-input-operation-comparison/common-origin-effects.json").read_text())
    hd = json.loads((REPO / "studies/04-round-2-overlap/runs/same-input-operation-comparison/historical-direction.json").read_text())
    mr = json.loads((REPO / "studies/04-round-2-overlap/runs/descent-multiple-references-retrospective/result.json").read_text())
    ct = json.loads((REPO / "studies/04-round-2-overlap/runs/descent-operand-identity/contrast/result.json").read_text())

    n_layers = 35
    same_desc, same_fric = [0.0] * n_layers, [0.0] * n_layers
    flip_desc, flip_fric = [0.0] * n_layers, [0.0] * n_layers
    n_same = n_flip = 0
    for pair in ct["pairs"]:
        if pair.get("changed") != "loss":
            continue
        pl = pair.get("per_layer", {})
        ld, lf = pl.get("descent", []), pl.get("friction", [])
        if len(ld) != n_layers or len(lf) != n_layers:
            continue
        if pair.get("same_local_convention"):
            n_same += 1
            for i in range(n_layers):
                same_desc[i] += float(ld[i]); same_fric[i] += float(lf[i])
        else:
            n_flip += 1
            for i in range(n_layers):
                flip_desc[i] += float(ld[i]); flip_fric[i] += float(lf[i])
    if n_same:
        same_desc = [round(x / n_same, 5) for x in same_desc]
        same_fric = [round(x / n_same, 5) for x in same_fric]
    if n_flip:
        flip_desc = [round(x / n_flip, 5) for x in flip_desc]
        flip_fric = [round(x / n_flip, 5) for x in flip_fric]

    ffn20_points = [
        {
            "member": r["member"],
            "descent": r["descent"],
            "ke_init": float(r["group"][0]),
            "desc_gain": float(r["group"][1]),
            "nearest_correct_l2": round(float(r["nearest_correct"]), 5),
            "l2_limit": round(float(r["correct_distance_limit"]), 5),
            "l2_flagged": bool(r["nearest_flags_wrong"]),
            "dir_proj": round(float(r["midpoint_projection"]), 5),
            "dir_flagged": bool(r["midpoint_flags_wrong"]),
        }
        for r in mr["readings"]
    ]

    theorems = [
        {
            "id": "k1",
            "name": "k1_l2_footprint_prefers_broken_rule",
            "title": "Pointwise L2 Prefers Broken Rule Over Shifted Exact Rule",
            "equation": "L2([0,2,2], [0,1,2]) = 1 < 3 = L2([1,2,3], [0,1,2]),  yet  Rule([1,2,3]) = 0 < 2 = Rule([0,2,2])",
            "meaning": "Footprint distance punishes a traveler on a parallel forest trail ([1,2,3], exact +1/+1 rule) 3x harder than a traveler who broke the rule ([0,2,2], +2/0).",
            "scene_mode": "footprint_l2",
        },
        {
            "id": "k2",
            "name": "k2_convex_hull_fails_equivariance",
            "title": "Zero Convex-Hull Distance Still Violates Equivariance",
            "equation": "dist_hull(z_θ(x)) = 0  ∧  dist_hull(z_θ(x+δ)) = 0   ⇏   R_θ(x; δ) = R*(x; δ)   (⟨R_θ, s*⟩ = -1 < 0)",
            "meaning": "Even when both baseline and perturbed states lie INSIDE the spotless clean convex hull with exact 0.0 hull residual, jumping across donors can execute the exact opposite physical sign (-1 vs +1).",
            "scene_mode": "convex_hull",
        },
        {
            "id": "k3",
            "name": "k3_pure_difference_blind_to_offset",
            "title": "Converse Guardrail: Pure Difference Matching Misses Constant Readout Offset",
            "equation": "R(z + c; δ) = R(z; δ)  (0 diff error)   ∧   ‖(z + c) - z‖² = ‖c‖² > 0",
            "meaning": "Matching only differences R(x; δ) cannot see a constant shift c that breaks the final readout — proving why equivariance must be paired with a readout anchor.",
            "scene_mode": "equivariant_star",
        },
        {
            "id": "k4a",
            "name": "k4a_diff_of_diffs_cancels_baseline",
            "title": "Difference-of-Differences Cancels Arbitrary Forest-Trail Offsets",
            "equation": "C(x; δ) = [z_θ1(x+δ) - z_θ1(x)] - [z_θ0(x+δ) - z_θ0(x)]   (invariant to any b₁(x), b₀(x))",
            "meaning": "Comparing how a working model θ₁ responds to +Δd vs how Stock θ₀ responds algebraically erases prompt wording and trail coordinates.",
            "scene_mode": "equivariant_star",
        },
        {
            "id": "k4b",
            "name": "k4b_superposition_and_nuisance_invariance",
            "title": "Physical Superposition (+Δd + +ΔQ = Both) & Nuisance Invariance",
            "equation": "R(x; δ_d + δ_Q) = R(x; δ_d) + R(x; δ_Q)   ∧   R(x; δ_nuisance) = 0",
            "meaning": "A true capability star separates independent physical levers additively and remains invariant under surface paraphrases ('block' -> 'cart').",
            "scene_mode": "equivariant_star",
        },
        {
            "id": "k5",
            "name": "k5_forest_and_stars_coherence",
            "title": "Forest & Stars Coherence Theorem (Distant Trails, Rank-1 Stars)",
            "equation": "R_i = α_i s* (α_i > 0)  ⇒  ⟨R_1, R_2⟩² = ‖R_1‖²‖R_2‖²  ∧  ⟨R_1, R_2⟩ > 0  ∧  ⟨-β s*, s*⟩ < 0",
            "meaning": "Travelers on arbitrarily far-apart forest paths share exact rank-1 arrow coherence whenever guided by the same star s*, while an inverted model flips alignment negative.",
            "scene_mode": "equivariant_star",
        },
        {
            "id": "k6",
            "name": "k6a_star_objective_expansion & k6b_star_gn_strict_descent",
            "title": "Equivariant Star + Nuisance + Anchor Objective: Exact GN Strict Descent",
            "equation": "L_star(w) = ‖R_w(Δ_cap) - R*‖² + γ‖R_w(Δ_nuis)‖² + μ‖P(z_w - z*)‖²  ⇒  ΔL = -(‖Jd‖² + 2λ‖dw‖²) < 0",
            "meaning": "Exact quadratic expansion and regularized Gauss-Newton descent theorem for the combined star-alignment, nuisance-rejection, and readout-anchor objective.",
            "scene_mode": "equivariant_star",
        },
        {
            "id": "k7",
            "name": "k7_global_negation_preserves_rotation_invariants",
            "title": "Chirality Safeguard: Global Negation Preserves All O(D) Angle/Distance Invariants",
            "equation": "‖-R‖² = ‖R‖²  ∧  ⟨-R₁, -R₂⟩ = ⟨R₁, R₂⟩   yet   (-R)_sign = -R_sign",
            "meaning": "Pure rotation-invariant angle/distance matching is blind to a global sign flip (+mgd -> -mgd), proving why an asymmetric anchor (preserved friction -Q or Dual Four-Mate readout) is required.",
            "scene_mode": "equivariant_star",
        },
        {
            "id": "k8",
            "name": "k8_capability_invariance_preserves_wording_and_allows_rotation",
            "title": "Orthogonal Frame Freedom Preserves Zero-Nuisance Wording Invariance",
            "equation": "R(Δ_nuis) = 0  ⇒  (Q R)(Δ_nuis) = 0   ∧   ⟨Q R₁, Q R₂⟩ = ⟨R₁, R₂⟩   (Q ∈ O(D))",
            "meaning": "Orthogonal rotations preserve wording invariance and relative relational geometry while aligning post-bank query frames (Q23..25) to frozen shared-KV memory banks (Bank 13/14).",
            "scene_mode": "equivariant_star",
        },
    ]

    checkpoints = [
        {
            "name": "Stock Gemma 4 E2B",
            "method": "Pristine BF16 baseline",
            "dev_wrong": "0 / 15",
            "dev_right": "15 / 15",
            "novel_unseen": "3 / 12 (25%)",
            "general": "6 / 6",
            "status": "baseline",
        },
        {
            "name": "Checkpoint 390 (Whole-trace)",
            "method": "538-tensor trace backprop (Paper 4)",
            "dev_wrong": "91 J repaired (-78.1% L)",
            "dev_right": "44 J + 35/35 friction",
            "novel_unseen": "3 / 8 blind chains",
            "general": "Preserved",
            "status": "generalized",
        },
        {
            "name": "Attn-only & FFN-only Transplants",
            "method": "Disjoint 35-matrix weight swaps",
            "dev_wrong": "Both repair 11 J -> 91 J",
            "dev_right": "Cosine +0.7364 (73/73)",
            "novel_unseen": "Failed edit: -0.5526",
            "general": "Identical prefix",
            "status": "generalized",
        },
        {
            "name": "Pre-Choice FFN20 + Whole-Trace",
            "method": "Calibrated FFN20 L_pre + CarriedLedger",
            "dev_wrong": "13 / 14 (92.9%) dev",
            "dev_right": "14 / 15 descent",
            "novel_unseen": "6 / 12 (2x Stock)",
            "general": "6 / 6 exact",
            "status": "generalized",
        },
        {
            "name": "Subspace Signal + FFN20 L_pre",
            "method": "11 updates (22.7 min, 1 prompt)",
            "dev_wrong": "9 / 14 (Step 3 flip)",
            "dev_right": "13 / 15 descent",
            "novel_unseen": "5 / 12 (solved novel-11)",
            "general": "6 / 6 exact",
            "status": "generalized",
        },
        {
            "name": "Localized I/O Path (io-influence/6)",
            "method": "70-matrix identical-token I/O edit",
            "dev_wrong": "13 / 15 unseen H1",
            "dev_right": "13 / 15 unseen H1",
            "novel_unseen": "+54.3% H1 sq-err",
            "general": "18 / 18 ordinary",
            "status": "generalized",
        },
        {
            "name": "Centroid State-Matching Contrast",
            "method": "Pointwise centroid target (k1 analog)",
            "dev_wrong": "66/66 in LOO ball",
            "dev_right": "0.325 right drift",
            "novel_unseen": "1.16x selectivity",
            "general": "11 / 18 ordinary",
            "status": "contrast",
        },
        {
            "name": "3-Matrix Hub Q23..25 + Dual R+A (Arm S5)",
            "method": "3/538 tensors (0.16% of 5.1B), 0-ULP Bank 13/14",
            "dev_wrong": "21 / 30 C60-H1 (3.0x Stock)",
            "dev_right": "req 26/30, climb_add 0/30",
            "novel_unseen": "13 / 16 P2 (8/8 Tier A)",
            "general": "30/30 Cond · 18/18 Ord",
            "status": "generalized",
        },
        {
            "name": "Second-Domain Symbolic Post-Bank (Arm B3)",
            "method": "100% vocab-free Op+Time+FourMate on Q20..26",
            "dev_wrong": "15 / 24 SymH1 (6k+9g-0l)",
            "dev_right": "M_op 16 / 24 (8k+8g-0l)",
            "novel_unseen": "Hub3 B2 -> 14/30 Physics!",
            "general": "0 losses · 18/18 Ord",
            "status": "generalized",
        },
    ]

    return {
        "lean_sim": lean_sim,
        "theorems": theorems,
        "real_ffn20": {"counts": mr["counts"], "points": ffn20_points},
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
            "n_same": n_same, "n_flip": n_flip,
            "same_desc": same_desc, "same_fric": same_fric,
            "flip_desc": flip_desc, "flip_fric": flip_fric,
        },
        "checkpoints": checkpoints,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-json", type=Path, default=None)
    args = ap.parse_args()

    # Load HTML template cleanly from the repository's self-contained template below
    lean_sim = run_lean_sim(args.sim_json)
    bundle = build_bundle(lean_sim)
    data_json = json.dumps(bundle, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__EMBEDDED_FARADAY_DATA__", data_json)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote standalone offline Faraday 3D Observatory: {OUT_HTML} ({len(html):,} bytes)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Faraday Observatory — Seeing the Stars Before the Loss</title>
<style>
  :root {
    --bg: #070b14; --panel: #0d1424; --panel2: #121c30; --border: #1e2d4a;
    --text: #e6eefc; --muted: #8ea2c6; --gold: #f5b942; --teal: #38d9c0;
    --coral: #ff6b6b; --emerald: #3dd68c; --violet: #a78bfa; --cyan: #56c2ff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 20% 0%, #101b33 0%, var(--bg) 55%);
    color: var(--text); line-height: 1.45;
  }
  header {
    padding: 16px 24px; border-bottom: 1px solid var(--border);
    background: rgba(7, 11, 20, 0.92); backdrop-filter: blur(8px);
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; position: sticky; top: 0; z-index: 20;
  }
  .title-block h1 { margin: 0; font-size: 19px; font-weight: 700; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .title-block p { margin: 3px 0 0; font-size: 12.5px; color: var(--muted); }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge { font-size: 11.5px; font-weight: 600; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: var(--panel2); color: var(--text); }
  .badge.green { border-color: rgba(61,214,140,0.45); color: var(--emerald); background: rgba(61,214,140,0.09); }
  .badge.gold { border-color: rgba(245,185,66,0.45); color: var(--gold); background: rgba(245,185,66,0.09); }
  .badge.cyan { border-color: rgba(86,194,255,0.45); color: var(--cyan); background: rgba(86,194,255,0.09); }
  main { max-width: 1520px; margin: 0 auto; padding: 18px 20px 42px; display: flex; flex-direction: column; gap: 18px; }
  .grid-hero { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(340px, 0.95fr); gap: 18px; }
  @media (max-width: 1080px) { .grid-hero { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; box-shadow: 0 12px 32px rgba(0,0,0,0.32); }
  .card h2 { margin: 0 0 6px; font-size: 15px; font-weight: 700; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .sub { margin: 0 0 12px; font-size: 12.5px; color: var(--muted); }
  .controls-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }
  button.btn { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer; transition: all 0.14s ease; }
  button.btn:hover { border-color: var(--cyan); }
  button.btn.active-l2 { background: rgba(255,107,107,0.16); border-color: var(--coral); color: #ffb3b3; }
  button.btn.active-hull { background: rgba(167,139,250,0.16); border-color: var(--violet); color: #d8c8ff; }
  button.btn.active-star { background: rgba(245,185,66,0.18); border-color: var(--gold); color: #ffe099; }
  button.btn.active-play { background: rgba(61,214,140,0.16); border-color: var(--emerald); color: var(--emerald); }
  .slider-wrap { display: flex; align-items: center; gap: 10px; margin-left: auto; font-size: 12.5px; color: var(--muted); }
  input[type=range] { width: 170px; accent-color: var(--gold); }
  #canvas3d { width: 100%; height: 490px; display: block; border-radius: 10px; border: 1px solid var(--border); background: radial-gradient(circle at 50% 42%, #111d36 0%, #060911 85%); cursor: grab; }
  #canvas3d:active { cursor: grabbing; }
  .legend-row { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px; font-size: 12px; color: var(--muted); }
  .leg { display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .line-sw { width: 16px; height: 3px; border-radius: 2px; display: inline-block; }
  .metrics-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-top: 12px; }
  .metric-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; }
  .metric-box .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .metric-box .val { font-size: 17px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .metric-box .hint { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .eq-box { background: #080e1b; border: 1px solid var(--border); border-left: 3px solid var(--gold); border-radius: 9px; padding: 10px 12px; margin-bottom: 10px; font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #f3f7ff; overflow-x: auto; }
  .eq-title { font-family: inherit; font-size: 11px; color: var(--gold); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; font-weight: 700; }
  .thm-list { display: flex; flex-direction: column; gap: 8px; max-height: 455px; overflow-y: auto; padding-right: 4px; }
  .thm-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; cursor: pointer; transition: border-color 0.14s ease, transform 0.12s ease; }
  .thm-card:hover { border-color: var(--gold); transform: translateY(-1px); }
  .thm-card.selected { border-color: var(--gold); background: rgba(245,185,66,0.08); }
  .thm-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 4px; }
  .thm-id { font-family: monospace; font-size: 11.5px; font-weight: 700; color: var(--emerald); background: rgba(61,214,140,0.12); border: 1px solid rgba(61,214,140,0.35); padding: 1px 7px; border-radius: 6px; }
  .thm-name { font-size: 12.5px; font-weight: 700; color: var(--text); flex: 1; }
  .thm-eq { font-family: "JetBrains Mono", monospace; font-size: 11.2px; color: var(--cyan); background: rgba(7,11,20,0.65); padding: 5px 8px; border-radius: 6px; margin: 5px 0; overflow-x: auto; }
  .thm-desc { font-size: 12px; color: var(--muted); margin: 0; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
  @media (max-width: 1000px) { .grid-2 { grid-template-columns: 1fr; } }
  .chart-canvas { width: 100%; height: 270px; display: block; border-radius: 10px; border: 1px solid var(--border); background: #080d18; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .pill.generalized { background: rgba(61,214,140,0.14); color: var(--emerald); border: 1px solid rgba(61,214,140,0.4); }
  .pill.contrast { background: rgba(255,107,107,0.14); color: var(--coral); border: 1px solid rgba(255,107,107,0.4); }
  .pill.baseline { background: rgba(142,162,198,0.14); color: var(--muted); border: 1px solid rgba(142,162,198,0.35); }
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1><span>★</span> Faraday Observatory — Seeing the Stars Before the Loss</h1>
    <p>Self-contained offline Lean 4.36.0 exact-rational proofs &amp; 3D vector-field simulation + real archived Gemma 4 E2B measurements (torad-labs/weight-patterns-showcase)</p>
  </div>
  <div class="badges">
    <span class="badge green">Lean 4.36.0 · 8/8 Theorems · 0 sorry</span>
    <span class="badge gold">Axioms: [propext, Classical.choice, Quot.sound]</span>
    <span class="badge cyan">100% Offline · Zero External CDN</span>
  </div>
</header>

<main>
  <section class="grid-hero">
    <div class="card">
      <h2>
        <span>1. Interactive 3D "Forest &amp; Stars" Vector Field (Lean 4 Exact-Rat Simulation)</span>
        <span style="font-size:11.5px;color:var(--muted);font-weight:500;">Drag to orbit · Scroll to zoom</span>
      </h2>
      <p class="sub">
        Like Faraday's iron filings: each sphere/diamond is a traveler on its own forest trail (4 seen + 2 strictly unseen problems).
        The <strong>gold arrows</strong> show the equivariant descent response <code>R_θ(x; +Δd)</code>; watch how L2 &amp; Convex Hull enter the green box while leaving the gold arrows broken, whereas the Star Field aligns every unseen arrow onto the North Star.
      </p>
      <div class="controls-bar">
        <button id="btn-l2" class="btn" onclick="setMode('footprint_l2')">1. Footprint L2</button>
        <button id="btn-hull" class="btn" onclick="setMode('convex_hull')">2. Convex Hull</button>
        <button id="btn-star" class="btn active-star" onclick="setMode('equivariant_star')">3. Equivariant Star ★</button>
        <button id="btn-play" class="btn" onclick="togglePlay()">▶ Play</button>
        <button id="btn-orbit" class="btn active-play" onclick="toggleOrbit()">↻ Auto-Orbit</button>
        <div class="slider-wrap">
          <span>Step <strong id="step-num" style="color:var(--gold)">14</strong> / 14</span>
          <input id="step-slider" type="range" min="0" max="14" value="14" oninput="setStep(Number(this.value))" />
        </div>
      </div>
      <canvas id="canvas3d"></canvas>
      <div class="legend-row">
        <span class="leg"><span class="dot" style="background:var(--cyan)"></span> Seen travelers (4)</span>
        <span class="leg"><span class="dot" style="background:#ff66d9"></span> Strictly UNSEEN travelers (2)</span>
        <span class="leg"><span class="line-sw" style="background:var(--gold)"></span> +Δd Descent arrow R_θ(Δd)</span>
        <span class="leg"><span class="line-sw" style="background:var(--teal)"></span> +ΔQ Friction arrow R_θ(ΔQ)</span>
        <span class="leg"><span class="line-sw" style="background:var(--coral)"></span> Wording nuisance leak R_θ(nuis)</span>
        <span class="leg"><span class="line-sw" style="background:var(--emerald)"></span> Clean convex hull + True North Star ★</span>
      </div>
      <div class="metrics-grid" id="metrics-grid"></div>
    </div>

    <div class="card">
      <h2>
        <span>2. Math Equations &amp; Kernel-Verified Lean 4 Proofs</span>
        <span style="font-size:11px;color:var(--emerald);font-weight:700;">spec/lean/CapabilityRelationships.lean</span>
      </h2>
      <div class="eq-box">
        <div class="eq-title">Equivariant Response Signature &amp; Difference-of-Differences (The Stars)</div>
        R_{θ,e}(x; δ) = z_{θ,e}(x + δ) − z_{θ,e}(x)<br/>
        C_e(x; δ)     = R_{θ₁,e}(x; δ) − R_{θ₀,e}(x; δ)   &nbsp;← cancels forest trail offsets identically (k4a)<br/>
        L_star(w)     = ‖R_w(Δ_cap) − R*‖² + γ‖R_w(Δ_nuis)‖² + μ‖P(z_w − z*)‖²   (k6a/k6b)
      </div>
      <p class="sub" style="margin-bottom:8px;">Click any verified theorem to highlight its exact regime in the 3D observatory:</p>
      <div class="thm-list" id="thm-list"></div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2>3. Real Gemma 4 E2B — FFN20 Moment of Decision (28 Archived Traces)</h2>
      <p class="sub">
        Real Stock recordings at FFN20 one position before the descent operator (<code>row 312, merge 61</code>).
        <strong>Horizontal axis = Nearest-Correct L2 distance</strong> (flags <strong>0/13</strong> wrong);
        <strong>Vertical axis = Directional transformation axis</strong> (flags <strong>13/13</strong> wrong).
      </p>
      <canvas id="chart-ffn20" class="chart-canvas"></canvas>
    </div>

    <div class="card">
      <h2>4. Real Gemma 4 E2B — Disjoint Repairs Share One Star Field (73 Identical Inputs)</h2>
      <p class="sub">
        <code>same-input-operation-comparison</code>: two disjoint weight-family repairs (<strong>Attention-only</strong> vs <strong>FFN-only</strong>) share cosine <strong>+0.7364</strong> (<code>+0.7427</code> final shared input) across all <strong>73/73</strong> pre-divergence tokens — while the failed edit points opposite (<strong>−0.5526</strong> / <strong>−0.8638</strong>).
      </p>
      <canvas id="chart-transplants" class="chart-canvas"></canvas>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2>5. Real Gemma 4 E2B — 35-Layer Perturbation Field (Matched Friction Pairs)</h2>
      <p class="sub">
        From <code>descent-operand-identity/contrast/result.json</code> (18 matched friction pairs): comparing mean per-layer sensitivity when friction preserves Stock's descent sign (9 pairs) vs. when a later friction change <strong>flips Stock's earlier descent sign</strong> (9 pairs). Shaded band = layers 14–23 (FFN20 decision shell).
      </p>
      <canvas id="chart-layers" class="chart-canvas"></canvas>
    </div>

    <div class="card">
      <h2>6. Archived Generalization &amp; Contrast Checkpoints</h2>
      <p class="sub">
        Real empirical baselines from Gemma 4 E2B alongside the centroid state-matching contrast motivating equivariant capability probes.
      </p>
      <div style="overflow-x:auto;">
        <table id="ckpt-table">
          <thead>
            <tr>
              <th>Checkpoint</th><th>Unseen / Wrong</th><th>Right / Drift</th><th>Transfer</th><th>General</th><th>Role</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
const DATA = __EMBEDDED_FARADAY_DATA__;
let mode = 'equivariant_star', stepIdx = 14, playing = false, playTimer = null, autoOrbit = true;
let yaw = 0.62, pitch = 0.34, zoom = 1.0, dragging = false, lastX = 0, lastY = 0;

function init() {
  renderTheorems(); renderCheckpoints(); renderMetrics();
  drawFFN20(); drawTransplants(); drawLayers();
  setupCanvas3D(); requestAnimationFrame(loop3D);
}
function setMode(m) {
  mode = m;
  document.getElementById('btn-l2').className = 'btn' + (m === 'footprint_l2' ? ' active-l2' : '');
  document.getElementById('btn-hull').className = 'btn' + (m === 'convex_hull' ? ' active-hull' : '');
  document.getElementById('btn-star').className = 'btn' + (m === 'equivariant_star' ? ' active-star' : '');
  renderMetrics();
}
function setStep(s) { stepIdx = s; document.getElementById('step-num').textContent = String(s); document.getElementById('step-slider').value = String(s); renderMetrics(); }
function togglePlay() {
  playing = !playing;
  const b = document.getElementById('btn-play');
  b.textContent = playing ? '⏸ Pause' : '▶ Play';
  b.className = 'btn' + (playing ? ' active-play' : '');
  if (playing) {
    if (stepIdx >= 14) setStep(0);
    playTimer = setInterval(() => { if (stepIdx >= 14) setStep(0); else setStep(stepIdx + 1); }, 520);
  } else if (playTimer) { clearInterval(playTimer); playTimer = null; }
}
function toggleOrbit() { autoOrbit = !autoOrbit; document.getElementById('btn-orbit').className = 'btn' + (autoOrbit ? ' active-play' : ''); }

function renderMetrics() {
  const traj = DATA.lean_sim.trajectories[mode], m = traj[stepIdx], s0 = traj[0];
  const colorSign = m.descentDotStar > 0.85 ? 'var(--emerald)' : (m.descentDotStar > 0 ? 'var(--gold)' : 'var(--coral)');
  const colorHull = m.hullDistSq < 0.05 ? 'var(--emerald)' : 'var(--muted)';
  const colorUnseen = m.unseenL2Sq < 0.02 ? 'var(--emerald)' : (m.unseenL2Sq < 0.35 ? 'var(--gold)' : 'var(--coral)');
  const colorNuis = m.nuisanceNormSq < 0.01 ? 'var(--emerald)' : 'var(--coral)';
  document.getElementById('metrics-grid').innerHTML = `
    <div class="metric-box"><div class="lbl">Descent Star Alignment ⟨R(Δd), s*⟩</div><div class="val" style="color:${colorSign}">${m.descentDotStar >= 0 ? '+' : ''}${m.descentDotStar.toFixed(4)}</div><div class="hint">Stock: ${s0.descentDotStar.toFixed(3)} · True ★: +1.040</div></div>
    <div class="metric-box"><div class="lbl">Unseen Generalization Error</div><div class="val" style="color:${colorUnseen}">${m.unseenL2Sq.toFixed(4)}</div><div class="hint">2 strictly unseen travelers (U1, U2)</div></div>
    <div class="metric-box"><div class="lbl">Clean Convex-Hull Residual</div><div class="val" style="color:${colorHull}">${m.hullDistSq.toFixed(4)}</div><div class="hint">Notice Hull→0.0058 while Star stays broken!</div></div>
    <div class="metric-box"><div class="lbl">Descent Rule Error ‖R(Δd)−R*‖²</div><div class="val" style="color:${m.descentErrSq < 0.02 ? 'var(--emerald)' : 'var(--coral)'}">${m.descentErrSq.toFixed(4)}</div><div class="hint">Stock: ${s0.descentErrSq.toFixed(3)} → Target 0.000</div></div>
    <div class="metric-box"><div class="lbl">Wording Nuisance Leak ‖R(nuis)‖²</div><div class="val" style="color:${colorNuis}">${m.nuisanceNormSq.toFixed(4)}</div><div class="hint">"block"→"cart" invariance (Target 0.000)</div></div>
    <div class="metric-box"><div class="lbl">Friction Rule Error ‖R(ΔQ)−R*‖²</div><div class="val" style="color:var(--teal)">${m.frictionErrSq.toFixed(4)}</div><div class="hint">Preserved control operation</div></div>`;
}
function renderTheorems() {
  document.getElementById('thm-list').innerHTML = DATA.theorems.map((t, idx) => `
    <div class="thm-card ${idx === 1 ? 'selected' : ''}" onclick="selectTheorem(${idx}, '${t.scene_mode}')">
      <div class="thm-head"><span class="thm-id">${t.id} · 0 sorry</span><span class="thm-name">${t.title}</span></div>
      <div class="thm-eq">${t.equation}</div><p class="thm-desc">${t.meaning}</p>
    </div>`).join('');
}
function selectTheorem(idx, sm) {
  document.querySelectorAll('.thm-card').forEach((c, i) => c.classList.toggle('selected', i === idx));
  setMode(sm); setStep(14);
}
function renderCheckpoints() {
  document.querySelector('#ckpt-table tbody').innerHTML = DATA.checkpoints.map(c => `
    <tr><td><strong>${c.name}</strong><div style="font-size:11px;color:var(--muted)">${c.method}</div></td>
    <td>${c.dev_wrong}</td><td>${c.dev_right}</td><td>${c.novel_unseen}</td><td>${c.general}</td>
    <td><span class="pill ${c.status}">${c.status}</span></td></tr>`).join('');
}

let c3d, ctx3d;
function setupCanvas3D() {
  c3d = document.getElementById('canvas3d'); ctx3d = c3d.getContext('2d');
  const resize = () => {
    const r = c3d.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    c3d.width = Math.round(r.width * dpr); c3d.height = Math.round(r.height * dpr);
    ctx3d.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  resize();
  window.addEventListener('resize', () => { resize(); drawFFN20(); drawTransplants(); drawLayers(); });
  c3d.addEventListener('mousedown', e => { dragging = true; autoOrbit = false; document.getElementById('btn-orbit').className = 'btn'; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener('mouseup', () => { dragging = false; });
  window.addEventListener('mousemove', e => {
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.008;
    pitch = Math.max(-1.25, Math.min(1.25, pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX; lastY = e.clientY;
  });
  c3d.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(0.55, Math.min(2.2, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); }, { passive: false });
}
function project3D(p, W, H) {
  const cx = p[0] - 0.65, cy = p[1] + 0.15, cz = p[2] - 0.15;
  const cosY = Math.cos(yaw), sinY = Math.sin(yaw), cosP = Math.cos(pitch), sinP = Math.sin(pitch);
  const x1 = cx * cosY - cz * sinY, z1 = cx * sinY + cz * cosY;
  const y2 = cy * cosP - z1 * sinP, z2 = cy * sinP + z1 * cosP;
  const persp = (265 * zoom) / (6.2 + z2);
  return { x: W * 0.5 + x1 * persp, y: H * 0.52 - y2 * persp, z: z2 };
}
function drawArrow3D(ctx, W, H, p0, vec, scale, color, width, label) {
  const p1 = [p0[0] + vec[0] * scale, p0[1] + vec[1] * scale, p0[2] + vec[2] * scale];
  const a = project3D(p0, W, H), b = project3D(p1, W, H);
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy);
  if (len > 4) {
    const ux = dx / len, uy = dy / len, hs = Math.min(9, len * 0.35);
    ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(b.x, b.y);
    ctx.lineTo(b.x - ux * hs - uy * hs * 0.55, b.y - uy * hs + ux * hs * 0.55);
    ctx.lineTo(b.x - ux * hs + uy * hs * 0.55, b.y - uy * hs - ux * hs * 0.55);
    ctx.closePath(); ctx.fill();
  }
  if (label) { ctx.fillStyle = color; ctx.font = 'bold 11px Inter, sans-serif'; ctx.fillText(label, b.x + 6, b.y - 4); }
  ctx.restore();
}
function drawBox3D(ctx, W, H, x0, x1, y0, y1, z0, z1, color) {
  const pts = [[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]].map(p => project3D(p, W, H));
  const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.setLineDash([4, 3]);
  edges.forEach(([i,j]) => { ctx.beginPath(); ctx.moveTo(pts[i].x, pts[i].y); ctx.lineTo(pts[j].x, pts[j].y); ctx.stroke(); });
  ctx.restore();
}
function loop3D() { if (autoOrbit && !dragging) yaw += 0.0038; render3D(); requestAnimationFrame(loop3D); }
function render3D() {
  const W = c3d.getBoundingClientRect().width, H = c3d.getBoundingClientRect().height;
  ctx3d.clearRect(0, 0, W, H);
  ctx3d.fillStyle = 'rgba(255,255,255,0.16)';
  for (let i = 0; i < 42; i++) ctx3d.fillRect((i * 197.3) % W, (i * 93.7) % H, i % 3 === 0 ? 1.8 : 1.1, i % 3 === 0 ? 1.8 : 1.1);
  ctx3d.strokeStyle = 'rgba(60, 92, 145, 0.18)'; ctx3d.lineWidth = 1;
  for (let g = -2; g <= 3; g++) {
    const a = project3D([g,-1.3,-2], W, H), b = project3D([g,-1.3,2.5], W, H);
    ctx3d.beginPath(); ctx3d.moveTo(a.x, a.y); ctx3d.lineTo(b.x, b.y); ctx3d.stroke();
    const c = project3D([-2,-1.3,g*0.9], W, H), d = project3D([3,-1.3,g*0.9], W, H);
    ctx3d.beginPath(); ctx3d.moveTo(c.x, c.y); ctx3d.lineTo(d.x, d.y); ctx3d.stroke();
  }
  drawArrow3D(ctx3d, W, H, [0,0,0], [2.6,0,0], 1, 'rgba(245,185,66,0.45)', 1.4, 'Axis 1: +Δd Descent Star ★');
  drawArrow3D(ctx3d, W, H, [0,0,0], [0,-1.7,0], 1, 'rgba(56,217,192,0.45)', 1.4, 'Axis 2: −ΔQ Friction');
  drawArrow3D(ctx3d, W, H, [0,0,0], [0,0,2.1], 1, 'rgba(255,107,107,0.45)', 1.4, 'Axis 3: Wording Trail');
  drawBox3D(ctx3d, W, H, 0.80, 2.20, -0.35, -0.02, -0.10, 0.15, 'rgba(61, 214, 140, 0.55)');
  const hullLbl = project3D([1.5, -0.02, 0.18], W, H);
  ctx3d.fillStyle = 'rgba(61, 214, 140, 0.82)'; ctx3d.font = '600 11px Inter, sans-serif';
  ctx3d.fillText('Clean Convex Hull (seen donors)', hullLbl.x - 50, hullLbl.y - 8);
  const starAnchor = [2.35, 0.95, -0.95], sp = project3D(starAnchor, W, H);
  const grad = ctx3d.createRadialGradient(sp.x, sp.y, 1, sp.x, sp.y, 26);
  grad.addColorStop(0, 'rgba(255,232,140,0.95)'); grad.addColorStop(0.4, 'rgba(245,185,66,0.35)'); grad.addColorStop(1, 'rgba(245,185,66,0)');
  ctx3d.fillStyle = grad; ctx3d.beginPath(); ctx3d.arc(sp.x, sp.y, 26, 0, Math.PI * 2); ctx3d.fill();
  ctx3d.fillStyle = '#fff5cc'; ctx3d.font = 'bold 12px Inter, sans-serif';
  ctx3d.fillText('★ NORTH STAR R*(+Δd)=[1,0.2,0]', sp.x - 90, sp.y - 22);
  drawArrow3D(ctx3d, W, H, starAnchor, DATA.lean_sim.trueStar.respD, 0.72, '#ffe07d', 2.4, '');

  const traj = DATA.lean_sim.trajectories[mode], cur = traj[stepIdx];
  DATA.lean_sim.trueStar.positions.forEach(tp => {
    const p = project3D(tp.pos, W, H);
    ctx3d.strokeStyle = tp.seen ? 'rgba(61,214,140,0.45)' : 'rgba(255,102,217,0.45)'; ctx3d.lineWidth = 1.4;
    ctx3d.beginPath(); ctx3d.arc(p.x, p.y, 5.5, 0, Math.PI * 2); ctx3d.stroke();
  });
  for (let ti = 0; ti < cur.positions.length; ti++) {
    const isSeen = cur.positions[ti].seen;
    ctx3d.beginPath();
    for (let s = 0; s <= stepIdx; s++) {
      const pt = project3D(traj[s].positions[ti].pos, W, H);
      if (s === 0) ctx3d.moveTo(pt.x, pt.y); else ctx3d.lineTo(pt.x, pt.y);
    }
    ctx3d.strokeStyle = isSeen ? 'rgba(86,194,255,0.42)' : 'rgba(255,102,217,0.58)'; ctx3d.lineWidth = isSeen ? 1.6 : 2.1; ctx3d.stroke();
  }
  cur.positions.map((tp, idx) => ({ idx, tp, proj: project3D(tp.pos, W, H) })).sort((a, b) => b.proj.z - a.proj.z).forEach(({ tp, proj }) => {
    drawArrow3D(ctx3d, W, H, tp.pos, cur.respD, 0.68, '#f5b942', 2.7, '');
    drawArrow3D(ctx3d, W, H, tp.pos, cur.respQ, 0.52, '#38d9c0', 1.8, '');
    if (Math.hypot(...cur.respN) > 0.03) drawArrow3D(ctx3d, W, H, tp.pos, cur.respN, 0.55, '#ff6b6b', 1.6, '');
    ctx3d.save();
    if (tp.seen) {
      ctx3d.fillStyle = '#56c2ff'; ctx3d.beginPath(); ctx3d.arc(proj.x, proj.y, 5.8, 0, Math.PI * 2); ctx3d.fill();
      ctx3d.strokeStyle = '#07111f'; ctx3d.lineWidth = 1.4; ctx3d.stroke();
    } else {
      ctx3d.fillStyle = '#ff66d9'; ctx3d.beginPath();
      ctx3d.moveTo(proj.x, proj.y - 7.5); ctx3d.lineTo(proj.x + 7.5, proj.y); ctx3d.lineTo(proj.x, proj.y + 7.5); ctx3d.lineTo(proj.x - 7.5, proj.y);
      ctx3d.closePath(); ctx3d.fill(); ctx3d.strokeStyle = '#ffffff'; ctx3d.lineWidth = 1.3; ctx3d.stroke();
    }
    ctx3d.fillStyle = tp.seen ? 'rgba(215,232,255,0.85)' : '#ffb8ee';
    ctx3d.font = (tp.seen ? '500 10.5px' : '700 11px') + ' Inter, sans-serif';
    ctx3d.fillText(tp.id.replace('_seen_', ' ').replace('_unseen_', ' [UNSEEN] '), proj.x + 9, proj.y + 3);
    ctx3d.restore();
  });
  const modeLabel = mode === 'footprint_l2' ? 'FOOTPRINT L2: pulls trails to one centroid · gold +Δd arrows stay stunted!'
    : mode === 'convex_hull' ? 'CONVEX HULL: enters green box (hull=0.0058) · gold +Δd arrows STILL misaligned!'
    : 'EQUIVARIANT STAR ★: travelers keep own trails · EVERY seen & unseen gold arrow snaps to North Star!';
  ctx3d.fillStyle = 'rgba(7, 11, 20, 0.78)'; ctx3d.fillRect(12, 12, Math.min(W - 24, 590), 28);
  ctx3d.strokeStyle = mode === 'equivariant_star' ? 'rgba(245,185,66,0.6)' : (mode === 'convex_hull' ? 'rgba(167,139,250,0.6)' : 'rgba(255,107,107,0.6)');
  ctx3d.strokeRect(12, 12, Math.min(W - 24, 590), 28);
  ctx3d.fillStyle = mode === 'equivariant_star' ? '#ffe099' : (mode === 'convex_hull' ? '#d8c8ff' : '#ffb3b3');
  ctx3d.font = '600 12px Inter, sans-serif'; ctx3d.fillText(modeLabel, 22, 30);
}

function prep2D(id) {
  const c = document.getElementById(id), ctx = c.getContext('2d'), r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, r.width, r.height);
  return { ctx, W: r.width, H: r.height };
}
function drawFFN20() {
  const { ctx, W, H } = prep2D('chart-ffn20'), pad = { l: 56, r: 22, t: 24, b: 40 }, pts = DATA.real_ffn20.points;
  const maxX = Math.max(...pts.map(p => p.nearest_correct_l2), 0.35) * 1.08;
  const minY = Math.min(...pts.map(p => p.dir_proj), -0.35) * 1.15, maxY = Math.max(...pts.map(p => p.dir_proj), 0.35) * 1.15;
  const mx = x => pad.l + (x / maxX) * (W - pad.l - pad.r), my = y => H - pad.b - ((y - minY) / (maxY - minY)) * (H - pad.t - pad.b);
  ctx.strokeStyle = 'rgba(245,185,66,0.75)'; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(pad.l, my(0)); ctx.lineTo(W - pad.r, my(0)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#f5b942'; ctx.font = '600 11px Inter, sans-serif'; ctx.fillText('Directional decision boundary (13/13 wrong above!)', pad.l + 6, my(0) - 6);
  const avgLim = pts.reduce((a, p) => a + p.l2_limit, 0) / pts.length;
  ctx.strokeStyle = 'rgba(255,107,107,0.6)'; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(mx(avgLim), pad.t); ctx.lineTo(mx(avgLim), H - pad.b); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = '#ff9c9c'; ctx.fillText('L2 ball limit (0/13 wrong caught!)', mx(avgLim) - 168, pad.t + 14);
  ctx.strokeStyle = '#2c3d5e'; ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, H - pad.b); ctx.lineTo(W - pad.r, H - pad.b); ctx.stroke();
  pts.forEach(p => { ctx.fillStyle = p.descent === 'wrong' ? '#ff6b6b' : '#3dd68c'; ctx.beginPath(); ctx.arc(mx(p.nearest_correct_l2), my(p.dir_proj), 5.2, 0, Math.PI * 2); ctx.fill(); ctx.strokeStyle = '#070b14'; ctx.lineWidth = 1.1; ctx.stroke(); });
  ctx.fillStyle = '#8ea2c6'; ctx.font = '11px Inter, sans-serif'; ctx.fillText('Nearest-Correct L2 Distance at FFN20 →', W * 0.36, H - 10);
  ctx.save(); ctx.translate(15, H * 0.65); ctx.rotate(-Math.PI / 2); ctx.fillText('Directional Axis Projection →', 0, 0); ctx.restore();
  ctx.fillStyle = '#ff6b6b'; ctx.fillRect(W - 145, H - 64, 10, 10); ctx.fillStyle = '#e6eefc'; ctx.fillText('Wrong descent (13)', W - 130, H - 55);
  ctx.fillStyle = '#3dd68c'; ctx.fillRect(W - 145, H - 48, 10, 10); ctx.fillStyle = '#e6eefc'; ctx.fillText('Correct descent (15)', W - 130, H - 39);
}
function drawTransplants() {
  const { ctx, W, H } = prep2D('chart-transplants'), pad = { l: 48, r: 18, t: 24, b: 36 }, rt = DATA.real_transplants, n = rt.series_attn_ffn.length;
  const mx = i => pad.l + (i / (n - 1)) * (W - pad.l - pad.r), my = v => H - pad.b - ((v + 1.0) / 2.0) * (H - pad.t - pad.b);
  ctx.strokeStyle = 'rgba(142,162,198,0.35)'; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(pad.l, my(0)); ctx.lineTo(W - pad.r, my(0)); ctx.stroke(); ctx.setLineDash([]);
  ctx.strokeStyle = '#2c3d5e'; ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, H - pad.b); ctx.lineTo(W - pad.r, H - pad.b); ctx.stroke();
  ctx.fillStyle = '#8ea2c6'; ctx.font = '10.5px monospace'; [1.0, 0.5, 0.0, -0.5, -1.0].forEach(v => ctx.fillText(v.toFixed(1), 10, my(v) + 4));
  const plot = (arr, color, w) => { ctx.strokeStyle = color; ctx.lineWidth = w; ctx.beginPath(); arr.forEach((v, i) => i === 0 ? ctx.moveTo(mx(i), my(v)) : ctx.lineTo(mx(i), my(v))); ctx.stroke(); };
  plot(rt.series_attn_ffn, '#f5b942', 2.6); plot(rt.series_attn_fail, '#ff6b6b', 2.0); plot(rt.series_ffn_fail, '#a78bfa', 1.8);
  ctx.fillStyle = '#f5b942'; ctx.font = '600 11px Inter, sans-serif'; ctx.fillText(`Attn-only ↔ FFN-only repairs: +${rt.attn_ffn_cos} (73/73 events)`, pad.l + 8, pad.t + 14);
  ctx.fillStyle = '#ff6b6b'; ctx.fillText(`Attn-only ↔ Failed edit: ${rt.attn_fail_cos} (final: ${rt.attn_fail_last})`, pad.l + 8, H - pad.b - 12);
  ctx.fillStyle = '#8ea2c6'; ctx.font = '11px Inter, sans-serif'; ctx.fillText(`Identical Pre-Divergence Decode Events (${rt.first_event} → ${rt.last_event}, 105 merges) →`, W * 0.25, H - 10);
}
function drawLayers() {
  const { ctx, W, H } = prep2D('chart-layers'), pad = { l: 48, r: 18, t: 24, b: 36 }, lc = DATA.real_layer_contrasts, n = lc.same_desc.length;
  const maxV = Math.max(...lc.same_desc, ...lc.flip_desc, ...lc.flip_fric) * 1.12;
  const mx = i => pad.l + (i / (n - 1)) * (W - pad.l - pad.r), my = v => H - pad.b - (v / maxV) * (H - pad.t - pad.b);
  ctx.fillStyle = 'rgba(245,185,66,0.11)'; ctx.fillRect(mx(14), pad.t, mx(23) - mx(14), H - pad.t - pad.b);
  ctx.strokeStyle = 'rgba(245,185,66,0.55)'; ctx.beginPath(); ctx.moveTo(mx(20), pad.t); ctx.lineTo(mx(20), H - pad.b); ctx.stroke();
  ctx.fillStyle = '#f5b942'; ctx.font = '600 10.5px Inter, sans-serif'; ctx.fillText('L14–23 Decision Shell (FFN20)', mx(14) + 4, pad.t + 13);
  ctx.strokeStyle = '#2c3d5e'; ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, H - pad.b); ctx.lineTo(W - pad.r, H - pad.b); ctx.stroke();
  const plot = (arr, color, w) => { ctx.strokeStyle = color; ctx.lineWidth = w; ctx.beginPath(); arr.forEach((v, i) => i === 0 ? ctx.moveTo(mx(i), my(v)) : ctx.lineTo(mx(i), my(v))); ctx.stroke(); };
  plot(lc.flip_desc, '#ff6b6b', 2.4); plot(lc.same_desc, '#38d9c0', 2.2);
  ctx.fillStyle = '#ff6b6b'; ctx.font = '600 11px Inter, sans-serif'; ctx.fillText(`Sign-flipping friction pairs (n=${lc.n_flip}) — descent perturbation`, pad.l + 8, H - pad.b - 28);
  ctx.fillStyle = '#38d9c0'; ctx.fillText(`Sign-preserving friction pairs (n=${lc.n_same}) — descent perturbation`, pad.l + 8, H - pad.b - 12);
  ctx.fillStyle = '#8ea2c6'; ctx.font = '11px Inter, sans-serif'; ctx.fillText('Gemma 4 E2B Layer Index (0 → 34) →', W * 0.36, H - 10);
}
init();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
