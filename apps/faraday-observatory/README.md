# Faraday Observatory — Offline 3D Capability Relationships Visualizer

Open [`index.html`](index.html) directly in any modern browser (zero build step, zero server, zero external CDN).

## What It Shows

1. **Interactive 3D "Forest & Stars" Vector Field:** Driven directly by the exact-rational (`Rat`) Lean 4.36.0 simulation in [`spec/lean/CapabilityRelationships.lean`](../../spec/lean/CapabilityRelationships.lean) (`lean --run`), comparing Footprint L2, Convex Hull, and Equivariant Star (`L_star`) across 4 seen and 2 strictly unseen forest travelers.
2. **Equations & Kernel-Verified Lean 4 Proof Explorer:** Click any of the 8 verified theorems (`k1`–`k6b`, `0 sorry`, `[propext, Classical.choice, Quot.sound]`) to jump the 3D scene straight to its corresponding regime.
3. **Real Archived Gemma 4 E2B Measurements (Primary Repo JSON):**
   - **FFN20 moment of decision** ([`descent-multiple-references-retrospective/result.json`](../../studies/04-round-2-overlap/runs/descent-multiple-references-retrospective/result.json)): Nearest-correct L2 distance (`0/13` wrong) vs. directional transformation axis (`13/13` wrong).
   - **73 identical pre-divergence decode events** ([`same-input-operation-comparison/common-origin-effects.json`](../../studies/04-round-2-overlap/runs/same-input-operation-comparison/common-origin-effects.json)): Disjoint `attn-only` vs. `ffn-only` repairs (`+0.7364` cosine across `73/73` events) vs. failed edit (`-0.5526`).
   - **35-layer perturbation field** ([`descent-operand-identity/contrast/result.json`](../../studies/04-round-2-overlap/runs/descent-operand-identity/contrast/result.json)): Mean per-layer sensitivity across matched friction pairs highlighting the `L14–23` / FFN20 decision shell.

## Deterministic Rebuild

```bash
python3 apps/faraday-observatory/rebuild.py
```

Requires Lean 4 (`v4.36.0`, pinned in [`lean-toolchain`](../../lean-toolchain)) and Python 3 stdlib only.
