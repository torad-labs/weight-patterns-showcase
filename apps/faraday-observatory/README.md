# Faraday Observatory — Offline 3D Capability Relationships Visualizer

Open [`index.html`](index.html) directly with the sibling [shared kit](../shared/README.md) in place. The HTML contains the data and works offline. To read the source archive on each reload:

~~~bash
python3 apps/faraday-observatory/server.py
~~~

## What It Shows

1. **Interactive 3D "Forest & Stars" Vector Field:** Driven directly by the exact-rational (`Rat`) Lean 4.36.0 simulation in [`spec/lean/CapabilityRelationships.lean`](../../spec/lean/CapabilityRelationships.lean) (`lean --run`), comparing Footprint L2, Convex Hull, and Equivariant Star (`L_star`) across 4 seen and 2 strictly unseen forest travelers.
2. **Equations & Kernel-Verified Lean 4 Proof Explorer:** Use the proof inspector and “Load theorem in 3D field” for the 10 theorems in nine groups (`k1`–`k8`, `0 sorry`, `[propext, Classical.choice, Quot.sound]`) to jump the 3D scene straight to its corresponding regime.
3. **Real Archived Gemma 4 E2B Measurements (Primary Repo JSON):**
   - **FFN20 moment of decision** ([`descent-multiple-references-retrospective/result.json`](../../studies/04-round-2-overlap/runs/descent-multiple-references-retrospective/result.json)): Nearest-correct L2 distance (`0/13` wrong) vs. directional transformation axis (`13/13` wrong).
   - **73 identical pre-divergence decode events** ([`same-input-operation-comparison/common-origin-effects.json`](../../studies/04-round-2-overlap/runs/same-input-operation-comparison/common-origin-effects.json)): Disjoint `attn-only` vs. `ffn-only` repairs (`+0.7364` cosine across `73/73` events) vs. failed edit (`-0.5526`).
   - **35-layer perturbation field** ([`descent-operand-identity/contrast/result.json`](../../studies/04-round-2-overlap/runs/descent-operand-identity/contrast/result.json)): Mean per-layer sensitivity across matched friction pairs highlighting the `L14–23` / FFN20 decision shell.

4. **P2 and Phase IV:** compare seven [P2 checkpoints](../../records/development/2026-12-02-faraday-p2-probe/results/p2_observatory_3d.json) and inspect the archived [three-matrix hub](../../records/development/2026-12-14-dual-four-mate-and-hub3/) and [symbolic post-bank](../../records/development/2026-12-14-second-domain-symbolic-postbank/) results in the ledger. The December cards read the [paired ledger](../../records/retrospectives/2026-12-14-unified-paired-evidence-ledger.json) and [B3 stop correction](../../records/development/2026-12-14-second-domain-symbolic-postbank/solve_summary_erratum.json) with the stop checked against the ledger. The v6 rows derive from the [Harmony evaluation](../../records/development/2026-12-13-track1d-v6-stock-zero-dz-eval/summary.json). H1 and P2 are development panels, not independent confirmation. The simulations are not measurements.

## Deterministic Rebuild

```bash
python3 apps/faraday-observatory/rebuild.py
```

Python reads the [checked-in Lean simulation](../../records/development/2026-12-02-capability-relationships-handoff/faraday_lean_sim.json). To supply fresh output from Lean 4.36.0, pass `--sim-json FILE`. The build does not run a prover or train a model.
