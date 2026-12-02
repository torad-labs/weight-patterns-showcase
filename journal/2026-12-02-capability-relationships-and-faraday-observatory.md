# From Computational Traces to Capability Relationships & the Faraday 3D Observatory

December 2, 2026. This memo documents a foundational research pivot from **pointwise trace/footprint matching** toward **equivariant capability relationships**, formalized in core Lean 4 ([`spec/lean/CapabilityRelationships.lean`](../spec/lean/CapabilityRelationships.lean)) and paired with an interactive offline 3D discovery visualizer ([`apps/faraday-observatory/index.html`](../apps/faraday-observatory/index.html)).

## 1. The Core Reframing: Traces as Observations, Not Automatically Pointwise Targets

Earlier rounds showed that stored-weight edits derived from computational traces can repair reasoning errors under free generation, yet pointwise state/trace matching (both centroid L2 and convex-hull state envelopes) repeatedly exhibited a structural blind spot: a candidate model can move dramatically closer to clean donor footprints while failing to execute the underlying transformation rule on unseen inputs.

This mirrors a familiar proxy failure from speculative decoding: a confidence-threshold proxy (`cumprod(max q) < τ`) can reject valid draft tokens even when the draft distribution matches the target identically (`q == p`), because it measures confidence rather than acceptance probability. Likewise, pointwise distance `‖z_θ(x) - z_donor‖²` measures positional footprint overlap rather than the navigation rule ("copying footprints in a forest instead of recovering the stars that guided travelers along different trails").

As noted in [`journal/2026-11-15-computation-not-state-values.md`](2026-11-15-computation-not-state-values.md): *"Normalizing those values or placing them in a convex hull does not by itself turn state matching into a comparison of the transformation."*

## 2. Candidate Observable: Equivariant Input-Change Responses

For a model $\theta$, execution event $e$ on problem $x$, and a controlled physical or nuisance perturbation $\delta$ evaluated on an **identical pre-divergence history** (honoring the `175/189` crossed-history finding that late readouts track consumed history):

$$R_{\theta,e}(x;\delta) = z_{\theta,e}(x+\delta) - z_{\theta,e}(x), \qquad C_e(x;\delta) = R_{\theta_1,e}(x;\delta) - R_{\theta_0,e}(x;\delta).$$

Across a 5-arm factorial perturbation panel on the same problem $x$ (`+Δd` downhill work, `+ΔQ` friction loss, `Both` equal-and-opposite net `0 J`, `+ΔH` climb, and a `"block" → "cart"` nuisance paraphrase), a genuine capability should exhibit a coherent, additive response to the relevant physical lever (`+Δd`) and near-zero response to the nuisance paraphrase — regardless of which trail coordinates each problem starts from.

## 3. Existing Empirical Anchors Already in This Archive (Zero Retraining)

Three primary datasets in this repository already exhibit the separation between footprint distance and directional/transformation structure:

1. **FFN20 moment of decision ([`descent-multiple-references-retrospective/result.json`](../studies/04-round-2-overlap/runs/descent-multiple-references-retrospective/result.json)):** Across 28 stock development answers at FFN block 20 immediately before the descent operator (`row 312, merge 61`), nearest-correct L2 distance flagged **`0/13`** wrong descents (`1/15` valid), whereas the directional axis flagged **`13/13`** wrong descents across 15 distinct energy groups.
2. **Disjoint repairs share one pre-divergence field ([`same-input-operation-comparison/common-origin-effects.json`](../studies/04-round-2-overlap/runs/same-input-operation-comparison/common-origin-effects.json)):** Across all **`73/73`** identical pre-divergence decode events (`172..244`, 105 merges), two completely disjoint weight-family repairs (`attn-only` vs. `ffn-only`) shared displacement cosine **`+0.7364`** (`+0.7427` at the final shared input), while the failed edit pointed opposite (**`-0.5526`** / **`-0.8638`**).
3. **Matched friction perturbations ([`descent-operand-identity/contrast/result.json`](../studies/04-round-2-overlap/runs/descent-operand-identity/contrast/result.json)):** Changing only the later friction value reversed stock Gemma 4 E2B's earlier downhill sign in 9 of 18 matched pairs, exposing strong cross-operand interference in the middle-layer (`L14–23`) decision band.

## 4. Formal Lean 4 Proofs, Exact-`Rat` Simulation & 3D Observatory

- **[`spec/lean/CapabilityRelationships.lean`](../spec/lean/CapabilityRelationships.lean)** (`leanprover/lean4:v4.36.0`, zero external dependencies, `0 sorry`, `#print axioms` audited to `[propext, Classical.choice, Quot.sound]`): proves 8 exact-rational theorems (`k1`–`k6b`) covering pointwise L2 and convex-hull counterexamples, the constant-offset converse guardrail, baseline-cancelling difference-of-differences, Forest & Stars rank-1 coherence, and strict Gauss-Newton descent of the combined equivariant + nuisance + anchor objective `L_star`.
- **Executable Lean 4 simulation (`lean --run spec/lean/CapabilityRelationships.lean`):** Demonstrates in exact `Rat` arithmetic that convex-hull state matching contracts seen hull distance `1,200×` (`6.9773 → 0.0058`) while leaving unseen generalization error `188×` higher than `L_star` (`0.3011` vs. `0.0016`).
- **[`apps/faraday-observatory/index.html`](../apps/faraday-observatory/index.html):** Self-contained offline 3D observatory combining the rotatable Lean 4 vector-field simulation, clickable proof cards, and all three real archived Gemma 4 E2B charts.

## 5. Open Scientific Question & Anti-Trap-2 Discipline (Next Experiment)

Whether the capability relationship remains consistent across **brand-new unseen descent problems** — **even when the response vectors change direction or magnitude in the original 1,536-dimensional activation space** — is an **open empirical hypothesis**, not yet measured on live controlled-input factorial runs.

Crucially, we must avoid repeating the centroid mistake one level higher (forcing response vectors toward a single fixed direction when the real capability may rotate or scale across contexts). The objective is to **discover what must remain consistent in full 1,536-D** — independently of any 3D projection — by testing a four-level hierarchy of invariants from most rigid to most coordinate-free:

1. **Level 1 (Shared direction):** Cross-problem cosine of $R_{\theta,e}(x; +\Delta d)$ across unseen problems.
2. **Level 2 (Low-dimensional subspace):** Effective rank, participation ratio, and principal angles between seen and unseen response spans in full 1,536-D.
3. **Level 3 (Coordinate-free relational geometry — 100% rotation-invariant in full 1,536-D):** Within each individual unseen problem $x$, test additive superposition $\|R(\delta_d+\delta_Q) - (R(\delta_d)+R(\delta_Q))\| / \|R(\delta_d)+R(\delta_Q)\|$, anti-symmetry $\cos(R(+\Delta d), R(-\Delta d))$, nuisance ratio $\|R(\delta_{\mathrm{nuis}})\| / \|R(+\Delta d)\|$, and the **internal cross-operand angle** $\cos(R(x; +\Delta d), R(x; +\Delta Q))$ — which stays invariant even if every unseen problem rotates into a completely different subspace of $\mathbb{R}^{1536}$.
4. **Level 4 (Causal readout coupling):** Projection of $R_{\theta,e}(x; +\Delta d)$ onto each problem's own downstream readout / operator Jacobian.

Testing Levels 1–4 across stock, hint-elicited, repaired, and high-drift checkpoints is the immediate next read-only discovery experiment before designing any relational training objective.
