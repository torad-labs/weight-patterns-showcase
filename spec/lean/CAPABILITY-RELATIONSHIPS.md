# Capability Relationships: Formal Lean 4 Counterexamples, Proofs & Exact-`Rat` Faraday Simulation

**Specification & executable simulator:** [`CapabilityRelationships.lean`](CapabilityRelationships.lean) (`leanprover/lean4:v4.36.0`, pinned in [`lean-toolchain`](../../lean-toolchain))  
**Interactive 3D Faraday Observatory (offline HTML):** [`apps/faraday-observatory/index.html`](../../apps/faraday-observatory/index.html)  
**Kernel & simulation auditor:** [`capability_relationships_spec.py`](../../code/signal-trace/pipeline/research_guard/capability_relationships_spec.py)  
**Research direction memos:** [`journal/2026-12-01-faraday-and-the-border-collie.md`](../../journal/2026-12-01-faraday-and-the-border-collie.md) · [`journal/2026-12-06-capability-shaping-third-technique.md`](../../journal/2026-12-06-capability-shaping-third-technique.md) · [`journal/2026-12-14-milestone-checkpoint-and-architecture.md`](../../journal/2026-12-14-milestone-checkpoint-and-architecture.md)

This specification formalizes the shift from **pointwise trace/footprint matching** to **equivariant capability relationships** ("seeing the stars, not copying footprints in the forest"). Like [`ComputationalTraining.lean`](ComputationalTraining.lean), it is **self-contained core Lean 4** (zero `import`, zero Mathlib, zero `sorry`, zero `admit`, zero user `axiom`, zero `native_decide`) over exact rational arithmetic (`Rat`).

---

## Standalone Verification & Simulation

```bash
# 1. Direct Lean 4 kernel check (exit 0, no output)
lean spec/lean/CapabilityRelationships.lean
```

```bash
# 2. Full lexical + Lean compiler + `#print axioms` audit (k1..k8) + exact-Rat simulation check
PYTHONPATH=code/signal-trace python3 code/signal-trace/pipeline/research_guard/capability_relationships_spec.py
```

```bash
# 3. Run the executable exact-rational 3D Faraday simulation directly inside Lean 4
lean --run spec/lean/CapabilityRelationships.lean
```

---

## Governing Equations

For a model $\theta$, an execution event $e$ on problem $x$, and a controlled physical or nuisance perturbation $\delta$ evaluated on an **identical pre-divergence history**:

$$R_{\theta,e}(x;\delta) = z_{\theta,e}(x+\delta) - z_{\theta,e}(x), \qquad C_e(x;\delta) = R_{\theta_1,e}(x;\delta) - R_{\theta_0,e}(x;\delta).$$

- $R_{\theta,e}(x;\delta)$ is the **equivariant response signature** (how the internal computation reacts to changing the problem by $\delta$, such as $+\Delta d$ downhill work, $+\Delta Q$ friction loss, $+\Delta H$ climb requirement, or a nuisance surface paraphrase `"block" -> "cart"`).
- $C_e(x;\delta)$ is the **difference-of-differences** between a working checkpoint $\theta_1$ and a failing baseline $\theta_0$, cancelling prompt- and trail-specific baseline offsets identically.
- The combined **Equivariant Star + Nuisance Invariance + Readout-Anchor** objective is:

$$L_{\mathrm{star}}(w) = \|R_w(\Delta_{\mathrm{cap}}) - R^*\|_2^2 + \gamma \|R_w(\Delta_{\mathrm{nuis}})\|_2^2 + \mu \|P_{\mathrm{read}}(z_w - z^*)\|_2^2, \qquad \gamma,\mu \ge 0.$$

---

## Ten Kernel-Audited Theorems (`k1`–`k8`, `#print axioms` Clean)

Every theorem below (`25` total theorems/lemmas in the file) depends **only** on Lean's standard logic axioms (`propext`, `Classical.choice`, `Quot.sound`).

| ID | Lean theorem | Mathematical invariant / counterexample proved |
| :--- | :--- | :--- |
| **(k1)** | `k1_l2_footprint_prefers_broken_rule` | Against reference `[0, 1, 2]` (rule `[+1, +1]`), pointwise L2 strictly prefers the rule-breaking trace `[0, 2, 2]` (`L2 = 1 < 3`) over the exact rule-preserving shift `[1, 2, 3]`, whereas equivariant rule loss scores `0 < 2`. |
| **(k2)** | `k2_convex_hull_fails_equivariance` | Two spotless clean donors obeying `R* = (+1, 0)` span clean hulls at `x` and `x + δ` such that a failing model achieves **exact zero** convex-hull distance at both points (`hull = 0`) while executing the **exact opposite** response `⟨R_θ, s*⟩ = -1 < 0` (`error = 4`). |
| **(k3)** | `k3_pure_difference_blind_to_offset` | Converse guardrail: shifting both `z(x)` and `z(x + δ)` by any nonzero constant offset `c` leaves `R(z + c; δ) = R(z; δ)` unchanged (`0` equivariant error) while creating readout error `‖c‖² > 0`. |
| **(k4a)** | `k4a_diff_of_diffs_cancels_baseline` | Adding any trail-specific offsets `b₁(x)` and `b₀(x)` leaves `C(x; δ) = R_{θ₁}(x; δ) - R_{θ₀}(x; δ)` identically invariant coordinate-by-coordinate. |
| **(k4b)** | `k4b_superposition_and_nuisance_invariance` | For any locally affine capability map with zero nuisance coupling, `R(x; δ_d + δ_Q) = R(x; δ_d) + R(x; δ_Q)` and `R(x; δ_nuis) = 0` identically. |
| **(k5)** | `k5_forest_and_stars_coherence` | Travelers on arbitrarily far-apart forest trails following one shared star `s*` (`R_i = α_i s*`, `α_i > 0`) achieve exact rank-1 coherence `⟨R₁, R₂⟩² = ‖R₁‖² ‖R₂‖²` with `⟨R₁, R₂⟩ > 0`, while an inverted model satisfies `⟨-β s*, s*⟩ < 0`. |
| **(k6a)** | `k6a_star_objective_expansion` | Exact quadratic expansion of `L_star` under any linear perturbation `(dS, dN, dA)` into current loss, exact gradient inner product, and PSD Gauss-Newton curvature. |
| **(k6b)** | `k6b_star_gn_strict_descent` | For any nonzero step `dw` solving the regularized Gauss-Newton normal equation (`λ > 0`, `γ, μ ≥ 0`), `L_star` strictly contracts by `‖dS‖² + γ‖dN‖² + μ‖dA‖² + 2λ‖dw‖² > 0`. |
| **(k7)** | `k7_global_negation_preserves_rotation_invariants` | Global sign negation `R ↦ -R` preserves all norms, pairwise inner products, and cosine angles (`O(D)` invariants) identically while inverting physical polarity (`+mgd ↦ -mgd`) — proving why rotation-invariant distance/angle matching alone needs an asymmetric anchor (such as preserved rough-patch friction `-Q` or downstream receiver readout). |
| **(k8)** | `k8_capability_invariance_preserves_wording_and_allows_rotation` | Orthogonal transformations on internal representation coordinates preserve zero-nuisance wording invariance (`R(Δ_nuis) = 0`) and relative relational structure while rotating the coordinate frame — foreshadowing the post-bank query-key rotational coupling formalized in `PostBankQueriesAndRAnchor.lean` and `DualFourMateAndThreeMatrixHub.lean`. |

---

## Executable Exact-`Rat` Faraday Simulation (`lean --run`)

`CapabilityRelationships.lean` executes a 14-step exact-rational (`Rat`) simulation of 6 forest travelers (4 seen + 2 strictly unseen out-of-range / paraphrase problems) initialized from a Stock-calibrated block (`-0.80` inverted descent, friction cross-leak, wording leak):

| Objective (Lean 4 exact `Rat`, Step 0 → 14) | Seen Hull Dist | Descent Star `⟨R(Δd), s*⟩` | Descent Rule Err | Wording Nuisance Leak | Unseen Generalization Error |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1. Footprint L2** | `6.9773 → 0.0173` | `-0.8600 → +0.3700` | `0.5551` | `0.1715` | `0.6603` (`413×` worse) |
| **2. Convex Hull** | `6.9773 → 0.0058` | `-0.8600 → +0.3944` | `0.5148` | `0.2188` | `0.3011` (`188×` worse) |
| **3. Equivariant Star (`L_star`)** | `6.9773 → 0.0013` | `-0.8600 → +1.0061` | **`0.0011`** | **`0.0004`** | **`0.0016`** |
