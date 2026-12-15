# Formal Equations & Lean 4 Specifications of Computational Training & Capability Coupling

**Core specifications (`spec/lean/`):** `11` self-contained Lean 4 files (`leanprover/lean4:v4.36.0`, pinned in [`lean-toolchain`](../../lean-toolchain)) proving **`210` core theorems & lemmas** (`428` total across all `37` repository `.lean` files, `0` `import`, `0` Mathlib, `0` `sorry`, `0` custom axioms)  
**Kernel & lexical auditors:** [`lean_spec.py`](../../code/signal-trace/pipeline/research_guard/lean_spec.py) · [`capability_relationships_spec.py`](../../code/signal-trace/pipeline/research_guard/capability_relationships_spec.py) · [`all_lean_specs.py`](../../code/signal-trace/pipeline/research_guard/all_lean_specs.py)  
**Frozen `ComputationalTraining.lean` normalized SHA-256:** `7d220434ff0d75be6eb2fc9356cc96d67efa00d38cdd0c5f43553b664c51e8f7` (`48` named domain theorems, `77` total theorems/lemmas across Sections `(a)–(j)`)

This document indexes the exact equations formalized and machine-checked across [`spec/lean/`](.) in self-contained core Lean 4 over exact rational arithmetic (`Rat`). Every theorem and lemma is audited directly by Lean's kernel via `#print axioms` (permitting only Lean's standard logic axioms: `propext`, `Classical.choice`, `Quot.sound`), and `10` of the `11` core specifications also execute exact-`Rat` simulation witnesses via `lean --run`.

---

## Standalone Verification

```bash
# 1. Verify ComputationalTraining.lean (48 named domain theorems, frozen SHA-256)
PYTHONPATH=code/signal-trace python3 code/signal-trace/pipeline/research_guard/lean_spec.py
```

```bash
# 2. Verify CapabilityRelationships.lean (k1..k8 + exact-Rat 3D Faraday simulation)
PYTHONPATH=code/signal-trace python3 code/signal-trace/pipeline/research_guard/capability_relationships_spec.py
```

```bash
# 3. Verify all 11 core specs (210 theorems) + all companion study/record proofs (428 theorems total)
PYTHONPATH=code/signal-trace python3 code/signal-trace/pipeline/research_guard/all_lean_specs.py
```

---

## 1. Master Index of the 11 Core Lean 4 Specifications (`spec/lean/`)

| Specification File | Theorems / Lemmas | Executable `lean --run` | Core Mathematical Scope |
| :--- | ---: | :---: | :--- |
| **[`ComputationalTraining.lean`](ComputationalTraining.lean)** | `77` (`48` named) | — | Sections `(a)–(j)`: MergeIO tangent/adjoint/pullback, unified reference-anchored loss, Gauss-Newton self-healing, Kronecker PD & BF16 rounding excess, LOO non-cancelling gate, full-parameter unfreezing, coupled JVP/VJP & BF16 error-feedback conservation, Block-Jacobi scale invariance, causal forward sweep, convex-hull + resolution-ball projection (`j1–j4`), and Clean-Fisher Natural Gauss-Newton (`j5`). |
| **[`CapabilityRelationships.lean`](CapabilityRelationships.lean)** | `25` (`k1–k8`) | Yes (JSON) | Pointwise L2 (`k1`), convex-hull (`k2`), and unanchored-difference (`k3`) counterexamples; difference-of-differences baseline cancellation & superposition (`k4a–b`); Forest & Stars rank-1 coherence (`k5`); `L_star` Gauss-Newton descent (`k6a–b`); global sign-chirality blind spot of pure distance/angle metrics (`k7`) and capability-invariant rotational freedom (`k8`). See [`CAPABILITY-RELATIONSHIPS.md`](CAPABILITY-RELATIONSHIPS.md). |
| **[`InfluenceOrganization.lean`](InfluenceOrganization.lean)** | `37` (`m1–m8`) | Yes (JSON) | Signal vs. influence decoupling, cross-domain primitive organization (`U × V` low-rank routing vs. execution), PLE shortcut bypass vs. trunk transfer, and structural separation of stored state from downstream operator routing. |
| **[`EquivariantRelayAndExecution.lean`](EquivariantRelayAndExecution.lean)** | `26` (`r1–r9`) | Yes | Prospective block-19→24 address relay, query-key rotational frame invariance vs. fixed-key value selectivity, bidirectional attention-output polarity (`+` downhill / `-` friction / `-` ascent) vs. common-mode FFN pressure. |
| **[`StockZeroDzAndReceiverStars.lean`](StockZeroDzAndReceiverStars.lean)** | `16` (`t1–t7`) | Yes | Proof that positive dead-zone slack (`r_dz > 0`) permits unpenalized clean-manifold boundary drift while `r_dz = 0` (`stock_zero_deadzone`) restores exact zero clean-drift stationary point and couples to four-mate receiver stars. |
| **[`VSubspaceUnblockingAndCoupling.lean`](VSubspaceUnblockingAndCoupling.lean)** | `7` | Yes | Contrastive `W_O` blocker subspace projection, `Zero` vs. `Retain` (`P + L(Y - JP)`) nullspace preservation on unseen inputs, and multi-context Woodbury `W_Q` receiver coupling. |
| **[`PostBankQueriesAndRAnchor.lean`](PostBankQueriesAndRAnchor.lean)** | `6` (`q1–q5`) | Yes | Exact `0.0`-ULP shared-KV bank invariance (`Bank 13`, `Bank 14`) whenever edited query layers satisfy `l > keys_from = 15` (`Q20..26`), fixed-action `Retain` vs. `Zero` dominance, and `R`-readout drop-invariance anchoring (`10_R - 00_R → 0`). |
| **[`DeadZoneCvAndRelationalStars.lean`](DeadZoneCvAndRelationalStars.lean)** | `4` (`s1–s4`) | Yes | Dead-zone cross-validation attenuation bound, derived single-answer curvature-share ridge floor `λ_min = 1 / N_W`, and conditional margin stability. |
| **[`DualFourMateAndThreeMatrixHub.lean`](DualFourMateAndThreeMatrixHub.lean)** | `4` (`u1–u4`) | Yes | Symmetric vocabulary-free Dual Four-Mate Equivariance (`R` drop-invariance `[10_R - 00_R → 0]` + `A` rise-invariance `[01_A - 00_A → 0]`), eliminating `climb_add` cross-talk and concentrating receiver coupling in the `3`-Matrix Hub `Q23, Q24, Q25`. |
| **[`ComposeHub3AndRetainUnblocking.lean`](ComposeHub3AndRetainUnblocking.lean)** | `4` (`w1–w4`) | Yes | Sequential & order-reversed composition of soft `W_O` `Retain` unblocking with `3`-Matrix Hub `Q23..25` Dual Four-Mate coupling, isolating the block-`18a/19a` relay boundary from post-20 receiver layers. |
| **[`SecondDomainSymbolicPostBank.lean`](SecondDomainSymbolicPostBank.lean)** | `4` (`z1–z4`) | Yes | 100% vocabulary-free second-domain (`Symbolic Queue-Ordering`) 3-task coupled post-bank `W_Q` equivariance (`OpFork + TimeFork + SymFourMate`) and multi-domain (`Physics + Symbolic`) coexistence in shared post-bank queries. |

---

## 2. Ten Pillars of `ComputationalTraining.lean` (Sections `(a)–(j)`)

### (a) MergeIO Tangent Geometry, Adjointness, and Weight Pullback
For pre-normalization branch output $y \in \mathbb{R}^D$, incoming residual $h \in \mathbb{R}^D$, RMSNorm gain $g \in \mathbb{R}^D$, and $\varepsilon > 0$:

$$\mathrm{rms} = \sqrt{\frac{1}{D}\sum_{i=1}^D y_i^2 + \varepsilon}, \qquad s = \frac{y}{\mathrm{rms}}, \qquad m = h + g \odot s, \qquad t = \frac{m}{\|m\|_2}, \qquad L = \log\|m\|_2.$$

Writing $k_r = 1/\mathrm{rms}$, $k_s = 1/\|m\|_2$, $k_d = 1/D$, and $d = g \odot k_r(dy - s(k_d\langle s,dy\rangle))$:

$$A_\perp dy = k_s(d - t\langle t,d\rangle), \qquad A_\parallel dy = k_s\langle t,d\rangle, \qquad A^*(v_\perp, v_\parallel) = k_r(u - s(k_d\langle s,u\rangle)), \quad u = g \odot k_s(v_\perp - t\langle t,v_\perp\rangle + v_\parallel t).$$

- **Theorems:** `merge_tangent_orthogonal_to_unit`, `merge_adjoint_exact`, `weight_pullback_exact`, `merge_weight_gradient_exact`, `adjoint_zero`.

### (b) Unified Reference-Anchored Objective & Transposition Symmetry
$$L(w, e) = \sum_{i=1}^N w_i \|e_i\|_2^2, \qquad \nabla_{e_i} L(w, e) = 2 w_i e_i.$$
- **Theorems:** `unifiedLoss_expansion`, `unified_zero_discrepancy`, `unified_zero_weight_gradient`, `unified_label_free`.

### (c) Coupled Weight-Space Gauss-Newton Self-Healing & Shared-Drift Visibility
$$(J^\top W J + \lambda I) s = -J^\top W e \implies \sum_r w_r(e_r + (Js)_r)^2 = \sum_r w_r e_r^2 - \sum_r w_r(Js)_r^2 - 2\lambda\|s\|_2^2 < \sum_r w_r e_r^2.$$
- **Theorems:** `unified_positive_of_discrepancy`, `unified_restoring_force`, `unified_self_heals`, `realizable_drift_has_nonzero_gradient`, `unified_shared_shift_expansion`, `unified_sees_shared_drift`, `difference_blind_to_shared_drift`.

### (d) Output-Hessian PSD, Kronecker Preconditioner PD, Descent & BF16 Quantization Excess
- **Theorems:** `combined_output_psd`, `kronecker_preconditioner_pd`, `gn_quadratic_form`, `gn_positive_definite`, `gn_step_strictly_downhill`, `gn_exact_step_model_decrease`, `gn_quantization_excess_at_optimum` ($q_{\mathrm{round}} = \sum_k w_k(J\delta_{\mathrm{bf16}})_k^2 + \lambda\|\delta_{\mathrm{bf16}}\|_2^2 \ge 0$).

### (e) Non-Cancelling Per-Answer Leave-One-Out Resolution Gate
$$\mathrm{perAnswerResolved}(\mathrm{err}, R^2) \iff \forall i,\; \|\mathrm{err}_i\|_2^2 \le R_i^2, \qquad \sum_{j=1}^n(x_j - \bar{x}_{-j})^2 = \left(\frac{n}{n-1}\right)^2\sum_{j=1}^n(x_j - \bar{x})^2.$$
- **Theorems:** `per_answer_signal_noncancelling`, `pooled_signed_error_cancels`, `per_answer_loo_gate_rejects_cancelling_errors`, `leave_one_out_identity`, `leave_one_out_spread`.

### (f) Preconditioner Solution-Invariance & Ridge-Independent Kronecker Reuse
- **Theorems:** `pcg_preconditioner_downhill`, `gn_solution_preconditioner_invariant`, `kronecker_ridge_reuse_pd` (reusing eigendecompositions $(\Lambda_{\mathrm{in}}, \Lambda_{\mathrm{out}})$ across any $\lambda > 0$ preserves exact normal-equation solutions while guaranteeing strict PD preconditioning).

### (g) Full-Parameter Harmony vs. Frozen Subsets
- **Theorems:** `frozen_subset_blocked_full_unlocks`, `full_parameter_harmony_min_norm`, `wrong_only_unprotected_dynamics` (unfreezing orthogonal parameter blocks achieves zero residual at strictly lower Frobenius norm while wrong-only fitting without clean-manifold curvature drifts unprotected subspaces).

### (h) Coupled VJP+JVP Directional Step, BF16 Error-Feedback Conservation & Block-Jacobi Scale Invariance
- **Theorems:** `coupled_jvp_step_downhill`, `coupled_harmony_unfreezing_strict_slope`, `error_feedback_bf16_conservation` ($\sum_{t=1}^T \Delta W_t^{\mathrm{bf16}} + E_T = \sum_{t=1}^T \Delta W_t^{\mathrm{exact}} + E_0$ identically), `hutchinson_block_trace_identity`, `block_jacobi_reparameterization_invariant`.

### (i) Layer-by-Layer Causal Forward Sweep & Floored Block-Metric Gauss-Newton
- **Theorems:** `causal_forward_sweep_eliminates_cross_layer_overshoot` (updating block $k$ on the live incoming stream after blocks $0..k-1$ eliminates simultaneous multi-layer overshoot), `block_metric_gn_pd_and_descent`, `block_metric_gn_reparameterization_invariant`, `floored_block_metric_pd_and_ridge_lower_bound`.

### (j) Convex-Hull + Clean-Resolution-Ball Projection & Clean-Fisher Natural Gauss-Newton
$$H_{\mathrm{nat}} = J_w^\top J_w + \beta_{\mathrm{eff}}\, J_c^\top J_c + \lambda\, D_{\mathrm{floor}}^{-1}, \qquad \beta_{\mathrm{eff}} = \frac{\mathrm{tr}(J_w^\top J_w)}{\mathrm{tr}(J_c^\top J_c)}, \qquad r_c(\theta_{\mathrm{base}}) = 0.$$
- **Theorems:** `convex_hull_projection_beats_centroid_and_discards_mode_collapse` (`j1`), `convex_hull_projection_zero_on_clean_manifold` (`j2`), `resolution_ball_residual_exact_equivalence` (`j3`), `manifold_tube_floored_gn_zero_inside_and_descent_outside` (`j4`), `clean_fisher_natural_gn_zero_gradient_and_descent` (`j5`).

---

## Formal Scope & Boundaries

- **What these specifications prove:** Exact algebraic, geometric, curvature, invariance, shared-KV bank conservation (`0`-ULP when $l > 15$), and non-cancellation theorems over exact rationals (`Rat`), verified directly by the Lean 4 kernel with zero external libraries and zero custom axioms.
- **What they do not prove on their own:** Floating-point / BF16 rounding dynamics away from stationarity, global nonlinear multi-layer convergence, or empirical out-of-distribution capability transfer. Those are established separately via numerical autograd parity checks, coupled BF16 simulations, and native `llama.cpp` greedy evaluations on unseen cohorts.
