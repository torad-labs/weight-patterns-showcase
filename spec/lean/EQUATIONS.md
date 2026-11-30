# Formal Equations & Lean 4 Specification of Computational Training

**Specification file:** [`ComputationalTraining.lean`](ComputationalTraining.lean) (`leanprover/lean4:v4.36.0`, pinned in [`lean-toolchain`](../../lean-toolchain))  
**Kernel & lexical auditor:** [`code/signal-trace/pipeline/research_guard/lean_spec.py`](../../code/signal-trace/pipeline/research_guard/lean_spec.py)  
**Frozen normalized code SHA-256:** `5b6781c3a3793e651e484a4df70f186020b4f479be7eae2ce6ba5acb940e6e0e`

This document states the exact equations formalized and machine-checked in [`ComputationalTraining.lean`](ComputationalTraining.lean). The Lean file is **self-contained core Lean 4** (zero `import`, zero Mathlib, zero `sorry`, zero `admit`, zero user `axiom`, zero `native_decide`) over exact rational arithmetic (`Rat`). It proves **49 theorems** in total, including **28 named domain theorems** audited directly by Lean's kernel via `#print axioms` (permitting only Lean's standard logic axioms: `propext`, `Classical.choice`, `Quot.sound`).

---

## Standalone Verification

With Lean 4 (`v4.36.0` via [`elan`](https://github.com/leanprover/elan) and [`lean-toolchain`](../../lean-toolchain)):

```bash
# 1. Direct Lean 4 kernel check (exit 0, no output)
lean spec/lean/ComputationalTraining.lean
```

```bash
# 2. Full lexical + Lean compiler + `#print axioms` kernel audit + frozen-hash check
make test-lean
```

```bash
# 3. Direct auditor invocation
python3 code/signal-trace/pipeline/research_guard/lean_spec.py
```

Without Lean installed, `make test-guard` still runs the stdlib lexical, forbidden-keyword, comment-nesting, and frozen-hash checks in [`tests/test_lean_spec.py`](../../code/signal-trace/tests/test_lean_spec.py).

---

## (a) MergeIO Tangent Geometry, Adjointness, and Weight Pullback

For a residual merge row with pre-normalization branch output $y \in \mathbb{R}^D$, residual stream state $h \in \mathbb{R}^D$, RMSNorm gain $g \in \mathbb{R}^D$, and regularization constant $\varepsilon > 0$:

$$\mathrm{rms} = \sqrt{\frac{1}{D}\sum_{i=1}^D y_i^2 + \varepsilon}, \qquad s = \mathrm{sent} = \frac{y}{\mathrm{rms}}, \qquad m = h + g \odot s,$$

$$t = t_o = \frac{m}{\|m\|_2}, \qquad \log\text{-}\mathrm{size} = \log \|m\|_2.$$

Writing $k_r = 1/\mathrm{rms}$, $k_s = 1/\|m\|_2$, and $k_d = 1/D$, the exact first-order tangent operators mapping an output perturbation $dy$ to the orthogonal turn tangent $A_\perp dy$ and radial log-gain tangent $A_\parallel dy$, together with their adjoint $A^*(v_\perp, v_\parallel)$, are:

$$d = \mathrm{mergeTangent}(dy) = g \odot k_r \!\left(dy - s \cdot \left(k_d \langle s, dy\rangle\right)\right),$$

$$A_\perp dy = k_s \!\left(d - t\,\langle t, d\rangle\right), \qquad A_\parallel dy = k_s \langle t, d\rangle,$$

$$u = g \odot k_s \!\left(v_\perp - t\,\langle t, v_\perp\rangle + v_\parallel\, t\right), \qquad A^*(v_\perp, v_\parallel) = k_r \!\left(u - s \cdot \left(k_d \langle s, u\rangle\right)\right).$$

For rows $r = 1, \dots, m$ with inputs $x_r \in \mathbb{R}^{d_{\mathrm{in}}}$ and weight perturbation $dW \in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{out}}}$ yielding $dy_r = x_r\, dW$:

| Lean theorem | Equation / invariant proved |
| :--- | :--- |
| `merge_tangent_orthogonal_to_unit` | When $\|t\|_2^2 = 1$, $\langle t, A_\perp dy\rangle = 0$ (exact decoupling of unit-sphere turn from radial log-gain), and for radial $dy = c\,s$, $\mathrm{mergeTangent}(c\,s) = g \odot (k_r c\,s)\,(1 - k_d \|s\|_2^2)$, where $1 - \frac{1}{D}\sum_i s_i^2 = \varepsilon/\mathrm{rms}^2$ (vanishing only when $\varepsilon = 0$). |
| `merge_adjoint_exact` | $\langle A_\perp dy, v_\perp\rangle + (A_\parallel dy)\,v_\parallel = \langle dy, A^*(v_\perp, v_\parallel)\rangle$. |
| `weight_pullback_exact` | $\sum_r \langle x_r\, dW, U_r\rangle = \langle dW, x^\top U\rangle_F$. |
| `merge_weight_gradient_exact` | $\sum_r \!\left(\langle A_{\perp,r}(x_r\, dW), v_{\perp,r}\rangle + A_{\parallel,r}(x_r\, dW)\,v_{\parallel,r}\right) = \langle dW, x^\top A^*(v_\perp, v_\parallel)\rangle_F$. |
| `adjoint_zero` | $A^*(0, 0) = 0$. |

---

## (b) Unified Reference-Anchored Objective, Zero Gradient at Reference, and Transposition Symmetry

For trajectory units $i = 1, \dots, N$ with positive weights $w_i$ and reference-anchored residuals $e_i \in \mathbb{R}^n$:

$$L(w, e) = \sum_{i=1}^N w_i \|e_i\|_2^2, \qquad \nabla_{e_i} L(w, e) = 2 w_i e_i.$$

| Lean theorem | Equation / invariant proved |
| :--- | :--- |
| `unifiedLoss_expansion` | Exact quadratic expansion: $L(w, e + h\,\delta) = L(w, e) + h \sum_i \langle \nabla_{e_i} L, \delta_i\rangle + h^2 \sum_i w_i \|\delta_i\|_2^2$. |
| `unified_zero_discrepancy` | $(\forall i, j,\; e_{i,j} = 0) \implies L(w, e) = 0 \;\land\; \forall i, j,\; (\nabla_{e_i} L)_j = 0$. |
| `unified_zero_weight_gradient` | Zero residual implies identically zero weight-space pullback: $x^\top A^*(0, 0) = 0$. |
| `unified_label_free` | Transposing any two trace units $a, b$ leaves $L(w, e)$ strictly invariant and permutes $\nabla_e L$ equivariantly (the residual functional is symmetric and branch-free; labels enter only upstream when constructing references). |

---

## (c) Coupled Weight-Space Gauss-Newton Self-Healing and Shared-Drift Visibility

Let $J$ be the coupled multi-trace Jacobian across all traces sharing a weight matrix, with row weights $w_r \ge 0$, ridge $\lambda > 0$, and regularized Gauss-Newton operator

$$H d = (J^\top W J + \lambda I)\, d, \qquad \langle J^\top u, d\rangle = \langle u, J d\rangle.$$

Given a coupled residual vector $e$, the regularized Gauss-Newton step $s$ solves $(J^\top W J + \lambda I)\, s = -J^\top W e$.

| Lean theorem | Equation / invariant proved |
| :--- | :--- |
| `unified_positive_of_discrepancy` | $w_i > 0$ and $\exists i, j,\; e_{i,j} \ne 0 \implies L(w, e) > 0$. |
| `unified_restoring_force` | $w_i > 0$ and $e_i \ne 0 \implies \langle \nabla_{e_i} L, e_i\rangle > 0$ and $\nabla_{e_i} L \ne 0$. |
| `unified_self_heals` | Whenever $w_r \ge 0$, $\lambda > 0$, $H s = -J^\top W e$, and $J^\top W e \ne 0$: $\sum_r w_r (e_r + (J s)_r)^2 = \sum_r w_r e_r^2 - \sum_r w_r (J s)_r^2 - 2\lambda\|s\|_2^2 < \sum_r w_r e_r^2$. |
| `realizable_drift_has_nonzero_gradient` | For $w_r > 0$, any weight-realizable drift $e = J\,\delta W \ne 0$ (even on right traces alone while wrong traces sit at $0$) necessarily satisfies $J^\top W e \ne 0$, triggering `unified_self_heals`. |
| `unified_shared_shift_expansion` | Under a shared shift $(e + \delta)_i = e_i + \delta$: $L(w, e + \delta) = L(w, e) + 2\left\langle \sum_i w_i e_i, \delta\right\rangle + \left(\sum_i w_i\right)\|\delta\|_2^2$. |
| `unified_sees_shared_drift` | When $\sum_i w_i > 0$, $\sum_i w_i e_i = 0$, and $\delta \ne 0$, $L(w, e) < L(w, e + \delta)$. |
| `difference_blind_to_shared_drift` | By contrast, a pure wrong-minus-right difference loss $L_{\mathrm{diff}}(t_w, t_c, \tau) = \|t_w - t_c - \tau\|_2^2$ satisfies $L_{\mathrm{diff}}(t_w + \delta, t_c + \delta, \tau) = L_{\mathrm{diff}}(t_w, t_c, \tau)$ and is blind to shared drift. |

---

## (d) Output-Hessian PSD, Kronecker Preconditioner PD, Gauss-Newton Descent, and Stationary BF16 Quantization Energy

At each merge row, combining orthogonal turn weight $c_\perp \ge 0$ and radial log-gain weight $c_\parallel \ge 0$ yields the signed-coefficient quadratic form $c_\perp \|z\|_2^2 + (c_\parallel - c_\perp)\langle t, z\rangle^2$. In the Kronecker-preconditioned CG solver, the diagonalized preconditioner maps gradient matrix $G$ to $Z_{i,j} = G_{i,j} / (\lambda_{\mathrm{in},i}\,\lambda_{\mathrm{out},j} + \mathrm{ridge})$.

| Lean theorem | Equation / invariant proved |
| :--- | :--- |
| `combined_output_psd` | For $\|t\|_2^2 = 1$ and $c_\perp, c_\parallel \ge 0$ (including when $c_\parallel < c_\perp$): $c_\perp \|z\|_2^2 + (c_\parallel - c_\perp)\langle t, z\rangle^2 = c_\perp \|z - t\langle t, z\rangle\|_2^2 + c_\parallel \langle t, z\rangle^2 \ge 0$. |
| `kronecker_preconditioner_pd` | For $\lambda_{\mathrm{in},i} \ge 0$, $\lambda_{\mathrm{out},j} \ge 0$, $\mathrm{ridge} > 0$, and $G \ne 0$: $\left\langle G,\, \left(\frac{G_{i,j}}{\lambda_{\mathrm{in},i}\lambda_{\mathrm{out},j} + \mathrm{ridge}}\right)\right\rangle_F > 0$. |
| `gn_quadratic_form` | $\langle H d, d\rangle = \sum_r w_r (J d)_r^2 + \lambda \|d\|_2^2$. |
| `gn_positive_definite` | For $w_r \ge 0$, $\lambda > 0$, and $d \ne 0$, $\langle H d, d\rangle > 0$. |
| `gn_step_strictly_downhill` | For positive-definite $H$ with $H 0 = 0$ and $H s = r \ne 0$ ($r = -\frac{1}{2}\nabla E$), $\langle -2r, s\rangle < 0$. |
| `gn_exact_step_model_decrease` | For $\mathrm{curve} > 0$ and $\mathrm{along} \ne 0$, exact step length $\alpha = \mathrm{along}/\mathrm{curve}$ yields $-2\alpha\,\mathrm{along} + \alpha^2\,\mathrm{curve} = -\mathrm{along}^2/\mathrm{curve} < 0$. |
| `gn_quantization_excess_at_optimum` | At a stationary point ($r = 0$) of the Gauss-Newton quadratic model $E_{\mathrm{model}}(c + \delta) = E_0 - 2\langle r, \delta\rangle + \langle H\delta, \delta\rangle$, BF16 rounding displacement $\delta_{\mathrm{bf16}}$ increases the model by exactly $q_{\mathrm{round}} = \sum_k w_k (J \delta_{\mathrm{bf16}})_k^2 + \lambda \|\delta_{\mathrm{bf16}}\|_2^2 \ge 0$. |

---

## (e) Non-Cancelling Per-Answer LOO Resolution Gate and Leave-One-Out Spread Identities

Define the per-answer resolution predicate over answers $i = 1, \dots, M$ with clean leave-one-out squared resolution radii $R_i^2$:

$$\mathrm{perAnswerResolved}(\mathrm{err}, R^2) \;\;:\Longleftrightarrow\;\; \forall i \in \{1, \dots, M\},\quad \|\mathrm{err}_i\|_2^2 \le R_i^2.$$

For $n$ matched clean donor observations $x_1, \dots, x_n$ with sum $S = \sum_{j=1}^n x_j$, sample mean $\bar{x} = S/n$, and leave-one-out mean $\bar{x}_{-j} = (S - x_j)/(n - 1)$:

| Lean theorem | Equation / invariant proved |
| :--- | :--- |
| `per_answer_signal_noncancelling` | For $w_i > 0$, $L(w, e) = 0 \iff \forall i, j,\; e_{i,j} = 0$. |
| `pooled_signed_error_cancels` | $\exists e \in \mathbb{Q}^2$ such that $\sum_i e_i = 0$ while $\exists i,\; e_i \ne 0$. |
| `per_answer_loo_gate_rejects_cancelling_errors` | For $0 \le R^2 < \|e\|_2^2$, the opposite-sign pair $(e, -e)$ passes a pooled group-mean check $\left\|\frac{e + (-e)}{2}\right\|_2^2 = 0 \le R^2$, yet is strictly rejected by $\mathrm{perAnswerResolved}$. |
| `leave_one_out_identity` | For $n \ne 0, 1$: $x_j - \dfrac{S - x_j}{n - 1} = \dfrac{n}{n - 1}\!\left(x_j - \dfrac{S}{n}\right)$. |
| `leave_one_out_spread` | For $n \ge 2$: $\sum_{j=1}^n \left(x_j - \bar{x}_{-j}\right)^2 = \left(\dfrac{n}{n - 1}\right)^2 \sum_{j=1}^n \left(x_j - \bar{x}\right)^2$. |

---

## Formal Scope & Boundaries

- **What this specification proves:** Exact algebraic, geometric, curvature, symmetry, and non-cancellation invariants in rational arithmetic (`Rat`), verified directly by the Lean 4 kernel with zero external libraries and zero custom axioms.
- **What it does not prove on its own:** Floating-point / BF16 rounding behavior away from stationarity, global nonlinear convergence across coupled transformer layers, or held-out empirical capability transfer. Those are tested separately by numerical differential checks, coupled multi-block simulation, and native model evaluation.
