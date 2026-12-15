# Layer-by-Layer Full-Block Harmony `v3` (`layerwise-harmony/3`) — Complete Plan

**Date:** December 1, 2026 (late evening CT)
**Author:** `weight-research` peer (incorporating Inkling 2 Small's MAX-reasoning frontier audit [`records/retrospectives/2026-12-01-inkling2-frontier-audit-and-hypotheses.md`], the independent reviewer's launch review [`records/retrospectives/2026-12-01-independent-layerwise-harmony-v2-launch-review.md`], and Marcos's architectural clarity direction)
**Status:** Draft plan for thorough review by Inkling 2 Small (MAX reasoning) while `layerwise-harmony-clean60-v2` completes on local RTX 5080 (GPU 0). **No production code is touched until `v2` completes, is evaluated, and this plan passes review.**

---

## 0. Research Goal & Non-Negotiable Constraints

Every element of `v3` must strictly obey:
1. **The Four Research Constants (`AGENTS.md` / `STATE.md`):**
   - (1) Wrong-answer computational trace driven by the exact output-to-input relationship `(T_k, L_k)` on identical conditional tokens (`0a == 0.0` exact Control C1).
   - (2) Spotless fully correct computational trace (`Clean-60-v2`, plus cross-domain spotless cohorts in Phase 5).
   - (3) Live step-by-step curved 3-trace trajectory streamed to the single canonical visualizer `tools/observability/splice_path_card.py` on port `8793`.
   - (4) Open-ended purely computational stop signal (`wrong_trace_approximated_correct_trace`) with **zero `max_passes`**, **zero intact-wrong pinning**, and **zero separate protection veto gates** on checkpoint promotion or stopping.
2. **Token-Purity Lock (`purity_guard.py --strict`, 0 violations / 0 exceptions):** zero token cross-entropy, zero GGUF vocabulary decoding, zero answer-text parsing/verdicts, zero DTW in any active solver/training module or transitive `pipeline.*` dependency.
3. **Zero Borrowed or Guessed Constants (`ROUND-2.md` Rules):** every threshold, floor, weight, or grid parameter must be derived from measured hardware, trace, or curvature quantities.
4. **Lean-First Research Workflow (Marcos, Nov 30):** prove every new mathematical identity, positive-definiteness bound, and descent theorem in `spec/lean/ComputationalTraining.lean` (`0 sorry`, kernel-audited via `lean_spec.py`) -> validate on the 3-seed coupled nonlinear BF16 simulator -> write clean modular production code + unit tests -> the independent reviewer whole-build launch review (`YES`) -> run on real 8.7 GB Gemma 4 E2B BF16.
5. **Code That Speaks for Itself (Marcos, Dec 1):** replace the 1,770-line `layerwise_harmony_path.py` monolith (850-line sweep + 400-line nested closures + 12 duplicated wrong/clean lists) with small, self-evident mathematical objects matching Lean 1:1.

---

## 1. Exact Mathematical Clarification (`v2` Reality vs. What `v3` Fixes)

Because `v2`'s nested closures obscured the operator structure, we state `v2`'s exact math explicitly here so `v3` targets the real bottleneck:

- **What `v2` ALREADY computes exactly (keep this!):** Inside `_solve_pcg` (`layerwise_harmony_path.py:748-756`), every PCG matrix-vector product applies the **exact full non-diagonal matrix-free Gauss-Newton Hessian**:
  $$H_{\text{exact}} p \;=\; J_w^\top (J_w p) \;+\; \beta_{\text{eff}}\, J_c^\top (J_c p)$$
  via exact forward-mode JVP + reverse-mode VJP across all 5–12 unfrozen tensors of the block simultaneously (capturing every off-diagonal GeGLU `ffn_gate`/`ffn_up` cross-term, `Q/K/V/O` coupling, and `per_layer` bridge interaction).
- **What IS genuinely coarse in `v2` (why `lam` hit the `100.0` grid cap in 43% of blocks):**
  1. **1-scalar-per-tensor preconditioner & ridge metric `D_t⁻¹`:** `v2` collapses an `18.9M`-parameter matrix (`ffn_gate`/`ffn_up`/`ffn_down` at `12288 × 1536`) to a **single scalar average curvature** `h_eff,t = (tr_w,t + β_eff tr_c,t) / n_t`. With only `cg_iters = 8` PCG iterations, an isotropic scalar preconditioner cannot separate high-curvature operand directions from low-curvature fault-gating directions inside a matrix, forcing 2-fold CV to push `λ` to `100.0` (top of `ridge_grid`) to damp noise directions.
  2. **Uncentered Gram matrix in `project_convex_hull_batch` (the independent reviewer Obs #1 / Inkling §2.1):** `G = D Dᵀ` without subtracting donor mean `μ` inflates `λ_max(G)` on clustered early-layer donors (`3.5%–5.6%` relative projection error at `0f`/`1a`).
  3. **Centroid-referenced stop signal vs. hull-tube training objective (the independent reviewer Obs #2 / Inkling §2.2):** `v2` drives wrong steps into `B(conv(C), r_hull)`, while `evaluate_layerwise_stop_signal` still checks distance to the donor centroid `T*_mean`, risking unnecessary late grinding passes after `e_tube == 0`.
  4. **Narrow single-domain Clean-Fisher coverage (Inkling §6 & follow-up):** `J_c` currently sees only the 15 spotless physics answers from `Clean-60-v2` (same template/domain as the wrong physics answers), with zero out-of-domain clean computation (e.g., ordinary arithmetic/language traces) informing the parameter-space metric.

---

## 2. Phase 0 — Zero-Training Diagnostics Immediately After `v2` Finishes

Before writing any `v3` solver code, run **three fast read-only diagnostics (~25 min total)** on `v2`'s finished `best.gguf` so every design choice in `v3` is evidence-gated rather than guessed:

### Diagnostic 0.1 — Standard Unseen Half-1 + 90-Question Evaluation
Exact same script/protocol as `v1` (`records/development/2026-12-01-layerwise-harmony-v1-eval/README.md`) and `Run C`:
- Unseen Half-1 localized squared-error closure, `active_along`, gain closure, word-conditioned permutation (`p`-value), `active/intact` selectivity, unseen `right_rms` / `intact_rms` / `prompt_rms`, `0a == 0.0` exact, dtype-aware `0` NaN/Inf audit.
- Read-only descriptive native greedy check: `30` unseen Half-1 physics problems (`avail_ok`, `req_ok`, `strict`), `18` verifiable ordinary tasks (arithmetic + language), `30` ordinary-prompt spillover RMS.

### Diagnostic 0.2 — H4: Post-Hoc WiSE-FT α-Sweep + H3 Spectral-Norm Audit
- Build 3 temporary weight interpolations `W(α) = round_bf16(W_stock + α (W_v2 - W_stock))` for `α ∈ {0.25, 0.50, 0.75, 1.00}` (zero training!).
- Score all 4 strictly on **Half-0 trace metrics** (token-pure selection criterion), then evaluate on unseen Half-1 + 18 ordinary + 30 unseen greedy to map the exact closure-vs-selectivity-vs-greedy curve.
- Compute per-tensor top singular value `σ_max(ΔW)` vs `σ_max(W)` and effective stable rank `‖ΔW‖_F² / σ_max(ΔW)²` across all 523 edited tensors (`0f..34f`) to see whether any single layer (`13a/14a` shared-KV producers, `ffn_gate/up`, `inp_gate`) exhibits a spectral spike.

### Diagnostic 0.3 — 10-Second `A_clean` Singular-Value Spectrum Check (Tests H2 Feasibility Upfront!)
On Stock Half-0 activations (`~7,500` spotless physics tokens + `~1,500` ordinary-prompt clean tokens) at representative layers (`0f, 1a, 10a, 14a, 20f, 34f`):
- Compute exact SVD / eigenspectrum of `A_clean = (1/N_c) Σ x_c x_cᵀ ∈ R^{d × d}` (`d = 1536` for `attn_q/k/v/o` & `ffn_gate/up`, `d = 256` for `proj`).
- Measure:
  1. Effective rank `k(η)` at cumulative energy `η ∈ {0.90, 0.95, 0.99, 1 - 2⁻⁷ = 0.9922}`.
  2. **Wrong-step surviving energy in clean nullspace:** `E_surv(η) = ‖(I - U_k U_kᵀ) X_wrong_div‖_F² / ‖X_wrong_div‖_F²`.
- **Hard Gate on H2 (Clean-Tangent Hard Nullspace Projection):**
  - If `E_surv(1 - 2⁻⁷) >= 10%` across mid/late reasoning layers → hard nullspace projection (`H2`) is geometrically viable and enters simulator ablation `v3b`.
  - If `E_surv(1 - 2⁻⁷) < 2%` (i.e., 7,500 clean tokens already span almost all of `R^{1536}`) → hard binary nullspace projection is **falsified in 10 seconds without wasting a run**, and continuous anisotropic curvature weighting via **K-FAC (`H1`)** is strictly the right tool (it scales each clean eigen-direction smoothly by `1 / (λ_i(A_clean) + floor)` rather than zeroing out 99% of `R^{1536}`).

### Phase 0 Decision Tree (Conditioned on `v2` Results)
| `v2` Outcome | Primary `v3` Lever |
|---|---|
| **Case A (Breakthrough):** `ordinary >= 17/18`, unseen greedy `>= 15/30`, high selectivity (`>= 2.5×`) | Lock `v2` as new baseline -> run H4 α-sweep -> build `v3` (`Centered Hull + Hull Stop + K-FAC Preconditioned Exact-GGN`) -> immediately proceed to **Phase 5 Cross-Domain Stress Test** (second problem class!). |
| **Case B (Ultra-clean but under-stepped):** `ordinary == 18/18`, `right_rms <= 0.04`, but closure stopped low (`< 35%` unseen) with `lam = 100` cap | **K-FAC Preconditioner + Anisotropic Ridge (Upgrade C)** + `ridge_grid` up to `1e3` (unlocks directional curvature so CV stops capping at `lam = 100` and closes the full gap cleanly). |
| **Case C (Trace moved, ordinary arithmetic still regressed `< 16/18`):** | Inspect `A_clean` spectrum (Diag 0.3) + `σ_max(ΔW)` (Diag 0.2): apply **K-FAC Preconditioned Exact-GGN** + **Out-of-Domain Clean Fisher Coverage** (adding 15 spotless ordinary-text/arithmetic clean traces into `J_c`, `r_c = 0`, zero labels!) + H2 nullspace if `E_surv >= 10%` or H3 spectral trust cap if `σ_max` spikes. |
| **Case D (Closure high, `right_rms <= 0.05`, yet greedy still `0/30`):** | Run H4 α-sweep + **H5 causal block-patching localization** to test whether editing all 69 blocks vs. top causal circuit blocks bridges the trace-to-argmax gap. |

---

## 3. Phase 1 — Mathematical Design of `layerwise-harmony/3`

### 3.1 Upgrade A — Mean-Centered Convex-Hull Projection (`ConvexHullTube`)
For any batch of `K` donors `D ∈ R^{K × d}` and query `x ∈ R^d`:
1. Compute `μ = (1/K) Σ_k D_k`, shift `D_c = D - μ`, `x_c = x - μ`.
2. Form centered PSD Gram matrix `G_c = D_c D_cᵀ ∈ R^{K × K}` and `b_c = D_c x_c`.
3. Compute exact Lipschitz constant `L = λ_max(G_c)` via `torch.linalg.eigvalsh(G_c.cpu())[:, -1]` (exact, `9×` faster than CUDA cuSOLVER for `15×15` batches, immune to symmetric nullspaces).
4. Run FISTA with O'Donoghue–Candès adaptive gradient restart (`iters = 80`) to obtain simplex weights `a* ∈ Δ_K`, returning `p = μ + a*ᵀ D_c`.
5. Exact Euclidean isometry (`Σ_k a_k = 1 ⇒ μ + Σ_k a_k (D_k - μ) = Σ_k a_k D_k`), cutting early-layer `0f`/`1a` projection error `3×–13×` (`0.0378 → 0.0028`) at zero extra cost.

### 3.2 Upgrade B — Hull-Aligned Computational Stop Signal
Eliminate the objective/stop mismatch without breaking cross-run comparability or port `8793`:
- Keep `mean_distance_to_correct_answer_trace` (centroid-referenced) computed and logged identically in `half0-jloc.json`, `path-profile.json`, and `splice_path_card.py` (port `8793`).
- Compute alongside it the exact **manifold-tube stop metrics** on native Half-0 traces using the exact same per-block `(r_hull_turn, r_hull_gain)` from `harmony-targets-meta.json`:
  - `mean_hull_distance_to_correct_trace`: RMS over diverging `(block, wrong_answer)` units of `‖T_w - Proj_{conv(C)}(T_w)‖`.
  - `mean_hull_distance_to_original_wrong_trace`: RMS of `‖T_w - T_orig‖`.
  - `fraction_of_diverging_blocks_inside_hull_resolution`: fraction of diverging blocks whose RMS hull distance `<= r_hull_turn`.
- In `layerwise-harmony/3`, `wrong_trace_approximated_correct_trace` triggers when:
  1. `0a == 0.0` exact (`<= 1e-5`) and token-history SHA-256 matches (Control C1),
  2. `mean_hull_distance_to_correct_trace < init_hull_dist` and `< mean_hull_distance_to_original_wrong_trace`, AND
  3. `fraction_of_diverging_blocks_inside_hull_resolution == 1.0` (all diverging blocks inside the spotless convex hull's LOO resolution!).
- Also keep fixed-point stop (`blocks_written == 0` or `total_changed_values == 0`) and 2-consecutive-non-improving-passes stop (tracked on `mean_hull_distance_to_correct_trace`), with **zero `max_passes`** and **zero protection veto gate**.

### 3.3 Upgrade C — K-FAC Preconditioned Exact-GGN (`KFACBlockPreconditioner` + `ExactGGNOperator`)
This is the core algorithmic upgrade of `v3`, combining our **exact full matrix-free GGN** with **Kronecker-Factored (`A ⊗ B`) preconditioning and anisotropic ridge** — explicitly engineered for Gemma 4 E2B's exact tensor dimensions so it runs in milliseconds and `< 16 GiB` VRAM!

#### Gemma 4 E2B Block Linear Tensor Dimensions (`d = 1536`)
| Block | Tensor | Shape `(m × n)` | `A ∈ R^{n×n}` size | `B ∈ R^{m×m}` size | Exact K-FAC Factoring Mode |
|---|---|---|---|---|---|
| `L.a` | `attn_q`, `attn_output` | `2048 × 1536` / `1536 × 2048` | `1536²` / `2048²` (`9–16 MB`) | `2048²` / `1536²` (`16–9 MB`) | **Full `A ⊗ B`** (`eigvalsh` ~3 ms each) |
| `L.a` | `attn_k`, `attn_v` (`L < 15`) | `512 × 1536` (or `256 × 1536`) | `1536²` (`9 MB`) | `512²` (`1 MB`) | **Full `A ⊗ B`** (~2 ms) |
| `L.a` | `inp_gate`, `proj` | `256 × 1536` / `1536 × 256` | `1536²` / `256²` | `256²` / `1536²` | **Full `A ⊗ B`** (~2 ms) |
| `L.f` | `ffn_gate`, `ffn_up` | `6144/12288 × 1536` | **`1536²` (`9 MB`)** | `12288²` (`600 MB`, too big!) | **Exact `1536×1536` input `A` ⊗ diagonal output `diag(b)`** |
| `L.f` | `ffn_down` | `1536 × 6144/12288` | `12288²` (`600 MB`, too big!) | **`1536²` (`9 MB`)** | **Diagonal input `diag(a)` ⊗ exact `1536×1536` output `B`** |
| Both | 1D norms & `layer_output_scale` | `(1536,)` / `(256,)` / `(1,)` | scalar/diag | — | **Floored scalar/diagonal `h_eff`** (unchanged from `v2`) |

#### Exact Construction of Factors `(A_t, B_t)` (Zero Borrowed Constants!)
1. **Input activation covariance `A_t` (deterministic, zero sampling noise!):**
   Using the exact inputs `X_{w,t}` (wrong diverging steps) and `X_{c,t}` (all spotless clean steps) captured during one forward pass of the block:
   $$A_t \;=\; \frac{1}{N_{\text{tok},w}} X_{w,t}^\top X_{w,t} \;+\; \beta_{\text{eff}} \frac{1}{N_{\text{tok},c}} X_{c,t}^\top X_{c,t}$$
   *(For wide `ffn_down` input `n ∈ {6144, 12288}`, compute exact elementwise diagonal `a_t = diag(A_t) ∈ R^n` in `O(N n)` time and `< 50 KB` memory.)*
2. **Output pre-activation gradient covariance `B_t` (using the exact same `K = 8` Rademacher Hutchinson probes we already compute for `β_eff`!):**
   During the existing `K = 8` wrong + `K = 8` clean Rademacher VJP passes, attach a lightweight hook (or return pre-activation adjoints `g_{t,k} = ∂(v_k^\top r)/∂y_t`) to accumulate:
   $$B_t \;=\; \frac{1}{K} \sum_{k=1}^K \Big( G_{w,t,k}^\top G_{w,t,k} \;+\; \beta_{\text{eff}}\, G_{c,t,k}^\top G_{c,t,k} \Big)$$
   *(For wide `ffn_gate`/`ffn_up` output `m ∈ {6144, 12288}`, accumulate exact elementwise diagonal `b_t = diag(B_t) ∈ R^m`.)*
3. **Trace-exact normalization & BF16 eigenvalue floor (generalizing Lean `(i4)` to matrices!):**
   - Rescale `(A_t, B_t)` so `tr(A_t) · tr(B_t) == tr_w,t + β_eff tr_c,t` (exact trace-consistent Kronecker factorization — `tr(M_t) == tr(H_t)` identically!).
   - Eigendecompose each dense `≤ 2048×2048` factor `A_t = Q_A diag(λ_A) Q_Aᵀ`, `B_t = Q_B diag(λ_B) Q_Bᵀ` once per block (`< 15 ms` total per block!), and apply the exact BF16 hardware floor:
     $$\tilde{\lambda}_{A,i} = \max\big(\lambda_{A,i},\; \varepsilon_{\text{bf16}}^2 \cdot \operatorname{median}_{>0}(\lambda_A)\big), \qquad \tilde{\lambda}_{B,j} = \max\big(\lambda_{B,j},\; \varepsilon_{\text{bf16}}^2 \cdot \operatorname{median}_{>0}(\lambda_B)\big)$$
   - Define the positive-definite Kronecker metric `M_t = \tilde{A}_t \otimes \tilde{B}_t` (so `M_t(X) = \tilde{B}_t X \tilde{A}_t` and `M_t^{-1}(X) = \tilde{B}_t^{-1} X \tilde{A}_t^{-1}` via two cheap `Qᵀ X Q` matmuls!).
4. **Solving the K-FAC-Preconditioned Exact-GGN System:**
   $$\Big( J_w^\top J_w \;+\; \beta_{\text{eff}}\, J_c^\top J_c \;+\; \lambda\, M_b \Big)\, d \;=\; -J_w^\top e_{\text{tube}}$$
   with PCG preconditioner `P_b^{-1} = ((1 + \lambda) M_b)^{-1}`!
   - **Why this beats BOTH `v2` AND standalone K-FAC:**
     - Unlike standalone K-FAC (which drops cross-tensor GeGLU/attention off-diagonals and assumes activation/gradient independence), our operator `A p` STILL computes the **exact matrix-free GGN `J_wᵀ J_w p + β_eff J_cᵀ J_c p`**!
     - Unlike `v2` (whose scalar `D_t` gave 8-iteration PCG zero directional knowledge inside `12288 × 1536` matrices), **`M_b^{-1}` preconditions every CG iteration in the exact clean+wrong input/output eigenbasis**, AND the ridge `λ M_b` damps specifically along **high-clean-activation operand directions** (`large λ_i(A_c)`) while leaving orthogonal fault-gating directions free to move!
   - **Ridge grid:** extend to `(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)` with exact `tr_frac`/`va_frac` scale-matched 2-fold CV (unchanged from `v2`).

### 3.4 Upgrade D — Conditional Extensions (Gated Strictly by Phase 0 Diagnostics)
1. **Out-of-Domain Clean-Fisher Coverage (`J_c` Breadth, Zero Labels / Zero Tokens in Loss):**
   - If Phase 0 shows `ordinary < 17/18` even with K-FAC: add `15` spotless Stock native traces from non-physics ordinary prompts (math + factual + language — strictly Stock model's own clean computation, `r_c(base) == 0`, never any label or text verdict!) alongside the `15` physics `Clean-60-v2` clean answers inside `J_c`.
   - Zero intact-wrong pinning, zero protection veto gate — simply a fuller sample of the clean computation manifold on which the Fisher metric `J_cᵀ J_c` is defined.
2. **H2 Clean-Tangent Nullspace Projection** *(ONLY if Diag 0.3 confirms `E_surv(1 - 2⁻⁷) >= 10%`)*:
   - Project `ΔW ← ΔW (I - U_k U_kᵀ)` on linear layers using the exact `A_clean` eigenbasis already computed in Upgrade C (zero extra SVD cost!).
3. **H3 Spectral Trust Scaling** *(ONLY if Diag 0.2 finds `σ_max(ΔW)` spikes correlating with greedy breakage)*:
   - Monitor `σ_max(ΔW)` via 6 power iterations per 2D tensor; log in `build.jsonl` unconditionally for every block in `v3`.

---

## 4. Phase 2 — Lean 4 Formalization First (`spec/lean/ComputationalTraining.lean`)

Before writing production `v3` code, formalize and prove **Section `(k)` (`k1–k4`, bringing `lean_spec.py` from `48` -> `52` kernel-audited theorems, `0 sorry`)**:

1. **`(k1)` `centered_convex_hull_projection_invariance`:**
   For any donor family `d : Fin K → (Fin m → ℚ)`, mean `μ`, query `x`, and simplex weights `a` (`a_k ≥ 0, ∑ a_k = 1`):
   `‖x - ∑ a_k d_k‖² = ‖(x - μ) - ∑ a_k (d_k - μ)‖²`, so minimizing over centered donors recovers the exact Euclidean convex-hull projection.
2. **`(k2)` `kronecker_floored_metric_pd_and_inverse`:**
   For positive floored eigen-factors `λ_A(j) ≥ h_A > 0` and `λ_B(i) ≥ h_B > 0` in an orthonormal Kronecker eigenbasis, the diagonalized Kronecker operator `M(i,j) = λ_B(i) · λ_A(j)` satisfies:
   - Strict PD lower bound: `⟨v, M v⟩ ≥ (h_B · h_A) ‖v‖²`,
   - Exact inverse identity: `M (M⁻¹ v) = v` and `M⁻¹ (M v) = v` (formalizing `vec(B⁻¹ G A⁻¹) = (A ⊗ B)⁻¹ vec(G)`).
3. **`(k3)` `kfac_preconditioned_clean_fisher_exact_ggn_descent`:**
   For the exact-GGN + Clean-Fisher + Kronecker-ridge normal equations `(J_wᵀ J_w + β J_cᵀ J_c + λ M) d = -J_wᵀ e_tube` (`β ≥ 0, λ > 0, M ≻ 0`):
   - Strictly coercive PD (`≥ λ h_B h_A ‖v‖²`),
   - Exact zero step inside tube (`e_tube = 0 → d = 0`),
   - Outside tube (`J_wᵀ e_tube ≠ 0`): strict simultaneous wrong-tube descent + bounded Clean-Fisher energy:
     `‖e_tube + J_w d‖² + 2β ‖J_c d‖² + 2λ ⟨d, M d⟩ < ‖e_tube‖²`.
4. **`(k4)` `clean_nullspace_zero_first_order_drift_and_spectral_bound`:**
   - If `ΔW · u = 0` for every clean basis vector `u ∈ U`, then `(W + ΔW) x = W x` for every `x ∈ span(U)`.
   - Cauchy-Schwarz perturbation bound: `‖(ΔW) x‖² ≤ σ² ‖x‖²` whenever `‖(ΔW) v‖² ≤ σ² ‖v‖²` for all `v`.

Update `code/signal-trace/pipeline/research_guard/lean_spec.py` (`FROZEN_CODE_SHA256` + `52` required theorems) and verify `test_lean_spec` (`7/7` OK) + `verify_round2.py` (`no drift`) before touching any solver code.

---

## 5. Phase 3 — Clean Modular Architecture ("Code That Speaks for Itself")

Refactor the 1,770-line `layerwise_harmony_path.py` monolith into **5 focused, self-evident modules** (`~160–250` lines each), with **zero** nested 400-line closures and **zero** duplicated wrong/clean parallel lists:

```
code/signal-trace/pipeline/weight_edit/
├── harmony_tube.py              (~160 lines)  ConvexHullTube: centered FISTA+eigvalsh, dead-zone target, hull stop distance
├── harmony_operator.py          (~220 lines)  ExactGGNOperator (explicit J_w^T J_w + beta J_c^T J_c matvec)
│                                              + ScalarBlockMetric & KFACBlockMetric (clean Preconditioner protocol)
├── harmony_solver.py            (~200 lines)  solve_block_pcg, select_ridge_cv (explicit tr_frac/va_frac), bf16_line_search
├── harmony_stream.py            (~220 lines)  CausalStreamState (ONE class instantiated for wrong_stream & clean_stream)
├── layerwise_harmony_path.py    (~240 lines)  Thin, readable 0a -> 34f causal sweep composing the 4 primitives above
└── layerwise_harmony_experiment.py            Hull-aligned stop signal, clean resume replay, v3 metrics & MLflow logging
```

**Self-evidence checklist (verified during code review):**
1. Reading `ExactGGNOperator.matvec(p)` takes 6 lines and makes it **visually impossible** to confuse the exact matrix-free GGN `J_wᵀ J_w p + β J_cᵀ J_c p` with the preconditioner/ridge `metric.apply(p)` / `metric.inv_apply(r)`.
2. `CausalStreamState` eliminates all 12 duplicated `*_list` / `*_c` parallel arrays in `run_causal_layerwise_pass` (wrong and clean streams run the exact same `advance_ffn()` and `advance_attention()` methods!).
3. Every module stays under ~250 lines, passes `purity_guard.py --strict` (0 violations, 0 exceptions), and has a **0-ULP regression test** verifying that running `layerwise_harmony_path` with `ScalarBlockMetric` + `center_gram=False` reproduces `v2` identically!

---

## 6. Phase 4 — Coupled BF16 Simulator Ablation, Tests, the independent reviewer Review & Execution

### 4.1 3-Seed Coupled BF16 Simulator Ablation (`simulate_manifold_tube.py`, seeds `42, 101, 2026`)
Run a clean 1-variable ablation matrix in the selective operand+fault BF16 world BEFORE touching real Gemma 4 E2B:
1. `v2` baseline (`manifold_tube` + `ExactGGN` + `ScalarBlockMetric`)
2. `v2 + Centered Hull + Hull Stop`
3. `v3-KFAC-Full` (`ExactGGN` + `KFACBlockMetric` full `A ⊗ B`)
4. `v3-KFAC-Hybrid` (`ExactGGN` + Gemma-4-accurate `A ⊗ diag(b)` on wide FFN, full `A ⊗ B` on `≤2048` layers)
5. `v3-Nullspace` (`H2`, if Diag 0.3 passes gate)
6. `v3-BroadClean` (extra out-of-domain clean traces in `J_c`)

**Simulator Pass Gate (must beat `v2` on 3-seed median):**
- Equal or higher `TrueH1` repair AND strictly lower `IntRMS` / `OrdRMS` (or strictly fewer passes + zero `lam` grid-cap hits) with `Rho ≈ 0.9–1.0`.

### 4.2 Unit & Parity Tests (`test_layerwise_harmony.py`)
1. `test_centered_hull_matches_uncentered_and_improves_early_conditioning` (Lean `k1`, error `< 1e-8` on clustered donors).
2. `test_kfac_metric_exact_inverse_and_pd_lower_bound` (Lean `k2`, `‖M(M⁻¹ v) - v‖ < 1e-10`, trace consistency `tr(M_t) == tr_w + β tr_c`, BF16 floor exact).
3. `test_kfac_preconditioned_exact_ggn_matches_dense_solution` (Lean `k3`, verifies `KFACBlockMetric` converges faster in 8 PCG iterations than `ScalarBlockMetric` on ill-conditioned anisotropic block problem and satisfies exact descent + bounded Clean-Fisher energy).
4. `test_refactor_scalar_mode_reproduces_v2_0ulp` (ensures clean modular refactor introduces zero regression).
5. `test_hull_aligned_stop_signal_and_0a_hard_control` (verifies hull stop triggers when `conv(C) + r_hull` is reached even if far from centroid, `0a > 1e-5` hard-raises, and `protected_traces_preserved=False` never vetoes).
6. Full suite: `test_layerwise_harmony`, `test_harmony_path`, `test_lean_spec`, `test_purity_guard`, `purity_guard.py --strict`, `verify_round2.py`.

### 4.3 The independent reviewer Whole-Build Launch Review + Local RTX 5080 Execution
- Prospective `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3/declaration.json` (all SHA-256 bindings exact, `ROUND-2.md` updated first).
- The independent reviewer whole-build launch review (`YES` verdict bound by SHA-256).
- Launch persistently via `systemd-run --user --unit=weight-patterns-layerwise-harmony-v3` on RTX 5080 (GPU 0, disk-backed `ef-remainder` + CPU BF16 staging `< 22 GiB` RSS), streaming live on canonical port `8793`.

---

## 7. Phase 5 — Stressing the Claim (Concluding Paper 1)

Inkling's sharpest closing critique is right: **30 physics word problems alone do not close the research.** Once `v2` or `v3` hits the clean milestone on `Clean-60-v2` (unseen Half-1 repair + `17–18/18` ordinary arithmetic + real unseen greedy physics gains + H4 α-sweep curve):
1. **Second Capability Domain (Zero Retuning):** Curate a second spotless `Clean-60` cohort in an unrelated reasoning domain where Stock Gemma 4 E2B exhibits a repeatable failure mode (e.g., multi-step symbolic algebra / logic / code-trace deduction), run the **exact unmodified `layerwise-harmony/3` solver** with zero retuned constants, and evaluate strictly out-of-sample + ordinary spillover.
2. **Sealed `reserved-40b` (One-Shot Final Opening):** Only after the method is frozen across both domains, open `reserved-40b` once under the pre-registered protocol to complete Paper 1.

---

## 8. Concrete Questions for Inkling 2 Small's Thorough Review

Please audit this plan ruthlessly and tell us where it can break:
1. **K-FAC Hybrid Factoring on Wide Gemma-4 FFNs (`12288 × 1536`):** Is `A_{1536} ⊗ diag(b_{12288})` for `ffn_gate`/`ffn_up` and `diag(a_{12288}) ⊗ B_{1536}` for `ffn_down` sufficient, or does GeGLU's multiplicative coupling between `gate` and `up` require a **block-structured or low-rank** factor on the `12288` hidden side (e.g., Shampoo/SOAP or top-r randomized SVD of `X_ffn_down`)?
2. **Ridge Coupling `λ M_b` vs. Pure Preconditioning `P_b = M_b`:** Putting `M_b = A ⊗ B` into BOTH the PCG preconditioner AND the ridge penalty `(J_wᵀ J_w + β J_cᵀ J_c + λ M_b)` means the ridge itself is clean-anisotropic. Could `λ M_b` double-count clean curvature on top of `β J_cᵀ J_c` (over-damping clean directions twice), or is that desirable — and if it double-counts, should `M_b` only precondition PCG while the ridge uses `λ (I_m ⊗ A_w)` or trace-balanced `(1 - α) J_cᵀ J_c + α M_b`?
3. **Accumulating `B_t` from `K = 8` Rademacher Probes:** `B_t = (1/K) Σ_k G_kᵀ G_k` with `K = 8` on `m = 1536` has rank `≤ 8 * N_steps` (`~8 * 7500 = 60,000` outer products summed over tokens, NOT rank 8!). Verify whether token-summed `G_kᵀ G_k` across `7,500` clean tokens is full-rank and well-conditioned, OR whether summing over `v_k` per token introduces cross-token variance we need to normalize carefully.
4. **Hull-Aligned Stop Signal Risk:** Could `conv(C)` of only `15` donors + `r_hull_turn` ever stop *too early* (e.g., if `r_hull_turn` is slightly wide at mid-layers so `100%` of blocks sit inside `r_hull_turn` while greedy answers haven't flipped yet)? How should we guard against premature hull stopping without adding arbitrary constants?
5. **Phase 0 Diagnostics & Phase 5 Second Domain:** Are our 3 Phase-0 diagnostics (Unseen eval, WiSE-FT α-sweep + `σ_max`, `A_clean` spectrum) missing any cheap, decisive measurement we can pull from `v2`'s finished checkpoint? And what second capability domain on Gemma 4 E2B gives the cleanest, hardest stress test of the hypothesis?
6. **Code Modularity:** Does the proposed 5-module split (`harmony_tube`, `harmony_operator`, `harmony_solver`, `harmony_stream`, `layerwise_harmony_path`) cleanly separate every mathematical concept, or would you draw the boundaries differently?
