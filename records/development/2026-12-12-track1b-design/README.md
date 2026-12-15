# Track I-B Design & Prospective Specification — Stock-Anchored Dead-Zone Multi-Context `69`-Core Fisher (`layerwise-harmony/4`)

**Date:** December 12, 2026 (CT)  
**Scope:** Prospective mathematical, simulator, and live-GPU empirical design for **Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`)** and its dependency-ordered 1-variable follow-up **Track I-C (`layerwise-harmony-clean60-v5-69core-floored-ridge`)**.  
**Tree Integrity:** `0` edits to `studies/04-round-2-overlap/`, `ComputationalTraining.lean`, `InfluenceOrganization.lean`, or locked `code/signal-trace/` modules; `purity_guard.py --strict` (`0` violations, `0` exceptions) and `verify_round2.py` (`no drift`) verified.

---

## 1. Executive Synthesis: Why Track I-A Unlocked `+40.17%` Unseen Tube Closure & `7/10` DNA Indel While Losing `A02/B02` to `climb_add`

Comparing our two completed `69`-core (`34 attn_output + 35 ffn_down`, `0` PLE, `0` 1D gain, `0` inner `Q/K/V` or `gate/up`) benchmarks alongside `researcher-challenger`'s CPU mechanism studies (**Tracks II–VI**) and our new **live-GPU `memfd` sublayer-star dissection** ([`track1b_design_probe_results.json`](track1b_design_probe_results.json)) isolates every piece of the puzzle:

| Model / Live-GPU `memfd` Slice (`0a == 0.0` Verified) | Changed Matrices (`BF16` Entries) | Unseen H1 Tube Excess Closed (`Hull`) | Unseen H1 Right Drift (`Act/Right Sel`) | Faraday P2 `$`-Safe (`/ 16`) (`k / n / l`) | `sub_err` | `climb_add` | `req_err` | DNA Indel (`/ 10`) | Arith3D (`/ 10`) |
|---|---|---|---|---|---|---|---|---|---|
| **Archived GPU Stock** | `0` (`0`) | `0.00%` (`0.00%`) | `0.0000` (`—`) | `8/16` (`8 / 0 / 0`) | `2` | `1` | `2` | `4/10` | `6/10` |
| **`carbon_test6` Arm 2** (`[0.05..4.0]`, re-centered) | `30/69` (`65.3M`) | `+19.49%` (`+12.32%`) | `0.0558` (`1.85×`) | **`13/16` (`7 / 6 / 1`)** | **`0`** | **`0`** | **`0`** | `4/10` | `5/10` |
| **Track I-A Pass 2 (`best.gguf`, `O + F`)** | `44/69` (`121.9M`) | **`+40.17%` (`+21.91%`)** | `0.0652` (`1.87×`) | `8/16` (`5 / 3 / 3`) | `1` | `2` | `2` | **`7/10`** | `5/10` |
| **Track I-A Pass 4 (`current.gguf`, `O + F`)** | `44/69` (`134.8M`) | **`+44.91%` (`+23.29%`)** | `0.0786` (`1.91×`) | `9/16` (`5 / 4 / 3`) | **`0`** | **`4`** | `1` | `6/10` | `5/10` |
| **Slice S1: Track I-A P2 `Early-O` (`1a..19a` only)** | `10/69` (`13.8M`) | `+0.65%` (`+0.67%`) | `0.0339` (`1.49×`) | **`11/16` (`5 / 6 / 3`, Tier A `7/8`)** | **`0`** | **`0`** | `1` | `2/10` | `4/10` |
| **Slice S2: Track I-A P2 `All-O` (`1a..34a` only)** | `23/69` (`27.3M`) | `+11.47%` (`+5.29%`) | `0.0485` (`1.57×`) | `8/16` (`4 / 4 / 4`) | **`0`** | `2` | `2` | `3/10` | `4/10` |
| **Slice S3: Track I-A P4 `All-O` (`1a..34a` only)** | `23/69` (`32.3M`) | `+12.31%` (`+5.65%`) | `0.0592` (`1.69×`) | **`11/16` (`5 / 6 / 3`)** | **`0`** | **`0`** | `2` | `4/10` | `4/10` |
| **Slice S4: Track I-A P2 `All-F` (`0f..34f` only)** | `21/69` (`94.6M`) | `+17.71%` (`+8.44%`) | **`0.0361` (`2.37×`)** | `6/16` (`3 / 3 / 5`) | **`4`** | `1` | **`4`** | `4/10` | **`7/10`** |

### Four Causal Findings That Govern Track I-B

1. **Cumulative Multi-Pass `ffn_down` Drift Under Pass-Re-Centered Fisher Caused `100%` of Pass 4's `climb_add` Failures (`A02`, `B02`):**
   - In full Track I-A Pass 4 (`current.gguf`), `sub_err` reached `0/16`, but `climb_add` doubled from `2` (Pass 2) to `4` (Pass 4), breaking Stock-intact `p2a-02` (`119 + 80 = 199`) and `p2b-02` (`100 + 90 = 190`).
   - Resetting **only** `ffn_down` to Stock while keeping **100% of Pass 4's `attn_output` weights** (`Slice S3: Pass-4 All-O`, SHA `624cf0ba89d0a5b7…`) **eliminated all four `climb_add` errors (`4 → 0`), restored BOTH `p2a-02` and `p2b-02` to exact, kept `p2c-01`, and lifted new repairs to `6/8` (`11/16` total)**.
   - Why? Under Track I-A's pass-re-centered Fisher (`r_c(W^{(p-1)}) ≡ 0`, `r_bg(W^{(p-1)}) ≡ 0`), Clean and Prose-8 residuals reset to zero around each pass's (and upstream layers') drifted trajectory. Pointwise `ffn_down` (`80.47%` of Track I-A's `‖dW‖_F²`) cannot inspect cross-position regime polarity directly (`Track VI`, Lean `r8a`), so unanchored multi-pass updates accumulate a token-local `+` shift (`+0.735 → +1.301` on matched symbolic ascent prefixes) until uphill climb margins cross zero.

2. **Why We Must Keep All `69` `O + down` Matrices (Super-Additive `O × F` Synergy — Do NOT Drop `ffn_down`):**
   - Although post-hoc `All-O` slices remove `climb_add`, **`attn_output` alone loses `O × F` trajectory closure and cross-domain arithmetic execution on full free generation from token 0**:
     * Unseen `Clean-60-v2` Half-1 manifold-tube closure is **super-additive** across `attn_output` and `ffn_down`: `All-O` (`+11.47%`) + `All-F` (`+17.71%`) = `+29.18%`, whereas **joint `O + F` (`best.gguf`) closes `+40.17%` (`+10.99` pp synergy)** — matching Track V's `+1.161` `Early-O × Mid-F` bilinear synergy (`Lean r7a`).
     * Live GPU Antiparallel DNA Indel requires **both stars working together**: `Early-O` (`2/10`), `All-O` (`3–4/10`), and `All-F` (`4/10`) each remain at or below Stock (`4/10`), whereas **joint `O + F` (`best.gguf`) jumps to `7/10`** because `Early-O` triggers the strategy switch from occurrence scanning to `L − pos + 1` (`Track VI`) while `ffn_down` supplies high-precision arithmetic execution (`All-F` alone lifts `Arith3D` to `7/10` vs `4/10` on `All-O`!).

3. **Why Track I-A Unlocked `Early O` (`7/10` DNA, `+40.17%` H1) While `carbon_test6` Arm 2 Scored `13/16` Faraday P2 (`0 climb_add`):**
   - Inspecting `pass-1/build.jsonl` against `carbon_test6` Arm 2 (`ridge_grid = [0.05, 0.25, 1.0, 4.0]`) reveals a two-ended ridge split:
     * **Upper end (`λ ∈ {10.0, 100.0}`):** Seven core `Early O` matrices (`6a, 7a, 9a, 13a, 14a, 15a, 16a`) required gentle high-ridge steps `λ ∈ {10, 100}` (`0.07%–0.23% dW/W`). Excluding `{10, 100}` in `carbon_test6` Arm 2 caused `no_cv_improvement` on those gentle `Early O` blocks (leaving DNA at `4/10` and H1 closure at `+19.49%`).
     * **Lower end (`λ ∈ {1e-4, 1e-3, 1e-2}`):** Four Pass-1 matrices (`17a, 18a, 20a, 26f`) selected `λ = 0.0001` (`500×` below `0.05`, driving `26f` to `0.932% dW/W`, the #1 perturbation in the model) and `21a` selected `0.01`. That explains why `Slice S1` (`Pass-2 Early-O 1..19`, where every written matrix used `λ ≥ 0.1` except `17a/18a`) scored **`11/16` (`7/8` Tier A, `0 climb_add`)**, whereas adding `20a..34a` (`Slice S2`) dropped Pass 2 to `8/16` (`2 climb_add`).
   - In our live `GPU 0` Pass 1–2 pre-flight check on `[0.05, 0.25, 1.0, 4.0, 16.0, 64.0]` ([`track1b_design_probe_results.json`](track1b_design_probe_results.json)), `29/31` written Pass-1 matrices chose `16.0` or `64.0`, `26f` hit the `0.05` floor (cutting Pass-1 `right_rms` `-29.4%` from `0.0462 → 0.0326`), **and under pass-re-centering (`r_c = 0`), Pass-2 `right_rms` still grew `+49.4%` (`0.0326 → 0.0487`)** — proving both mechanisms exist and must be tested **one variable at a time**.

---

## 2. Formal Lean 4 Foundation (`spec/lean/EquivariantRelayAndExecution.lean`, Section `(r9)`)

Per `AGENTS.md` (*Lean-First Research Workflow*), all mathematical identities and descent invariants for Track I-B and Track I-C are formalized and kernel-verified (`0 sorry`, `0` warnings, `#print axioms` clean: `[propext, Classical.choice, Quot.sound]`, executable `Rat` witnesses in [`equivariant_relay_execution_lean_witness.json`](../2026-12-12-joint-deliberation-and-proposal/equivariant_relay_execution_lean_witness.json); `20` main theorems in [`EquivariantRelayAndExecution.lean`](../../../spec/lean/EquivariantRelayAndExecution.lean), **`89` total verified `0 sorry` theorems** across the repository):

1. **`deadzone_sq_majorized`:** Proves universal $1$-smooth quadratic majorization of the Stock dead-zone residual $d(x) = \operatorname{dz}(x, z_0, r_{\text{dz}})$ across all $9$ boundary-crossing sign regions ($r_{\text{dz}} \ge 0$):
   $$\forall x, \delta, z_0 \in \mathbb{Q},\; r_{\text{dz}} \ge 0:\qquad \big(\operatorname{dz}(x + \delta, z_0, r_{\text{dz}})\big)^2 \le \big(\operatorname{dz}(x, z_0, r_{\text{dz}}) + \delta\big)^2.$$
2. **Theorem `r9a` (`recentered_vs_zero_radius_vs_stock_deadzone_fisher_trilemma`):**
   - **Pass-Re-Centered Fisher (`Track I-A`):** Exerts zero restoring pull even after cumulative drift breaches Stock's LOO resolution ($r_{\text{dz}} < x < \Delta \implies \delta_p = (\Delta - x)/(1 + \beta) > 0$).
   - **Zero-Radius Stock Point Anchor (`Run C multipass`):** Opposes movement even strictly inside natural single-trace noise ($0 < x \le r_{\text{dz}} \implies r_c = x > 0$), stalling at $x_{\text{pt}}^* = \Delta / (1 + \beta)$.
   - **Stock-Anchored Dead-Zone Fisher (`Track I-B`):** Exerts **exact zero restoring gradient inside $[-r_{\text{dz}}, r_{\text{dz}}]$** and **strict restoring pull outside**, converging to the unique equilibrium $x_{\text{dz}}^* = \frac{\Delta + \beta r_{\text{dz}}}{1 + \beta}$, which strictly escapes `Run C`'s stall ($x_{\text{pt}}^* < x_{\text{dz}}^*$, witness `1/2 < 13/20`) while contracting excess outside $r_{\text{dz}}$ by $1 / (1 + \beta)$ ($x_{\text{dz}}^* - r_{\text{dz}} = (\Delta - r_{\text{dz}})/(1 + \beta)$).
3. **Theorem `r9b` (`stock_deadzone_majorized_gauss_newton_descent_and_fixed_point`):**
   Keeping the **full unclipped Riemannian Fisher curvature** $H_{\text{nat}} = 1 + \beta_c + \beta_{\text{bg}} + \lambda > 0$ on the LHS (both inside and outside the Stock dead-zone ball!) while putting the Moreau exact dead-zone gradient $g_{\text{dz}}(x) = (x - \Delta) + \beta_c \operatorname{dz}(x, z_{c,0}, r_c) + \beta_{\text{bg}} \operatorname{dz}(x, z_{\text{bg},0}, r_{\text{bg}})$ (exact gradient of $F(x) = \frac{1}{2}\mathcal{J}_{\text{dz}}(x)$, half the displayed sum of squares, with explicit zero branch at zero displacement) on the RHS guarantees **kink-free descent of the linearized fixed-projection Gauss-Newton surrogate across every dead-zone sphere boundary** without chatter:
   $$2 F(x + \delta_{\text{GN}}) \le 2 F(x) - \frac{H + \lambda}{H^2}\,g_{\text{dz}}(x)^2 < 2 F(x) \qquad (\forall g_{\text{dz}}(x) \ne 0,\; \lambda \ge 0;\; \text{witness } 16/25 \to 63593/186050),$$
   paired in production with exact post-BF16 nonlinear line-search verification $\mathcal{J}_{\text{dz}}(W_{\text{cand}}) < \mathcal{J}_{\text{dz}}(W_{\text{base}})$.
4. **Theorem `r9c` (`ridge_floor_bounds_nullspace_noise_while_preserving_signal_gain`):**
   Flooring dimensionless ridge $\lambda \ge \lambda_{\min}$ shrinks worst-case near-null single-fold noise gain $1/\lambda$ by $\lambda_{\min} / \lambda_{\text{raw}}$ (`500×` from `1e-4` to `0.05`; `666.7×` to $1/N_{W,\text{Half0}} = 1/15$) while retaining $\ge M / (M + 1)$ of unregularized signal step on modes $\tilde{\sigma}^2 \ge M \lambda_{\min}$.
5. **Theorem `r9d` (`relational_attn_and_bounded_ffn_preserve_uphill_ascent_margin`):**
   Proves that whenever relational `attn_output` provides bidirectional polarity ($\Delta d_O > -d_0 > 0, \Delta f_O \le 0, \Delta c_O \le 0$) and Stock-Dead-Zone anchoring bounds `ffn_down` common-mode drift to $\Delta c_F < -c_0 - \Delta c_O$, downhill is repaired ($d' > 0$), friction stays negative ($f' < 0$), and uphill climb strictly avoids `climb_add` ($c' < 0$; witnesses `+301/1000` unbounded Pass 4 vs `-142/125` `34-O` and `-159/250` bounded `69`-core).

### 3-Seed Coupled Multi-Block BF16 Simulator Verification (`6` Open-Ended Causal Passes)

Tested on `GPU 0` (`3` seeds `101, 202, 303`, `8` alternating relational-`O` + nonlinear-GELU-gate-`F` blocks, exact BF16 quantization at every block install; [`track1b_design_probe_results.json`](track1b_design_probe_results.json)):

| Simulator Arm (`6` Open-Ended Passes, 3-Seed Mean, Row-Interleaved & Fold-Isolated CV) | Unseen Tube Closed (`Downhill Repaired`) | Unseen Clean Drift | Active / Clean Selectivity |
|---|---|---|---|
| `sim_zero_radius_point_anchor` (`r_dz = 0`, `Run C` regime) | `+75.14%` (`97.9%`) | `0.4370` | `1.38×` |
| `sim_recentered_unfloored_1e4` (`r_c = 0`, `λ_min = 1e-4`, `Track I-A` regime) | `+97.35%` (`100.0%`) | `0.7540` | `1.25×` |
| `sim_recentered_floored_0p05` (`r_c = 0`, `λ_min = 0.05`) | `+97.32%` (`100.0%`) | `0.7500` | `1.24×` |
| **`sim_stock_deadzone_69core` (`Track I-B`, Lean `r9a–b`)** | **`+88.81%` (`100.0%`, `+13.67` pp vs point)** | **`0.5170` (`-31.4%` vs re-centered)** | **`1.32×` (`> 1.25×` re-centered)** |
| `sim_relational_attn_only_dz` (`O`-only + Stock-DZ) | `+88.59%` (`100.0%`) | `0.5430` | `1.27×` |

---

## 3. Prospective Specification of Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`)

### One-Variable Discipline (`Track I-A` $\to$ `Track I-B`)
Track I-B changes **strictly ONE algorithmic mechanism** relative to Track I-A (`layerwise-harmony-clean60-v3-69core-fisher`, `PROPOSAL.md` §4 `Run I-B`):
- **Unchanged from Track I-A:**
  * Editable tensor scope: `tensor_scope = "core69_output_only"` (`69` disjoint 2D matrices `blk.1..34.attn_output.weight` + `blk.0..34.ffn_down.weight`; `0a` untouched Control C1; `532/532` non-core69 tensors byte-identical to `ORIGINAL_MODEL`).
  * Inputs: `Clean-60-v2` Half 0 (`15W + 15C`) + `background-anchor-8.json` (`8` non-numeric prose tasks; `0` Symbolic/DNA/P2 prompts).
  * Wrong-only objective: Donor-mean centered convex-hull + spotless LOO dead-zone `(Turn, Gain)` manifold tube (`P_in = I, P_out = I`).
  * Strict fold-isolated 2-fold CV (`Fold 0: 8W+8C+4Bg <-> Fold 1: 7W+7C+4Bg`), `K = 8` Rademacher Hutchinson probes, `DEFAULT_RIDGE_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]`, `8` D-PCG iterations, `BF16ErrorFeedbackState`, and canonical open-ended `wrong_trace_approximated_correct_trace` stop signal (`0` pass cap, live streaming to `splice_path_card.py` on port `8793`).
- **Single Changed Mechanism (`clean_bg_anchor_mode = "stock_loo_deadzone"`):**
  * At Pass 0 (unmodified Stock $W_0$), cache the immutable native Stock merge-I/O `(t_stock_c[k], l_stock_c[k])` on all `15` Half-0 spotless clean answers and `(t_stock_bg[k], l_stock_bg[k])` on all `8` Prose-8 documents across blocks $k = 1 \dots 69$ (`0` extra model passes — already present in the verified Pass-0 Stock baseline!).
  * At every block $k$ and pass $p \ge 1$, define the **Stock-Anchored Dead-Zone Residuals** around immutable Stock $(t_{\text{stock}}, l_{\text{stock}})$:
    $$e_{T,s}^{\text{dz}}(W_k) = \Delta T_s(W_k) \cdot \max\!\left(0,\; 1 - \frac{r_{\text{dz},T}(k)}{\|\Delta T_s(W_k)\|_2}\right) \sqrt{\frac{\omega_s}{S_{T,k}}}, \qquad \Delta T_s(W_k) = T_s(W_k) - T_{s,\text{stock}}(W_0),$$
    $$e_{L,s}^{\text{dz}}(W_k) = \operatorname{sign}\!\big(\Delta L_s(W_k)\big)\max\!\Big(0,\; |\Delta L_s(W_k)| - r_{\text{dz},L}(k)\Big) \sqrt{\frac{\omega_s}{S_{L,k}}}, \qquad \Delta L_s(W_k) = L_s(W_k) - L_{s,\text{stock}}(W_0).$$
  * **Majorized Gauss-Newton Solve (`Lean r9b`):**
    - **LHS Operator (unchanged full Riemannian metric, active inside and outside dead zone):**
      $$H_{\text{nat}} = J_w^\top J_w + \beta_{\text{eff}}\, J_{c,\text{unc}}^\top J_{c,\text{unc}} + \beta_{\text{bg,eff}}\, J_{\text{bg,unc}}^\top J_{\text{bg,unc}} + \lambda D_{\text{floor}}^{-1}.$$
    - **RHS Gradient (Moreau exact chain-rule gradient of wrong tube + Stock dead-zone balls):**
      $$-g_{\text{joint}}(W_{\text{base}}) = -\Big(J_w^\top r_w(W_{\text{base}}) + \beta_{\text{eff}}\, J_{c,\text{unc}}^\top r_c^{\text{dz}}(W_{\text{base}}) + \beta_{\text{bg,eff}}\, J_{\text{bg,unc}}^\top r_{\text{bg}}^{\text{dz}}(W_{\text{base}})\Big).$$
    - **2-Fold Isolated CV & Exact BF16 Line Search:** Evaluate the exact joint dead-zone objective
      $$\mathcal{J}_{\text{dz}}(W_k) = \|r_w(W_k)\|_2^2 + \beta_{\text{eff}}\,\|r_c^{\text{dz}}(W_k)\|_2^2 + \beta_{\text{bg,eff}}\,\|r_{\text{bg}}^{\text{dz}}(W_k)\|_2^2,$$
      admitting a step iff $\mathcal{J}_{\text{dz}}^{\text{CV}}(\lambda) < \mathcal{J}_{\text{dz}}^{\text{CV}}(W_{\text{base}})$ on held-out folds (evaluated with each validation fold's own isolated dead-zone radii and trace ratios!) and $\mathcal{J}_{\text{dz}}(W_{\text{cand}}) < \mathcal{J}_{\text{dz}}(W_{\text{base}})$ post-BF16 rounding.

### Parameter Provenance Table (`AGENTS.md` Numbers Rule — Zero Borrowed or Guessed Values)

| Parameter | Value / Formula | `measured_from` | `derivation` | `scales_with` |
|---|---|---|---|---|
| `clean_stock_deadzone_radii` | $r_{\text{dz},T}^{(c)}(k) = \frac{r_{\text{hull},T}(k)}{\sqrt{N_c}}$, $r_{\text{dz},L}^{(c)}(k) = \frac{r_{\text{hull},L}(k)}{\sqrt{N_c}}$ | `studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-half0-baseline-sha256.json` | Cohort-scaled per-step LOO convex-hull residual thickness $(r_{\text{hull},T}, r_{\text{hull},L}) / \sqrt{N_c}$ across the fold's/cohort's $N_c \in \{8, 7, 15\}$ context-matched clean trajectories (`20f`: $0.12546 / \sqrt{15} = 0.03239$, strictly above Pass-1 noise `0.0132` and binding on cumulative multi-pass common-mode drift; experimental per-step dead-zone radius with `0` borrowed constants, not a sampling-confidence SE claim or `round-2-method.json`'s historical whole-answer `approved_mean_row_split` limit). | Clean fitting cohort count $N_c$ ($1/\sqrt{N_c}$) and per-block LOO donor manifold radius $r_{\text{hull}}(k)$. |
| `bg_stock_deadzone_radii` | $r_{\text{dz},T}^{(\text{bg})}(k) = \sqrt{\frac{V_{\text{bg},T}(k)}{N_{\text{bg}}}}$, $r_{\text{dz},L}^{(\text{bg})}(k) = \sqrt{\frac{V_{\text{bg},L}(k)}{N_{\text{bg}}}}$ | `studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json` | Between-document Stock mean scale $\sqrt{V_{\text{bg}} / N_{\text{bg}}}$ where $V_{\text{bg}}(k) = \frac{1}{N_{\text{bg}} - 1}\sum_{b=1}^{N_{\text{bg}}} \|\bar{z}_{b,\text{stock}}(k) - \bar{z}_{\text{bg,stock}}(k)\|^2$ across the fold's/cohort's $N_{\text{bg}} \in \{4, 4, 8\}$ prose documents (experimental per-step dead-zone radius, not a sampling-confidence SE claim). | Background document count $N_{\text{bg}}$ ($1/\sqrt{N_{\text{bg}}}$) and per-block between-document Stock variance $V_{\text{bg}}(k)$. |
| All remaining parameters (`69` tensors, `K=8` probes, `S_T, S_L`, `β_eff, β_bg_eff`, `2`-step stop) | Identical to Track I-A | [`runs/layerwise-harmony-clean60-v3-69core-fisher/declaration.json`](../../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher/declaration.json) | Held strictly fixed for clean 1-variable causal attribution against Track I-A. | Identical to Track I-A. |

---

## 4. Prospective Falsifiable Predictions (`Track I-B`) & Clean Follow-Up (`Track I-C`)

### Mandatory Controls & Falsifiable Predictions for Track I-B
- **Controls (`C1–C3`):**
  * **C1:** `0a == 0.0` exact across all Half-0, Unseen Half-1, and Ordinary-30 identical-token evaluations.
  * **C2:** `140/140` Stock Half-0 `.f32` baseline SHA-256s match `clean-60-v2-half0-baseline-sha256.json`.
  * **C3:** `532/532` non-core69 GGUF tensors byte-identical to `ORIGINAL_MODEL` (`0` PLE, `0` 1D gain, `0` inner `Q/K/V` or `gate/up` bytes touched; `0` `NaN`/`Inf`).
- **Predictions (`P1–P3`) vs Track I-A (`best.gguf` Pass 2 & `current.gguf` Pass 4):**
  * **P1 (Bounded Multi-Pass Drift):** Unlike Track I-A (where Half-0 `right_step_rms` crept monotonically `0.0462 → 0.0668 → 0.0747 → 0.0786` and Pass-4 `climb_add` doubled `2 → 4`), Stock-Anchored Dead-Zone Fisher stabilizes late-pass `right_step_rms < 0.065` (`unseen Half-1 right_step_rms < 0.060`) and activates nonzero `dz_restoring_blocks > 0` from Pass 2 onward without stalling at `Run C`'s `~20%` point-anchor ceiling.
  * **P2 (Preserved Super-Additive `O × F` Trajectory Closure):** Unseen `Clean-60-v2` Half-1 identical-token `(Turn, Gain)` tube excess closure reaches **`> +30%`** (retaining `O × F` synergy far above `All-O`'s `+11.47%` and `carbon_test6` Arm 2's `+19.49%`) with active/right selectivity **`> 2.0×`** (up from Track I-A's `1.87×`) and word-conditioned permutation `p ≤ 0.001`.
  * **P3 (Elimination of Multi-Pass `climb_add` Escalation While Retaining `O × F` Transfer):** On the read-only post-run 180-prompt diagnostic suite, `climb_add` on `$`-safe Faraday P2 drops from Pass 4's `4` (`A02, B02` regressions) to **`≤ 1`** with Faraday P2 rising to **`≥ 11/16`** (`≥ 6/8` Stock kept), while retaining **`≥ 6/10` Antiparallel DNA Indel** (vs `4/10` Stock and `2–4/10` `O`-only slices), **`30/30` `Conditional-30`**, and **`18/18` `Ordinary-30`**.
- **What Would Weaken the Hypothesis (`would_weaken_it`):**
  1. If `Stock-Dead-Zone Fisher` stalls Pass-2+ wrong-tube closure near Pass 1 (`< +22%` unseen Half-1 tube closure, behaving like a zero-radius point anchor despite the $r_{\text{hull}}/\sqrt{N_c}$ dead zone), OR
  2. If `climb_add ≥ 2` and `B01/C01` losses already appear in **Pass 1** even with Stock-Dead-Zone anchoring active — which would prove that Pass-1 single-matrix `λ = 0.0001` null-space steps (`26f` at `0.681% dW/W`, `17a, 18a, 20a`), rather than multi-pass re-centering alone, are the primary cause of Faraday P2 collateral loss, directly triggering **Track I-C**.

### Dependency-Ordered Clean 1-Variable Follow-Up: Track I-C (`Single-Answer Curvature-Share Ridge Floor`, Lean `r9c`)
To maintain strict 1-variable discipline without confounding `Stock-Dead-Zone` anchoring (`r9a–b`) and `λ = 1e-4` null-space suppression (`r9c`), **Track I-C** is pre-specified as the immediate 1-variable follow-up on top of Track I-B:
- **Single Changed Parameter (`minimum_dimensionless_ridge`):**
  * `value`: $\lambda_{\min} = 1 / N_{W,\text{Half0}} = 1 / 15 \approx 0.06667$, filtering `DEFAULT_RIDGE_GRID` to `{λ ∈ DEFAULT_RIDGE_GRID : λ ≥ 1 / N_{W,Half0}} = [0.1, 1.0, 10.0, 100.0]`.
  * `measured_from`: `studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json` (`N_{W,Half0} = 15` Half-0 wrong trajectories).
  * `derivation`: Each single wrong trajectory carries an expected $1 / N_{W,\text{Half0}}$ share of $\operatorname{tr}(J_w^\top J_w)$; flooring $\lambda \ge 1 / N_{W,\text{Half0}}$ prevents PCG from amplifying sub-single-answer singular modes (`1,000×` null-space noise reduction vs `1e-4` per Lean `r9c`) while preserving `10.0` and `100.0` where `Early O` (`6a..16a`) writes its relational routing star.
  * `scales_with`: Inverse fitting wrong-cohort cardinality $1 / N_{W,\text{fit}}$.

---

## 5. Implementation Blueprint for Native Production Launch (After the independent reviewer Whole-Build Review)

When Marcos gives the go-ahead to launch Track I-B:
1. Add `clean_bg_anchor_mode: str = "pass_recentered"` (`"pass_recentered"` | `"stock_loo_deadzone"`) to `code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py` and `harmony_experiment.py` (defaulting to `"pass_recentered"` so all `21/21` existing unit tests remain bit-identical, plus new unit tests verifying Moreau gradient parity, `r_dz = 0` inside-ball exactness, and global `r9b` majorized descent).
2. Obtain independent **the independent reviewer whole-build review** (`AGENTS.md`) on the diff, unit tests, `purity_guard.py --strict`, and `runs/layerwise-harmony-clean60-v4-69core-stock-deadzone/declaration.json`.
3. Register the run line in `studies/04-round-2-overlap/ROUND-2.md` **before** creating its run folder (`STATE.md` anti-drift rule), verify `verify_round2.py` (`no drift`), and launch on local `GPU 0` (`systemd-run`, live-streaming to canonical 3-trace visualizer `http://127.0.0.1:8793/` and telemetry observatory `http://127.0.0.1:8797/`).
