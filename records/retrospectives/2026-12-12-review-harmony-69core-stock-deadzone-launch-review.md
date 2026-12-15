# the independent reviewer Whole-Build Pre-Launch Review — Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`, `layerwise-harmony/4`)

**Date:** December 12, 2026 (CT)  
**Reviewer:** The independent reviewer whole-build review subagent (non-Anthropic `gemini-4-carbon-high`, conversation `686866fa-2bc1-40eb-b7e0-819ef0da61c5`), cross-checked with static peer review from `researcher-challenger` (`peer-session-ref`).  
**Scope:** Adversarial pre-launch whole-build audit of Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`, format `layerwise-harmony/4`: strict 1-variable ablation of Track I-A `layerwise-harmony-clean60-v3-69core-fisher` setting `clean_bg_anchor_mode="stock_loo_deadzone"`, `tensor_scope="core69_output_only"`, `target_mode="manifold_tube"`, `clean_fisher_enabled=True`, `background_fisher_enabled=True` with `background-anchor-8.json`, `strict_fold_isolated_cv=True`) per `AGENTS.md` (*"the independent reviewer reviews the whole build"*), `STATE.md`, `journal/2026-11-26-approximation-not-correction.md`, `studies/04-round-2-overlap/round-2-method.json`, `records/development/2026-12-12-track1b-design/README.md`, verified Lean 4 specifications (`ComputationalTraining.lean` + `InfluenceOrganization.lean` + `EquivariantRelayAndExecution.lean`), and the four historical foundation papers strictly as mathematical provenance.

---

## 1. Reviewed Source Versions, SHA-256 Digests & Line Numbers

| File | Verified SHA-256 | Audited Sections & Line Ranges |
|---|---|---|
| `spec/lean/EquivariantRelayAndExecution.lean` | `57df360a0fe33a8806410bb97ea2fbef3a74dbca732594ec134a4552a0dfa451` | Sections `(r1)–(r9)` (`lines 1–1055`), especially Section `(r9)` (`lines 588–901`) & exact-`Rat` executable witnesses (`lines 989–1055`): `stockDeadZoneResidual` (`618–622`), `stockDeadZoneJointObj2` (`625–629`), `stockDeadZoneJointGrad` (`632–633`), `deadzone_sq_majorized` (`666–708`), `r9a_recentered_vs_zero_radius_vs_stock_deadzone_fisher_trilemma` (`712–756`), `r9b_stock_deadzone_majorized_gauss_newton_descent_and_fixed_point` (`760–847`), `r9c` (`851–883`), `r9d` (`887–900`) |
| `spec/lean/ComputationalTraining.lean` | `a2c5a12fdad5892d46e46058098f5fb851935387a6b3d0a7ac9d73b234ae939c` (frozen stripped SHA `7d220434…e8f7`) | Sections `(a)–(j5)` (`lines 1–2474`), especially `(j1)–(j5)` (`lines 1982–2474`): convex-hull projection, dead-zone resolution ball, floored Block-Jacobi metric, Clean-Fisher Natural GN |
| `spec/lean/InfluenceOrganization.lean` | `5acd6e51bf3bd17b825eb1a873884232dc3af2c5c9bd27233e887c9beb1bace7` | Sections `(m1)–(m11)` (`lines 1–978`): PLE shortcut blindness (`m3`), inner-factor severance (`m4`), Multi-Context Carrier-Fisher (`m7`), unfiltered tube `P_out = I` (`m8a–b`), simplex donor-mean centering (`m9a–b`), fold trace-ratio scale invariance & `P_in` double-counting (`m10a–b`), 0-ULP output-only pre-cache equivalence (`m11`) |
| `code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py` | `3cd93c34dba97f33289af8c309dd2ccf26d212b96f68dc60e20e272c65c9f88a` *(docstring provenance refined from `6d2f32f3…`; `0` executable lines changed)* | `CLEAN_BG_ANCHOR_MODES` (`54`), `StockDeadZoneRadii` (`82–89`), `apply_stock_deadzone_turn_gain` (`91–126`), `compute_stock_deadzone_radii_table` (`128–208`), `project_convex_hull_batch` & `compute_manifold_tube_targets` (`223–314`), `block_participating_tensors` (`317–384`), `_ffn_pre_down` / `_attn_pre_output_at_positions` / `_merge_io_turn_gain` (`386–432`), `canonical_half0_cv_fold_mask` / `build_layerwise_wrong_only_targets` / `build_strict_fold_isolated_targets` (`434–758`), `solve_single_block_harmony` (`821–1662`), `run_causal_layerwise_pass` (`1664–3598`) |
| `code/signal-trace/pipeline/weight_edit/layerwise_harmony_experiment.py` | `5a98c461176088522648ec5adb120e64bd436b1a8925fb184b70e404eab6d945` *(added `status="failed"` write to `live-progress.json` inside `except BaseException:` from `6f1e0879…`; `0` solver/objective lines changed)* | `_capture_residual_chunked` (`94–146`), `evaluate_layerwise_stop_signal` (`148–235`), `run_layerwise_harmony_experiment` (`237–1121`), including `layerwise-harmony/4` selection (`293–313`), resume replay & `baseline-bg` Stock safety (`457–635`), full + fold-isolated Stock dead-zone radii construction (`636–685`), causal sweep & `dz_restoring_blocks` observability (`688–1121`) |
| `code/signal-trace/pipeline/weight_edit/test_layerwise_harmony.py` | `6cabcdbced4d14d159758eab916f0ebf075e631069add063bbdca9be22dc8f35` | All `14` unit & Lean parity tests (`lines 27–1239`), including the 2 new `Lean r9` tests `test_stock_deadzone_moreau_gradient_nan_safety_and_majorization_lean_r9` (`916–994`) and `test_stock_loo_deadzone_radii_and_multipass_restoring_pull_lean_r9ab` (`995–1236`) |
| `code/signal-trace/pipeline/research_guard/purity_guard.py` | `f012be46d79b10a2dc2873aa702916e35d36397b01cd4f2283990feb619be754` | Full AST + transitive `pipeline.*` token-purity / DTW / pass-cap guard & `CLEAN60_V2_IMMUTABLE_SHAS` (`lines 1–548`) |
| `code/signal-trace/pipeline/research_guard/lean_spec.py` | `e174ced851146a954d925471e177f49165a7261571e935a54d5df505b148e4d9` | Lexical + Lean 4.36.0 kernel `#print axioms` audit (`lines 1–257`) |
| `code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py` | `62dc15e5c0dccff5ed37db22b3772c3a91242a1d96804a03059c0bf6ff45b3ec` | `_write_changed_pages` (`240–255`), `Gemma4TraceModel` (`257–536`), `BF16ErrorFeedbackState` (`631–845`) |
| `code/signal-trace/pipeline/weight_edit/harmony_experiment.py` | `9b1531ed6784e8b71667c44cb595ce1c2d730a23a9c82c72387d182ca49737ad` | `canonical_tokens_sha256` (`74–82`), `capture_residual_batch` (`169–285`), `write_half0_eval_dir` (`287–331`) |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `b614fb352ec2dd5c66851c407e96cd59f227b3e5a2293a22d7aa8230f3a3d715` | `_verify_baseline_dir_integrity` & `_resolve_reused_stock_half0_baseline` (`285–425`), `_evaluate_localized_half0_dirs` & `summarize_localized_trace_blocks` (`1204–1402`) |
| `records/development/2026-12-12-track1b-design/README.md` | `9547a562a93082a9260ceb0c4ce88ba286eede1f0bcf84818d1c94611f4448f1` | Track I-B specification, sublayer-star dissection (`track1b_design_probe_results.json` SHA `0e08bf008779b16f…`), row-interleaved & fold-isolated BF16 simulator, parameter provenance table, and falsifiable predictions (`lines 1–140`) |

Also read and verified against: `STATE.md`, `AGENTS.md`, `journal/2026-11-26-approximation-not-correction.md`, `journal/2026-11-07-{clarifications,multitrace-purpose,round-two-restart}.md`, `studies/04-round-2-overlap/round-2-method.json`, `studies/04-round-2-overlap/ROUND-2.md`, `records/retrospectives/2026-12-12-review-harmony-69core-fisher-launch-review.md`, `code/signal-trace/pipeline/research_guard/verify_round2.py`, `code/signal-trace/pipeline/observability/{recorder,instrumentation}.py`, and the four historical foundation reports (`reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `reports/how-the-trace-derived-edit-works.pdf`, `reports/how-the-path-edit-works.pdf`, `reports/Iterative_Learning_from_Computational_Traces.docx`) strictly as historical mathematical provenance per Marcos (Nov 28, 2026).

### Live Verification Summary
- **Lean 4.36.0 Kernel & Axiom Audit (`0 sorry`, `0` imports, `0` escape keywords, `#print axioms` strictly in `{propext, Classical.choice, Quot.sound}`):**
  - `ComputationalTraining.lean`: **`48/48`** named theorems (`a–j5`) compiled & frozen hash verified (`lean-spec: compiled`).
  - `InfluenceOrganization.lean`: **`37/37`** `theorem`/`lemma` declarations compiled + `lean --run` exact-`Rat` witness exited `0`.
  - `EquivariantRelayAndExecution.lean`: **`30/30`** `theorem`/`lemma` declarations (`26` public + `4` private helper theorems in Section `r9`, including `deadzone_sq_majorized`, `r9a`, `r9b`, `r9c`, `r9d`) compiled + `lean --run` exact-`Rat` witness exited `0` (`dzInside_r9 == 0`, `xPt_r9 = 1/2 < xDz_r9 = 13/20`, kink-crossing `objBefore_r9 = 16/25 -> objAfter_r9 = 63593/186050`, `nullNoiseReduction_r9 == 500`, `cBounded69_r9 = -159/250 < 0`).
- **Automated Test & Guard Suites:**
  - `test_layerwise_harmony.py`: **`14/14` OK** (`20.94s`), including both new `Lean r9` tests.
  - `test_purity_guard.py` + `test_lean_spec.py`: **`15/15` OK** (`8` + `7`).
  - `purity_guard.py --strict`: **`CLEAN — 0 violations, 0 exceptions`**.
  - `verify_round2.py`: **`round-2 verifier: no drift`**.

---

## 2. Mathematical & Algebraic Verification of (A)–(F)

### (A) Four Research Constants, `core69_output_only` Scope, Control C1, Zero Non-Core Writes, Zero `max_passes`, Zero Protection Veto — **PASS**
1. **Strict 69-Matrix Output-Only Scope (`layerwise_harmony_path.py:333–346`):** `block_participating_tensors(..., tensor_scope='core69_output_only')` returns `()` for `0a`, `('blk.L.attn_output.weight',)` for `1a..34a` (`34` matrices), and `('blk.L.ffn_down.weight',)` for `0f..34f` (`35` matrices) = **`69` strictly disjoint 2D BF16 matrices**. It touches **zero** `0a` tensors, **zero** `token_embd`, **zero** `105` PLE tensors (`per_layer_*`, `inp_gate`, `proj`, `post_norm`), **zero** `216` 1D norm/scale gains, and **zero** `132` inner `Q/K/V` or `gate/up` matrices (`InfluenceOrganization.lean` `m3, m4`). `_write_changed_pages` (`gemma4_trace_graph.py:240–255`) clamps OS page writes strictly to `[offset, offset + len(after_bytes))`, guaranteeing byte-exact preservation of all `532/532` non-core69 GGUF tensors.
2. **Control C1 Across All 38 Sequences (`layerwise_harmony_experiment.py:94–145, 161–166, 582–618, 833–873`):** `_capture_residual_chunked` verifies `obs_sha == canonical_tokens_sha256(chunk)` across every chunk of `wrong_members` (`15`), `right_members` (`15`), and `bg_members` (`8`) = **all `38` sequences** at Pass 0 and at every pass boundary, raising `ValueError` on any mismatch. `evaluate_layerwise_stop_signal` hard-enforces `identical_tokens_verified == True` and `max(c0_turn, c0_gain) <= 1e-5` (`0a == 0.0` exact).
3. **Four Research Constants, Open-Ended Loop & Zero Protection Veto (`layerwise_harmony_experiment.py:186–198, 688–1037`):**
   - Wrong trace via MergeIO $(T_k, L_k)$, spotless `Clean-60-v2` correct trace, real-time curved 3-trace streaming via `pass-<p>/build.jsonl`, `live-progress.json`, and `pass-<p>/path-profile.json` into canonical `tools/observability/splice_path_card.py` on port `8793`, and open-ended `wrong_trace_approximated_correct_trace` stop signal.
   - `protection_rows == 0` (`line 683`); `rule.protection_terms_enabled=True` is unconditionally rejected (`layerwise_harmony_experiment.py:256–257`); `protected_traces_preserved` (`line 226`) is a read-only diagnostic boolean that never gates checkpoint promotion (`if dist_now < best_dist:`, `line 922`) or stopping; zero `max_passes` anywhere (`while True:` at `line 688`).
4. **Historical Provenance Alignment:** Track I-B synthesizes Paper 1 Edit D's 8-ordinary-request background conditioning (`background-anchor-8.json`), Paper 2's fixed-text 105-merge turn probe and equal per-question weighting, Paper 3's causal `0a -> 34f` output-matrix PCG + 2-fold held-out BF16 ridge selection, and Doc 4's immutable reference-tolerance anchoring during multi-pass trajectory refresh — without reverting to free-generation word drift, centroid collapse, or single-pair DTW.

---

### (B) Exact Moreau Euclidean-Ball ($\mathbb{R}^{1536}$) & 1D Interval ($\mathbb{R}^1$) Stock Dead-Zone Residual Math & `Lean r9b` Surrogate + Post-BF16 Nonlinear Descent — **PASS**
1. **Autograd NaN Safety at `dt == 0` and on Sphere Boundaries (`layerwise_harmony_path.py:91–126`):**
   - `apply_stock_deadzone_turn_gain` places `torch.where` **inside** `torch.sqrt`: `safe_nt = torch.sqrt(torch.where(outside_t, nt_sq, torch.ones_like(nt_sq)))`. Whenever `not outside_t` (including `dt == 0` bit-exactly), `torch.sqrt` receives `1.0` (derivative $0.5$, finite) and `1.0 - rt / safe_nt` divides by `safe_nt >= min(rt, 1.0) > 0` (`rt == 0.0` takes the division-free `et = dt * swt` branch). Primal, reverse-mode VJP, and forward-mode JVP are **100% NaN-free** everywhere on $\mathbb{R}^{1536} \times \mathbb{R}$.
2. **Exact Multivariable Moreau Chain-Rule Identity $\nabla_W \big(\frac{1}{2}\|e^{\text{dz}}(W)\|_2^2\big) = J_{\text{unc}}^\top e^{\text{dz}}(W_{\text{base}})$:**
   - By Moreau's Proximity Theorem on $B_2(0, r) \subset \mathbb{R}^D$ (and $[-r_L, r_L] \subset \mathbb{R}^1$), contracting the tangential-vs-radial Jacobian $\big[(1 - \frac{r}{\|u\|_2})I_D + \frac{r}{\|u\|_2}\frac{u u^\top}{\|u\|_2^2}\big]$ against $e_T^{\text{dz}}(u) \parallel u$ collapses identically to $u$, so $\nabla_W \big(\frac{1}{2}\mathcal{J}_{\text{dz}}(W)\big)\big|_{W_{\text{base}}} = J_w^\top r_w + \beta_{\text{eff}} J_{c,\text{unc}}^\top r_c^{\text{dz}} + \beta_{\text{bg,eff}} J_{\text{bg,unc}}^\top r_{\text{bg}}^{\text{dz}}$ (gradient of half the sum of squared residuals $F = \frac{1}{2}\mathcal{J}_{\text{dz}}$ in Lean `r9b`, verified to `< 1e-13` against direct `float64` autograd).
3. **`Lean r9b` Linearized Surrogate Bound + Exact Post-BF16 Nonlinear Objective Descent:**
   - For any closed convex set $C \subset \mathbb{R}^D$, $\|d(u + \delta)\|_2^2 \le \|d(u) + \delta\|_2^2$ (`deadzone_sq_majorized`). `Lean r9b` proves strict kink-free descent of the linearized fixed-projection Gauss-Newton surrogate with full unclipped $H_{\text{nat}}$ on the LHS, while `solve_single_block_harmony` enforces exact nonlinear decrease `lc_tot < loss0` (`lc_tot = lc_w + lc_c + lc_bg` evaluated on `eval_clean_dz_chunks` and `eval_bg_dz_chunks`) after BF16 rounding.

---

### (C) Strict Fold-Isolated 2-Fold CV (`Fold 0: 8W+8C+4Bg <-> Fold 1: 7W+7C+4Bg`) — **PASS**
1. **Zero Cross-Fold Leakage in `dz_radii_f0` and `dz_radii_f1` (`layerwise_harmony_experiment.py:660–684`, `layerwise_harmony_path.py:128–208`):**
   - `fold0_dz_radii_by_pos` uses strictly Fold 0's `radii_by_pos` (`8W + 8C`), `n_clean_subset = 8` ($r_{\text{hull}}^{(\text{f0})}/\sqrt{8}$), and `bg_subset_indices = [0,2,4,6]` ($\sqrt{V_{\text{bg}}^{(\text{f0})}/4}$ over documents `{0,2,4,6}` only); `fold1_dz_radii_by_pos` uses strictly Fold 1's `radii_by_pos` (`7W + 7C`), `n_clean_subset = 7` ($r_{\text{hull}}^{(\text{f1})}/\sqrt{7}$), and `bg_subset_indices = [1,3,5,7]` ($\sqrt{V_{\text{bg}}^{(\text{f1})}/4}$ over documents `{1,3,5,7}` only).
2. **Exact `1:1` Subset Weight Cancellation Across LHS Curvature, RHS Moreau Gradient, `base_cv`, and Held-Out `cv_tot(lam)` (`InfluenceOrganization.lean` `m10a`):**
   - $\frac{15}{n_{c,f}} \cdot \frac{n_{c,f}}{15} = 1$ ($n_{c,f} \in \{8, 7\}$) and $\frac{8}{4} \cdot \frac{4}{8} = 1$ cancel identically across every training normal equation and every held-out validation fold score.

---

### (D) Resume Safety (`--resume`) & Pass-1 Float32 Precision Margin (`345x–11,010x`) — **PASS**
1. **`stock_baseline_dir` & `stock_bg_dir` Immutability:** `stock_baseline_dir` is read-only (`0444`) and SHA-256 verified against `clean-60-v2-half0-baseline-sha256.json`; `stock_bg_dir` (`run / 'baseline-bg'`) is captured once from `ORIGINAL_MODEL` (rebuilding strictly from `ORIGINAL_MODEL` if `index.json` is absent on `--resume`, never from drifted `working_model`), while per-pass evaluations use temporary `pass_dir / 'eval-bg'`.
2. **Pass-1 (`W == W_0`) Precision Margin:** Live empirical audit across all `828` dead-zone radii (`69` blocks $\times$ `3` tables $\times$ `4` channels) shows `min r_dz_turn = 2.962e-03` (`11,010.5x` above max float32/float64 discrepancy `2.690e-07`) and `min r_dz_gain = 3.421e-04` (`345.4x` above max discrepancy `9.909e-07`), yielding exact `0.0` primal dead-zone residual and `0.0` Moreau gradient at unmodified $W_0$.

---

### (E) Peer Review (`researcher-challenger`) Static Findings & Resolution — **RESOLVED**
1. **Standalone Simulator Script Row-Interleaving (`track1b_fast_dissection_and_sim.py`):** Fixed in `track1b_fast_dissection_and_sim.py` (`lines 592–715`, row-interleaved `[turn_i (D), gain_i (1)]`, fold-isolated trace ratios, and fold-isolated dead-zone radii) and re-verified (`track1b_design_probe_results.json` SHA `0e08bf008779b16f…`: `sim_stock_deadzone_69core` closes `+88.81%` unseen tube with `100.0%` downhill repair vs `+75.14% / 97.9%` zero-radius point anchor, while cutting unseen clean drift `-31.4%` from `0.7540 -> 0.5170` and lifting selectivity `1.25x -> 1.32x`). Confirmed **absent** from production `layerwise_harmony_path.py`.
2. **Honest Parameter Provenance for `r_hull / sqrt(N_c)` and `sqrt(V_bg / N_bg)`:** Removed any claim of `round-2-method.json`'s historical whole-answer `approved_mean_row_split` sampling-confidence SE from `layerwise_harmony_path.py`, `ROUND-2.md`, `records/development/2026-12-12-track1b-design/README.md`, and `declaration.json`, stating their exact data provenance (`clean-60-v2-half0-baseline-sha256.json` cohort-scaled per-step LOO hull residual thickness and `background-anchor-8.json` between-document Stock mean scale, `0` borrowed constants, experimental per-step dead-zone radii).

---

## 3. Blocking Defects & Concrete Non-Blocking Findings

### Blocking Defects
**None (`0` blocking defects found).**

### Concrete Non-Blocking Findings (Recorded Honestly)
1. **Pre-launch registration & Git index staging checklist:** `ROUND-2.md` entry is already registered prior to creating `runs/layerwise-harmony-clean60-v4-69core-stock-deadzone/`; when committing, stage `spec/lean/EquivariantRelayAndExecution.lean`, `spec/lean/InfluenceOrganization.lean`, and `records/development/2026-12-12-track1b-design/README.md` alongside `declaration.json`.
2. **Carried-forward shared Half-0 channel ratio `S_T / S_L` in `swt_c, swl_c`:** Common scalar cancels identically out of $\beta J^\top J$, $\beta J^\top r^{\text{dz}}$, and $\beta \|r^{\text{dz}}\|_2^2$; only the `~1–5%`-stable 1536D-turn vs 1D-gain variance ratio across Half-0 clean answers is shared across folds (`0` wrong-answer or Half-1 data touched).
3. **Diagnostic counter `dz_restoring_blocks` 6-decimal rounding:** Solver engages exact Moreau gradient whenever unrounded `loss_{c,bg}_dz_raw > 0.0`, while `dz_restoring_blocks` counts blocks with `round(loss0_{clean,bg}, 6) > 0.0` for `build.jsonl` resume consistency.
4. **Carried-forward `result.json` legacy v1 boolean key (`p1_closed_gt_60pct`):** Centroid-referenced stop distance preserves port `8793` comparability while the solver targets the convex-hull dead-zone manifold tube (`P1–P3` in `declaration.json` govern Track I-B).

---

## 4. Final Verdict

**VERDICT: YES**

Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`, `layerwise-harmony/4`) is kernel-verified in Lean 4 (`ComputationalTraining.lean` `48` theorems `a–j5`, `InfluenceOrganization.lean` `16` theorems `m1–m11`, `EquivariantRelayAndExecution.lean` `20` theorems `r1a–r9d`, `0 sorry`, axioms clean), passes all `29/29` unit/Lean/purity tests (`14/14` + `7/7` + `8/8`), passes `purity_guard.py --strict` (`0 violations, 0 exceptions`) and `verify_round2.py` (`no drift`), and is cleared for `declaration.json` sealing and native launch on `GPU 0`.
