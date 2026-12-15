# the independent reviewer Whole-Build Launch Review — `layerwise-harmony-clean60-v2` (`layerwise-harmony/2`)

**Date:** December 1, 2026 (CT)  
**Reviewer:** The independent reviewer whole-build review subagent  
**Scope:** Pre-launch audit of `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/declaration.json` against `STATE.md` (Canonical Active Method & Anti-Drift Lock, Four Research Constants, Lean-First Workflow), `AGENTS.md`, `journal/2026-11-26-approximation-not-correction.md`, `studies/04-round-2-overlap/round-2-method.json`, and the four early papers as historical provenance only.  
**Base commit:** `b78d8143b4c218ef97b2bf2fe96b691ddbe6ec78` (plus uncommitted `layerwise-harmony/2` working-tree files bound by exact SHA-256 below).

---

## 1. Reviewed Source Versions (Verified Live on Disk)

| File | Verified SHA-256 | Matches `declaration.json` |
|---|---|---|
| `spec/lean/ComputationalTraining.lean` | `a2c5a12fdad5892d46e46058098f5fb851935387a6b3d0a7ac9d73b234ae939c` (stripped-code hash `7d220434…e8f7`) | Yes |
| `code/signal-trace/pipeline/research_guard/lean_spec.py` | `e174ced851146a954d925471e177f49165a7261571e935a54d5df505b148e4d9` | Yes |
| `code/signal-trace/pipeline/research_guard/purity_guard.py` | `f012be46d79b10a2dc2873aa702916e35d36397b01cd4f2283990feb619be754` | Yes |
| `code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py` | `a6e60a7c7df4415b38de356f0ebc0dee2815f472c3df327da0871f2f3cbe28c6` | Yes |
| `code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py` | `3e36eeb44be58b3ef5af009fde0f17d37931797bfe78def3b90425e1fd2a3a52` | Yes |
| `code/signal-trace/pipeline/weight_edit/layerwise_harmony_experiment.py` | `6a636d1295add31436de14b7136078855da5ac03a87052854f7dbd576d48156e` | Yes |
| All 84 declared SHA-256 entries (`implementation` 47 + `program` 1 + `observability.sources` 36) | 84/84 bit-exact, 0 missing inputs, `model_sha256` exact match (`6a737131…575c`), registered in `ROUND-2.md:447` | Yes (`whole_build_review.sha256` pending this file) |

Also directly inspected: `test_layerwise_harmony.py`, `test_lean_spec.py`, `records/development/2026-11-30-lean-harmony-simulator/simulate_manifold_tube.py`, `records/development/2026-12-01-layerwise-harmony-v1-eval/README.md`, `io_influence_path.py` (`localize_cohort_steps`, `_matched_trace_resolution`, `evaluate_localized_half0_objective_matrix`), and `io_influence_experiment.py` (`_evaluate_localized_half0_dirs`).

---

## 2. Live Verification Results (Read-Only)

- **Unit & Lean spec suites:** `unittest pipeline.weight_edit.test_layerwise_harmony pipeline.research_guard.test_lean_spec -v` -> **`16/16` OK** (`17.95s`; all 9 harmony tests including Lean `(j1)`–`(j5)` and CPU+CUDA 0-ULP GPU preview parity + all 7 `lean_spec` kernel/negative tests). `test_purity_guard` -> **`8/8` OK** (`0.87s`).
- **Lean 4 kernel audit:** `48/48` named theorems across Sections `(a)`–`(j)` (including `(j1)`–`(j5)` at lines 1989–2472) compile with `0 sorry`, `0` forbidden keywords, `#print axioms` restricted strictly to `{propext, Classical.choice, Quot.sound}`, and frozen stripped-code SHA-256 match.
- **Token-Purity & Anti-Drift Guard:** `purity_guard.py --strict` -> **`CLEAN — 0 violations, 0 exceptions`** (scans `layerwise_harmony_*.py`, `gemma4_trace_graph.py`, `io_influence_*.py`, and all transitive `pipeline.*` imports).
- **Round-2 Verifier:** `verify_round2.py` -> **`round-2 verifier: no drift`**.
- **Read-only live Clean-60-v2 Stock Half-0 probe (`0f, 1a, 14a, 20f, 34f`):** Confirmed `18,354` diverging `(block, step)` units (`69 * 266`), `protection_rows = 0`, `r_hull_gain` floored at `sqrt(S_L)`, and the core `manifold_tube` separation (`0f` only `22.6%` active outside tube, `1a` `39.9%` active, vs `14a` `90.6%` and `20f` `89.8%` active).

---

## 3. Audit Against Launch Checklist

### A. Four Research Constants & Marcos's Dec 1 Zero-Protection Constraint — **PASS**
1. **`r_c(base) == 0` identically (structurally zero clean gradient):** In `solve_single_block_harmony` (`layerwise_harmony_path.py:659, 801`), `_vjp_w(..., vec_chunks=None)` differentiates strictly `eval_residuals` (wrong-only diverging steps). `_vjp_c_microbatched` is invoked ONLY on Rademacher trace probes (`J_c^T v`, line 707) and PCG tangent products (`J_c^T J_c p`, line 759). Clean gradient is structurally identically `0.0` (zero even below floating-point rounding), and `base_cv = base_cv_w` sets base clean loss to exact `0.0`.
2. **Zero intact-wrong pinning (`protection_rows == 0`):** `build_layerwise_wrong_only_targets` (`lines 325, 451`) selects strictly `gamma > 0` diverging steps; none of the `7,336` intact wrong steps enter any residual, target, or Fisher metric.
3. **Zero separate protection veto gate:** `evaluate_layerwise_stop_signal` (`layerwise_harmony_experiment.py:143–229`) logs `protected_traces_preserved` read-only and never blocks `best.gguf` promotion (`dist_now < best_dist`, line 696) or `wrong_trace_approximated_correct_trace` stopping (tested explicitly in `test_stop_signal_enforces_0a_control_and_no_protection_veto`).
4. **All 523 disjoint block weights unfrozen; Control C1 (`0a == 0.0`) hard-enforced:** `block_participating_tensors` partitions all 69 editable blocks (`0f..34f`) into `523` disjoint tensors (`35*5 + 14*12 + 20*9`), returns `()` for `0a`, and leaves `token_embd`, `per_layer_*`, `blk.0.attn_*`, and `blk.34.{inp_gate,proj,post_norm}` untouched. `evaluate_layerwise_stop_signal` raises `ValueError` on any token-SHA mismatch or `max(c0_turn, c0_gain) > 1e-5`.
5. **Zero pass caps (`max_passes`), zero token/vocab/verdict/DTW leaks:** Open-ended `while True` loop stopping strictly on `wrong_trace_approximated_correct_trace`, exact fixed point, or 2 consecutive non-improving passes. Verified by `purity_guard.py --strict`.

### B. Mathematical & Numerical Soundness (Incl. Inkling 2 Small's 5 Points) — **PASS**
1. **Convex-hull + resolution-ball projection (`Lean j1–j3`):** `project_simplex_batch` implements exact Duchi projection (`f(j) = j u_j - (sum_{i<=j} u_i - 1)` is monotonically non-increasing, so `cond.sum()` equals the exact largest support index). `project_convex_hull_batch` uses exact `eigvalsh` (`L * 1.01`) and O'Donoghue–Candès adaptive restart. `compute_manifold_tube_targets` implements exact dead-zone boundary projection in float64 with `r_hull_gain = max(r_hull_loo_l, sqrt(spread_l))`.
2. **Derived trace-ratio `beta_eff` (`Lean h4, j5`):** Computed per block from shared `K = 8` seeded Rademacher probes (`tr_w_total / tr_c_total`), guarded against `tr_c_total <= 1e-24` and non-finite probe values (`ValueError`), combined into `avg_curv[n] = (tr_w_by_t[n] + beta_eff * tr_c_by_t[n]) / numel` before Lean `(i4)` BF16 curvature flooring `h_floor = (2^-7)^2 * median_pos(h)`.
3. **Scale-matched 2-fold CV & nonlinear BF16 line search:** Fold training scales both `lam` and `beta_scale` by `tr_frac = len(tr_sub) / len(all_idx)` (`line 811`), matching the full normal equations; validation accumulates `cv_w + va_frac * beta_eff * _loss_c_only(cand)` (`line 815`) so fold sums match `1:beta_eff` exactly and log `best_cv_wrong` vs `best_cv_clean` separately. Line search guards `lc_w + lc_c < loss0` with exact quadratic-model denominator `loss0 - (||r_w + s q_w||^2 + beta_eff * s^2 * ||q_c||^2)`.
4. **Causal propagation across all 35 layers & `active_token_ids`:** Both wrong (`x_cur`, `base_kv_cache`, `live_kv_cache`) and clean (`x_cur_c`, `base_kv_cache_c`, `live_kv_cache_c`) streams propagate causally block-by-block; shared-KV producers `13a`/`14a` update `live_kv_cache`/`live_kv_cache_c` even when a block is skipped (`skip_inside_tube` or `no_cv_improvement`), preventing stale KV or `KeyError` on `15a..34a`. `active_token_ids` unions all `fit_members` (wrong + right) when `clean_fisher_enabled=True` (`layerwise_harmony_experiment.py:365`), matching `tokens_by_m` and `clean_tokens` 1:1. Fresh Pass-`p` capture cleanly refreshes both `cur-wrong-merges` and `cur-clean-merges`.
5. **Fast GPU BF16 preview & F64 conservation (`Lean h3`):** `preview_tensors_fast` matches exact CPU `preview_tensors` to 0 ULP on both CPU and CUDA (`test_gpu_preview_fast_matches_cpu_preview_0ulp`), using identical left-to-right float64 `(stored + remainder) + alpha * direction`; exact CPU `_bf16_round_u2_numpy` (including subnormal flush `< 2^-126`) + Lean `(h3)` F64 conservation audit remain mandatory on every disk write (`apply_and_install`). VRAM on 16 GB RTX 5080 stays safe (`resident_on_device = False` for `< 24 GiB`, microbatched clean VJP/JVP with `clean_microbatch = 5`, graphs freed per microbatch).

---

## 4. Concrete Non-Blocking Findings (Record Honestly; Do Not Block Launch)

None of the five findings below breaks correctness, purity, controls, or numerical stability, so none blocks launching `layerwise-harmony-clean60-v2`; all five should be kept in view when interpreting results or building `v3`:

1. **Uncentered Gram matrix slows FISTA convergence on clustered early-layer donors (`layerwise_harmony_path.py:105–110`):** Because `sum_k a_k = 1`, `||D^T a - x||^2` is identical under centering `D' = D - mean(D), x' = x - mean(D)`, yet `project_convex_hull_batch` forms uncentered `G = D @ D^T`. On real Clean-60-v2 Stock Half 0, `hull_iters=80` has `3.5%–5.6%` relative distance error at `0f`/`1a` (`max_p_err = 0.0117–0.0378`, vs `0.04%–0.57%` at `14a`/`20f`/`34f`). Centering `D - mu` cuts `max_p_err` `3×–13×` (`0.0378 -> 0.0028` at `1a`) at zero extra cost. Non-blocking because LOO `r_hull_turn` and wrong projection use the exact same `iters=80` operator and core capability blocks `14a`/`20f`/`34f` are `< 0.57%` error.
2. **Reparameterization-invariance scope of `beta_eff` (`declaration.json:120` vs `layerwise_harmony_path.py:717`):** Lean Theorem `(j5)` proves exact diagonal reparameterization invariance for a *fixed* scalar `beta`. The Euclidean Frobenius trace ratio `beta_eff = sum_t ||J_{w,t}||_F^2 / sum_t ||J_{c,t}||_F^2` is strictly invariant under *uniform* block rescaling (`c_t = c`), not arbitrary per-tensor rescaling `c_t` (where `layer_output_scale ~ 0.02` vs `norm ~ 128` vs 2D matrices carry different coordinate scales). Monitor per-block `beta_eff` during Pass 1 (`P2` already tests whether `beta_eff` stays smoothly `O(1)`).
3. **Inside-tube diverging steps act as a zero-gradient local proximal anchor rather than pure zero-curvature dead-zone (`layerwise_harmony_path.py:1198–1202, 1548–1550`):** When a block has *partial* tube activity (e.g., `0f` with `22.6%` outside tube and `77.4%` inside), inside-tube diverging steps have `t_tube = cur_turn` (exact `r_w(base) = 0`, zero gradient) but remain included in `J_w^T J_w`, `tr_w_total`, and `_loss_w_only(cand)` (whereas `simulate_manifold_tube.py:545` masked fully-inside steps out of `mask_b`). This touches zero intact wrong steps (`protection_rows == 0`) and stabilizes already-resolved diverging steps and `tr_w_total`, while slightly differing from an exact zero-curvature dead-zone inside `B(conv(C), r)`.
4. **Centroid-referenced stop signal vs convex-hull training target (`layerwise_harmony_experiment.py:665–691`):** Training pulls wrong steps into `B(conv(C), r_hull)` (preserving per-problem operand coordinates), while canonical `evaluate_layerwise_stop_signal` (`_evaluate_localized_half0_dirs`) measures `distance_to_correct_answer_trace` and `inside_correct_trace_resolution` against the donor centroid `T*_mean` (for cross-run comparability and port `8793`). Wrong traces that successfully land near vertices of `conv(C)` may stop naturally on `wrong_trace_stopped_getting_closer_to_correct_trace` (2 non-improving passes) or fixed point without hitting `66/66` centroid resolution; read both `dist_to_correct` and `tube_active_any_frac` together.
5. **Minor v1 carryover in `result.json` summary flags and resume history (`layerwise_harmony_experiment.py:411–430, 829–830`):** `prediction_vs_result` still emits v1's boolean keys `p1_closed_gt_60pct` and `p2_peak_tensor_dw_lt_10pct` rather than v2's `right_diag < 0.08` / `max dW/W < 5%` thresholds, and resume replay omits `med_beta_eff` and `intact_rms` from reconstructed `step_history` rows. All raw per-pass metrics are still recorded in full in `steps`, `step-harmony.json`, `half0-jloc.json`, and MLflow. Also note CV scores clean drift on all 15 Half-0 clean answers (~7,500 steps) rather than held-out clean folds, which is appropriate for a 1-DOF ridge grid.

---

## 5. Verdict

**VERDICT: YES**

All 48 Lean 4 theorems (`a`–`j5`) are kernel-audited with `0 sorry`, all 24 unit/spec/purity tests pass, `purity_guard.py --strict` and `verify_round2.py` are clean, all 84 SHA-256 declaration bindings match disk byte-for-byte, and Marcos's Four Research Constants + Dec 1 zero-protection / zero-intact-pinning / 523-unfrozen / `0a == 0.0` invariants hold structurally in code. Ready to bind this review's SHA-256 into `declaration.json` and launch `layerwise-harmony-clean60-v2` on local RTX 5080 (GPU 0).
