# the independent reviewer Independent 4-Paper Whole-Build Review: `io-influence-path/7` (Multi-Pass Damped Localized Identical-Token Path Edit + Ordinary Background Staying Anchor on `Clean-60-v2`)

- **Date:** November 28, 2026 (Round 1: 4:02 PM CT $\rightarrow$ `NO` pending `B1–B7`; Round 2 Delta Verification: 4:15 PM CT $\rightarrow$ **`YES`**)
- **Reviewer:** The independent reviewer Subagent (`b326abc9-8d75-4f99-96aa-99b2af10396a`, mandated by `AGENTS.md` — *"the independent reviewer reviews the whole build"*). I have zero stake in this build or run; my loyalty is strictly to mathematical truth, Marcos's research goal, the four foundational papers, and the round-two method invariants.
- **Execution Constraints Respected:** Zero GPU usage (`CUDA_VISIBLE_DEVICES=""` for all Python/PyTorch checks while Stock trace capture ran on GPU 0); `studies/04-round-2-overlap/inputs/acquisition/reserved-40b` and `reserved-40-original` were never opened, stat'd, or touched; zero source files modified.
- **Primary Documents Read Directly (Including Equations):**
  1. `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` (`a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080`, Edits A–D, p. 5)
  2. `reports/how-the-trace-derived-edit-works.pdf` (`10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410`)
  3. `reports/how-the-path-edit-works.pdf` (`fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2`, Eqs. 1–8 & §§5.1–5.6)
  4. `reports/Iterative_Learning_from_Computational_Traces.docx` (`71cc3dfcfbf386898f706c571ad5539ef2f20629e510abc5710b003d2eb07149`, unpacked and read directly including equation images `word/media/image1.png`, `image2.png`, `image3.png`: $L_t(\theta)=L_{\text{repair}}+\beta L_{\text{keep}}+\gamma L_{\text{behavior}}+\eta\|\theta-\theta_t\|_2^2$, hinge-squared $L_{\text{repair}}$, and cost condition $C_{\text{setup}}+nC_{\text{guided}}<nC_{\text{baseline}}$)
  5. `STATE.md`, `studies/04-round-2-overlap/ROUND-2.md`, `studies/04-round-2-overlap/round-2-method.json`, `journal/2026-11-07-{clarifications,multitrace-purpose,round-two-restart}.md`, `journal/2026-11-26-approximation-not-correction.md`, `tools/box-image/TRACING.md`, `tools/box-image/bin/{wp_trace_export.py,wp_training.py}`, `code/signal-trace/pipeline/observability/recorder.py`, `code/signal-trace/pipeline/weight_edit/ladder.py`, `records/retrospectives/2026-11-28-review-io-influence-path-localized-review.md`, `records/development/2026-11-28-localized-ordinary-spillover/{README.md,spillover.json}`, `studies/04-round-2-overlap/runs/d2-path/ordinary/cases.json`, `studies/04-round-2-overlap/runs/io-influence-path-localized/{declaration.json,edit.json,identical-tokens-evaluation.json,result.json}`, `studies/04-round-2-overlap/runs/io-influence-path-iter1/declaration.json`, and `records/development/2026-11-28-clean-stock-cohort/{README.md,clean-60-v2-cohort.json,clean-60-v2-observe-tokens.json,clean-60-v2-emergent-diagnostic.json,background-anchor-8.json,harvest_clean_cohort.py,harvest_style_matched_w.py}`.
- **FINAL VERDICT (Round 2): `YES` — Cleared for GPU-0 Execution of `io-influence-path-clean60-multipass`.**
  All seven Round-1 blockers (`B1–B7`) and minor notes (`M1–M5`) have been verified resolved cleanly against all four foundational papers, `AGENTS.md`, `STATE.md`, `round-2-method.json`, and `tools/box-image/TRACING.md` (`verify_round2.py` `no drift`, `check_native_run` PASS, `wp_training.declared_script` PASS, **`46 / 46` GPU-0 unit tests PASS in `13.049 s`**, exact same-unit `step_scale = 0.402480270575` and `max_passes = 6` recomputed independently from `io-influence-path-localized/edit.json`, and all `12/12` `implementation`, `3/3` `measurement`, `2/2` `observability.sources`, `program`, and frozen read-only `inputs/clean-60-v2/*` SHA-256 bindings verified byte-for-byte). Update `whole_build_review` (`accepted: true`, `status: "accepted"`, and final review file `sha256`) in `studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json` without changing any bound source or input file, re-run `verify_round2.py`, and launch on GPU 0 using the direct 3-argument absolute-path command (`python3 code/signal-trace/pipeline/weight_edit/io_influence_experiment.py studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass`, passing `WP_IO_LIVE_MIRROR` via environment variable).
  *(Round-1 Verdict preserved below: `NO` — blocked on `B1–B7`.)*

---

## 1. Exact Reviewed Source Versions & Git Context

- **Git HEAD:** `2de62245132e663b6d436443a785d9d0bad58a99` (`2de622451 Record ordinary-prompt spillover audit for io-influence-path-localized (30 non-descent prompts)`) with uncommitted working-tree modifications in `code/signal-trace/pipeline/weight_edit/{io_influence_path.py,io_influence_experiment.py,test_io_influence_path.py}`, `records/KNOWN.md`, `studies/04-round-2-overlap/ROUND-2.md`, and untracked `records/development/2026-11-28-clean-stock-cohort/`.

| File | SHA-256 (Working Tree Reviewed) | Status |
|---|---|---|
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `16a274bdfc150eb69f6f83be9425a9013762381b7b2e3c1a50b318fe4ca19285` | Modified (uncommitted; core math verified exact, minor cleanup `M1`) |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `1036f5e51320f48cc6173b9eab00e2bf1ad475868e9f3d6dff7f999421ec3da2` | Modified (uncommitted; contains Blockers `B1`, `B2`, `B5`, `B6`, `B7`) |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `25082dfd7de4a3e0f56da293fd15e668e66fdc3c5906796f2944dd078309f942` | Modified (uncommitted; contains Blocker `B4`) |
| `records/development/2026-11-28-clean-stock-cohort/clean-60-v2-cohort.json` | `d8373509e138c2cf6cdf1b0011c8c9d68acd1a462f64fff8572c6f0e885a142e` | Untracked (verified clean & balanced) |
| `records/development/2026-11-28-clean-stock-cohort/clean-60-v2-observe-tokens.json` | `37120cb82bde0d8e8a1544a576c9bbc5287b30d93852ee039e6002f0f407a1ff` | Untracked (verified `load_cohort` parsing) |
| `records/development/2026-11-28-clean-stock-cohort/clean-60-v2-emergent-diagnostic.json` | `5394a83bc617c823b0a06fe45d04501a57e69757e0ca0b8f1508f28d113aa8fa` | Untracked (`gap_share_beyond_words`: `84.3%` H0 / `79.4%` H1) |
| `records/development/2026-11-28-clean-stock-cohort/background-anchor-8.json` | `a194f1338950de80c43b4e0d2ad0f3ee29fae6bb07bae2a0411406d3f1b5ebeb` | Untracked (8 disjoint `background-calibration` prompts) |

---

## 2. Independent Verification Executed (CPU-Only, Read-Only)

1. **Round-2 verifier:** `python3 code/signal-trace/pipeline/research_guard/verify_round2.py` $\rightarrow$ `round-2 verifier: no drift` (exit `0`).
2. **Unit test suite (`CUDA_VISIBLE_DEVICES=""`):** `PYTHONPATH=code/signal-trace CUDA_VISIBLE_DEVICES="" uv run -q --with torch --with numpy --with mlflow-skinny==3.18.0 python3 -m unittest -v pipeline.weight_edit.test_io_influence_path` $\rightarrow$ `43/45` PASS, **`1` FAIL** (`test_localized_background_staying_anchor_gradient_curvature_and_control_0a`, see `B4`), `1` expected CPU-only ERROR (`test_multipass_refine_1000x_deterministic_and_gguf_readback`, which calls `ladder.matrix_in(...).to(DEVICE)` where `DEVICE = cuda:0`).
3. **Exact `load_cohort` + `matrices` execution on `Clean-60-v2`:** Confirmed `TypeError: 'int' object is not iterable` (`B1`) and `hasattr(exp, 'math') == False` (`B2`).
4. **Real-data unit-mismatch audit across all 69 edited matrices of `io-influence-path-localized`:** Loaded all 138 `.f32` turn files from `studies/04-round-2-overlap/runs/io-influence-path-iter1/baseline` and `studies/04-round-2-overlap/runs/io-influence-path-localized/identical-tokens/edited/half0`, proving `eta = 1/3.224974` is literally `median(||T^0||_rms)` (`B3`).
5. **Exact float64 PyTorch autograd & JVP parity check (5 seeds):** Verified `make_problem(..., objective_mode='localized', cur_turn_all=..., cur_gain_all=..., bg_*=...)` with drifted Pass-2 `h` against exact float64 `torch.autograd.grad` (`max_rel_grad_err = 4.26e-07`) and exact float64 `torch.autograd.functional.jvp` (`max_rel_GN_curv_err = 2.45e-08`), plus exact parity between `evaluate_localized_half0_objective_matrix` and `make_problem(..., step_scale=1.0)` `eval_detailed` (`TOTAL diff = 5.36e-06` on `4460.03`).

---

## 3. Blockers (Must Fix Before Launch)

### `B1` — Guaranteed Crash in `load_cohort` for Any Custom Cohort (`TypeError: 'int' object is not iterable`)
- **Location:** `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:98`
- **Defect:** When `rule.cohort_source` is set, `load_cohort(declaration)` returns:
  ```python
  return members, dict(layers=35, cohort_source=str(cohort_rel))
  ```
  Every caller (`build_iterative_localized_passes:1659`, `compare_identical_token_dirs:2552`, `evaluate_identical_tokens:2871`) immediately executes `order = list(matrices(index['layers']))`. In `pipeline/overlap/sent_overlap.py:32`, `matrices(layers)` iterates `for n, layer in enumerate(layers)`, expecting an iterable (`list(range(35))`, matching `input-overlap/inputs/index.json`).
- **Confirmed Reproduction:** Calling `exp.load_cohort(decl_v2)` with `clean-60-v2-cohort.json` + `clean-60-v2-observe-tokens.json` followed by `matrices(idx['layers'])` immediately raises `TypeError: 'int' object is not iterable`.
- **Required Fix:** Return `dict(layers=list(range(35)), cohort_source=str(cohort_rel))` and add a unit test covering `load_cohort(declaration)` with a custom `cohort_source` + `matrices(index['layers'])`.

### `B2` — Guaranteed Crash in `build_iterative_localized_passes` (`NameError: name 'math' is not defined`)
- **Location:** `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:1828` (invoked at `:1850` on Pass 0 immediately after Stock baseline & localization)
- **Defect:** `io_influence_experiment.py` never imports `math` (`hasattr(exp, 'math') == False`). Inside `publish_live`, line 1828 evaluates `math.isfinite(best_j_loc)`, causing an immediate `NameError` before Pass 1 starts. (Contrast `build_iterative_passes:1190`, which used `np.isfinite`.)
- **Required Fix:** Import `math` at module top level (or use `np.isfinite`), add explicit `if not math.isfinite(jl['j_total']): raise ValueError(...)` guards around pass evaluation, and add a unit test covering `publish_live` / `build_iterative_localized_passes` pass-loop bookkeeping.

### `B3` — Proposed Damping Rate `step_scale = eta = 1.0 / 3.224974 = 0.310080` Is a Dimensional Unit Mismatch (`median(||T^0||_rms)`), NOT Nonlinear Amplification $A_{\text{nl}}$
- **Location:** Proposed `step_scale` and downstream `max_passes` derivations.
- **Exact Proof on `io-influence-path-localized` (All 69 Edited Matrices `1..69`):**
  - `edit.json`'s `post_corr_drift_rms` (`io_influence_path.py:1681-1685`) is **raw unnormalized** turn RMS:
    $$\text{post\_corr\_drift\_rms}_k = \sqrt{\frac{1}{|C|}\sum_{r \in C} \|T_{k,r}^{\text{edit}} - T_{k,r}^{\text{stock}}\|^2}.$$
  - `identical-tokens-evaluation.json`'s `half0.right.step_rms_move_over_turn` (`io_influence_experiment.py:2712`) is **turn-RMS-normalized**:
    $$\text{step\_rms\_move\_over\_turn}_k = \sqrt{\frac{\frac{1}{|C|}\sum_{r \in C} \|T_{k,r}^{\text{edit}} - T_{k,r}^{\text{stock}}\|^2}{\frac{1}{|C|}\sum_{r \in C} \|T_{k,r}^{\text{stock}}\|^2}}.$$
  - On identical tokens, layer $k$'s forward computation depends strictly causally on layers $0 \dots k$; writing downstream matrices $k+1 \dots 69$ cannot alter layer $k$'s identical-token output! Measured directly across all 69 matrices `1..69` from `io-influence-path-iter1/baseline` vs `io-influence-path-localized/identical-tokens/edited/half0`:
    - `median(raw_eval_right_rms / edit.post_corr_drift_rms)` = **`0.999988`** (`min = 0.998292`, `max = 1.001041`) — exact **`1.0000`**!
    - `median(raw_eval_prompt_rms / edit.post_prompt_drift_rms)` = **`0.999944`** (`min = 0.995163`, `max = 1.005276`) — exact **`1.0000`**!
    - `median(1 / stock_right_turn_rms)` = **`3.224098`** (because Stock's median turn norm `||T^0||_rms` is `0.310164`), matching `median(ev_right_over_turn / edit.post_corr_drift_rms) = 3.224974` (`prompt`: `1 / stock_prompt_turn_rms = 3.254012` vs `3.256336`).
    - Multiplying back by `stock_turn_rms`: `median((ev_right_over_turn * stock_turn_rms) / edit.post_corr_drift_rms) = 0.999988`!
  - Thus `1.0 / 3.224974 = 0.310080` literally computes **`median(||T^0||_rms)`** (which depends on turn-norm units and would change by $2\times$ if turns were rescaled, even with zero amplification), NOT nonlinear amplification $A_{\text{nl}}$!
- **What IS Dimensionally Valid (Same-Unit Amplification Options on Half 0):**
  1. **True causal sequential wave compounding (same units, identical tokens, Half 0 only):** Compare `io-influence-path-localized`'s full 69-matrix sequential Half-0 `post_corr_drift_rms` against isolated single-matrix Half-0 `post_corr_drift_rms` across matrices `1..69` (for reference, on unseen Half 1 from the independent reviewer's v6 review, same-unit sequential/single-matrix compounding was `0f: 0.978x`, `5a: 1.305x`, `20f: 3.580x`, `17f: 4.532x`, `14a: 7.264x`), OR use `io-influence-path-localized`'s same-unit incoming-to-post ratio (`median(pre_corr_drift_rms / post_corr_drift_rms) = 1.3928`, `prompt = 2.4846`), OR
  2. **True free-generation autoregressive amplification (same raw turn-RMS units, Half 0 only):** Reuse `io-influence-path-pass2`'s recorded same-unit free-generation amplification `A_nl = 3.3661971830985915` ($\eta = 0.297071129707113$, `io-influence-path-iter1/declaration.json:25-30`, noting the per-answer-mean vs per-step caveat transparently), OR measure `io-influence-path-localized`'s actual free-generation Half-0 drift against its same-unit identical-token Half-0 drift.
- **Required Fix:** Replace the unit-mismatched `1 / 3.224974` derivation with a dimensionally consistent, same-unit Half-0 derivation in `declaration.json` (and recompute `max_passes` cleanly from that valid $\eta$, recorded `held_turn_closed_frac`, and Half-0 `sqrt(C_T/G_T)` — note `AGENTS.md` *Numbers*).

### `B4` — Failing & Non-Deterministic Unit Test (`test_localized_background_staying_anchor_gradient_curvature_and_control_0a`)
- **Location:** `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py:2084-2136`
- **Observed Failure:** Fails deterministically/intermittently on CPU with `AssertionError: 0.002810311595465398 not less than 0.002` at line `2132`.
- **Root-Cause Diagnosis (Verified via Float64 Autograd):**
  - The solver implementation (`downhill_direction`, `directional_curvature`, `eval_fast`, `eval_detailed` with `bg_rows` and drifted Pass-2 `h`) has **ZERO mathematical error**: against exact float64 PyTorch autograd and JVP across 5 seeds, `max_rel_grad_err = 4.26e-07` and `max_rel_GN_curv_err = 2.45e-08`.
  - The test fails because (a) lines 2094–2096 and 2122–2125 call `torch.randn` without `torch.manual_seed`, and (b) line 2127–2130 computes central finite differences on **float32** `eval_fast` (where $f \sim 4000$) at `eps = 1e-4`, causing float32 catastrophic cancellation (relative FD error up to `0.147` across seeds!). Furthermore, line 2136 only checks `curv > 0.0` rather than verifying Gauss-Newton curvature value parity.
- **Required Fix:** Add `torch.manual_seed(...)`, verify `downhill_direction` against exact float64 PyTorch autograd (to `< 1e-5`) and `directional_curvature` against exact float64 Gauss-Newton JVP (to `< 1e-5`), and verify all tests pass cleanly.

### `B5` — `TRACING.md` Observability Contract Violations in `build_iterative_localized_passes`
- **Locations:**
  1. `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:1868-1871`: sets `model_sha256=cur_model_sha` in `recorder.context(...)` around `pass.matrix` and its child `acquisition.passed` (which executes on mutated `pass_partial`!). On Pass 1, `cur_model_sha` is `declaration['model_sha256']` (the original model hash), and for matrices `1..69` of every pass, `pass_partial` does NOT have hash `cur_model_sha`. This directly violates `tools/box-image/TRACING.md:34-37` (*"`model_sha256` is present only when the current model is known from the actual observation or operation result. It is never copied from the original-model hash as an assumed current model"*) and breaks consistency with `build_pass:511` and `build_iterative_passes:1246`.
  2. `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:2059-2068`: calls `acquire_same_mode_baseline` on the newly sealed `pass_model` (whose actual SHA-256 `pass_model_sha` was just computed at line 2035) **without** `recorder.context(pass_idx=pass_idx, model_sha256=pass_model_sha, reference_sha256=baseline_sha)`, omitting `wp_model_sha256` and `pass_idx` from the actual post-pass evaluation spans (contrast `build_iterative_passes:1454`).
- **Required Fix:** Remove `model_sha256=cur_model_sha` from line 1870, and wrap lines 2059–2068 in `with recorder.context(pass_idx=pass_idx, model_sha256=pass_model_sha, reference_sha256=baseline_sha):`.

### `B6` — Undeclared Hardcoded Patience Cap `no_improve_streak >= 2` in `stay_ceiling_j_loc`
- **Location:** `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py:2136`
- **Defect:** `if stopping_mode == 'monotone_j_loc' or no_improve_streak >= 2:` embeds an arbitrary, undeclared threshold (`2` consecutive non-improving passes) directly in code, violating `AGENTS.md` (*Numbers*: no gate, cap, threshold, or schedule is guessed or un-derived). Contrast `build_iterative_passes:791-814` (`stay_ceiling_full_horizon`), which uses zero arbitrary patience caps — it walks the derived `max_passes` horizon while `j_stay < stay_ceiling` (exact mathematical infeasibility ceiling `J_loc(Stock)` where even `j_active -> 0` cannot beat Stock) and selects `argmin J_loc`, while `monotone_j_loc` stops immediately at the first non-decreasing pass.
- **Note on `j_stay` vs `j_active` Relative Weighting:** In `io-influence-path-localized` (`step_scale = 1.0`, no `bg_rows`), mean `post_stay` across matrices `1..69` was `6.054` (`77.7%` of `post_data_loss = 7.985`), because `j_active` uses single-trace variance `1/S_loc` while all 5 stay terms (`j_c_mean` using `1/C_Tc`, plus `j_stay_corr`, `j_stay_intact`, `j_stay_prompt`, `j_stay_bg` each using `1/C_loc`) carry $\sim 15\times$ heavier weight per unit squared drift. Under damped $\eta \approx 0.30$, Pass-1 `j_stay` scales down quadratically ($\sim 0.6$–$1.0$, well below `stay_ceiling`), so both `monotone_j_loc` and full-horizon `stay_ceiling_j_loc` (without `no_improve_streak >= 2`) are cleanly well-posed with zero free constants.
- **Required Fix:** Remove the hardcoded `no_improve_streak >= 2` (using pure full-horizon `stay_ceiling_j_loc` matching `stay_ceiling_full_horizon`, or pure `monotone_j_loc`), validate `0.0 < step_scale <= 1.0`, `max_passes >= 1`, and finite `jl['j_total']`, and check declared `stay_ceiling` if present in `declaration['parameters']` (matching `build_iterative_passes:1046-1049`).

### `B7` — Hardcoded Old-Cohort-60 Single-Pass `iter3` Predictions in `run_experiment`, Single-Pass-Only `dw_stable_rank`, & Missing `baseline-bg` Restart Guard
- **Locations:**
  1. `io_influence_experiment.py:3112-3153`: Unconditionally compares `ident_doc` against hardcoded Old-Cohort-60 `iter3` literals (`0.18091138381288238`, `1.5915776608255938`, `0.01584477537646023`, `1.5002587011055435`) and scales `P5` ceilings by `step_scale_decl * 3.3661971830985915` — which is both cohort-wrong on `Clean-60-v2` and shrinks multi-pass ceilings by single-pass `step_scale`!
  2. `io_influence_experiment.py:3132`: `P3` reads `edit_doc['matrices']`, which in `build_iterative_localized_passes:2202` holds only `best_edit_doc['matrices']` (the single incremental pass `W^(best) - W^(best-1)`), NOT the cumulative realized update `W^(best) - W^(0)`. `_compute_cumulative_weight_diff` (`:692-716`) does not compute cumulative `dw_stable_rank`.
  3. `io_influence_experiment.py:2962-2973`: Silent-restart guard omits `run / 'baseline-bg' / 'index.json'` and `run / 'identical-tokens'`.
  4. `io_influence_experiment.py:3068-3077`: Checks `pre_corr_indiv_stock_drift_rms` (not emitted by `build_iterative_localized_passes`) while omitting `bg_step_rms` / `j_stay_bg` from `failures_only`.
- **Required Fix:** Gate Old-Cohort-60 single-pass `iter3` literals strictly to runs without `cohort_source` and without `is_iter_loc` (or drive `Clean-60-v2` checks from the run's own declared expectations); compute `cumulative_dw_stable_rank` in `_compute_cumulative_weight_diff`; add `run / 'baseline-bg' / 'index.json'` and `run / 'identical-tokens'` to the restart guard; and report `bg_step_rms` / `j_stay_bg` diagnostics cleanly in `result.json` / `failures_only`.

---

## 4. Whole-Build Audit Against All Four Papers & Verified Sound Components

### 4.1 Core Mathematical & Algorithmic Components Verified Exact
1. **Damped Multi-Pass Localized Residual Targeting (`io_influence_path.py:1284-1306`):**
   - On Pass $p \ge 2$, `goal_T = orig_t + sig_T_loc * gamma * (T_donors - orig_t)` remains pinned to immutable Stock, `delta_step_T = step_scale * (goal_T - cur_t)` contracts remaining residual and automatically pulls back on overshoot, and `act_d_target = h_unit[act_rows] + (cur_t_steps[act_rows] + delta_step_T).float()` converts cleanly into the **current** arriving stream's `h_unit` coordinates (exact even when upstream edits `0..k-1` on Pass $p$ shift `h`).
   - All staying groups (`corr_step_rows`, `w_stay_rows`, `prompt_rows`, `bg_rows`) use `stay_d_target = h_unit + orig_t` and `stay_l_target = h_log + orig_l`, staying pinned strictly to immutable Stock `T^0, L^0` across passes.
   - Starting weights on Pass $p$ are read via `weights_of_from_model(cur_model, ...)` (`io_influence_experiment.py:1877`), ensuring ridge regularizes the incremental update $W^{(p)} - W^{(p-1)}$ (Paper 3 & Paper 4 compliant, never pulling back toward Stock).
   - When `sig_T_loc == 0.0` (or `sig_L_loc == 0.0`), both `delta_step` and `w_perp_loc` (`w_para_loc`) are `0.0`.
2. **Ordinary-Text Background Staying Anchor (`io_influence_path.py:1110-1120, 1339-1341, 1579-1585, 1704-1713, 1877-1880, 1970-1973`):**
   - Exact float64 PyTorch autograd & JVP parity confirmed across 5 seeds (`max_rel_grad_err = 4.26e-07`, `max_rel_GN_curv_err = 2.45e-08`), matching Paper 3 Eqs. 4–8 nonlinear `MergeIO` geometry and serving as the exact nonlinear turn/gain counterpart to Paper 1 Edit D's background preservation.
   - `row_w_perp[bg_rows]` and `row_w_para[bg_rows]` enter `build_preconditioner` with the exact weights `stay_w_perp_loc / len(bg_rows)` and `stay_w_para_loc / len(bg_rows)`.
   - **Control C1 (`0a`):** At `position == 0` (`excl_0a = True`), all localized weights including `stay_w_perp_loc`, `stay_w_para_loc`, `c_mean_perp_loc`, and `c_mean_para_loc` are identically `0.0` even with `bg_rows` and `cur_turn_all` present, enforcing `no_change_zero_ask` algebraically and verified `== 0.0` every pass (`io_influence_experiment.py:2074`) and in final evaluation (`:2920`).
3. **Purely Computational Realized Objective (`evaluate_localized_half0_objective_matrix` & `_evaluate_localized_half0_dirs`):**
   - Verified exact term-by-term mathematical & numerical parity with `make_problem(..., step_scale=1.0)` `eval_detailed` (`4460.02940839` vs `4460.02940303`, diff `5.36e-06`), strictly on Half 0 + training background with zero Half-1 data and zero text/tokens.
4. **Row Ordering, Fold Isolation, & Cohort/Background Hygiene:**
   - `_split_passed_with_bg` (`io_influence_experiment.py:153-170`) matches `ladder.passed`'s `[answers..., questions...]` layout exactly.
   - `bg_cv_half` splits `background-anchor-8.json` cleanly `4` vs `4` across CV folds (`Fold 0`: `archive, guide, library, story-garden` [`1,273` answer + `195` prompt]; `Fold 1`: `compare, inbox, proofread, story-station` [`1,399` answer + `193` prompt]), splitting the two stories `1` vs `1` with zero prompt overlap between folds and strict disjointness from the `4` `heldout-*` + `18` general/math/language ordinary spillover evaluation prompts.
   - `clean-60-v2-cohort.json` has `60` unique IDs, exact `15C + 15W` per half, exact `(drop, verdict, layout)` cell symmetry (`11 numbered + 4 unnumbered` in each of Half-0 C, Half-0 W, Half-1 C, Half-1 W), and zero `reserved-40*` overlap. `clean-60-v2-emergent-diagnostic.json` confirms that style-matching eliminates Old Cohort 60's `0a` word/layout confound (`gap_share_beyond_words` increases from `18.7% / 38.3%` to **`84.3% / 79.4%`**, `tau_emerge` drops from `0.455` to `0.260`, `15/15` W detected on both halves, `AUROC = 0.96444` on both halves).

---

## 5. Minor & Methodological Notes (Non-Blocking)

- **`M1` — Unreachable `bg_rows` branches in `differential` mode (`io_influence_path.py:1620-1625, 1917-1920, 2006-2009`):** `make_problem:1088` forbids `bg_rows` outside `localized` mode, and `eval_detailed` omits `bg_rows` in `differential` mode. Remove the unreachable `differential` `bg_rows` lines to prevent future divergence between `eval_fast` and `eval_detailed`.
- **`M2` — Pooled prompt+answer weighting on `bg_rows` (`1 / len(bg_rows)`):** `background-anchor-8.json` pools `2,672` answer tokens (`87.3%`) and `388` prompt tokens (`12.7%`) under one `1 / len(bg_rows)` staying weight (unlike physics prompts, which have their own separate `1 / len(prompt_rows)` term). State this explicitly in `declaration.json`.
- **`M3` — Memory & custom-cohort guard hygiene:** Add `gc.collect()` inside `build_iterative_localized_passes` after each matrix (`:2032`, matching `build_pass:660`). Also guard `evaluate_fresh_generation` (`:2387`, which still calls `load_cohort()` without `declaration` and reads Old Cohort 60's `WIDE / 'exported'`) with an explicit `ValueError` if `cohort_source` is set and `skip_fresh_generation_eval` is `False`.
- **`M4` — Paper 4 (`Iterative_Learning_from_Computational_Traces.docx`) transfer note & `Clean-60-v2` greedy transfer:** Paper 4 cautions that repeating fits on fixed original prefixes does not capture how the edited model's own newly generated prefixes drift. Running multi-pass on identical tokens here is scientifically justified by the November 27 `0a` word-chasing finding (`2026-11-27-text-in-the-trace`), because it isolates pure weight-level computational convergence cleanly. However, because `22/30` of `Clean-60-v2` are `temp = 0.65` numbered-layout completions while live deployment is greedy unnumbered, post-run **descriptive** read-only checks on (i) `clean-60-greedy-w-eval.json` live greedy generation and (ii) the `22` strictly unseen ordinary spillover prompts (`4 heldout-* + 18 general/math/language`) should be planned separately after the sealed computation-only run completes (never entering loss or stopping).
- **`M5` — Prospective `declaration.json` & GPU-0 full test pass required for Round-2 sign-off:** After fixing `B1–B7` and drafting the prospective `declaration.json` (with exact SHA-256 bindings for fixed source files, `clean-60-v2-cohort.json`, `clean-60-v2-observe-tokens.json`, and `background-anchor-8.json`), run `verify_round2.py`, `check_native_run`, `wp_training.declared_script`, and the full `unittest` suite on GPU 0 (once GPU 0 is free), then submit to the independent reviewer for Round-2 delta verification before flipping `whole_build_review.accepted = true`.

---

*Signed: The independent reviewer Reviewer (`b326abc9-8d75-4f99-96aa-99b2af10396a`), November 28, 2026 (Round-1 Verdict: **`NO`** — blocked on `B1–B7`).*

---

## 6. Round-2 Delta Verification (`B1–B7` & `M1–M5` $\rightarrow$ **`YES`**)

- **Reviewed Timestamp:** November 28, 2026, 4:15 PM CT (`GPU 0` idle; `reserved-40b` and `reserved-40-original` never opened, stat'd, or touched; zero source or declaration files modified).
- **Prospective Run Folder Verified Clean:** `studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/` contains only `declaration.json`; `123 GiB` free disk space on `/`.

### 6.1 Final Approved SHA-256 Digest Inventory (Round 2)

| File | Round-1 SHA-256 | Final Approved Round-2 SHA-256 | Declaration Binding |
|---|---|---|---|
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `16a274bd...19285` | `0138df0d379c8534947f409ff05bc871fe0cc44ddbb9895c794194d71b74384f` | **MATCH** (`implementation`) |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `1036f5e5...c3da2` | `60dc89b56ef34c1fef5f0662f543fa7ea83badba26b398120d74dbb94568bab2` | **MATCH** (`implementation`, `measurement`, `observability.sources`, `program`) |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `25082dfd...9f942` | `887ee356ce9909c5b63b113efe4933af8a0e816b65f42e9e4104fb6b7584a72a` | **MATCH** (`implementation`) |
| `studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json` | *(not yet written)* | `41c407b988f91b47d527bfccf4b218e13e1e10ef9f1e9be43f3fa3e2e973784f` | Pre-acceptance (`12/12` `implementation`, `3/3` `measurement`, `2/2` `observability.sources`, `program`, `model_sha256` ALL MATCH disk) |
| `studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json` (`-r--r--r--`) | `d8373509...a142e` | `d8373509e138c2cf6cdf1b0011c8c9d68acd1a462f64fff8572c6f0e885a142e` | **MATCH** (byte-identical to dev copy; `rule.cohort_source`) |
| `studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-observe-tokens.json` (`-r--r--r--`) | `37120cb8...7a1ff` | `37120cb82bde0d8e8a1544a576c9bbc5287b30d93852ee039e6002f0f407a1ff` | **MATCH** (byte-identical to dev copy; `rule.cohort_tokens_source`) |
| `studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-emergent-diagnostic.json` (`-r--r--r--`) | `5394a83b...aa8fa` | `5394a83bc617c823b0a06fe45d04501a57e69757e0ca0b8f1508f28d113aa8fa` | **MATCH** (byte-identical to dev copy; `measurement`) |
| `studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json` (`-r--r--r--`) | `a194f133...5ebeb` | `a194f1338950de80c43b4e0d2ad0f3ee29fae6bb07bae2a0411406d3f1b5ebeb` | **MATCH** (byte-identical to dev copy; `rule.background_anchor_source`) |
| `studies/04-round-2-overlap/runs/io-influence-path-localized/edit.json` | — | `18ee01d18fe7d21543e0ede6556fd8a0dcd3319069df2dacd694acc3b93a7278` | **MATCH** (`measurement`) |

### 6.2 Independent Round-2 Verification Commands Run

1. **`verify_round2.py`:** `python3 code/signal-trace/pipeline/research_guard/verify_round2.py` $\rightarrow$ `round-2 verifier: no drift` (exit `0`).
2. **`check_native_run`:** `check_native_run(run_dir, run_dir / 'declaration.json')` $\rightarrow$ **PASS** (`whole_build_review.accepted = False`, `status = "pending_round_2_delta"`).
3. **`wp_training.declared_script`:** Direct 3-arg absolute-path invocation matched `(PosixPath('.../io-influence-path-clean60-multipass'), 'code/signal-trace/pipeline/weight_edit/io_influence_experiment.py')` $\rightarrow$ **PASS**.
4. **Full GPU-0 Unit Test Suite:** `PYTHONPATH=code/signal-trace CUDA_VISIBLE_DEVICES=0 uv run -q --with torch --with numpy --with mlflow-skinny==3.18.0 python3 -m unittest -v pipeline.weight_edit.test_io_influence_path` $\rightarrow$ **`Ran 46 tests in 13.049s — OK`** (`46 / 46` PASS, including `test_localized_background_staying_anchor_gradient_curvature_and_control_0a`, `test_custom_cohort_load_matrices_math_and_fresh_eval_guard`, `test_multipass_refine_1000x_deterministic_and_gguf_readback`, and `test_wp_trace_export_contract_tags`).
5. **GPU-0 Widest-Tensor Cumulative Stable-Rank Smoke Check:** Verified `torch.linalg.matrix_norm(torch.randn(12288, 1536, device='cuda:0'), ord=2)` completes in `0.51 s` on GPU 0 without issue.

### 6.3 Blocker-by-Blocker Resolution Audit

- **`B1` Resolved (`io_influence_experiment.py:99`):** `load_cohort` returns `dict(layers=list(range(35)), cohort_source=str(cohort_rel))`; verified directly by `test_custom_cohort_load_matrices_math_and_fresh_eval_guard` (`len(list(matrices(idx['layers']))) == 70`).
- **`B2` Resolved (`io_influence_experiment.py:24, 1791-1792, 2098-2099`):** `import math` added at module top level; explicit `math.isfinite` guards verify Stock Pass-0 and per-pass `jl['j_total']` / `jl['j_stay']`.
- **`B3` Resolved (`declaration.json:32-43`):** Independently recomputed directly from `studies/04-round-2-overlap/runs/io-influence-path-localized/edit.json` across all 69 written matrices (`1..69`, Half 0 only):
  - `median_{k=1..69}(pre_prompt_drift_rms_k / post_prompt_drift_rms_k) = 2.484593837535014` (same raw turn-RMS units at the same matrix `k`, strictly invariant to any turn rescaling; physically tracks the upstream drift cascade peaking at `9a`/`14f`/`15f` before matrix `k` self-heals prompt tokens with zero active prompt ask; cross-layer `pre[k]/post[k-1]` median is `2.906x` and `k=2..69` median is `2.600x`).
  - `step_scale = 1.0 / 2.484593837535014 = 0.40248027057497156` vs declared `0.402480270575` (exact to 12 significant digits, diff `+2.82e-14`).
  - `median_{k=1..69}(gc_turn) = 11.968`, `median_{k=1..69}(held_turn_closed_pct) = 47.00%` $\Rightarrow$ `log(sqrt(1 / 11.968)) / log(1 - 0.402480270575 * 0.47) = 5.918779`, `ceil = 6` — verified exact to 6 decimal places.
- **`B4` Resolved (`test_io_influence_path.py:2084-2215`):** Deterministic `torch.manual_seed(708)`, Pass-2 drifted `h_p2` + `cur_turn`/`cur_gain` + `bg_rows`, exact float64 PyTorch autograd (`< 1e-5`) and float64 Gauss-Newton JVP (`< 1e-5`) parity assertions, plus `0a` Control C1. Passes cleanly on GPU 0 (`46/46 OK`).
- **`B5` Resolved (`io_influence_experiment.py:1889-1892, 2082-2112`):** `model_sha256=cur_model_sha` removed from `pass.matrix` / `acquisition.passed` (mutated `pass_partial`); post-pass `acquire_same_mode_baseline` (`eval-half0`, `eval-bg`), `_evaluate_localized_half0_dirs`, and all `recorder.metric` calls wrapped in `with recorder.context(pass_idx=pass_idx, model_sha256=pass_model_sha, reference_sha256=baseline_sha):` using the sealed `pass-p/model.gguf` SHA-256. Fully compliant with `tools/box-image/TRACING.md`.
- **`B6` Resolved (`io_influence_experiment.py:1675-1682, 1794-1797, 2130-2167` & `declaration.json:15, 28`):** Hardcoded `no_improve_streak >= 2` removed completely; `0.0 < step_scale <= 1.0`, `max_passes >= 1`, and optional `stay_ceiling` parity validated; zero-free-constant `monotone_j_loc` stopping declared and verified across all edge cases (Pass 1 regression, stay-ceiling breach, multi-pass improvement, cleanup of superseded pass GGUFs and `.f32` arrays).
- **`B7` Resolved (`io_influence_experiment.py:693-728, 3000-3001, 3083-3239`):** Old-Cohort-60 single-pass `iter3` literals gated strictly behind `is_old_cohort_single_loc`; `_compute_cumulative_weight_diff` computes `cumulative_dw_stable_rank` (`||dW||_F^2 / ||dW||_2^2`) and `is_iter_loc` checks cumulative multi-rank updates (`> 1.5`), reports `bg_step_rms` / `j_stay_bg` and `0a` Control C1; restart guard includes `baseline-bg/index.json` and `identical-tokens`.
- **`M1–M4` Resolved:** Unreachable `differential` `bg_rows` lines removed (`prob.get('bg_rows')` appears solely in the 4 `localized` functions); `gc.collect()` added per matrix (`:2053`); `evaluate_fresh_generation` refuses custom `cohort_source` (`:2411-2415`); `declaration.json` explicitly documents `M2` (`1 / len(bg_rows)` pooled weighting) and `M4` (Paper 4 fixed-prefix isolation + post-run read-only descriptive spillover and live-greedy checks). *(Minor non-blocking note: prose lines `23–24` and `measured_from` lines `46, 58, 167` of `declaration.json` still reference the byte-identical `records/development/2026-11-28-clean-stock-cohort/` paths alongside the frozen `studies/04-round-2-overlap/inputs/clean-60-v2/` paths used by `rule.*_source`; both copies have identical SHA-256s.)*

---

*Signed: The independent reviewer Reviewer (`b326abc9-8d75-4f99-96aa-99b2af10396a`), November 28, 2026 (Round-2 Final Verdict: **`YES`** — Cleared for GPU-0 Execution).*
