# the independent reviewer Independent Whole-Build Review: `proportional-ratio/1` Loss & Training Stack

- **Date:** November 25, 2026 (CT)
- **Reviewer:** The independent reviewer Whole-Build Reviewer
- **Scope:** Full-build mathematical, structural, runtime-composition, and provenance audit of `proportional-ratio/1` (`L_amp + lambda_shape * L_shape` over frozen `subspace-signal/2` + corroborated FFN20 `L_pre` + `CarriedLedger` + read-only `RegionalDriftWatchdog`) prior to bounded 11-update Stage A launch from pristine Stock (`joint-pristine-stock-origin`).
- **Stage A Launch Verdict:** **YES (Round 3 Final Sign-Off, Nov 25 01:13 AM CT)** — Round 1 (**NO**, 5 blockers) and Round 2 (**NO**, 1 remaining 1-line `wp_training.declared_script` blocker) are all verified resolved on the exact source hashes recorded in Section 7 below.
- **Research & Mathematical Soundness Verdict:** **SOUND** (once the 5 implementation/sealing blockers are fixed, the underlying `proportional-ratio/1` formulation, VJP/`forward_ad` JVP mechanics, hook stacking, and Gen-0 3-way gradient geometry are purely computational, zero-borrowed-constant, and well-motivated for a bounded 11-update Stage A test).

---

## 1. Research Goal, Mandatory Primary Documents, and Exact SHA-256 Source Bindings

All four primary research documents were read directly from their original files (including equations, figures, tables, and caveats), alongside `STATE.md`, `journal/2026-11-07-clarifications.md`, the full `proportional-ratio/1` implementation, the upstream driver/controller modules it composes onto, and both Gen-0 calibration records.

**Research goal audited against (`STATE.md`):**
- **Hypothesis:** A capability leaves a recurring difference between the traces of correct and wrong answers, and editing the weights where that recurring difference lives repairs the capability reliably (repairing failing answers, leaving correct ones, and carrying to unseen answers). The judge is the computational trace, not the token.
- **Current learning goal (Nov 16–17):** Reduce fresh computational loss while learning continues (exact restoration / zero loss unnecessary; nonzero plateau valid; reasoning validity, trace divergence, and stability kept separate). Loop: measure the whole fresh computational path against the fixed original reference, differentiate its residual through the trace-producing graph into the weights, apply the response-scaled native BF16 update, regenerate, repeat. Computation determines the comparison: shared tokens, prompt identity, or textual position never supply a criterion.

### Exact SHA-256 Inventory of Reviewed Sources & Records

| File | SHA-256 |
|---|---|
| `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` | `a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080` |
| `reports/how-the-trace-derived-edit-works.pdf` | `10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410` |
| `reports/how-the-path-edit-works.pdf` | `fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2` |
| `reports/Iterative_Learning_from_Computational_Traces.docx` | `71cc3dfcfbf386898f706c571ad5539ef2f20629e510abc5710b003d2eb07149` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio.py` | `757e30de0c39e44d2de423293efbd7e21038db84a295d6a9af9010e48e14ba1a` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_driver.py` | `c0644b7c5276a0d88714df9ec19b292affa07bbcfe20fe2d578ad34b057ed73d` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_calibrate.py` (v2 run) | `3d8a09460676e574a753a575442f93d2389b175f4b8af51003fb61fd153e35ef` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_calibrate.py` (current HEAD on disk, `lambda_pre` fix added) | `c524b6ed359dd5ba4be4ab14ead564d5e39e3475d7eb3aa39b16b02212bc08f8` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_experiment.py` | `12044353875f2863dc6ac00993666a30b38a07e7cd3515d226bd2ba7eb85483a` |
| `code/signal-trace/pipeline/weight_edit/test_proportional_ratio.py` | `ae3c06aaa59446ec0bb37b58efe85c12bab0c67002c00b9aac049e2217b4dc97` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_driver.py` | `b41bfe2788468cb74aecb1233a81987c6472dd5876c5c834f0638474c8ec9963` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_objective.py` | `17451f5c8a0850045e4371e9b49c93d47b04ca8e78a18ab72ffacc1a7f2fb1ec` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_experiment.py` | `e4ecdf7b2df45214d18f8d83e208c2d16b24f672975683e579ddec121d888b61` |
| `code/signal-trace/pipeline/weight_edit/subspace_signal.py` | `1837f65ccb853f1749aa1b179d2ed9505186011c0a5a3e09ed8f3a48a2abfd7e` |
| `code/signal-trace/pipeline/weight_edit/subspace_trace_driver.py` | `4c85f21285ce3ea464f186842b79289d714417ecd164e758ac683d17201e2b35` |
| `code/signal-trace/pipeline/weight_edit/subspace_trace_experiment.py` | `f361ad8221fe11f27192addc37f875e04624cfd662e3f0338a2c0b6ee854dac7` |
| `code/signal-trace/pipeline/weight_edit/full_loss_maps.py` | `0bec8b8e4f72894bf499f1a054e6930ea5bc1fbee29882d1a79848b13b75afca` |
| `code/signal-trace/pipeline/weight_edit/trace_response.py` | `1d15a6791e8a2e987828524300fc726faf1f5d3a549f4ee82f61e38bd1da9fd4` |
| `code/signal-trace/pipeline/weight_edit/full_graph.py` | `6034d43c1f0c7c02e8d3df6323d2f634103c69ce98bc8fcf4d76c4018b2adb14` |
| `code/signal-trace/pipeline/weight_edit/carried_ledger.py` | `ce872a10dcab0353697e98e4c68fa411e8935210a8f368ab66003ad0f109cc4d` |
| `records/development/2026-11-17-final-experiment/run.py` | `642181ba553a42fc38538e91cbabd68f15c164dcd4ca50a51b8a3546e44d2a83` |
| `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration/gradient-calibration.json` | `47f7cbf0db4f5633cf5b6d9dd7a6cf24fff60d4c198f1025e749a9242d6ce0b8` |
| `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration-v2/gradient-calibration.json` | `f439d6dc9f471f427a8d5b71edfc95f45a55d21a1b0ef355a73e3da6e68928a6` |

---

## 2. Concrete Blockers (All Verified on CPU — Must Fix Before Launching Stage A)

Every blocker below was independently reproduced in CPU Python against the actual repository modules (zero GPU execution, zero source edits).

### Blocker 1 — Startup crash in `run.py:748-750` (`run.bind`): imported `subspace_trace_experiment.py` and `subspace_trace_driver.py` are missing from `declaration['implementation']`
- **Where:** `code/signal-trace/pipeline/weight_edit/proportional_ratio_experiment.py:36, 75-78` vs `records/development/2026-11-17-final-experiment/run.py:83-92, 747-750`.
- **Cause:** `proportional_ratio_experiment.py:36` imports `subspace_trace_experiment as sub_exp`, which transitively imports `subspace_trace_driver as sub_driver` (`subspace_trace_experiment.py:39`). However, `_proportional_config` (`proportional_ratio_experiment.py:75-78`) only binds:
  ```python
  sources = [
      baseline.binding(Path(mod.__file__))
      for mod in (subspace_signal, proportional_ratio, prop_driver, sys.modules[__name__])
  ]
  ```
  Neither `subspace_trace_experiment.py` nor `subspace_trace_driver.py` is in `pre_experiment.prepare`'s `implementation` list either. When `run.py:748-750` scans `sys.modules` via `source_files()`, it finds both modules under `ROOT` and raises:
  ```
  ValueError: actual executed helper is not source-bound: .../code/signal-trace/pipeline/weight_edit/subspace_trace_driver.py
  ```
- **Verification:** Confirmed on CPU that both `subspace_trace_experiment.py` and `subspace_trace_driver.py` appear in `app.source_files()` as soon as `proportional_ratio_experiment` is imported.
- **Required fix:** Include `sub_exp` and `sub_exp.sub_driver` (i.e., `subspace_trace_experiment` and `subspace_trace_driver`) in `sources` inside `_proportional_config`.

### Blocker 2 — Unconditional Step-0 crash in `full_loss_maps.render_loss_views`: missing `reference_position_block_loss` and `current_position_block_loss`
- **Where:** `code/signal-trace/pipeline/weight_edit/proportional_ratio.py:455-498` (`build_proportional_loss_maps`) vs `records/development/2026-11-17-final-experiment/run.py:694` (`publish_maps`) and `code/signal-trace/pipeline/weight_edit/full_loss_maps.py:374`.
- **Cause:** `run.py:841` calls `publish_maps` right after Step-0 baseline acquisition, which calls `full_loss_maps.render_loss_views(maps, folder/'computation-overlap.png')`. Line 374 of `full_loss_maps.py` unpacks:
  ```python
  a, b = (maps.arrays[k] for k in ('reference_position_block_loss', 'current_position_block_loss'))
  ```
  `build_proportional_loss_maps` never builds `reference_position_merge_loss`, `current_position_merge_loss`, `reference_position_block_loss`, or `current_position_block_loss` (which also breaks `write_local`'s `index_contract` metadata). Calibration (`proportional_ratio_calibrate.py`) missed this only because calibration never calls `app.publish_maps`.
- **Reproduced on CPU:** `render_loss_views: CRASH -> KeyError 'reference_position_block_loss'`.
- **Required fix:** Populate `reference_position_merge_loss`, `current_position_merge_loss`, `reference_position_block_loss`, and `current_position_block_loss` in `build_proportional_loss_maps` via `np.add.at` over `arrays['weighted_loss']` and `.reshape(..., -1, 3).sum(axis=2)` (matching `subspace_signal.py:947-960` and `full_loss_maps.py:151-158`).

### Blocker 3 — Unconditional Step-1 crash in `full_loss_maps.correspondence_changes`: missing `arrays['radius']`
- **Where:** `code/signal-trace/pipeline/weight_edit/proportional_ratio.py:455-498` vs `records/development/2026-11-17-final-experiment/run.py:907` and `code/signal-trace/pipeline/weight_edit/full_loss_maps.py:193`.
- **Cause:** At every step `number >= 1`, `run.py:907` calls `full_loss_maps.correspondence_changes(old_maps, maps)`. Line 193 of `full_loss_maps.py` iterates:
  ```python
  for key in ('distance', 'radius', 'excess', 'weighted_loss', 'outside'):
      arrays[key + '_before'] = before.arrays[key][oi]
      arrays[key + '_after'] = after.arrays[key][ni]
  ```
  `build_proportional_loss_maps` never populates `arrays['radius']`.
- **Reproduced on CPU:** `correspondence_changes (same pairs): CRASH -> KeyError 'radius'`.
- **Required fix:** Populate `arrays['radius']` of shape `(len(index), expected_merges)` (e.g., per-merge reference RMS floor `np.broadcast_to(reference._ref_rms[None, :], (len(index), expected_merges)).copy()`, or `0.0` as in `subspace_signal.py:920`).

### Blocker 4 — Step-1 crash in BOTH `full_loss_maps.response_comparison` and `full_loss_maps.correspondence_changes` whenever DTW `pairs` changes: `arrays['reference_radius']` has pair-dependent shape `(P, M)` instead of fixed `(R, M)`
- **Where:** `code/signal-trace/pipeline/weight_edit/proportional_ratio.py:455-458, 471` vs `records/development/2026-11-17-final-experiment/run.py:902, 907` and `code/signal-trace/pipeline/weight_edit/full_loss_maps.py:183, 293`.
- **Cause:** Both `response_comparison` (`full_loss_maps.py:293`) and `correspondence_changes` (`full_loss_maps.py:183`) assert:
  ```python
  not np.array_equal(source.arrays['reference_radius'], fresh.arrays['reference_radius'])
  ```
  In the `LossMaps` contract (`full_loss_maps.py:113, 350` and `subspace_signal.py:896`), `reference_radius` is a fixed `(rows, expected_merges)` reference-indexed array invariant across generations. `build_proportional_loss_maps` instead allocates `reference_radius` as `(len(index), expected_merges)` and fills it with `r_m = reference._rho[m][original]`. The very first update where generation length or any DTW pair changes causes `np.array_equal` to fail and raise `ValueError: response comparison needs one fixed loss identity and merge inventory`.
- **Reproduced on CPU:** With a valid monotonic unit-step changed correspondence (`8 -> 9` current positions), `response_comparison (changed pairs): CRASH -> ValueError response comparison needs one fixed loss identity and merge inventory`.
- **Required fix:** Allocate `arrays['reference_radius']` with fixed shape `(rows, expected_merges)` invariant across generations (e.g., `np.broadcast_to(reference._ref_rms[None, :], (rows, expected_merges)).copy()`, or `np.zeros((rows, expected_merges), dtype=np.float64)` as in `subspace_signal.py:896`), and keep pair-indexed `rho` under `arrays['rho']`.

### Blocker 5 — No valid sealed Gen-0 `policy.json` + `gradient-calibration.json` exists yet
- **Where:** `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration/` (v1) and `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration-v2/` (v2) vs `code/signal-trace/pipeline/weight_edit/prechoice_trace_objective.py:42-80` and `proportional_ratio_experiment.py:56-67`.
- **Cause:**
  - v1 (`gradient-calibration.json` `47f7cbf0...`) failed `check_calibration` because `format == "proportional-ratio-gradient-calibration/1"` (expected `"prechoice-gradient-calibration/1"`), lacks `calibration_kind` (required by `proportional_ratio_experiment.py:61`), and lacks `lambda_pre` (required by `prechoice_trace_objective.py:47`). Its `result.json` has `"policy": null`.
  - v2 (`gradient-calibration.json` `f439d6dc...`) repeated the exact Stock Gen-0 4-way gradients bit-for-bit, fixed `format` and `calibration_kind`, but still omitted `lambda_pre`, exiting with `session_end status="FAILED"` and `"policy": null`.
  - Live `proportional_ratio_calibrate.py` (`c524b6ed...`) now sets `lambda_pre=pre_cone['lambda_balanced']` at line 225, which satisfies every key required by `prechoice_trace_objective.check_calibration` and `proportional_ratio_experiment._proportional_config`.
- **Required fix:** Run one clean read-only calibration v3 seal (after fixing Blockers 1–4 so the sealed `proportional_ratio*.py` hashes match the Stage A build) to emit a verified `gradient-calibration.json` + `policy.json` passing `prechoice_trace_objective.Objective.from_binding(..., calibration_mode=False)`.

---

## 3. Full-Chain Audit Summary (Trace, Correspondence, Reference, Loss, VJP/JVP, Install, Stopping)

### 3.1 Purity & Zero Borrowed Constants (PASS)
- **Zero token/word/position criteria:** Correspondence is strictly DTW over all 105-merge unit turns (`turn_correction.correspondence`), identical to the sealed `subspace-signal/2` and spherical runs. `q_m^ref` is derived directly from `original_turns` (`expanded-004-h1`) and frozen `subspace-signal/2` `(g_hat, alpha, rho)`. Pre-choice `(312, 61)` uses the existing landmark phase-corroborated matcher (`confirm_full_trace=True`) and is explicitly masked (`rho[312, 61] == 0.0`) from `L_amp` and `L_shape`.
- **Zero borrowed constants:** `EPS64` is IEEE-754 float64 machine epsilon (`2^-52`). `lambda_shape = ||g_amp||_2 / ||g_shape||_2 = 15.597078` and `lambda_pre = ||g_prop||_2 / ||g_pre||_2 = 2.790115` are both measured from pristine Stock's exact 538-tensor Gen-0 gradient cones.
- **Zero sealed Paper 1 files modified:** `git status -uno` reports only `studies/04-round-2-overlap/ROUND-2.md` modified among tracked files; all `proportional_ratio*.py` files are strictly untracked additions. `python3 code/signal-trace/pipeline/research_guard/verify_round2.py` exits 0 with `round-2 verifier: no drift`.

### 3.2 Hook Composition & Driver Ordering (PASS aside from Blockers 1–4)
Traced `proportional_ratio_experiment.py:339-386` line-by-line against `prechoice_trace_driver.py` and `run.py`:
- **Wrapping order (`training.connected()` then `hook.connected()`):**
  - `app.acquire`: `hook.acquire_with_proportional` wraps `training.fresh` wraps `run.acquire`. Inside `run.acquire`, `turn_correction.measurement` invokes `training.measure` (yielding `ordinary['objective'] = L_prop`, `prechoice_objective`, `carried_ledger` with `anchor_loss = L_prop`, `combined_differentiated_objective`, `combined_carried_objective`), and `full_loss_maps.build_loss_maps` invokes `prop_build_loss_maps` with `declared_objective = measured['objective'] = L_prop`.
  - `app.residuals`: `hook.residuals_without_cell_selection` wraps `training.requested` wraps `run.residuals`. Because `isinstance(reference, ProportionalRatioReference)` is `True`, `selected_moments=None` is passed down so `local_diagnostic.moments` never attempts pair-row indexing into a 1- or 2-element merge residual, while `training.requested` still yields `pre_res` and logs `prechoice` response moments separately so `len(continuous_moments) == len(installed_moments) == 105`.
  - `app.full_graph.weight_gradient`: `training.gradient` (`prechoice_trace_driver.weight_gradient`) computes the exact joint 538-tensor VJP of `L_prop + lambda_pre * s_pre^2`, checking `pre_value == measured['prechoice_objective']['weighted_loss']` (`rel_tol=1e-9`), and `run.py:433` checks exact equality on `outside` (`merges_above_ref`) and `pair_merge_cells`. `prechoice_trace_driver.py:381-383` computes `gradient_scalar_reduction_difference = result['before']['objective'] - measured['combined_differentiated_objective']`, matching `L_prop + lambda_pre * s_pre^2`.
  - `app.full_loss_maps.render_cell_overlay`: `dispatch_render_overlay` dispatches `'proportional-ratio-loss-maps/1'` cleanly to `subspace_signal.render_subspace_cell_overlay` using `self.reference._subspace`.
  - `os.execve`: Uses the 3-arg direct-script form (`proportional_ratio_experiment.py:452`) matching the `wp_training.declared_script` fix verified in `subspace-trace-stock-stage-a-v2`.
  - `evaluate_after` + `loss_version_transition`: Validated cleanly against `prior_loss_identity` (`single-original-vector-chance/1`) in both `prepare()` and `check()`.

### 3.3 Mathematical & Gen-0 Calibration Audit (PASS with Advisories)
- **Exact VJP & `forward_ad` JVP parity:** All 6 CPU tests in `test_proportional_ratio.py` pass (`2.19 s`), confirming central finite-difference VJP parity, `forward_ad` JVP slope and Gauss-Newton curvature parity through `trace_response.measure` across all 3 `shape_mode`s, zero `L_amp` gradient below `q_m^ref`, discrete Laplacian sign structure, and full-merge connectivity under `mat70_only`.
- **Gen-0 4-way gradient cone (bit-exact across v1 and v2):**
  - `L_amp = 1.388106` (`105/105` merges above reference floor, `538/538` tensors connected), `L_shape = 0.028608` (`538/538` tensors connected; L34 `pe_out` stays connected via `0.0 * e_104` in `L_shape` and receives nonzero gradient in `L_amp`), exact STE-vs-native parity (`1.4167141313050648`).
  - `cos(g_amp, g_shape) = +0.361032` $\implies$ `lambda_shape = 15.597078` (strictly positive cone).
  - `cos(g_shape, g_pre) = +0.114933` (`10.4×` stronger than `subspace-signal/2`'s `cos(g_sig, g_pre) = +0.011014`), lifting `cos(g_prop, g_pre) = +0.063399` $\implies$ `lambda_pre = 2.790115`.
  - **Independent 3-way simultaneous descent check** for $g_{\text{total}} = g_{\text{amp}} + \lambda_{\text{shape}} g_{\text{shape}} + \lambda_{\text{pre}} g_{\text{pre}}$ (checking even the slightly negative `cos(g_amp, g_pre) = -0.010333`):
    - $\langle g_{\text{amp}}, g_{\text{total}} \rangle = 1184.63 + 427.69 - 20.20 = +1592.12 > 0$,
    - $\langle g_{\text{shape}}, g_{\text{total}} \rangle > 0$ (all three terms positive),
    - $\langle g_{\text{pre}}, g_{\text{total}} \rangle = 73.27 + 1155.73 = +1229.00 > 0$.
    All three loss components descend simultaneously at Generation 0.
- **Weighting parity at reference:** Because $w_p = 1 / (R M \cdot \text{mult}(i_p))$ satisfies $\sum_{p: i_p = i} w_p = 1/(RM)$, $q_m(T^{\text{ref}}) = q_m^{\text{ref}}$ identically whenever the current trace equals the reference trace, even under non-uniform DTW multiplicities.

---

## 4. Non-Blocking Advisories

1. **Nonlinear `log(q_m / q_m^ref)` curvature & `1/r_m` scaling near $q_m \to 0$ under retained $\eta = 0.26989$:**
   - Along a proportional contraction $s(\alpha) = s_0(1 - c\alpha)$, $e_m(\alpha) = e_0 + \log(1 - c\alpha)$ is strictly concave ($e_m'' = -c^2 < 0$), so Gauss-Newton omits $2 e_m e_m'' = -2 e_m c^2 < 0$ and predicts $\alpha_{\text{GN}} = e_0 / c$. At Stock Gen 0, $\max_m e_m = 1.7189$ (merge 45), so $\eta \max_m e_m = 0.464 < 1$ (safe against single-step sign overshoot, further damped by `L_shape` and linear `L_pre` curvature). However, if any merge ever spiked above $e_m > 1/\eta \approx 3.70$, a single step could overshoot $s = 0$.
   - When a merge dips below $r_m^{\text{ref}}$ ($e_m < 0$) while neighbors stay above, `L_amp`'s gradient is cleanly zero and signed $e_m$ in `L_shape` pulls $r_m$ back up toward its neighbors by pushing $s_{p,m}$ radially outward along $\text{sign}(s_{p,m})$ with gradient scale $\propto 1/r_m$. Near $r_m \to 0$, Gauss-Newton curvature $\|q\|^2 \propto 1/r_m^2$ automatically shrinks $\alpha_{\text{GN}}$ (self-damping), and `L_shape` brakes fast-dropping layers before collapse. Because $q_m$ is symmetric in $\pm s$ around $\alpha$ (same as `subspace-signal/2`), monitor `e_merges`, `applied_length`, `changed_values`, and `triangle_flips` closely at Steps 0–1.
2. **Single-witness Reference floor $q_m^{\text{ref}}$ (`expanded-004-h1`) vs 30-correct-witness cohort variance:**
   - $q_m^{\text{ref}}$ measures the single coordinate reference's RMS deviation from the 30-correct centroid $\alpha$, introducing single-witness merge variance (e.g., `e_20 = 0.526` vs `e_43 = 1.697`, `e_45 = 1.719`). Purely computational and strictly positive on all 105 merges, so valid for Stage A; worth comparing against cohort `v_c_g` in a follow-up if single-merge floor noise matters.
3. **Minor metric naming & parity strictness in `proportional_ratio.py`:**
   - `proportional_ratio.py:384` names `sqrt(l_shape_raw)` as `shape_roughness_105`, which equals `shape_roughness_70` under `shape_mode='mat70_only'` because `l_shape_raw` only sums the 69 `mat70` edges. Compute true 104-edge roughness for `shape_roughness_105` or rename to `shape_roughness_active`.
   - `proportional_ratio.py:451` checks `math.isclose(total, declared, rel_tol=1e-12, abs_tol=1e-15)` rather than exact equality `total != declared` (`full_loss_maps.py:149`, `subspace_signal.py:944`). Tighten or document if 1-ULP difference is ever expected.
4. **CPU integration test gap (`test_proportional_ratio.py`):**
   - Add one CPU integration test exercising `full_loss_maps.write_local`, `render_loss_views`, `correspondence_changes`, `response_comparison` (with changed DTW `pairs`), `subspace_signal.render_subspace_cell_overlay`, `prechoice_trace_objective.check_calibration`, and `run.source_files()` so all five blockers above remain regression-tested.
5. **Minor hygiene / scope notes:**
   - `proportional_ratio_driver.py:57` leaves `self.best_step = None` unused (unlike `subspace_trace_driver.py`).
   - Patching `app.full_loss_maps.build_loss_maps` inside `acquire_with_proportional` bypasses `capture.py`'s `computation.map` hook (same behavior as `subspace_trace_driver.py`; `native.measure` and `computation.loss_maps` still emit all summary fields).
   - `proportional_ratio_experiment.py` currently supports pristine-stock Stage A only (not same-loss Stage B continuations).
   - `run.py:433` compares `outside` (`e_m > 0.0` count) computed on GPU (`weight_gradient`) vs CPU (`measurement`); only a merge within ~`1e-15` of `e_m == 0.0` could ever trigger a 1-count boundary discrepancy.

---

## 5. Verdict & Exact Checklist to Flip to YES

**Verdict: NO** — do **not** launch Stage A until the following 5 concrete items are completed and re-verified:

1. **Fix `proportional_ratio_experiment.py:75-78`:** Add `subspace_trace_experiment` (`sub_exp`) and `subspace_trace_driver` (`sub_exp.sub_driver`) to `cfg['sources']` so `run.py:748-750` (`run.bind`) passes.
2. **Fix `proportional_ratio.py:455-498` (`build_proportional_loss_maps`):**
   - Populate `reference_position_merge_loss`, `current_position_merge_loss`, `reference_position_block_loss`, `current_position_block_loss` (unblocks `render_loss_views` at Step 0).
   - Populate `arrays['radius']` of shape `(len(index), expected_merges)` (unblocks `correspondence_changes` at Step 1).
   - Make `arrays['reference_radius']` a fixed `(rows, expected_merges)` array invariant across generations (unblocks `response_comparison` and `correspondence_changes` at Step 1 when `pairs` changes).
3. **Add a CPU integration test in `test_proportional_ratio.py`** covering `render_loss_views`, `correspondence_changes`, `response_comparison` (with changed monotonic `pairs`), `render_subspace_cell_overlay`, `check_calibration`, and `run.source_files()`.
4. **Run clean Gen-0 calibration v3** with the finalized `proportional_ratio*.py` files (including `lambda_pre=pre_cone['lambda_balanced']` at `proportional_ratio_calibrate.py:225`) to seal a verified `gradient-calibration.json` + `policy.json` (`exit_code = 0`, `policy != null`).
5. **Run `verify_round2.py` and `proportional_ratio_experiment.py check`** on the prepared Stage A declaration (and brief the independent reviewer for quick delta sign-off on the updated hashes).

---

## 6. Round 2 Re-Verification (November 25, 2026, ~01:10 AM CT)

- **Round 2 Verdict:** **NO (1 remaining 1-line blocker in `proportional_ratio_experiment.py:459` found during the `wp-box-track` / `wp_training.declared_script` audit; all 5 Round-1 blockers and Advisories 3–5 are verified FIXED).**
- **Note on calibration v3:** Fixing `proportional_ratio_experiment.py:459` does **not** invalidate `proportional-ratio-stock-calibration-v3` (calibration v3 neither imports nor binds `proportional_ratio_experiment.py`). Once that single token (`'run-direct',`) is removed from line 459 (matching `subspace_trace_experiment.py:572`), Stage A can be prepared, checked, and launched after a quick hash check.

### Exact Round 2 SHA-256 Inventory (Updated Files & Sealed Calibration v3)

| File | SHA-256 |
|---|---|
| `code/signal-trace/pipeline/weight_edit/proportional_ratio.py` | `323d8711d050d59ced13047c3947ec8d8c5a87858331177d6f4d3e69e89b88d8` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_driver.py` | `3e17e409b09c474a443e76ffe20298c92e28804bc052bd2f23cf1059763efa9b` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_calibrate.py` | `c524b6ed359dd5ba4be4ab14ead564d5e39e3475d7eb3aa39b16b02212bc08f8` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_experiment.py` | `af22928b80ef2534f6af31e91cff342e547436182d7fa2a32c7c0b28f3040eaf` |
| `code/signal-trace/pipeline/weight_edit/test_proportional_ratio.py` | `4a39150a321791a1ca722d814ae9435a89b28340eb8611f2f20e35431d7b6e40` |
| `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration-v3/declaration.json` | `5f83e072a702358e7fb0cd5e595509b6eae318aaf9fc9df9a03e966e67d74cf5` |
| `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration-v3/gradient-calibration.json` | `90ab970ef4bfd45a7db17d7476790347178ac7fe3cb30cc2eff90ca87e1bdf8d` |
| `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration-v3/policy.json` | `6795fbc1dc9959a18d0a2e9f7ca2bead50dd06263c3d23619c3dffa693a6a90a` |
| `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration-v3/result.json` | `6b964e857fa86c4d28e2aaacefd25768d9b5f47b2b40e99a7cc54a1a36e05622` |

### Round 1 Blockers & Advisories Status

1. **Blocker 1 (`run.source_files()` coverage): VERIFIED FIXED.** Dry-run `prepare()` + `check()` on CPU against live v3 policy succeeded (`storage_ready = True`), and `run.source_files() missing from declaration['implementation']` returned `[]`.
2. **Blocker 2 (`render_loss_views` block/merge loss arrays): VERIFIED FIXED.** `reference_position_merge_loss`, `current_position_merge_loss`, `reference_position_block_loss`, and `current_position_block_loss` are populated in `build_proportional_loss_maps` and pass `full_loss_maps.render_loss_views`.
3. **Blocker 3 (`arrays['radius']` for `correspondence_changes`): VERIFIED FIXED.** Populated as `(len(index), expected_merges)` and passes `full_loss_maps.correspondence_changes`.
4. **Blocker 4 (`arrays['reference_radius']` invariant shape `(rows, expected_merges)`): VERIFIED FIXED.** Broadcast from `reference._ref_rms` to fixed `(rows, expected_merges)` float64 (with `rho` stored separately); passes `full_loss_maps.response_comparison` and `correspondence_changes` across changed monotonic DTW pairs (`per_merge_native_aggregation_roundoff['fresh_native_loss'] == 0.0`).
5. **Blocker 5 (Sealed Gen-0 calibration v3): VERIFIED FIXED.** `proportional-ratio-stock-calibration-v3` completed cleanly (`session_end status="FINISHED"`), sealing `gradient-calibration.json` (`lambda_shape = 15.597078297007144`, `lambda_pre = 2.7901152180531867`, bit-exact with v1/v2), `policy.json` (passing `prechoice.Objective.from_binding(..., calibration_mode=False)`), and `result.json`.
6. **Advisories 3–5: VERIFIED FIXED.** `shape_roughness_105` now computes independent 105-merge roughness (`0.205245` vs `shape_roughness_70 = 0.169140` at Stock Gen 0); canonical objective parity tightened to exact equality (`if total != declared:`); unused `self.best_step` removed from `proportional_ratio_driver.py`; `test_proportional_ratio.py` passes **7/7 test methods** on CPU (`2.89 s`, including `test_full_loss_maps_pipeline_with_changed_pairs_render_and_source_binding`); `git status -uno` confirms zero sealed Paper 1 files modified; `verify_round2.py` reports `round-2 verifier: no drift`.

### MLflow Observability Audit (`tools/box-image/TRACING.md` & `wp_training.py`)

- **Stored v3 events (`observability/events.jsonl`): PASS.** Uses `format: "weight-patterns-observability/1"`, `organization: "research-operations/1"`, stable operation names (`state.restore`, `model.load`, `calibration.baseline`, `native.capture`, `native.measure`, `calibration.gradients`), explicit `phase` / `trace_level`, `declaration_sha256`, `original_model_sha256`, `reference_sha256`, `subspace_artifact_sha256`, scalar `output.*` attributes on `native.measure`, zero raw arrays/text, clean `session_end status="FINISHED"`.
- **Declaration `observability` block & `archive.py` publication contract: PASS.** `proportional_ratio_experiment.py:199-211, 315-324` properly binds `entrypoint`, `sources` (including `proportional_ratio_experiment.py` in both `observability.sources` and `implementation`), `context_fields`, and `additional_metrics` (all `proportional_ratio.METRICS` and `subspace_signal.METRICS`), and `loss-maps.json` satisfies every invariant in `records/development/2026-11-17-final-experiment/archive.py:70-77`.
- **NEW BLOCKER 6 — `proportional_ratio_experiment.py:459` passes 4 argv elements instead of 3 to `os.execve`, breaking `wp_training.declared_script`!**
  - **Where:** `code/signal-trace/pipeline/weight_edit/proportional_ratio_experiment.py:458-459` vs `tools/box-image/bin/wp_training.py:105-111` (and `subspace_trace_experiment.py:572`).
  - **Cause:** Line 458's comment explicitly intends a 3-arg direct-script `os.execve`, but line 459 passes **4** arguments:
    ```python
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), 'run-direct', str(run)], env)
    ```
    In `tools/box-image/bin/wp_training.py:107-109`:
    ```python
    if len(args) != 3 or args[1].startswith('-'):
        return None
    path = Path(args[2])
    ```
    Because `len(args) == 4` and `args[2] == 'run-direct'`, `wp_training.declared_script` returns `None`, so `wp-box-track` will **not** detect the live Stage A process (`process.status` becomes `UNKNOWN`, repeating the exact `subspace-trace-stock-stage-a` v1 failure that `subspace-trace-stock-stage-a-v2` had to fix!).
  - **Exact 1-line fix:** Change `proportional_ratio_experiment.py:459` to match `subspace_trace_experiment.py:572`:
    ```python
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), str(run)], env)
    ```
    This dispatches cleanly via line 463 (`if len(sys.argv) == 2 and Path(sys.argv[1]).is_absolute(): execute(Path(sys.argv[1]))`) and satisfies `wp_training.declared_script` (`len(args) == 3`, `Path(args[2]) == run`, `entrypoint == observability['entrypoint']`).

---

## 7. Round 3 Final Sign-Off (November 25, 2026, 01:13 AM CT)

- **Final Verdict for Bounded 11-Update Stage A from Pristine Stock:** **YES**
- **Blocker 6 Verified Fixed:** Confirmed `code/signal-trace/pipeline/weight_edit/proportional_ratio_experiment.py:459` now executes the exact 3-arg direct-script call:
  ```python
  os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), str(run)], env)
  ```
  matching `subspace_trace_experiment.py:572` and `tools/box-image/bin/wp_training.py:105-134` (`declared_script`).
- **Verification Results:**
  - `test_proportional_ratio.py`: **7/7 PASS** on CPU (`2.695 s`).
  - `verify_round2.py`: **`round-2 verifier: no drift`** (exit 0).
  - `git status -uno`: only `studies/04-round-2-overlap/ROUND-2.md` modified among tracked files; **zero sealed Paper 1 files modified**.
  - `proportional-ratio-stock-calibration-v3` remains bit-exact and valid (does not import or bind `proportional_ratio_experiment.py`).

### Final Approved SHA-256 Bindings (Stage A Ready)

| File | SHA-256 |
|---|---|
| `code/signal-trace/pipeline/weight_edit/proportional_ratio.py` | `323d8711d050d59ced13047c3947ec8d8c5a87858331177d6f4d3e69e89b88d8` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_driver.py` | `3e17e409b09c474a443e76ffe20298c92e28804bc052bd2f23cf1059763efa9b` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_calibrate.py` | `c524b6ed359dd5ba4be4ab14ead564d5e39e3475d7eb3aa39b16b02212bc08f8` |
| `code/signal-trace/pipeline/weight_edit/proportional_ratio_experiment.py` | `842a53b0221718fa9ce79a6ee87b7260ab87f326c33ef043d4b40989239107ac` |
| `code/signal-trace/pipeline/weight_edit/test_proportional_ratio.py` | `4a39150a321791a1ca722d814ae9435a89b28340eb8611f2f20e35431d7b6e40` |
| `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration-v3/gradient-calibration.json` | `90ab970ef4bfd45a7db17d7476790347178ac7fe3cb30cc2eff90ca87e1bdf8d` |
| `studies/04-round-2-overlap/runs/proportional-ratio-stock-calibration-v3/policy.json` | `6795fbc1dc9959a18d0a2e9f7ca2bead50dd06263c3d23619c3dffa693a6a90a` |

*(Non-blocking monitoring reminders for Stage A: watch Step 0–1 `applied_length`, `changed_values`, `e_merges`, `triangle_flips`, `shape_roughness_70`, and read-only `L_O_rms` under the concave `log(q_m / q_m^ref)` residual with retained `eta = 0.26989`.)*


