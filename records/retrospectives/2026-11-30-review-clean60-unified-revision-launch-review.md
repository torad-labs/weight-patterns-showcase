# Independent Whole-Build Launch Review: `io-influence-path-clean60-unified-revision`

**Date:** November 30, 2026  
**Reviewer:** Independent review subagent (`1d3fb96c-ee5b-4c77-94de-e49f413a3229`, strictly read-only)  
**Base Commit:** `b0f95619b1ed` (`research/trace-inverse-repair`), plus post-review Blocking Fix #1 & #2 delta  
**Final Launch Verdict:** **YES** for launching `studies/04-round-2-overlap/runs/io-influence-path-clean60-unified-revision` on local RTX 5080 (GPU 0).

---

## Scope & Authority

Independent read-only audit of the complete build and prospective declaration against:
- Current Research Goal, Canonical Active Method & Anti-Drift Lock, and Four Research Constants (`AGENTS.md`, `STATE.md`, `journal/2026-11-26-approximation-not-correction.md`, `studies/04-round-2-overlap/round-2-method.json`, `studies/04-round-2-overlap/ROUND-2.md`),
- Prior synthetic-only review (`records/retrospectives/2026-11-30-review-lean-spec-simulator-review.md`) and per-answer stop-rule specification (`records/development/2026-11-29-per-answer-trace-stop/stop-rule.md`), and
- Historical mathematical provenance only (not current algorithm specification — Marcos, November 28, 2026): `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `reports/how-the-trace-derived-edit-works.pdf`, `reports/how-the-path-edit-works.pdf`, and `reports/Iterative_Learning_from_Computational_Traces.docx`.

---

## Verified Source Versions (12-hex SHA-256)

| File | Initial Review | Final Signed Delta |
|---|---|---|
| `AGENTS.md` | `8df24096e1be` | unchanged |
| `STATE.md` | `117bdc2473af` | unchanged |
| `journal/2026-11-26-approximation-not-correction.md` | `d02c8f7be9af` | unchanged |
| `studies/04-round-2-overlap/round-2-method.json` | `b6d78b1d6f4d` | unchanged |
| `records/retrospectives/2026-11-30-review-lean-spec-simulator-review.md` | `c2bf188b67d4` | unchanged |
| `records/development/2026-11-29-per-answer-trace-stop/stop-rule.md` | `b13c691d3397` | unchanged |
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `fac9522cd256` | unchanged |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `265389b7f8b5` | `ef2f60019367` |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | — | `affc710817f8` |
| `code/signal-trace/pipeline/weight_edit/io_influence_ops.py` | `3661dada48a3` | unchanged |
| `code/signal-trace/pipeline/weight_edit/training_state_client.py` | `d8d2547c0605` | unchanged |
| `code/signal-trace/pipeline/weight_edit/trace_simulator.py` | `f7ef3ff2a7fe` | unchanged |
| `code/signal-trace/pipeline/weight_edit/test_trace_simulator.py` | `9b525f8bd63c` | unchanged |
| `code/signal-trace/pipeline/research_guard/purity_guard.py` | `b1e8d0af463a` | unchanged |
| `code/signal-trace/pipeline/research_guard/lean_spec.py` | `1d51b1bf35ba` | unchanged |
| `spec/lean/ComputationalTraining.lean` | `c5dddafb59a5` | unchanged |
| `code/signal-trace/pipeline/observability/instrumentation.py` | `3e121b25e44f` | unchanged |
| `code/signal-trace/pipeline/observability/__main__.py` | `780f75f2c987` | unchanged |
| `code/signal-trace/pipeline/observability/recorder.py` | `a332e2596a7e` | unchanged |
| `code/signal-trace/pipeline/native_records/run_declaration.py` | `0ace65e3f783` | unchanged |
| `tools/observability/trace_representation_server.py` | `8d0ae068e0d1` | unchanged |
| `studies/04-round-2-overlap/runs/io-influence-path-clean60-unified-revision/declaration.json` (pre-`accepted: true`) | `344c837889db` | `ddb169658939` |

---

## Pre-Launch Empirical & Guard Checks Executed by the independent reviewer

- **`purity_guard.py --strict`:** CLEAN (`0` violations, `0` exceptions; active + transitive `pipeline.*` scan).
- **`lean_spec.py`:** Compiled cleanly (`28` named theorems kernel-audited via `#print axioms`, `0 sorry`).
- **`verify_round2.py`:** `no drift`.
- **`pipeline.observability.__main__.validate_spec`:** OK (`0` SHA mismatches across `implementation`, `measurement`, `program`, and `observability.sources`; `0` missing inputs).
- **Reused local Stock Half-0 baseline (`runs/io-influence-path-clean60-multipass/baseline`):** `_resolve_reused_stock_half0_baseline` verified `140/140` `.f32` SHA-256 digests + `index.json` (`a86589f27f14`).
- **Real `Clean-60-v2` Stock Half-0 localization & spread sweep:**
  - `loc_full`: `tau = 0.259451`, `266/14,768` active steps, `15/15` W traces, `n_units = 45`.
  - `loc_f0`: `24/7,943`, `7/8` W traces, `n_units = 23`; `loc_f1`: `63/6,825`, `7/7` W traces, `n_units = 21`.
  - All `69 × 3 = 207` `(matrix, fold)` step-level clean LOO spreads finite and strictly positive (`S_T ∈ [3.77e-4, 4.23e-1]`, `S_L ∈ [2.15e-6, 1.41e-2]`, full `w_para / w_perp ∈ [2.44× (34f), 309.39× (2a)]`).
  - Step 0 `unified_revision` summary: `j_total = j_active = 0.760102`, `j_stay = 0.0`, `mean_distance_to_correct_answer_trace = 3.750480` (matching declaration to 6 decimals), `diverging_blocks_count = 66`, `wrong_answers_with_support = 15`, `protected_traces_preserved = True`.
- **Worst-case `12288×1536`, `N = 19,932` (`34f` scale) RTX 5080 GPU 0 `refine_io(..., w=w)` stress check:**
  - Completed cleanly in `46.8s` (`331` CG steps, `2` restarts including post-first-step preconditioner refresh, `ended = 'trial does not lower the installed BF16 objective at rounding resolution'`), peak VRAM `9.88 GiB` allocated / `11.39 GiB` reserved out of `15.56 GiB` free.

---

## Blocking Findings & Resolution

1. **Blocking Finding 1 (RESOLVED) — `run_experiment` skipped unseen Half-1 `failures_only` checks for `objective_mode="unified_revision"`:**
   - Extracted `_collect_unseen_half1_failures` in `io_influence_experiment.py:2642-2714` and changed line 2849's guard from `== 'localized'` to `in core.LOCALIZED_COHORT_MODES`, so non-positive localized closure, non-positive word-conditioned permutation selectivity, and `right_step_rms >= active_wrong_step_rms` are all enforced in `result.json['failures_only']` for `unified_revision`.
   - Updated `_build_result_prose` (`io_influence_experiment.py:2620-2621`) to include `localized_unshrunk_donor={unshrunk}` for `unified_revision`.
   - Added and verified regression test `TestIOInfluencePath.test_unified_revision_unseen_failures_and_result_prose` (`affc710817f8`, `OK`).

2. **Blocking Finding 2 (RESOLVED) — Pre-launch `declaration.json` corrections & SHA re-binding:**
   - Corrected `would_weaken_it` matrix dimensions to actual Gemma 4 E2B shapes (`2048×1536 / 4096×1536` `attn_output` including `34a`, `6144×1536 / 12288×1536` `ffn_down` including `34f`).
   - Corrected `parameters.ridge_exp_limit.derivation` line citation from `io_influence_path.py:48` to `io_influence_path.py:53`.
   - Refreshed all SHA-256 bindings (`ef2f60019367` / `affc710817f8`) and bound this review into `whole_build_review` (`accepted: true`).

---

## Non-Blocking Findings & Explicit Scope Caveats

1. **MLflow `solver.candidate.*` resetting step axis (`instrumentation.py:268-273`):** Candidate metrics emit `step = index` (`0, 1, ...`) to the same parent MLflow run across matrices and revisions; raw records in `observability/events.jsonl` preserve `training_step`, `pass_idx`, `matrix`, and `ridge_exp`, and `Recorder` is strictly isolated from solver/stop logic.
2. **Minor `unified_revision` diagnostic leftovers:** `_make_unified_revision_problem` sets `gc_gain = 0.0` in `build.jsonl` even though `w_para = 1/S_L` is active; `build_iterative_localized_passes` loads unused `cur_turn`/`cur_gain` (~245 MiB transient GPU memory) on revisions `>= 2`; `edit.json`/`result.json` still echo `localized_stay_terms=true` and `localized_live_differential=false`.
3. **Local disk headroom (`61 GiB` free on `/`):** Peak disk usage during this run is ~`34–35 GiB` (`3 × 8.7 GiB` GGUFs mid-revision + `8.57 GiB` eval arrays, or `34.15 GiB` during final `evaluate_identical_tokens`), fitting with ~26 GiB margin; avoid concurrent bulk writes on `/`.
4. **Socket-streaming launch flag:** `python -m pipeline.observability run io-influence-experiment <run>` does not forward CLI `--state-socket`; set `WP_TRACE_SOCKET=unix:///tmp/weight-patterns-trace-state.sock` in the environment (or invoke `io_influence_experiment.py` directly, which self-instruments `IO_INFLUENCE_TARGETS`).
5. **Explicit scientific scope caveats:**
   - Reused Stock Half-0 baseline proves manifest-verified 140-file SHA-256 integrity (`independent_reproduction=False`), not an independent fresh Half-0 re-capture.
   - `background_anchor_source` is omitted for clean 1-variable comparison against Runs A/B1/B2/C (`background_preservation_measured=False`); ordinary-prompt spillover remains an unmeasured post-run diagnostic.
   - Objective and stop signal are distinct measurements: `unified_revision` minimizes trajectory-unit residuals scaled by per-step clean LOO spread `(S_T, S_L)`, whereas `evaluate_wrong_to_correct_trace_stop_signal` gates on per-answer clean LOO resolution and preservation budgets and tracks `mean_distance_to_correct_answer_trace` in `S_T_loc, S_L_loc` units.
   - Lean 4 theorems (exact rationals) and the 5-block nonlinear simulator do not establish real-model convergence, wall-time bounds, or held-out repair on Gemma 4 E2B `Clean-60-v2`; this run is the empirical test.
