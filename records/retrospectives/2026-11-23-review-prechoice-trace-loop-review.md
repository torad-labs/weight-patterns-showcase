# The independent reviewer Whole-Build Review: Whole-Trace + Corroborated Pre-Choice Descent + Carried-Loss Learner

- **Date:** November 23, 2026 (CT)
- **Reviewer:** Independent review subagent (`a578ded4-317d-46da-a673-69cee95bdb21`)
- **Final Verdict:** **`YES`** (complete 8-file build, host `libgomp` bitwise-parity engine qualification, and GPU 0 generation-0 calibration cleared for declaring and launching Stage A `prechoice-trace-stock-stage-a`; scientific claims remain contingent on actual native measurements, not passing fixtures)
- **Governing Documents Read Directly (including equations):**
  - `STATE.md` (hypothesis, current learning goal, operational rules)
  - `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf`
  - `reports/how-the-trace-derived-edit-works.pdf`
  - `reports/how-the-path-edit-works.pdf`
  - `reports/Iterative_Learning_from_Computational_Traces.docx`

## Reviewed Source Versions (Exact SHA-256 Verified on Disk)

| File | SHA-256 |
|---|---|
| `code/signal-trace/pipeline/weight_edit/carried_ledger.py` | `ce872a10dcab0353697e98e4c68fa411e8935210a8f368ab66003ad0f109cc4d` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_objective.py` | `0b4a040bc806b5d8f9fd9ede1a001d65ca17b1dd1d42da98ef94cc1e708e48e3` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_driver.py` | `0d4acc567df08cc9645fb30f8061174a4af366a098c33a9c7c7c1a694899a03a` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_experiment.py` | `e4ecdf7b2df45214d18f8d83e208c2d16b24f672975683e579ddec121d888b61` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_calibrate.py` | `984e3ba853d2690e0f1e61ee6eda601f5c6a7c0c7fe39471e866b407a2efc34e` |
| `code/signal-trace/pipeline/weight_edit/final_experiment.py` | `0a5e105db69187ab93398ba45c730edd48d58301a8edeea250c9bbbe8eefbd25` |
| `code/signal-trace/pipeline/weight_edit/native_key_experiment.py` | `66a9901d3f5a6065a670e1bc26f13f838541acf40becdb4ad69656ba99f9c463` |
| `code/signal-trace/tests/test_prechoice_trace_loop.py` | `925dfd5825f288d419fcb7b9ce73a600b5565e3960a06f857024f9976dfcb7c4` |
| `records/maintenance-runs/2026-11-23-libgomp-16-2-engine-qualification/qualification.json` | `7fb269c9bcb78ad461b4b89ec2d4cca7634a6d8be058b54b6b5e17e8253b24b0` |
| `studies/04-round-2-overlap/runs/prechoice-trace-stock-calibration/gradient-calibration.json` | `026d2ea1beaa0ff98b52d4c352cfeec0ea101c35d707012ce75910d30cd2a7e1` |
| `studies/04-round-2-overlap/runs/prechoice-trace-stock-calibration/policy.json` | `c98b65193d5e7e2180bcaf9d494270663cc09e40dc259055028e8440633d1dbc` |

## Architectural & Mathematical Audit Summary

1. **Trace, Correspondence, Reference, and Tolerance:** Preserves the fixed original 105-merge reference (`vector-chance-original/reference.json`) and original immutable radii `tau = sqrt(2*C)` for `L_trace`, with no token-identity or prompt-text judge. Pre-choice descent `L_pre` is active in the differentiated residual only when both the frozen landmark operation matcher and native full-trace DTW correspondence corroborate the pre-choice event at FFN20 (reference position 312, merge 61).
2. **Carried-Loss Invariant (`CarriedLedger`):** Reproduces `records/development/2026-11-22-joint-loss-recheck/recheck.py` to `<= 1e-15` across all 18 historical lineage revisions. Unmatched cells retain their last measured weighted squared loss in `L_carried` so correspondence loss can never lower the monitored objective.
3. **Dual-Descent Cone Calibration (`calibrate_gradients`, `check_calibration`):** Measures exact 538-tensor gradients `g_trace` and `g_pre` at generation 0 (capturing the smaller `g_pre` first to halve peak host RAM), checks `cos(g_trace, g_pre)` consistency and strict simultaneous first-order descent (`dot_tr > 0` and `dot_pre > 0`), and sets `lambda_pre = ||g_trace||_2 / ||g_pre||_2` (balanced bisector). Live GPU 0 calibration measured `||g_trace||^2 = 1.959639e-04`, `||g_pre||^2 = 414.223832`, `cos = -0.020316`, `lambda_min = 1.397358e-05`, `lambda_max = 3.385582e-02`, `lambda_pre = 6.878131e-04`, `admissible = True`.
4. **Host `libgomp` Bitwise-Parity Engine Qualification (`verify_engine`):** Strictly opt-in via `--engine-qualification`; verifies exact SHA-256 of `qualification.json`, `base_reading == native_reading`, `bitwise_equal is True`, exact byte-equality of all five research libraries (`libggml-base.so.0`, `libggml-cpu.so.0`, `libggml-cuda.so.0`, `libggml.so.0`, `libllama.so.0`), exact `observe-stream-workers` binary and settings, exact host `libgomp.so.1` hash (`16.2.0-3ubuntu1`), and exact qualified composite digests without modifying `run.py`.
5. **Weight Installation, Regeneration, and Stopping:** Uses the existing complete 538-tensor VJP/JVP response-scaled native BF16 update with exact FP32 rounding remainders and native-K-anchored finite forecasts, regenerating freshly from the installed native model every iteration and exiting cleanly at the record-derived 11-update evaluation boundary with `carried-ledger.json` bound.

## Blockers Found and Resolved Across Review Passes

- **B1 (Resolved):** Prospective source-binding refresh (`refresh_implementation=True` opt-in on `final_experiment.prepare` / `native_key_experiment.prepare` without mutating historical declarations) plus explicit `RUNTIME_HELPER_RECORDS` coverage verified against `app.source_files()` (`missing = []` including post-`capture.py`/`archive.py` load).
- **B2 (Resolved):** Continuation support via `CarriedLedger.last_generation` + `CarriedLedger.resume_baseline()` preserving prior carried charges at restored generation 0 with strictly monotonic cumulative generations `last_generation + local_step`, auto-inheritance of `prior/loop/<gen>/carried-ledger.json` on `MODE` continuations, and `measurement == start_fresh` validation.
- **B3 (Resolved):** Lazy `retired_admission` import inside `if declaration.get('retired_input_admission'):` in `prechoice_trace_driver.execute()` and strict `training_members == [config['member']]` validation in `prepare()` and `check()`.
- **C1 (Resolved):** Added `retired_admission.bind(app, declaration)` plus `program` and `implementation` source verification before `app.load_inputs(declaration)` in `prechoice_trace_calibrate.py`.
- **C2 (Resolved):** Guarded `policy.json` creation/validation behind `if cal['admissible']:` in `prechoice_trace_calibrate.py` so inadmissible calibrations still cleanly persist `gradient-calibration.json` and `result.json`.

## Verification Evidence

- `verify_round2.py`: `round-2 verifier: no drift` (exit 0).
- Unit tests (`tests/test_prechoice_trace_loop.py` 7/7 OK; full 50-test suite across `test_prechoice_trace_loop`, `test_final_experiment`, `test_common_prefix_training`, `test_recorded_losses`, `test_round2_verifier` OK).
- Live GPU 0 generation-0 calibration (`studies/04-round-2-overlap/runs/prechoice-trace-stock-calibration/gradient-calibration.json`) verified consistent with `policy.json`.

## Non-Blocking Notes

- **Two-sided `L_pre` target vs reference projection:** `theta* = -0.137064` sits `0.107468` short of `expanded-004-h1` (`-0.244532`). Once projection crosses `theta*` toward `-0.2445`, `L_pre` opposes further leftward motion along the axis; inspect signed projection directly in late-run trajectories.
- **Calibration metric prefix:** `prechoice_trace_calibrate.py` writes `calibration.*` metrics to `Recorder`, which filters metric prefixes to `native`/`solver`/`proposal`/`ops`/`reference`; all calibration numbers are preserved verbatim in `gradient-calibration.json` and `result.json`, and spans (`state.restore`, `model.load`, `calibration.baseline`, `calibration.gradients`) plus `native.objective` are recorded in `observability/events.jsonl`.
