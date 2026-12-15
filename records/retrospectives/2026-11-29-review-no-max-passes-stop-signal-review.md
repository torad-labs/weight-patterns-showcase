# The independent reviewer Whole-Build Review: `max_passes` Removal, `wrong_trace_approximated_correct_trace` Stop Signal & Four Research Constants Lock, November 29, 2026

## Verdict: **YES** (Round 2 Re-Audit — 0 Remaining Blockers)

All modified implementation, guard, test, and lock files are **CERTIFIED** for commit and execution.

- **Reviewer:** Independent review subagent (`8648f0ca-9f7d-4dd1-b3e9-8848611a6494`)
- **Authority & Canonical Active Method:** `AGENTS.md` (Four Research Constants + Anti-Drift Lock), `STATE.md` (`92` lines, `<= 150` cap), `journal/2026-11-26-approximation-not-correction.md`, `studies/04-round-2-overlap/round-2-method.json` (`io-influence-path/6` + `Clean-60-v2`).
- **Historical provenance ONLY (not current algorithm specification — Marcos, November 28, 2026):** `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `reports/how-the-trace-derived-edit-works.pdf`, `reports/how-the-path-edit-works.pdf`, `reports/Iterative_Learning_from_Computational_Traces.docx`.

## Round-1 Blockers & Notes Closed and Verified in Round 2

1. **Blocker 1 — CLOSED (`purity_guard.py`, `test_purity_guard.py`):**
   - Added `'monotone_j_loc'` and `'stay_ceiling_j_loc'` alongside `'max_passes'` and `'reached_max_passes'` in `FORBIDDEN_STRING_SUBSTRINGS`.
   - Made forbidden-substring scanning case-insensitive across `FunctionDef.name`, `AsyncFunctionDef.name`, `ClassDef.name`, `Import`/`ImportFrom` (`module`, `alias.name`, `alias.asname`), `Name.id`, `arg.arg`, `keyword.arg`, `Attribute.attr`, and non-docstring/non-exempt `Constant(str)`.
   - All 14 adversarial bypass cases (`MAX_PASSES`, `def check_max_passes`, `async def enforce_MAX_PASSES`, `class Max_Passes_Holder`, `import math as max_passes`, `from math import sin as MAX_PASSES`, `"REACHED_MAX_PASSES"`, `"stay_ceiling_j_loc"`, `"monotone_j_loc"`, and lowercase variants) are caught.
2. **Blocker 2 — CLOSED (`io_influence_experiment.py`):**
   - `result.json['failures_only']` now checks the selected `best_pass` checkpoint (`best_ph` from `pass_history`) rather than the rejected last executed step (`final_stop_signal`).
   - `improved_over_stock_j_loc` is computed honestly as `bool(best_pass > 0 and best_j_loc < stock_j_val)` rather than aliasing `improved_over_original_wrong_trace`.
3. **Blocker 3 — CLOSED (`io_influence_path.py`, `io_influence_experiment.py`, `test_io_influence_path.py`):**
   - `block_has_significant_wrong_correct_divergence` includes both turn and gain (`initial_turn > 2.0 or initial_gain > 2.0`), capturing gain-only diverging blocks such as `Clean-60-v2` block `34a`.
   - `remaining_group_gap_over_correct_resolution` takes the max over whichever channels diverged (`turn`, `gain`), making `inside_correct_trace_resolution` identically `remaining_group_gap_over_correct_resolution <= 1.0`, and `max_diverging_remaining_gap_over_correct_resolution` aggregates both channels consistently.
   - Gain-only diverging blocks judge `closer_to_correct_than_wrong_trace` on combined directional+radial distance rather than a non-diverging turn channel.
   - `true_distance_closed_fraction` is consistently combined turn+gain across per-matrix outputs, `path-profile.json`, `median_true_distance_closed_fraction`, `mean_true_distance_closed_fraction`, and `stop_signal['true_distance_closed_fraction']`, with turn-only separated as `true_turn_distance_closed_fraction`.
4. **Non-Blocking Observation #2 — CLOSED (`io_influence_experiment.py`, `test_io_influence_path.py`):**
   - `_select_builder_mode` rejects retired/unknown `stopping_mode` values even when `iterative` is omitted, and rejects conflicting `iterative=False` + canonical `stopping_mode` with `ValueError`.

## Independent Verification Results

- `python3 code/signal-trace/pipeline/research_guard/purity_guard.py --strict`: **EXIT 0 (`CLEAN — 0 violations, 0 exceptions`, 27 transitive `pipeline.*` modules verified)**
- `python3 code/signal-trace/pipeline/research_guard/verify_round2.py`: **EXIT 0 (`round-2 verifier: no drift`)**
- Unit tests (`<home>/envs/ml/bin/python`):
  - `test_purity_guard.py`: **8/8 OK**
  - `test_io_influence_path.py`: **49/49 OK on CPU** (`57/57` combined with `test_purity_guard.py`, excluding pre-existing `<home>/envs/ml` `typing_extensions.Sentinel` `mlflow` import mismatch in `test_wp_trace_export_contract_tags`; `48/50` on GPU 0 due to that same `mlflow` env mismatch + pre-existing `9.86e-6` float32 GPU rounding on `582.0768` in untouched `test_localized_live_differential_shared_shift_cancellation_and_parity`).
  - `test_io_influence_perf_parity.py`: **6/6 OK** on GPU 0.

## Reviewed Source SHA-256 Digests

- `2281e5bbaec3821faefcfa3ac27dbb3946334464c516ed2843e1af289a9dd670`  `AGENTS.md`
- `1432174b052b85ab7db2e8c77b12693f93bf4d167ef6a790aed8fbf97c8ac837`  `STATE.md`
- `da23b52dead096c6e7095eb52ac24bf58c2949e2016f86bcfe236cb6a3220876`  `code/signal-trace/pipeline/weight_edit/io_influence_path.py`
- `ada436c401ecf6cdd179b2d361ba8bb48e30e7ad4efb5b506fa9ae0c39afdab4`  `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py`
- `3661dada48a372d437c1524778ed44fdf59392b50a04327eef527fc4e2092a08`  `code/signal-trace/pipeline/weight_edit/io_influence_ops.py`
- `b1e8d0af463a57f5a2ef1e4db169bc4fbdfd844b9422b21474794a00a34f4907`  `code/signal-trace/pipeline/research_guard/purity_guard.py`
- `d16a5354f3cfda5c653da6f65dbad80d934e5bcbb4d19631553e2b34a1fcfeb1`  `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py`
- `abb69e96dad85d0144ce0995fbc68b7eede0c5957fc35f5589234a40a779c239`  `code/signal-trace/pipeline/research_guard/test_purity_guard.py`
