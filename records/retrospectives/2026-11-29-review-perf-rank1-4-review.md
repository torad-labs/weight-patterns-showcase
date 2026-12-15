# The independent reviewer Whole-Build Review & Certification: Rank 1–4 Bit-Exact Performance Optimizations, November 29, 2026

## Verdict: **YES** (Round 2 Re-Audit — 0 Blockers, 0 Open Findings)

All four modified production modules (`export_stream_traces.py`, `io_influence_ops.py`, `io_influence_experiment.py`, `io_influence_path.py`) and the new qualification test suite (`test_io_influence_perf_parity.py`) on top of `89e85e52a6623a288514ecc1aa2f4ea7c45b8ab8` are **CERTIFIED** for commit and deployment.

- **Reviewer:** Independent review subagent (`28443ee5-0743-4c05-9645-ac920e837136`)
- **Grounding:** `AGENTS.md`, `STATE.md` (`Canonical Active Method & Anti-Drift Lock`: `io-influence-path/6` + `Clean-60-v2`), `journal/2026-11-26-approximation-not-correction.md`, `studies/04-round-2-overlap/round-2-method.json`, the independent reviewer Astra 6.2's performance audit qualification contract (`records/development/2026-11-29-solver-performance-audit/README.md`), and historical mathematical provenance papers (`reports/how-the-path-edit-works.pdf` Eqs. 4–8, `fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `how-the-trace-derived-edit-works.pdf`, `Iterative_Learning_from_Computational_Traces.docx`).

## Summary of Certified Optimizations (Ranks 1–4, 100% Bit-Exact)

1. **Rank 1 — Native Block Row Reader & Preallocated Assembly (`export_stream_traces.py`, `io_influence_ops.py`):**
   - Replaced per-position `np.take(..., axis).ravel('F')` + `np.stack` + `np.concatenate` (`~2V` peak RAM) with record-level raw `uint32` block views (`_record_block_u4`) and maximal contiguous-run direct copies into one preallocated C-order `<f4` output buffer (`copy_positions_into` + `passed()`), cutting peak assembly memory in half and speeding up `(1536, 256)` end-to-end file mmap extraction from `106.51 ms` to `1.04 ms` (`102.4×`), with exact `uint32` bit-equality including `-0.0`, subnormals, infinities, and distinct NaN payloads.
2. **Rank 4 — Host Copy Elimination & Prefix-Only Localization Reads (`io_influence_experiment.py`):**
   - Added `_read_turn_prefix` (validating full-file byte alignment and expected total row count before reading only answer rows), removed redundant `.copy()` calls on owned `np.fromfile` arrays (`≥ 5.92 GiB` avoided over 70 visits), and sequenced fold localization cubes (`t_f0 -> del t_f0 -> t_f1`) with zero cross-fold leakage.
3. **Ranks 2 & 3 — Per-Fit Solver Caching & Grouped CUDA Scalar Transfers (`io_influence_path.py`, `io_influence_ops.py`):**
   - Cached per-(fold, basis-generation, exact ridge) denominator `values[:, None] * out_values[None, :] + ridge` using exact division (`closed_with_denom`, never reciprocal multiplication; released before restart `build_preconditioner`), reused `dir_sq`, reused fold-static zero-start objective/gradient (`_build_zero_state`) across CV candidates with exact IEEE-754 `-0.0` / `> FLT_MAX` guards, lazily cached active-only immutable target slices (`_loc_slices`), reused accepted-trial live residuals (`_eval_fast_with_cache` + `live_cache` checked by `prob` and `merge` identity), and batched independent 0-D FP64 GPU scalar transfers (`_sync_scalars`) preserving identical Python FP64 addition order.

## Round-1 Blockers & Hardening Notes Closed and Re-Verified in Round 2

- **Test Blocker 1 — CLOSED (`test_io_influence_perf_parity.py`):** Strong-signal fixture ensures `G > 2C` for both Turn and Gain across all four modes (A, B1, B2, C) with explicit assertions `w_perp > 0`, `w_para > 0`, and `steps > 0` (non-vacuous Mode B1).
- **Test Blocker 2 — CLOSED (`test_io_influence_perf_parity.py`):** Honest, explicit qualification bounds (`eval_fast` vs FP64-on-merge `≤ 1e-8`, FP32 grad `< 5e-7`, FP32 JVP `< 1e-7`, plus `0`-ULP cached-vs-uncached identity), full end-to-end `solve_matrix_bf16` coverage (`A`, `A_bg`, `B1`, `B2`, `C`, `C_bg`, `0a`, zero-support, rejected CV, determinism, exact column-major BF16 bytes), and Rank 1 edge cases (`1D`, `3D axis=2`, within-record duplicate & conflicting NaN payloads, negative/OOB `dst_indices`, empty `members` pre-validation, exception cleanup, non-aliased duplicate `wanted`).
- **All 4 Production Hardening Notes — CLOSED:** Tightened `zero_state` ridge guard (`copysign > 0` and `<= FLT_MAX`), immediate `cache*`/`denom` release + `'prob'` identity check + active-only `_loc_slices` + deferred `full_merge`, pre-`observe` empty-members validation and guaranteed `cases.unlink()` in `passed()`, and explicit `0 <= dst < out.shape[0]` bounds checking in `copy_positions_into`.

## Independent Verification & Parity Evidence

- **Differential bit-exact audit vs `git show 89e85e52a:...`:** **0 ULP / 100% bit-identical** across Rank 1 (`1D–4D`, all axes, IEEE-754 specials, conflicts), Rank 4 (`_read_turn_prefix`, dropped `.copy()`, sequential fold cubes), and Rank 2/3 across **21 end-to-end `solve_matrix_bf16` scenarios** (`214` halvings, `549` restarts) + `-0.0` / `1e40` edge ridges.
- **GPU 0 (`RTX 5080`, TF32 off) parity & speedup benchmark (`bench_parity.py compare`):** **6/6 BIT-EXACT** column-major BF16 SHA-256 matches vs unmodified `89e85e52a` across `A_small` (`1.42×`), `B1_small` (`1.18×`), `B2_small` (`1,195` steps, `12` restarts, `1.14×`), `C_small` (`1.29×`), `A_wide_ffn` (`1.08×`), and `C_wide_ffn` (`1,821` steps, `2` restarts, `85.644s → 79.114s`, `1.08×`).
- **Suites & Guards:**
  - `purity_guard.py --strict`: **CLEAN — 0 violations, 0 exceptions**
  - `verify_round2.py`: **no drift**
  - `test_io_influence_perf_parity`: **6/6 OK** (both CPU and GPU 0)
  - `test_io_influence_path`: **50/50 OK** (CPU `uv` env; `49/50` in the independent reviewer's alternate host env due to unrelated `pydantic_core`/`mlflow` mismatch)
  - `test_export_stream_traces` (`4/4`), `test_round2_verifier` (`15/15`), `test_purity_guard` (`8/8`), `test_splice_path_stream` (`3/3`): **ALL OK**.

## Certified Source Digests

- `268526b4ec00d4d043faa3f4d3f30a0b8669f6c0242db924e77bd5d265201a0d`  `code/signal-trace/pipeline/acquisition/export_stream_traces.py`
- `3661dada48a372d437c1524778ed44fdf59392b50a04327eef527fc4e2092a08`  `code/signal-trace/pipeline/weight_edit/io_influence_ops.py`
- `e3f747aac46556a6b45f7c3a98a6a0684cbb5d721e607e8afaa4292cfe2e8b71`  `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py`
- `49c3fb9ff496d920c031d564d96b7b81d6fcd19fa1bd5da8bf6845b90cf94ff7`  `code/signal-trace/pipeline/weight_edit/io_influence_path.py`
- `e68cab5819d2212f4ae3d8dcd1b56f2d7ace68d8b2b37583a65503cb15b41854`  `code/signal-trace/pipeline/weight_edit/test_io_influence_perf_parity.py`
- `872543fd472ad1164b6195b22f74ca894ad721709f06e1db1b9a63f9ccafb8d7`  `code/signal-trace/pipeline/research_guard/purity_guard.py`
