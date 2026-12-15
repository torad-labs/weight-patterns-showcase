# The independent reviewer Whole-Build Review — Zero-Disk-Spill `_RetainedPreview` (Round 2: PASS)

**Date:** 2026-11-24 (CT)  
**Reviewer:** The independent reviewer Whole-Build Reviewer subagent (`3c61f2e4-cdd6-4ec3-9ac7-1a66bdbf60f3`, strictly read-only)  
**Source:** Worktree `refs/heads/torad/fix-retain-preview-zero-spill-c25d1f` applied atop `ff85006b` (`research/trace-inverse-repair`)  
**Prior the independent reviewer baseline:** `records/retrospectives/2026-11-23-review-speedup-build-review.md` (`19ebbfac`)  
**Verdict:** **YES** — Approved for merging and cutting over from `prechoice-trace-stock-stage-a-cont2` to `prechoice-trace-stock-stage-a-cont3` (**0 BLOCKER, 0 HIGH, 0 MEDIUM, 0 LOW/NIT remaining**).

---

## 1. Primary Research Documents Read Directly

1. `STATE.md` (hypothesis, current learning goal, active lineage state, sealed-data & Fable 5.2 rules)
2. `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf`
3. `reports/how-the-trace-derived-edit-works.pdf`
4. `reports/how-the-path-edit-works.pdf`
5. `reports/Iterative_Learning_from_Computational_Traces.docx`

---

## 2. Exact Reviewed File SHA-256 Hashes

| File | SHA-256 |
|---|---|
| `code/signal-trace/pipeline/weight_edit/full_state.py` | `43d68625db63eabb71ed96573daa4120adfd1f08ab31b8ea3f8bd8534a7ad750` |
| `records/development/2026-11-17-final-experiment/run.py` | `642181ba553a42fc38538e91cbabd68f15c164dcd4ca50a51b8a3546e44d2a83` |
| `records/development/2026-11-17-final-experiment/operations.json` | `0c26d3e88ab0e285e4af011c14e1db18a6221cb4ebd4f61da461d462a1449d5f` |
| `code/signal-trace/tests/test_speedup_state_math.py` | `3bf6d5d0236ccee7337ea6a971437a524186c70f4ae1bcc7676006c302108807` |
| `code/signal-trace/tests/test_runner_speedups.py` | `35b0d921585384e934aa2ac1a91132908d9673be09dd587b4062bfc390d65f15` |

---

## 3. Audit & Resolution Summary

- **Zero NVMe Spill & Peak RAM Envelope — PASS:** Eliminates the `7.51 GB/step` ext4 `TemporaryFile` write/readback and double 7.51 GB SHA-256 in `FullState._RetainedPreview`. Pairs 1-for-1 `direction[name]` release with in-RAM F32 remainder retention and demand-paged `_sparse_zeros` (`MADV_NOHUGEPAGE`, verified `+1.8 MiB` RSS vs `64 MiB` dense alloc), maintaining `~0 GB` net peak RAM increase over steady-state `direction`.
- **0-ULP Bit-Exactness — PASS:** `_bf16_round_u4` vs `a2.to_bf16` verified 0 diffs across all IEEE-754 edge patterns + 500,000 random `uint32` values; tiled `accumulate()` (`WORKERS=1` vs `8`), `run.py:preview()` (`displacement`, `cast_error`, `changed`, `norm`, `remainder_norm`, parallel `_sha256_hex`, `+0.0 <-> -0.0` flips), and `install_previewed()` match unretained `install()` bit-for-bit.
- **Round 1 HIGH Finding Resolved (`group_disk_state.Remainders`):** `full_state.py` now checks `type(self.remainders) is dict` and `_owns_ram(existing)` (walking `.base` to root ownership), verified across a 3-step `group_disk_state.page_state` reproducer (`store.size` and `store.addresses` strictly constant) and covered by `test_retained_preview_reuses_paged_remainders_in_place_without_store_growth`.
- **Round 1 LOW/NIT Findings Resolved:** `getattr(mmap, 'MADV_NOHUGEPAGE', 15)` in `run.py:285`, deduplicated `_build_patch` helper in `full_state.py`, explicit read-only `Chunk.remainder` docstring note, and exact `operations.json` byte parity with `capture.operation_inventory()`.
- **Verification:** `61/61` CPU speedup/runner/graph/disk-state tests + `24/24` `test_full_state` + `verify_round2.check_forbidden` clean (`[]`), followed by full main-checkout `tests.test_prechoice_trace_loop` and `verify_round2.py` (`no drift`).
