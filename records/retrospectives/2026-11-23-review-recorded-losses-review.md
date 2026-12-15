# The independent reviewer Review — November 22 `recorded_losses` Gate Change (`6b0950cd` / `aaa89ac8`)

Recorded November 23, 2026 (CT). Independent review subagent (`c39aa0e3-f55a-49a1-b4ac-46a82a500941`), strictly read-only, given `STATE.md`, `round-2-method.json`, and all four research papers read in full including equations.

**Verdict: `YES`** (source-bound; 0 blocking findings, 6 non-blocking hardening/clarity notes).

## 1. Mandatory Reading & Reviewed Sources

- All four documents read directly including equations:
  1. `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf`
  2. `reports/how-the-trace-derived-edit-works.pdf`
  3. `reports/how-the-path-edit-works.pdf`
  4. `reports/Iterative_Learning_from_Computational_Traces.docx` (full XML text + embedded formula images)
- Reviewed commit: `6b0950cde45880ef9b9749e1f71b4a1f727f2b82` (`6b0950cd`), unchanged at `aaa89ac814ac6cc86c5c69959395f2416a5a86d3`; pre-deletion reference commit `7640dc022f780ef7650297f5d327e59641480c49`.
- Reviewed file SHA-256s:
  - `code/signal-trace/pipeline/research_guard/recorded_losses.py`: `72de39d95abcea528470875cb24e3bec92ad6022ff5e902bf90d34007a86292d`
  - `code/signal-trace/pipeline/research_guard/verify_round2.py`: `282d5fae4e50342084362a0f269e4e3c0c4b1ce4cb5eb0c597ce7631fc38db31`
  - `code/signal-trace/pipeline/research_guard/input_archives.py`: `29c2bc3c018a63a15a140596d026077b8698980e47fcafeb89b1ef1c3c108c60`
  - `code/signal-trace/pipeline/research_guard/storage_archives.py`: `ed9186fd1d5898ad9b29aa980188ae4e31613a16d5644b675c96b000eb00df12`
  - `code/signal-trace/pipeline/native_records/run_declaration.py`: `0ace65e3f78322a5a52aa21ce515fe2624f4e6d30156934ea51315a8db2a6ffa`
  - `code/signal-trace/tests/test_recorded_losses.py`: `56dcb2c27ed6a8015748518613af5fdac0c072ad45f001bf1d4f0d1b0c235acc`
  - `studies/04-round-2-overlap/round-2-method.json`: `6d456542b788d5b166c3b3002e5bf79572fca3fed300c8ce37c4144c0dab74c7`
  - `records/maintenance-runs/2026-11-19-evening-studies-deletion/recorded-losses.json`: `ef5a677ab0b62e3a2722325f0f0729858295059894592e009ac983e2f9c8b850`

## 2. Verified Invariants

- **Zero weakening of method or new-run gates:** Only top-level `recorded_losses` was added to `round-2-method.json`. Any new run, edited declaration, or new/modified archive record receives zero excusal. `target_source`, `parameters.*.measured_from`, `outputs`, sealed prefixes (`reserved-40b`), and `no-fit` rules remain strictly enforced.
- **Exact binding audit:** All 63 paths in `recorded-losses.json` (15 owning runs, 0 `null` hashes, 160 declaration-input edges + 37 archive-record `provenance.written` edges = 197 exact violations without the list) match commit `7640dc02` byte-for-byte. Exactly 31 of 226 runs are blocked from native execution (`28` declared + `3` paired evaluations).
- **Verification runs:** `verify_round2.py` exits 0 (`no drift`); 116 guard tests pass; `mutation_check_recorded_losses.py` reports 0 unnoticed mutations across all 9 mutations; the 4 torch-dependent guard test modules (`test_rented_solve_bundle`, `test_vector_recovery`, `test_working_capture`, `test_final_experiment`) pass locally via `uv` (`torch 2.15.0+cu132`, 29/29 with `test_common_prefix_training`).

## 3. Non-Blocking Hardening Notes

1. `run_declaration.py:31`: resolve `path` before deriving `own = resolved.parent.name` and only set `own` when `resolved.parent.parent == (ROOT / method['runs_root']).resolve()`.
2. `recorded_losses.py:216–219`: `named_in` could additionally check `runs_root`-relative / `studies`-relative path strings in custom fields (0 occurrences across all 226 current declarations).
3. `recorded_losses.py:185–194`: `strings()` traverses dict values only, not dict keys (0 occurrences across all 226 current declarations).
4. `storage_archives.py:107–110, 141–154, 237`: `held_sources` excuses any bound missing provenance source (all 37 real entries are strictly `written`); catches `FileNotFoundError` (fails closed on `NotADirectoryError`).
5. `input_archives.py:494`: `registry()` drops `recorded_losses.load()` diagnostics (`verify_round2.py` and `check_native_run` always surface them).
6. `recorded_losses.py:65–71, 87, 113`: minor hygiene on `sealed_prefixes()` fallback, `names_to_hashes()` rejecting `.`/`..`/`\`, and `method['runs_root'].rstrip('/') + '/'`.
