# The independent reviewer Whole-Build Review — Commit `19ebbfac` (`research/trace-inverse-repair`)

**Date:** 2026-11-23 (CT)  
**Reviewer:** The independent reviewer Whole-Build Reviewer subagent (`de024f72-b378-4839-9f85-56d686858432`, strictly read-only)  
**Reviewed commit (`HEAD`):** `19ebbfac91e1cd26415b4ba4b35eeb8812aeddee` (`research/trace-inverse-repair`)  
**Prior baselines compared:** `3791a9e67723e5c1df36ff14e8ed8bcf57e4d2a1` and prior independently approved prechoice build `3d74753e8c0cce477c7596abaa79d4ac6b0b43f6`  
**Verdict:** **YES** — Approved for GPU 0 live parity verification and prospective `prechoice-trace-stock-stage-a-cont2` declaration (**0 BLOCKER, 0 HIGH, 0 MEDIUM, 4 LOW/informational notes**).

> **Research caveat:** Passing CPU-only unit suites and synthetic 35-block fixtures are engineering checks, not a research result and not a substitute for the live GPU 0 parity check on real Gemma 4 E2B tensors before `cont2` launches.

---

## 1. Primary Documents & Equations Read Directly

1. `STATE.md` (hypothesis, current learning goal, active lineage state, sealed-data and Fable 5.2 rules)
2. `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` (Edits A–D, §5 equations, §7–9)
3. `reports/how-the-trace-derived-edit-works.pdf` (§4 turn $T = h'/|h'| - h/|h|$ across 105 merges, §5 fixed target $D_f$, §7–8 linearized cache chain, BF16 rounding, conditional probe vs natural generation)
4. `reports/how-the-path-edit-works.pdf` (§4 Eqs. 1–3 gap $G_{pk}$, chance $C_{pk}$, shared part $\sigma_{pk}$; §5 Eqs. 4–8 state-after-merge, exact operator $A_r$, objective $L(\Delta W)$, local quadratic step $\alpha$; §6–8)
5. `reports/Iterative_Learning_from_Computational_Traces.docx` (Steps 1–5 repeated update procedure, fixed reference + refreshed trajectories + unmatched-event policy, Step 4 differentiation through editable layers)
6. `journal/2026-11-07-clarifications.md`, `journal/2026-11-16-loss-improvement-goal.md`, `journal/2026-11-16-direct-computational-update.md`

---

## 2. Exact SHA-256 Hashes of Reviewed Source Files (`19ebbfac`)

| File | SHA-256 |
|---|---|
| `code/signal-trace/pipeline/weight_edit/full_state.py` | `e76f4a8d349a350a992806be6b0bd3be9a5a6e0034f1e3324a87bf5eff6e2833` |
| `code/signal-trace/pipeline/weight_edit/full_parameters.py` | `816c8a49fb88c856bb26d4e781317e134efff9e4d54ba841985e37fb5e5dbfa9` |
| `code/signal-trace/pipeline/weight_edit/full_graph.py` | `6034d43c1f0c7c02e8d3df6323d2f634103c69ce98bc8fcf4d76c4018b2adb14` |
| `code/signal-trace/pipeline/weight_edit/trace_response.py` | `1d15a6791e8a2e987828524300fc726faf1f5d3a549f4ee82f61e38bd1da9fd4` |
| `code/signal-trace/pipeline/weight_edit/model_trace_response.py` | `58cdd167b0cb1e5b7307d239e955f798ed5d0b4373f0be784edab0a944faeff2` |
| `code/signal-trace/pipeline/weight_edit/native_graph.py` | `956e42c0fcf9911cec36a512aa77061094eaf944bccaa693e15c11c07128c11a` |
| `code/signal-trace/pipeline/weight_edit/native_key_anchor.py` | `33d59ec1be43685de220150e290cd3c36ed771f85922f210d3b19609cd19ca00` |
| `code/signal-trace/pipeline/weight_edit/native_key_driver.py` | `360a210ed312f51e3021f67f6e8de7ddf0209d3db91ffc1cff0b67a17dedaae4` |
| `code/signal-trace/pipeline/weight_edit/turn_pair.py` | `0606ae5f1c7d0fe63c82729162a10541753befea4e492d1497247db1008e6f85` |
| `code/signal-trace/pipeline/weight_edit/vector_chance.py` | `02efc72a73d0cb0ce22e85e9a5c8159696d23e9cadebbbff011552ac5ecaf50f` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_objective.py` | `17451f5c8a0850045e4371e9b49c93d47b04ca8e78a18ab72ffacc1a7f2fb1ec` |
| `code/signal-trace/pipeline/weight_edit/prechoice_trace_driver.py` | `b41bfe2788468cb74aecb1233a81987c6472dd5876c5c834f0638474c8ec9963` |
| `code/signal-trace/pipeline/weight_edit/final_experiment.py` | `f0a1c5da4f71ac0e5c22fa9dab50ed7569e5dcea14563dd0fef64e50564263f8` |
| `code/signal-trace/pipeline/weight_edit/cpu_workers.py` | `6de7a9036e5b899c1dd4af392c6a8c537d6e409b4fefd93307f9b0a939b11a97` |
| `records/development/2026-11-17-final-experiment/run.py` | `2cb17ee83690e01edf02240086f94d9ff5ba19bed5dd30870b7d7717ef9c14ee` |
| `records/development/2026-11-17-final-experiment/capture.py` | `7c48b7693d4bb82b81ead8f4216b42d8c18f9129e13fade3f6a550abbb824f78` |
| `records/development/2026-11-17-final-experiment/operations.json` | `9e27a6a82f4ffa07dc4251aeba4bcaf7525a28bc43ebd57a94c14475cb779999` |
| `records/development/2026-11-17-final-experiment/archive.py` | `0ad499355d89167868674073d53c932f1fa6636c2fedac32a64979aca82fdd8d` |
| `code/signal-trace/pipeline/observability/recorder.py` | `a332e2596a7e31df8f595e20b26981b3df7c4c9ea4fa70cb761a5bbf26207f64` |
| `code/signal-trace/pipeline/research_guard/archive_inputs.py` | `3dea3d3aede80d004451e60408718e9fe5d6ef43f5c3686a9393e8184131edf2` |
| `records/development/2026-11-17-capture-context/archive_inputs.py` | `3dea3d3aede80d004451e60408718e9fe5d6ef43f5c3686a9393e8184131edf2` |
| `studies/04-round-2-overlap/runs/vector-chance-loss-rise-diagnosis/empirical-eta-continuation/consumed_trace_archive.py` | `a5cf7ca111d94feb3c6c446e2249846d63110087c891d4418e53afc69c042705` |
| `tools/torad-research/src/cli.ts` | `a3ef41ddb943ced7dd712488717aece417a8152e6cfe29bce0aebfc5430a670d` |
| `tools/torad-research/src/bucket.ts` | `71b3a8a1c4afdd0c8e09c2d75c82e80d5cbd8bad0d5c78774362b8be2041b6ad` |
| `tools/observability/live_monitor.py` | `5308428f50ea9dc4c1de78b0d7270fc755e320fad93b0755db15fa6fcae98345` |

---

## 3. Audit Results Across All 6 Dimensions

1. **Full Trace & Correspondence — PASS:** `turn_pair.py` / `vector_chance.py` confine `row_threads` strictly to row-independent CPU F64 `[events, 1536]` operations and restore 1-thread execution before every `[pairs]` scalar sum and backward pass (`KNOWN.md:33`). Single-pass `stream.jsonl` decode in `run.py:call_geometry` preserves all legacy validation checks via thread-safe `FunctionType` cloning and binds `Kcur_pos-*` rows via exact-path `ContextVar`. No token, prompt-identity, or textual-position shortcuts exist.
2. **Reference, Loss & Carried Ledger — PASS:** Fixed reference (`load_reference`), `carried_ledger.py`, `prechoice_trace_experiment.py`, and `prechoice_trace_driver.py` are mathematically unchanged from independently approved `3d74753e`. `precomputed_turns` reuse is identity-bound (`cached[0] is native`) and bitwise identical to fresh F64 row normalization. `final_experiment.py:178-190` binds new runtime helpers (`cpu_workers.py`) into `declaration.json`.
3. **Inverse Update (VJP + 2× JVP + Response-Derived Step Length) — PASS:** Parallel post-VJP grad norm checks aliasing, runs canonical 1-thread F64 sum-of-squares per tensor, and accumulates in canonical order via `math.fsum`. `verify_finite=False` + `skip_zero_tangents=True` (`_positive_zero` bit test preserving `-0.0`) still validates all primal weights on load/accumulate, all directions before JVP, and all residual primals, tangents, moments, and step lengths. `_LayerPrefetch` uses two pinned host banks with `events[slot].synchronize()`, `caller.wait_event(event)`, `record_stream(caller)`, one-use `ready.pop(name)`, and `clear()` on exit/weight-sync.
4. **Weight Installation & FP32 Remainder State — PASS:** Tiled multithreaded `accumulate()` preserves exact F64 recurrence, GGML RNE + subnormal-flush BF16 encoding, and single-call `np.einsum` receipt reduction. `retain_preview` + `sync_unchanged=False` + `install_previewed` verifies `(model_identity, iteration, _remainder_revision)`, every remainder SHA-256, every changed span's live `source_digest` and `endpoint_digest`, and readback after `_write_changed`; `working-state.json.native-writes.jsonl` is preserved on abort and unlinked on clean `finish()`.
5. **Regeneration, Stopping & Async R2 Archival — PASS:** 1-slot overlapped background archival targets only Step $k-1$'s consumed streams, joins before Step $k+1$'s install and in `finally`, drains synchronously at `evaluation_boundary` (preserving `Training.evaluation()` `SIGUSR1`), nests `reclaim.free` inside `storage.archive_consumed` (valid `wp_trace_export.complete_tree`), avoids `os.environ` mutation, and keeps full-byte SHA-256 remote verification with `RANGES_IN_FLIGHT=8` and single-HEAD size enforcement.
6. **Observability & Governance — PASS:** Default `detail_hooks=False` + buffered `Recorder` flush keep all phase/product spans and metrics flushing live. `tools/observability/live_monitor.py` is strictly read-only, refuses `reserved-40b` before any syscall and after `realpath`, refuses binary suffixes, never supplies loss or closure, and keeps computational trace/ledger signals separate from display-only answer text.

---

## 4. Findings (0 BLOCKER, 0 HIGH, 0 MEDIUM, 4 LOW)

- **LOW-1 (`prechoice_trace_objective.py:288-293`):** `precomputed_turns` checks `len`, `shape`, `device.type == 'cpu'` but relies on `run.py:483` for `float64`/finite guarantee.
- **LOW-2 (`run.py:831-832`, `consumed_trace_archive.py:261-267`):** Pre-existing `SIGUSR1` during publication wait saves a complete resumable checkpoint with `exit_code=1` and retains local streams; `SIGUSR1` during Step $k \ge 2$ `propose()` exits cleanly (`exit_code=0`) leaving an uninstalled `proposal.json`.
- **LOW-3 (`full_parameters.py:243-312`, GPU 0 parity prerequisite):** `_LayerPrefetch` pinned 2-bank CUDA DMA and live `row_threads` must pass a live GPU 0 bitwise/0-ULP parity check on Gemma 4 E2B tensors before launching `cont2`.
- **LOW-4 (`tools/observability/live_monitor.py:1280-1281`, `capture.py:442`):** Single-cell `charge_equals_last_measured_loss` check fits `cont2` (would expand per-cell for future multi-cell runs); pre-existing `capture.py:442` appends duplicate target names on `hook()`.

---

## 5. Verification Executed During Review (CPU-Only)

- `verify_round2.py`: `round-2 verifier: no drift`
- `test_*speedup*.py`: `38/38 OK`
- `test_*prechoice*.py`: `7/7 OK`
- `tools/observability/test_live_monitor.py`: `31/31 OK`
- `tools/torad-research` `bun test`: `66/66 pass` (`1,175` assertions)
