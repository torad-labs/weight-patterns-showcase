# Independent Whole-Build & Peer Review: `subspace-signal/2` Implementation, Frozen Artifact, Calibration, and Stage A Launcher

**Date:** 2026-11-24 (CT)
**Reviewers:**
- Independent review subagent (`7a638e14-9308-4243-b0e7-55ca79cc042c`), briefed with `STATE.md`, `studies/04-round-2-overlap/round-2-method.json`, and all four required source papers read directly (`reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `reports/how-the-trace-derived-edit-works.pdf`, `reports/how-the-path-edit-works.pdf`, `reports/Iterative_Learning_from_Computational_Traces.docx`).
- Peer reviewer Carbon (`peer-session-ref`, *Loss oscillation and divergence points*).

## Reviewed Source Versions (SHA-256)
- `code/signal-trace/pipeline/weight_edit/subspace_signal.py` — `1837f65ccb853f1749aa1b179d2ed9505186011c0a5a3e09ed8f3a48a2abfd7e`
- `code/signal-trace/pipeline/weight_edit/subspace_trace_driver.py` — `4c85f21285ce3ea464f186842b79289d714417ecd164e758ac683d17201e2b35`
- `code/signal-trace/pipeline/weight_edit/subspace_trace_experiment.py` — `222b3be7964531c631f01ba750e40b6e3ac2a4bb54aae3b02eba624fdd58646d`
- `code/signal-trace/pipeline/weight_edit/subspace_trace_calibrate.py` — `8bc2c365556b25fc0c72c9e322764faad00c4a068cf648e694ae8bb5371c9b2d`
- `code/signal-trace/pipeline/weight_edit/test_subspace_signal.py` — `8effb5f8cc8405d9a1f4aecca9e6587dd5a0277b60fcce6b166577dfb86fcdd3`
- Frozen artifact `studies/04-round-2-overlap/runs/subspace-signal-target-original/artifact/metadata.json` — `93b5ee5d8d7592b97acf85b76c88dada4b885bf26ab0a79b1e6864ce42b5955f`
- Frozen Stock reference-aligned turns `studies/04-round-2-overlap/runs/subspace-signal-target-original/artifact/stock_ref_aligned_turns.f32.npy` — `73e03d9dd387e50a6a5110b8aa07b22b9b7883add5e27c727e8335f84949244a`

## Summary of Findings & Fixes Verified

1. **Core `subspace-signal/2` objective & `SubspaceTrainingHook` (the independent reviewer Round 1 → fixed in `045c6fdc`):**
   - Verified unbanded two-group signal objective `L_sig` (`rho_sum = max(1 - (C_gap + v_pool_g)/||g||^2, 0)`, `rho[:172, :] = 0` under full `R = 560` weights, `rho[312, 61] = 0` handed off exclusively to `L_pre`) aligns with `round-2-method.json` (`current_objective`: no tolerance band, pure computational trace comparison).
   - Fixed Blocker 1 (`render_cell_overlay` crash on scalar `(P, 1)` residuals) via `render_subspace_cell_overlay` + hooked `render_cell_overlay` dispatch.
   - Fixed High 2 (`RegionalDriftWatchdog`) by renaming to `stock_ref_aligned_turns` with strict shape check, sequential row-major disk-memmapped evaluation (`_fast_reorth_f64` two-pass GS + Cholesky with QR fallback, `POSIX_FADV_DONTNEED`).

2. **Frozen artifact & launcher `subspace_trace_experiment.py` (the independent reviewer Round 2 `YES — READY TO COMMIT` + Carbon `APPROVE WITH 5 TARGETED REFINEMENTS` → landed in `063e045f`):**
   - Verified `14/14` bit-exact `correspondence.json` parity, `11,901 / 58,800` active cells (`K_c = 14, K_w = 13`, full `(64 J, 40 J)` family excluded), `max_orth_err = 2.22e-15`, `max_loo_orth_err = 2.66e-15`, Heading 2 `max_rho = 0.3941`.
   - Fixed the independent reviewer Round 2 Blockers 1 & 2 (`load_readonly_sphere_chance` handling both `.npy` and JSON tolerance bindings; `make_subspace_reference_loader` passing `reference_sha256` and checking `original['trace']` + `loss_identity` parity).
   - Landed all 5 Carbon refinements (`L_sig(s>0)` / `L_sig(s<0)` + `(312, 61)` alignment diagnostics, explicit Stage B continuation guard, `stock_ref_aligned_turns` watchdog, `step0_preview` + `rolling_best`, and `subspace_artifact` calibration parity check).
   - Real in-memory dry-run against `joint-pristine-stock-origin` + `subspace-signal-target-original` passed.

3. **Gen-0 calibration `subspace_trace_calibrate.py` (independent review → 3 fixes landed in `a14d9f87`):**
   - Fixed silent `null` in `subspace_signal_readonly` by binding `loop/0/subspace-diagnostics.json` and recording `maps.summary`.
   - Added strict STE-graph vs. native `L_sig` origin parity assertion (`rel_tol=1e-9, abs_tol=1e-15`, exact `outside` count).
   - Added `loss_version_transition` endpoint checks, used-directory fast-fail, and strict `cal_doc.get('subspace_artifact') == recorded['artifact_metadata']` enforcement in `subspace_trace_experiment.py`.

## Verification Status
- `pipeline.weight_edit.test_subspace_signal`: **8/8 OK**.
- `code/signal-trace/pipeline/research_guard/verify_round2.py`: **no drift**.
- **Verdict:** Approved for Gen-0 gradient calibration and bounded 11-update Stage A execution from pristine stock (`joint-pristine-stock-origin`).
