# Independent Whole-Build Pre-Launch Review — Phase VI (`postbank-lowrank-rotational-receiver-hub`, `postbank-rotational-hub/1`)

**Date:** December 15, 2026 (CT)
**Reviewer:** Independent non-Anthropic whole-build review subagent (Gemini; 3-round adversarial audit; strictly read-only, zero reads/stats/walks on `reserved-40b` or `reserved-40-original`).
**Launch Verdict:** **YES — APPROVED FOR PHASE VI NATIVE LAUNCH (0 BLOCKING DEFECTS)**

All **5** Round-1 blocking defects (**B1–B5**), **B5-residual** from Round 2, and both advisories (**A1–A2**) were resolved and verified against code, Lean proofs, real-scale BF16 simulator, unit tests (`29/29` green), `verify_round2.py` (`no drift`), `purity_guard.py --strict` (`0` violations), and `all_lean_specs.py` (`39` files / `454` declarations / `12` witnesses).

---

## 1. Verified Source & Declaration SHA-256 Bindings (`0` Mismatches)

| File | Line Range | Verified SHA-256 |
|---|---|---|
| `studies/04-round-2-overlap/runs/postbank-lowrank-rotational-receiver-hub/declaration.json` *(pre-review binding)* | `L1–L556` | `b20bee06c97df552b5067b131a8c45f408b1a3cd78d65706079d3fb6e25bbe7e` |
| `spec/lean/LowRankReceiverRotations.lean` | `L1–L394` | `383315d18cc0be99a269e3156320428a7b9918db3b29bd5c01e85a4f2409d004` |
| `spec/lean/MixedWidthHubAndRotationGate.lean` | `L1–L80` | `c1b9fff3c1a45323d82479853421da93b7f8e2657fdc626ada17ea821375094d` |
| `spec/lean/lean_inventory.json` | `L1–L158` | `198e8fa0a787208b5d1de9d9daae33ca56d31bd2609107d11d95fcd392984263` |
| `code/signal-trace/pipeline/research_guard/all_lean_specs.py` | `L1–L237` | `23727ca948552e0e648be5b38854978011d22fcf39c9358dd6a64cbbd21c8d8f` |
| `code/signal-trace/pipeline/weight_edit/postbank_receiver_hub.py` | `L1–L633` | `f4e00765c2f3935256c7d97ce44e7a8dd998afbc700f0c3304e57c90d8e06f93` |
| `code/signal-trace/pipeline/weight_edit/postbank_rotational_experiment.py` | `L1–L1989` | `19c6f07310507ed33d8869419f261c3c9f4c9169a2556aa7b9c48b1208de63f0` |
| `code/signal-trace/pipeline/weight_edit/test_postbank_receiver_hub.py` | `L1–L365` | `33559c21c374a90d6bd350ba8e13731687e6a22a6e9b274b93e6bff707a13716` |
| `code/signal-trace/pipeline/research_guard/purity_guard.py` | `L1–L560` | `d73c8c5abe7ef15f7820b1830cc52dbe41b86533a0b3be52b788bc7d70c9baee` |
| `records/development/2026-12-15-lowrank-rotational-receiver-hub/simulate_lowrank_receiver_rotation.py` | `L1–L501` | `45f8c2208b81da60e13afd9abb7ee83aa5843a6d72ef92b43a28b7fa3339bb07` |
| `records/development/2026-12-15-lowrank-rotational-receiver-hub/simulation_results.json` | `L1–L56` | `01433309720da6cf606939995fa1b4044312e8e6d54f40af6e054eb7f8f558a1` |

---

## 2. Adversarial Defects Caught & Closed Across Rounds 1–3

1. **B1 (`Recorder` API & `wp_trace_export` contract — CLOSED):** Removed nonexistent `recorder.emit(...)` calls; stored scalar `"method.hub_layers": "23,24,25"`; wrapped every solver step in `recorder.context(...)` + `recorder.span("solver.postbank_step", ...)` with schema-valid `native.*`, `solver.*`, `proposal.*`, and `ops.*` metrics; distinguished `"FINISHED"`, `"KILLED"`, and `"FAILED"` in `recorder.close(recorder_status)`.
2. **B2 (`blk.34.layer_output_scale.weight` GGUF read & Round-3b two-tier `0`-ULP matched-batch + cuBLAS sub-batch parity — CLOSED):** Loaded `scale34 == 0.1669921875` directly from `ORIGINAL_MODEL` (instead of falling back to `1.0` when excluded from `Gemma4TraceModel.weights`), hard-asserted `spread == 0.0` on Hub-3 `attn_q_norm.weight`, and independently read every layer's `layer_output_scale.weight` from `ORIGINAL_MODEL` inside both the matched-batch `0`-ULP (`<= 1e-6`, `0.0` on GPU 0) and query-sliced cuBLAS float32 sub-batch (`rel_max <= 5e-6`, `1.02e-6` on GPU 0) post-bank cache parity assertions.
3. **B3 + A2 (Zero guessed constants `0.25` / `0.5`, matched-donor `r_loo` in raw `z_L34` space, genuine `closer` & full `resolved` — CLOSED):** Computed Physics matched-donor `r_loo` in raw `z_L34` space (`(n_c / (n_c - 1))^2`); derived Symbolic `op_loo_var` and `tm_loo_var` from Stock clean rows (`(n / (n - 1))^2`, zero `0.25` floor); normalized Symbolic `joint_obj` strictly in natural clean-LOO variance units (`0` `0.5` factor); required genuine diverging-site `dist_to_target_rms < dist_to_orig_wrong_rms` and both `wrong_op_def_sq <= op_loo_var` and `wrong_time_def_sq <= tm_loo_var` for `resolved`.
4. **B4 (`stale == 1 -> 2` reachability & Round-4 boolean/finite type guards — CLOSED):** Hardened `classify_iterative_stop` against `bool` control, `NaN`/`Inf`, non-`int` counters, and non-`bool` predicates; evaluated nontrivial `dose in dose_grid` while preserving promoted `(best_bits, best_plans, best_ev)` so 1-step excursions advance to `stale == 2` (`"wrong_trace_stopped_getting_closer_to_correct_trace"`) and `"weights_reached_fixed_point_toward_correct_trace"` fires strictly at `changed == 0`.
5. **B5 + B5-residual + A1 (3-layer same-vector denominator drift, 152-prefix bit audit, 30-unseen `0a` audit & external replay scope — CLOSED):** Evaluated `| ||W_1 h_probe|| / ||W_0 h_probe|| - 1 |` on the same arriving state (`h0` and `h1`) across all 3 layers `{23 [8x256], 24 [8x512], 25 [8x256]}`, all 24 heads, and all 8 `bg_caches` (recording cross-trajectory norm change separately); enrolled all `152` active cached prefixes in `hub.audit_installed`; checked `0a == 0.0` across all 30 unseen Half-1 sequences; documented external post-run paired greedy replay outside `runs/`.

---

## 3. Pillar-by-Pillar Verification Summary

- **Lean 4 & Simulator Fidelity:** `LowRankReceiverRotations.lean` (`14` declarations `p1–p9`, `p3b`, `0 sorry`, `0 import`) and `MixedWidthHubAndRotationGate.lean` match `subspace_cayley`, `planar_cayley`, `fit_bivector_cayley_gram`, `fit_rope_planar_gram`, `compose_rotation_plans`, and `wrong_head_null_plans`.
- **Disjoint Two-Fold Isolation:** Physics 5-family `split_grouped_families` (`8C+8W+8 KAR+4 Prose` vs `7C+7W+7 KAR+4 Prose`) and Symbolic Disjoint-12 2-component `split_grouped_families` (`6` vs `6`) isolate all localizers, donors, LOO radii, axes, thresholds, and query covariances per fold; Unseen Half-1 `score_external_steps_with_localizer` reads zero Half-1 labels.
- **Purity, Controls & Guards:** `purity_guard.py --strict` (`0` violations), `verify_round2.py` (`no drift`), `all_lean_specs.py` (`39` files / `454` declarations / `12` witnesses `OK`), and `29/29` unit & purity tests (`OK`).

**Final Decision:** **YES** — Phase VI (`postbank-lowrank-rotational-receiver-hub`) is approved for native execution.
