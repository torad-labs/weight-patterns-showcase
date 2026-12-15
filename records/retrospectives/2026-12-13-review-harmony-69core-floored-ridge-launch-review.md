# the independent reviewer Whole-Build Pre-Launch Review — Track I-C (`layerwise-harmony-clean60-v5-69core-floored-ridge`, `layerwise-harmony/5`)

**Date:** December 13, 2026 (CT)  
**Reviewer:** The independent reviewer whole-build review subagent (non-Anthropic; conversation `e7c6e1c3-a6da-4d7b-a747-1dd1b5f320a2`, strictly read-only audit — `0` files written or modified), cross-checked against peer audit `records/development/2026-12-13-track1b-polarity-audit/README.md`.  
**Scope:** Adversarial pre-launch whole-build audit of **Track I-C** (`layerwise-harmony-clean60-v5-69core-floored-ridge`, format `layerwise-harmony/5`: pre-specified 1-variable ablation of Track I-B `layerwise-harmony-clean60-v4-69core-stock-deadzone` setting `ridge_grid = [0.1, 1.0, 10.0, 100.0]` via single-answer curvature-share floor $\lambda_{\min} = 1 / N_{W,\text{Half0}} = 1/15$ with **zero executable code changes** in `code/signal-trace/`) per `AGENTS.md` (*"the independent reviewer reviews the whole build"*), `STATE.md`, `journal/2026-11-26-approximation-not-correction.md`, `journal/2026-11-07-{clarifications,multitrace-purpose,round-two-restart}.md`, `studies/04-round-2-overlap/round-2-method.json`, `studies/04-round-2-overlap/ROUND-2.md` (`lines 454–460`), `records/development/2026-12-12-track1b-design/README.md` (§4), `records/development/2026-12-13-track1b-v4-stock-deadzone-eval/README.md`, `records/development/2026-12-13-track1b-polarity-audit/README.md`, `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone/result.json`, all four Lean 4 specifications (`93` main theorems, `0 sorry`), and the four historical foundation papers strictly as mathematical provenance (Marcos, Nov 28, 2026).

---

## 1. Reviewed Source Versions & Verified SHA-256 Digests

Every SHA-256 below was verified directly from disk bytes against `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge/declaration.json` (`51/51` `implementation` entries, `35/35` `observability.sources` entries, and `program` entry match **100%** with **`0` mismatches** and **`0` changed digests** across all `50` shared files from `v4/declaration.json`):

| File | Verified SHA-256 | Audited Scope & Line Ranges |
|---|---|---|
| `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge/declaration.json` | Verified pre-binding (`lines 1–547`) | `rule.method = "layerwise-harmony/5"`, `rule.ridge_grid = [0.1, 1.0, 10.0, 100.0]`, `parameters.minimum_dimensionless_ridge`, `parameters.dimensionless_ridge_grid`, predictions `C1–C3` / `P1–P3` (including `0a..12f` Pass-1 invariance boundary before `13a`), `would_weaken_it`, `51` `implementation` SHAs, `35` `observability.sources` SHAs |
| `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone/declaration.json` | `ef6b39275c2ac1c5d1d80c72a852600eabf15dea4a66da8bb958d2c8e2928b9c` | Track I-B baseline declaration (`lines 1–549`) diffed key-by-key against `v5/declaration.json` for strict 1-variable ablation fidelity |
| `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone/result.json` | `956bfa5916da502ec55dbb58f6e5bc4b268d094ceb935f936a77ff041ceac18d` | Sealed Track I-B result (`lines 1–262`), cross-checked directly against `v4/pass-1..5/build.jsonl` and `v3/pass-1/build.jsonl` |
| `spec/lean/DeadZoneCvAndRelationalStars.lean` | `2a9dd6789f200df1ae05a8c17bfc1af7e10e4fcced7d1e26642047d9772514c6` | Theorems `s1`–`s4` + 3 private `Rat` helper lemmas (`lines 1–275`), `#print axioms` (`lines 235–238`), and executable `Rat` witness `main` (`lines 240–275`) |
| `spec/lean/EquivariantRelayAndExecution.lean` | `57df360a0fe33a8806410bb97ea2fbef3a74dbca732594ec134a4552a0dfa451` | Sections `(r1)–(r9)` (`lines 1–1055`), especially `deadzone_sq_majorized`, `r9a`, `r9b`, `r9c` (`lines 851–883`), `r9d`, and `Rat` witnesses (`lines 989–1055`) |
| `spec/lean/InfluenceOrganization.lean` | `5acd6e51bf3bd17b825eb1a873884232dc3af2c5c9bd27233e887c9beb1bace7` | Sections `(m1)–(m11)` (`lines 1–978`): PLE shortcut blindness (`m3`), inner-factor severance (`m4`), Multi-Context Fisher (`m7`), unfiltered tube `P_out = I` (`m8a–b`), simplex donor centering (`m9a–b`), fold trace-ratio scale invariance (`m10a–b`), `0-ULP` output-only pre-cache (`m11`) |
| `spec/lean/ComputationalTraining.lean` | `a2c5a12fdad5892d46e46058098f5fb851935387a6b3d0a7ac9d73b234ae939c` (frozen stripped SHA `7d220434ff0d75be6eb2fc9356cc96d67efa00d38cdd0c5f43553b664c51e8f7`) | All `48` named theorems `(a)–(j5)` (`lines 1–2474`), including `(i3)` dimensionless ridge invariance, `(i4)` floored metric PD, and `(j1)–(j5)` convex-hull tube & Clean-Fisher Natural GN |
| `code/signal-trace/pipeline/weight_edit/layerwise_harmony_experiment.py` | `5a98c461176088522648ec5adb120e64bd436b1a8925fb184b70e404eab6d945` | Byte-identical to Track I-B (`lines 1–1132`): `ridge_grid` parsing (`281`), `run_format` selection (`302–313`), 38-sequence Control C1 (`94–146, 161–166, 582–618, 833–873`), `run_causal_layerwise_pass` invocation (`772–810`), open-ended stop (`907–1037`) |
| `code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py` | `3cd93c34dba97f33289af8c309dd2ccf26d212b96f68dc60e20e272c65c9f88a` | Byte-identical to Track I-B (`lines 1–3598`): `DEFAULT_RIDGE_GRID` (`52`), `block_participating_tensors` (`317–384`), `solve_single_block_harmony` (`821–1662`), `run_causal_layerwise_pass` (`1664–3598`) |
| `code/signal-trace/pipeline/weight_edit/test_layerwise_harmony.py` | `6cabcdbced4d14d159758eab916f0ebf075e631069add063bbdca9be22dc8f35` | Byte-identical to Track I-B (`lines 1–1239`, `14` unit & Lean parity tests) |
| `code/signal-trace/pipeline/research_guard/purity_guard.py` | `f012be46d79b10a2dc2873aa702916e35d36397b01cd4f2283990feb619be754` | Zero-exception AST + transitive `pipeline.*` purity/anti-drift/pass-cap guard & `CLEAN60_V2_IMMUTABLE_SHAS` (`lines 1–548`) |
| `code/signal-trace/pipeline/research_guard/lean_spec.py` | `e174ced851146a954d925471e177f49165a7261571e935a54d5df505b148e4d9` | Lexical + Lean 4.36.0 kernel `#print axioms` audit (`lines 1–257`) |
| `code/signal-trace/pipeline/research_guard/verify_round2.py` | `a7454270238a97fabbfd3648f17fdfbe66d077e6c9d7e237d3d739de9d499cd8` | Round-two drift verifier & staged-index pre-commit checker (`lines 1–743`) |
| `records/development/2026-12-12-track1b-design/README.md` | `9547a562a93082a9260ceb0c4ce88ba286eede1f0bcf84818d1c94611f4448f1` | Prospective Track I-B & pre-specified Track I-C design (§4, `lines 125–131`) |
| `records/development/2026-12-13-track1b-polarity-audit/README.md` | Verified (`lines 1–76`) | Peer audit refining `0f..12f` (`16` writes all `λ ≥ 1.0`), attenuated positive `best_cv_clean` (`0.000223–0.026578`) across `21` low-ridge winners from `13a` onward, and `A02 = 767/80` upstream `KE_i` error |
| Historical Foundation Docs (`4` files, mathematical provenance only per Marcos Nov 28, 2026) | `fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `how-the-trace-derived-edit-works.pdf`, `how-the-path-edit-works.pdf`, `Iterative_Learning_from_Computational_Traces.docx` | Read in full as historical provenance (Edit D 8-request ordinary conditioning, 105-merge fixed-text turn probe & equal question weighting, causal `0a→34f` output-matrix PCG + 2-fold held-out BF16 ridge selection, and fixed-reference tolerance anchoring under trajectory refresh) |

---

## 2. Detailed Adversarial Findings Across (A)–(D)

### (A) Four Research Constants, `core69_output_only` Scope, Control C1, Token-Purity Lock & Strict 1-Variable Ablation Fidelity — **PASS**

1. **Zero Executable Code Drift & Exact 1-Variable Ablation (`v4/declaration.json` $\to$ `v5/declaration.json`):**
   - Key-by-key programmatic comparison between `v4/declaration.json` and `v5/declaration.json` confirms:
     * **All `50` shared `implementation` records, all `35` `observability.sources` records, `program`, `inputs` (`10` items), `model_sha256` (`6a737131…575c`), and `target_source` are bit-for-bit identical** (`0` changed code bytes in `code/signal-trace/`); the sole added `implementation` entry is `spec/lean/DeadZoneCvAndRelationalStars.lean`.
     * Inside `rule`, **only** `rule.ridge_grid` changed from `[0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]` to `[0.1, 1.0, 10.0, 100.0]` alongside format identifier `rule.method` (`"layerwise-harmony/4"` $\to$ `"layerwise-harmony/5"`) and the prose description in `rule.solver`. Every other operational key (`tensor_scope="core69_output_only"`, `clean_bg_anchor_mode="stock_loo_deadzone"`, `target_mode="manifold_tube"`, `clean_fisher_enabled=True`, `clean_fisher_beta_mult=1.0`, `background_fisher_enabled=True`, `background_fisher_beta_mult=1.0`, `strict_fold_isolated_cv=True`, `cg_iters=8`, `hutchinson_probes=8`, `hutchinson_seed=20261212`, `hull_iters=80`, `hull_loo_stride=5`, `stopping_mode="wrong_trace_approximated_correct_trace"`) is strictly unchanged.
2. **The Four Research Constants (`AGENTS.md`, `STATE.md`):**
   - **(1) Wrong-answer computational trace:** Differentiable MergeIO directional turn $T_k(\theta) = m_k/\|m_k\| - h_k/\|h_k\|$ and radial log-gain $L_k(\theta) = \log\|m_k\| - \log\|h_k\|$ (`layerwise_harmony_path.py:425–432`).
   - **(2) Spotless correct-answer computational trace:** `Clean-60-v2` (`30/30` eye-audited every-piece-correct Stock `C_clean`; `purity_guard.py` verifies all `5` immutable `Clean-60-v2` SHA-256 digests).
   - **(3) Live curved 3-trace trajectory observation:** Per-block causal callbacks (`layerwise_harmony_experiment.py:731–763`, `layerwise_harmony_path.py:1936–1943`) stream `pass-<p>/build.jsonl`, `live-progress.json`, and `pass-<p>/path-profile.json` directly into canonical `tools/observability/splice_path_card.py` on port `8793` (never flattened to `0.0`, zero "Protected Traces" gate card).
   - **(4) Open-ended computational-trace stop signal (`wrong_trace_approximated_correct_trace`):** `evaluate_layerwise_stop_signal` (`layerwise_harmony_experiment.py:148–235`) runs inside `while True:` (`line 688`) with **zero `max_passes` cap** and **zero protection veto gate** (`protected_traces_preserved` at `line 226` is a read-only boolean; checkpoint promotion at `line 922` checks strictly `if dist_now < best_dist:`).
3. **`core69_output_only` Disjoint Scope & Control C1 (`0a == 0.0`):**
   - `block_participating_tensors(..., tensor_scope='core69_output_only')` (`layerwise_harmony_path.py:333–346`) returns `()` for `0a`, `('blk.L.attn_output.weight',)` for `1a..34a` (`34` matrices), and `('blk.L.ffn_down.weight',)` for `0f..34f` (`35` matrices) = **`69` disjoint 2D BF16 matrices** (`0` `0a` tensors, `0` `token_embd`, `0` `105` PLE shortcut tensors, `0` `216` 1D norm/scale gains, `0` `132` inner `Q/K/V` or `gate/up` matrices). `_write_changed_pages` (`gemma4_trace_graph.py:240–255`) clamps sparse 4 KiB OS page writes strictly to `[offset, offset + nbytes)`, preserving all `532/532` non-core69 GGUF tensors byte-for-byte.
   - `evaluate_layerwise_stop_signal` (`lines 161–166`) hard-fails with `ValueError` if `not identical_tokens_verified` or `max(c0_turn, c0_gain) > 1e-5`.
4. **AST Token-Purity & Round-2 Drift Guards:**
   - Live read-only execution of `purity_guard.py --strict` returned **`CLEAN — 0 violations, 0 exceptions (active + transitive pipeline imports verified)`**.
   - Live `verify_round2.py` execution returned **`round-2 verifier: no drift`**.

---

### (B) Parameter Provenance (`AGENTS.md` Numbers Rule) & 4-Element `ridge_grid = [0.1, 1.0, 10.0, 100.0]` Solver Audit — **PASS**

1. **Strict Provenance (`0` Borrowed, Guessed, Halved, or Rounded Constants):**
   - **Pre-specification:** Track I-C was explicitly pre-specified **before** Track I-B ran in `records/development/2026-12-12-track1b-design/README.md` §4 (`lines 125–131`) and tied to Track I-B's prospective `would_weaken_it` trigger (`v4/declaration.json:166`).
   - **`minimum_dimensionless_ridge` (`v5/declaration.json:77–82`):** `value: "lam_min = 1 / N_{W,Half0} = 1 / 15"`, `measured_from: "studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json"`, `scales_with: "Inverse fitting wrong-cohort cardinality 1 / N_{W,fit}."`
   - **`dimensionless_ridge_grid` (`v5/declaration.json:83–93`):** `[0.1, 1.0, 10.0, 100.0]`, the exact mathematical filter $\{\lambda \in \text{DEFAULT\_RIDGE\_GRID} : \lambda \ge 1/15\}$ on `DEFAULT_RIDGE_GRID = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)`.
2. **End-to-End 4-Element `ridge_grid = [0.1, 1.0, 10.0, 100.0]` Code Path Verification (`0` Index / Length / Scaling Bugs):**
   - Exhaustive search of `ridge_grid`, `DEFAULT_RIDGE_GRID`, `cv_summary`, and `best_lam` across `code/signal-trace/` and `tools/observability/` confirmed **zero hardcoded `7`-element assumptions**.
   - `layerwise_harmony_experiment.py:281, 302–313, 783` and `layerwise_harmony_path.py:1401, 1417, 1543, 2510, 3357` iterate dynamically over `ridge_grid = (0.1, 1.0, 10.0, 100.0)` across Fold 0, Fold 1, CV selection, and full-Half-0 refit with exact `1:1` unit-cohort curvature scale, while cutting per-block PCG solves by `42.9%` (`15 → 9` solves/block).

---

### (C) Lean 4 Formalization (`DeadZoneCvAndRelationalStars.lean` `s1`–`s4` & `EquivariantRelayAndExecution.lean` `r9c`) vs Track I-B Telemetry — **PASS**

1. **Live Lean 4.36.0 Kernel & Axiom Verification (`93` Main Theorems Across `4` Specs, `0 sorry`):**
   - All four specifications (`ComputationalTraining.lean` `48`, `InfluenceOrganization.lean` `16`, `EquivariantRelayAndExecution.lean` `20`, `DeadZoneCvAndRelationalStars.lean` `4`) compiled cleanly with `0` errors, `0` warnings, `0` external `import`s, `0` `sorry` / escape tokens, axioms strictly in `{propext, Classical.choice, Quot.sound}`, and executable `Rat` witnesses exiting `0`.
2. **Exact Correspondence With Track I-B Telemetry & Peer Audit (`2026-12-13-track1b-polarity-audit/README.md`):**
   - Before `13a` (the first `< 0.05` winner), Track I-B wrote `16` blocks (`0f..12f`, all at `λ ≥ 1.0`), so Track I-C (`[0.1, 1.0, 10.0, 100.0]`) preserves Pass-1 `0a..12f` comparability up to the `13a` boundary while testing the $\lambda \ge 1/15$ floor across all passes (`Lean r9c, s1–s3`: `1,000×` modal gain bound reduction vs `1e-4` and `100×` vs `1e-3`, e.g., at `16a` where `83.52%` of clean steps and `100%` of prose-8 steps sat inside $r_{\text{dz}}$, attenuating `cv_c` `17.7×` from `0.003939 → 0.000223` and `cv_bg` to `0.0`).
   - `s4` cleanly pre-registers the falsifiable alternative (`would_weaken_it`): if `0` blocks `< 0.1` still fails to recover Faraday P2 / DNA Indel, sub-`0.1` modal amplification is falsified in favor of upstream `0f..12f` / initial-KE anchor sensitivity (`A02 = 767/80`, `1536 → 1937`) and available-vs-required receiver ambiguity.

---

### (D) CloudRift Rented-Box Execution Hygiene, Controls & Observability Streaming — **PASS**

1. **Zero Private Words (`solve_files.py search`):** `0` hits in `v5/declaration.json` and `0` hits across all `36` transitive `pipeline.*` Python modules.
2. **Identical-Token & Manifest Verification:** All `38` sequence token histories (`Clean-60-v2` Half-0 SHA `6f8e052f…cd7d` + `background-anchor-8.json` SHA `454c00ca…bb5a`) and all `140/140` Stock Half-0 `.f32` baseline SHA-256s (`c9009a10…c1fe`) are hash-bound and verified at runtime.
3. **Observability Streaming:** Local append-only `observability/events.jsonl` (`method.format = "layerwise-harmony/5"`) + `live-progress.json` + `pass-<p>/*.json*` synced via `rsync --inplace` to `local-workstation` feed `weight-patterns-tracking.service` (MLflow) and ports `8793`/`8794`/`8797`.

---

## 3. Blocking Defects & Concrete Non-Blocking Notes

### Blocking Defects
**None (`0` blocking defects).**

### Concrete Non-Blocking Operational & Precision Notes
1. **CloudRift bare-workspace launch wrapper (`run_a_observation.py:82, 94`):** Ensure `mkdir -p /run/user/$(id -u)` on the CloudRift container and bind `run_a_observation.check_native_run` alongside `skip_verify=True` in the ephemeral remote Python launcher after local `verify_round2.py` + `check_native_run` and remote SHA-256 input/code verification, so `ROUND-2.md` and `round-2-method.json` (which contain private words) never need to be copied onto a rented machine.
2. **Trace-scale interpretation of $\lambda_{\min} = 1 / N_{W,\text{Half0}} = 1/15$ under `D_floor`:** Sets total ridge operator trace equal to $1/15$ of $\operatorname{tr}(H_0) = 3\operatorname{tr}(J_w^\top J_w)$, leaving low-rank cohort-supported modes unattenuated at `{10.0, 100.0}` while suppressing near-null inverse-ridge gain $1/\lambda$ by `100×–1,000×` (`Lean r9c, s3`).
3. **Telemetry sync hygiene:** Use `rsync --inplace` when pulling `observability/events.jsonl` so `weight-patterns-tracking.service` preserves its tailing offset.

---

## 4. Final Verdict

**VERDICT: YES**

Track I-C (`layerwise-harmony-clean60-v5-69core-floored-ridge`, `layerwise-harmony/5`) is cleared for `declaration.json` sealing and execution on CloudRift RTX 5090 (`9590743a-f6e1-11f1-b2fd-dfb9d3c21245`).
