# the independent reviewer Whole-Build Pre-Launch Review — Track I-D (`layerwise-harmony-clean60-v6-69core-stock-zero-dz`, `layerwise-harmony/6`)

**Date:** December 13, 2026 (CT)  
**Reviewer:** The independent reviewer whole-build review subagent (non-Anthropic; conversation `6413fc39-6eed-407e-8791-bf5d4b719000`, strictly read-only audit — `0` files written or modified).  
**Scope:** Adversarial pre-launch whole-build audit of **Track I-D** (`layerwise-harmony-clean60-v6-69core-stock-zero-dz`, format `layerwise-harmony/6`: strict 1-variable ablation of Track I-C `layerwise-harmony-clean60-v5-69core-floored-ridge` setting `clean_bg_anchor_mode = "stock_zero_deadzone"`, i.e., $r_{\text{dz},c} = 0.0$ and $r_{\text{dz},\text{bg}} = 0.0$ anchored to immutable Pass-0 Stock across all $\sim 7,500$ spotless `Clean-60-v2` Half-0 response steps and $2,672$ `background-anchor-8.json` prose steps while keeping the convex-hull + LOO resolution-ball dead-zone tube solely on the diverging wrong target $r_w$, `tensor_scope = "core69_output_only"`, `ridge_grid = [0.1, 1.0, 10.0, 100.0]`, and `strict_fold_isolated_cv = True`) per `AGENTS.md` (*"the independent reviewer reviews the whole build"*), `STATE.md`, `journal/2026-11-26-approximation-not-correction.md`, `journal/2026-11-07-{clarifications,multitrace-purpose,round-two-restart}.md`, `studies/04-round-2-overlap/round-2-method.json`, `studies/04-round-2-overlap/ROUND-2.md` (`lines 456–460`), `records/development/2026-12-13-track1c-v5-floored-ridge-eval/README.md` (§4.2), `records/development/2026-12-13-track1d-and-relational-stars/{simulate_stock_zerodz_and_receiver_stars.py,simulation_results.json}`, all five listed Lean 4 specifications (`0 sorry`, `#print axioms` clean), and the four historical foundation papers strictly as mathematical provenance (Marcos, Nov 28, 2026).

---

## 1. Reviewed Source Versions & Verified SHA-256 Digests

Every SHA-256 below was verified directly from disk bytes against `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz/declaration.json` (**`52/52`** `implementation` entries, **`35/35`** `observability.sources` entries, **`program`** entry, **`model_sha256`**, all **`5/5`** immutable `Clean-60-v2` inputs, and all **`140/140`** reused Stock Half-0 `.f32` baseline files match disk bytes **100%** with **`0` mismatches**; `49/51` shared `implementation` digests and `33/35` shared `observability.sources` digests are bit-for-bit unchanged from `v5/declaration.json`, with only `layerwise_harmony_path.py` [`+12` lines], `layerwise_harmony_experiment.py` [`+8` lines], and newly added `spec/lean/StockZeroDzAndReceiverStars.lean` updated):

| File | Verified SHA-256 | Audited Scope & Line Ranges |
|---|---|---|
| `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz/declaration.json` | `762a0c9e3b857459ede9bb2f6f2a627d668ec6f94e6c5c5eb4fee19b5681f604` *(pre-review binding, `lines 1–551`)* | `rule.method = "layerwise-harmony/6"`, `rule.clean_bg_anchor_mode = "stock_zero_deadzone"`, `rule.objective_mode = "manifold_tube_stock_zero_deadzone_fisher_69core"`, `parameters.{clean,bg}_stock_deadzone_radii = 0.0`, predictions `C1–C3` / `P1–P3`, `would_weaken_it`, `52` `implementation` SHAs, `35` `observability.sources` SHAs |
| `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge/declaration.json` | `b8368c3a3b87f7f673158e577b4564e7e75fb8c49b025102267e161ba30650c5` | Track I-C baseline declaration (`lines 1–553`) diffed key-by-key against `v6/declaration.json` for strict 1-variable ablation fidelity |
| `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge/result.json` | `309c1865c49957b70405efc136c86d3e474c8ba5009ae3d24b897298401c168b` | Sealed Track I-C result (`lines 1–339`), cross-checked against `v5/run.log` (`lines 1–60`) and `v5/pass-1/build.jsonl` |
| `spec/lean/StockZeroDzAndReceiverStars.lean` | `408c52d167c5de7290cc6da5bb084d2bbee446ffaa6ccdff8bdf21db267dac0f` | `7` main theorems `t1`–`t7` + `9` exact-`Rat` helper theorems (`lines 1–553`), `#print axioms` (`lines 511–517`), executable `Rat` witness `main` (`lines 519–553`) |
| `spec/lean/DeadZoneCvAndRelationalStars.lean` | `2a9dd6789f200df1ae05a8c17bfc1af7e10e4fcced7d1e26642047d9772514c6` | Theorems `s1`–`s4` (`lines 1–275`), `#print axioms`, executable `Rat` witness |
| `spec/lean/EquivariantRelayAndExecution.lean` | `57df360a0fe33a8806410bb97ea2fbef3a74dbca732594ec134a4552a0dfa451` | Sections `(r1)–(r9)` (`lines 1–1055`, `20` main theorems `r1a–r9d`), executable `Rat` witnesses |
| `spec/lean/InfluenceOrganization.lean` | `5acd6e51bf3bd17b825eb1a873884232dc3af2c5c9bd27233e887c9beb1bace7` | Sections `(m1)–(m11)` (`lines 1–978`, `16` main theorems): PLE shortcut blindness (`m3`), inner-factor severance (`m4`), Multi-Context Fisher (`m7`), unfiltered tube (`m8a–b`), simplex donor centering (`m9a–b`), fold trace-ratio invariance (`m10a–b`), `0-ULP` output-only pre-cache (`m11`) |
| `spec/lean/ComputationalTraining.lean` | `a2c5a12fdad5892d46e46058098f5fb851935387a6b3d0a7ac9d73b234ae939c` *(frozen stripped SHA `7d220434ff0d75be6eb2fc9356cc96d67efa00d38cdd0c5f43553b664c51e8f7`)* | All `48` named theorems `(a)–(j5)` (`lines 1–2474`) |
| `code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py` | `4dc47e68f0e90c0cbc67bbf2f824e31081e241f6065a3370685cc3da5afface0` | `CLEAN_BG_ANCHOR_MODES` (`54`), `apply_stock_deadzone_turn_gain` (`91–126`), `compute_stock_deadzone_radii_table(..., zero_deadzone=...)` (`128–217`), `compute_manifold_tube_targets` (`276–324`), `block_participating_tensors` (`326–393`), `solve_single_block_harmony` (`830–1671`), `run_causal_layerwise_pass` (`1673–3610`) |
| `code/signal-trace/pipeline/weight_edit/layerwise_harmony_experiment.py` | `d2a3310d3d82247c277ac6e8f998288167d13e4da2e6ca817d4a2722b5a09070` | `evaluate_layerwise_stop_signal` (`148–235`), `clean_bg_anchor_mode == 'stock_zero_deadzone'` & `run_format = 'layerwise-harmony/6'` (`293–317`), full + fold0 + fold1 `is_zero_dz` tables (`640–693`), open-ended loop (`696–1116`) |
| `code/signal-trace/pipeline/weight_edit/test_layerwise_harmony.py` | `8543d60374b4ccb831dbaae5c4c549b48be6d645a74c3f966df37f00e67ce473` | `14` unit & Lean parity tests (`lines 1–1322`), including the new Track I-D `stock_zero_deadzone` sub-$r_{\text{dz}}$ restoring pull & `0a`/non-core byte-preservation assertions (`lines 1237–1318`) |
| `code/signal-trace/pipeline/research_guard/purity_guard.py` | `f012be46d79b10a2dc2873aa702916e35d36397b01cd4f2283990feb619be754` | Zero-exception AST + transitive `pipeline.*` purity/anti-drift/pass-cap guard & `CLEAN60_V2_IMMUTABLE_SHAS` (`lines 1–548`) |
| `code/signal-trace/pipeline/research_guard/lean_spec.py` | `e174ced851146a954d925471e177f49165a7261571e935a54d5df505b148e4d9` | Lexical + Lean 4.36.0 kernel `#print axioms` audit (`lines 1–257`) |
| `code/signal-trace/pipeline/research_guard/verify_round2.py` | `a7454270238a97fabbfd3648f17fdfbe66d077e6c9d7e237d3d739de9d499cd8` | Round-two drift verifier & staged-index pre-commit checker (`lines 1–743`) |
| `records/development/2026-12-13-track1c-v5-floored-ridge-eval/README.md` | Verified (`lines 1–94`) | Track I-C post-run evaluation (§4.2 `lines 87–94` ruling out sub-`0.1` ridge noise and isolating $r_{\text{dz}} > 0$ vs $r_{\text{dz}} = 0$ and Pass-0 Stock anchoring vs pass-re-centering) |
| `records/development/2026-12-13-track1d-and-relational-stars/simulation_results.json` | `cb3c5e966d3f1c63b9927a39812cb38bec67e253185f43c75256f5936f8ac44f` | Coupled 3-seed (`101, 202, 303`) BF16 simulator (`simulate_stock_zerodz_and_receiver_stars.py`, `lines 1–735`) comparing Tracks I-A, I-B, I-C, I-D, and Front 2 |
| Historical Foundation Docs (`4` files, mathematical provenance only per Marcos Nov 28, 2026) | `fixing-a-reasoning-mistake-by-editing-the-weights.pdf`, `how-the-trace-derived-edit-works.pdf`, `how-the-path-edit-works.pdf`, `Iterative_Learning_from_Computational_Traces.docx` | Read in full strictly as historical mathematical provenance (Paper 1 Edit D 8-request ordinary background statistics, Paper 2 105-merge fixed-text turn probe & fixed original reference goal `remaining = (original + D) - current`, Paper 3 causal `0a→34f` output-matrix PCG + 2-fold held-out BF16 ridge selection, and Doc 4 immutable reference anchoring under multi-pass trajectory refresh) |

---

## 2. Detailed Adversarial Findings Across (A)–(D)

### (A) Strict 1-Variable Ablation Fidelity (`v5` $\to$ `v6`), Four Research Constants, `core69_output_only` Scope & Control C1 — **PASS**

1. **Exact Key-by-Key 1-Variable Ablation (`v5/declaration.json` $\to$ `v6/declaration.json`):**
   - Programmatic key-by-key diff confirms that `method_step` (`[5]`), `operation` (`"layerwise-harmony-pass"`), `model_sha256` (`6a737131…575c`), `target_source`, and all `10` `inputs` are **100% identical** between Track I-C (`v5`) and Track I-D (`v6`).
   - Inside `rule`, **every operational hyperparameter is untouched** (`tensor_scope="core69_output_only"`, `target_mode="manifold_tube"`, `ridge_grid=[0.1, 1.0, 10.0, 100.0]`, `strict_fold_isolated_cv=True`, `clean_fisher_enabled=True`, `clean_fisher_beta_mult=1.0`, `clean_microbatch=5`, `background_fisher_enabled=True`, `background_fisher_beta_mult=1.0`, `background_microbatch=4`, `cg_iters=8`, `hutchinson_probes=8`, `hutchinson_seed=20261212`, `hull_iters=80`, `hull_loo_stride=5`, `iterative=True`, `stopping_mode="wrong_trace_approximated_correct_trace"`, `freeze_any_block_weight=False`, `protection_terms_enabled=False`, `localized_stay_terms=False`, `localized_unshrunk_donor=True`, `localized_live_differential=False`); **only** `clean_bg_anchor_mode` (`"stock_loo_deadzone"` $\to$ `"stock_zero_deadzone"`), `method` (`"layerwise-harmony/5"` $\to$ `"layerwise-harmony/6"`), `objective_mode` (`"manifold_tube_stock_deadzone_fisher_69core"` $\to$ `"manifold_tube_stock_zero_deadzone_fisher_69core"`), and the matching prose descriptions `objective` / `solver` changed.
   - Inside `parameters` (`14` entries), `12/14` parameter records are bit-for-bit identical to `v5`; **only** `clean_stock_deadzone_radii` and `bg_stock_deadzone_radii` changed to `0.0, 0.0` (`measured_from: "spec/lean/StockZeroDzAndReceiverStars.lean"`).
2. **Minimal, Audited Code Diff (`+12` lines in `layerwise_harmony_path.py`, `+8` lines in `layerwise_harmony_experiment.py`):**
   - `layerwise_harmony_path.py`: adds `'stock_zero_deadzone'` to `CLEAN_BG_ANCHOR_MODES` (`line 54`), adds `zero_deadzone: bool = False` to `compute_stock_deadzone_radii_table` returning `{int(pos_i): StockDeadZoneRadii(0.0, 0.0, 0.0, 0.0) for pos_i, _, _ in order}` (`lines 137, 159–160`), and sets `use_stock_dz = str(clean_bg_anchor_mode) in ('stock_loo_deadzone', 'stock_zero_deadzone')` (`line 1739`).
   - `layerwise_harmony_experiment.py`: validates `target_mode == 'manifold_tube'` for `'stock_zero_deadzone'` (`line 296`), sets default `run_format = 'layerwise-harmony/6'` (`lines 305–306`), computes `is_zero_dz = clean_bg_anchor_mode == 'stock_zero_deadzone'` (`line 644`), and passes `zero_deadzone=is_zero_dz` identically into `dz_radii_by_pos` (`line 653`), `fold0_dz_radii_by_pos` (`line 680`), and `fold1_dz_radii_by_pos` (`line 690`).
3. **The Four Research Constants (`AGENTS.md`, `STATE.md`), `core69_output_only` Disjoint Scope & Control C1:**
   - **(1) Wrong-answer computational trace:** MergeIO directional turn $T_k(\theta) = m_k/\|m_k\| - h_k/\|h_k\|$ and radial log-gain $L_k(\theta) = \log\|m_k\| - \log\|h_k\|$ (`layerwise_harmony_path.py:434–440`).
   - **(2) Spotless correct-answer computational trace:** `Clean-60-v2` (`30/30` eye-audited every-piece-correct Stock `C_clean`; all `5` SHA-256 bindings verified by `purity_guard.py`).
   - **(3) Step-by-step curved 3-trace trajectory observation:** Live causal block callbacks (`layerwise_harmony_experiment.py:739–770`, `layerwise_harmony_path.py:1948–1955`) stream `pass-<p>/build.jsonl`, `live-progress.json`, and `pass-<p>/path-profile.json` directly to canonical `tools/observability/splice_path_card.py` on port `8793` (`0` flat `0.0` lines, `0` "Protected Traces" gate cards; `format = "layerwise-harmony/6"` verified compatible with `splice_path_card.py` and `splice_visual_feed.py`).
   - **(4) Open-ended computational-trace stop signal (`wrong_trace_approximated_correct_trace`):** `evaluate_layerwise_stop_signal` (`layerwise_harmony_experiment.py:148–235`) runs inside an unbounded `while True:` loop (`line 696`) with **zero `max_passes` cap** and **zero protection veto gate** (`protected_traces_preserved` at `line 226` is strictly read-only; `best.gguf` promotion at `line 930` tests only `if dist_now < best_dist:`).
   - **Control C1 & Non-Core Byte Integrity:** `_capture_residual_chunked` (`lines 94–145`) verifies token-history SHA-256 across all `38` sequences (`15W + 15C + 8Bg`) on every pass; `evaluate_layerwise_stop_signal` (`lines 161–166`) hard-fails if `0a` moves above `1e-5`; `block_participating_tensors(..., tensor_scope='core69_output_only')` (`layerwise_harmony_path.py:342–354`) edits strictly the `69` disjoint 2D output matrices (`1a..34a attn_output` + `0f..34f ffn_down`), leaving all `532/532` other GGUF tensors byte-identical via page-clamped `_write_changed_pages`.

---

### (B) Mathematical & Numerical Exactness at `r_dz == 0.0`, Asymmetric Wrong-Tube Preservation (`Lean t1–t3`), CV & Post-BF16 Line Search — **PASS**

1. **Zero Division-by-Zero / `0/0` `NaN` at $W_{\text{base}} == W_{\text{stock}}$ AND $r_{\text{dz}} == 0.0$ (`layerwise_harmony_path.py:91–125`):**
   - When `zero_deadzone=True` (`r_dz_turn == 0.0`, `r_dz_gain == 0.0`), both `if rt > 0.0:` and `if rl > 0.0:` in `apply_stock_deadzone_turn_gain` are bypassed completely, executing the division-free, square-root-free linear products `et = dt * swt` and `el = dl * swl`.
   - Live adversarial numerical testing in both `float32` and `float64` at $W_{\text{base}} == W_{\text{stock}}$ (`turn == stock_turn`, `gain == stock_gain`, so $\|z - z_{\text{stock}}\|_2 = 0$ AND $r_{\text{dz}} = 0$ simultaneously) and at arbitrary nonzero displacements (`1e-12` to `1e-1`) confirmed:
     * **Primal:** exact `0.0` at $z = z_{\text{stock}}$, exact $(z - z_{\text{stock}}) \cdot \text{sw}$ everywhere else, `0` `NaN`/`Inf`.
     * **Reverse-mode VJP (`torch.autograd.grad` of $\frac{1}{2}(\|e_T\|_2^2 + \|e_L\|_2^2)$):** exact `0.0` at $z = z_{\text{stock}}$, exact $1.0 \cdot \text{sw}^2 (z - z_{\text{stock}})$ w.r.t. $z$ everywhere else, `0` `NaN`/`Inf`.
     * **Forward-mode JVP (`torch.autograd.forward_ad`):** exact tangent $\dot{z} \cdot \text{sw}$ everywhere including at $z = z_{\text{stock}}$, `0` `NaN`/`Inf`.
2. **Exact Classical Gauss-Newton Reduction in `solve_single_block_harmony` (`lines 1159–1175, 1243–1285, 1399–1445, 1581–1616`):**
   - Because both block-entry base constants $(z_{c,\text{base}}, z_{\text{bg,base}})$ and immutable Pass-0 Stock constants $(z_{c,\text{stock}}, z_{\text{bg,stock}})$ have zero derivative w.r.t. $W_k$, `_vjp_batches_fn(eval_clean_chunks, c_batches_sys, r_c_dz_b)` computes the exact gradient $J_c^\top r_c^{\text{stock}}(W_{\text{base}})$, and PCG solves the exact regularized Gauss-Newton normal equation of $\frac{1}{2}\mathcal{J}_{s0}(W_k)$.
   - Strict fold-isolated 2-fold CV (`lines 1384–1445`) and the post-BF16 nonlinear line search (`lines 897–898, 1581–1616`) evaluate zero-radius Pass-0 Stock residuals consistently across both CV selection and true BF16-rounded descent `lc_tot < loss0`.
3. **Asymmetric Target-Tube Preservation (`Lean t2`) & Live Kernel / Simulator Audit:**
   - `compute_manifold_tube_targets` (`layerwise_harmony_path.py:276–324`) retains the full donor-mean-centered convex-hull + spotless LOO resolution-ball dead-zone tube on `r_w` (`Lean t2`), while all 5 Lean specifications compiled cleanly with **`0` errors, `0` warnings, `0` external `import`s, `0` `sorry`** and `#print axioms` strictly in `{propext, Classical.choice, Quot.sound}`.

---

### (C) Parameter Provenance (`AGENTS.md` Numbers Rule), Token-Purity, Tests & Privacy — **PASS**

1. **Parameter Provenance (`0` Borrowed, Guessed, Halved, or Rounded Constants):**
   - All `14` entries in `v6/declaration.json['parameters']` carry exact `value`, `measured_from`, `derivation`, and `scales_with` (`clean_stock_deadzone_radii = 0.0`, `bg_stock_deadzone_radii = 0.0` from `spec/lean/StockZeroDzAndReceiverStars.lean` Theorems `t1–t3`).
2. **Automated Tests, AST Token-Purity & Round-2 Verifiers:**
   - `purity_guard.py --strict`: **`CLEAN — 0 violations, 0 exceptions`**.
   - `verify_round2.py` & `check_native_run`: **`round-2 verifier: no drift`** and **`check_native_run PASSED`**.
   - Unit, Purity & Lean Spec Test Suites (`29/29` tests): **`OK`**.
3. **Privacy & Sealed-Data Audit (`solve_files.py` & `reserved-40*`):**
   - `0` private hits across `v6/declaration.json`, `StockZeroDzAndReceiverStars.lean`, and all `36` transitive `pipeline.*` modules; `reserved-40b` sealed and untouched.

---

## 3. Blocking Defects & Concrete Non-Blocking Notes

### Blocking Defects
**None (`0` blocking defects).**

### Concrete Non-Blocking Operational & Telemetry Notes
1. **Mandatory same-card RTX 5090 Stock Half-0 baseline preflight on CloudRift (`v6/declaration.json` Control `C2` & `v5/run.log:1–15`):** Run the same-card RTX 5090 Stock Half-0 baseline preflight capture (`/workspace/samecard_stock_h0_rtx5090`) from `ORIGINAL_MODEL` so unmodified Pass-1 Block `0f` ($W == W_0$) achieves exact `loss_before_clean_dz == 0.0` and `loss_before_bg_dz == 0.0` (`~1e-12` raw float32 ULP squared difference). Keep `mkdir -p /run/user/$(id -u)`, bare-workspace `skip_verify=True` after local `check_native_run` + remote SHA-256 verification, and `rsync --inplace` on `observability/events.jsonl`.
2. **Diagnostic reading of `clean_dz_active_frac` (`cdz`) and `bg_dz_active_frac` when `r_dz == 0.0`:** Because `out_t = ((bt_cur - st_t).norm(dim=-1) > 0.0)` tests strict inequality against `0.0`, `1`-ULP `float32` differences report `cdz=100%` even at unmodified Pass-1 `0f` while `loss_before_clean_dz == 0.0`.
3. **Optional MLflow / stdout `dz_restoring_blocks` filter (`layerwise_harmony_experiment.py:1020, 1026`):** `dz_restoring_blocks` is recorded in `pass-<p>/step-harmony.json`, `live-progress.json`, and `result.json['steps']` for `'stock_zero_deadzone'`.
4. **Prose theorem-count sum:** The five listed Harmony Lean files contain `48 + 16 + 20 + 4 + 7 = 95` main named theorems (`>100` main theorems across all 6 `spec/lean/*.lean` files including `CapabilityRelationships.lean`).

---

## 4. Final Verdict

**VERDICT: YES**

Track I-D (`layerwise-harmony-clean60-v6-69core-stock-zero-dz`, `layerwise-harmony/6`) is cleared for saving this review to `records/retrospectives/2026-12-13-review-harmony-69core-stock-zero-dz-launch-review.md`, binding `whole_build_review` in `declaration.json`, and launching on dedicated CloudRift RTX 5090 (`082d39fa-f75b-11f1-bee9-d3319a5218de`).
