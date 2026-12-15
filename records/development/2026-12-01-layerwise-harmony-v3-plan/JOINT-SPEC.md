# Joint Solution Spec: `layerwise-harmony/3` + Same-Problem Hint-Elicited Gold Traces

**Date:** December 1, 2026 (late evening CT)
**Co-authors:** `weight-research` peer + Inkling 2 Small (MAX reasoning, `peer-session-ref`)
**Source records:**
- [PLAN.md](PLAN.md) — initial `v3` solver & architecture plan
- [INKLING-REVIEW.md](INKLING-REVIEW.md) — Inkling's `APPROVE-WITH-CHANGES` audit of `PLAN.md`
- [INKLING-TEACHER-TARGET.md](INKLING-TEACHER-TARGET.md) — Inkling's technical review of the same-problem teacher-forced target

---

## 1. Joint Breakthrough: Same-Problem Hint-Elicited Gold Traces (Replacing Cross-Problem Donor Stitching)

### Why both cross-problem donors AND bare teacher-forcing fall short
1. **Cross-problem donors (`Clean-60-v2` `v1`/`v2`):** Correct and wrong cohorts share zero matching problem parameters (`clean-60-v2-cohort.json`). Matching step `t` of problem `A` to 15 other problems `B_1..B_15` loses problem `A`'s coherent attention chain and injects **`55%–95.2%` cross-problem operand noise**.
2. **Bare teacher-forcing (`Stock(bare P + A_correct)`):** Jointly verified to have **zero gradient at initialization** — on identical tokens (`bare P + A_correct` vs `bare P + A_correct`), `T_student - T_teacher == 0` everywhere; on `bare P + A_wrong` vs `bare P + A_correct`, causality makes `T_student[t*] == T_teacher[t*]` identically (`0.000000`) at the exact decision step `t*`, and tokens diverge only *after* `t*` (moving `0a` with words).

### The Joint Target Construction (Option 1 — Direct Hint-Elicited Same-Problem Trace)
For every failing problem `P` in Half 0, elicit a verified spotless answer `A_c(P)` from **Stock's own weights** using a short, **general domain-principle hint** in the system prompt (zero problem-specific numbers or answer spoilers):
- **Teacher (target trace, recorded once at Stock):** `T*_k(P, r) = T_k(Stock, principle_hint + P + A_c)` and `L*_k(P, r) = L_k(Stock, principle_hint + P + A_c)` across all response positions `r` of `A_c`.
- **Student (edited model, trained on bare `P`):** `T_k(theta, bare P + A_c)` and `L_k(theta, bare P + A_c)` — **no hint**, exact same problem `P`, exact same operands, **100% identical response tokens `A_c`**!
- **Why Option 1 beats `bare + (hint - neutral)` subtraction:**
  - RoPE is relative (shifting by `L_hint` preserves all relative token offsets); the real prompt effect is BOS-sink / hint attention mass.
  - Option 1 is an **actual, coherent trace on the model's real computation manifold** (not an off-manifold linear extrapolation), requires 1× instead of 2× Jacobian work, and keeps every Lean `(a)–(k)` proof intact.
- **Role of the length-matched neutral prefix (`neutral_same_len + P + A_c`):**
  - Used strictly as a **read-only measurement instrument** (never subtracted from the target):
    1. Measures **signal-to-context ratio** `||T(hint) - T(neutral)|| / ||T(hint) - T(bare)||` (confirms the trace delta is principle computation, not prompt padding).
    2. On the 15 spotless already-correct problems `C_clean`, defines the exact derived **per-block resolution ball** `r_hint(block) = RMS_clean ||T(hint) - T(neutral)||` (zero arbitrary constants!) — replacing the 15-donor LOO hull radius cleanly!
- **Role of `Clean-60-v2` already-correct answers `C_clean` (plus optional 15 ordinary Stock traces):**
  - Supply the **Clean-Fisher parameter-space curvature metric `J_c^T J_c`** (`r_c(base) == 0` identically, zero intact-wrong pinning, zero protection veto gate!).

---

## 2. Mandatory 15-Minute Read-Only Empirical Probe (Run Immediately After `v2` Finishes — Zero Training!)

Strictly on **Half 0** (`15` wrong + `15` spotless right problems — Half 1 stays sealed!), run three Stock forward passes (`bare`, `neutral_same_len`, `principle_hint`):

| Check | Exact Measurement | Pass Gate |
|---|---|---|
| **1. Hint Sufficiency** | Greedy decode `Stock(principle_hint + P)` on the 15 Half-0 wrong problems (pure domain principle, zero spoilers) | `>= 12/15` (`80%+`, ideally `>= 90%`) spotless correct |
| **2. Signal-to-Context Ratio** | Per-block `||T(hint) - T(neutral)|| / ||T(hint) - T(bare)||` on wrong problems | `>= 0.50` across reasoning layers (proves content > padding) |
| **3. Clean Resolution Floor** | Per-block `r_hint(block) = RMS_{C_clean} ||T(hint) - T(neutral)||` & comparison vs wrong `||T(hint) - T(bare)||` | Wrong gap clearly exceeds clean context floor (`W/C > 1.5x–3x`) |
| **4. Decision-Step Localization** | Per-position `||T(hint) - T(bare)||` on `A_c` vs Stock's greedy divergence step `t*` + logit-lens check | Gap peaks sharply at causal reasoning/decision steps (not uniform noise) |
| **5. `0a` Control Check** | Measure `||T_0a(hint) - T_0a(bare)||` vs `||T_0a(neutral) - T_0a(bare)||` | Keeps `0a` untouched (`0a == 0.0` exact Control C1 on student!) |
| **6. Capability Geometry Radar (Marcos's Border Collie Principle)** | Per-block SVD of `ΔT = T(hint) - T(bare)` across `0a -> 34f`: top singular values, spectral gap `σ_1 / σ_2`, participation ratio `(Σ σ_i^2)^2 / Σ σ_i^4`, and comparison against `T(hint) - T(neutral)` | Low participation ratio / sharp spectral gap reveals the exact low-dimensional capability shape independent of tokens ("compression is organization; geometry is what compression looks like") |

If Checks 1–3 pass → we have an airtight, zero-operand-noise 1:1 target and run the clean **A/B test (Donor Hull vs. Same-Problem Hint-Elicited Target)** holding the solver constant!

---

## 3. Jointly Refined `layerwise-harmony/3` Solver & Clean 6-Module Architecture

Incorporating all accepted revisions from [INKLING-REVIEW.md](INKLING-REVIEW.md) into [PLAN.md](PLAN.md):

1. **No K-FAC / Clean-Fisher double-counting (Q2 fix):**
   - Solve `(J_w^T J_w + beta_eff * J_c^T J_c + lam * I_or_D) d = -J_w^T e` (flat ridge `lam * I` or `lam * D_floor^-1`, grid extended to `1e3`), using **K-FAC `M^-1 = (A ⊗ B)^-1` strictly as the PCG preconditioner**!
   - Keeps `beta_eff` (clean curvature weight), `lam` (trust radius), and `M^-1` (conditioning) cleanly orthogonal with zero double-counting.
2. **Exact deterministic `A_t` and `B_t` (Q3 fix — drop Hutchinson probe noise!):**
   - Accumulate input covariance `A_t = Σ x x^T` across ALL wrong + ALL 7,500 clean tokens in forward passes, and output-gradient covariance `B_t = Σ g g^T` **exactly** via pre-activation adjoint hooks in VJP passes (zero `K = 8` probe variance!).
   - Keep full exact `1536^2` / `2048^2` factors on all attention/bridge layers, exact `1536^2` `A` + `diag(b)` on `ffn_gate`/`ffn_up`, and full `12288^2` `A_down` on `ffn_down` if memory allows (`~0.6 GB` on GPU 0) else `diag(a)` + exact `1536^2` `B_down`.
   - Apply explicit per-factor floor `max(λ_A, h_A)`, `max(λ_B, h_B)` (named `floored_factor_metric` in Lean `k2`, product bound `λ_A λ_B >= h_A h_B`).
3. **Mean-centered hull projection (`k1`) + target-aligned stop signal (`harmony_stop.py`):**
   - Mean-center `D - μ` inside `project_hull` (for donor mode) and align the stop signal strictly to the active target's distance (`hull` distance in donor mode; `teacher` distance vs `r_hint` resolution ball in same-problem hint mode), logging per-answer distance curves while keeping centroid logged for port `8793`.
4. **6 Clean Self-Evident Modules (zero 1,770-line monolith, zero duplicated wrong/clean lists):**
   - `harmony_tube.py` (pure `project_hull`, dead-zone target, same-problem `r_hint` ball)
   - `harmony_operator.py` (`ExactGGNOperator` + `ScalarPreconditioner` / `KFACPreconditioner`)
   - `harmony_solver.py` (`solve_block_pcg`, `select_ridge_cv`, `bf16_line_search`)
   - `harmony_stream.py` (`CausalStreamState` owning `x_cur`, `per_cur`, `base_kv`, `live_kv`, `nat_merges`)
   - `harmony_stop.py` (isolated, unit-tested computational stop signal)
   - `layerwise_harmony_path.py` (thin ~220-line `0a -> 34f` causal sweep)
5. **Phase 0 + Phase 5 Validation:**
   - Immediately after `v2` completes: standard unseen Half-1 + 90-question check + H4 WiSE-FT α-sweep + `σ_max` & stable-rank audit + `A_clean` spectrum & fault-axis overlap + 15-min Hint-Elicited Probe!
   - Once the winning target+solver clears `Clean-60-v2` (unseen greedy + `17–18/18` ordinary), stress-test with zero retuning on **mini Python code-tracing** (Stock `>= 50%` failure rate, 30+30 clean/wrong) before the one-shot opening of sealed `reserved-40b`.
