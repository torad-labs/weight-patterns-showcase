# The independent reviewer 4-Paper Whole-Build & Methodological Review: Token-Dependence Audit & Focused Trace-Approximation Plan

- **Date:** November 28, 2026 (20:32 CT)
- **Reviewer:** The independent reviewer 4-Paper Reviewer subagent (`conversationId: 402e7110-90b0-4d2b-b117-b9dfd44ce945`, strictly read-only, CPU-only, `CUDA_VISIBLE_DEVICES=""`)
- **Scope:** Audit of `io-influence-path/7` ([README.md](../development/2026-11-28-token-dependence-audit/README.md)), 3-way decomposition & prior-lineage audit, reference eligibility (`expanded-004-h1`, `Clean-60-v2`, greedy addendum pairs), and [FOCUSED-EXPERIMENT-PLAN.md](../development/2026-11-28-token-dependence-audit/FOCUSED-EXPERIMENT-PLAN.md) against all 4 research papers, `STATE.md`, `round-2-method.json`, Nov 7 & Nov 26 journals, and Marcos's Nov 28 (19:55–20:04 CT) directives.
- **Verdict:** **CONDITIONAL YES (BLOCKED ON 6 CONCRETE FIXES BEFORE DECLARING / LAUNCHING STAGE 1)** — all 6 blockers subsequently incorporated into [FOCUSED-EXPERIMENT-PLAN.md](../development/2026-11-28-token-dependence-audit/FOCUSED-EXPERIMENT-PLAN.md) and [README.md](../development/2026-11-28-token-dependence-audit/README.md) (ready for the independent reviewer re-review alongside the Stage-1 prospective `declaration.json` once GPU 0 frees up).

---

## Executive Verdict (Verbatim Independent Review)

The core scientific direction—directly testing Marcos's 20:04 CT question ("can we move wrong-answer computational traces all the way, or very close, to fully correct reference traces?") via 538-tensor `full_graph.py` + `vector_chance(chance=0)` + `full_state.py` in a paired Arm 1A (Fresh On-Policy) vs Arm 1B (Teacher-Forced Fixed-Tokens) comparison—is **well-motivated, faithful to Paper 4 (P50 staged comparison & Eq. 1 with `beta = gamma = eps = 0`), and properly avoids reinventing prior infrastructure**.

However, **`FOCUSED-EXPERIMENT-PLAN.md` (draft reviewed at `60d5b6472c259851`) cannot be declared or launched as written** due to **6 concrete technical/methodological blockers** verified directly from code and Half-0 Stock traces:
1. Factually false `0a == 0.0` assumption under 538-tensor training (`token_embd` + `blk.0.attn_*` are trainable leaves!).
2. Unresolved loss-weighting contradiction (`raw 105-merge` vs `1/D_{CC,m}`, where naive `1/D_{CC,m}` blows up `per_layer_input` merges by `100x-1000x`).
3. `16.3%` prompt-template confound on the `reordered -> channel` greedy pair (`discovery-23-reordered-h1 -> discovery-21-channel-h1`) plus a Stage-2 `d1..d4` greedy impossibility (`all 16` greedy `Clean-60-v2` members have `drop = 2`).
4. Unspecified Arm 1B decode schedule (`observe-stream` `teacher_tokens` 1-token-at-a-time decode vs `ladder.py:142` batched prefill).
5. Unqualified `eta` transfer from sparse 70-tensor `chance > 0` (`residual-decomposition.json`) to dense 538-tensor `chance = 0` without Step-1 verification/recalibration.
6. Misapplied/underived stopping rule (`recovered_delay = 11` + `"after an initial recovery window"`), which conflicts with both `AGENTS.md` and Marcos's 20:04 CT RL-style collapse-and-recovery directive.

---

## 1. Verified Source Versions (Directly Read)
- **Git HEAD:** `2de62245132e663b6d436443a785d9d0bad58a99`
- **All 4 mandatory papers read directly (including equations & embedded equation PNGs):**
  - `a5761c87f7760d13` `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` (13 pp; Edit A/B/C/D eqs., step 235 vs 269, §9)
  - `10de7506371d4bc4` `reports/how-the-trace-derived-edit-works.pdf` (12 pp; `T = h'/|h'| - h/|h|`, `remaining = (orig + D) - cur`, §8.2, §9.3, §10)
  - `fced267c17a61c5d` `reports/how-the-path-edit-works.pdf` (15 pp; Eqs. (1)–(8), §5.1 `0a` token-embedding warning `0.253` vs `0.254`, §6.4, §7–§9)
  - `71cc3dfcfbf38689` `reports/Iterative_Learning_from_Computational_Traces.docx` (all P0–P72, Tables 0–1, and embedded equation PNGs `word/media/image{1,2,3}.png`: Eq. 1 `L_t(theta) = L_repair + beta L_keep + gamma L_behavior + eta||theta - theta_t||^2`, Eq. 2 `L_repair` hinge-squared, Eq. 3 `C_setup + n C_guided < n C_baseline`)
- **Audit, plan, method & code directly verified:**
  - `afda958cb906aa2e` `records/development/2026-11-28-token-dependence-audit/README.md`
  - `60d5b6472c259851` `records/development/2026-11-28-token-dependence-audit/FOCUSED-EXPERIMENT-PLAN.md`
  - `0f01be084b024eda` `records/development/2026-11-28-token-dependence-audit/prototype_v8.py`
  - `0138df0d379c8534` `code/signal-trace/pipeline/weight_edit/io_influence_path.py`
  - `60dc89b56ef34c1f` `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py`
  - `02efc72a73d0cb0c` `code/signal-trace/pipeline/weight_edit/vector_chance.py`
  - `6034d43c1f0c7c02` `code/signal-trace/pipeline/weight_edit/full_graph.py`
  - `43d68625db63eabb` `code/signal-trace/pipeline/weight_edit/full_state.py`
  - `0bec8b8e4f72894b` `code/signal-trace/pipeline/weight_edit/full_loss_maps.py`
  - `64b3bc3d063e0da2` `code/signal-trace/pipeline/weight_edit/validation_stopping.py`
  - `021ac3fc66dac29f` `code/signal-trace/pipeline/overlap/complete_overlap.py`
  - `642181ba553a42fc` `records/development/2026-11-17-final-experiment/run.py`
  - `6d456542b788d5b1` `studies/04-round-2-overlap/round-2-method.json`

---

## 2. Audit Verification of `io-influence-path/7`

### Confirmed Accurate
1. **Token-free solver vs teacher-forced replay:** Verified in `io_influence_path.py:67-96, 1544-1929`. Zero next-token cross-entropy, logits, unembedding, DTW, or text matching inside solver. `excl_0a` zeroes `0a`; `pass-1/half0-jloc.json` confirms `control_0a_max_abs_turn == 0.0` and `control_0a_max_abs_gain == 0.0`.
2. **`goal_t` shrinkage vs raw `act_closed_pct`:** Verified verbatim at `io_influence_path.py:696-706, 1289-1299`. Pass 1: `j_active` `-20.6%` (`1.593347 -> 1.265074`), `j_total` `-11.5%` (`1.409628`), while `median_active_sq_err_closed_pct = +5.71363%`, `j_stay = 0.144554`, `j_stay_intact = 0.058513` (`40.48%` of `j_stay`).
3. **Pass 1 `26a-34f` CV fold collapse:** Verified across all 18 matrices (positions 52–69) in `pass-1/build.jsonl` (`held_turn_closed_pct == 0.0`, `cv_wrong_rem_rms == 0.0`).
4. **Zero-ask staying-undo writes (`29a`, `32f`, `33f`):** Verified in **both** Pass 1 and completed `70/70` Pass 2 (`written = 52`, `pos_held_turn = 8`, `neg_held_turn = 17`, `zero_sig_written = ['29a', '32f', '33f']`). `33f` wrote `14.6M` values (`0.9438% dW/W`) in Pass 1 and `7.97M` (`0.2782%`) in Pass 2 strictly to undo upstream staying drift (with one CV fold crossing `G_L > 2 C_L` on gain while Full Half 0 had `sigma_gain == 0.0`).
5. **`j_stay_intact` pinning `AT_SIGN`:** Mechanically verified in `io_influence_path.py:527-533, 627, 1308`.

### Corrections & Blind Spots Caught by the independent reviewer
1. **Staying-weight multiplier:** `S_T_loc / C_T_loc = (s_Tw^2 + C_Tc_loc) / (s_Tw^2 / n_w + C_Tc_loc)` is strictly `< n_w` (`< 15x` on Full Half 0, `< 7-8x` on CV folds, typically `~8x` when `C_Tc_loc ≈ s_Tw^2/15`), AND `j_c_mean` (`line 1322`) uses `1 / C_Tc` (distinct smaller denominator), NOT `1 / C_T_loc`.
2. **Pass 2 negative `held_turn_closed_pct`:** Measures **opposite CV-fold residual against `act_d_target = cur + eta*(goal - cur)`**, not Full Half 0 vs `T_donors`. On Full Half 0, `25a, 23f, 21a, 15f` decreased in-sample `wrong_turn_rem_rms` while hurting the held-out CV fold (`halves_agree_cos = -0.0072` on `21a`, `+0.0429` on `25a`). True mechanism: **CV-fold overfitting + staying/gain dominance in `held_total_ratio`**.
3. **Count typo:** Completed `70/70` Pass 2 has `17/52` written matrices with `held_turn_closed_pct < 0` (not `17/42`).
4. **Batched prefill vs autoregressive decode in `ladder.py:142`:** `ladder.py:142` feeds `tokens = m['tokens'] + m['recorded'][:-1], max_tokens = 1` as batched prefill (`n_batch=128, n_ubatch=32`), differing from 1-token-at-a-time decode (`tube.py:1934` `teacher_tokens`).
5. **Reproducibility gap:** Save scripts generating `README.md` Tables 2A–2C under `records/development/2026-11-28-token-dependence-audit/`.

---

## 3. Independent CPU Verification of DTW Yardsticks & Candidate Pairs

The independent reviewer recomputed Half-0 Stock 70-merge DTW MSE (`D_CC nearest` median `0.072100`, `D_WC nearest` median `0.092439`, matching `README.md` to 6 decimal places) and measured prompt-template loss share across all 4 greedy Half-0 pairs:

| Candidate Pair (`W_0 -> C_ref`) | Prompt Templates (`q_W / q_C`) | Ans-only 70m MSE | Full (p+a) 70m MSE | **`prompt_loss_share`** | `0a` share (full) | `0a / 16a` (ans) |
|---|---:|---:|---:|---:|---:|---:|
| `discovery-23-reordered-h1 -> discovery-21-channel-h1` | `reordered (166) -> channel (172)` | `0.110489` | `0.093634` | **`16.3%`** | `7.8%` | `34.5x` |
| **`expanded-046-h1 -> expanded-039-h1`** | **`channel (172) -> channel (172)`** | `0.093137` | `0.065889` | **`0.3%`** | `7.1%` | `34.6x` |
| **`discovery-17-channel-h1 -> expanded-063-h1`** | **`channel (172) -> channel (172)`** | `0.092439` | `0.065664` | **`0.5%`** | `7.3%` | `35.2x` |
| **`expanded-095-h1 -> expanded-079-h1`** | **`channel (172) -> channel (172)`** | `0.119845` | `0.085092` | **`0.1%`** | `7.3%` | `37.4x` |

**105-merge squared-norm & chance inspection (`expanded-004-h1.npy` + `chance.npy[173:]`):**
- Median turn L2 norms: `0a = 1.40489`, `16a = 0.24415`, `0p = 0.04493`, smallest `pli = 0.014072` (`~10,000x` squared-norm span).
- Squared-chance medians: `attn = 0.000053`, `ffn = 0.000736`, `pli = 0.000000` (means `0.02095`, `0.03368`, `0.000162` — `130x-200x` smaller on `pli`).

---

## 4. Six Blockers & Resolution Mapping

1. **Blocker 1 (`0a == 0.0` false under 538 tensors):** Exclude merge `0` (`0a`) from the training objective (`m = 1..104`), remove false `0a == 0.0` label, and log `L_{0a}`, `L_{1..104}`, `||Delta token_embd||`, and `||Delta per_layer_token_embd||` every step in both arms.
2. **Blocker 2 (105-merge weighting & matching `D_CC` yardstick):** Reject naive `1/D_{CC,m}` across all 105 merges; optimize unweighted `chance = 0` MSE strictly on **answer-only positions across post-`0a` merges `m = 1..104`**; pre-compute the exact **matching-definition 104-merge answer-only `D_CC`** yardstick on `Clean-60-v2` Half 0; log `L_{1..104}`, `L_{0a}`, `L_{70m}`, and `1/D_{CC,m}`-normalized `L_{69m}` (`0f..34f`) read-only.
3. **Blocker 3 (Prompt-template mismatch & Stage-2 `d1..d4` greedy impossibility):** Switch Stage 1 primary pair to same-template greedy spotless **`expanded-046-h1 -> expanded-039-h1`** (`q_W = q_C = 172`, `prompt_loss_share = 0.3%`, `expanded-039-h1` 100% spotless) AND mask prompt positions out of DTW alignment & loss (keeping full prompt causal context in forward graph). Correct Stage 2A to the 4 greedy Half-0 `drop = 2` pairs (noting `d1/d3/d4` require fresh greedy acquisitions or seeded `temp = 0.65`).
4. **Blocker 4 (Arm 1B decode schedule):** Explicitly bind `observe-stream` `teacher_tokens` (`kind='conditional'`, 1-token-at-a-time autoregressive decode matching `tube.py:1934` and `full_parameters.py:178-189`), NOT `ladder.py:142` batched prefill.
5. **Blocker 5 (`eta` provenance & Step-1 recalibration):** Cite primary provenance (`vector-chance-loss-rise-diagnosis/native-first-bad/residual-decomposition.json`, `sqrt(9.4841e-9 / 1.3020e-7)` on sparse 70-tensor `chance > 0`), log Step-0->Step-1 `native_finite_sq / installed_JVP_sq` and realized vs JVP-predicted `Delta L`, and define exact single-step recalibration `eta_cal = sqrt(installed_JVP_sq / native_finite_sq)` if Step 1 overshoots.
6. **Blocker 6 (Stopping rule & `run.py` code traps + VRAM/MLflow):** Drop misapplied `recovered_delay = 11` and unnamed `"after an initial recovery window"`; use technical safety stops (`NaN`/`Inf`, 0-token capture, OOM, disk floor) + declared Stage-1 diagnostic step horizon with manual checkpoint inspection; handle all 5 `run.py` code traps (`run.py:120`, `583-586/760/767`, `native_events.py:62-63`, `continuation.py:31` `ended is True`, and pre-launch 16 GB VRAM check at `events = 940`); log DTW degeneracy diagnostics (`answer_steps`, `ended_by_itself`, `max_ref_multiplicity`, `max_cur_multiplicity`, `pairs_count`) and bind `pipeline.observability` (`research-operations/1`) + `verify_round2.py`.

---

## 5. Governance / Decision Boundary
- None of the 6 blockers require blocking on Marcos (all are within peer engineering authority under `AGENTS.md`).
- Stop and ask Marcos **only if** `verify_round2.py` requires formally editing `round-2-method.json` (rather than declaring Stage 1 as a scoped diagnostic under the existing method file).
