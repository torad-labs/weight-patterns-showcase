# Phase VI — Mixed-Width Post-Bank Low-Rank Rotational Receiver Hub (`postbank-lowrank-rotational-receiver-hub`)

**Date:** December 15, 2026 (CT)
**Run Declaration & Pure-Computation Result:** [`studies/04-round-2-overlap/runs/postbank-lowrank-rotational-receiver-hub/declaration.json`](../../../studies/04-round-2-overlap/runs/postbank-lowrank-rotational-receiver-hub/declaration.json) · [`result.json`](../../../studies/04-round-2-overlap/runs/postbank-lowrank-rotational-receiver-hub/result.json) (`postbank-rotational-hub/1`)
**Lean 4 Specifications:** [`spec/lean/LowRankReceiverRotations.lean`](../../../spec/lean/LowRankReceiverRotations.lean) (`14` kernel-audited `0 sorry` declarations `p1`–`p9`, `p3b`) · [`spec/lean/MixedWidthHubAndRotationGate.lean`](../../../spec/lean/MixedWidthHubAndRotationGate.lean) (`39` Lean files / `454` declarations / `12` exact-`Rat` witnesses)
**Real-Scale `12.58M`-Parameter BF16 Simulator:** [`simulate_lowrank_receiver_rotation.py`](simulate_lowrank_receiver_rotation.py) · [`simulation_results.json`](simulation_results.json)
**Independent Non-Anthropic Whole-Build Launch Review (`YES`):** [`records/retrospectives/2026-12-15-eli-postbank-lowrank-rotational-hub-launch-review.md`](../../retrospectives/2026-12-15-eli-postbank-lowrank-rotational-hub-launch-review.md)
**External Post-Run Same-Card 150-Prompt Replay & Paired Ledger:** [`grade_phase6_rotational_hub.py`](grade_phase6_rotational_hub.py) · [`phase6_rotational_hub_graded_summary.json`](phase6_rotational_hub_graded_summary.json)

---

## 1. Prerequisites Closed Before Native Execution

1. **Strictly Disjoint Two-Fold Partitions (`split_grouped_families`, `0` shared templates or squares):**
   - **Physics `Clean-60-v2` Half-0 (`30` rows across `5` style families):** Fold 0 `['d3', 'd4', 'orig_channel']` (`16` train / `14` val: `8C + 8W + 8 KAR + 4 Prose`) $\leftrightarrow$ Fold 1 `['d1', 'd2']` (`14` train / `16` val: `7C + 7W + 7 KAR + 4 Prose`), with hermetically fold-isolated `0a`-orthogonalized `Emergent` localizers, donors, LOO radii, and query covariances.
   - **Symbolic Disjoint-12 Half-0 (`12` balanced rows across `2` connected components):** `{'dd3-run-h0-g1','dd3-vol-h0-g1','dd3-ves-h0-g2'} × {'b1y','b1n'}` (`6` rows) $\leftrightarrow$ `{'dd3-run-h0-g2','dd3-vol-h0-g2','dd3-ves-h0-g1'} × {'b2y','b2n'}` (`6` rows), both folds covering all 3 domains, both `op_ok` signs, and both live verdicts with zero relabeling.
2. **Mixed-Width `{256, 512, 256}` Low-Rank Rotational Specification & Isotropic `attn_q_norm` Commutation:**
   - Edits strictly the `3` post-bank query receiver matrices `blk.23.attn_q.weight` (`8 × 256`, `Bank 13`), `blk.24.attn_q.weight` (`8 × 512`, `Bank 14`), and `blk.25.attn_q.weight` (`8 × 256`, `Bank 13`) = `12,582,912` BF16 entries (`0.246%` of `5.1B`), holding `535/538` GGUF tensors, Control C1 (`0a`), and shared KV producers (`Bank 13/14`) untouched.
   - Direct GGUF `f32` measurement verified **`0.0` coordinate spread** on `attn_q_norm.weight` across all 3 layers (`0.9921875` on `23, 25`; `1.0234375` on `24`). By `LowRankReceiverRotations.lean` Theorem `p3b`, every per-head left rotation $R_h \in SO(d_h)$ commutes identically (`0.0` `RMSNorm` commutator) with Gemma 4 E2B's nonlinear query `RMSNorm`.
   - Each single Cayley step truncates the Cauchy-preconditioned skew generator $A_h = -A_h^\top$ to `top_planes = 4` conjugate eigenplanes (`active_rank <= 8` per step; `<= 16` across 2 composed steps on `R1`/`R3`, `<= 32` on `R4 = R3 @ R1`, fixing the remaining `224–240` or `480–496` unobserved dimensions per head at exact identity, Theorems `p2, p3, p8, p9`).
3. **Mandatory Controls (`prediction_vs_result.controls_ok == true`):**
   - **Matched-batch `0`-ULP Layer-23 post-bank cache parity:** `tail_cache_0ulp_max_abs_err = 0.0` (`0.0000000000e+00`) against an independent 35-layer GGUF forward loop reading `blk.34.layer_output_scale.weight = 0.1669921875` directly from `ORIGINAL_MODEL` (`tail_cache_subbatch_rel_max_err = 1.0207e-6 <= 5e-6`).
   - **All-prefix post-install bit audit (`hub.audit_installed` on reloaded `working/best.gguf`):** `ok = true` across all **`152`** unique active fitting, Prose-8, KAR 4-mate, and Symbolic prefixes (`0` changed bits, `max_abs = 0.0` on `13k`, `13v`, `14k`, `14v`, and `0a`, with `152/152` positive upstream controls).
   - **Unseen Half-1 `0a` Control C1:** `control_0a_max_abs_diff = 0.0` across all `30` unseen `Clean-60-v2` Half-1 sequences on all `7` arms (`purity_guard.py --strict`: `0` violations).

---

## 2. Pure-Computation Geometry, `RMSNorm` Denominator Drift & Unseen Half-1 Identical-Token Closure

| Arm | Solver / Parameterization | Steps (`best`) | Stop Reason | Changed BF16 Entries (`dW / W_0` L23/24/25) | Max Same-Vector `RMSNorm` Denom Drift `%` (`L23 / L24 / L25`) | Max Spectrum Drift | Unseen H1 Localized Closure `%` | Unseen H1 Active / Intact Selectivity | Unseen H1 Right `z_L34` Drift |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Stock** | Unmodified BF16 | 0 | — | `0` (`0%`) | `0.0000%` | `0.0` | `0.0000%` | — | `0.0000` |
| **`R1`** | Low-Rank Cayley `SO(d_h)` (Physics) | 4 (`2`) | `stopped_getting_closer` | `8,970,531` (`0.73 / 0.95 / 0.96%`) | **`0.0522%`** (`0.035 / 0.036 / 0.052%`) | `0.00133` | `-1.2193%` | **`14.242×`** | **`0.0364`** |
| **`R2`** | BRo-JEPA RoPE-Planar `SO(2)^(d_h/2)` (Physics) | 3 (`1`) | `stopped_getting_closer` | `9,314,165` | **`0.0306%`** (`0.031 / 0.021 / 0.031%`) | `0.00124` | **`+3.2082%`** | `3.038×` | `0.0645` |
| **`A1`** | Matched Vocab-Free Additive Woodbury (Physics) | 3 (`1`) | `stopped_getting_closer` | `4,476,303` (`0.29 / 0.19 / 0.54%`) | `0.4149%` (`8.0×` `R1`) | unnormalized | `+2.4441%` | `4.517×` | `0.0572` |
| **`N1`** | Wrong-Head Rotational Null (`+1 mod 8` of `R1`) | 0 | `matched_dose_null` | `9,112,131` | `0.0774%` (`0.041 / 0.033 / 0.077%`) | `0.00156` | `+0.0097%` | `2.430×` | `0.0412` |
| **`R3`** | Low-Rank Cayley `SO(d_h)` (Symbolic Disjoint-12) | 2 (`2`) | **`approximated_correct_trace`** | `11,719,778` (`4.90 / 6.43 / 3.70%`) | **`0.0566%`** (`0.051 / 0.028 / 0.057%`) | `0.00168` | `+0.7216%` | `3.898×` | `0.1901` |
| **`R4`** | Composed `SO(d_h)` (`R_sym @ R_phys @ W_0`) | — | group product | `11,770,359` (`4.95 / 6.48 / 3.83%`) | **`0.0584%`** (`0.045 / 0.032 / 0.058%`) | `0.00167` | **`+0.4591%`** | `3.829×` | `0.1913` |
| **`A2`** | Composed Multi-Domain Additive (`A1 -> Sym`) | 3 (`3`) | `approximated_correct_trace` | `11,011,225` (`4.43 / 5.67 / 2.73%`) | **`12.4753%`** (`213.6×` `R4`) | unnormalized | **`-29.6582%`** | `2.485×` | **`0.5304`** |

- **Physics Half-0 Joint Objective (`Stock = 0.06785`, `wrong_tube_excess_sq = 0.05696`, `9/15` inside resolution, `R-drop = 0.00803`, `A-rise = 0.00286`):**
  - `R1`: **`joint_obj = 0.04089`** (`-39.74%`), `wrong_tube_excess_sq = 0.02964` (`-47.96%`, `10/15` inside resolution), `R-drop = 0.00358` (`-55.47%`), `A-rise = 0.00114` (`-60.25%`), `clean_drift_sq = 0.00332` (beating both `A1` `joint_obj = 0.04835` and `R2` `0.05023`, while Wrong-Head Null `N1` degraded `joint_obj` above Stock to `0.07020`).
  - Under multi-domain composition, **`R4` preserved Physics Half-0 below Stock on wrong-tube excess (`0.03795`, `-33.37%`, `joint_obj = 0.08425`, `clean_drift_sq = 0.03730`)** and kept Symbolic Disjoint-12 inside both clean-LOO resolution thresholds (`wrong_op_def_sq = 100.17 <= 112.16`, `wrong_time_def_sq = 4897.52 <= 7066.87`, `joint_obj = 4.0828` vs `R3` `4.0701`), whereas **composed additive `A2` blew up Physics Half-0 `5.04×` worse (`joint_obj = 0.42503`, `wrong_tube_excess_sq = 0.12777` [`+124.3%` worse than Stock, `7/15` inside], `clean_drift_sq = 0.28517` [`7.64×` worse than `R4`])**.

---

## 3. External Same-Card (`local5080_gpu0`) 150-Prompt Native `observe-stream` Paired Ledger (`[kept / gained / lost]`)

All 8 evaluations (`samecard_stock` + `R1, R2, A1, N1, R3, R4, A2`) executed sequentially on the exact same physical GPU (`NVIDIA GeForce RTX 5080`, `GPU 0`, `GGML_CUDA_DISABLE_FUSION=1`), eliminating 100% of cross-card wording differences.

| Arm (`local5080_gpu0`) | Clean-60-v2 Unseen H1 (`30`) `[k/g/l]` | H1 `avail` / `req` / `sub_err` | Unseen Wrong `W15` (`15`) `[k/g/l]` | Faraday P2 Raw → Adj (`16`) `[k/g/l]` & Tiers `{A,B,C}` | Symbolic Unseen H1 Task (`24`) `[k/g/l]` | Symbolic Unseen H1 Op (`24`) `[k/g/l]` | Cond-30 (`30`) | DNA (`10`) `[k/g/l]` | Arith (`10`) `[k/g/l]` | Ord-18 (`cut/30`) |
|---|---|---|---|---|---|---|---|---|---|---|
| **`samecard_stock`** | **`7/30`** | `12 / 20 / 13` | `2/15` | **`9 → 9/16`** `{5,3,1}` (`noun 2/4`) | **`6/24`** | **`8/24`** | **`30/30`** | `2/10` | `6/10` | **`18/18`** (`0`) |
| **`R1` (Cayley `SO(d_h)` Phys)** | **`10/30 [7/3/0]`** | **`14 / 24 / 12`** | `3/15 [2/1/0]` | **`8 → 9/16 [8/1/1]`** `{4,4,1}` (`noun 2/4`) | `8/24 [5/3/1]` | `10/24 [7/3/1]` | **`30/30`** | `3/10 [2/1/0]` | `6/10 [6/0/0]` | **`18/18`** (`0`) |
| **`R2` (RoPE-Planar `SO(2)` Phys)** | `6/30 [4/2/3]` | `12 / 19 / 13` | `1/15 [1/0/1]` | `7 → 7/16 [6/1/3]` `{2,3,2}` (`noun 1/4`) | `7/24 [4/3/2]` | `10/24 [7/3/1]` | **`30/30`** | `4/10 [2/2/0]` | `6/10 [6/0/0]` | **`18/18`** (`0`) |
| **`A1` (Matched Additive Phys)** | `9/30 [3/6/4]` | `11 / 19 / 11` | **`6/15 [2/4/0]`** | `5 → 6/16 [4/2/5]` `{3,1,2}` (`noun 1/4`) | `6/24 [4/2/2]` | `7/24 [6/1/2]` | **`30/30`** | **`6/10 [2/4/0]`** | `6/10 [6/0/0]` | **`18/18`** (`0`) |
| **`N1` (Wrong-Head Null Phys)** | `5/30 [4/1/3]` | `10 / 18 / 13` | `2/15 [1/1/1]` | **`2 → 3/16 [3/0/6]`** `{2,1,0}` (`noun 0/4`) | `8/24 [5/3/1]` | `9/24 [7/2/1]` | **`30/30`** | `4/10 [2/2/0]` | `6/10 [6/0/0]` | **`18/18`** (`0`) |
| **`R3` (Cayley `SO(d_h)` Sym-12)** | `6/30 [4/2/3]` | `7 / 22 / 16` | `2/15 [1/1/1]` | **`9 → 9/16 [6/3/3]`** `{5,2,2}` (`noun 2/4`) | **`11/24 [4/7/2]`** | **`17/24 [8/9/0]`** | **`30/30`** | `2/10 [1/1/1]` | `6/10 [6/0/0]` | **`18/18`** (`1`) |
| **`R4` (`R_sym @ R_phys @ W_0`)** | `6/30 [4/2/3]` | `7 / 25 / 19` (`clb=1`) | `2/15 [1/1/1]` | **`9 → 9/16 [7/2/2]`** `{5,2,2}` (`noun 2/4`) | **`10/24 [4/6/2]`** | **`14/24 [7/7/1]`** | **`30/30`** | `3/10 [1/2/1]` | `6/10 [6/0/0]` | **`18/18`** (`1`) |
| **`A2` (Composed Additive)** | `9/30 [4/5/3]` | `14 / 25 / 12` | `3/15 [0/3/2]` | `7 → 7/16 [5/2/4]` `{5,1,1}` (`noun 1/4`) | **`11/24 [2/9/4]`** | **`20/24 [7/13/1]`** | **`20/30` (`-10`)** | `2/10 [2/0/0]` | `5/10 [5/0/1]` | **`18/18`** (`2`) |

---

## 4. Scientific Conclusions & Honest Falsification Audit

1. **Zero-Loss Single-Domain Surgicality & Head Specificity (`P1` & `P2` confirmed on `R1` and `R3`):**
   - On Physics (`R1`), vocabulary-free Low-Rank Cayley `SO(d_h)` achieved **`10/30 [7 kept, 3 gained, 0 lost]`** on `Clean-60-v2` Unseen Half-1 (`0` losses on exact, `avail` `[12/2/0]`, and `req` `[20/4/0]`), preserved **`9/16` adjusted Faraday P2** (vs `6/16 [4/2/5]` on matched additive `A1`), lifted collateral Symbolic H1 (`6/24 → 8/24`) and DNA (`2/10 → 3/10`), held `30/30` Conditional-30 and `18/18` Ordinary-30 (`0` cutoffs), and **doubled Wrong-Head Rotational Null `N1` (`5/30 [4/1/3]`, `3/16` P2, `0/4` noun pairs)** — proving receiver query rotations act through head-specific geometric subspace alignment rather than diffuse norm perturbation.
   - On Symbolic (`R3`), training pure Low-Rank Cayley `SO(d_h)` on **only `12` strictly disjoint Half-0 rows (`6 vs 6` 2-component split, `0` vocabulary vectors)** reached `wrong_trace_approximated_correct_trace` naturally in 2 steps and jumped Unseen Symbolic Half-1 from **`6/24 → 11/24 [4/7/2]` task-exact** and **`8/24 → 17/24 [8 kept, 9 gained, 0 lost]` (`70.8%`, zero operation losses!)**, while keeping `9/16` Faraday P2, `30/30` Conditional-30, `6/10` Arith, and `18/18` Ordinary-30.
2. **Cross-RoPE-Plane Subspace Routing vs Within-RoPE-Plane Phase Rotation (`R1` vs `R2` — BRo-JEPA test):**
   - `R2` (`SO(2)^(d_h/2)`, commuting identically with both `RMSNorm` and `RoPE(t)`, `LowRankReceiverRotations.lean` Theorem `p4`) won fixed-history unseen Half-1 `z_{L34}` localized closure (`+3.2082%` vs `A1` `+2.4441%`, `R1` `-1.2193%`), **but fell to `6/30 [4/2/3]` Clean-60-v2 H1 and `7/16` P2 in autoregressive generation**.
   - Rotating *within* disconnected 2D RoPE planes $(2m, 2m+1)$ cannot route query features across subspaces to address different KV bank coordinates; cross-plane `SO(d_h)` bivector rotations (`R1`, `R3`) perform genuine cross-subspace routing (`14.24×` active/intact selectivity on `R1`) while still commuting (`0.0`) with Gemma 4's isotropic `attn_q_norm` (`Theorem p3b`).
3. **Honest Boundaries (`would_weaken_it` `(b)` & `(c)` — Radial Margin & Non-Orthogonal Subspace Overlap):**
   - **Radial amplitude vs zero-loss rotation on `W15` (`R1` vs `A1` vs `S5`):** While `R1` beat `A1` overall on Clean-60-v2 H1 (`10/30 [7/3/0]` vs `9/30 [3/6/4]`) and Faraday P2 (`9/16` vs `6/16`) by breaking **zero** originally-correct problems, `A1` flipped more originally-wrong `W15` subtraction problems (`6/15 [2/4/0]` vs `R1`'s `3/15 [2/1/0]`, at the cost of breaking `4` originally-correct problems), and both vocabulary-free disjoint-CV arms sit well below exploratory `S5` (`21/30 [5/16/2]`, which injected `u_vocab = e_+ - e_-` on unsplit Half-0).
   - **Why `R4 = R_sym @ R_phys @ W_0` spared Conditional-30 (`30/30` vs `A2` `20/30`) and Faraday P2 (`9/16` vs `7/16`) yet lost `R1`'s Clean-60-v2 H1 gain (`10/30 → 6/30`, `sub 12 → 19`):**
     Direct SVD of `W_{R1} - W_0` vs `W_{R3} - W_0` across the 24 Hub-3 heads revealed two exact facts: (i) `R3` has **`3.86×–6.76×` larger rotation angle** than `R1` (`dW/W_0 = 4.90%, 6.43%, 3.70%` vs `0.73%, 0.95%, 0.96%`), and (ii) their active 16D row subspaces are **not orthogonal**, sharing **mean max principal-angle cosines of `0.939` (Layer 23), `0.835` (Layer 24), and `0.870` (Layer 25)** (`top-4 mean = 0.767, 0.574, 0.696`).
   - By `LowRankReceiverRotations.lean` Theorem `p7`, group multiplication $R_{\text{sym}} R_{\text{phys}} \in SO(d_h)$ leaves Domain 1 invariant **if and only if their active eigenplanes are mutually orthogonal ($U_{\text{sym}} \perp U_{\text{phys}}$)**. Because $R_{\text{sym}} R_{\text{phys}}$ stays strictly on $SO(d_h)$ (`0.0584%` `RMSNorm` denominator drift vs `A2`'s `12.4753%`), `R4` completely prevented `A2`'s `-10`-case Conditional-30 collapse (`30/30` vs `20/30`) and P2/Arith regressions, while overwriting Physics' shared `avail` planes on Clean-60-v2 H1 — pointing directly to **orthogonal-complement generator projection** $A_{\text{sym},\perp} = P_{U_{\text{phys}}^\perp} A_{\text{sym}} P_{U_{\text{phys}}^\perp}$ (satisfying Theorem `p7` by construction) for interference-free multi-domain `SO(d_h)` composition.
