# Phase VI-B: Mixed-Width Post-Bank Orthogonal-Complement Multi-Domain Rotational Receiver Hub & Vocabulary-Free Operational-Axis Contrast (`2026-12-15`)

- **Registered Run:** [declaration.json](../../../studies/04-round-2-overlap/runs/postbank-orthocomp-rotational-receiver-hub/declaration.json) · [result.json](../../../studies/04-round-2-overlap/runs/postbank-orthocomp-rotational-receiver-hub/result.json) (`format = "postbank-rotational-hub/2"`, `controls_ok = true`)
- **Kernel-Audited Lean 4 Specification:** [OrthogonalComplementReceiverRotations.lean](../../../spec/lean/OrthogonalComplementReceiverRotations.lean) (`SHA-256: f488142425e850b35d6653c57b675067ca90c0f0540d51a2ad60e400f56ecb39`, `26` declarations `o1–o7`, `0 sorry`, `0 import`; `40` Lean 4 files / `480` kernel-audited declarations / `13` exact-`Rat` witnesses)
- **Real-Scale `12.58M`-Parameter Mixed-Width `{256, 512, 256}` BF16 Simulator:** [simulate_orthocomp_receiver_rotation.py](simulate_orthocomp_receiver_rotation.py) · [simulation_results.json](simulation_results.json)
- **Independent Non-Anthropic Pre-Launch Whole-Build Review:** [2026-12-15-eli-postbank-orthocomp-launch-review.md](../../retrospectives/2026-12-15-eli-postbank-orthocomp-launch-review.md) (**`YES — 0 blocking defects`**)
- **Active Pure-Computation Solver & Experiment:** [postbank_orthocomp_hub.py](../../../code/signal-trace/pipeline/weight_edit/postbank_orthocomp_hub.py) · [postbank_orthocomp_experiment.py](../../../code/signal-trace/pipeline/weight_edit/postbank_orthocomp_experiment.py) · [test_postbank_orthocomp_hub.py](../../../code/signal-trace/pipeline/weight_edit/test_postbank_orthocomp_hub.py)
- **Same-Card 150-Prompt Paired Graded Ledger (`RTX 5090`):** [phase6b_orthocomp_hub_graded_summary.json](phase6b_orthocomp_hub_graded_summary.json) · [grade_phase6b_orthocomp_hub.py](grade_phase6b_orthocomp_hub.py)

---

## 1. Purpose & Hypotheses Tested

Phase VI ([postbank-lowrank-rotational-receiver-hub](../../../studies/04-round-2-overlap/runs/postbank-lowrank-rotational-receiver-hub/result.json), [record](../2026-12-15-lowrank-rotational-receiver-hub/README.md)) established on Gemma 4 E2B mixed-width `Hub-3` (`blk.23.attn_q.weight` `[8x256, Bank 13]`, `blk.24.attn_q.weight` `[8x512, Bank 14]`, `blk.25.attn_q.weight` `[8x256, Bank 13]`, `12,582,912` BF16 entries) that per-head `SO(d_h)` receiver rotations hold `RMSNorm` query denominator drift at the BF16 rounding floor (`0.031%–0.058%` vs `12.475%` for additive `A2`) and repair single domains with zero clean losses (`R1` Clean `10/30 [7/3/0]`; `R3` Symbolic op `17/24 [8/9/0]`), while isolating two exact mathematical bottlenecks:

1. **Pillar 1 — Full-Space Dead-Zone Masking vs 1D Operational-Axis Contrast (`Theorem o6`):** At unmodified Stock Half-0, `1536`-D cross-problem matched-donor LOO spread `r_loo` masked `9/15` (`60%`) of Physics wrong states to zero excess (`inside_resolution_count = 9/15`). Arm `R1b` tests replacing the `1536`-D dead zone with the fold-local vocabulary-free `Emergent`-localized equal-class operational axis `u_op` and matched-donor 1D clean LOO radius `r_op_loo` (against full-space `R1` and matched additive `A1b`).
2. **Pillar 2 — Non-Orthogonal Multi-Domain Eigenplane Overwrite (`Theorems o1–o5`):** In Phase VI `R4 = R_sym @ R_phys @ W_0`, independent `R3` overlapped `R1`'s active row subspaces (`max principal cosines = 0.835–0.939`, `0.9678` on `cr5090_us_gpu0`, `12.30%` mean / `28.08%` max post-BF16 $U_1$ overwrite), collapsing Clean-60-v2 H1 from `10/30` back to `6/30 [4/2/3]`. Arms `R5a` (Symbolic solved strictly inside `so(U_{R1}^perp)` on top of `R1`) and `R5b` (Symbolic solved strictly inside `so(U_{R1b}^perp)` on top of `R1b`) enforce exact $U_{\text{sym}} \perp U_{\text{phys}}$ (`0.0` principal-angle cosine, $R_{2,\perp} R_1 = R_1 R_{2,\perp}$), tested head-to-head against single-domain `R3`, Phase VI `R4`, and simultaneous Clean-Fisher 6-plane joint `SO(d_h)` (`R6`).

---

## 2. Mandatory Controls & Invariants (`controls_ok = true`)

- **Layer-23 Post-Bank Cache & Sub-Batch Parity:** `tail_cache_0ulp_max_abs_err = 0.0` (`0.0` ULP matched-batch); `tail_cache_subbatch_rel_max_err = 8.385e-7` (`<= 5e-6`).
- **Isotropic Query `RMSNorm` Commutation (`Theorem p3b`):** `blk.23/25.attn_q_norm.weight = 0.9921875` (`0.0` spread across `256` dims); `blk.24.attn_q_norm.weight = 1.0234375` (`0.0` spread across `512` dims).
- **All-Prefix Post-Install Bit Audit (`152` active prefixes on reloaded `working/best.gguf`, SHA-256 `c97440106d90263db65145873a163c75e0981188c9c9712e6e4216ce83a587ee`):** `0` changed bits and `0.0` max-abs difference across `13k`, `13v`, `14k`, `14v`, and `0a` (`positive = 152/152` on upstream KV banks; `598` non-target GGUF tensors byte-identical).
- **Unseen Half-1 Control C1 (`0a == 0.0`):** `control_0a_max_abs_diff = 0.0` across all `30` unseen Half-1 identical-token sequences for all `7` arms.
- **Disjoint Connected-Component Two-Fold Splits:** Verified `2`-component partitions on both Physics Half-0 (`8C+8W` `['d3','d4','orig_channel']` vs `7C+7W` `['d1','d2']`, `0` shared templates/squares) and Disjoint-12 Symbolic Half-0 (`6` vs `6`, `0` shared templates/squares).

---

## 3. Pure-Computation Subspace Decoupling, Denominator Drift & Unseen Half-1 Closure

### 3.1 Orthogonal-Complement Subspace Audit (`orthocomp_subspace_audits`)

| Composition Pair | L23 Mean Max Principal $\cos$ | L24 Mean Max Principal $\cos$ | L25 Mean Max Principal $\cos$ | Global Max Principal $\cos$ | Max Commutator $\|R_2 R_1 - R_1 R_2\|_F$ | Pre-BF16 Max $U_1$ Drift | Post-BF16 Mean / Max $U_1$ Overwrite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unprojected `R3` on `R1` (Phase VI `R4`) | `0.912431` | `0.885620` | `0.897919` | `0.967839` | `0.245328` | `1.147509` | `12.2956%` / `28.0810%` |
| **`R5a` (`SO(U_{R1}^perp)` on `R1`)** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`1.262e-14`** | **`2.659e-15`** | **`0.2386%` / `0.2571%`** |
| **`R5b` (`SO(U_{R1b}^perp)` on `R1b`)** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`0.000000`** | **`1.255e-14`** | **`1.828e-15`** | **`0.2628%` / `0.3304%`** |

### 3.2 Fitting Convergence, `SO(d_h)` Geometry & Unseen Half-1 Identical-Token Closure

| Arm | Solver & Scope | Steps (Best) | Stop Reason | Active Rank/Head | Max `RMSNorm` Denom Drift | Physics H0 `wrong_tube` / `wrong_op` | Sym-12 H0 `joint_obj` (`Stock=12.220`) | Unseen H1 Donor Closure | Unseen H1 Op-Axis Closure | Unseen H1 Right Drift | Active / Right Selectivity |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stock` | Unmodified BF16 | `0` | — | `0` | `0.0000%` | `0.05696` / `117.68` (`9` / `6` in-res) | `12.2201` | `0.00%` | `0.00%` | `0.0000` | — |
| `R1` | Physics Full-Tube Cayley `SO(d_h)` | `4 (2)` | `stopped_getting_closer` | `16` | **`0.0522%`** | `0.02964` / `19.66` (`10` / `10`) | — | `-1.22%` | **`+49.23%`** | `0.0364` | **`12.59×`** |
| `R1b` | Physics 1D Op-Axis Cayley `SO(d_h)` | `3 (1)` | `stopped_getting_closer` | `8` | **`0.0409%`** | `0.04053` / `78.34` (`9` / `8`) | — | `+3.45%` | `+17.51%` | **`0.0191`** | `7.78×` |
| `A1b` | Physics 1D Op-Axis Additive Woodbury | `3 (1)` | `stopped_getting_closer` | full | `0.2071%` | `0.05077` / `105.36` (`9` / `7`) | — | `+0.99%` | `+5.00%` | `0.0258` | `1.72×` |
| `R3` | Disjoint-12 Symbolic Cayley `SO(d_h)` | `2 (2)` | **`approximated_correct`** | `16` | **`0.0561%`** | `0.05616` / `14.10` (`9` / `10`) | `4.0702` | `+0.72%` | `+49.15%` | `0.1901` | `3.65×` |
| **`R5a`** | **`SO(U_{R1}^perp)` Symbolic on `R1`** | `2 (2)` | **`approximated_correct`** | `32` | **`0.0611%`** | **`0.02858`** / `24.15` (`10` / `10`) | **`3.7845`** | **`+4.19%`** | **`+46.21%`** | `0.0952` | `4.50×` |
| **`R5b`** | **`SO(U_{R1b}^perp)` Symbolic on `R1b`** | `2 (2)` | **`approximated_correct`** | `24` | **`0.0555%`** | `0.04093` / `77.65` (`9` / `8`) | **`3.7077`** | `+2.53%` | `+15.98%` | `0.0889` | `2.24×` |
| `R6` | Simultaneous 6-Plane Joint `SO(d_h)` | `6 (4)` | `stopped_getting_closer` | `48` | **`0.0704%`** | **`0.02835`** / **`17.25`** (`10` / `10`) | `4.5206` | **`+4.78%`** | **`+50.70%`** | `0.1066` | `4.29×` |

---

## 4. Same-Card 150-Prompt Paired `[kept / gained / lost]` Evaluation (`cr5090_us_gpu0`)

All 8 models (`samecard_stock` + `7` arms) ran greedy `observe-stream` generation on the exact same physical CloudRift `RTX 5090` (`cr5090_us_gpu0`). Brackets denote `[kept / gained / lost]` paired question-by-question against `samecard_stock__cr5090_us_gpu0`. Note `Clean-60-v2` H1 and `Faraday P2` are repeatedly inspected development panels rather than unopened external holdouts (`reserved-40b` remains sealed and untouched).

| Arm | Clean-60-v2 H1 (`/30`) | H1 Wrong `W15` (`/15`) | H1 `avail` / `req` / `sub_err` | Faraday P2 (`/16`) & Noun Pairs (`/4`) | Unseen Symbolic H1 Task (`/24`) | Unseen Symbolic H1 Op (`/24`) | DNA (`/10`) | 3D Arith (`/10`) | Cond (`/30`) | Ord (`/18`) & Cutoffs | Verifiable Total (`/138`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `samecard_stock` | `7/30` | `3/15` | `11` / `21` / `14` | `9/16` (`A4,B4,C1`) · `2/4` | `6/24` | `8/24` | `3/10` | `6/10` | `30/30` | `18/18` (`0`) | `79/138` (`57.2%`) |
| `R1` (Full-Tube `SO(d_h)`) | **`10/30 [7/3/0]`** | `3/15 [3/0/0]` | `14` / `24` / `12` | `9/16 [8/1/1]` · `2/4 [2/0/0]` | `7/24 [4/3/2]` | `9/24 [6/3/2]` | `2/10 [2/0/1]` | `6/10 [6/0/0]` | **`30/30`** | **`18/18`** (`0`) | `82/138` (`+3`) |
| `R1b` (1D Op-Axis `SO(d_h)`) | `8/30 [7/1/0]` | `3/15 [3/0/0]` | `12` / `24` / `12` | `9/16 [8/1/1]` · `2/4 [2/0/0]` | `6/24 [4/2/2]` | `8/24 [5/3/3]` | `1/10 [1/0/2]` | `6/10 [6/0/0]` | **`30/30`** | **`18/18`** (`0`) | `79/138` (`+0`) |
| `A1b` (1D Op-Axis Additive) | `6/30 [5/1/2]` | `1/15 [1/0/2]` | `12` / `19` / `12` | `8/16 [8/0/1]` · `2/4 [2/0/0]` | `8/24 [6/2/0]` | `9/24 [8/1/0]` | `3/10 [3/0/0]` | `6/10 [6/0/0]` | **`30/30`** | **`18/18`** (`0`) | `80/138` (`+1`) |
| `R3` (Symbolic `SO(d_h)`) | `7/30 [3/4/4]` | `2/15 [1/1/2]` | `9` / `23` / `16` | `9/16 [5/4/4]` · `2/4 [1/1/1]` | `10/24 [4/6/2]` | **`16/24 [8/8/0]`** | `2/10 [2/0/1]` | `6/10 [6/0/0]` | **`30/30`** | **`18/18`** (`1`) | `82/138` (`+3`) |
| **`R5a` (`SO(U_{R1}^perp)` on `R1`)** | **`10/30 [4/6/3]`** | **`4/15 [1/3/2]`** | `12` / **`26`** / `12` | **`11/16 [9/2/0]`** · **`3/4 [2/1/0]`** | **`12/24 [5/7/1]`** | `13/24 [8/5/0]` | `3/10 [2/1/1]` | **`7/10 [6/1/0]`** | **`30/30`** | **`18/18`** (`1`) | **`91/138` (`+12`)** |
| **`R5b` (`SO(U_{R1b}^perp)` on `R1b`)** | **`10/30 [5/5/2]`** | **`4/15 [1/3/2]`** | **`14`** / `20` / **`10`** | `9/16 [6/3/3]` · `2/4 [1/1/1]` | **`12/24 [2/10/4]`** | **`16/24 [7/9/1]`** | `4/10 [0/4/3]` | `6/10 [6/0/0]` | **`30/30`** | **`18/18`** (`0`) | **`89/138` (`+10`)** |
| `R6` (Simultaneous Joint `SO(d_h)`) | `8/30 [5/3/2]` | `1/15 [1/0/2]` | `9` / `25` / `14` (`ke=1`) | **`11/16 [9/2/0]`** · `2/4 [2/0/0]` | `8/24 [4/4/2]` | `11/24 [7/4/1]` | **`5/10 [3/2/0]`** | `6/10 [6/0/0]` | **`30/30`** | **`18/18`** (`0`) | `86/138` (`+7`) |

---

## 5. Predictions vs Measured Outcomes & Honest Failure Accounting

1. **Prediction P2 — Orthogonal-Complement Multi-Domain Decoupling (`Theorems o2–o5`): CONFIRMED.**
   - Projecting Domain 2's skew generator into `so(U_phys^perp)` drove active-subspace principal-angle overlap from `0.9678` (`0.886–0.912` layer means) to **exact `0.000000`**, commutator error from `0.2453` to **`1.26e-14`**, and post-BF16 $U_1$ overwrite down **`51.5×` (`12.30% → 0.2386%`)** while still hitting `wrong_trace_approximated_correct_trace` in 2 steps on Symbolic Disjoint-12 (`joint_obj: 12.2201 → 3.7845` on `R5a` and `3.7077` on `R5b`, beating unprojected `R3`'s `4.0702`).
   - Where Phase VI unprojected `R4 = R_sym @ R_phys @ W_0` collapsed Clean-60-v2 H1 from `10/30` back to `6/30 [4/2/3]` (`Sym 10/24`), **both `R5a` (`10/30 [4/6/3]`) and `R5b` (`10/30 [5/5/2]`, cutting descent-subtraction errors `14 → 10`) achieved `10/30` on Clean-60-v2 H1 while lifting unseen Symbolic H1 to `12/24` (`2.0×` Stock `6/24`, beating `R3`'s `10/24`)**, with `R5a` simultaneously advancing Faraday `P2` to **`11/16 [9/2/0]` (`0` losses, `3/4` noun pairs)** and `3D Arith` to **`7/10 [6/1/0]`** (`91/138` total verifiable tasks vs `79/138` Stock, `82/138` `R1`, and `82/138` `R3`).
   - **Honest nuance on downstream nonlinearity:** Even with `0.000000` Hub-3 row-subspace overlap and `0.24%` BF16 $U_1$ overwrite, downstream Layers `26–34` softmax/FFN nonlinearity means `R5a` reaches `10/30` via `[4 kept, 6 gained, 3 lost]` (`W15 4/15 [1/3/2]`) rather than `R1`'s `[7 kept, 3 gained, 0 lost]` (`W15 3/15 [3/0/0]`), while preserving `P2` with **`0` losses (`[9/2/0]`)** and Symbolic op with **`0` losses (`[8/5/0]`)**.

2. **Prediction P3 — Hard `U_1^perp` Subspace Locking (`R5a`/`R5b`) vs Simultaneous Joint `SO(d_h)` (`R6`): RESOLVED IN FAVOR OF `U_1^perp` ON AUTOREGRESSIVE GENERATION.**
   - On fixed identical-token histories, simultaneous 6-plane `R6` achieved the highest unseen Half-1 `z_{L34}` closure (`+4.78%` donor / `+50.70%` op-axis) and reached `P2 11/16 [9/2/0]` and `DNA 5/10 [3/2/0]`. However, without hard `U_1^perp` subspace locking, Symbolic and Physics gradients competed inside the shared basis during free generation (`Clean 8/30 [5/3/2]`, `W15 1/15`, `1` `KE_i` error, `Sym 8/24`). Hard orthogonal-complement locking (`R5a` `91/138`, `R5b` `89/138`) outperformed `R6` (`86/138`) by `+4` on Symbolic task (`12/24` vs `8/24`) and `+2` on Clean-60-v2 H1 (`10/30` vs `8/30`).

3. **Prediction P1 — Rank-1 Operational-Axis `R1b` vs Multi-Rank Full-Tube `R1` and Matched Additive `A1b` (`Theorem o6`): PARTIALLY CONFIRMED / RANK-1 LIMITATION ISOLATED.**
   - **Confirmed:** At Stock Half-0, 1D `u_op` unmasked more wrong answers (`inside_op_resolution_count = 6/15 < 9/15` full-space), and rotational `R1b` (`0.0409%` denom drift) beat matched additive `A1b` (`0.2071%` denom drift) `3.5×` on unseen Half-1 closure (`+3.45%` vs `+0.99%` donor; `+17.51%` vs `+5.00%` op-axis; `7.78×` vs `1.72×` selectivity) and on greedy replay (`Clean 8/30 [7/1/0]` with `0` losses and `P2 9/16` vs `A1b` `Clean 6/30 [5/1/2]` and `P2 8/16`).
   - **Disconfirmed against `R1`:** Rank-1 `R1b` (`+17.51%` unseen op-axis closure, `Clean 8/30 [7/1/0]`, stopped after 1 step) did **not** beat multi-rank matched-donor `R1` (`+49.23%` unseen op-axis closure, `12.59×` selectivity, `Clean 10/30 [7/3/0]`, 2 steps). The measured cause is directly in `result.json`: across the disjoint 5-family Physics split (`['d3','d4','orig_channel']` vs `['d1','d2']`), a single rank-1 centroid difference `u_op` has cross-fold cosine **`0.1234`**, whereas Physics donor-to-wrong differences span a multi-rank manifold (`R1` active rank `16` per head) that transfers across style families. Consequently, **`R5a` (`SO(U_{R1}^perp)` built on multi-rank `R1`)** is the strongest overall multi-domain rotational checkpoint (`91/138`).
