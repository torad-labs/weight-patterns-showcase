# Front A — Composing `V1b Retain` Soft Blocker Removal (`18..26 W_O`) with the `3`-Matrix Post-Bank Capability Receiver Hub (`Q23..25`) & Symmetric Dual Four-Mate Equivariance (`R+A`) (December 14, 2026)

## 1. Purpose & Experimental Design
In our prior factorials:
- **`Arm V1b Retain`** (`18..26 W_O` soft blocker removal retaining `(I - L J) P` outside fitting inputs) broadened cross-domain OOD (`DNA 3 → 5–6/10`, `SymH1 6 → 9–11/24`, `C60-H1 7 → 14/30`), while
- **`Arm S5`** (`3`-Matrix Post-Bank Capability Receiver Hub `Q23, Q24, Q25` ONLY + Symmetric Dual Four-Mate `R+A`, `0` `W_O` edits) jumped unseen `Clean-60-v2` H1 to `21/30` (`req = 26/30`) and Faraday P2 to `13/16` (`8/8` Tier A).

Front A tests composing `W_O` Retain unblocking with post-bank `W_Q` receiver coupling across 4 factorial arms (`C1a, C1b, C2, C3`) + `samecard_stock` + `samecard_armV1b_Retain` on a dedicated CloudRift US `RTX 5090` (`f50940d6-f817-11f1-83c4-c784f94ed744`, destroyed immediately upon completion after `0.94 h`, `$0.84`; `0` active rentals):
1. **`Arm C1a` (`V1b Retain → 1-Step Hub3 Q23..25`):** Re-linearizes `Q23..25` on top of `V1b Retain` (`1` GN step, no Dual `R+A`).
2. **`Arm C1b` (`V1b Retain → 2-Step Hub3 Q23..25 + Dual R+A`):** Re-linearizes `Q23..25` with Symmetric Dual Four-Mate Equivariance (`R+A`) on top of `V1b Retain` (`6` post-bank tensors total: `3 W_O + 3 W_Q`? Note: `V1b` touches `5` `W_O` layers `{18, 19, 24, 25, 26}` + `3` `W_Q` layers `{23, 24, 25}` = `8 / 538` tensors).
3. **`Arm C2` (`V1b Retain → 2-Step Q20..26 + Dual R+A`):** Re-linearizes all `7` post-bank query matrices `Q20..26` with Dual `R+A` on top of `V1b Retain` (`12 / 538` tensors).
4. **`Arm C3` (`Reversed Order: S5 Hub3 Q23..25 Dual R+A → Post-20 Retain W_O [24a..26a]`):** Starts from `S5` (`Q23..25`) and applies gentle `Retain` blocker damping strictly to remaining post-`Q23` blockers (`24a H4, 26a H0, 25a H4, 24a H2`, omitting `18a/19a W_O` inside the block-19→24 address relay).

## 2. Lean-First Formalization (`spec/lean/ComposeHub3AndRetainUnblocking.lean`, `w1–w4`, `0 sorry`)
Kernel-audited via `lean --run spec/lean/ComposeHub3AndRetainUnblocking.lean` (`#print axioms` clean across `w1..w4`):
- **`w1_composed_retain_wo_and_hub3_wq_preserve_bank13_and_bank14_exact`:** Both `18..26 W_O` (`18 > 14`) and `20..26 W_Q` (`20 > 14`) lie strictly downstream of `Bank 13` and `Bank 14` (`keys_from = 15`), guaranteeing `0.0`-ULP `Bank 13/14` K/V drift under arbitrary composition.
- **`w2_retain_decomposition_matches_fitted_action_and_keeps_orthogonal_component`:** `P + L(Y - J P)` reproduces the exact fitted response of `L Y` when `J L = I` while preserving `(I - L J) P` on unseen directions.
- **`w3_downstream_unblocking_strictly_reduces_required_query_norm_sq`:** Increasing downstream `W_O` gain (`0 < g0 < g1`) strictly shrinks required `||ΔW_Q||_F^2` (`64 → 25/4` witness; empirically verified on `f50940d6`: `L23` mean `||g_Q||` rose **`+14.7%` [`0.9088 → 1.0428`]** after `V1b Retain`).
- **`w4_relinearizing_queries_after_wo_eliminates_cross_term_mismatch`:** Solving `W_Q` on the `W_O`-unblocked graph eliminates the bilinear cross-term `g1 * dq - g0 * dq = (g1 - g0) * dq`.

## 3. Fitted Half-0 Dual `R+A` Table & `0.0`-ULP `Bank 13/14` Audit (`compose_solve_summary.json`)
All 5 edited arms verified exact **`0.0`-ULP `Bank 13` & `Bank 14` key/value drift** across all 48 Four-Mate sequences and exact `0a == 0.0` byte preservation:

| Arm | `wrong_deficit_sq` | `clean_drift_sq` | `fric_drift_sq` | `req_drift_sq` | `star_r_drop_leak_sq` | `star_a_rise_leak_sq` | `joint_obj` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`stock`** | `279.879` | `0.000` | `0.000` | `0.0000` | `0.12855` | `0.04571` | `280.053` |
| **`prior_armS5` (`Hub3 Q23..25 Dual R+A`)** | `6.402` | `26.946` | `1.457` | `0.0773` | `0.04614` | `0.01371` | `35.121` |
| **`samecard_armV1b_Retain` (`18..26 W_O`)** | `192.344` | `1.798` | `0.035` | `0.1229` | `0.14559` | `0.04506` | `195.128` |
| **`Arm C1a` (`V1b → 1-Step Hub3 Q23..25`)** | `17.213` | `21.556` | `1.681` | `0.1329` | `0.15732` | `0.04668` | `41.439` |
| **`Arm C1b` (`V1b → 2-Step Hub3 Q23..25 Dual R+A`)** | **`4.382`** | `25.238` | **`0.867`** | `0.2193` | `0.04748` | `0.01241` | **`31.587`** |
| **`Arm C2` (`V1b → 2-Step Q20..26 Dual R+A`)** | **`1.587`** | `26.301` | **`0.813`** | `0.1998` | **`0.03457`** | **`0.00773`** | **`29.753`** |
| **`Arm C3` (`S5 → Post-20 Retain 24a..26a`)** | `6.677` | `26.846` | `1.461` | **`0.0780`** | `0.04612` | `0.01368` | `35.304` |

## 4. Same-GPU 150-Prompt Unseen & Cross-Domain Paired Ledger (`cr_frontA`)
`samecard_stock__cr_frontA` matched `samecard_stock__cr_frontB` **150/150 (`100.0%`) token-for-token**:

| Arm | `Clean-60-v2` Unseen H1 (`k+g-l`) | `W15` Unseen Wrong (`av / rq / dpr`) | Faraday P2 (`A/B/C`, `noun`) | DNA | Arith | Symbolic H1 (`op`) | Cond-30 | Ord-30 (`cut`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`samecard_stock`** | `7/30` (`av=11, rq=21, sub=14, dpr=4, clb=0`) | `3/15` (`5 / 11 / 2`) | `9/16` (`4/4/1`, `2/4`) | `3/10` | `6/10` | `6/24` (`8/24`) | `30/30` | `18/18` (`0`) |
| **`samecard_armV1b_Retain`** | `14/30` (`6k+8g-1l`, `sub=3, dpr=5`) | `5/15` (`9 / 8 / 4`) | `5/16` (`2/2/1`, `1/4`) | **`5/10`** | `6/10` | **`9/24` (`11/24`)** | `30/30` | `18/18` (`0`) |
| **`Arm C1a` (`V1b → 1-Step Q23..25`)** | `17/30` (`6k+11g-1l`, `sub=1, dpr=5, clb=1`) | `7/15` (`10 / 9 / 3`) | `6/16` (`3/2/1`, `1/4`) | `4/10` | `6/10` | **`10/24` (`12/24`)** | `30/30` | `18/18` (`0`) |
| **`Arm C1b` (`V1b → Hub3 Q23..25 Dual R+A`)** | **`21/30` (`7k+14g-0l`!, `sub=1, dpr=2, clb=2`)** | **`11/15` (`11 / 13 / 0`!)** | `9/16` (`5/2/2`, `1/4`) | **`5/10`** | `4/10` | `8/24` (`10/24`) | `30/30` | `18/18` (`0`) |
| **`Arm C2` (`V1b → Q20..26 Dual R+A`)** | **`21/30` (`7k+14g-0l`!, `sub=0, dpr=1, clb=1`)** | **`11/15` (`11 / 12 / 0`!)** | `6/16` (`3/2/1`, `1/4`) | **`5/10`** | `5/10` | `8/24` (`9/24`) | `30/30` | `18/18` (`0`) |
| **`Arm C3` (`S5 → Post-20 Retain 24a..26a`)** | **`21/30` (`5k+16g-2l`, `av=24, rq=25, sub=1`)** | `10/15` (`12 / 12 / 2`) | **`13/16` (`8/8 A, 3/4 B, 2/4 C`, `3/4`!)** | `3/10` | `6/10` | `7/24` (`8/24`) | `30/30` | `18/18` (`0`) |

## 5. Mechanistic Verdict on `W_O` Blocker Removal vs Pure Post-Bank `W_Q` Coupling
1. **Zero-Loss `Clean-60-v2` H1 (`7 kept + 14 gained - 0 lost = 21/30`) & `100%` Subtraction Elimination (`sub = 0/30` in `C2`, `W15 = 11/15` with `0/15` `req_dpr` in `C1b/C2`):** Composing `V1b Retain` with `Q23..25 + Dual R+A` (`Arm C1b`) or `Q20..26 + Dual R+A` (`Arm C2`) eliminated every single `Clean-60-v2` H1 loss (`0l`), repaired `11/15` (`73.3%`) unseen wrong cohort answers with `0` `drop+rise` errors on `W15`, and preserved `V1b`'s cross-domain `DNA` (`5/10`) and `SymH1` (`8/24`) gains.
2. **Why `18a/19a W_O` Trades Off Against Faraday P2 (`6–9/16` vs `13/16`):** `V1b Retain` edits `18a H3` and `19a H6` `W_O`, which sit directly inside the **block-19→24 prospective address relay** (`studies/04-round-2-overlap/runs/next-address-relay/README.md`). In `samecard_armV1b_Retain`, touching `18a/19a W_O` drops Faraday P2 from `9/16 → 5/16` (`noun = 1/4`), and downstream `Q23..25` (`C1b`) can only recover P2 back to `9/16`. By contrast, **`Arm C3`** (starting from `S5` `Q23..25` and restricting `W_O` Retain strictly to layers `24..26`, leaving `18a/19a` untouched!) keeps **`21/30` `Clean-60-v2` H1 (`avail = 24/30`, `req = 25/30`) AND `13/16` Faraday P2 (`8/8` [`100%`] Tier A, `3/4` noun pairs)** plus `7/24` Symbolic H1, `6/10` Arith, `30/30` Cond, and `18/18` Ord.
3. **Parsimony Winner for Physics Alone vs Multi-Domain:** Pure `3`-matrix `W_Q`-only `Arm S5` (`Q23..25 + Dual R+A`, `3 / 538` tensors) and `Arm C3` (`Q23..25 + gentle 24..26 W_O Retain`) tie at the top on Physics (`21/30` `Clean-60-v2` H1 + `13/16` Faraday P2 with `8/8` Tier A), proving `W_O` edits are not required when `Q23..25` is coupled directly; and for multi-domain capability repair without `W_O` relay interference, **Front B's `Arm B4` (`7`-matrix `Q20..26` `W_Q`-only Multi-Domain `Physics S5 + Symbolic Coupled`)** simultaneously lifts `Clean-60-v2` H1 (`7→18/30`), Faraday P2 (`9→12/16`, `3/4` noun pairs), Symbolic H1 (`6→11/24`, `M_time 17→22/24`), and Arithmetic (`6→7/10`).

## 6. Artifacts
- Lean 4 proof (`0 sorry`): [ComposeHub3AndRetainUnblocking.lean](../../../spec/lean/ComposeHub3AndRetainUnblocking.lean)
- Solver & grader: [run_compose_hub3_and_v1b_retain.py](run_compose_hub3_and_v1b_retain.py), [grade_compose_hub3_and_v1b_retain.py](grade_compose_hub3_and_v1b_retain.py)
- Summaries & responses: [compose_solve_summary.json](compose_solve_summary.json), [compose_hub3_and_v1b_retain_graded_summary.json](compose_hub3_and_v1b_retain_graded_summary.json), [eval_cr_frontA_summary.json](eval_cr_frontA_summary.json)
