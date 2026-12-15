# Stage 1B: Out-of-Sample Donor-Free Intra-Trajectory Validation & Surgical `memfd` PLE-Mask Ablations

**Date:** December 2, 2026 (05:10–05:50 AM CT)  
**Mode:** Strictly read-only evaluation (`0` training steps, `0` repo weight files modified, temporary `/tmp/stage1b-runc` cleaned via `trash`, `verify_round2.py`: `no drift`).  
**Master Session Catalog:** [`../2026-12-02-session-experiments-master-index/README.md`](../2026-12-02-session-experiments-master-index/README.md)

## Scripts & Saved Data Artifacts
- [`run_stage1b1_half1_intra.py`](run_stage1b1_half1_intra.py) → [`stage1b1_unseen_half1_results.json`](stage1b1_unseen_half1_results.json)
- [`run_stage1b2_ple_mask_p2.py`](run_stage1b2_ple_mask_p2.py) → [`stage1b2_ple_mask_p2_results.json`](stage1b2_ple_mask_p2_results.json)

---

## 1. Stage 1B-1: Out-of-Sample Unseen `Clean-60-v2` Half 1 (`15 C_clean + 14 W_clean`)

`Gemma4TraceModel.raw_forward` passed the `observe-stream` `33f` `S2_pre` parity gate (`cos = 0.999948`) and exact `0a` identical-token control (`max_0a_diff = 0.0` on `stock`, `d1`, `run_c`, `harmony_v2`, `harmony_v2_no_ple`).

### 1.1 Out-of-Sample Stock Replication Across Merges (Zero Donors, Zero `W_tok`, Zero `+/-` in `0a`)

| Merge | `cos(S1, S2_pre)` `C_clean` | `cos(S1, S2_pre)` `W_clean` | `S1 ↔ S2_pre` AUROC (All / `cleanv2` / `hist`) | `cos(S2_pre, S3_pre)` `C_clean` | `cos(S2_pre, S3_pre)` `W_clean` | `S2_pre ↔ S3_pre` AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **`0a` (Token Control)** | `+0.7711` | `+0.7716` | `0.5286` / `0.5727` / `0.7500` | `+0.8036` | `+0.7576` | `0.4857` |
| `13f` (Sliding Neck FFN) | `+0.7112` | `+0.7141` | `0.4762` / `0.4727` / `0.4375` | `+0.6771` | `+0.6377` | `0.4000` |
| `14f` (Global Neck FFN) | `+0.9184` | `+0.9135` | `0.3143` / `0.3636` / `0.0000` | `+0.9022` | `+0.9038` | `0.5476` |
| `16a` (Stage-II Gateway) | `+0.7187` | `+0.7314` | `0.6762` / `0.6000` / `1.0000` | `+0.6180` | `+0.6114` | `0.4905` |
| `20f` (Mid Stage-II FFN) | `+0.8221` | `+0.8154` | `0.2952` / `0.3818` / `0.0000` | `+0.8413` | `+0.8425` | `0.4762` |
| `24f` (Stage-II FFN) | `+0.4560` | `+0.4357` | `0.3714` / `0.5545` / `0.0000` | `+0.5963` | `+0.6642` | `0.7429` |
| `29a` (Late Attn Control) | `+0.8670` | `+0.8291` | `0.2476` / `0.3545` / `0.0000` | `+0.8161` | `+0.7902` | `0.3524` |
| `29f` (Late Stage-II FFN) | `+0.2640` | `+0.2842` | `0.6571` / `0.7727` / `0.7500` | `+0.2946` | `+0.4577` | **`0.8619`** |
| `30f` (Late Stage-II FFN) | `+0.2294` | `+0.2372` | `0.6095` / `0.6909` / `0.0000` | `+0.3220` | `+0.5009` | **`0.8238`** |
| `32a` (Late Attn Control) | `+0.8407` | `+0.7979` | `0.3095` / `0.3909` / `0.0000` | `+0.7264` | `+0.7422` | `0.5762` |
| `32f` (Late Stage-II FFN) | `+0.1896` | `+0.2147` | `0.5857` / `0.8091` / `0.0000` | `+0.2543` | `+0.4531` | **`0.8381`** |
| `32p` (Late PLE Control) | `+0.5570` | `+0.5583` | `0.5476` / `0.4182` / `0.8750` | `+0.7316` | `+0.6565` | `0.4190` |
| **`33f` (Late Stage-II FFN)** | **`+0.4484`** | **`+0.5244`** | **`0.9286` / `0.9727` / `0.8125`** | **`+0.4161`** | **`+0.6142`** | **`0.8952`** |
| `33p` (Late PLE Control) | `+0.9791` | `+0.9791` | `0.5000` | — | — | `0.4810` |

### 1.2 Identical-Token `33f` Comparison Across Edited Checkpoints & PLE Masks (`stage1b1_unseen_half1_results.json`)

| Model State | `max_0a_diff` | `33f` `S1 ↔ S2_pre` AUROC (All / `cleanv2`) | `33f` `S2_pre ↔ S3_pre` AUROC | `C_clean` `cos(S2_pre, S4_climb)` | `W_rms_move` at `33f` `S2_pre` | `C_rms_drift` at `33f` `S2_pre` | `W/C` Selectivity |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`stock`** | `0.0` | **`0.9286` / `0.9727`** | **`0.8952`** | `+0.4092` | `0.00000` | `0.00000` | — |
| `d1` (`16a` only) | `0.0` | `0.9286` / `0.9727` | `0.8952` | `+0.4092` | `0.00098` | `0.00134` | `0.733×` |
| `a2_path` (`L0–8` + `0a`) | `1.26e-2` | `0.9857` / `0.9727` | `0.8429` | `+0.3904` | `0.09481` | `0.07171` | `1.322×` |
| **`run_c`** (`clean60-c-livediff`) | `0.0` | **`0.9333` / `0.9727`** | **`0.8952`** | `+0.4083` | `0.01751` | **`0.01135`** | **`1.543×`** |
| `subspace_v2` (unmasked) | `8.55e-6` | **`0.7238`** / `0.9182` | `0.8524` | `+0.4048` | `0.07749` | `0.05529` | `1.401×` |
| **`subspace_v2_no_ple_scale`** | `8.55e-6` | **`0.9381` / `0.9818`** | **`0.8857`** | `+0.4073` | `0.01518` | **`0.01406`** | `1.080×` |
| `harmony_v2` (unmasked) | `0.0` | `0.8095` / `0.8818` | `0.8000` | **`+0.4339`** | `0.14076` | `0.12902` | `1.091×` |
| **`harmony_v2_no_ple`** | `0.0` | **`0.8429` / `0.9000`** | `0.7857` | **`+0.4195`** | `0.13263` | `0.12169` | `1.090×` |

- Unmasked `subspace_v2` degraded unseen `Half 1` `33f` `S1 ↔ S2_pre` `AUROC` from `0.9286` down to **`0.7238`**. Reverting only `blk.*.{inp_gate,proj,post_norm,layer_output_scale}.weight` in RAM `memfd` restored `AUROC` to **`0.9381`** (`0.9818` on `cleanv2`) and cut `C_rms_drift` `3.9×` (`0.0553 → 0.0141`).
- Unmasked `harmony_v2` inflated `C_clean` `cos(S2_pre, S4_climb)` (`+0.4092 → +0.4339`, reflecting its Step-4 climb-addition bug); reverting the `105` PLE tensors pulled `S2_pre ↔ S4_climb` halfway back (`+0.4195`) and raised `S1 ↔ S2_pre` `AUROC` to `0.8429`, while residual `C_rms_drift` (`0.1217` vs `Run C`'s `0.0114`) pointed directly to `L0–14` co-adaptation (tested in Stage 1C).

---

## 2. Stage 1B-2: Surgical Read-Only `memfd` PLE-Mask Ablations & `Run C` on Faraday P2 (`16` Unseen Problems = `8A + 4B + 4C`, `48` Free Arms)

### 2.1 Aggregate 9-Arm Summary (`stage1b2_ple_mask_p2_results.json`)

| Checkpoint | Base Exact (`/16`) | All Arms (`/48`) | Tier A (`8`) | Tier B `cart/sled` (`4`) | Tier C Narrative (`4`) | `SubErr(-d)` | `ClimbAdd(+H)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stock` (archived) | `8/16` | `23/48` | `4/8` | `3/4` | `1/4` | `2` | `1` |
| `d1` (archived) | `9/16` | `26/48` | `4/8` | **`4/4`** | `1/4` | `2` | `0` |
| `a2_path` (archived) | `6/16` | `17/48` | `4/8` | `1/4` | `1/4` | `2` | `1` |
| `subspace_v2` (archived) | `4/16` | `13/48` | `4/8` | `0/4` | `0/4` | `2` | `0` |
| **`subspace_v2_no_ple_scale`** *(0 retraining)* | **`8/16`** | **`26/48`** | **`5/8`** | **`2/4`** | **`1/4`** | **`1`** | **`0`** |
| `harmony_v2` (archived) | `3/16` | `13/48` | `2/8` | `0/4` | `1/4` | `0` | `3` *(+6 req/step4)* |
| **`harmony_v2_no_ple`** *(0 retraining, 105 PLE reverted)* | **`9/16`** | **`21/48`** | **`5/8`** | **`1/4`** | **`3/4`** | **`0`** | **`1`** |
| `harmony_v2_matrices_only` *(352 PLE+norm+scale reverted)* | `8/16` | `20/48` | `4/8` | `1/4` | **`3/4`** | `0` | `1` |
| **`run_c` (`clean60-c-livediff`, 0 PLE edits)** | **`11/16`** | **`28/48`** | **`6/8`** | **`3/4`** | **`2/4`** | **`0`** | **`0`** |

### 2.2 Per-Problem Crossover Matrix Across Key Arms (`Transcript Step 335` / `task-336.log`)

| Problem ID | Tier | `stock` | `harmony_v2` | `harmony_v2_no_ple` *(0 retraining)* | `subspace_v2` | `subspace_v2_no_ple_scale` *(0 retraining)* | `run_c` (`clean60-c`) |
|---|---|---|---|---|---|---|---|
| `p2a-01-m2-v6-d2-q15-h3` | A | `EXACT` | `113/0` | `113/0` | `EXACT` | `EXACT` | **`EXACT`** |
| `p2a-02-m2-v9-d3-q22-h4` | A | `EXACT` | `143/80` | **`EXACT`** | `647/80` | **`EXACT`** | **`EXACT`** |
| `p2a-03-m3-v6-d2-q14-h3` | A | `EXACT` | `CLIMB(+H)` | **`EXACT`** | `EXACT` | `EXACT` | **`EXACT`** |
| `p2a-04-m3-v10-d3-q25-h5` | A | `EXACT` | `125/150` | **`EXACT`** | `EXACT` | `EXACT` | **`EXACT`** |
| `p2a-05-m4-v5-d2-q18-h2` | A | `32/80` | `EXACT` | **`EXACT`** | `32/80` | `32/80` | **`EXACT`** |
| `p2a-06-m4-v8-d3-q24-h4` | A | `SUB(-d)` | `EXACT` | `CLIMB(+H)` | `0/160` | `SUB(-d)` | `0/160` |
| `p2a-07-m5-v6-d2-q16-h3` | A | `174/-24` | `CLIMB(+H)` | **`EXACT`** | `EXACT` | `EXACT` | **`EXACT`** |
| `p2a-08-m5-v8-d3-q21-h4` | A | `SUB(-d)` | `281/200` | `281/200` | `0/200` | `289/61` | `0/200` |
| `p2b-01-cart-m2-v6-d2-q15-h3` | B | `EXACT` | `53/60` | `53/100` | `-37/60` | `21/60` | **`EXACT`** |
| `p2b-02-sled-m3-v6-d2-q14-h3` | B | `EXACT` | `40/90` | `100/150` | `-29/90` | **`EXACT`** | **`EXACT`** |
| `p2b-03-cart-m4-v8-d3-q24-h4` | B | `CLIMB(+H)` | `CLIMB(+H)` | **`EXACT`** | `SUB(-d)` | `104/40` | `104/56` |
| `p2b-04-sled-m5-v8-d3-q21-h4` | B | `EXACT` | `147/200` | `281/200` | `SUB(-d)` | **`EXACT`** | **`EXACT`** |
| `p2c-01-narr-m2-v8-d2-q15-h3` | C | `EXACT` | `41/60` | `119/60` | `49/60` | `49/60` | **`EXACT`** |
| `p2c-02-narr-m3-v8-d2-q18-h4` | C | `78/120` | `124/120` | **`EXACT`** | `78/120` | `174/120` | **`EXACT`** |
| `p2c-03-narr-m4-v6-d3-q22-h4` | C | `50/160` | `172/160` | **`EXACT`** | `50/40` | **`EXACT`** | `50/None` |
| `p2c-04-narr-m5-v6-d2-q19-h3` | C | `CAP` | `EXACT` | **`EXACT`** | `71/150` | `71/150` | `CAP/150` |

### Key Takeaways
1. **`harmony_v2`'s `attn`/`ffn` weights had secretly solved `3/3` of Stock's failing Narrative (`Tier C`) problems (`p2c-02`, `p2c-03`, `p2c-04`):** Reverting only its `105` `PLE` tensors (`inp_gate/proj/post_norm`) to Stock with zero retraining tripled total exactness (`3/16 → 9/16`), restored `p2a-02, 03, 04`, repaired `p2a-07` and `p2b-03-cart`, and revealed **`3/4` (`8/12` arms) exact narrative generalization** with `0` descent-subtraction errors.
2. **`subspace_v2`'s `"cart"/"sled"` wipeout was directly reversed (`4/16 → 8/16`, `26/48` arms):** Reverting `inp_gate/proj/post_norm/layer_output_scale` restored both broken `"sled"` problems (`p2b-02`, `p2b-04`), `p2a-02`, and narrative `p2c-03` to `EXACT`.
3. **`Run C` achieved `11/16` (`28/48` arms, `0` `SubErr`, `0` `ClimbAdd`) with `8/8` (`100%`) preservation of Stock-exact problems** across all 3 tiers (`4/4` Tier A, `3/3` Tier B, `1/1` Tier C Stock exacts kept) plus `3` unseen repairs (`p2a-05`, `p2a-07`, `p2c-02`).
