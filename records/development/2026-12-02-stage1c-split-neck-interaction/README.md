# Stage 1C: Architectural Interaction & Co-Adaptation Across Gemma 4 E2B's `L13/L14` Shared-KV Neck

**Date:** December 2, 2026 (06:10–06:35 AM CT)  
**Mode:** Strictly read-only (`0` training, `0` repo weight files modified, RAM `memfd` regional masks, `verify_round2.py`: `no drift`).  
**Master Session Catalog:** [`../2026-12-02-session-experiments-master-index/README.md`](../2026-12-02-session-experiments-master-index/README.md)

## Scripts & Saved Data Artifacts
- [`run_stage1c_split_neck.py`](run_stage1c_split_neck.py) — Part 1 weight-space subspace hand-off across `L12 → L13–14 → L15–33` and Part 2 Unseen `Clean-60-v2` Half-1 `33f` regional trace decomposition (`stage1c_summary.json`).
- [`run_stage1c_part3_only.py`](run_stage1c_part3_only.py) — Part 3 4-way regional split-neck RAM `memfd` evaluation across all 16 unseen Faraday P2 problems (`48` free arms).
- [`stage1c_summary.json`](stage1c_summary.json) & [`stage1c_part3_p2.json`](stage1c_part3_p2.json) — Complete numerical records.

---

## 1. Part 1: Weight-Space Subspace Hand-Off Across `L0–12` | `L13–14` Neck | `L15–34` ([`stage1c_summary.json`](stage1c_summary.json))

1. **Neck Weight-Edit Magnitudes & Multi-Rank Structure (`hv2_no_ple`):**
   - Regional non-PLE mean `dW/W`: `L0–12 = 0.0574%` (`182` tensors, max `0.4812%`), `L13–14 = 0.0410%` (`28` tensors, max `0.1726%`), `L15–34 = 0.0346%` (`220` tensors, max `0.2419%`).
   - Inside `L13` (last sliding KV writer): `ffn_gate = 0.1402%` (`SR = 4.13`), `ffn_up = 0.1112%` (`SR = 4.53`), `attn_q = 0.1052%` (`SR = 7.51`), `ffn_down = 0.0980%` (`SR = 6.06`), `attn_k = 0.0692%` (`SR = 8.81`), `attn_output = 0.0614%` (`SR = 3.57`), `attn_v = 0.0535%` (`SR = 1.42`).
   - Inside `L14` (last global KV writer): `attn_q = 0.1726%` (`SR = 9.22`), `attn_output = 0.0690%` (`SR = 2.28`), `ffn_down = 0.0679%` (`SR = 2.27`), `ffn_gate = 0.0546%` (`SR = 2.44`), `attn_k = 0.0542%` (`SR = 6.94`), `ffn_up = 0.0520%` (`SR = 3.01`), `attn_v = 0.0317%` (`SR = 3.02`).
2. **Cross-Boundary Subspace Enrichment Over Random 8-D Subspace (`8 / 1536`):**

| Target `ffn_gate` Weight Edit (`ΔW_gate`) | Energy Share in `L12.ffn_down` Top-8 Output Directions | Enrichment vs Random (`L12`) | Energy Share in `L14.ffn_down` Top-8 Output Directions | Enrichment vs Random (`L14`) |
|---|---:|---:|---:|---:|
| **`blk.13.ffn_gate`** (Sliding Neck Entry) | **`7.134%`** *(rand `0.471%`)* | **`15.14×`** | `0.353%` | `0.75×` |
| **`blk.14.ffn_gate`** (Global Neck Intra-Coupling) | `0.474%` | `0.73×` | **`20.006%`** *(rand `0.648%`)* | **`30.89×`** |
| **`blk.15.ffn_gate`** (Stage-II Entry) | `0.553%` | `0.84×` | `1.769%` *(rand `0.657%`)* | **`2.69×`** |
| **`blk.16.ffn_gate`** (Stage-II KV Re-Entry) | `0.349%` | `0.72×` | **`2.391%`** *(rand `0.482%`)* | **`4.96×`** |
| `blk.20.ffn_gate` (Mid Stage-II) | `0.261%` | `0.28×` | `0.623%` *(rand `0.927%`)* | `0.67×` |
| `blk.29.ffn_gate` / `blk.33.ffn_gate` | `0.850%` / `0.772%` | `1.54×` / `2.49×` | `0.500%` / `0.426%` | `0.91×` / `1.37×` |

---

## 2. Part 2: Unseen `Clean-60-v2` Half-1 Regional Additivity vs. Co-Adapted Compensation at `33f` `S2_pre`

| Regional Variant (`0a == 0.0` Identical Tokens) | `33f` `S1 ↔ S2_pre` AUROC | `33f` `S2_pre ↔ S3_pre` AUROC | Cut Plane & Unseen Cohort Slice | `mean cos(ΔT_early, ΔT_late)` | `||ΔT_early||` | `||ΔT_late||` | `||ΔT_full||` | Nonlinear Residual / Full |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `stock` | `0.9286` | `0.8952` | — | — | — | — | — | — |
| `hv2_no_ple_full` (`L0–34`) | `0.8429` | `0.7857` | — | — | — | — | `0.1326 / 0.1217` | — |
| `hv2_pre_neck_0_12` (`L0–12`) | `0.9095` | `0.9095` | **Cut `L12 \| L13`** (`W_clean`) | `+0.0943` | `0.04942` | `0.13082` | `0.13263` | `23.73%` |
| `hv2_neck_post_13_34` (`L13–34`) | `0.8286` | `0.7810` | **Cut `L12 \| L13`** (`C_clean`) | **`-0.1096`** *(cancelling!)* | `0.05555` | **`0.12208`** | **`0.12169`** | `28.88%` |
| `hv2_thru_neck_0_14` (`L0–14`) | `0.8238` | `0.8714` | **Cut `L14 \| L15`** (`W_clean`) | **`+0.3474`** *(constructive!)* | `0.06272` | `0.10402` | `0.13263` | `27.74%` |
| **`hv2_post_neck_15_34` (`L15–34`)** | **`0.8905`** | `0.8095` | **Cut `L14 \| L15`** (`C_clean`) | `+0.1320` | `0.06943` | `0.10515` | `0.12169` | `28.37%` |

- **Co-Adapted Drift Cancellation Across `L12 | L13`:** On unseen `C_clean`, `mean cos(ΔT_{0..12}, ΔT_{13..34}) = -0.1096` (negative), so `||ΔT_full||` (`0.12169`) is *smaller* than `||ΔT_{13..34}||` alone (`0.12208`) despite adding `||ΔT_{0..12}|| = 0.05555`. `L13–34` learned to partially cancel `L0–12`'s encoder shift; removing `L0–12` leaves `L13–14`'s compensation unopposed.
- **Constructive Alignment Across `L14 | L15`:** Keeping `L0–14` (and the entire `L13/L14` shared-KV cache) at Stock while applying *only* `L15–34` (`hv2_post_neck_15_34`) restores unseen `Half 1` `33f` `S1 ↔ S2_pre` `AUROC` to **`0.8905`**.

---

## 3. Part 3: 4-Way Regional Split-Neck Evaluation on Unseen Faraday P2 (`16` Problems, `48` Free Arms, [`stage1c_part3_p2.json`](stage1c_part3_p2.json))

### 3.1 Aggregate Regional Split Table

| Regional State (`PLE` = Stock on all `hv2_*`) | Edited Layers | Total (`/16`) | All Arms (`/48`) | Tier A Novel (`8`) | Tier B `cart/sled` (`4`) | Tier C Narrative (`4`) | `SubErr(-d)` | `ClimbAdd(+H)` | Empirical `slope_d` / `slope_Q` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock` (archived) | None | `8/16` | `23/48` | `4/8` | `3/4` | `1/4` | `2` | `1` | — |
| `hv2_pre_neck_0_12` | `L0–12` only | `6/16` | `21/48` | `5/8` | `1/4` | `0/4` | `0` | `0` | `+1.739` / `+0.900` |
| `hv2_thru_neck_0_14` | `L0–14` (Encoder + KV Neck) | `6/16` | `21/48` | `1/8` | **`3/4`** | **`2/4`** | `5` | `0` | `+1.573` / `-0.262` |
| `hv2_neck_post_13_34` | `L13–34` (Neck + Stage II) | `4/16` | `15/48` | `4/8` | `0/4` | `0/4` | `1` | `0` | `+0.867` / `-0.366` |
| **`hv2_post_neck_15_34`** | **`L15–34` (Stage II ONLY)** | **`8/16`** | `21/48` | **`7/8` (RECORD)** | `1/4` | `0/4` | `1` | `0` | `+1.331` / `+1.438` |
| **`hv2_no_ple_full`** | **`L0–34` (Full non-PLE)** | **`9/16`** | `21/48` | `5/8` | `1/4` | **`3/4` (RECORD)** | `0` | `1` | — |
| *(Ref)* `run_c` | `L0–34` (`attn_out/ffn_down` only) | **`11/16`** | **`28/48`** | `6/8` | `3/4` | `2/4` | `0` | `0` | — |

### 3.2 Per-Problem Regional Crossover Matrix Across the `L13/L14` Neck (`task-371.log`)

| Problem ID | `stock` | `hv2_pre_neck_0_12` (`L0–12`) | `hv2_thru_neck_0_14` (`L0–14`) | `hv2_neck_post_13_34` (`L13–34`) | `hv2_post_neck_15_34` (`L15–34`) | `hv2_no_ple_full` (`L0–34`) |
|---|---|---|---|---|---|---|
| `p2a-01-m2-v6-d2-q15-h3` | `EXACT` | `-97/60` | `43/60` | `EXACT` | **`EXACT`** | `113/0` |
| `p2a-02-m2-v9-d3-q22-h4` | `EXACT` | `0/80` | `SUB(-d)` | `EXACT` | **`EXACT`** | `EXACT` |
| `p2a-03-m3-v6-d2-q14-h3` | `EXACT` | `EXACT` | `40/90` | `100/150` | **`EXACT`** | `EXACT` |
| `p2a-04-m3-v10-d3-q25-h5` | `EXACT` | `EXACT` | `SUB(-d)` | `125/150` | **`EXACT`** | `EXACT` |
| `p2a-05-m4-v5-d2-q18-h2` | `32/80` | `112/160` | `272/0` | `112/160` | **`EXACT`** | `EXACT` |
| `p2a-06-m4-v8-d3-q24-h4` | `SUB(-d)` | `EXACT` | `SUB(-d)` | `EXACT` | **`EXACT`** | `CLIMB(+H)` |
| `p2a-07-m5-v6-d2-q16-h3` | `174/-24` | `EXACT` | `SUB(-d)` | `EXACT` | **`EXACT`** | `EXACT` |
| `p2a-08-m5-v8-d3-q21-h4` | `SUB(-d)` | `EXACT` | `EXACT` | `287/350` | `287/200` | `281/200` |
| `p2b-01-cart-m2-v6-d2-q15-h3` | `EXACT` | `0/60` | `-37/60` | `-37/60` | `103/60` | `53/100` |
| `p2b-02-sled-m3-v6-d2-q14-h3` | `EXACT` | `EXACT` | `EXACT` | `40/90` | **`EXACT`** | `100/150` |
| `p2b-03-cart-m4-v8-d3-q24-h4` | `CLIMB(+H)` | `0/160` | **`EXACT`** | `SUB(-d)` | `SUB(-d)` | **`EXACT`** |
| `p2b-04-sled-m5-v8-d3-q21-h4` | `EXACT` | `None/None` | **`EXACT`** | `487/200` | `287/200` | `281/200` |
| `p2c-01-narr-m2-v8-d2-q15-h3` | `EXACT` | `49/60` | **`EXACT`** | `99/60` | `99/60` | `119/60` |
| `p2c-02-narr-m3-v8-d2-q18-h4` | `78/120` | `78/120` | `SUB(-d)` | `84/120` | `204/204` | **`EXACT`** |
| `p2c-03-narr-m4-v6-d3-q22-h4` | `50/160` | `50/160` | `None/160` | `104/160` | `100/160` | **`EXACT`** |
| `p2c-04-narr-m5-v6-d2-q19-h3` | `None/None` | `None/None` | **`EXACT`** | `81/150` | `81/150` | **`EXACT`** |

---

## 4. Three Structural Conclusions About Capability Organization

1. **Cutting at `L12 | L13` (`4/16`) vs. Cutting at `L14 | L15` (`8/16`, `7/8` Tier A) Proves `L13–14` Was Co-Adapted to `L0–12`:**
   - Feeding pristine Stock `L0–12` into `harmony_v2`'s `L13–14` bottleneck (`hv2_neck_post_13_34`) triggers unopposed compensation (`4/16`).
   - Bypassing that mismatch by keeping `L0–14` (including the `L13/L14` shared-KV writers) at Stock and applying **only `L15–34` Stage-II edits** (`hv2_post_neck_15_34`) hits **`7/8` (`87.5%`) exact on `Tier A`**—preserving `4/4` Stock exacts and repairing `3/4` Stock failures (`p2a-05, 06, 07`), beating every prior physics checkpoint on `Tier A`.
2. **Within-Template Repair Lives in Stage II (`L15–34`), Whereas Cross-Narrative Generalization (`Tier C = 3/4`) Requires Co-Adapted `L0–14` ↔ `L15–34` Interaction:**
   - Neither `L0–12` alone (`0/4`), nor `L13–34` alone (`0/4`), nor `L15–34` alone (`0/4`) repairs `p2c-02` or `p2c-03`; `L0–14` alone repairs `p2c-04` (`2/4` Tier C) while breaking `Tier A` (`5` `SubErr`).
   - **Only when `L0–14` (Stage-I + Shared-KV Neck) and `L15–34` (Stage-II Processor) act together (`hv2_no_ple_full`) do `p2c-02`, `p2c-03`, and `p2c-04` ALL become `EXACT` (`3/4` Tier C).** On novel narrative phrasing, Stage I must map unfamiliar wording onto the `L13/L14` KV role coordinates that Stage II's relational gates consume.
3. **Why `Tier B` (`cart`/`sled`) Regressed in `harmony_v2`:**
   - `hv2_pre_neck_0_12` (`L0–12` alone) already dropped `Tier B` from `3/4 → 1/4`, because all 30 `Clean-60-v2` Half-0 fitting prompts use the identical noun `"block"` at token 5 while unfreezing `Q/K/V` and `Gate/Up` in `L0–12`.
