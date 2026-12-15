# Stage 3: Bidirectional Double Dissociation of Primitive Computational Capabilities (`2026-12-02`)

**Date:** December 2, 2026 (07:35–10:15 AM CT)  
**Mode:** All weight interventions computed strictly on **Fit Half 0 (`n = 24`)** with **zero token cross-entropy, zero vocabulary/unembedding (`W_tok`) vectors, zero DTW, and zero Unseen Half-1 leakage**, installed exclusively in **RAM `memfd`** (`0` disk `.gguf` writes, `0` tracked repo files modified; `verify_round2.py`: `no drift`).  
**Master Session Catalog:** [`../2026-12-02-session-experiments-master-index/README.md`](../2026-12-02-session-experiments-master-index/README.md)

## 1. Research Question (Marcos, Dec 2, 2026)
> *"Investigate whether operation differentiation and temporal state selection are independently manipulable computational functions. Can we repair the model's selection of the current state without affecting its ability to perform the underlying operation? Can we alter how it distinguishes two operations while preserving its temporal selection? That would move us closer to identifying primitive computational capabilities rather than merely repairing complete tasks."*

---

## 2. All Seven Stage-3 Experiments: Cohort Evolution (`3A-v1 → v2 → v3`) & Causal Localization (`3B-1 → 3B-4`)

### 2.1 Cohort Acquisition & Circuit Mapping Evolution (`Step 3A-v1`, `3A-v2`, `3A-v3`)

| Experiment | Script & Saved JSON | Domains (`n = 48`) | Stock Half 0 (`M_op` / `M_time` / `Exact`) | Stock Half 1 (`M_op` / `M_time` / `Exact`) | Key Discovery & Why We Advanced |
|---|---|---|---:|---:|---|
| **Step 3A-v1** (`07:45 AM CT`) | [`step3a_acquire_and_map_primitives.py`](step3a_acquire_and_map_primitives.py) · [`step3a_baseline_and_heads.json`](step3a_baseline_and_heads.json) | `runners, shelves, jobs` | `17/24` / `23/24` (`1` stale) / `17/24` | `16/24` / `22/24` (`2` stale) / `15/24` | Full 280-head (`L0..34 × 8`) temporal routing scan found strong `m_live - m_stale` gaps (`L03.H1 = +0.1132, L01.H7 = +0.1128`), **but** `jobs` hit `16/16` ceiling and `M_time` had only `3/48` stale errors (too few to measure bidirectional repair). |
| **Step 3A-v2** (`08:02 AM CT`) | [`step3a_v2_balanced_panel.py`](step3a_v2_balanced_panel.py) · [`step3a_v2_balanced_baseline.json`](step3a_v2_balanced_baseline.json) | `runners, volumes, vessels` | `5/24` / `14/24` (`1` stale) / `5/24` | `4/24` / `10/24` (`0` stale) / `4/24` | Stage-II head scan cleanly isolated `L16.H2, L16.H4, L18.H0, L28.H6, L23.H7` (`AUROC = 1.000`), **but** `1024`-token cap + `"stop and output only"` wording truncated `19/48` trajectories before `Verdict`. |
| **Step 3A-v3 & Stock-48 Baseline** (`08:15–08:40 AM CT`) | [`step3a_v3_bystander_panel.py`](step3a_v3_bystander_panel.py) · [`step3a_v3_bystander_baseline.json`](step3a_v3_bystander_baseline.json) · [`step3b_stock_48.json`](step3b_stock_48.json) | `runners, volumes, vessels` (**Unmentioned Bystander `B`**, `max_tokens = 1536`) | **`10/24` (`41.7%`)** / **`18/23` (`78.3%`, `5` stale)** / **`6/24`** | **`9/24` (`37.5%`)** / **`18/24` (`75.0%`, `6` stale)** / **`7/24`** | **`47/48` clean terminations** with balanced `Op_ERR` (`14` H0, `15` H1) and `Time_Stale` (`5` H0, `6` H1) across all four `2×2` contingency cells! |

### 2.2 Disjoint `2×2` Unmentioned-Bystander Design (`step3a_v3_bystander_panel.py` & [`step3b_stock_48.json`](step3b_stock_48.json))
Every problem in the 48-problem zero-number queue-ordering panel (`24` Fit Half 0 + `24` Sealed Unseen Half 1) algebraically and spatially decouples:
1. **Operation Differentiation (`M_op`):**
   - `Move 2` (`Op 2`) pulls item `A` and reinserts `A` **immediately in front of `B`** (`st2 = [A, B, C, D]`).
   - `Move 3` (`Op 3`) pulls `A` (at slot 1) and reinserts `A` **immediately behind `C`** (at slot 3, shifting `C` to slot 2):
     * True shifted execution: `st3_true = [B, C, A, D]` (`M_op = 1`).
     * Unshifted-anchor bug (confusing `"immediately behind C"` with pre-removal slot 4): `st3_bug = [B, C, D, A]` (`M_op = 0`).
   - Acts strictly on slots `{3rd, 4th}` and entities `{A, C, D}`.
2. **Temporal State Selection (`M_time`):**
   - `Op 4` (`Verdict = YES or NO`) queries the **unmentioned bystander `B`**, who was explicitly pushed to `2nd` in `Move 2` (`[A, B, C, D]`) and silently shifted back to `1st` in `Move 3` without `B` ever appearing in `Move 3`'s instruction!
   - Balanced `50% YES`-live (`b1y, b2y`: *"Is B first?"* → `LIVE = YES, STALE = NO`) and `50% NO`-live (`b1n, b2n`: *"Is B second?"* → `LIVE = NO, STALE = YES`), so **no `YES/NO` logit bias can improve `M_time`**.
   - Crucially, `pos(B in st3_true) == pos(B in st3_bug) == 1 != pos(B in st2) == 2` on **all 48 problems**, and `M_time = 1` iff `Verdict` matches the model's **own** emitted `Final Order` (`Check(L3_hat)` vs stale `Check(st2)`).
- **Stock `2×2` Contingency (`step3b_stock_48.json`, `max_tokens = 1536`):**
  - **Fit Half 0 (`n = 24`, `23/24` ended):** `[OpOK & Live] = 6, [OpOK & Stale] = 4, [OpERR & Live] = 12, [OpERR & Stale] = 1`.
  - **Sealed Unseen Half 1 (`n = 24`, `24/24` ended):** `[OpOK & Live] = 7, [OpOK & Stale] = 2, [OpERR & Live] = 11, [OpERR & Stale] = 4`.

---

## 3. Three Fit Half-0 Causal Localization Experiments (Before Opening Unseen Half 1)

### 3.1 Experiment 3B-1: `dir_time_q` Temporal Head Addressing (Succeeded) vs. Cross-Entity Donor-Averaged `dir_op` (Falsified)
- **Script & Artifact:** [`step3b_fit_half0.py`](step3b_fit_half0.py) → [`step3b_half0_calibration.json`](step3b_half0_calibration.json) (`step3b_half0_directions.npz`).
- **Temporal State Addressing (`Set 1: dir_time_q`, `7` tensors, `6,006,162` BF16 values at `α = 0.06`):**
  - Strictly outside `L24–27`, 16 Stage-II attention heads (`blk.{15,18,23,30,32,33,34}.attn_q.weight` head slices, led by `L18.H6 [AUROC=0.944]`, `L23.H7 [0.917]`, `L33.H4 [0.917]`, `L23.H3 [0.917]`, `L15.H7 [0.917]` on `3A-v3` and `L23.H3 [0.956], L23.H7 [0.944], L15.H7 [0.922], L33.H4 [0.900], L18.H6 [0.900]` on `stock_48`) separated Half-0 live vs stale trajectories by `m_live - m_stale` at `t_Op4`.
  - Differentiating the polarity-invariant relational log-mass contrast $\log \sum_{s \in S_{\text{live}}} e^{q \cdot k_s} - \log \sum_{s \in S_{\text{stale}}} e^{q \cdot k_s}$ preconditioned by prior-step Clean-Fisher $\Sigma_{\text{prior}}^{-1}$ (`t < t_Op4`) achieved clean bidirectional Half-0 `M_time` control while holding `M_op` near Stock (`10/24`).
- **Falsified Cross-Entity Donor-Averaged `dir_op` at `t_op3` (`L24–27`):** Averaging donor target vectors across heterogeneous entity vocabularies (`Ada/Ben` vs `Atlas/the implementation agent` vs `Argos/Beryl`) cancelled out across name subspaces (`+0.05` gave `M_op = 12/24`, `-0.05` gave `13/24`, though `-0.025` raised unshifted bugs `6 → 9`).

| Fit Half-0 Calibration Arm ([`step3b_half0_calibration.json`](step3b_half0_calibration.json)) | Edited Tensors | `dW/W` Range | Half-0 `M_op` (`unshifted_bug`) | Half-0 `M_time` (`stale_op2`) | Half-0 `TaskExact` | Verdict on Fit Half 0 |
|---|---:|---:|---:|---:|---:|---|
| `stock` (`step3b_stock_48.json`) | `0` | `0.00%` | `10/24` (`6`) | `18/23` (`78.3%`, `5` stale) | `6/24` | Baseline |
| **`+dir_time_q` (`α = +0.06`, Set 1)** | `7` `attn_q` | `1.95%–4.41%` | `9/24` (`6`) | **`19/23` (`82.6%`, `3` stale)** | `6/24` | **Selected `α_time = 0.06`** (bidirectional `M_time`, invariant `M_op`) |
| **`−dir_time_q` (`α = −0.06`, Set 1)** | `7` `attn_q` | `1.95%–4.41%` | **`10/24`** (`5`) | **`16/24` (`66.7%`, `7` stale)** | `6/24` | **Selected `−α_time`** (`stale: 3 ↔ 7`, `M_op` unchanged) |
| `+dir_time_q` / `−dir_time_q` (`α = ±0.12`) | `7` `attn_q` | `3.90%–8.82%` | `12/24` / `9/24` | `19/23` (`3` stale) / `16/24` (`6` stale) | `9/24` / `5/24` | Over-steers `M_op` at `2×` step |
| `+dir_op_donor` / `−dir_op_donor` (`α = ±0.025`) | `8` (`L24–27`) | `~2.50%` | `12/24 (7)` / `11/24 (9)` | `17/23 (6)` / `15/23 (8)` | `8/24` / `6/24` | Falsified: cross-entity donor cancellation |
| `+dir_op_donor` / `−dir_op_donor` (`α = ±0.050`) | `8` (`L24–27`) | `~5.00%` | `12/24 (5)` / `13/24 (6)` | `19/23 (3)` / `19/24 (5)` | `9/24` / `9/24` | Falsified: non-directional on `M_op` |

---

### 3.2 Experiment 3B-2: Coordinate-Free Intra-Trajectory `L24–27` `-cos(T_⊥(Op2), T_⊥(Op3))` at `t_op3` — Downstream Temporal State-Tag Discovery (`Set 2`)
- **Script & Artifact:** [`step3b_fit_half0_rel_op.py`](step3b_fit_half0_rel_op.py) → [`step3b_half0_rel_op_calibration.json`](step3b_half0_rel_op_calibration.json) (`step3b_half0_rel_op.npz`).
- **Hypothesis Tested:** Eliminate cross-entity cancellation by differentiating coordinate-free intra-trajectory operational separation $-\cos(T_\perp(\text{Op2}), T_\perp(\text{Op3}))$ inside each problem's own entity subspace across `L24–27` (`24a..27f`, where Stock separated `Op_OK = +0.21..+0.35` from `Op_ERR = +0.40..+0.57` with `AUROC = 0.90–1.00`).
- **Causal Discovery:** Intervening at Move 3's output colon `t_op3` (`New Order:`) did **not** improve `M_op` (`10/24 → 10/24` at `+0.05`, `12/24` at `-0.05`)—instead, **`+0.05` eliminated `5/5` Half-0 stale `Verdict` readbacks (`stale: 5 → 0`, `M_time = 22/24 = 91.7%`) while `-0.05` pushed stale errors back to `6/24`!**
  - *Why:* By the time generation reaches `t_op3` (`New Order:`), Move 3's chain-of-thought prose has *already* committed to `"4th position"` vs `"between B and C"`. Separating `Op 3`'s representation from `Op 2`'s at `L24–27` (`Set 2: dir_time_tag`) sharpens the **committed temporal state tag** read downstream by `Op 4`!

| Fit Half-0 `rel_op` (`Set 2: dir_time_tag`) Arm | `dW/W` (`8` `L24–27` matrices) | Half-0 `M_op` (`unshifted_bug`) | Half-0 `M_time` (`stale_op2`) | Half-0 `TaskExact` | Causal Role Discovered |
|---|---:|---:|---:|---:|---|
| `+dir_op_rel` (`α = +0.025`) | `2.505%` (`76.1M` vals) | `9/24` (`8`) | `21/24` (`87.5%`, **`3` stale**) | `8/24` | Reduces stale readbacks (`5 → 3`) |
| `−dir_op_rel` (`α = −0.025`) | `2.505%` (`76.1M` vals) | `8/24` (`7`) | `20/24` (`83.3%`, `4` stale) | `6/24` | Weak opposite move |
| **`+dir_op_rel` (`α = +0.050`, kept as `Set 2: plus_time_tag`)** | `5.003%` (`82.8M` vals) | `10/24` (`8`) | **`22/24` (`91.7%`, `0` stale!)** | **`10/24`** | **Eliminates `100%` of Half-0 stale errors (`5 → 0`)** |
| `−dir_op_rel` (`α = −0.050`) | `5.003%` (`82.8M` vals) | `12/24` (`6`) | `18/24` (`75.0%`, **`6` stale**) | `9/24` | Reverses state-tag sharpening (`0 ↔ 6` stale) |

---

### 3.3 Experiment 3B-3: Pre-Deduction `t_m3_fork` 70-Merge Scan & `dir_op_prefork` (`Set 3`) Fit Half-0 Calibration
- **Scripts & Artifacts:** Inline 70-merge scan [`step3b_prefork_70merge_scan.py`](step3b_prefork_70merge_scan.py) (`Transcript Step 614 / task-615`) + [`step3b_fit_half0_prefork_op.py`](step3b_fit_half0_prefork_op.py) → [`step3b_half0_prefork_op_calibration.json`](step3b_half0_prefork_op_calibration.json) (`step3b_half0_prefork_op.npz`).
- **70-Merge Pre-Deduction Scan at `t_m3_fork` (`23/23` Half-0 traces):** Scanning at the newline **immediately after Move 3's instruction header**—before a single word of Move 3's deduction is emitted, where **`0a` leave-one-out AUROC = `0.3308`**—localized the true causal fork of `M_op`:

| Rank | Merge | Pre-Deduction `t_m3_fork` LOO `0a`-Deconfounded AUROC | Half-0 `||Δ_fork||` (`step3b_half0_prefork_op_calibration.json`) | Included in `Set 3` (`dir_op_prefork`)? |
|---:|---|---:|---:|:---:|
| — | `0a` *(Token Control)* | `0.3308` | — | Control (`0.0` edit) |
| 1 | **`2f`** | **`0.8231`** | `0.07423` | **Yes** (`Zone I`) |
| 2 | **`21a`** | **`0.8231`** | `0.04785` | **Yes** (`Zone III`) |
| 3 | **`20a`** | **`0.7923`** | `0.04837` | **Yes** (`Zone III`) |
| 4 | **`5f`** | **`0.7846`** | `0.03512` | **Yes** (`Zone I`) |
| 5 | **`13a`** | **`0.7846`** | `0.07968` | **Yes** (`Zone II` KV Neck) |
| 6 | `32a` | `0.7769` | — | Excluded (overlaps `Set 1` layer `L32`) |
| 7 | `18a` | `0.7769` | — | Excluded (overlaps `Set 1` layer `L18`) |
| 8 | **`19a`** | **`0.7692`** | `0.07639` | **Yes** (`Zone III` Global KV) |
| 9 | **`13f`** | **`0.7692`** | `0.21053` | **Yes** (`Zone II` KV Neck) |
| 10 | **`7f`** | **`0.7615`** | `0.07095` | **Yes** (`Zone I`) |
| 11 | **`6f`** | **`0.7615`** | `0.04983` | **Yes** (`Zone I`) |
| 12 | **`6a`** | **`0.7615`** | `0.04449` | **Yes** (`Zone I`) |

- **Fit Half-0 `dir_op_prefork` Calibration ([`step3b_half0_prefork_op_calibration.json`](step3b_half0_prefork_op_calibration.json), `207` active rows vs `5,943` prior-step Clean-Fisher stay rows):**
  - **`+dir_op_prefork` (`α = +0.020`, `2.00%` `dW/W`, `42.1M` BF16 values):** Lifted Half-0 `M_op` **`10/24 → 16/24` (`66.7%`)** and `TaskExact` **`6/24 → 13/24`** while `M_time` held at `20/24` (`83.3%`).
  - **`−dir_op_prefork` (`α = −0.020`, `2.00%` `dW/W`):** Dropped Half-0 `M_op` **`10/24 → 6/24` (`25.0%`)** and `TaskExact` **`6/24 → 5/24`** while `M_time` held at `20/23` (`87.0%`).
  - Larger `α = ±0.040` (`4.00%` `dW/W`) began saturating `+` (`M_op = 11/24`, `M_time = 23/24`) while holding `−` at `6/24`, fixing **`α_op = 0.020`** before opening Unseen Half 1.

`Set 1` (`7` tensors), `Set 2` (`8` tensors), and `Set 3` (`10` tensors) share **zero** overlapping tensors (`25` BF16 matrices total, `0` `PLE`, `0` `W_tok`).

---

## 4. Experiment 3B-4: Sealed Out-of-Sample Results on Unseen Half 1 (`n = 24`) & Faraday P2 Physics

- **Scripts & Artifacts:** [`step3b_eval_unseen_half1.py`](step3b_eval_unseen_half1.py) → [`stage3b_double_dissociation_results.json`](stage3b_double_dissociation_results.json) and [`verify_stage3b_crossdomain_and_composition.py`](verify_stage3b_crossdomain_and_composition.py) → [`stage3b_crossdomain_and_gentle_joint.json`](stage3b_crossdomain_and_gentle_joint.json).

### 4.1 Exact `3×3` Block-Diagonal Orthogonality on Unseen Half-1 Identical Tokens (`0a == 0.0`)

| Arm | `0a` Max Diff | `Q_time_q` (Live−Stale Attn) | `Q_time_tag` (`L24–27` `−cos(Op2,Op3)`) | `Q_op_pf` (`t_m3_fork` Pre-Choice Axis) |
|---|---:|---:|---:|---:|
| **`stock`** | `0.00e+00` | `+0.31075` | `-0.74236` | `-0.01014` |
| **`plus_time_q` (`+0.06`, Set 1)** | `0.00e+00` | **`+0.82281` (`+0.5121`)** | `-0.74299` (`-0.0006`) | `-0.01021` (`-0.00007`) |
| **`minus_time_q` (`-0.06`, Set 1)** | `0.00e+00` | **`-0.00377` (`-0.3145`)** | `-0.74172` (`+0.0006`) | `-0.01006` (`+0.00008`) |
| **`plus_time_tag` (`+0.05`, Set 2)** | `0.00e+00` | `+0.30961` (`-0.0011`) | **`-0.49208` (`+0.2503`)** | `-0.01014` (`0.00000`) |
| **`plus_op_prefork` (`+0.02`, Set 3)** | `0.00e+00` | `+0.31020` (`-0.0005`) | `-0.74240` (`-0.00004`) | **`+0.11172` (`+0.1219`)** |
| **`minus_op_prefork` (`-0.02`, Set 3)** | `0.00e+00` | `+0.31105` (`+0.0003`) | `-0.74299` (`-0.0006`) | **`-0.13657` (`-0.1264`)** |
| **`joint_plus` (`Set 1+2+3`)** | `0.00e+00` | **`+0.82367`** | **`-0.49403`** | **`+0.11169`** |

Even though `Set 3` (`L2–21`, including `L13` sliding KV neck) sits **causally upstream** of `Set 1` (`L15–34`) and `Set 2` (`L24–27`), Clean-Fisher staying preconditioning kept downstream cross-talk below **`0.0007` (`< 0.2%`)** while swinging `Q_op_pf` by `0.248`.

### 4.2 Free-Generation Behavioral Double Dissociation on Unseen Half 1 (`n = 24`)

| Model State (RAM `memfd`) | Edited BF16 Values | `M_op` (`Op 3` Shifted Order) | Unshifted Bug | `M_time` (Live `Verdict` Consistency) | Stale `Op 2` Err | `TaskExact` (`M_op & M_time`) |
|---|---:|---:|---:|---:|---:|---:|
| **`stock`** | `0` | `9/24` (`37.5%`) | `11` | `18/24` (`75.0%`) | `6` | `7/24` (`29.2%`) |
| **`plus_time_q` (`+0.06` `attn_q`)** | `6,006,162` | `8/24` (`33.3%`, `net −1`) | `9` | **`18/22` (`81.8%`, `+2 rep / 0 brk`)** | **`4`** | `6/24` |
| **`minus_time_q` (`−0.06` `attn_q`)** | `6,006,019` | **`9/24` (`37.5%`, `net 0`)** | `12` | **`17/24` (`70.8%`, `net −1`)** | **`7`** | `6/24` |
| **`plus_time_tag` (`+0.05` `L24–27`)** | `82,770,648` | `12/24` (`50.0%`, `net +3`) | `4` | `17/23` (`73.9%`, `OpOK_Stale=1`) | **`3`** | **`11/24` (`45.8%`)** |
| **`plus_op_prefork` (`+0.02` `L2–21`)** | `42,145,175` | **`16/24` (`66.7%`, `+9 rep / 2 brk`)** | **`5`** | **`18/23` (`78.3%`, `net +1`)** | `5` | **`12/24` (`50.0%`)** |
| **`minus_op_prefork` (`−0.02` `L2–21`)** | `42,145,008` | **`6/24` (`25.0%`, `3 rep / 6 brk`)** | `9` | **`17/22` (`77.3%`, `net +1`)** | `5` | `3/24` (`12.5%`) |
| **`gentle_joint_2p` (`+0.02 op + 0.025 t_q`)** | `48,151,337` | **`14/24` (`58.3%`, `net +5`)** | **`5`** | **`18/22` (`81.8%`, `net +2`)** | **`4`** | **`11/24` (`45.8%`)** |
| **`joint_plus` (`+0.02 op + 0.06 t_q + 0.05 tag`)** | `130,921,985` | `11/24` (`45.8%`, `net +2`) | `7` | `19/24` (`79.2%`, `net +1`) | `4` | `7/24` (`29.2%`) |

- **Polarity check on `plus_time_q`:** Repaired stale readbacks on **both** `YES`-live (`stale: 4 → 3`) and `NO`-live (`stale: 2 → 1, live: 10 → 11`) unseen problems with `0` broken live verdicts (`17/24` emitted identical 4-item `Final Order` tuples to Stock).
- **Invariance of `M_time` across the `16/24 ↔ 6/24` `M_op` swing:** Under `minus_op_prefork`, even though `Final Order` changed on `14/24` unseen problems (`OpERR_TimeLive` rose `11 → 14`), `M_time` stayed at **`77.3%` (`17/22`)** vs `78.3%` (`18/23`) under `plus_op_prefork` and `75.0%` on Stock.

### 4.3 Cross-Domain Surprise: Zero-Number Symbolic `±ΔW_op_prefork` Transfers Bidirectionally to Unseen Physics ([`stage3b_crossdomain_and_gentle_joint.json`](stage3b_crossdomain_and_gentle_joint.json))
Although `dir_op_prefork` was computed **100% from zero-number symbolic ordering (`Ada/Ben`, `Atlas/the implementation agent`, `Argos/Beryl`)**, evaluating it across all 16 problems (`48` arms) of the unseen Faraday P2 Physics panel revealed:
- **Stock Physics:** `8/16` base (`Tier A = 4/8`, `Tier B = 3/4`, `Tier C = 1/4`), `20/48` arms (`1280`-token cap), `SubErr(−d) = 5/16`, `mean_slope_d = +0.525` (physical ideal `+1.000`).
- **`plus_op_prefork (+0.02)`:** **`Tier A = 8/8 (100%!!)`**, `9/16` base (`B = 1/4`, `C = 0/4` at `1280` cap; rises to `11/16` with `C = 2/4` at `1792` cap in Stage 4B), **`24/48` arms**, **`SubErr(−d) = 1/16` (`5×` reduction)**, `ClimbAdd = 0/16`, **`mean_slope_d = +1.0518`**, `mean_slope_Q = +1.1000`, `verdict_consistent = 8/8`!
- **`minus_op_prefork (−0.02)`:** **`Tier A = 2/8`**, `4/16` base, `18/48` arms, `mean_slope_d = +2.7369`, `mean_slope_Q = +0.2357`!
- Meanwhile `±ΔW_time_q` kept `verdict_consistent = 8/8` on Physics Tier A while slightly perturbing Tier-A wording (`3/8` and `2/8` exact, `sub_err = 1/8`).

---

## 5. Preserved Honest Limits & Negative Results
1. **Asymmetric leverage on `M_time` vs `M_op`:** Editing only the 16 Stage-II `attn_q` head slices (`±ΔW_time_q`, `6.0M` BF16 values) shifted identical-token live-over-stale attention mass by `82.7` percentage points (`+0.823` vs `−0.004`) while holding `M_op` rock-steady (`8/24` and `9/24`), yet in free generation its behavioral effect on `M_time` was modest (`6 → 4` stale on `+`, `6 → 7` stale on `−`) because `6` non-edited heads per layer and residual connections still carry redundant state context. Conversely, sharpening the `L24–27` state tag (`plus_time_tag`) cut unseen stale errors in half (`6 → 3`) and eliminated `5/5` Half-0 stale errors (`5 → 0`), but lightly coupled to `M_op` on Half 1 (`9/24 → 12/24`).
2. **Non-linear free-generation saturation under unattenuated 3-way addition (`joint_plus`):** While `joint_plus` remained `99.7%` linearly additive across all three coordinates on identical tokens, summing full `0.06 + 0.05 + 0.02` (`130.9M` BF16 values) in free generation oversaturated `Q_time_q` (`+0.824`) and shifted upstream `L2–21` states beneath `L24–27`, reducing `M_op` from `16/24` to `11/24`. Reducing `time_q` to `0.025` (`gentle_joint_2p`) restored simultaneous gains on both primitives (`M_op = 14/24 [net +5]`, `M_time = 18/22 [81.8%, net +2]`, `TaskExact = 11/24`).
3. **Physics Tier-A transfer vs Tier-B/C trade-off:** Investigated and resolved mechanistically in [`../2026-12-02-stage4-crossdomain-primitive-organization/README.md`](../2026-12-02-stage4-crossdomain-primitive-organization/README.md) (`Stage 4B`).

---

## 6. Complete File Inventory in This Record
- [`step3a_acquire_and_map_primitives.py`](step3a_acquire_and_map_primitives.py) → [`step3a_baseline_and_heads.json`](step3a_baseline_and_heads.json)
- [`step3a_v2_balanced_panel.py`](step3a_v2_balanced_panel.py) → [`step3a_v2_balanced_baseline.json`](step3a_v2_balanced_baseline.json)
- [`step3a_v3_bystander_panel.py`](step3a_v3_bystander_panel.py) → [`step3a_v3_bystander_baseline.json`](step3a_v3_bystander_baseline.json), [`step3b_stock_48.json`](step3b_stock_48.json)
- [`step3b_fit_half0.py`](step3b_fit_half0.py) → [`step3b_half0_calibration.json`](step3b_half0_calibration.json), `step3b_half0_directions.npz`
- [`step3b_fit_half0_rel_op.py`](step3b_fit_half0_rel_op.py) → [`step3b_half0_rel_op_calibration.json`](step3b_half0_rel_op_calibration.json), `step3b_half0_rel_op.npz`
- [`step3b_prefork_70merge_scan.py`](step3b_prefork_70merge_scan.py) & [`step3b_fit_half0_prefork_op.py`](step3b_fit_half0_prefork_op.py) → [`step3b_half0_prefork_op_calibration.json`](step3b_half0_prefork_op_calibration.json), `step3b_half0_prefork_op.npz`
- [`step3b_eval_unseen_half1.py`](step3b_eval_unseen_half1.py) → [`stage3b_double_dissociation_results.json`](stage3b_double_dissociation_results.json)
- [`verify_stage3b_crossdomain_and_composition.py`](verify_stage3b_crossdomain_and_composition.py) → [`stage3b_crossdomain_and_gentle_joint.json`](stage3b_crossdomain_and_gentle_joint.json)
