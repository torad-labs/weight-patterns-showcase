# Stage 1A: Archive-Only Relational & Direct Weight-Reading Discovery (Probes 1–8)

**Date:** December 2, 2026 (03:55–04:56 AM CT)  
**Scope:** Strictly read-only interrogation of saved checkpoints, weight deltas, `.npz` perturbation arrays, 105-merge histories, `Clean-60-v2` Stock/edited `.f32` traces, and all 35 layers of Stock / `harmony_v2` GGUF weights (`0` training steps, `0` weight writes, `0` GPU jobs).  
**Master Session Catalog:** [`../2026-12-02-session-experiments-master-index/README.md`](../2026-12-02-session-experiments-master-index/README.md)

## Scripts & Saved Data Artifacts in This Folder
- [`results.json`](results.json) — Consolidated numerical summary of Probes 1–7.
- [`post_norm_denominator_sinks.json`](post_norm_denominator_sinks.json) — 35-layer Stock post-norm silent denominator-sink & `harmony_v2` sink-perturbation audit.
- [`probes/probe1_seven_ckpt_geometry.py`](probes/probe1_seven_ckpt_geometry.py) — 7-checkpoint full 1536-D Faraday P2 archive geometry, centered/noun-controlled selectivity, `C_perp` convergence, and `prefill_end` oriented bivector $R_d \wedge R_Q$.
- [`probes/probe2_crossover_and_105merge.py`](probes/probe2_crossover_and_105merge.py) — Per-problem P2 behavioral crossover matrix, empirical slopes (`+m g H` climb-addition bug), and 105-merge transplant review.
- [`probes/probe3_read_stock_weights.py`](probes/probe3_read_stock_weights.py) — Direct GGUF weight-matrix reading across all `601` tensors and `35` blocks of Stock Gemma 4 E2B.
- [`probes/probe4_deep_weight_circuits.py`](probes/probe4_deep_weight_circuits.py) — Deep weight-space SVD & token-projection anatomy of Stock `L4`/`L13–14`, `D1` (`16a`), `E → T`, `harmony_v2`, and `Run C`.
- [`probes/probe5_105merge_and_clean60_relational.py`](probes/probe5_105merge_and_clean60_relational.py) — 105-merge transplant & 18 natural friction-flip bistability analysis.
- [`probes/probe6_weights_and_trajectories_deep.py`](probes/probe6_weights_and_trajectories_deep.py) — 538-tensor `subspace_v2` (`Step 11`) & `prechoice` (`cont2 Step 57`) weight-delta autopsy (`token_embd[' block']` falsification vs `inp_gate` / `layer_output_scale` parasite).
- [`probes/probe7_clean60_cross_stage_invariance.py`](probes/probe7_clean60_cross_stage_invariance.py) — Donor-free, token-free intra-trajectory cross-stage relation on `Clean-60-v2` Half 0 (`15 C_clean + 14 W_clean`) + style-subset stratification.
- [`probes/probe8_post_norm_denominator_sinks.py`](probes/probe8_post_norm_denominator_sinks.py) — 35-layer Stock post-norm silent denominator-sink architecture & `harmony_v2` sink-perturbation test (`Steps 221–230`).

---

## 1. Inline Pre-Probe & Probe 1: Deconfounded Selectivity, `11.3σ` Cross-Lineage Convergence, and `prefill_end` Oriented Bivector ([`probe1_seven_ckpt_geometry.py`](probes/probe1_seven_ckpt_geometry.py))

1. **Uncentered Baseline Norm Confound (`dz_raw` vs `dz_cent` & `dR_noun`):**
   - Inspecting layer-by-layer `D1` vs Stock propagation (`L0..34`) in the saved Faraday P2 `.npz` tensors revealed that uncentered residual states carry a large common-mode offset (`|z_0| ≈ 141`), inflating raw `Resp/State` ratios (`83.50×` for `D1`) by `~14×`.
   - After centering $z_0$ across the 16 problems (`dz_cent`) **and** measuring against an exact 1-token surface noun substitution (`block → cart/sled`, `dR_noun`), `D1`'s perturbation selectivity still grows monotonically through unedited Stage-II layers:

| Checkpoint (`prefill_end`) | `L16` `dR_d / dz_cent` | `L20` `dR_d / dz_cent` | `L30` `dR_d / dz_cent` | `L16` `dR_d / dR_noun` | `L20` `dR_d / dR_noun` | `L30` `dR_d / dR_noun` |
|---|---:|---:|---:|---:|---:|---:|
| **`d1`** (`16a` only) | `11.12×` | `13.50×` | **`25.98×`** | **`2.10×`** | **`1.95×`** | **`4.09×`** |
| `a2_path` (`L0–8` only) | `3.12×` | `4.08×` | `8.01×` | `1.37×` | `1.74×` | `2.72×` |
| `harmony_v2` | `2.65×` | `2.90×` | `4.56×` | `1.46×` | `1.52×` | `2.39×` |
| `subspace_v2` (1-pair `91 J`) | `1.84×` | `2.23×` | `3.81×` | `1.12×` | **`1.04×`** | `1.81×` |
| `harmony_v1` | `1.77×` | `1.89×` | `2.45×` | `1.23×` | `1.18×` | `1.42×` |
| `stock_hint` | `1.58×` | `1.60×` | `1.84×` | `0.84×` | `0.94×` | `1.17×` |

2. **`11.3σ` Downstream Convergence Across Zero-Overlap Edited Lineages (`C_perp`):**
   - Projecting out $R_{\text{stock}}$ from each model's difference-of-differences $C_e(x;\delta) = R_{\theta_1}(x;\delta) - R_{\theta_0}(x;\delta)$, **`D1` (`L16` only) and `a2-path` (`L0–8` only — zero overlapping edited layers)** align increasingly across downstream layers:
     * `L16`: `cos = +0.125` → `L20`: `cos = +0.234` → **`L30`: `cos = +0.288` (`z = +11.29σ` vs 1536-D isotropic baseline `0.0255`)**, while `a2_path / subspace_v2 / harmony_v2` cluster at `+0.35..+0.44` and broken `harmony_v1` remains near zero (`+0.004` at `L16`, `+0.050` at `L30`).
3. **Zero-Token `prefill_end` Oriented Bivector ($R_d \wedge R_Q$):**
   - Using the Cauchy–Binet 2-plane inner product $\langle u_1 \wedge v_1, u_2 \wedge v_2 \rangle = (u_1 \cdot u_2)(v_1 \cdot v_2) - (u_1 \cdot v_2)(v_1 \cdot u_2)$ (zero vocabulary vectors, zero generated tokens), Stock leave-one-out validity AUROC at `prefill_end` rises from `0.391 (L10) / 0.516 (L16) / 0.547 (L20)` (single-vector cosine) to **`0.750 (L10) / 0.766 (L14) / 0.766 (L18) / 0.781 (L20)`** (with an honest limit of `0.500–0.562` on the `n = 2` `SubErr` slice at `scaffold_op`).

---

## 2. Probe 2 & Probe 5: P2 Behavioral Crossovers & 18-Pair Natural Friction Bistability ([`probe2_crossover_and_105merge.py`](probes/probe2_crossover_and_105merge.py), [`probe5_105merge_and_clean60_relational.py`](probes/probe5_105merge_and_clean60_relational.py))

1. **7-Checkpoint P2 Behavioral Crossover Autopsy (`Probe 2`):**
   - **`harmony_v2` (`3/16` exact):** Repaired `3/8` unseen Stock failures (`p2a-05`, `p2a-06`, and narrative `p2c-04`) with **`0` descent-subtraction (`-d`) errors**, while breaking `8/8` Stock-exact problems by **erroneously adding Step-4 climb `m g H` into available energy** (`E_final = E_rough + ΔPE_climb`).
   - **`subspace_v2` (`4/16` exact):** Held `4/8` on Tier A (`"block"`) while collapsing to **`0/4` on Tier B (`"cart"/"sled"`) and `0/4` on Tier C (narrative)**, matching its `1.04×` `dR_d / dR_noun` collapse at `L20`.
2. **18-Pair Natural Friction-Flip Bistability (`Probe 5`):**
   - Across the 18 natural friction-perturbation pairs (`105`-merge archive), trajectories that flip behavioral execution exhibit `1.25×` elevated state sensitivity across the `L12–14` neck and peak at **`1.97×`** unstable-over-stable sensitivity at **`L20`**.

---

## 3. Probe 3: Direct Weight Reading of Stock Gemma 4 E2B (`601` Tensors, [`probe3_read_stock_weights.py`](probes/probe3_read_stock_weights.py))

Reading all `601` GGUF tensors directly (`0` inference calls) exposed a two-stage architecture divided by a hard shared-KV bottleneck at **Layers 13–14** (`gemma4.attention.shared_kv_layers = 20`):
- **Stage I (`L0..14`, `d_ff = 6,144`):** Context and operand encoder.
  - **Layer `4` (`G-KV`) Quadratic Outlier:** `ffn_norm` RMS spikes to **`127.98`**, and **`39.1%`** of its GeGLU neurons have `|cos(gate_j, up_j)| > 0.30` (`19.5% > +0.30`, `19.6% < -0.30`, max **`+0.9037`** vs `0.8%–3.9%` in Stage II), computing signed quadratic magnitude terms (`x_j^2`-like products).
  - **Layers `13` (sliding) & `14` (global) Shared-KV Bottleneck:** `L13` writes the final sliding K/V cache shared by all `16` upper sliding layers (`15..33`); `L14` writes the final global K/V cache shared by all `4` upper global layers (`19, 24, 29, 34`). Although `blk.15..34.attn_k/v` exist in GGUF (`norm 15–23`), `shared_kv_layers = 20` never executes them. Simultaneously, `layer_output_scale` drops `9×–28×` (`0.08838` at `L13`, **`0.02856`** at `L14`), `|PLE_g|` shuts down (`0.60` at `L14`), and `post_ffw_norm` spikes to `45.68`.
- **Stage II (`L15..34`, `d_ff = 12,288`, `0` KV writes):** Pure shared-memory-reading conditional processor.
  - At `L16–18`, `99.2%–99.5%` of GeGLU neurons become orthogonal conditional gates (`|cos(gate_j, up_j)| ≤ 0.30`: `99.2%` `L16`, `99.5%` `L17`, `99.5%` `L18`).
  - Across `L29–32`, `mean |cos(gate_j, up_j)|` drops `3×` further to **`0.0325`** while `layer_output_scale` (`0.81–0.87`) and `|PLE_g|` (`16.5–18.3`) peak.

---

## 4. Probe 4 & Probe 6: Weight-Delta Autopsy — The `PLE` & `layer_output_scale` Parasite ([`probe4_deep_weight_circuits.py`](probes/probe4_deep_weight_circuits.py), [`probe6_weights_and_trajectories_deep.py`](probes/probe6_weights_and_trajectories_deep.py))

| Checkpoint | Primary Weight-Space Finding | Quantitative Evidence |
|---|---|---|
| **`D1`** (`blk.16.attn_output`) | Low-rank conditional readout edit over unchanged `L13` sliding KV | `||ΔW||_F = 0.02487` (`0.0452%`), `SR = 1.947`, `51.4%` rank-1; read energy distributed across `H1 (19.4%), H6 (16.3%), H3 (15.9%), H2 (15.8%)`. |
| **`harmony_v1`** | Dominated by per-layer embedding gates | **`8/8`** top relative edits are `blk.*.inp_gate.weight` (`mean 1.045%`, `6× > attn_output/ffn_down`). |
| **`harmony_v2`** | Rank-1 `PLE` `proj`/`inp_gate` shortcut coupled to static digit token IDs | `7/8` top relative edits hit `PLE` (`blk.32.proj = 0.951%`, `75.9%` rank-1; `blk.25.inp_gate = 0.895%`; `blk.31.proj = 0.699%`), coupling directly to `'4' (-0.377)`, `'6' (-0.349)`, `'1' (-0.286)`, `'mathrm' (+0.285)`, `'3' (-0.281)` in `per_layer_token_embd[:, 32]`. |
| **`subspace_v2`** (`Step 11`, `538` tensors) | Falsified `token_embd[' block']` drift; exposed `blk.0.inp_gate` & `layer_output_scale` overfitting | `token_embd[' block']` (`tok 3355`) `dW/W = 0.0000%`! Instead, `inp_gate` changed `205,565` values (`blk.0.inp_gate = 0.9647%`, **`3,200× > attn_output` `0.0003%`**) and `blk.0.layer_output_scale = 2.8445%` (`prechoice cont2 Step 57` likewise had `0.0000%` on `' block'`). |
| **`Run C`** (`clean60-c-livediff`) | Zero PLE edits; spontaneous concentration on `L13/L14` neck & Stage-II shared-KV `attn_output` readers | `0` PLE edits; Stage I `L0–12 = 0.473%`, Neck `L13–14 = 2.884%`, Stage II `L15–34 = 1.986%`; top 7 matrices are **all Stage-II `attn_output`**: `26a (6.29%), 27a (5.92%), 15a (5.68%), 30a (5.30%), 25a (5.23%), 28a (5.01%), 22a (4.55%)`. |

---

## 5. Probe 7 (+ Style-Stratified Control): Donor-Free Intra-Trajectory Cross-Stage Invariance on `Clean-60-v2` Half 0 ([`probe7_clean60_cross_stage_invariance.py`](probes/probe7_clean60_cross_stage_invariance.py))

Comparing **two stages inside a single execution** on `Clean-60-v2` Half 0 (`15 C_clean + 14 W_clean`, `0` donor traces, `0` vocabulary vectors `W_tok`, strictly pre-operator `offset = 0` before `+` or `-` is emitted):

| Merge | `cos(S1, S2_pre)` `C_clean` | `cos(S1, S2_pre)` `W_clean` | Pre-Branch `S1 ↔ S2_pre` AUROC | `cos(S2_pre, S3_pre)` `C_clean` | `cos(S2_pre, S3_pre)` `W_clean` | Operator-Contrast `S2_pre ↔ S3_pre` AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **`0a` (Token Control)** | `+0.7715` | `+0.7726` | `0.5429` *(chance)* | `+0.7345` | `+0.7617` | `0.4952` *(chance)* |
| `14f` (Neck FFN) | `+0.9195` | `+0.9117` | `0.7333` | `+0.9072` | `+0.9081` | `0.5286` |
| `20f` (Mid FFN) | `+0.8191` | `+0.8196` | `0.4619` | `+0.8350` | `+0.8454` | `0.5476` |
| `29a` (Late Attn Control) | — | — | — | — | — | `0.3905` |
| `32a` (Late Attn Control) | — | — | — | — | — | `0.4333` |
| **`33f` (Late Stage-II FFN)** | **`+0.4433`** | **`+0.5272`** | **`0.9762`** | **`+0.3918`** | **`+0.5878`** | **`0.9429`** |

- **Style-Subset Stratification (`Transcript Step 197`):** Strictly causal pre-branch `33f` `cos(T_33f(S1), T_33f(S2_pre))` achieves **`AUROC = 0.9818`** on the style-matched `cleanv2 / stylew` subset alone and **`AUROC = 1.0000`** on the `discovery / expanded` subset alone, ruling out prompt/template formatting confounds.

---

## 6. Probe 8: Model-Wide 35-Layer Post-Norm Silent Denominator-Sink Architecture & `harmony_v2` Perturbation Audit ([`probe8_post_norm_denominator_sinks.py`](probes/probe8_post_norm_denominator_sinks.py) · [`post_norm_denominator_sinks.json`](post_norm_denominator_sinks.json))

Following `researcher-challenger`'s observation (`Transcript Step 220`, [`../2026-12-02-frozen-panel-relationships/README.md`](../2026-12-02-frozen-panel-relationships/README.md)) that Stock `FFN20` row `1207` has the largest Euclidean row norm (`9.36`) paired with a near-zero `post_ffw_norm` gain (`+0.00296`), we scanned all `35` layers (`L00..L34`) of Stock Gemma 4 E2B and `harmony_v2` (`Steps 221–230`, `task-223` & `task-228`):

1. **Model-Wide Silent RMS-Denominator Sink Mechanism in Stock Gemma 4 E2B:**
   - In **`28/35` `ffn_down` matrices** (`|gain| < 0.07`; `26/35` with `|gain| < 0.02`, `24/35` with `|gain| < 0.01`) and **`29/35` `attn_output` matrices** (`|gain| < 0.09`; `28/35` with `|gain| < 0.02`, `27/35` with `|gain| < 0.01`), the **single largest-norm output row** (`3×–5×` median row norm) is paired with a near-zero `post_ffw_norm` / `post_attention_norm` multiplier (`0.0003–0.0630` vs median `1.1–6.7`).
   - Because Gemma 4 applies `RMSNorm` *before* multiplying by `post_ffw_norm` / `post_attention_norm`, driving that high-norm coordinate inflates the pre-norm sum of squares (attenuating the entire block's residual write—an automatic-gain / soft-skip control) while contributing `~0%` direct residual write!
   - Dedicated sink coordinates recur across multiple blocks: **`dim 1294`** is the #1 max-norm FFN sink across `L16, L19, L21, L22, L25` (`row_norm = 6.90–9.00`, `post_ffw = +0.00124..+0.00256`), **`dim 671`** across `L23, L24` FFN, and **`dim 1129`** across `L13, L15, L20` Attention (`post_attn = +0.00093..+0.00125`), whereas `L03`, `L10`, `L14` (`dim 850`, `post_ffw = +61.00`), and `L28–31` (`dim 438`, `post_ffw = +0.96..+1.17`) instead use their largest-norm row for direct high-gain residual emission.

| Layer Slice (Selected from Full 35-Layer Scan in [`post_norm_denominator_sinks.json`](post_norm_denominator_sinks.json)) | `ffn_down` Max-Norm Row (`dim`, `norm` vs `med`, `post_ffw_norm`) | `attn_output` Max-Norm Row (`dim`, `norm` vs `med`, `post_attention_norm`) |
|---|---|---|
| `L01` / `L02` | `dim 1178` (`9.73` vs `2.25`, `+0.00201`) / `dim 1479` (`8.02`, `+0.00135`) | `dim 183` (`3.25`, `+0.00745`) / `dim 864` (`5.00` vs `1.51`, `+0.00037`) |
| `L04` (`G-KV` Quadratic) | `dim 1340` (`8.89` vs `2.19`, **`+0.00214`** sink) | `dim 1295` (`11.04` vs `1.83`, `+2.31250` active emitter) |
| `L13` / `L14` (KV Neck) | `L13 dim 859` (`7.44`, `+0.01215` sink) / `L14 dim 850` (`9.19`, **`+61.000`** emitter) | `L13 dim 1129` (`4.33`, **`+0.00125`** sink) / `L14 dim 393` (`6.22`, `+0.01770` sink) |
| `L16, 19, 21, 22, 25` | Shared **`dim 1294`** (`6.90–9.00` vs `~2.65`, **`+0.00124..+0.00256`** sink) | `dims 496, 688, 1042, 138, 1534` (`3.09–5.28`, **`+0.00065..+0.00106`** sinks) |
| `L20` (`FFN20`) | **`dim 1207`** (`9.36` vs `2.70`, **`+0.00296`** sink vs `med 3.17`) | **`dim 1129`** (`4.09` vs `1.46`, **`+0.00093`** sink) |
| `L28–L31` | Shared **`dim 438`** (`5.71–7.53`, `+0.96094..+1.17188` active emitter) | `L28, 30 dim 438` (`+0.6016, +0.3281`) / `L29 dim 1180` (`+0.00068` sink) |
| `L32` / `L33` | `L32 dim 1150` (`6.75`, **`+0.00088`**) / `L33 dim 1404` (`7.74`, **`+0.00120`**) | `L32 dim 85` (`4.50`, **`+0.00031`**) / `L33 dim 939` (`4.44`, **`+0.00034`**) |

2. **Did `harmony_v2` Unmute the Post-Norm Sinks? (Falsified — Sinks Stayed Locked Within `≤ 1.5%`):**
   - Comparing `harmony_v2` (`working/best.gguf`) against Stock across all 35 layers' muted (`|v_0| < 0.01`) `post_ffw_norm` and `post_attention_norm` sink coordinates showed **tiny perturbations (`≤ 1.5%` relative, `≤ 0.00003` absolute)**:
     * Top `post_ffw_norm` sink moves: `L04 dim 1340` (`+0.002136 → +0.002167`, `1.5%`), `L33 dim 1404` (`+0.001198 → +0.001187`, `0.9%`), `L24 dim 671` (`+0.003342 → +0.003313`, `0.9%`), `L25 dim 1294` (`0.6%`), `L31 dim 274` (`0.5%`).
     * Top `post_attention_norm` sink moves: `L08 dim 1149` (`+0.000900 → +0.000892`, `0.9%`), `L23 dim 1114` (`0.6%`), `L21 dim 728` (`0.5%`), `L33 dim 939` (`0.4%`).
   - **Implication:** `harmony_v2`'s regressions did **not** come from unmuting post-norm denominator sinks; they came from its `PLE` (`inp_gate`/`proj`) shortcut and `L0–14` co-adaptation—directly motivating **Stage 1B**'s surgical `memfd` PLE-mask ablation.
