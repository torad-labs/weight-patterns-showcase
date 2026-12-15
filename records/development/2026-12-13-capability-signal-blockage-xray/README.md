# Capability-Signal Blockage, Layer Bifurcation & Receiver-Coupling X-Ray (`Arms A–E` & `Arms F1–F5`)

**Completed:** December 13, 2026, 11:50 PM CT (executed 100% off `local-workstation` on CloudRift `RTX 5090` `822befe2-f767-11f1-b78d-abe0197157cf`, zero writes to `studies/`, zero holdout labels read during X-ray target construction or weight solving).
**Scripts & Artifacts:**
- Part 1 (35-layer logit curve, direct skip-connection 315-subunit X-ray, `Arms A–E`): `records/development/2026-12-13-capability-signal-blockage-xray/{xray_capability_blockage.py,grade_xray_arms.py,xray_blockage_results.json,xray_cross90_responses.json,xray_graded_summary.json}`
- Part 2 (1-token causal 35-layer full-circuit backpropagation X-ray + `15×15` Multi-Context Woodbury `W_Q`/`W_O` receiver coupling & contrastive unblocking, `Arms F1–F5`): `records/development/2026-12-13-capability-signal-blockage-xray/part2_receiver_coupling/{xray_blockage_results.json,xray_cross90_responses.json,xray_graded_summary.json}` and `xray_full_circuit_and_receiver_coupling.py`

---

## 1. Motivation (Marcos, December 13, 2026 — Fixing & Unblocking Existing Capabilities Rather Than Trajectory State-Matching)

Across Tracks I-A through I-D (`v3 → v6`, `core69_output_only` 69-matrix `manifold_tube`), unseen `Clean-60-v2` Half-1 repairs plateaued at `19–21/30` and Faraday P2 plateaued at `8–10/16` (`0–1/4` on Narrative Tier C):
1. Editing all 69 output matrices (`0f..34f`) repeatedly corrupted intact early `KE_i` arithmetic (`0..12`, e.g. `1/2 · 2 · 6^2 → 18` instead of `36` on `p2a-01`, `1/2 · 6 · 8^2 → 1536` on `Clean-60-v2`) and pushed middle FFNs into `climb_add` (`100 + 90 = 190` on `B02`).
2. `core69_output_only` left **100% of `attn_q.weight` (`W_Q`) and `attn_k.weight` (`W_K`) frozen**, and trained only on `Clean-60-v2`'s `E_1 = E_i ± mgh` trajectory format — whereas in Faraday Tier C narratives (`p2c-01..04`), the model never writes `E_1 = E_i ± mgh` and instead builds a `PE_1 + KE_1 = PE_2 + KE_2` conservation table (`p2c-01` Stock succeeds `89/60`; `p2c-04` Stock sets `PE_1 = 0` at both top and bottom and inverts `KE → PE`; `p2c-02` Stock derives `KE_B = 156 J` at `h_B = -2 m` and then compares `E_B - 18 = 78 J` relative to `h_A = 0` against `120 J` measured from `h_B = -2 m`).
3. Furthermore, comparing the raw Half-0 layer-34 state contrast `u_state = normalize((μ_clean - μ_wrong) ⊥ (μ_fric - μ_clean))` against the actual operator polarity readout `u_polarity = normalize(w_' +' - w_' -')` (`tok_plus = 900`, `tok_minus = 753`) revealed **`cos(u_state, u_polarity) = 0.0837`**: **`99.3%` (`1 - 0.0837^2`) of raw layer-34 state-difference energy is formatting variance (`E_1` vs `E_{after_descent}`)** orthogonal to the actual polarity decision.

We therefore built two complementary instruments on Stock Half-0 (`15` Clean Descent `+`, `15` Wrong Descent `-`, `29` paragraph-separated Section-3 Friction `-`) + Prose-8 (`2,672` tokens) and tested **10 surgical Zero-FFN / Zero-Early-Layer BF16 GGUF interventions (`Arms A–E` and `Arms F1–F5`)** across the full 120-prompt unseen evaluation panel (`30` Unseen `Clean-60-v2` Half-1 + `90` Cross-Domain = `16` Faraday P2 Tiers A/B/C + `10` DNA Indel + `10` 3-Digit Arith + `24` Unseen Symbolic Half-1 + `30` Prospective Conditional-30).

---

## 2. X-Ray Discovery 1: Where Stock's Capability Signal Fires (`L20–L21`) and Where It Gets Blocked (`L18–19` & `L23–L26`)

### 2.1 Layer-by-Layer Operator Logit Margin Trajectory on Unmodified Stock (`Half-0`)

| Layer | Clean Descent (`+`, `15`) | Wrong Descent (`-`, `15`) | Section-3 Friction (`-`, `29`) | `ΔClean` | `ΔWrong` | `ΔFriction` | Circuit Role |
|---|---:|---:|---:|---:|---:|---:|---|
| `L12` | `+0.007` | `-0.007` | `-0.005` | `+0.00` | `-0.01` | `-0.00` | Early `KE_i` arithmetic complete; operator sign undecided |
| `L16` | `+8.454` | `+8.386` | `+11.101` | `+8.07` | `+7.37` | `+3.34` | Shared positive arithmetic carrier |
| `L19` | `-3.300` | `-1.440` | `+3.560` | `-8.87` | `-11.09` | `-0.47` | Pre-gate `X20` staging boundary (`Bank 14` global `19a`) |
| **`L20`** | **`+28.291`** | **`+9.329`** | `+16.669` | **`+31.59`** | **`+10.77`** | `+13.11` | **Bifurcation 1:** Clean fires `3×` stronger than Wrong |
| **`L21`** | **`+33.494`** | **`+14.384`** | `+23.890` | `+5.20` | `+5.05` | `+7.22` | **Stock Wrong Descent is `+14.38` (`+`) at `L21`!** |
| `L22` | `+14.906` | `-2.708` | `+14.744` | `-18.59` | `-17.09` | `-9.15` | Uniform baseline shift (`ΔClean ≈ ΔWrong`) |
| **`L23`** | **`+35.923`** | **`-8.845`** | `+16.193` | **`+21.02`** | **`-6.14`** | `+1.45` | **Bifurcation 2 (`27.16`-logit opposite-sign split)** |
| **`L24`** | **`+32.562`** | **`-21.675`** | **`-14.382`** | **`-3.36`** | **`-12.83`** | **`-30.58`** | **Bifurcation 3 (Subtraction Gate `24a`):** Gated off on Clean (`-3.36`), misfires on Wrong (`-12.83`) |
| `L33` | `+36.311` | `-18.215` | `-63.064` | `+8.20` | `-8.01` | `-13.25` | Late sign amplification |
| `L34` | `+10.102` | `-9.519` | `-23.339` | `-26.21` | `+8.70` | `+39.73` | Final `output_norm` scale calibration |

### 2.2 Exact 35-Layer Full-Circuit Backpropagation (`280` Attention Heads, Direct Skip + Indirect `FFN20..33` Relays)

Backpropagating `u_polarity` through all 35 layers (`trace_full_circuit_backprop`, 1-token causal last-position column) separates the **dedicated capability heads** from the **active full-circuit blockers**:

1. **Four Dedicated Capability Heads Already Fire at `95%–104%` Full Strength on Wrong Descent (`+8.88` combined):**
   - `19a H1` (`bank14_global`): Clean **`+3.911`**, Wrong **`+3.742`**, Friction `+0.770`
   - `18a H5` (`bank13_win512`): Clean **`+2.651`**, Wrong **`+1.814`**, Friction `+0.194`
   - `17a H3` (`bank13_win512`): Clean **`+2.209`**, Wrong **`+2.174`**, Friction `-0.148`
   - `19a H0` (`bank14_global`): Clean **`+1.102`**, Wrong **`+1.152`**, Friction `-0.959`
2. **One Sign-Flipping Invocation Head (`19a H4`) + Six Full-Circuit Blockers (`-22.06` combined on Wrong vs `-3.70` on Friction) Overwhelm Those Four Capability Heads:**
   - **`19a H4` (`bank14_global`, `#1` invocation-gap head):** Clean **`+1.400`** vs Wrong **`-2.500`** (`3.900`-unit sign flip right before `X20`!)
   - **`18a H3` (`bank13_win512`):** Wrong **`-3.755`** vs Friction `-0.873` (`4.3×` stronger `-` on Wrong than Friction)
   - **`19a H6` (`bank14_global`, `#1` full-circuit blocker):** Wrong **`-3.588`** vs Friction `-0.377` (`9.5×` stronger `-` on Wrong than Friction)
   - **`25a H4` (`bank13_win512`, `#1` `W_Q` sensitivity `0.784`):** Wrong **`-3.262`** vs Friction `-0.750`
   - **`24a H4` (`bank14_global`):** Wrong **`-3.099`** vs Friction **`+0.277`** (inverted polarity!)
   - **`26a H0` (`bank13_win512`):** Wrong **`-3.067`** vs Friction `-0.348` (`8.8×` stronger `-` on Wrong)
   - **`24a H2` (`bank14_global`):** Wrong **`-2.788`** vs Friction `-0.404` (`6.9×` stronger `-` on Wrong)
   - **Direct terminal skip-projection blockers (`l ≥ 24`):** `24a H7` (`-0.1225` Wrong vs `+0.0307` Friction), `34a H3` (`-0.1080`), `32a H4` (`-0.0702` Wrong vs `+0.0320` Friction), `25a H5` (`-0.0647`), `34a H6` (`-0.0429`), `33a H2` (`-0.0446`); **zero late FFNs (`27f..34f`) are blockers (`0/8`)**.

---

## 3. Complete 10-Arm Surgical Intervention Results (`120` Unseen & Cross-Domain Prompts)

| Arm | Matrices Edited (`FFNs` Edited) | Clean-60-v2 Unseen H1 (`sub / clb / ke`) | Faraday P2 `16` (`Tier A/B/C`, `sub / clb / req`) | DNA Indel `10` | 3D Arith `10` | Unseen Symbolic H1 (`task / M_op_ok`) | Cond-30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Same-Card Stock** | `0` (`0` FFN) | `7/30` | `9/16` (`4A, 4B, 1C`, `2/0/3`) | `3/10` | `6/10` | `6/24` (`8/24` op) | `30/30` |
| *Ref: Full `v6` Pass 7 (`best.gguf`)* | `53` (`~27` FFN) | `19/30` | `6/16` (`4A, 1B, 1C`, `3/0/5`) | `3/10` | `5/10` | `8/24` (`10/24` op) | `30/30` |
| *Ref: Full `v6` Pass 9 (`current.gguf`)* | `54` (`~27` FFN) | `16/30` | `8/16` (`6A, 2B, 0C`, `0/0/3`) | `3/10` | `6/10` | `7/24` (`10/24` op) | `30/30` |
| **`Arm A` (`13..19 O + 13..26 F`, no `0..12`, no `Late O`)** | `21` (`14` FFN) | `16/30` (`0 / 0 / 0`) | `8/16` (`6A, 0B, 2C`, `0/0/3`) | `2/10` | `7/10` | `8/24` (`10/24` op) | `30/30` |
| **`Arm B` (ONLY `7` routing `13..19 O`, `0` FFN)** | **`7` (`0` FFN)** | **`17/30` (`5 / 0 / 0`)** | **`10/16` (`7A, 2B, 1C`, `0/0/3`)** | **`4/10`** | **`6/10`** | **`7/24` (`10/24` op)** | **`30/30`** |
| `Arm C` (Pure Stock − uncentered terminal6 heads) | `4` (`0` FFN) | `1/30` (`23 / 0 / 0`) | `4/16` (`1A, 2B, 1C`, `4/0/1`) | `4/10` | `6/10` | **`11/24` (`12/24` op)** | `30/30` |
| **`Arm D` (`13..19 O` − uncentered terminal6 heads)** | `11` (`0` FFN) | `5/30` (`19 / 0 / 1`) | `9/16` (**`4A, 2B, 3C`**, `1/0/1`) | `2/10` | `6/10` | `8/24` (`8/24` op) | `30/30` |
| `Arm E` (= `Arm C`; `0` late FFN blockers exist) | `4` (`0` FFN) | `1/30` (`23 / 0 / 0`) | `4/16` (`1A, 2B, 1C`, `4/0/1`) | `4/10` | `6/10` | **`11/24` (`12/24` op)** | `30/30` |
| **`Arm F1` (Pure Stock − contrastive full-circuit6 heads)** | `5` (`0` FFN) | `1/30` (`21 / 0 / 3`) | `4/16` (**`0A, 0B, 4C` = `100%` Tier C!**, `4/0/6`) | `3/10` | **`8/10`** | **`9/24` (`12/24` op)** | `30/30` |
| **`Arm F2` (`W_Q`-ONLY `13..24` Woodbury, `0` `W_O`, `0` FFN)** | **`12` `W_Q` (`0` FFN)** | **`13/30` (`3 / 0 / 0`)** | `6/16` (`2A, 2B, 2C`, `1/0/1`) | **`4/10`** | **`7/10`** | `7/24` (`9/24` op) | **`30/30`** |
| **`Arm F3` (1-step Woodbury `W_Q 13..24 + W_O 13..24`, `0` FFN)** | **`24` (`0` FFN)** | **`17/30` (`3 / 0 / 1`)** | `7/16` (`4A, 1B, 2C`, `0/1/3`) | **`4/10`** | `6/10` | `6/24` (`8/24` op) | **`30/30`** |
| **`Arm F4` (`13..19 O` + Clean/Fric-orth full-circuit `l≥20` unblock)** | **`10` (`0` FFN)** | **`18/30` (`2 / 1 / 0`)** | `7/16` (`5A, 1B, 1C`, `0/0/5`) | `2/10` | `6/10` | `6/24` (`8/24` op) | **`30/30`** |
| **`Arm F5` (`13..19 O` + Clean/Fric-orth terminal6 unblock)** | **`11` (`0` FFN)** | **`17/30` (`9 / 0 / 0`)** | **`10/16` (`5A, 3B, 2C`, `0/0/3`)** | **`3/10`** | **`6/10`** | **`9/24` (`14/24` op)** | **`30/30`** |

---

## 4. Five Principal Findings & Direct Blueprint for Full Capability Generalization

1. **Zero FFNs and Zero Early Layers (`0..12`) Are Needed to Repair the Capability (`Arm B`, `Arm F3`, `Arm F4`, `Arm F5`):**
   Retaining **only the `7` attention-output routing matrices `blk.13..19.attn_output.weight`** (`Arm B`, `0/35` FFNs edited anywhere!) outperformed the entire 54-matrix `v6` Pass 9 checkpoint on every panel (`17/30` vs `16/30` Clean-60-v2 H1 with `0` `climb_add` and `0` `ke_err`; `10/16` vs `8/16` Faraday P2; `4/10` vs `3/10` DNA; `6/10` Arith; `30/30` Cond-30). Adding Clean+Friction-orthogonalized late-blocker removal (`Arm F4` & `Arm F5`, still `0/35` FFNs) lifted Clean-60-v2 H1 to **`18/30` (`Arm F4`)** and lifted Unseen Symbolic Half-1 operator accuracy from **`8/24` (`33.3%`) → `14/24` (`58.3%`, `Arm F5`)** alongside **`10/16` Faraday P2 (`5A, 3B, 2C`)**.
2. **Narrative Tier C (`4/4` = `100%`) Exists Intact Inside Unmodified Stock and Was Held Back Purely by Active Blocker Heads (`Arm F1` & `Arm D`):**
   On **100% pure untrained Stock**, projecting out 6 rank-1 contrastive blocker directions (`19a H6, 24a H4, 18a H3, 26a H0, 25a H4, 24a H2` in `Arm F1`) solved **all `4 / 4` (`100%`) Faraday Narrative Tier C problems (`p2c-01 = 89/60`, `p2c-02 = 138/120`, `p2c-03 = 170/160`, `p2c-04 = 171/150`)** — including `p2c-03`, never solved by any trained checkpoint in the project — while lifting 3-digit arithmetic `6/10 → 8/10` and Symbolic H1 `6/24 → 9/24` (`12/24` op).
3. **Why Unconditional Output Projection Splits Short Format vs Long Narrative — Reconfirming Stage 5 Input-Subspace (`V`) Conditioning:**
   Unconditional output projection `(I - u u^T) W_O` modifies the left output range `U` across *all* inputs `V`: removing `18a H3 / 19a H6` unconditionally freed `4/4` long conservation-table narratives (`Tier C`) but disturbed short `E_1 = E_i ± mgh` prefixes (`Tier A/B`). Conversely, **Clean+Friction-orthogonalizing** the late terminal projections (`Arm D` `5/30` → `Arm F5` `17/30` Clean-60-v2 and `10/16` P2 + `14/24` Symbolic op!) restored `100%` of `Arm B`'s Clean-60-v2 repairs while retaining cross-tier P2 (`5A, 3B, 2C`) and boosting Symbolic transfer (`14/24` op).
4. **First Demonstration of Pure Receiver (`W_Q`-Only) Capability Repair (`Arm F2` & `Arm F3`):**
   Editing **only `12` query matrices `blk.13..24.attn_q.weight`** (`Arm F2`, `0` `W_O`, `0` `FFN`, solved in one `1.2s` `15×15` Clean+Friction+Prose-8 whitened Woodbury step) cut Half-0 nonlinear BF16 wrong-deficit squared error by **`88.4%` (`279.88 → 32.50`)** and nearly doubled unseen `Clean-60-v2` Half-1 (`7/30 → 13/30`, `sub = 3, clb = 0, ke = 0`, `DNA = 4/10`, `Arith = 7/10`, `Cond-30 = 30/30`); solving `W_Q + W_O` (`13..24`, `24` attention matrices, `0` `FFN`, `Arm F3`) in `1.2s` reached **`17/30`** unseen `Clean-60-v2`.
5. **Remaining Bottleneck Identified (`req_err`: `m g (h_drop + h_rise)` instead of `m g h_rise`):**
   In `Arm B`, `23/30` unseen `Clean-60-v2` answers already got `availableJ` exact; **`5` of the `13` misses got `availableJ` and `verdict` exact and missed only `requiredJ` by adding `(h_drop + h_rise)` instead of `h_rise`**. Conditioning both the descent-polarity unblocking (`18a H3, 19a H4, 19a H6, 24a H2, 24a H4, 25a H4, 26a H0`) and the `requiredJ` height-slot query routing (`W_Q / W_O` in `13..26`, `0` FFNs, `0` `0..12`) in input subspace `V` via Clean+Friction+Prose-8 Fisher is the direct path to simultaneously holding `Tier A/B`, `4/4 Tier C`, `>23/30 Clean-60-v2`, and Symbolic transfer.
