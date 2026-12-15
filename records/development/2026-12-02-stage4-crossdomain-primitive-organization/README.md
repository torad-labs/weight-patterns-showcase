# Stage 4 — Cross-Domain Primitive Organization: Shared Pre-Token Computation, Zone Isolation, Unrelated-Domain Transfer, and Weight-Space Unification

**Timestamp:** December 2–3, 2026 (CT)  
**Master Session Catalog:** [`../2026-12-02-session-experiments-master-index/README.md`](../2026-12-02-session-experiments-master-index/README.md)  
**Frozen Experimental Instrument (Untouched, Zero Refitting):** `step3b_half0_prefork_op.npz` (`dir_op_prefork`: 10 pre-deduction BF16 matrices `{2f, 5f, 6a, 6f, 7f, 13a, 13f, 19a, 20a, 21a}`, derived 100% from Half-0 non-numeric Symbolic Queue Ordering `Ada/Ben`, `Atlas/the implementation agent`, `Argos/Beryl`; zero numbers, zero physics, zero token/unembedding objectives, evaluated in RAM `memfd`).  
**Artifacts:**
- [`stage4a_weights_and_shared_geometry.py`](stage4a_weights_and_shared_geometry.py) · [`stage4a_weights_and_shared_geometry.json`](stage4a_weights_and_shared_geometry.json)
- [`stage4b_split_instrument_zones.py`](stage4b_split_instrument_zones.py) · [`stage4b_zone_isolation_results.json`](stage4b_zone_isolation_results.json)
- [`stage4c_unrelated_domains_and_null_controls.py`](stage4c_unrelated_domains_and_null_controls.py) · [`stage4c_unrelated_domains_results.json`](stage4c_unrelated_domains_results.json)
- [`stage4c_part2_nonceiling_probe.py`](stage4c_part2_nonceiling_probe.py) · [`stage4c_part2_nonceiling_results.json`](stage4c_part2_nonceiling_results.json)
- [`stage4d_rigor_and_historical_audit.py`](stage4d_rigor_and_historical_audit.py) · [`stage4d_rigor_and_historical_audit.json`](stage4d_rigor_and_historical_audit.json)

---

## 1. What Symbolic Ordering and Physics Share Before Token Emission

### 1.1 Not a `+` Sign Operator, Spatial Vector, or Generic Sequence Step
Inspecting the exact solutions changed by `±0.02 · dir_op_prefork` on Faraday P2 Tier A proves the shared mechanism is **not** a `- → +` sign bias:
- **`p2a-05` (`4 kg, 5 m/s, 2 m drop, 18 J loss, 2 m climb`):** Stock had `sub_err = False` (`Available = 32 J = 50 - 18`, omitting the `80 J` descent energy rather than subtracting it); `+dir_op_prefork` repaired it to `112 J / 80 J / YES`.
- **`p2a-07` (`5 kg, 6 m/s, 2 m drop, 16 J loss, 3 m climb`):** Stock **already added the descent** (`Available = 174 J` exact), but evaluated `Required energy` relative to the wrong reference datum (`150 - 174 = -24 J`); `+dir_op_prefork` (and `Zone III` `{19a, 20a, 21a}` alone!) repaired `Required = -24 J → 150 J`.
- **`p2a-06` (`4 kg, 8 m/s, 3 m drop, 24 J loss, 4 m climb`):** Stock failed **both** `Available = -16 J` and `Required = 176 J (= 160 - (-16))`; `+dir_op_prefork` repaired both (`224 J / 160 J / YES`).

**Shared computational primitive (`Relational Frame-Conditioned State Binding`):** Whenever a multi-stage system undergoes an intermediate transition (`Ben steps out of line` shifting downstream indices before `reinserts behind Cy`; `2 m descent` converting potential energy into kinetic energy before dissipation and climb; `5' single-base deletion` shifting coding coordinates before `5'→3'` reverse-complement indexing), the model must **transform how the active transition binds to the evolving reference anchor** rather than applying the surface predicate to a stale or unshifted datum.

### 1.2 Direct Weight Anatomy & The Domain-Agnostic 3-Head Relational Triad (`19a → 20a → 21a`)
1. **Rank-1 Visible Residual Steering (Not RMS-Denominator Attenuation):** All 10 matrices of `dir_op_prefork` are `99.27%–99.93%` rank-1 (`stable_rank = 1.0007–1.0073`), write into high-gain `post_norm` coordinates (`1.056×–1.597×` isotropic gain) with near-zero RMS-denominator sink mass (`sink_u1^2 ≤ 0.0017`; `FFN20` row `1207` sits at only the `22.6`th / `10.7`th excitation percentile for `19a` / `20a`).
2. **`13a → L14` Shared-KV Neck Amplification:** `13a`'s emitted residual direction couples into `blk.14.attn_q` (the query projection forming the last global KV bank read by layers `19–33`) at **`1.243×`** — **`32.6×` stronger** than early matrices (`2f = 0.038×`, `7f = 0.037×`).
3. **Domain-Agnostic 3-Head Relational Triad at `{19a, 20a, 21a}`:** Reading Stock's attention distributions at Symbolic Ordering's pre-deduction fork (`t_m3_fork`) and unseen `Clean-60-v2` Half-1 Physics's pre-choice site (`S2_pre`), the dominant edited heads of `19a`, `20a`, and `21a` bind the **exact same three abstract roles** over `L14`'s shared global KV cache:
   - **`L19.H2` (Reference Anchor Head):** Attends to the anchor entity in Symbolic Ordering (`"Cy"`, `".**"`, `p = 0.30–0.35`) and to the anchor energy symbol in Physics (`"E"`, `"initial"` / `"i"`, `"="`, `p = 0.28–0.29`).
   - **`L20.H2` (`29.0%` of `20a` — Transformation Clause Head):** Attends to the relational transition clause in Symbolic Ordering (`"Ben [steps] out ... and [re]inserts behind"`, `p = 0.37–0.46`) and to the physical conversion clause in Physics (`"potential energy lost during the 1 m descent"` / `"work done by gravity is mgh_1"`, `p = 0.32–0.36`).
   - **`L21.H7` (`31.3%` of `21a` — Stage-Boundary / Committed-State Head):** Attends to the committed prior-step boundary in Symbolic Ordering (`"New Order: ... \n\n**Step"`, `p = 0.38–0.44`) and to the prompt stage sequence + equation boundary in Physics (`", descent, dissipation,"` + `"\n$$h_{descent} = ...$$\n$$E"`, `p = 0.32–0.39`).

### 1.3 Pre-Token 70-Merge Cross-Domain Alignment (`t_m3_fork` ↔ `S2_pre`)
Projecting unseen `Clean-60-v2` Half-1 Physics states (`15 C_clean` vs `15 W_clean` at `S2_pre`) zero-shot onto Symbolic Half-0's pre-fork `Op_OK - Op_ERR` axis (`stage4a_weights_and_shared_geometry.json`):
- Positive cross-domain alignment emerges at the shared-memory neck and Stage-II/III consolidation: **`12a`** (`cos = +0.103, +4.05σ, AUROC = 0.711 / 0.748`), **`13a`** (`cos = +0.121, +4.76σ, AUROC = 0.778 / 0.637`), **`16a`** (`cos = +0.081, +3.18σ, AUROC = 0.724 / 0.815`), **`24f`** (`AUROC = 0.822 / 0.741`), **`28a`** (`cos = +0.082, +3.21σ, AUROC = 0.791 / 0.607`), and **`29a`** (`AUROC = 0.724 / 0.793`).
- At `20a / 20f`, `cos(axis_sym[t_m3_fork], axis_phys[S2_pre])` **inverts sign** (`-0.115 / -0.082`, `-4.50σ / -3.22σ`), reflecting a phase difference: `t_m3_fork` sits *before* the stage heading/frame opens (analogous to Physics's `event ~244` 67 tokens earlier in `same-input-operation-comparison`), whereas `S2_pre` (`event ~312`) sits *inside* the already-opened equation.
- Surface-control check at `0a` (`cos = +0.157`): inspecting exact pre-fork tokens (`stage4d`) shows that successful executions in both domains slightly favor explicit symbolic state identifiers (`E_i` / `E_{initial}` vs raw `J` literals in physics; direct entity tuples vs `*` commentary bullets in symbolic ordering) even before deeper layers run.

---

## 2. Operation vs. Information vs. Context Framing: 3-Zone Isolation (`Stage 4B`)

We partitioned the frozen 10-matrix `dir_op_prefork` (`α = +0.02`, zero refitting, `max_tokens = 1792` so zero narrative answers truncate) into three disjoint architectural zones:
- **Zone I (`{2f, 5f, 6a, 6f, 7f}`):** Early local-context & schema parser (`L2–7`).
- **Zone II (`{13a, 13f}`):** Shared global-KV memory writer (`L13 → KV_{13,14}`).
- **Zone III (`{19a, 20a, 21a}`):** Pure projected memory use (`attn_output` `W_O` over **100% unchanged** `L0–18` states, queries, and `KV_{13,14}` retrieval).

| Arm (`α = +0.02`, RAM `memfd`) | Tensors | Unseen SymH1 `M_op` | Unseen SymH1 `M_time` | Phys P2 Total (`1792` tok) | Tier A (`block`) | Tier B (`cart`/`sled`) | Tier C (`narr`) | `sub_err` | `req_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock` | 0 | `9/24 (37.5%)` | `18/24 (75.0%)` | `8/16` | `4/8` | `3/4` | `1/4` | `2` | `2` |
| `zone1_early_L2_7` | 5 | `11/24 (45.8%)` | `16/23 (69.6%)` | `9/16` | **`7/8`** | `2/4` | `0/4` | `1` | `1` |
| `zone2_kv_neck_L13` | 2 | `10/24 (41.7%)` | `17/23 (73.9%)` | `8/16` | `4/8` | **`3/4`** | `1/4` | `2` | `3` |
| `zone3_proj_use_L19_21` | 3 | `8/24 (33.3%)` | `17/23 (73.9%)` | `8/16` | **`6/8`** | `2/4` | `0/4` | **`0`** | `3` |
| `zone23_no_early_L13_21` | 5 | **`12/24 (50.0%)`** | **`21/23 (91.3%)`** | `7/16` | `4/8` | **`3/4`** | `0/4` | **`0`** | `4` |
| `full_zone123_plus` | 10 | **`16/24 (66.7%)`** | `18/23 (78.3%)` | **`11/16`** | **`8/8`** | `1/4` | **`2/4`** | `1` | `1` |

### Why Tier A Improved (`4/8 → 8/8`) While Tiers B and C Appeared Damaged
1. **Tier C (`narrative`) was NOT a pure capability regression — removing the `1280`-token cap revealed `+dir_op_prefork` IMPROVED Tier C from `1/4 → 2/4` (`p2c-03`: `50 → 170 J`; `p2c-04`: `71 → 171 J`; total P2 `8/16 → 11/16`), requiring all three zones (`Zone I+II+III`) together!** Explicit relational frame verification expanded narrative derivations to `1,354–1,424` tokens, which had been cut off just before the summary line at `1280` tokens.
2. **Tier B (`cart`/`sled` 1-word swap) exposes two distinct context-interaction mechanisms:**
   - **Source-framing contamination in `Zone I` (`L2–7`):** `zone1_early_L2_7` *alone* caused `p2b-02-sled` to collapse (`100 J → 0 J`), whereas `Zone II`, `Zone III`, and `Zone II+III` (`L13–21`) **all preserved `p2b-02-sled` token-for-token exact (`100 J / 90 J / YES`)** and held Tier B at **`3/4` (`100%` of Stock)**!
   - **Noun-triggered schema over-composition (`p2b-01-cart`):** Replacing token #2 `"block"` with `"cart"` triggers a roller-coaster `Point A → B → C → D` schema; under `Zone III` / `Full`, `Available energy = 61 J` stays exact, but the strengthened relational binder **over-composes the reference shift onto `Required energy`** (`61 + 100 = 161 J`).
3. **Pure Projected Memory Use (`Zone III: {19a, 20a, 21a}`) vs. Memory Formation (`Zone II: {13a, 13f}`):**
   - On Physics Tier A (where Stock already writes the physical quantities into `KV_{14}`), **`Zone III` alone (`{19a, 20a, 21a}`, zero upstream edits) eliminated subtraction errors (`2 → 0`) and lifted Tier A `4/8 → 6/8`** (repairing `p2a-05` and `p2a-07`).
   - On Symbolic Queue Ordering (where the unshifted entity tuple must be written cleanly at `L13` AND projected at `L19–21`), `Zone II` (`+1`) and `Zone III` (`-1`) combine **super-additively** (`Zone II+III = +3` on `M_op`, while lifting `M_time` from `18/24 → 21/23 = 91.3%` with `0` breaks!).

---

## 3. Zero-Shot Transfer to Nine Human-Unrelated & Negative-Control Domains (`Stage 4C`)

We tested the **exact frozen Symbolic Queue instrument** (`+0.02`, `-0.02`, `Zone I`, and `Zone II+III`, **zero fitting**) across 9 domains (100 prompts total) spanning molecular biology, short-selling finance, software `git` diffing, Boolean truth-teller logic, timezones, SaaS ledgers, multi-digit arithmetic, and general factual/coding tasks:

| Domain | Suite | Type | Stock | `+OP` (`Zone 1–3`) | `Zone 1` (`L2–7`) | `Zone 2+3` (`L13–21`) | `-OP` (`-0.02`) | Key Mechanistic Observation |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`antiparallel_dna_indel_frame`** (`n=10`) | `4C-Part2` | Molecular Biology (`5'→3'` indel + reverse-complement index) | `4/10` (`bug=1`) | `2/10` (`cut=3, bug=0`) | — | **`6/10` (`+2, bug=0`)** | **`1/10` (`-3, bug=3`)** | **`6×` bidirectional swing (`60%` vs `10%`)!** `Zone 2+3` repairs `dna-01` & `dna-09` (`Tag moves 7→6; 13-6+1=8`); `-OP` triples unshifted-indel bugs (`dna-08, 09, 10`); `Zone 1` causes verbose cutoffs. |
| **`short_margin_price_inversion`** (`n=10`) | `4C-Part2` | Finance (short-position P&L on price drops/rallies) | `10/10` (`bug=0`) | `10/10` (`bug=0`) | — | `9/10` (`bug=1`) | **`8/10` (`-2, bug=2`)** | Reversing `-OP` induces the **exact inverted-short-polarity error** (`fin-06: 105→35`, `fin-08: 104→-16`, subtracting `$N·ΔP` on a price drop!). |
| **`knights_knaves_truth_frame`** (`n=12`) | `4C-Part1` | Boolean Epistemic Logic (zero numbers/space) | `11/12` | `11/12` | `11/12` | **`12/12` (`+1`)** | `11/12` | `Zone 2+3` resolves the 1 non-terminating deductive loop cleanly (`12/12` ended & exact vs `11/12` on `Zone 1` / `+OP`). |
| **`timezone_frame_inversion`** (`n=12`) | `4C-Part1` | 1-step Clock Offset | `12/12` | `12/12` | `12/12` | `12/12` | `12/12` | Ceiling across all 5 arms: 1-step initial offset requires no mid-chain anchor update. |
| **`compounded_base_shift_ledger`** (`n=12`) | `4C-Part1` | SaaS Billing (explicit `"of that discounted subtotal"`) | `12/12` | `12/12` | `12/12` | `12/12` | `12/12` | Ceiling across all 5 arms: explicitly naming the updated anchor in text bypasses the implicit binding bottleneck. |
| **`git_patch_line_frame_shift`** (`n=10`) | `4C-Part2` | Software Diff Cut-and-Paste Line Numbers | `0/10` (`bug=2`) | `0/10` (`bug=4`) | — | `0/10` (`bug=3`) | `0/10` (`bug=5`) | **Informative floor boundary:** Stock lacks the editor cut-and-paste line-shift axiom (*"remains the same after a cut and paste"*); amplifying relational binding cannot invent missing domain rules (`pass@1 = 0`). |
| **`nonframe_3digit_alternating_arith`** (`n=10`) | `4C-Part2` | **Non-Ceiling Negative Control** (`(a·b)-(c·d)+(e·f)`) | **`6/10`** | **`6/10` (`+0`)** | — | **`6/10` (`+0`)** | `5/10` (`1 cut`) | **Exact item-by-item invariance** (`[T,F,F,F,T,T,T,T,T,F]` across Stock, `+OP`, and `Zone 2+3`), ruling out generic arithmetic/CoT improvement. |
| **`nonframe_multidigit_arith`** (`n=12`) | `4C-Part1` | Negative Control (`(a·b)+(c·d)`) | `12/12` | `12/12` (`+0`) | `12/12` (`+0`) | `12/12` (`+0`) | `12/12` (`+0`) | Zero effect across all 5 arms. |
| **`ordinary_nonframe_controls`** (`n=12`) | `4C-Part1` | Negative Control (facts, code, binary, GCD) | `11/12` | `11/12` (`+0`) | `11/12` (`+0`) | `11/12` (`+0`) | `11/12` (`+0`) | Zero bystander collateral effect across all 5 arms. |

---

## 4. Revisiting Historical Repairs & Failures in Weight Space (`Stage 4A` & `4D`)

Measuring **singular-value-energy-weighted Gram overlap beyond `post_norm` coordinate anisotropy** (`stage4d_rigor_and_historical_audit.json`, exact random expectation = `1.000×`; explicitly correcting unweighted `top-4` tail inflation on rank-1 matrices) between Symbolic `dir_op_prefork` and seven historical Physics checkpoints reveals a sharp organizational principle:

| Historical Physics Checkpoint | Scope & Generalization | Input-Space Overlap (`V`, Haar `1.00×`) | Output-Space Overlap Beyond `g_post` (`U`, `1.00×` null) | Peak Shared Output Hubs & `20a` Head Profile Correlation |
|---|---|---:|---:|---|
| **`a2-path`** (Nov 10, `L0–8`) | Multi-problem (`29/30` `+`, generalized `7/21`, broke `12/30` C) | `0.794×` | **`3.151×`** | **`5f = 5.04×`, `6a = 4.07×`, `7f = 2.51×`** (pure `Zone I` early frame steering!) |
| **`harmony_v1`** (Dec 1, `Clean-60-v2`) | Multi-problem (`97.3%` H1 trace transfer) | `0.911×` | **`2.854×`** | **`13a = 10.70×` (`|cos|=0.108`), `21a = 5.44×`, `19a = 3.26×`** (`Zone II + III`) |
| **`iter3`** (Nov 26, `Cohort-60`) | Multi-problem (`0.479×` H1 RMS, `13/15` C intact) | `0.740×` | **`2.487×`** | **`20a = 10.96×` (`|cos|=0.097`), `19a = 3.63×`**, `20a` head profile **`r = +0.465`** |
| **`iter1`** (Nov 25, `Cohort-60`) | Multi-problem (`80%` H1 C intact, `2/15` H1 W) | `0.765×` | **`2.281×`** | **`20a = 8.01×`, `19a = 4.19×`**, `20a` head profile **`r = +0.521`** |
| **`harmony_v2`** (Dec 1, `Clean-60-v2`) | Multi-problem (`manifold_tube` Natural GN) | `0.919×` | **`1.794×`** | **`21a = 6.38×` (`|cos|=0.075`), `19a = 2.74×`, `13a = 2.26×`** |
| **`subspace_v2`** (Nov 24, 1-pair `91 J`) | Single-prompt fit (`5/12` novel numbers, **`0/16` reworded**) | `0.520×` | **`0.710×`** (below null!) | `20a = 0.174×`, puts `65.3%` on `L20.H5` (**`r = -0.471` anti-correlated** with Symbolic `20a`!) |
| **`D1` vs `B`** (Nov 7, `16a` single matrix) | `D1` repaired sled + climb; `B` left both unchanged | Same output vector, different input key (`whitened` vs `unwhitened`) | Architectural homologue of `Zone III` (`attn_output` projected use over unchanged `L14` KV; `u1_cos(16a,20a)=0.017` across distinct layers) | Proves input-key conditioning determines *when* a projected-use operator fires without misfiring on background tokens. |

### The "Input-Orthogonal, Output-Funneled" Organization of Reusable Primitives
1. **Why naive matrix cosines missed the connection (`frob_cos ≈ 0.000`):** In `W = U Σ V^T`, `V` reads domain-specific surface features (`"Ada/Cy/behind"` vs `"kg/m/J"` vs `"5'-ATGC-3'"`), so `V_sym ⊥ V_phys` (`0.74×–0.92×`). Yet multi-instance learning across unrelated domains converges into the **same low-dimensional output control channels (`U`, `3.6×–11.0×` at `13a, 19a, 20a, 21a` and `4.1×–5.0×` at `5f, 6a`)** that steer shared downstream relational heads and FFNs.
2. **Why single-pair trajectory fits (`subspace_v2`) and post-fork pulls (`early-27-prechoice-pullback`) failed to generalize across wording:** Fitting a single prompt's trajectory adjusts idiosyncratic token-route heads (`L20.H5`) rather than the shared `(Anchor, Transformation, Boundary)` triad (`L19.H2 / L20.H2 / L21.H7`), and pulling at `event 312` acts 67 tokens *after* the reference frame was already committed at the pre-deduction boundary (`event 244`).
3. **Why `a2-path` generalized broadly yet broke `12/30` correct answers while `Zone II+III` (`L13–21`) transfers cleanly to alien surface domains (`DNA`, `Tier B`):** Editing `Zone I` (`L0–8`) powerfully steers early frame parsing (`3.15×` shared with `a2-path`), but couples to surface vocabulary priors; isolating `Zone II+III` (`L13–21`, shared-memory write + projected use) decouples the reusable relational primitive from the source domain's surface template.
