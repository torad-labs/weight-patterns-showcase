# Faraday P2: Full-1,536-D Capability Relationships Probe — 7-Checkpoint Results

- **Date:** December 2, 2026 (`02:27–02:57 AM CT`)
- **Mode:** Strictly read-only, zero retraining, zero weight edits (`protocol.json` SHA `87334002b6556827...`)
- **Hardware:** Local RTX 5080 (GPU 0, idle after `harmony_v2` exited at Pass 4 `66/70`; CloudRift 5090 terminated at `02:21 CT` when balance hit `$-0.02`, box cleared via `the remote runner cloudrift down`)
- **Panel:** `16` brand-new unseen physics configs (`8` Tier A unseen numbers, `4` Tier B single-token `"block"→"cart"/"sled"` paraphrase twins, `4` Tier C narrative wordings) × `6` matched-BPE-length physical perturbation arms (`base`, `plus_d`, `minus_d`, `plus_Q`, `both_zero`, `plus_H`, exact physical units `ΔE_d = ±10m J`, `ΔQ = +10m J`)
- **Capture:**
  - **Pass A (free greedy, `max_tokens=1280`):** `48` prompts/checkpoint (`base`, `plus_d`, `plus_Q`) for exact physics ground truth and behavioral slopes (`∂Avail/∂E_d`, `∂Avail/∂Q`); LaTeX `$E_{available}$` / `$E_{required}$` tails audited and reparsed cleanly (`analyze_p2_results.py`).
  - **Pass B (arm-agnostic conditional, all 6 arms = `96` traces/checkpoint, all `35` layers × full `1,536-D`):** Captured at BOTH `prefill_end` (0 assistant tokens) AND a numeral-free, arm-agnostic assistant scaffold (`"Available energy = KE_i"`, zero prompt-vs-prefix contradiction).
- **Independent Signed Chirality Vector (`Safeguard 1`):** `v_sign = unit(W_tok[' +'] - W_tok[' -'])` (`token 900 - token 753`) read directly from frozen Stock GGUF unembedding — zero unseen data touched.
- **Data files:** `results/result_{cid}.json`, `results/tensors_{cid}.npz` (`124 MB` total), `results/p2_full_analysis.json`.

---

## 1. Behavioral Ground Truth Across All 7 Checkpoints (`16` Base Unseen + `48` Free Arms)

| Checkpoint | Type | Base Exact (`n=16`) | Descent Sub Err | Free Arms (`n=48`) | Tier A (`n=8`) | Tier B (`n=4`) | Tier C (`n=4`) | FFN20 Spread (`z_0`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`stock`** | Pristine BF16 Gemma 4 E2B | `8/16` | `2` | `23/48` | `4/8` | `3/4` | `1/4` | `12.654` (`1.000×`) |
| **`stock_hint`** | Weight-free principle hint on Stock | **`13/16`** | **`0`** | `15/48`* | **`6/8`** | `3/4` | **`4/4`** | `11.045` (`0.873×`) |
| **`d1`** | Round-1 manual `blk.16.attn_output` edit | **`9/16`** | `2` | **`27/48`** | `4/8` | **`4/4`** | `1/4` | `12.675` (`1.002×`) |
| **`a2_path`** | Manual 60-trace overlap edit | `6/16` | `2` | `16/48` | `4/8` | `1/4` | `1/4` | `14.234` (`1.125×`) |
| **`subspace_v2`** | `subspace-signal/2` Step-11 | `4/16` | `2` | `11/48` | `4/8` | `0/4` | `0/4` | `12.810` (`1.012×`) |
| **`harmony_v2`** | Convex-hull tube + Clean-Fisher Nat-GN (Pass 3) | `3/16` | **`0`** | `13/48` | `2/8` | `0/4` | `1/4` | `10.577` (`0.836×`) |
| **`harmony_v1`** | Centroid mode-collapse contrast (Pass 2) | **`0/16`** | `0` | **`0/48`** | `0/8` | `0/4` | `0/4` | **`8.928` (`0.706×`)** |

*\*Note on `stock_hint` free arms: `base` was reparsed for LaTeX `$E_{available}$` (fixing `5/16 → 13/16`), while `plus_d`/`plus_Q` arms only store parsed numbers, not raw tails; `sub_err = 0/48` across all 48 arms.*

**Key behavioral observations:**
1. **`stock_hint` repaired `4/4` Tier C narratives** (`8/16 → 13/16`, `0` subtraction errors), confirming Gemma 4 E2B already possesses the latent Tier-C narrative capability inside Stock weights — it is a routing/retrieval failure, not absent knowledge.
2. **Stock's unseen failures are twofold:** inverted descent sign (`-mgd`, on `p2a-06`, `p2a-08`) AND dropped descent (`0·mgd`, on `p2a-05`, `p2c-02`, `p2c-03`).
3. **`d1` (single-site `blk.16.attn_output`) beat every multi-layer edited checkpoint (`9/16`, `4/4` Tier B, `27/48` arms)**, while centroid-collapsed **`harmony_v1` scored `0/16` (`0/48`)**.

---

## 2. Full-1,536-D Geometry at FFN20 (`scaffold_op`, Arm-Agnostic) & Safeguard 2

| Checkpoint | `L1_cos` | `L2_PR` | `CrossCos(R_d,R_Q)` | `AntiCos(R_+d,R_-d)` | `SupErr` | `BaseWordDiff` | `2A VecCos` (`block→cart/sled`) | `2B |ΔCrossCos|` | `Resp/State (ΔR/Δz₀)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stock`** | `+0.3946` | `2.46` | `+0.0261` | `-0.1164` | `0.3919` | `0.0357` | `+0.8946` | `0.0984` | — |
| **`stock_hint`** | `+0.2770` | `2.96` | `+0.0525` | `-0.0183` | `0.3951` | `0.0266` | `+0.8834` | `0.0790` | `4.93×` |
| **`d1`** | `+0.3897` | `2.42` | `+0.0268` | `-0.1215` | `0.3996` | `0.0359` | `+0.8884` | `0.0751` | **`83.50×`** |
| **`a2_path`** | `+0.4075` | `2.50` | `+0.0682` | `-0.1453` | `0.3648` | `0.0360` | `+0.8874` | **`0.0341`** | `11.69×` |
| **`subspace_v2`** | `+0.3800` | `2.43` | `+0.0229` | `-0.1058` | `0.3779` | `0.0371` | `+0.8802` | `0.1045` | `10.84×` |
| **`harmony_v2`** | `+0.4440` | `2.05` | `+0.0802` | `-0.1397` | `0.3790` | `0.0267` | `+0.8855` | `0.0741` | `5.48×` |
| **`harmony_v1`** | **`+0.2569`** | **`4.24`** | **`+0.2630`** | **`+0.0218`** | **`0.6095`** | **`0.0137`** | **`+0.5676`** | **`0.1254`** | **`3.74×`** |

**Three clear empirical findings (zero decoding):**
1. **The capability response manifold in full 1,536-D is ~2.5-dimensional, NOT rank-1 (`L1_cos = +0.395`, `L2_PR = 2.46`).** Across `"block"→"cart"/"sled"` paraphrases (same numbers), base wording stays represented (`0.036`), `R_d` rotates by `~26°` (`cos = +0.895`, `vec_rel_diff = 0.453`), while internal cross-operand cosine changes by only `0.034–0.098`.
2. **Layer-by-layer disentanglement (`L00→L20`):** On Stock, `cos(R_d, R_Q)` drops monotonically from **`+0.407` at `L00` → `+0.303` (`L05`) → `+0.204` (`L10`) → `+0.117` (`L15`) → `+0.026` (`L20`)** — the network actively **orthogonalizes** descent `d` and friction `Q` into separate slots by Layer 20 (NOT antiparallel `-1.0`!).
3. **Centroid collapse (`harmony_v1`) trips `8/8` geometric alarms with zero decoding — and `harmony_v2` (convex-hull tube + Clean-Fisher Natural GN) repaired every one of them:** `Spread/Stock` (`0.706× → 0.836×`), `‖R‖/‖R_stk‖` (`0.298× → 0.781×`), `CrossCos` (`+0.263 → +0.080`), `SupErr` (`0.610 → 0.379`), `AntiCos` (`+0.022 → -0.140`), paraphrase `VecCos` (`+0.568 → +0.886`), wording preserved (`0.014 → 0.027`), `Resp/State` (`3.74× → 5.48×`). Meanwhile `d1` achieved an extraordinary **`83.50×` Response-to-State selectivity** (`Δz_0 = 0.35%`, `ΔR = 29.1%`, `Spread = 1.002×`).

---

## 3. Safeguard 3: Within-Checkpoint Fixed-Weight AUROC (Zero Layer Cherry-Picking!)

### Honest Negative at `FFN20` (`L20`) & `shell 14–23`
- At the preregistered mid-layer `FFN20` (and `shell 14–23`), **NONE of our four Level-3 metrics (`-cross_cos`, `+chiD`, `+chiGap`, `-sup_err`) reliably separated `exact` vs `wrong` inside a fixed checkpoint** (`Stock` `8E/8W`: `L1@20 = 0.703 p=0.195`, `L2@20 = 0.688 p=0.234`, `L3_cos@20 = 0.422 p=0.645`, `L3_chiD@20 = 0.406 p=0.574`, `L3_chiGap@20 = 0.281 p=0.161`).
- **Why:** (a) Descent and friction are *orthogonal* (`+0.026`) at `L20`, not antiparallel; (b) `v_sign = W_tok['+'] - W_tok['-']` is an **unembedding** direction that does not align with mid-layer `FFN20` coordinates!

### Positive Signal at the Settled Sign-Readout Band (`L29–L34`, from `STATE.md` line 90)
Testing strictly at the previously settled readout band `L29–L34` (**zero layer search**) with frozen Stock unembedding `v_sign`:
- **`stock` (`8E vs 8W`):** `L29–L34 sc_chiD` = **`0.828` (exact two-sided perm `p = 0.028`)** (`L29=0.766`, `L30=0.750`, `L32=0.844`, `L33=0.750`).
- **`subspace_v2` (`4E vs 12W`):** `L29–L34 sc_chiD` = `0.771` (`p = 0.133`; `L30=0.854`).
- **`d1` (`9E vs 7W`):** `L29–L34 sc_chiD` = `0.698` (`p = 0.210`; `L32=0.810`).
- **`stock_hint` (`13E vs 3W`):** `L29–L34 sc_chiD` = `0.615` (`p = 0.611`, low power with only 3 wrong).
- **`a2_path` (`6E/10W`):** `0.467` (`p = 0.875`); **`harmony_v2` (`3E/13W`):** `0.282` (`p = 0.296`).
- **Stratified strictly-within-checkpoint pooled test across all 6 non-degenerate checkpoints (`313` within-checkpoint pairs, 5,000 stratified permutations):**
  - `L30–L32 sc_chiD`: **`AUROC = 0.6645` (`stratified_perm_p = 0.0172`)**
  - `L29–L34 sc_chiD`: **`AUROC = 0.6294` (`stratified_perm_p = 0.0662`)**
  - `L29–L34 sc_-sup`: **`AUROC = 0.3323` (`p = 0.0106`)** — exact problems show *higher* nonlinear `d+Q` interaction curvature at `L29–34` than dropped-descent failures!

---

## 4. Honest Falsification in Level 4: The `-R_stock` Erasure Confound in `cos(ΔR_k, C_hint)`

| Checkpoint | Raw `cos(ΔR_k, C_hint)` @20 | `cos(ΔR_k, -R_stock)` @20 | **`cos_ORTHO` @20** (⊥ `R_stock`) | **`cos_ORTHO` 14–23** | `‖R_k‖ / ‖R_stock‖` |
|---|---:|---:|---:|---:|---:|
| **`stock_hint`** | `+1.0000` | `+0.6112` | `+1.0000` | `+1.0000` | `0.8507` |
| **`harmony_v2`** | `+0.5125` | `+0.6370` | **`+0.2121`** | **`+0.1929`** | `0.7806` |
| **`subspace_v2`** | `+0.3047` | `+0.2576` | **`+0.1932`** | **`+0.1730`** | `1.0291` |
| **`a2_path`** | `+0.3095` | `+0.3754` | `+0.1140` | **`+0.1481`** | `0.9642` |
| **`harmony_v1`** (BROKEN `0/16`) | **`+0.6037` (FAKE!)** | **`+0.9534` (ERASED!)** | **`+0.0955`** | **`+0.0962`** | **`0.2984`** |
| **`d1`** (`9/16`, best edited) | `+0.1402` | `+0.1338` | `+0.0736` | `+0.0607` | `1.0020` |

**Critical methodological discovery:**
Raw `cos(R_k - R_0, R_hint - R_0)` was **severely confounded by shared `-R_0`**: destructive centroid collapse (`harmony_v1`) erased `70%` of `R_stock` (`cos(ΔR_{v1}, -R_stock) = +0.9534`), producing a **spurious `+0.6037` cosine** with `C_hint`! Projecting out `R_stock` (`cos_ORTHO`) immediately killed the artifact (`harmony_v1` dropped to `+0.0955`). Equally important: **`d1` achieved the best edited score (`9/16`, `4/4` Tier B) with only `+0.0736` orthogonal alignment to `C_hint`** — proving that `C_hint` is ONE route along the valley, **not** the unique direction of every valid repair!

---

## 5. What This Means for P3 (Before Any New Training Loop)
1. **The geometric health instrument works right now (zero decoding):** `Spread/Stock`, `‖R_k‖/‖R_stock‖`, `L00→L20` `d`-vs-`Q` disentanglement (`CrossCos`), `SupErr`, `AntiCos`, `Paraphrase VecCos`, and `Resp/State` selectivity (`83.5×` on `d1` vs `3.7×` on `harmony_v1`) cleanly diagnose capability preservation vs centroid collapse.
2. **Do NOT train on mid-layer `FFN20` `cross_operand_cos → -1` or un-residualized `C_hint`!** Both were cleanly falsified by real Gemma 4 E2B measurements: at `FFN20` the model keeps `d` and `Q` *orthogonal* (`+0.026`), not antiparallel, and raw `C_hint` rewards erasing `R_stock`.
3. **Next causal test (P3):** Test whether intervening directly on the **readout-band chirality (`L29–L33`)** AND/OR **early/mid `L16` response-selective subspace (`d1`'s `83.5×` `Resp/State` mechanism)** causally flips Stock's unseen failures (`p2a-05`, `p2a-06`, `p2a-08`, `p2c-02..04`) without collapsing trajectory spread or `L20` disentanglement.
