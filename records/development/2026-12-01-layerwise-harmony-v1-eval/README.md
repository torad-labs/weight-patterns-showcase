# `layerwise-harmony-clean60-v1` (Pass 2, Natural Stop) — Unseen Half-1 & 90-Question Evaluation

**Date:** December 1, 2026 (completed 11:00 AM CT)  
**Model audited:** `studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf`  
**SHA-256:** `315425b0e52c2e98269a45ed216de09423d8fea25dcef7a625a5e24fc1d94b9e` (exact match to `pass-2/half0-jloc.json`, archived & SHA-256 verified in Cloudflare R2 `torad-research`)  
**Stop signal:** `wrong_trace_approximated_correct_trace` in Pass 2 (**first run ever to place `66/66` (`100%`) diverging blocks inside spotless `Clean-60-v2` LOO resolution**, `69/69` blocks closer to Correct than Wrong, `0a == 0.0` exact Control C1).

---

## 1. Whole-GGUF Byte & Dtype-Aware Weight Audit
- **Partition integrity:** `78/78` non-editable tensors byte-identical (including all `8/8` `0a` tensors, `token_embd`, `per_layer_*`, `blk.34.{inp_gate,proj,post_norm}`, `output_norm`, and unused late KV tensors); header/padding/tail byte-identical.
- **523 editable tensors (`F32` norms/scales + `BF16` matrices):** **`0` NaN/Inf**, `523/523` changed (`347,129,716` values across 2 passes).
- **Cumulative `dW/W` from Stock (`ORIGINAL_MODEL`):**
  - Median tensor `dW/W`: **`0.0753%`**, Peak tensor `dW/W`: **`2.9735%`** (`blk.15.inp_gate.weight` — **`6.3×` calmer** than frozen `unified-revision-v2`'s single-pass `18.74%`, and `attn_output` median `0.1736%` is **`108×` calmer**).
  - By family (median cumulative `dW/W`): `inp_gate` `1.012%`, `attn_q` `0.408%`, `attn_k` `0.360%`, `proj` `0.358%`, `ffn_gate` `0.230%`, `ffn_up` `0.199%`, `attn_output` `0.174%`, `ffn_down` `0.122%`, `attn_v` `0.113%`, all RMSNorms `0.0002%–0.0041%`, `layer_output_scale` `0.0000%` (max `0.0004%`).

---

## 2. Side-by-Side Comparison: Unseen Half-1 Traces, 60-Question Clean-60-v2 & 30-Prompt Ordinary Spillover

| Metric (Read-Only Evaluation) | Run C (`clean60-c-livediff`, 69w, stay+livediff) | `v6` Milestone (Old-60, 69w, stay) | `unified-revision-v2` (Pass 1, 69w frozen, `stay=False`) | **`layerwise-harmony-v1` (Pass 2, 523w unfrozen, `protection_rows=0`)** |
|---|---|---|---|---|
| Control C1 `0a` max abs diff | `0.0` | `0.0` | `0.0` | **`0.0`** |
| H0 diverging blocks inside resolution | — | — | `61/66` (`92.4%`) | **`66/66` (`100.0%`)** |
| Peak single-tensor `dW/W` | `~4.7%` | `~4.7%` | `18.74%` (`31a`) | **`2.97%` cum (`1.96%` P2)** |
| H0 → Unseen H1 `active_along` | — | `+0.406` (H1) | `+0.782 → +0.670` (`85.6%`) | **`+0.759 → +0.732` (`96.4%`)** |
| H0 → Unseen H1 `sq_err_closed` | `+23.2% → +17.7%` (`76.4%`) | `+61.3% → +54.3%` (`88.7%`) | `+83.7% → +68.0%` (`81.2%`) | **`+63.6% → +61.8%` (`97.3%`)** |
| Unseen H1 `gain_sq_err_closed` | `+14.4%` | — | `+73.4%` | **`+80.1%`** |
| Unseen H1 word-cond (`p = 0.0001`) | `+0.0171` | `+0.0542` | `+0.1239` | **`+0.2721` (`2.20×` v2)** |
| Unseen H1 `active_rms` / `intact_rms` | `~0.12 / 0.036` | `0.208 / 0.075` | `0.341 / 0.155` | `0.399 / 0.366` |
| Unseen H1 selectivity (`act / intact`) | **`3.39×`** | **`2.75×`** | `2.35×` | **`1.16×`** |
| Unseen H1 `right_rms` / `prompt_rms` | **`0.0192 / 0.0086`** | `0.0622 / 0.0156` | `~0.194 / ~0.16` | `0.358 / 0.304` |
| Ordinary 30-prompt resp / prompt RMS | **`0.0363 / 0.0374`** | `0.1498 / 0.1584` | `0.1997 / 0.1667` | `0.2915 / 0.2671` (`arith: 0.3448`) |
| Ordinary verifiable (`18`, Stock `18/18`) | **`18/18`** | **`18/18`** | `12/18` (`6` arith broken) | `11/18` (`7` arith broken; `0` cutoffs) |
| Unseen Clean-60 greedy (`30`, Stock `7/30`) | **`15/30`** (`9/23` rep, `6/7` kept) | **`24/30`** (`11/15` rep, `13/15` kept) | `0/30` (`avail=0`, `req=30`) | `0/30` (`avail=0`, `req=5`) |

---

## 3. Root-Cause Diagnosis (Clean Two-Variable Separation)
Comparing all four runs isolates two distinct mechanisms with zero ambiguity:

1. **Unfreezing all 523 participating weights with Lean `(i1)–(i4)` floored Block-Jacobi Gauss-Newton worked cleanly as an optimizer:**
   - Achieved **`66/66` (`100%`)** diverging blocks inside resolution (`wrong_trace_approximated_correct_trace`), **`97.3%` out-of-sample H0→H1 transfer**, **`2.20×`** stronger beyond-words signal (`+0.2721`, `p = 0.0001`), near-exact quadratic trust fidelity (`med ρ = 0.973`), near-zero norm/scale hijacking (`ns = 0.0001`), and **`6.3×–108×` calmer weights** (`max 2.97%`, `attn_output 0.17%`).
2. **Fitting ONLY the `266` diverging steps (`3.5%` of wrong-answer tokens, `protection_rows = 0`) — while omitting the `7,336` intact wrong steps (`96.5%`) and `15` spotless correct traces — caused non-selective global shift (`selectivity = 1.16×`, `intact_rms = 0.366`):**
   - Inspecting `clean60_responses.json` and `ordinary_responses.json` confirms the model broke basic multiplication/addition on **intact** steps (`1/2 * 3 * 64 = 18 J`, `3 * 4 * 4 = 12`, `6 * $7 = $14`, `25 + 60 = 27`), because without the already-matching 96.5% of the trace in the single trace-matching objective, the Gauss-Newton minimum-norm update moved every step uniformly (`intact_rms = 0.366` ≈ `active_rms = 0.399`, `ordinary_arith_rms = 0.345`).
   - **Next logical hypothesis:** Keep ALL 523 unfrozen weights (`Q/K/V/O`, `gate/up/down`, `inp_gate/proj` — which provide massive context-gating nullspace that frozen 69-matrix `Run C` lacked) and match the **complete** computational trace (diverging steps → `T*`, already-matching intact wrong + spotless correct steps → `T_orig` under the same `S_T, S_L` with zero veto gates) — first formalized in Lean 4 (`Section j`: full-trace orthogonal subspace separation) and validated on `simulate_layerwise_fullblock.py`.
