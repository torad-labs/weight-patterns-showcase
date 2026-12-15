# December 14 Milestone Checkpoint & Master Architecture Guide

**Marcos Damasceno · Torad Labs · December 14, 2026**  
*Complete scientific, mathematical, and codebase checkpoint across Phases I–V (November 5 – December 14, 2026)*

---

## 1. Research scope

[December 14 science correction](../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost.

### What We Are Trying to Achieve
We are **not** trying to teach a language model new facts or supervise surface wording. Across five weeks of native BF16 experiments on **Gemma 4 E2B** (`35` blocks, residual width `1536`, `3` merges/block = `105` merges/token, `538` trace-connected native BF16/FP32 tensors, shared KV banks exported by layers `13` and `14` into layers `15–34`), we proved repeatedly that **the base model already possesses the underlying reasoning capability** — executing it cleanly on some wordings or subtasks while misrouting, inverting, or actively suppressing it on others.

Our goal is a **100% computation-only, vocabulary-free weight repair** that:
1. **Unblocks and couples the model's existing internal capability** so failing executions read and compose the right stored operands from shared memory.
2. Keep controls distinct: the historical 16-prefix rounded sample is not proof of bitwise bank invariance.
3. Requires evidence from independent histories before a generalization claim. Existing Clean H1 and P2 are development panels.

### The four research constants
1. **Original wrong computational trace:** Layer output related to layer input ($T = \hat{h}_{\text{out}} - \hat{h}_{\text{in}}$, $L = \log(\|h_{\text{out}}\|/\|h_{\text{in}}\|)$, and equivariant perturbations $R_{\theta,e}(x;\delta) = z(x+\delta) - z(x)$), evaluated on identical tokens with unedited `0a == 0.0` as Control C1.
2. **Spotless correct computational reference (`Clean-60-v2`):** `30/30` eye-audited every-piece-correct native Stock traces paired `1:1` with `30` style-matched wrong traces ([`studies/04-round-2-overlap/inputs/clean-60-v2/`](../studies/04-round-2-overlap/inputs/clean-60-v2/)).
3. **Step-by-step computational trajectories:** Observed live block-by-block (`tools/observability/splice_path_card.py` on `:8793`, 3D Faraday Observatory `:8794` / [`apps/faraday-observatory/`](../apps/faraday-observatory/index.html), and 4-Mate Receiver Readout `:8797`).
4. **Purely computational stopping (`wrong_trace_approximated_correct_trace`):** Open-ended convergence inside natural leave-one-out clean spread (or BF16 fixed point / two consecutive non-improving causal passes) with `0a == 0.0` and zero arbitrary `max_passes`.

---

## 2. Five-Phase Chronological & Architectural Map (Nov 5 – Dec 14, 2026)

### Phase I — Single-Pair Edits, Multi-Trace DTW Overlap & 538-Tensor Backprop (Nov 5–22 · Papers 1–4)
- **Single-pair rank-1 BF16 edits (`A → B → C → D1`, [Paper 1](../reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf)):** Editing `blk.16.attn_output.weight` (`0.045%` norm) with inverse-second-moment background conditioning (`D1`) repaired `120 → 90 J` and sled `0 → 80 J`, preserved `7/7` prior chains, and cut generic background action `-85.5%` (with `0.0` difference in the retrieved `2,048`-D attention value vector across `3,228/3,228` shared decisions — proving `D1` changed **downstream use** of an already-retrieved memory), while leaving `1/4 → 1/4` on four excluded physics prompts.
- **60-trace DTW overlap (`a2-path`, [Paper 3](../reports/how-the-path-edit-works.pdf)):** Pure 105-merge turn DTW (`5.8×` chance, `0.825` split-half) editing layers `0–8` flipped `29/30` fitted descents (`17/30` complete, `12/30` controls broken) and `7/21` excluded Round-1 failures (`4/7` controls broken).
- **Iterative whole-trace backprop (`0 → 390`, [Paper 4](../reports/descent-trace-repair/milestone.md)):** Cut fresh computational loss `-78.09%`, repaired `11 → 91 J`, preserved `44 J` and `35/35` friction subtractions, lifted blind unseen panel chains `1/8 → 3/8` (downhill `4/8 → 3/8`), and proved via 35-matrix transplants ([`2026-11-17-descent-sign-swap`](../records/development/2026-11-17-descent-sign-swap/README.md)) that *either* `35 attn_output` *or* `35 ffn_down` matrices restore `91 J` along a shared pre-fork turn direction (`cos = +0.7364`).
- **Matcher-dropout diagnosis ([`2026-11-22-joint-loss-recheck`](../records/development/2026-11-22-joint-loss-recheck/README.md)):** Unanchored sparse operation training lowered logged loss `-25.7%` while carried loss rose `+22.6%` (`1/3 → 3/3` wrong descents).

### Phase II — Identical-Token Controls, Causal `Emergent` Localization & Spotless `Clean-60-v2` (Nov 23–29)
- **Computational stopping without text (`subspace-signal/2`, Nov 24):** Stage A (`runs/subspace-trace-stock-stage-a-v2/result.json`) flipped `91 J` at **Step 3** (`6.7×` faster); `cont1` proved the purely computational sum `L_sig + L_O` (zero text inspected) uniquely selects Step 7 (`0.002543 < 0.003607` Stock) and flags every off-manifold arithmetic drift (`0.0065–0.0310`).
- **The `0a` Text-in-the-Trace Discovery ([`2026-11-27-text-in-the-trace`](../records/development/2026-11-27-text-in-the-trace/README.md), [`2026-11-27-identical-tokens`](../records/development/2026-11-27-identical-tokens/README.md)):** In free-generation multi-pass runs (`iter3`), the **never-edited** first attention matrix `0a` moved `+0.630` alongside edited matrices (`+0.626`): `~70%` of free-generation trace movement and `62%–81%` of the unlocalized `W/C` axis was surface wording! From November 27 onward, **every evaluation enforces identical tokens with `0a == 0.0` exact**.
- On Old Cohort 60 the localized run got 11/15 originally wrong strict plus 13/15 originally right = **24/30 strict**; the four-operation audit gave 13+13 = **26/30**. Neither is the new Clean-60-v2 panel.
- **Spotless `Clean-60-v2` & 1-Variable Single-Pass Factorial (`Runs A, B1, B2, C`, Nov 28–29):** Auditing Old Cohort 60 revealed `28/30` `C` traces carried subtle intermediate flaws. Curating spotless `Clean-60-v2` (`30/30` every-piece-correct `C_clean` + `30` style-matched `W_clean`, `AUROC = 0.9644`, [`2026-11-28-clean-stock-cohort`](../records/development/2026-11-28-clean-stock-cohort/README.md)) and running four 1-variable single-pass solves established **Run C** (`io-influence-path-clean60-c-livediff`: `68/69` `+` unseen H1, `+17.71%` med / `+38.85%` `20f` closure, `3.39×` selectivity, `0.0192` right drift [`0/69` over ceiling], `7→15/30` unseen greedy, `4.2×` lower ordinary spillover [`0.0363`], [`2026-11-29-run-c-fresh-and-spillover`](../records/development/2026-11-29-run-c-fresh-and-spillover/README.md)).

### Phase III — Capability Relationships, `69-Core` Clean-Fisher Series & Stages `1A–6` Mechanism Discovery (Nov 30–Dec 13)
- **Why State-Ball Proximity $\neq$ Rule Execution (`Harmony v1` & `CapabilityRelationships.lean` `k1–k8`, Dec 1–2):** `layerwise-harmony-clean60-v1` (`523` unfrozen block tensors, `0` protection rows) became the first run to hit `wrong_trace_approximated_correct_trace` naturally (`66/66` diverging blocks inside Clean-60-v2 LOO spread, `97.3%` H0→H1 state transfer), yet unseen greedy physics collapsed **`7/30 → 0/30`** (`11/18` ordinary, `selectivity = 1.16×`, [`2026-12-01-layerwise-harmony-v1-eval`](../records/development/2026-12-01-layerwise-harmony-v1-eval/README.md)). [`CapabilityRelationships.lean`](../spec/lean/CapabilityRelationships.lean) proved why (`k2_convex_hull_fails_equivariance`: `0.0` convex-hull distance at both `x` and `x+δ` can execute the exact opposite sign `-1 vs +1`), and the real 7-checkpoint full-`1,536`-D Faraday P2 probe ([`2026-12-02-faraday-p2-probe`](../records/development/2026-12-02-faraday-p2-probe/RESULTS.md)) confirmed it on native Gemma 4 E2B.
- **Stages `1A–6` Cross-Domain & Architectural Discovery (`41` experiments, Dec 2–12):**
  * **PLE Bypass vs. `69-Core` Trunk ([`2026-12-02-stage1b`](../records/development/2026-12-02-stage1b-relational-and-ple-ablation/README.md)):** Masking `105` PLE per-layer-embedding shortcut tensors from `Harmony v2` immediately tripled Faraday P2 (`3/16 → 9/16`) and restored arithmetic (`0/10 → 6/10`); combined with Clean+Prose-8 Fisher curvature (`tube69_clean_prose8_fisher`), 1-pass `69-core` reached **`13/16` (`81.25%`) Faraday P2**.
  * **Second-Domain Symbolic Queue-Ordering & `3×3` Double Dissociation ([`2026-12-02-stage2`](../records/development/2026-12-02-stage2-nonphysics-capability-discovery/README.md), [`2026-12-02-stage3`](../records/development/2026-12-02-stage3-primitive-double-dissociation/README.md)):** Discovered an exact isomorphic failure outside physics (`Symbolic Queue-Ordering`, `15.0%` Stock accuracy on `release` vs `95.0%` on `intake`), localized three orthogonal internal primitives (`P1 Polarity`, `P2 Time-Window`, `P3 Background`), and demonstrated a clean `3×3` double dissociation + `U × V` chimera recombination ([`InfluenceOrganization.lean`](../spec/lean/InfluenceOrganization.lean) `m1–m8`).
  * **Query-Key Frame Rotation & Prospective `19→24` Relay ([`reports/capability-geometry/README.md`](../reports/capability-geometry/README.md), [`2026-12-12-receiver-function`](../records/development/2026-12-12-receiver-function/README.md), [`next-address-relay`](../studies/04-round-2-overlap/runs/next-address-relay/README.md)):** Rigidly rotating block-21 queries preserved all query lengths and mutual angles (`O(n)` invariants) yet shifted depth/speed value influence by **`29.0% / 27.6%`** at fixed keys; co-rotating each head's key view restored it (`Frame.lean`). Separately, block 19's read pointed through block 24's weights to `126/128` Spanish turn choices before seeing the rule menu.
- **Closing the `69-Core` State-Tube Series (`Harmony v3 → v4 → v5 → v6`, Dec 12–13):**
  * `v3` (`5f330bcd…`, pass-local LOO dead-zone): `+40.17%` unseen tube closure, `0.0652` clean drift, `14/30` C60-H1, **`7/10` zero-shot Antiparallel DNA Indel** (`18/18` Ord, `30/30` Cond-30).
  * `v4` (`64f182d7…`, Stock LOO dead-zone) & `v5` (`8272aef0…`, floored ridge `λ ≥ 0.1`): `+50.22% / +53.22%` unseen tube closure, **`21/30` (`70%`, `3.0×` Stock) C60-H1**, `10/16` P2 (`v5` P7), while clean drift plateaued at `0.0910`.
- Harmony v1 met 66/66 state criteria while greedy physics fell 7/30 → 0/30. That state criterion was insufficient. v6 P7 (selected) = **36.62%** closure, **0.0580** right drift, **19/30** Clean, **6/16** P2. P9 (terminal) = **37.82%**, **0.0578**, **16/30**, **8/16**. Drift fell **36.5%** from 0.0910, not to zero. v7 was prepared, not executed.

### Phase IV — Exploratory receiver interventions

- X-Ray cosine **+0.0837** leaves 99.3% of energy orthogonal to one [+]−[−] embedding axis after friction removal; the cause is not identified as formatting. F1 was an edit: P2 C 4/4 but A 0/8, B 0/4 and Clean **1/30**.
- V1a Zero (τ=.05, scale=2) vs V1b Retain (.02, 1.5) changed dose too: Clean 17→16 and original-wrong 7→6, despite DNA 1→6. V1b replayed at 14 in Front A; V2 P2 13 originally, 12 in Q. At fixed settings, Retain−Zero before dose and rounding is τs P M⁻¹, not generally null on fit directions.
- KV producers are layers **13 and 14**. Historical bank comparisons sampled the first **16 prefixes**, maximum absolute float difference rounded to eight decimals (1e−8 reporting granularity). Not an all-prefix bit audit, a 0a test, or proof about diverging generations. Post-bank ordering is conditional on identical inputs.
- S4: fitting leak −69.7%/−81.5%, Tier A 7/8, Clean 21/30 [6/15/1], P2 12 raw → 13 adjusted /16 [8/5/1], Symbolic 7/24 [3/4/3].
- S5: −64.1%/−70.0%, Tier A 8/8, Clean **21/30 [5/16/2]** (11 originally right + 10 originally wrong), P2 **12 raw → 13 adjusted /16 [8/5/1]**, Symbolic **5/24 [3/2/3]**. Three of 538 tensors; 10,191,937 of 12,582,912 eligible BF16 entries changed (≈0.20% of 5.1B). The ≈0.16% figure belongs to S2a.
- C1b/C2: 9/13 tensors, including six O projections at 18,19,21,24,25,26. Both Clean 21/30 [7/14/0], P2 respectively 9/16 [7/2/2] and **6/16 [6/0/3]**. C3: six tensors, Clean 21/30 [5/16/2], P2 13/16 [8/5/1]. Removing 18,19,21 while changing order and parent does not isolate a relay.
- B1–B3 use labelled sites and polarities but not a vocabulary vector for the Symbolic tasks. B2 Clean 14/30 [5/9/2] accompanies P2 3 raw → 4/16 [4/0/5]. B3 **15/24 [6/9/0]** Symbolic = **6/12** both correct, with one M_time loss, Clean **11/30 [5/6/2]**, P2 **4/16 [4/0/5]**.
- B4 starts from S5 and uses physics constraints: Clean **18/30 [5/13/2]**, P2 **12/16 [8/4/1]**, Symbolic **11/24 [5/6/1]**, DNA **+2/−2**. Not a no-physics control.

### Phase V — Rotation synthesis; Phase VI not executed

The proposed gate distinguishes left SO(256), SO(512), SO(256) per head at 23,24,25. A right input rotation is different. Norm preservation before rounding does not guarantee correct retrieval, commuting RMSNorm gain/epsilon, RoPE or BF16. Record rank per head; below full rank O(d) is unidentified, SO(d) can still have freedom if at least two directions are missing. Reject deficient fits for installation.

## Artifact map

[Formal contracts](../spec/lean/EQUATIONS.md) · [typed registry](../studies/04-round-2-overlap/RUN-CATALOG.md) · [case decisions](../records/retrospectives/2026-12-14-unified-paired-evidence-ledger.md). R2: 329.28 GB historical payload plus 32.38 GB disposable scratch.
