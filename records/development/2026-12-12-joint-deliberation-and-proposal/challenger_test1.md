# Round 1B — what did the candidate mechanisms actually preserve?

[Declaration](challenger_test1_declaration.json) · [analysis](challenger_test1.py) · [data](challenger_test1_results.json) · [external readings](challenger_test1_fields.json) · [identities](challenger_test1.lean) · Lean output · [hashes](challenger_test1_bindings.json) · local events

Retrospective, not validation. CPU-only read of archived inputs, P2 summaries, and existing checkpoint slices. No generation, model edits, new candidate, training, evaluation-set opening or GPU. All counts below describe the same reused cases. They are not independent trials. Read the result in three parts.

## 1. A condition on writes is not a clamp on memory

Stage 5C's [actual projection](../2026-12-12-stage5-io-separation-and-invocation/stage5c_receiving_organization_and_transplant.py#L345) accounts for both different K and V matrices, and the two diagonal learned gains. I recover retained norms .422761 (13a) and .525608 (13f) from the leading left singular vectors of the original stored Half-0 maps. Its 82.13% and 72.37% are fractions of **direction energy removed by row-space projection**. They are not measured fractions of actual memory removed.

Give the null its best case. Insert the gain-scaled direction directly at the **post-FFN, pre-side-branch** boundary of layer 13. This skips the possible extra effect from changing the original branch's normalization denominator and, for 13a, interacting with the FFN. Compare the directional derivative through the side branch, layer scale, attention-input RMS, both actual projections and each bank normalization to the same derivative along the original gain-scaled direction. Stack the 16 Stock prompt ends and the same 16 fixed-scaffold ends. The pre-rotary K norm is unaffected by the subsequent orthogonal rotation, ignoring quantization. Using the same nominal unit input direction, not the case-dependent firing amplitude:

|source direction|direct linear image / original direct|normalized, side response held fixed¹|with live side response¹|key only¹|value only¹|
|---|---:|---:|---:|---:|---:|
|13a|8.04e−15|6.76e−10|6.45%|0.53%|6.53%|
|13f|1.03e−14|1.31e−9|8.59%|2.77%|8.60%|

¹ Pooled vector norms, relative to the corresponding original-direction derivative through the full local branch, not relative to Stock activation size. Per-position joint ratios .0245–.0930 and .0223–.1272. Key and value components have different native magnitudes and cannot be added as percentages.

For z the archived residual and d the post-gain direction, the writer receives a perturbation proportional to **d + DPLE(z)d**, not d. The analytic replay uses the existing smooth tanh-GELU reference, the exact side input for that endpoint, and d(x/r) = d/r − x mean(x·d)/r³ coordinatewise (mean of elementwise products). The [Lean statements](challenger_test1.lean) check the linear, product and normalization identities, conditional on the scalar derivative rules; not the numerical approximation. This is a counterexample to *inferring* a functional null, not a measurement of the entire installed arm. The pre-normalization projection remains a real and substantial attenuation.

## 2. Can relative query–key motion tell which behavior succeeds?

The [archive writer](../2026-12-02-faraday-p2-probe/run_p2_remote.py#L250) saved two usable post-FFN states per block. For each of the 20 shared readers and eight heads, reconstruct the scaffold-end query and its own bank's keys at the last prompt position and last scaffold position using each checkpoint's appropriate maps, side inputs, scales, phase and RMS. Both positions are accessible at that query, 45 positions apart. Measure the change from Stock of **q·(k_prompt − k_scaffold)**. These are two known positions, not a discovered pair of competing operations. Report RMS across all 160 channels per question, then all 16 questions. No generated history enters. Separate the exact contributions Δq·d, q·Δd and Δq·Δd, d = difference of keys. Their RMS values are not additive.

|Compared to Stock|joint gap change|query only|key only|interaction|joint, rounded operands|
|---|---:|---:|---:|---:|---:|
|Harmony v1|.90734|.94666|.37765|.23677|.90795|
|Harmony v2|.30063|.32454|.10752|.01442|.30090|
|v2, just the local PLE maps from Stock|.29098|.30600|.10746|.01422|.29114|

Stock RMS 2.9504. Expansion residual RMS below 1.4e−15. Rounded sensitivity uses BF16 matrix operands and FP16 cached keys, not a bit-exact replay. **No model selection from these data.** On v2 the three exact cases rank lower than the thirteen misses in only 18/39 cross-pairs under either arithmetic. A06 exact .31815 vs B03 miss .31156. All v1 cases failed; its contrast with v2 says nothing about ordering successes within v1.

The conditional branch substitution reuses *every* saved v2 incoming state and changes just its local gate, projection and post-gain when computing the next Q or K. Its RMS change vs v2 was .05013 (.05049 rounded); relative to Stock the local-bank discrepancy fell (.2999→.2855), the global one rose (.3037→.3120). It is **not** the 105-tensor end-to-end ablation. No full corresponding states for Run C, that ablation or the projected arm were in the retained P2 tensor set; Run C's recorded temporary path and local run model folder held no pack. No archive retrieval attempted. We can compare their published behaviors, not invent their frames or explain a generation-time fork with these two points.

## 3. Match the actual cases before interpreting the arm

[5B](../2026-12-12-stage5-io-separation-and-invocation/stage5b_uv_chimera_results.json) and [5C](../2026-12-12-stage5-io-separation-and-invocation/stage5c_receiving_organization_results.json) store trimmed tails and aggregate Stock references. Rejoin to [Stock physics rows](../2026-12-02-stage4-crossdomain-primitive-organization/stage4b_zone_isolation_results.json) and [arithmetic rows](../2026-12-02-stage4-crossdomain-primitive-organization/stage4c_part2_nonceiling_results.json) by ID. In all 14 variants, inspect every ended physics row with at least one missing extracted summary field (11). The [extractor](../2026-12-02-stage1b-relational-and-ple-ablation/run_stage1b2_ple_mask_p2.py#L56) stops at a dollar sign immediately after an equals sign. Three clearly correct terminal triples had been lost:

|arm|case|available, required, decision|published → including visible misses|
|---|---|---|---:|
|Z2_U_null_L14_KV|A01|61, 60, YES|10→11|
|symU_x_iter3V|C04|171, 150, YES|5→6|
|randGpostU_x_symV|C01|89, 60, YES|5→6|

These are corrections to a terminal-summary comparison only. No re-audit of all already parsed fields or unavailable intermediate traces; no claim of fully correct computations from a tail. Reference scores are left as stored. Arithmetic here specifically means the separate three-digit task. Complete ID lists and the remaining arm rows are in `audit` in the data file.

|P2 intervention|kept of 8|new of 8|lost of 8|new IDs|
|---|---:|---:|---:|---|
|Run C|8|3|0|A05, A07, C02|
|projected 13a/f, with A01 correction|8|3|0|A05, B03, C04|
|Harmony v2|0|3|8|A05, A06, C04|
|v2, full PLE reversion|3|6|5|A05, A07, B03, C02, C03, C04|
|symbolic rank one|7|1|1|A07|
|Harmony-v1 U × its V|3|4|5|A05, A06, A07, A08|
|Harmony-v1 U × symbolic V|5|2|3|A05, C04|

The [1B panel](../2026-12-02-stage1b-relational-and-ple-ablation/stage1b2_ple_mask_p2_results.json) has the same Stock exact IDs. PLE reversion gained seven and lost one relative to v2, not nine independent repairs. The two 11s are complementary **on paper**, not a model with 13 successes. For the two Harmony-v1 U rows the total stayed seven as the identities changed. For ±iter3 U × symbolic V the 9→6 difference is three extra Stock losses (2→5), not a drop in gross gains (3→3, different IDs). Seven of the eight original physics successes survive the FFN1340-only arm; its 16/24 operation score and 14/24 task score do not belong to the projected-13 arm.

The eight arithmetic repeats for the stated selective symbolic V group excluding the cross-zone swap keep the same six original successes each. **Including** the swap with V still fixed loses one original success. The raw symbolic V with symbolic U keeps two; Harmony-v1 V with symbolic U keeps one. Input selectivity is strong evidence about risk here, not an invariant of V alone. No numerical filtering or fit was performed on these controls.
