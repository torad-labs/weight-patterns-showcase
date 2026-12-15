# How the Track II measurements were made

[Findings](README.md) · [Declaration](declaration.json) · [Pre-read reduction plan](readout-plan.md) · [Follow-up crossing](crossing-plan.md) · [Magnitude control](specificity.md)

## Scope and order

Offline development analysis of prior measurements; no native training run, model installation, generation, GPU access, or use of the closed two-property, reserved, or no-fit panels. Outcomes from earlier studies were already known. No labels were supplied to the replay or geometric reductions. All scope comparisons are retrospective. The two follow-ups are reactions to findings here, not predeclared tests. No inference from a large count of dependent rows to population precision.

[Inputs](inputs.py) reconstructs only the fixed inputs and experimental slots. The physics and single-property prompt IDs match the saved histories. The ledger uses the six literal specifications and formatting of [Test 5](../2026-12-12-joint-deliberation-and-proposal/carbon_test5_round3a_counterexamples_and_scope.py), not execution of its trainer. The [24 queue histories](../2026-12-02-stage3-primitive-double-dissociation/step3b_stock_48.json) use their recorded prompts and lengths. The positional controls are fixed by the problem generator, not discovered from internal states. This is vocabulary-free computation **given annotated inputs**, not automatic task discovery.

|Source|Inputs|Pairs|What varies|
|---|---:|---:|---|
|[Physics, no hint](../2026-12-02-faraday-p2-probe/p2_remote_bundle.json)|96|80|16 bases, each with depth ±1 m, loss +10m J, both positive increments, required height +1 m; m in 10m is mass in kg|
|[Single-property tables](../../../studies/04-round-2-overlap/runs/next-address-relay/README.md)|128|320|Four full 2⁵ panels; 16 pairs per factor per family|
|Ledger|30|24|Six bases × active, rival, rule and wording changes|
|Queue|24|12|Same order, opposite requested positions|
|Total|278|436|29,813 input positions; 19,190 distinct causal prefixes|

All but 12 pairs preserve length. The six ledger rule and six wording changes are retained separately; the rule change switches both account and sign. The four physics noun twins reuse numerical configurations. “Orthogonal” means controlled factors, not perpendicular vectors. Stock's [architecture](../../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/weights-read.json) sets all dimensions, bank ownership and available sites.

## Three different comparisons

1. **Full slices at fixed input.** [CPU graph](graph.py) and [capture](capture.py) evaluate Stock, v1 outputs (`c1`), v2 outputs (`c2`), and v2 inner + output matrices (`inner`) through block 24. These short keys are not the C1 untouched-attention control. Both output slices take O and FFN down from an existing checkpoint, otherwise Stock. The 201-matrix historical scope also takes Q, K, V, gate and up from v2; it is not output-only. Each mode recomputes its own banks. No new weights are constructed or written. The inputs are the same at every mode; the generated histories that followed these prompts in separate behavioral studies are not replayed.
2. **One sender, Stock receiver.** [Edges](edges.py) uses the original Stock state and mixture at one last-position sender, substituting the alternate O action in the arithmetic only. All later transformations remain Stock. The two memory banks are clamped to that question's reconstructed Stock banks, including block 14 for the 13→15 comparison. This removes the new-memory route, not the intervening nonlinear updates. D1 instead starts with the pair of recorded post-FFN, pre-side-branch block-16 base states and uses the same Stock side computation and reconstructed memory to evaluate reader 17. It is a hybrid boundary check, not a replay of the D1 model. There are no corresponding perturbed raw states for a D1 factorial branch analysis.
3. **Historical activation exchanges.** [Original native operation](../../../studies/04-round-2-overlap/runs/next-address-relay/exchange.py): subtract (p₀−p₁)(v₀−v₁) in the selected heads of the block-19 mixture, with p from the full history, not a two-slot softmax. This intervention predates the present study. We replay the arithmetic for calibration and use the **original native** measurements for the signed crossing. This is not a trained output map and the sizes of the different arms are not matched.

The CPU path uses the trusted [pack reader](../../../studies/04-round-2-overlap/runs/receiver-state-function/readback.py) and its [recorded pack receipts](../../../studies/04-round-2-overlap/runs/receiver-state-function/models.json): prior whole-pack digests, size and modification time, rehash on metadata change. [Inventory](inventory.json) recomputes the Stock 70-output digest (0f0059ee…e15f) and compares every output BF16 entry. v1 and v2 totals 80,920,315 and 42,424,899 match the historical [Test 2](../2026-12-12-joint-deliberation-and-proposal/carbon_test2_full70_rescue_and_composition.json) counts, **not** a new whole-file identity proof of the old transient arms. The original 0a O matrix is unchanged; all 278 last-input 0a writes are exactly equal across the four replay modes. The separate [weight audit](weights-read.md) is structural, not a functional classifier.

Within a prompt, the trace uses FP32 operations on unpacked BF16 matrices, actual gains, normalization, rotary phase, causal attention (score scale one), FP16-rounded bank K/V, nonlinear FFN, gated side branch and exit scale. Each distinct causal prefix has one owner. No attention crosses prompts; padding cannot enter at a real endpoint. Banks 13 and 14 are built on full histories. Once both banks exist, later layers need only the prompt endpoints since no new memory is written. See [graph helpers](../../../code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py) and the native model. This is not bitwise native arithmetic.

## The receiver crossing

At each fixed input let x,y be the Stock and altered residual entering the receiver. Let a=A(x), b=A(y) be the two projected, normalized attention writes using the same frozen memory. A change in read here must come via the query, not a changed receiver weight or a changed key/value bank. F is the actual receiver FFN write, including its normalizations. Evaluate

    f00=F(x+a), f01=F(x+b), f10=F(y+a), f11=F(y+b).
    carry  = y−x
    read   = b−a + [(f01−f00)+(f11−f10)]/2
    direct = [(f10−f00)+(f11−f01)]/2
    output = (y+b+f11)−(x+a+f00) = carry + read + direct
    interaction = f11−f10−f01+f00.

“Direct” means direct at this receiver, not a path skipping earlier blocks. The two exact orders use read-first with direct-last or read-last with direct-first. Averaging assigns half the interaction to each; the order-specific terms remain available. [Lean identities](Relay.lean) are coordinatewise, including finite differencing the split. In FP32 the largest checked absolute split residual was 7.60×10⁻⁶. The self-exchange produced exactly zero for all components and exactly the same gap. Ratios are of stacked Euclidean norms of the paired changes in each 1,536-dimensional component. The carry and dot products are retained: these norms are **not** additive shares. Q and centered scores are separate diagnostics in their own units.

For full slices the merge coordinate is z = (out/‖out‖ − in/‖in‖, log(‖out‖/‖in‖)). We also record actual Q and raw writes separately. [Geometry](geometry.py) verifies the paired squared-norm identity for every mode, feature, pair and block and reports R, C, both endpoint motions, relative changes and cosines. The physics cancellation diagnostic stacks all 12 FFN turns and gains without an estimated weight or a dimension reduction. The simultaneous depth and loss changes cancel in available **joules**, not necessarily in the internal representation. A climb change is not irrelevant to the whole task. No requirement of linearity follows from the [capability relationship identities](../../../spec/lean/CapabilityRelationships.lean).

## What is independently calibrated

- [Stock calibration](calibration.json): for the four address families, relative error versus native attention writes over 13–24 was .388–.417%; per-head action-gap error .714–1.530%. All 128 summed gap signs matched. On the three nontrivial exchanges, full CPU replay matched **381/384** native signs for individual gap changes, **189/192** for changes of paired motion and **95/96** for changes of B. Those are reconstruction checks, not the earlier sender-only forecast. The three paired misses were all in the capital/union arm. Relative errors for paired changes ranged from .28% to 32.17%; worst on the small capital responses. The south/pro arm has seven positive native cue motions, six reconstructed. In [result.json](result.json), `right_motion` and `margin_both` use reconstructed gaps, `native_motion` is signed native, and correctness is external. [Crossing profiles](crossing.json) and the main preference counts use native gaps.
- [Physics calibration](tables.json): native Stock base pre-side residuals differ by .228% pooled. The **differences of FFN turns**, compared in the same 1,536 coordinates without gain at the same prompt position after undoing the archive's per-joule scaling, differ by 33.10% for depth and 35.89% for loss (pooled 34.35%, cosine .9392, 384 case/variable/site vectors). Both native and replay use the normalized post-FFN residual minus the normalized post-attention residual. Errors extend across the panel, not a single mismatched row. The discrepancy relative to a small difference can be much larger than relative to a full state. The precise kernel-level source is unresolved. This is **not** a bound on within-replay contrasts. In units of native Stock response norms, the replay v1 changes are 46.26/43.15%, v2 21.98/19.75%, 201 arm 37.13/53.09%. Do not claim quantitative native parity or treat small score differences as measured native changes.
- [D1](../2026-12-02-faraday-p2-probe/run_p2_remote.py) uses the original native paired turns at prompt and scaffold, not the smooth CPU result. The raw stored rd/rq differences are per joule; multiply by 10 × mass for vector norms. Report the mixed norm over 16–24 relative to the matching Stock norm. D1 was independently localized to O16 in [the repair archive](../../../studies/04-round-2-overlap/runs/repair-memory-use/d1-reanalysis.json). Missing or unended fields are not treated as slopes.
- [External comparison](compare.py) reads only prior outcomes. For the 1,792-token physics comparison, [Stage 4 Stock](../2026-12-02-stage4-crossdomain-primitive-organization/stage4b_zone_isolation_results.json), Test 2 outputs and Test 5 201 use the same IDs. Two Test 2 LaTeX tails were read directly: v1 C03 146/160/NO (miss), v2 C01 89/60/YES (hit). Signatures matching a wrong arithmetic expression are not confirmed internal operations. D1's 1,280-token data are a separate comparison. Queue comparisons require a valid permutation of the four names. A missing order, unfinished response, wrong order and failure to use a correct order are different. No grade or completion supplies a signal for training or selection.

## Forecast and specificity

For each sender head h and receiver head r, the archived [pressure](../../../studies/04-round-2-overlap/runs/next-address-relay/pressure.py) has the form

    (p_h0−p_h1) (unrotate(k₀−k₁))ᵀ diag(gq) Q_r diag(gi) diag(go) O_h (v₀−v₁).

Sum over r and the exchanged sender heads, reverse the sign for changed minus original. This is an earlier **signed forecast**, not an exact derivative through the intervening network. The separate-context version combines facts and a request without rules with a separate rule menu. [Crossing](crossing.py) uses the full 2⁵ layout, not outcome labels. Its profiles store the cue half-difference oriented by expected feature, the common half-sum in feature coordinates, B indexed by (i,o,v) and the order control indexed by (u,o,v). A profile of a change is not a behavioral result. [Summary](summarize.py) uses agreement in ordering |ΔB| **within** a family and treatment, with 28 unordered pairs of eight contexts. The relative write and mixture controls are RMS of the four native individual norm ratios. The point-pressure control is RMS of the same four summed forecasts before signed differencing. Ties would count half. No cell was dropped.

## Reproduction and files

The local host holds private packs and archived inputs. Stages used isolated Python (`-I -B`, CPU PyTorch, four OpenMP/MKL threads, one OpenBLAS thread), low priority and the round-two verifier before runs. The full slice capture took 441.72 s, peak RSS 14,721,360 KiB; the receiver pass took 43.83 s, peak 7,114,928 KiB. RSS includes mapped pages; it does not establish the anonymous memory peak. The outputs are exclusive-create records; they are not a command to overwrite these files. [Admission and local Recorder](record.py) check the prior native study, bind sources by SHA-256, and record local status, not proof of dashboard delivery.

|Stage|Source and evidence|Bindings and local events|
|---|---|---|
|Curate|[inputs.py](inputs.py) → [fixed panel](inputs.json)|[sources](inputs-bindings.json) · events|
|Weights|[weights.py](weights.py) → vectors|[sources](weights-bindings.json) · events|
|Replay|[capture.py](capture.py) → frame, readouts, [inventory](inventory.json), [calibration](calibration.json)|[sources](read-bindings.json) · events|
|Receivers|[edges.py](edges.py) → component squares and gaps, [summaries](effects.json)|[sources](receivers-bindings.json) · events|
|Geometry|[geometry.py](geometry.py) → measurements|[sources](geometry-bindings.json) · events|
|External join|[compare.py](compare.py) → [cases](result.json)|[sources](compare-bindings.json) · events|
|Factorial follow-up|[crossing.py](crossing.py) → [signed profiles](crossing.json)|[sources](crossing-bindings.json) · events|
|Controls|[summarize.py](summarize.py) → [tables](tables.json)|[sources](tables-bindings.json) · events|

[Three replay tests](test_relay.py) cover causal prefix ownership, masked attention and nonlinear splitting; [two crossing tests](test_cross.py) cover additive preference and the presentation confound. Lean 4.36.0 checked the nine [relay identities](Relay.lean) and six [crossing identities](Cross.lean). The initial rational reduction error is not a proof; final kernel audit after changing the proof to arithmetic reasoning has only the standard axioms. These checks establish arithmetic and implementation properties, not the empirical hypothesis.
