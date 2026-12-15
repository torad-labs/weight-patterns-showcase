# The model registers a deeper descent even when it uses the energy backwards

December 2, 2026 · Retrospective, CPU-only · Gemma 4 E2B · Four physical configurations, two wordings, four related weight states · No new generation, fitting, model edits or GPU use.

**The useful distinction is between registering an operand and using it.** At the last prompt position, block 20 responds consistently to a deeper descent. At checkpoint 390, substantially aligned responses preceded *opposite arithmetic on the same physical problems*. Separately, reading the weights exposed a coordinate that barely writes to the residual stream but contributes roughly a quarter of the block’s normalization sum of squares. The first finding is about behavior versus geometry. The second is about how a real transformation works. Neither identifies a repair target.

## The comparison where the sign is known

Same checkpoint (390), same speed (5 m/s), same drops (1 or 2 m), same physical verdict (NO at both depths). I compared the native change caused by the extra metre in each wording, then joined the pre-existing blinded numerical readings.

| Wording | Bottom energy at 1 m | Bottom energy at 2 m | Change actually used for the stated bottom | Full answers |
|---|---:|---:|---:|---|
| Channel | 25 + 20 = **45 J** | 25 + 40 = **65 J** | **+20 J** | Both complete: 32 or 52 J after friction, 60 J required, NO |
| Reordered | 25 − 20 = **5 J** | 25 − 40 = **−15 J** | **−20 J** | Both wrong; at 2 m it returns to 25 J for friction and stops before a verdict |

The two 1536-dimensional turn-response vectors had **cosine 0.714** (1 would be identical direction). Thus appreciable agreement is compatible with a full reversal of the downhill operation. The vectors are **not identical**: the result does not rule out a finer, condition-dependent distinction in their unshared components, another site, or a later computational step. The [unblinding keys](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/unblinding.json#L27) link to the [1 m channel](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/blinded-readings.json#L548), [2 m channel](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/blinded-readings.json#L1145), [1 m reordered](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/blinded-readings.json#L255) and [2 m reordered](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/blinded-readings.json#L1404) readings. I did not score from the answer strings; I verified that each blinded reading referred to the exact archived response.

## What repeated, and what did not

The manipulation changes just one recorded prompt ID within each edge. Increasing depth adds 20 physical joules; increasing speed from 5 to 7 m/s adds 24 physical joules. Correct available energy is 32, 52, 56, or 76 J; 60 J is required. The extra depth changes the correct verdict at 7 m/s but not at 5 m/s.

“Depth” below compares the directions of the 1→2 m responses at the two speeds. “Speed” compares the 5→7 m/s responses at the two depths. Each cell is a native-space cosine, not an accuracy rate. The final two columns are independent historical readings on **eight formulations**, not on eight independent physical systems.

| Weight state | Depth: channel | Depth: reordered | Speed: channel | Speed: reordered | Downhill applied correctly | Complete chains |
|---|---:|---:|---:|---:|---:|---:|
| Stock | .895 | .942 | .578 | .668 | 4/8 | 1/8 |
| 175 | .879 | .936 | .562 | .814 | 2/8 | 2/8 |
| 189 | .915 | .924 | .580 | .638 | 3/8 | 2/8 |
| 390 | .911 | .873 | .608 | .687 | 3/8 | 3/8 |

- **Before the block acted:** the same-depth-change cosines on unit *incoming* residuals were already **.906–.942**. Repeatability was not created solely by FFN20. Across wordings, for the same physical speed, depth-response cosines on the turn were **.615–.722**. Word order and context matter. Over the entire 107-position shared suffix the Stock median cross-wording depth cosines were only **.341** at 5 m/s and **.311** at 7 m/s. The final prompt row is an interpretable boundary, not representative of every moment.
- **Changed weights, same physical pair:** at 175→189, the 5 m/s channel depth-response cosine was **.906**, yet the 1 m answer went from subtracting 20 J to carrying the positive 20 J. At 189 it still *said* that bottom kinetic energy was 25 J before using 45 J for friction; at 390 it stated the correct bottom of 45 J. Going from 175→189 also changed the 5 m/s reordered depth response (cosine **.926**), while both downhill operations stayed wrong there. Alignment did not distinguish progress from non-progress. Conversely, the 7 m/s, 1 m channel operation and the 5 m/s, 2 m reordered operation both regressed from Stock to 175.
- **Direction is not magnitude:** for that 175→189 channel depth edge, the length of the change in response was **44.7%** of the earlier response length. High cosine does not mean no change. For speed, these relative changes were **65.6–93.1%** over the same checkpoint comparison, even though all 32 initial-energy readings were correct. Friction applied to the energy actually received was also right 32/32; that did not make the incoming energy right.
- **A radial regularity:** increasing depth reduced the log ratio of output norm to input norm at all **16 recorded depth edges**. In the exact expansion of the squared norm ratio, both the relative squared size of the branch write and its inner-product term with the input decreased at every one of these edges. The branch-size term accounted for **56.4–98.7%** of that decline. The same negative radial response accompanied positive and negative downhill arithmetic; a negative radial change does not mean subtraction of joules.
- **Why the two cosine columns are not independent evidence for two degrees of competence:** on any four corners the difference between the two *unscaled* depth responses is exactly the difference between the two unscaled speed responses. Both see the same interaction vector. On Stock channel its length was **.00515**, about **47%** of the midpoint depth response but **104%** of the midpoint speed response. The larger depth signal can therefore look more stable simply because the same interaction is smaller relative to it. Closing the four-edge loop is algebra, not a successful experimental prediction.

No fit, threshold, or significance test was made from these cases. Stock→390 on the independent full-chain reading means two repairs of explicitly wrong chains, one completion of an unresolved chain, and regression of the only originally complete chain. No edited checkpoint completed both wordings of any one configuration.

## What the weights brought to the investigation

**The biggest raw write row becomes the smallest after its gain.** Coordinate 1207 has the largest row norm in Stock FFN20’s down projection (9.365). Its post-normalization gain is 0.002960, versus the common gain of 3.171875. Simply reading those two arrays produced a testable idea: a coordinate can matter to the normalization shared by all outputs while scarcely appearing in its own output.

The native measurements bear that out. At all eight Stock endpoints it held **24.23–24.85% of the pre-normalization sum of squares**, but only **about 0.000032% of the squared write**. Direct calculation from the gate/up weights and two down-projection rows checked the inferred ratio to within **0.142% relative**. Across the four Stock depth edges, an exact two-group accounting attributes **82.7–92.8% of the drop in the branch write’s mean square** to the increase in this coordinate’s pre-normalization share. That is *one scalar property of the block*, not 82.7–92.8% of the directional response or a capability repair. It also contributes on speed changes. There was no intervention.

The two findings can also be compared within Stock itself. At 7 m/s the channel answers carried +20/+40 J downhill (despite contradictory bottom-kinetic-energy statements); the reordered answers applied −20/−40 J. The four pre-normalization shares at 1207 were 24.27%, 24.48%, 24.53%, and 24.85%, respectively. A large share was present on both sides of the sign error.

[Five-probe weight reading and derivation](ffn20-weights-read.md) · [Native weight summaries and overlay comparisons](ffn20-weights-read.json) · [Independent reconstruction and all suffix positions](normalization-readback.json).

## What can and cannot be concluded

There is a reusable *sensitivity to this input change* here. Its persistence even under reversed arithmetic makes it worth distinguishing the representation of a change from the rule that consumes it. The panel cannot separate a transformed numeral signal from a physical-operand signal: the depth change always uses the same digit substitution, the speed change always uses another, and each is tied to its place in these prompts. A direct copy of the raw embedding axis is a poor explanation, but a contextualized numeral signal remains viable. A decisive contrast would vary the digit independently of its physical role and compare successful and failed use before their generated histories differ. No such new evaluation was opened.

The muted normalization coordinate is physical evidence of *how* a transformation can be missed by a visible-trace metric, not evidence of *which capability* uses it. A trace moving that way might be healthy, irrelevant, or followed by the wrong sign. Nothing here authorizes promoting a checkpoint, choosing a training objective, or modifying this coordinate.

## Source, selection and reproduction

- [Analysis declaration](declaration.json); [historical panel and freeze](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/declaration.json); [physical cases](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/panel.json); [paired member hashes](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/paired-outcomes.json); [original blinded readings](../../../studies/04-round-2-overlap/runs/frozen-energy-generalization/blinded-readings.json).
- Recovered **only the eight factorial formulations × four states**, not the three anchors: 128 members, 334,195,486 expanded bytes. All 128 path/hash pairs matched the publication archive catalog; the scoped restore verified the pack and selected members in a fresh private destination. This is a retrospective read of an existing declared run. No model generation or sealed evaluation was needed.
- Within an arm, all four weight states had identical consumed prompt IDs. The first predicted answer token followed position **172** in channel, **166** in reordered (zero-based). The comparison uses `phase=prefill`, each callback’s explicit `positions` and byte offset, never its call-level `input_position` as an array index. For every physical edge, the maximum absolute difference in either recorded residual was exactly zero before the differing operand appeared. Cross-wording positions are aligned to the common suffix, not a coincidental absolute index.
- In float64, on the recorded native float32 vectors, `T = out/‖out‖ − in/‖in‖`; radial change is measured separately by `log(‖out‖/‖in‖)`. Within a wording `R = (T_after − T_before)/physical_joules_added`; the change in response across weights is `R_new − R_old`. All dot products in [geometry.json](geometry.json) use the original 1536 coordinates. The archive supplied only this FFN boundary: it does not localize the capability to layer 20.
- The project verifier reported **no drift** before numerical analysis. Python 3.14.8 / NumPy 2.4.6, single-threaded CPU. The Stock digest and both local overlay digests matched the historical declarations; no 390 weights were reconstructed. No native input, historical result, production solver or weight file was changed.

To reproduce, use the existing scoped archive restore tool with the exact `record` paths in `paired-outcomes.json` for keys containing `/novel-`. Use a fresh destination. Then run the following from the repository root with `ARCHIVE` set to that destination, `GGUF_PY` to a trusted llama.cpp gguf-py directory, and `OUT` to a separate empty output directory. Keep the intermediate captured endpoints private; the JSONs contain the derived measurements.

```bash
OPENBLAS_NUM_THREADS=1 python3 -I -B records/development/2026-12-02-frozen-panel-relationships/read_panel.py "$ARCHIVE" "$OUT/geometry.json" "$OUT/endpoints.npz"
```

```bash
OPENBLAS_NUM_THREADS=1 python3 -I -B records/development/2026-12-02-frozen-panel-relationships/read_weights.py "$GGUF_PY" "$ARCHIVE" "$OUT/endpoints.npz" "$OUT/ffn20-weights-read.json"
```

```bash
OPENBLAS_NUM_THREADS=1 python3 -I -B records/development/2026-12-02-frozen-panel-relationships/read_normalizer.py "$GGUF_PY" "$ARCHIVE" "$OUT/ffn20-weights-read.json" "$OUT/geometry.json" "$OUT/normalization-readback.json"
```
