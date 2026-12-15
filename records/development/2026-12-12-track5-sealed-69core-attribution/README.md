# Track V — the early change travels through the residual at block 20

**The selected checkpoint changed four previously wrong downhill signs, and
the early attention-output changes alone reproduced all four.** What mattered
at the entrance to block 20 was the state of the current decision, not an
updated copy of the stored history. In four matched comparisons, supplying
just that state reproduced the gains; supplying both revised memories without
it changed no physics decision. The middle feed-forward outputs carried the
effect onward. Their **weights alone** did not produce it.

This was not a selective repair across tasks. Pass 2 lost two previously
complete North pairs relative to archived Stock and gave no complete South
pair. Both the favorable and adverse physics readers remained active.
These are conditional **first decisions on fixed historical prefixes**,
not new answers, transfer accuracy or a reason to choose another checkpoint.

[Full result](result.json) · [methods and SHA-256s](methods.md) ·
[weight measurements](weights-read.md) · [all prompts and roles](panel.json) ·
[all observed and counterfactual scores](external.json) ·
all interaction and paired tables.

## What changed on disk and on the histories

I verified [all three file hashes and every tensor](inventory.json). Of
601 tensors, the same **44** differ from Stock at both passes (23 attention
outputs and 21 feed-forward down projections). All 532 out-of-scope tensors
and 25 eligible matrices are unchanged. The [training record](../../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher/result.json)
counted 42, 36, 22 and 13 writes by pass, not cumulative support. It selected
Pass 2 and stopped after Pass 4 for lack of further improvement, **not**
trace resolution (0/66 inside in each pass). The recorded distance went
3.75048 → 3.56624 at selection → 3.58096 at the last pass. The final pass
is a related comparison, not a replication or the earlier transient Test 6.

In the table, d and f are the pre-softcap plus-minus margins, so downhill
requires a positive d and friction a negative f. These signs agree with
the unrestricted first choices on these histories. The two decisions for
each row are on their own original prefixes. The last two columns measure
the change from Stock at Pass 2.

Case | Stock d | Pass 2 d | Pass 4 d | Stock f | Pass 2 f | Pass 4 f | Δd | Δf
---|---:|---:|---:|---:|---:|---:|---:|---:
045 | −2.444 | +5.077 | +8.380 | −20.384 | −20.811 | −20.799 | +7.522 | −.426
029 | +4.478 | +7.613 | +10.093 | −20.507 | −21.365 | −21.312 | +3.135 | −.858
05 | −1.955 | +5.186 | +8.793 | −19.841 | −20.355 | −20.350 | +7.141 | −.514
01 | +11.983 | +13.688 | +14.205 | −24.856 | −25.298 | −25.222 | +1.705 | −.442
042 | −7.564 | −4.732 | −1.377 | −23.219 | −23.308 | −23.074 | +2.832 | −.089
034 | −5.082 | −3.867 | −.099 | −23.070 | −23.166 | −22.926 | +1.215 | −.097
020 | −5.251 | −.464 | +4.311 | −22.678 | −22.843 | −22.671 | +4.787 | −.164
087 | −2.553 | +3.194 | +7.310 | — | — | — | +5.747 | —
06 | +8.652 | +11.825 | +12.844 | −23.987 | −24.988 | −24.941 | +3.173 | −1.000
095 (fitting ID) | −5.085 | +1.697 | +6.840 | −21.153 | −21.755 | −21.609 | +6.783 | −.601

Downhill: **3/10 → 7/10 → 8/10**; friction **9/9 throughout**. Excluding
the one exact fitting ID, downhill is 3/9 → 6/9 → 7/9. Case 087 has no
matching symbolic friction event. On the six paired failures the Pass 2
mean changes are **+5.047 d, −.315 f**, or +4.699 and −.258 excluding 095.
Both roles move favorably in **all nine pairs** including the initially
correct ones, also after applying the native softcap. This is role selectivity,
not selective detection of wrong cases. Pass 4 added 020 while three friction
margins moved slightly toward plus. Its 034 sign is particularly close to zero.

A distinction worth keeping: the [previous FFN24 displacement](../2026-12-12-track4-physics-conditioning-gate/README.md)
moved these six d/f margins by +12.91/+13.85. The weight edit did **not** act
like that shared offset. However, at a fixed Stock final RMS denominator,
Pass 2's friction change is **positive in 9/9** (mean +.571). The actual
denominator makes the mean −.466 across nine. On six failures, holding the
denominator fixed gives +5.079/+.639 versus the observed +5.047/−.315.
The large downhill change is already present before this rescaling; the
small favorable friction change is not. Scaling does not itself flip a sign.

## Which changes initiate the effect?

All 64 combinations of six groups use the real revised BF16 values, never
rescaled. Here “alone” inserts a group into Stock. “On edited background”
is full minus the model with that group restored to Stock. The mean shifts
use the same six paired failures throughout. O = attention output, F =
feed-forward down. Counts are over ten downhill histories.

Group | Δd alone | Δf alone | Δd on edited background | Downhill alone
---|---:|---:|---:|---:
Early O, 0–19 | +4.242 | −.007 | +5.598 | 7
Early F | −1.065 | −.138 | −.153 | 3
Middle O, 20–26 | +.197 | −.073 | +.280 | 3
Middle F | +.119 | −.099 | +1.225 | 3
Late O, 27–34 | −.155 | −.096 | −.221 | 3
Late F | +.011 | +.092 | +.161 | 3
All early | +3.610 | −.101 | +4.849 | 6
All middle | +.323 | −.165 | +1.520 | 3
All late | −.162 | −.010 | −.047 | 3
All O | +4.285 | −.173 | +5.621 | 7
All F | −.574 | −.158 | +.762 | 3
Full Pass 2 | +5.047 | −.315 | +5.047 | 7

- With early O absent, **32/32** combinations gave exactly Stock's choices.
  With it present, all 32 gained 045, 05 and 087; 28 also gained fitting
  case 095. Switching early O on raised d in **320/320** matched comparisons
  (+.635 to +8.614) and raised d−f in **288/288**. Switching late O on
  lowered d in **320/320** (−.409 to −.039). These counts reuse the same
  ten histories; they are not independent trials.
- O and F together add an interaction of **+1.336** beyond their standalone
  Δd values. Early × middle contributes **+1.161**; early × late +.078,
  middle × late +.036 and three-way +.00014 on average. The last mean
  masks opposite case effects. Interactions amplify the edit; they are not
  required for those four sign flips in this design.
- Across the full 1,536-dimensional endpoints of all 19 histories, the
  discrepancy from summing standalone window changes is 32.3% of the
  norm of the full change (29.2% for O and F). These are ratios of norms,
  not percentages of behavior explained.

## How the early change arrives: a follow-up crossing

This was [asked after the first results](boundary-plan.md). Switch early
attention outputs while holding early F and the entire later network at each
of four backgrounds. At the entrance to 20, independently source the carried
residual X and each of the two stored K/V banks from the two trajectories.
The table shows **mean change in d / correct downhill count** relative to
the corresponding early-O-off control, always 3/10. The last two rows
exchange **observed middle FFN writes** between the coherent on/off paths,
not between different questions. [All crossings](boundary-effects.json)

Source taken from the early-O-on path | Other maps Stock | Revised early F | Revised 20–34 | Both revised
---|---:|---:|---:|---:
X alone | +4.355 / 7 | +4.697 / 6 | +5.065 / 7 | +5.580 / 7
Local bank 13 alone | −.404 / 3 | −.302 / 3 | −.369 / 3 | −.287 / 3
Global bank 14 alone | +.173 / 3 | +.174 / 3 | +.193 / 3 | +.198 / 3
Both banks alone | −.251 / 3 | −.152 / 3 | −.196 / 3 | −.113 / 3
X and both banks | +4.242 / 7 | +4.675 / 6 | +5.002 / 7 | +5.598 / 7
Only middle FFN writes in off path | +4.315 / 7 | +4.731 / 6 | +5.078 / 7 | +5.663 / 7
Everything on except middle FFN writes | −.106 / 3 | −.085 / 3 | −.090 / 3 | −.074 / 3

**X alone and the middle writes alone each reproduced the exact set of
changed signs on every background.** All 40 physics crossings kept friction
correct. This isolates the route by which this particular early change
arrives, **not** the origin of everything encoded in X. Blocks before 20
have already read both memories. Holding their revised contents out after
19 does not erase those earlier reads. The banks still matter: on the
revised-early-F background, X plus global bank alone gains 095 while X
plus both banks misses it at −.022. No universal bank independence follows.

## Where the change is used and expressed

Now cross the unperturbed **full** models, not just early O. Means below
are relative to Stock on the same six failures. Replacing a set of writes
retains all other live operations, including the side path.

Write window | Pass 2 receiving Stock: Δd / correct | Stock receiving Pass 2: Δd / correct
---|---:|---:
FFN20–26 | −.684 / 3 | +5.783 / 8
Attention 25–34 | +4.583 / 7 | +.751 / 3
FFN29–33 | +2.295 / 5 | +2.913 / 6

For Pass 2, the scaled carried X change projects directly to just **+.007**
on d, the middle FFNs to +1.336 and late FFNs to +2.372 (actual final
denominators). Yet restoring the middle writes drives the late FFN change
to **−.332** and loses every gain. Restoring late attention leaves the late
FFN change at +1.948 and retains the gains. These comparisons distinguish
what **sets up** the computation from where its effect becomes visible.
The reverse middle transplant even gains 020 (+.363 final margin), which
the unmodified selected model misses. This is a conditional crossing,
not a new trained repair. All 93 held, exchange and self arms preserved
the nine friction choices.

## The two readers still oppose each other

There are two different tests. Inserting the **trained projection** O21
alone moved d +.386 on the six failures; O24 alone −.966; both −.602.
On the edited background their respective presence contributed +.153,
−.873 and −.726. Restoring O24 to Stock in Pass 2 turns 020 from −.464
to +.331 and leaves 9/9 friction, **but** North goes 20→18 and South
14→13 correct first choices. This is a counterexample to choosing slices
by the physics panel.

The second test swaps **two stored values**, at unchanged probabilities,
on each model's own paths. Within-model shifts:

Model | 21 head 6, 045 / 05 | 24 head 3, 029 | Both whole readers, 045 / 05 / 029
---|---:|---:|---:
Stock | +2.596 / +2.495 | −4.704 | +.934 / +.028 / −5.160
Pass 2 | +1.143 / +1.075 | −2.178 | +.329 / −.480 / −2.440
Pass 4 | +.728 / +.635 | −1.439 | −.005 / −.677 / −1.797

The opposing head effects persist on all six paired failures at each
checkpoint. On Pass 2 the 21 head 6 swap gains 020; the 24 head 3 swap
loses 087 and 095 instead of losing 029 as on Stock. Neither corresponding
seven-head complement flips a Pass 2 sign. Holding middle FFNs leaves 21's
045/05 effects at +.015/+.029; holding late attention leaves +1.102/+1.002.
The trained O21 and O24 tensors are identical between Passes 2 and 4 even
though the swap effects differ. Changes in the delivered signal and later
response both remain possible. No equal-dose uniqueness claim.

## Collateral behavior: positive binding is not invariance

B measures the change of rule preference with **binding × request** at
reader 24. Every one of its 32 signs stayed positive in every tested
weight condition. Pass 2 still changed its magnitude (RMS .1264; Pass 4
.1920), and the presentation-order control moved too (.0822 / .1115).
The historical Stock-to-native B discrepancy was .0219 RMS, the two CPU
replays differed by .00020 RMS. These comparisons are not error bounds.

Family | Pass 2 ΔB RMS | CPU vs native Stock RMS | Both rule preferences right, Stock → P2 → P4 (of 16)
---|---:|---:|---:
Number | .2483 | .033 | 11 → 11 → 11
North | .0354 | .018 | 7 → 7 → 7
South | .0237 | .014 | 6 → 5 → 4
Capital | .0210 | .018 | 1 → 1 → 1

Only one summed gap flipped at Pass 2, South 00000 (+.105 → −.020).
Pass 4 also flipped South 10011. The full response records
retain all eight B and order entries per family, not just these signs.

Model | North correct /32 | North complete /16 | South correct /32 | South complete /16
---|---:|---:|---:|---:
Archived Stock | 21 | 6 | 16 | 0
CPU Stock | 22 | 7 | 16 | 0
Early O alone | 19 | 4 | 16 | 0
Pass 2 | 20 | 4 | 14 | 0
Pass 4 | 19 | 3 | 12 | 0

- North **1010 and 1100** were complete in the archive and CPU Stock,
  retained both correct rule preferences, but were no longer complete at
  Pass 2. At 10100 the west-over-east preference still held, yet the
  unrestricted winner was **south**. At 11001 the east-minus-west margin
  went −.362 → +.493. The additional CPU loss at 11110 is the **known
  native disagreement**, not a third demonstrated loss from archived Stock.
  The single gain at 01100 has only +.012 margin.
- South went from 32 west choices to 29 west and **three north**. Two
  previously correct requests became wrong. Counting only east against
  west would hide all three changes. Relative to CPU Stock, seven total
  compass choices changed at Pass 2 (one gain, five losses, one wrong
  to different wrong); six differ from archived Stock.
- On the four historically joint-valid contexts, North complete pairs went
  4→3→2; South stayed at zero. With **only late F** revised, every Q24
  gap was bit-identical by construction, yet four compass choices changed.
  The early-O boundary test also separates the routes: on Stock, X alone
  changed North 10011, both banks alone changed 11110, and the complete
  change additionally flipped 11001. No analogous bank-only physics flip.

## Limits and checks

The [source and numerical record](methods.md) includes the failed cases,
exact controls and formal identities. CPU Stock matched 19/19
archived physics choices (median absolute capped margin error .00776, max
.14172), all 128 historical summed preference signs and 63/64 compass
choices. It reproduced all 532 previously measured Stock swap choices
and margins exactly. No equivalent native Pass 2/4 comparison is claimed.
Small margins, including 034 at Pass 4, deserve particular caution.

The evidence supports a specific route in these histories: **early attention
changes what the current state asks the middle transformations to do**.
It does not identify a unique head, a general capability direction, a
training objective or a complete-answer repair. The same intervention can
improve the instrument and harm another computation. No checkpoint,
weights, solver, training protocol or evaluation set was changed.
