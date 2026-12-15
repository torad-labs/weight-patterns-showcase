# Track IV — Two energy reads push the downhill sign in opposite directions

**Stock, CPU, December 12, 2026** · Results · [Methods and sources](methods.md) · [Original design](declaration.json) · [Slot follow-up](closure-plan.md) · [Head follow-up](exchange-plan.md)

**Physics shares the compass study’s two-stage mechanism, but not a single steering head.** On two failing histories, exchanging the stored values at the ends of the initial-kinetic and descent-potential calculations in **block 21, head 6** changed the next sign from minus to plus. Keeping the intermediate feed-forward writes fixed nearly erased both effects. Keeping all ten later attention writes fixed preserved most of the movement, but only one of the two head-only flips. At **block 24, head 3**, the same exchange pushed the other way and broke an originally correct sign. Combining the two whole-reader exchanges lost both gains and retained the damage.

A different intervention produced a much better score but a less selective effect. One fixed change to the FFN24 write flipped **7/7 wrong downhill signs**, kept **3/3 right downhill signs**, and left **9/9 friction signs** negative. It also moved the friction decisions strongly toward addition. The original separation was large enough to absorb that shift. **This is a result about the next operation on fixed histories, not a repair of 19 answers.** It should not be used as a loss or weight-update prescription.

## 1. A stored quantity boundary, not a literal operation word

[Ten prior development questions](panel.json) contain a symbolic downhill decision. Nine also contain a distinct symbolic friction subtraction. Stock chooses minus for seven descents, plus for three and minus for all nine friction operations. Replay matched **19/19** unrestricted first choices; median absolute difference in the original, softcapped plus-minus margin was .0078, maximum .142. No new answers were generated. All following CPU shifts and margins are before softcapping unless explicitly labeled native.

First exchange the value contributions of the prompt's reiterated “descent” and “dissipation” at fixed query, keys and probabilities. At readers 16 and 20–24, neither that exchange nor substituting the “climb” or initial-speed cue control changed any decision. The maximum absolute change for the descent/dissipation exchange was .302.

The more informative positions came from comparing two speed variants, 045 and 029. Until the downhill operator, only **four digits differ** in the 314 input positions: starting speed, its repetition, and the two digits of initial kinetic energy (96 vs 24 J). Both histories have the same 60 J potential-energy computation. Yet the stored value at position **295**, the same closing symbol immediately after that result, carries much of the observed change. It is a contextual state; there is no evidence that punctuation itself implements arithmetic.

| What 045 receives from 029 | Change in 045's plus-minus margin |
|---|---:|
| Only the four positions with changed IDs, across all six readers | −.129 |
| All values across those readers | +1.840 |
| All except position 295 | −.082 |
| **Only position 295** | **+2.001** |
| Only 295, holding FFN20–26 | +.182 |
| Only 295, holding A25–34 | +1.583 |
| Only 295, holding FFN29–33 | +.395 |

This does **not** flip 045 by itself: the original raw margin was −2.444. On the corresponding friction decision the same potential-end substitution changed the margin by only +.025. In the reverse direction the downhill change was −2.001. The local 20/4, 21/6 and global 24/7 single-head effects on 045 were +.542, +.505 and +.951 respectively; omitting those heads from their individual readers left +.105, −.311 and −.220. The terms need not add after the nonlinear suffix.

**Adverse controls.** On 05/01, a pair with the same speed change but a different explanation, the aligned potential-end transfer gave +2.763, whereas all positions gave +12.048 and changing only different IDs gave +10.993. At 21 alone the same absolute position 295 gave +4.157 while the corresponding line end at 297 gave only +.565. The large same-index result confounds wording and role. On the 042/034 pair, where both executions were wrong, the aligned transfer gave +.046 and all positions +.468. No universal slot or numerical interpretation follows. [All six readers and controls](closure-results.json) · [Local doses](sites.json)

## 2. Exchange the two completed energy reads inside the same history

No other history is needed for this intervention. At a downhill decision, exchange only the value contributions of the earlier kinetic-energy line end and the later potential-energy line end. At friction use the corresponding latest two completed quantities: potential then bottom energy. No question, hidden query, key, attention probability or weight is changed at the substituted read. At one head the change before projection is (p_earlier − p_later)(V_later − V_earlier). Recompute the real projection, normalization, feed-forward and side branches, then the live suffix.

| Change in downhill margin | 045: wrong | 05: wrong | 029: correct |
|---|---:|---:|---:|
| Stock margin | −2.444 | −1.955 | +4.478 |
| 21, all heads | +3.165 | +2.913 | +.650 |
| **21, head 6 only** | **+2.596** | **+2.495** | +.582 |
| 21, other seven | +.442 | +.328 | +.035 |
| 24, all heads | −1.152 | −1.532 | **−5.452** |
| **24, head 3 only** | −1.856 | −2.419 | **−4.704** |
| 24, other seven | +.744 | +.902 | −1.325 |
| Both 21 and 24, all heads | +.934 | +.028 | **−5.160** |

At 21 only head 6 of the eight reproduced both flips alone; every seven-head complement except the one omitting 6 retained them. Its largest absolute friction change was .0105. No other originally wrong sign flipped in that arm. At 24 only head 3 flipped 029 alone. Leaving out either 3 **or 7** prevented the full-reader regression. Head 7's projected write moved farther on 029 (9.14 vs 4.37 for head 3) but caused less margin movement (−3.19 vs −4.70). These are natural magnitudes, not dose-matched trials.

Most of the effect came from the **later position**. Supplying the earlier kinetic-energy value at the potential-energy position at 21/6, with the earlier position untouched, gave +2.752 and +2.691 on 045 and 05. The opposite one-way change gave −.170 and −.195. At 24/3 on 029 they were −5.333 and +.678. Reader 21 uses local bank 13; 24 uses global bank 14. They read the same positions, **not identical value vectors**. An artificial assignment exchange is not a physically valid replacement calculation.

### Where the effect enters versus where it appears

For the two favorable **21/6** exchanges, the net direct terminal contribution of changed FFN20–26 writes was small. Holding those writes at Stock while leaving other functions live nearly removed the changed contribution of FFN29–33.

| Intervention | Total shift 045 / 05 | FFN29–33 contribution to shift 045 / 05 |
|---|---:|---:|
| 21/6 exchange | +2.596 / +2.495 | +1.640 / +1.646 |
| Same, hold FFN20–26 | −.014 / +.028 | −.020 / +.016 |
| Same, hold attention 25–34 | +2.258 / +2.118 | +1.474 / +1.434 |
| Same, hold FFN29–33 | +.535 / +.399 | 0 / 0 |

The mid-window direct terms were **+.173 / +.124**, not zero. The contribution column uses the original final RMS denominator to isolate changed writes. With later attention held, the resulting margins were −.186 and +.163. Retaining most of the movement is not equivalent to retaining both choices. The unheld head-only margin on 045 was just +.152; fine sign counts are more fragile than the measured multi-unit effects.

On the **whole-reader** 21 exchange, holding any one of FFN21, 22, 23 or 24 eliminated both favorable flips. Holding FFN25 left both and holding FFN26 left one. The late attention hold left both. For 24/3 on 029, the direct mid term was −.073 but the FFN29–33 change was −4.014; holding the mid window reduced the latter to −.516. The cascade can amplify an adverse signal too. This supports **distributed conditioning**, not a unique FFN or proven orthogonal subspace.

This pattern is not contingent on the two follow-up readers. Across the six original whole-value transfers to 045, the Euclidean norm of the six terminal shifts retained 19.5% under the mid hold versus 91.5% under the later-attention hold. For 05 these were 11.4% versus 91.1%; for the still-wrong control 042, 8.3% versus 75.8%. It is not sufficient for successful execution. Key-only transfers can also be large: at 21 on 045, +1.295 versus +.189 for values. Primary evidence · [Head-by-head results](routing.json) · [Doses](exchange.json)

## 3. A shared offset can reveal a contrast without repairing its source

Let d and f be the downhill and friction plus-minus margins. A single scalar c puts d+c above zero and f+c below zero iff **d > f**; the interval is −d < c < −f. It does not alter d−f. This [identity](Gate.lean) is the physics form of [r5c](../../../spec/lean/EquivariantRelayAndExecution.lean). It does **not** say an identical hidden change produces an identical scalar shift.

All six failed descents with comparable friction decisions already had d > f. The native post-softcap contrasts were **7.86–9.97**, not near-zero. Even the common intersection was nonempty: (6.754, 11.479) in those native units; (7.564, 19.841) in the raw CPU readout. No scalar was applied. The two roles differ in timing, prior calculations and syntax as well as physical meaning.

Instead, for each of three matched descent pairs, add the **same unscaled difference of the two observed FFN writes** (slower minus faster) to every original endpoint at one site. This changes activations, not model parameters. Separate controls copy the same slower case's actual FFN write instead. Each cell is the count of previously failing **paired** descents that now choose plus while their own friction decision stays minus, out of six.

| Source contrast | Add at FFN24 / 25 / 26 | Replace at FFN24 / 25 / 26 |
|---|---:|---:|
| A: 029 − 045, same phrasing | 3 / 0 / 2 | 5 / 1 / 2 |
| B: 01 − 05, wording also changes | **6 / 0 / 0** | **6 / 0 / 0** |
| C: 034 − 042, both fail | 1 / 0 / 2 | 0 / 0 / 0 |

The B addition and replacement at 24 also changed unpaired 087 to plus, kept all three original plus choices and all nine friction choices. Holding later attention preserved these choices. Holding FFN29–33 still left 9/10 downhill signs correct: **the fixed FFN24 intervention is not interchangeable with the 21/6 exchange.** The B addition at 26 damaged a previously correct descent. A replacement from the two-failure control at 24 damaged two.

The B addition shifted the six failed downhill margins by a mean **+12.91** and their friction margins **+13.85**. The paired contrast changed by −4.07 to +1.92 (median absolute 1.31). With a fixed replacement write the median absolute change was 5.90. The A addition, by contrast, moved descent +4.78 and friction +1.80 on average. Strong first-choice performance here can come from a broad preference for addition and the existing buffer on friction. There is no evidence of preservation on unrelated arithmetic, of correct subsequent calculation, or of a fitted weight change generalizing. Per-case shifts, losses and controls

## 4. D1 is a different, narrower test

The archived D1 projection was not available locally, but paired native prediction records retained both original and edited sign scores on the same histories. Those records suffice to distinguish **exactly equal terminal shifts** from a change in the observed relation. Values here are native post-softcap score units, not CPU replay margins.

| Common history | Operator decisions | Stock d−f | D1 d−f | Change |
|---|---|---:|---:|---:|
| block-changed, symbolic | 151 / 205 | 19.274 | 19.243 | −.031 |
| block-changed, numerical | 166 / 222 | 32.470 | 32.455 | −.015 |
| block-base, symbolic | 151 / 205 | 19.209 | 19.170 | −.038 |
| block-base, numerical | 166 / 222 | 32.278 | 32.265 | −.013 |
| block-m4-changed, numerical | 175 / 223 | 27.154 | 27.151 | −.003 |

The changes were small, unequal and all slightly **narrowed** the observed contrast. None changed an operator. On block-changed the repair came later; the first fork was 269, after both operations. On sled-changed the histories forked at 33, before the downhill operator. D1 therefore does not test a failed-to-correct downhill sign at a shared prefix here. The five comparisons are not five independent repairs, and softcapping can itself affect measured slopes. [D1 measurements](d1.json) · [Prior causal limits](../../../studies/04-round-2-overlap/runs/repair-memory-use/README.md)

**Interpretation.** The recurring signal is that the effect of retrieving a stored quantity depends on *which reader uses it and how later transformations respond*. A closing state that looks identical in print can convey a changed computation. The contrast is not a universal direction: even the same assignment exchange can help one reader and harm another. There is no basis here for promoting a head, a delimiter, a sign score, or a constant activation displacement to an optimization target.

Primary record before the final exchange decomposition · [Assembly](assemble.py) · [Source hashes](assembly-bindings.json) · Local completion
