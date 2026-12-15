# Track III — Where the South turn breaks

**Stock, CPU only · December 12, 2026** · Results and all matched pairs · [Methods, controls and sources](methods.md) · [Design before replay](declaration.json) · [Track II](../2026-12-12-track2-equivariant-relay-probe/README.md)

**The strongest route for the west preference was the stored heading value read by block 24, head 5, acting through feed-forward blocks 24 and 25.** In the Stock replay, giving that head alone the North value instead of the South value changed 25 of 32 South first choices to east. Giving it to the other seven heads but not head 5 left all 32 west. Neither manipulation changed a block-24 query, key, attention probability, or action-slot value. Holding FFN24 or FFN25 at its original South write removed every east choice. Holding **all ten later attention writes** at their South values still allowed 24 east choices.

**This changes a heading preference, not necessarily the operation.** The head-5 exchange got both directions right on just **1/16** South pairs. The natural South response had two problems: a large west preference shared by both requests, and an inconsistent reversal of the left/right effect. There is evidence of inversion in the complete factorial even though every original South response was west. The evidence does not support a single missing sign flip or a direct overwrite by later attention.

This is a controlled replay of existing inputs, not a weight edit. The external audit matched 63/64 original CPU first fields, including all South responses and all cases in the matched preference groups. Counterfactuals are first decisions, not generated answers or demonstrated repairs. The head comparison is exploratory and not matched for intervention magnitude.

## 1. Which pairs actually match?

Both headings use the same 32 inputs except for the heading at position 5 (zero based). Within each of the 16 contexts the requested person changes; one request requires the left rule, the other the right. A preference-valid pair means the **original native** summed Q24 scores favor the required rule's action slot on both requests. The printed row order varies. This is not proof of successful retrieval.

North had seven such pairs and six pairs with both responses correct, but **only five in common**, not six of seven. North succeeded on 0111 without both preferences. The jointly valid set is **1000, 1001, 1011, 1100**. All comparisons below use the exact same context IDs on the two headings, never a hand-matched six versus six.

| Contexts included | Pairs | Both answers correct, original North / South | Full A24 action norm South/North | Cosine | Cosine of action-slot exchange effect |
|---|---:|---:|---:|---:|---:|
| All | 16 | 6 / 0 | .728 | .743 | .936 |
| Both Q24 preferences valid in North | 7 | 5 / 0 | .705 | .726 | .936 |
| Both Q24 preferences valid in South | 6 | 4 / 0 | .682 | .738 | .933 |
| Valid in both headings | 4 | 4 / 0 | .663 | .730 | .933 |
| Both North answers actually right | 6 | 6 / 0 | .686 | .724 | .935 |

**O24 writes a related but weaker contrast.** A24 is the actual projected, normalized attention write, not the query gap. Stack the 1,536-dimensional right-minus-left vectors by context. Every one of the 16 individual full-write cosines was positive (.671–.898). On the four jointly valid pairs, the two action slots alone, projected before output normalization, gave cosine .949 and norm ratio .611. Exchanging those two value contributions at fixed probabilities and comparing the normalized write effects gave cosine .933 and ratio .576. But exchanging the action payloads alone at 24 produced **zero east choices** in South. The payload matters neither as a guaranteed switch nor as the only information in A24.

The comparison survives one check against a name shortcut: averaging the action-ordered differences over both property bindings within each presentation and mapping gives full-write cosine .810 across headings. The aggregate cosine of the raw action contrasts falls from .941 at input 24 to .734 at exit 24, .535 at exit 27, .413 at exit 29 and .312 at exit 33. That trajectory describes change, not its cause. [Full coordinates and comparisons](geometry.json) · Native North · Native South

## 2. Heading and requested action take different routes

The external column **center** is the mean east-minus-west score, before the model's monotone final softcap. **Contrast** is that score on a right-rule request minus the score on the matched left-rule request. North needs a positive contrast, South a negative one. Both also need the two levels to cross zero and beat other choices. The first decision is taken over the full output table, never forced between two alternatives.

| South recipient, all 32 inputs | Center | Contrast | East | West | Other |
|---|---:|---:|---:|---:|---:|
| Unchanged replay | −9.48 | −.85 | 0 | 32 | 0 |
| North residual entering 24, original South A24 | −9.96 | −1.63 | 0 | 32 | 0 |
| North late banks at 25–34 only | −6.78 | −.53 | 0 | 32 | 0 |
| Force all 25–34 attention writes to North's | −5.44 | −.87 | 0 | 32 | 0 |
| North two action-slot contributions at 24 only | −9.29 | −.94 | 0 | 32 | 0 |
| Full North A24 write only | +.78 | +.12 | 24 | 6 | 2 |
| North K/V at 24 except the heading position | −9.44 | −.82 | 0 | 32 | 0 |
| North **key** at heading position at 24 | −9.55 | −.82 | 0 | 32 | 0 |
| North **value** there, all heads | +1.59 | +.24 | 27 | 3 | 2 |
| North value there, head 5 only | +1.13 | +.14 | 25 | 3 | 4 |
| North value there, **all but 5** | −9.33 | −.94 | 0 | 32 | 0 |

**The decisive difference is in a value, not the action-key ranking.** At fixed recipient Q and K, replace just the position-5 value contribution to one head's mixture by its counterpart. All other slots, including the left/right words, are unchanged. Only this read is changed; the stored bank is not rewritten. The maximum absolute change in all attention probabilities and in the rule gaps was exactly zero. In the reverse direction, giving North head 5 the South value made **32/32** first choices west. The four non-east/non-west choices in the South head-5 crossing were north.

No other single head produced an east decision on South. Omitting any one of the other seven from the joint crossing left 25–28 east decisions. Head 5 also took the largest dose: mean attention on the heading was .417 North and .467 South. The pooled South mixture change for head 5 was 36.80 versus 12.48 for the next largest, head 2; projected write changes 76.22 versus 28.83. This identifies the route at its **natural** strength, not a unique computational specialization at equal dose. [Slot measurements](slots.json) · [Head complements and doses](heads.json) · [Full first choices](head-choices.json)

## 3. Where the heading becomes a choice

Starting from **only** the North value for head 5 at 24, hold the following writes at their original South values and recompute all other branches. Nothing from the other heading is supplied to an FFN in these tests.

| Original South writes held fixed | Center | East | West | Other |
|---|---:|---:|---:|---:|
| None | +1.13 | 25 | 3 | 4 |
| FFN24 | −8.75 | 0 | 31 | 1 |
| FFN25 | −3.45 | 0 | 27 | 5 |
| Both | −9.05 | 0 | 32 | 0 |
| All attention writes 25–34 | +.68 | 24 | 6 | 2 |

The early FFNs are a **gate for the tested heading change**, not the only layers that matter. In the all-head version, holding the side-branch write at 24 still allowed 27 east choices, holding FFN24 allowed none, and holding all FFNs gave 32 west. Holding individual FFNs 24 through 34 in order yielded **0, 0, 11, 1, 0, 0, 26, 22, 0, 0, 24** east choices. Later processing remains distributed. Late attention can modulate the preference; it is neither necessary for this large shift nor sufficient to reproduce it on its own.

Where an effect **enters** differs from where it **appears in the final residual**. Accounting for all observed additions through their true remaining layer scales and final normalization, the South-minus-North change in center was −12.74: −12.06 from FFN writes, −.56 from attention, −.12 from the side branches and +.001 from the incoming carry. FFN29 and FFN33 made the largest negative center contributions (−3.20, −2.79). FFN33 and FFN32 made the largest negative changes in action contrast (−1.66, −.81). FFN24's direct center contribution was actually **+.15** even though holding it interrupted the large heading effect. The sum is an accounting identity, not evidence that a particular write caused the other writes. The interventions test that separately.

## 4. South is not simply missing a reversal

In the full 16-pair replay, South’s mean margin was −9.05 on left and −9.90 on right. Nine pairs moved in the required direction, but neither level ever favored east. In the **six South preference-valid pairs**, only two moved in the required direction. Among the four jointly valid pairs only **one** did. The other three have both an orientation problem and a common west preference.

| Matched context | North left / right | South left / right | South right minus left |
|---|---:|---:|---:|
| 1000 | −2.73 / +1.58 | −8.04 / −7.84 | +.20 |
| 1001 | −.54 / +9.26 | −8.75 / −11.08 | **−2.33** |
| 1011 | −5.58 / +2.71 | −11.01 / −7.19 | +3.82 |
| 1100 | −.36 / +.50 | −10.53 / −5.40 | +5.13 |

There is a recurring dependency hidden by the uniform answers. In the full design, average right-minus-left over both person-to-property bindings **and** both property-to-action mappings. This removes any additive component that ignores one of binding, mapping or request. In the four fact/rule presentation orders (00, 01, 10, 11), the interaction was **+1.35, +1.41, +5.79, +4.75** North and **−.18, −.48, −1.21, −1.52** South. The sign reverses in all four averages; the South effect is weak and unreliable on individual rows. These are dependent within-template contrasts, not four fresh tests. [Derivation](Assignment.lean) · Factorial results

**Crossing identical writes.** Hold the recipient residual and later memory fixed, supply the two complete A24 writes from a single donor heading in turn, and measure the change from its left write to its right write. Average over both recipient requests. On the jointly valid four, the same North writes gave +1.17 in North but −1.31 in South; South writes gave +.84 and **+1.16** respectively. Only 3/8 individual fixed contexts showed both desired signs for the North donor and 0/8 for the South donor. Over all 16 pairs the corresponding means were +.745/+.028 and +.041/−.008. The small subset is informative about possible inversion, **not** evidence of a general inversion mechanism.

**A deceptive apparent repair at FFN25.** Replacing only that South write with the matched North one gave five South-correct first-choice pairs (0000, 0010, 0111, 1010, 1110). All five already had a negative South contrast. Only one was South preference-valid and **none** was jointly valid. Supplying each table's **same North left-request write to both requests** reproduced the identical five. The fixed right-request write gave only 0000. The five successes did not require importing a different operation for each request. They are consistent with changing the conditions under which an existing difference gets used. They are not a transferable repair or an identified training direction. [Fixed-donor controls](donors.json) · [Individual outcomes](followup.json)

## Limits and interpretation

- Original behavior comes from the existing native first fields. The counterfactuals use a smooth CPU suffix on the frozen Stock histories and banks. Q24 score signs matched 64/64. The one first-choice disagreement, North 11110, had replay margin −.060; the native field was east. The replay therefore has seven North-success pairs, not the original six. The mismatch is outside the preference-valid groups. Treat small counterfactual margins cautiously.
- A first preference, a projected rule contribution, an observed orientation interaction and a fully executed pair are distinct. The heading transplant moves choices mostly **together**. It replaces one wrong bias with another on many rows. It does not prove that the model stored “west” in that position, that head 5 alone computes a compass turn, or that changing a weight there would improve behavior.
- All **297** replay conditions reuse the same 64 histories. The heading-slot, donor and head-complement extensions are explicitly exploratory. No intervention was installed, no response generated, no live checkpoint opened, and no readout was used as a training target. [Source and calibration detail](methods.md)
