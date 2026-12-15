# Track VI — Changing the operator or changing which calculation comes next

**The model repaired the same downhill problem in two different ways.** With only the early attention changes, it followed the original calculation right up to the wrong minus sign and chose plus instead. With every other change but **no** early attention change, it still chose minus when given that same prefix. Left to work from the question, it set up a different calculation earlier and got the right answer.

This distinction also explains why the full model can look better on the index questions without fixing a particular digit, and why an edit that separates downhill energy from friction can still get a climb wrong. The two newly lost uphill cases did not even need the same combination of weight changes.

*Researcher-challenger · December 12–13, 2026 CT · Read-only CPU comparison of Stock, selected Pass 2 and final Pass 4 of Harmony 3.* These are dependent examples from a development panel, not a new validation set or a proposed training objective.

[Source audit](sources.md) · [Controlled comparisons](controlled.md) · [Methods and receipts](methods.md) · [Machine-readable results](result.json) · [Scope at the original stop](initial-README.md)

## Which losses were actually uphill errors?

The physics questions ask for energy available after friction, the separate cost of the climb and a verdict. They do **not** require an inline subtraction. The archived `climb_add` flag tests whether reported availability equals true availability plus the true cost. It does not observe an operator.

| Archived native outcomes | Stock | Pass 2 | Pass 4 |
|---|---:|---:|---:|
| Exact physics fields /16 | 8 | 8 | 9 |
| Downhill subtraction signature | 2 | 1 | 0 |
| Climb addition signature | 1 | 2 | 4 |
| Newly lost Stock successes with climb signature | — | **0/3** | **2/3** |
| Exact index fields /10 | **4** | 7 | 6 |

The [case records](archive.json) use the earlier Stage 4B/4C Stock controls; Track I-A did not regenerate Stock. Pass 2’s flags, A07 and B03, were already wrong at Stock. The new Pass 2 losses were A01, B01 and C01. Pass 4’s four flags were A02, A07, B02 and C02. Only **A02 and B02** newly lost a correct answer with this flag. On the new Pass 4 CPU histories they explicitly added **119 + 80 = 199** and **100 + 90 = 190**. Both match the native fields, termination, length and retained tail. Neither native prefix survives in full.

Other failures were different:

- **A01:** both CPU revisions and early attention alone made the initial kinetic energy 18 instead of 36 J. The signs in 18 + 40 − 15 = 43 were correct. At the original multiplication position, both revisions kept Stock’s initial digit on Stock’s history. Stock itself picked the wrong digit on the revised history.
- **B01:** CPU Pass 2 reached 61 J, changed the height reference, then added 40 to **both** quantities. The comparison became 101 against 100, not 61 against 60. The verdict survived. On **C01**, 9 J on CPU did not reproduce the native 49 J. There is no recovered explanation for that native trajectory.

## What reversed on the model’s own histories

I stopped each original CPU continuation immediately **before** the sign, then changed only the specified weights or hidden states. An entry is the raw score for plus minus the score for minus. A positive margin favors addition, **not** correctness. The unrestricted winner was one of the two signs in every cell below. The weights in the columns need not have generated that history.

| Operation and source of preceding work | Stock | Pass 2 | Pass 4 |
|---|---:|---:|---:|
| A06 downhill, Stock | −1.811 | **+7.121** | **+10.248** |
| A08 downhill, Stock | −0.009 | **+6.793** | **+10.060** |
| A02 uphill, Pass 2 | −5.650 | −4.688 | −3.543 |
| A02 uphill, Pass 4 | −4.353 | −1.072 | **+0.923** |
| B02 uphill, Pass 4 | −0.199 | **+2.428** | **+5.158** |

**A02 separates generating a history from responding to it.** Both paths had correctly reached 119 J and introduced the same final-energy calculation. Pass 2 named what remained `E_dissipated`; Pass 4 called it `E_after_dissipation`. Neither changing the full weights alone on the earlier history nor giving the later history to the earlier weights caused the error. Together they did. The notation is one observable difference, not an isolated cause. On B02, Pass 2 computed the requirement separately, with no such operator to score. Give it the Pass 4 history, however, and it also adds.

**Same error, different dependence on the edited weights.** Six on/off choices give 64 combinations per revision. Here “early attention” means output maps 1–19, “early feed-forward” down maps 0–19, “middle” blocks 20–26, and “late” 27–34. Only tensors already changed at that pass can matter.

| Pass 4 weights, Pass 4 uphill history | A02 | B02 |
|---|---:|---:|
| Early attention alone | −2.696 | **+2.242** |
| Early feed-forward alone | −3.212 | **+0.746** |
| Middle feed-forward alone | −3.248 | **+0.069** |
| All three together, nothing else | **+0.801** | **+5.301** |
| Everything except early attention | −2.006 | **+0.831** |
| Everything except early feed-forward | −1.152 | **+2.070** |
| Everything except middle feed-forward | −0.810 | **+4.416** |
| All attention outputs / all feed-forward outputs | −2.770 / −1.877 | **+1.742 / +1.027** |
| Full revision without attention output 24 | **+1.312** | **+5.851** |

* **A02:** exactly 8/64 settings add. They are exactly the eight with all three named groups present, regardless of the other three switches. The largest remaining negative is −0.789 and the smallest positive +0.748.
* **B02:** 50/64 add. Each named group can cross the much smaller initial gap by itself, and none is required in the full setting. Not every superset adds: middle attention and middle feed-forward together give −0.062. Attention output 24 by itself opposes addition in both cases.
* **Downhill:** at Pass 2, all 32 settings with early attention correct both A06 and A08. Without it, 0/32 correct A06 but 12/32 correct A08. At Pass 4 the counts without it are 5/32 and 16/32. Calling early attention necessary everywhere would erase the near tie in A08. A05 was already correct on CPU Stock, unlike in the native archive.

### Two routes to the same correct answer

**A08 is a direct contrast, not a comparison of different prompts.** In free CPU generation the early-only Pass 2 arm matched Stock up to position 143. Its first different choice was the operator itself, turning 160 − 150 into 160 + 150. With all the other changes but no early attention (mask 62), replay at this *same* position still chose minus (−0.834). Yet mask 62 **also solved A08**. It left Stock at position 73 and introduced total energy before the rough section. It then added, subtracted 21 and reported 289 J.

A06 shows why this matters. None of 32 combinations without early attention added at Stock’s supplied position 143. Mask 62 nevertheless diverged at 73, added 128 + 120 and reported the correct 224 J after friction. Even early-only had diverged at 69 here. **A weight group can be required for a particular next operation given Stock's prior work, yet unnecessary for doing the problem correctly.** The complete paths support two distinct ways to succeed: changing the choice at the old decision, or reaching a different decision. They do not isolate which earlier difference selected the second path.

A negative control matters here. The [late-only arm](remote/continuation-32.json) also first changed A08 at 143, **to the same plus**, but its next operand was a presumed zero loss, not 150 J. It added 150 in a later line. Even at an identical prefix, a plus does not specify the operation’s other input.

[Stock](remote/continuation-0.json) · [early only](remote/continuation-1.json) · [complement](remote/continuation-62.json) · [full Pass 2](remote/continuation-63.json)

### Weight source versus what the middle blocks actually wrote

Replace only the residual entering block 20, only the two saved attention memories, or only the observed feed-forward outputs on precisely the same input. All other operations remain live. Values are **absolute** margins, not changes. For the two downhill columns use Pass 2 on Stock histories; for the two uphill columns use Pass 4 on its own histories.

| What the recipient receives | Down A06 | Down A08 | Up A02 | Up B02 |
|---|---:|---:|---:|---:|
| Stock + block-20 residual from early attention alone | +5.651 | +6.289 | −2.708 | +1.973 |
| Stock + both memories from early attention alone | −1.801 | −0.072 | −4.425 | +0.152 |
| Stock + middle writes from early attention alone | +5.723 | +6.316 | −2.752 | +2.337 |
| Early attention alone, middle writes held at Stock | −1.788 | −0.044 | −4.325 | −0.295 |
| Stock + middle writes from full revision | +7.518 | +7.278 | +1.212 | +5.829 |
| Full revision, middle writes held at Stock | −2.290 | −0.678 | −4.684 | −0.908 |
| Full revision, late writes (29–33) held at Stock | +1.581 | +2.853 | −2.534 | +1.720 |

The middle **outputs** transfer the two improvements and both errors in either direction. This is not the same as changing middle **weights**. On A02, with every other weight group already changed, importing the early-attention residual flips −2.006 to +0.710. Importing the memories alone leaves −1.907. The corresponding middle-output transfer gives +0.804; holding those outputs at the no-early-attention value leaves −1.926. B02 is different: even the small memory effect can cross its near tie. A residual-only account is too strong.

Late feed-forward writes contribute +3.482 and +3.571 directly to the two uphill margin changes, yet switching only the late down **weights** leaves both negative (−4.300, −0.319). A downstream block can express a change made upstream. Restoring its outputs reverses A02 but not B02.

### Why the supplied arithmetic gave a different answer

On the [16 supplied symbolic calculations](controlled.md), the average effect of switching early attention on across the other 32 settings at Pass 4 was +0.832 downhill, −0.845 on friction and **−0.006 uphill**. Early and middle feed-forward effects on ascent were +0.579 and +0.842. All 78 settings at both passes still chose minus for every supplied symbolic and numerical ascent.

On the **five actual Pass 4 uphill histories**, early attention instead averaged **+1.725**. For A02 and B02 it was +2.285 and +3.292; early feed-forward +1.602 and +1.925; middle feed-forward +1.402 and +0.467. Each of these three groups increased addition preference in **all 32 matched toggles** on each error. These are overlapping comparisons, not additive shares. A07 and C02 already favored plus under Stock on those prefixes; A06 stayed strongly negative. The two Pass 2 additions defining *available* energy were already favored under Stock too. They are not extra examples of the same reversal.

All 48 natural friction labels (42 distinct prefixes) kept minus under every setting. On Stock histories the full downhill-minus-friction contrast widened on 14/15 pairs at each pass, but one (C04) changed from minus to an equals sign, not a repair. Restricting to binary winners leaves 13/14 wider. On Pass 4’s own histories that contrast widened on only 9/14 binary pairs; the uphill-minus-friction contrast widened on 5/5. A02’s downhill-minus-uphill separation shrank by 2.486 and B02’s by 6.088. **Distinguishing gravity from friction did not mean distinguishing a drop from a climb.** These are the available events, not a complete balanced panel of uphill signs.

[Event locations](natural-events.json) · [CPU work](fresh-fields.json) · all scores and unrestricted choices · [effects by history](remote/natural-comparisons.json)

## The index improvement is not one transferable route

Native Stock got **4/10**, not 2/10. Native Pass 2 retained those four and gained **01, 03, 05**. It changed two completed mistakes and one cutoff. Native Pass 4 gained 01, 03, 07 but lost 10 to a cutoff. On a separate CPU baseline Stock really did get **2/10**. Full Pass 2 gained five there, including two Stock cutoffs (02, 06). The original CPU Pass 4 gained 01, 02, 03, 07, 09. None of those comparisons is pooled.

All six rows below use the **same worker** and the same 26 questions. Gains and losses are against that worker’s Stock. “Exact” requires the requested fields and verdict on a finished answer, **not** a flawless derivation. The four partial settings select existing Pass 2 tensors in memory; no model was written.

| Pass 2 setting | Exact index /10 | Newly exact | Lost | Index cutoffs | Exact physics /16 |
|---|---:|---|---|---|---:|
| [Stock](remote/continuation-0.json) | 2 | — | — | 02, 05, 06 | 10 |
| [Early attention only](remote/continuation-1.json) | 5 | 01, 03, 09 | — | 06 | 10 |
| [All but early attention](remote/continuation-62.json) | 6 | 01, 02, 05, 06, 07 | 08 | 09, 10 | 7 |
| [Middle feed-forward only](remote/continuation-8.json) | 5 | 06, 09, 10 | — | 02 | 7 |
| [Late feed-forward only](remote/continuation-32.json) | 5 | 01, 02, 06, 10 | 04 | 04 | 7 |
| [Full revision](remote/continuation-63.json) | 7 | 01, 02, 03, 06, 10 | — | — | 9 |

**03 is the cleanest early-attention comparison.** Only the early-only and full revisions solved it. All four failing settings reported 3, even though the model could identify the updated position as 6. With early attention removed, it still stated 6, then looked for a matching symbol and reported 3. With early attention alone, it used that same 6 as an input to 13 − 6 + 1 = 8. That is a change in how the model uses an available intermediate, not evidence that the intermediate had been missing. This isolates a weight group in the tested arms, not a unique middle-layer cause.

**01 is not specific to early attention.** The complement used the right 13 − 7 + 1 calculation as well. Late feed-forward alone also got the right field. **05** became exact only with early attention removed (14 − 7 + 1 = 8); this cannot explain the missing native history. **10** failed both with early attention alone and with its complement, yet either middle or late feed-forward alone sufficed. The complement computed the right 7 repeatedly but timed out. On **07**, early attention alone computed 10, then reported 5. Thus calculating an answer, keeping it and finishing the report separate even within this small panel.

On **02** the full revision used 15 − 9 + 1 instead of 14 − 8 + 1. On **06** the complement used 14 − 9 + 1 rather than 13 − 8 + 1. Both ended with the right number for the wrong inputs. The full revision and both isolated feed-forward settings used the right pair on 06. None of these subset comparisons establishes that the same residual transfer produced the gains on the native model.

### The calculation digit did not switch

Across **both revisions and all 78 settings**, not one unrestricted next choice changed relative to Stock on any of the 29 distinct calculation prefixes or 46 distinct report prefixes. Those are 41 and 64 labels respectively, including alternative comparisons and repeated reports. They cover only the reviewed digit positions, not entire answers. On a controlled direct request, cases 01 and 03 still selected the same wrong leading digits. Supplying the formula made even Stock choose the intended leading digit in all ten cases.

There were **two** genuine changes among 19 distinct prefixes about the tag's updated position. Both went **away** from the right position under both full revisions. On 01’s Pass 4 history the first choice went from 7 to 8. On 08’s Pass 2 history it went from 9 to the leading 1 of the reported 10. Holding the middle feed-forward outputs to Stock prevented both switches. Yet the corresponding complete answers both ended with the right index. On 01 the model used 14 − 8 + 1 rather than 13 − 7 + 1. A unit error in each operand canceled. The same cancellation occurred on Pass 4 case 07 (15 − 6 + 1 instead of 14 − 5 + 1).

Cases **01 and 03** are the two completed mistakes that became exact in both the archive and the original CPU Pass 2 comparison. Original CPU Stock found the correct shifted tag positions, 7 and 6, then chose an occurrence of the symbol without tracking which occurrence it was. Early attention alone and full Pass 2 instead used **13 − 7 + 1** and **13 − 6 + 1**. On 03 the full revision initially repeated the wrong 3 before changing methods. On 05, the other archived gain, Stock had timed out. CPU Stock computed 8 before contradicting itself and running out of space; CPU Pass 2 gave 11, not the native 8.

Nor did the first disagreement identify the repair. On 01 and 03 early attention alone kept Stock's choice at the full edit's first formatting change (positions 25 and 105), then first differed later (145 and 245). On 02 and 06 it took the full edit's first branch but missed the final field. These positions refer to the original CPU captures. A different choice of calculation is a better description of the two recovered cases than a new ability to emit an answer digit. No intervention here isolated a single state that selects that calculation.

[Local early-only histories](continuation-1.json) · [fork positions](forks.json) · [full worker comparison](remote/result.json)

## What was checked

The [private replay](remote/methods.md) completed the original comparisons: **300 event labels on 232 distinct prefixes**, 78 settings × two revisions, and **156 whole continuations**. Stock and early-only matched the original CPU sequences on 26/26 questions each; full Pass 2 on 25/26. The exception, index 01, diverged at position 372 but retained the same final fields. All 78 repeated outcomes agreed.

Of 332 distinct setting–prefix pairs shared by free generation and the Stock/Pass 2 replay, **331 agreed**. The only disagreement was at a wording fork on index 07, not a digit or sign. We kept both readings. The untouched first attention output (0a) matched exactly at all 232 endpoints. No training or model writes occurred. Both arrays are verified in private storage and the dedicated worker was released. [Methods, limitations and phase receipts](methods.md) · [All gains, losses and cutoffs](remote/result.json)
