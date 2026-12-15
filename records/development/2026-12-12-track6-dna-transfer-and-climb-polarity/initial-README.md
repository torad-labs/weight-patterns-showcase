# Track VI — stronger downhill preference, a different source of ascent pressure

**Early attention alone reproduced two real index gains and two downhill
sign repairs in CPU continuations. It did not reproduce every gain.** On
controlled sign decisions it separated downhill from friction, but the
push toward addition on ascent came mainly from **early and middle
feed-forward changes**. Not one of those controlled ascent decisions
flipped. This does not establish which weights caused a particular wrong
answer on a native history.

[Archive audit](sources.md) · [all controlled comparisons](controlled.md)
· [methods, receipts and limitations](methods.md) · [result tables](result.json)

**Scope at the resource stop.** All 26 original questions, two revisions,
198 controlled events, 78 weight or path settings per revision, and four
complete CPU continuation arms were measured. The natural-history event
panel is frozen but its weight replay was stopped without results. The
whole-continuation arm with early attention removed was interrupted;
middle-only and late-only feed-forward continuations did not run. The
original CPU and native histories are distinct. No holdout, training,
GPU, model rewrite, rental or upload.

## 1. The reported losses are not three uphill sign errors

The original task asks whether available energy after friction covers the
separate cost of climbing. It does **not** require computing an energy
remainder. The recorded `climb_add` flag tests a coincidence of two final
numbers, not whether a particular plus sign was emitted.

| Original native record | Stock | Pass 2 | Pass 4 |
|---|---:|---:|---:|
| Exact physics fields /16 | 8 | 8 | 9 |
| Subtraction signature | 2 | 1 | 0 |
| Climb-addition signature | 1 | 2 | 4 |
| Stock successes lost with climb signature | — | **0/3** | **2/3** |
| Exact index fields /10 | **4** | 7 | 6 |

The actual [source rows](archive.json) disagree with the reported Stock
figures of seven subtraction errors, zero climb additions and two index
successes. Pass 2's flags are A07 and B03, both already wrong at Stock.
Pass 4's flags are A02, A07, B02 and C02. Only A02 and B02 are newly
lost. The corresponding **new CPU** Pass 4 continuations explicitly compute
119 + 80 = 199 and 100 + 90 = 190. Both match native termination, fields,
length and tail; earlier tokens were not retained in the native archive.

Two further failures expose a different mechanism:

- **A01** reports 43 rather than 61 J at both passes. In both CPU replays
  the initial kinetic energy is 18 rather than 36 J. The signs in
  18 + 40 − 15 are correct. The early-attention-only arm makes the same
  initial arithmetic error. No uphill plus is necessary.
- **B01** on CPU Pass 2 first reaches the correct 61 J, then uses 2 + 3
  as a height and adds 40 to 61. The final comparison is 101 against 100,
  not 61 against 60. Both quantities moved together and the verdict
  survived. Its fields, ending and length match the native loss. C01's
  native 49 J did **not** reproduce on CPU Pass 2 (9 J); no explanation
  is assigned to that missing trajectory.

## 2. Two effects point toward plus, but their sources differ

Each comparison uses the same prefix for the original and revised
weights. Numbers are mean changes in raw plus-minus preference on 16
symbolic calculations. A negative value favors subtraction. For a regional
row, toggle the named weight group in each of the 32 matched settings of
the other groups; do not add rows as independent contributions.

| Source | Downhill, P2 / P4 | Friction, P2 / P4 | Ascent, P2 / P4 |
|---|---:|---:|---:|
| Full revision | +.513 / +1.078 | −.637 / −.624 | +.735 / +1.301 |
| Early attention outputs, through 19 | +.439 / +.832 | −.600 / −.845 | −.136 / −.006 |
| Early feed-forward outputs | +.129 / +.259 | +.064 / +.134 | +.437 / +.579 |
| Middle feed-forward outputs, 20–26 | +.496 / +.722 | +.351 / +.421 | +.601 / +.842 |

**The early attention effect is not a uniform preference for adding
gravity.** The symbolic downhill–friction contrast widens in all 16 cases
at both passes. At Pass 2, the incoming residual alone carries +.426 of
the early-only downhill change, versus −.001 from the two memories alone.
Holding the middle feed-forward writes to Stock leaves +.016. The same
residual crossing on ascent moves the preference the **other** way (−.208).
O24 also opposes the ascent shift on the fully revised background.

For both symbolic and numerical ascent, all 78 conditions at each pass
still chose minus. The numeric descent comparison was unsupported because
the unrestricted winner was not an operator. These are controls on an
elicited calculation, not proof that the same shifts produced the two
actual additions above. [All levels, controls and interactions](controlled.md)

## 3. The index gains involve changing how the answer is obtained

The native gain is **three cases, not five**. The **separate CPU** comparison
really did gain five. The sets must not be pooled.

| History and weights | Exact /10 | New relative to its Stock | Lost |
|---|---:|---|---|
| Native Stock | 4 | — | — |
| Native Pass 2 | 7 | 01, 03, 05 | none |
| Native Pass 4 | 6 | 01, 03, 07 | 10 |
| CPU Stock | 2 | — | — |
| CPU early attention only, Pass 2 | 5 | 01, 03, 09 | none |
| CPU full Pass 2 | 7 | 01, 02, 03, 06, 10 | none |
| CPU full Pass 4 | 7 | 01, 02, 03, 07, 09 | none |

**01 and 03 are the strongest comparison.** The completed native Stock
errors were 2 instead of 7 and 3 instead of 8. CPU Stock reproduced both
and had already computed the correct shifted positions, 7 and 6. It
then located an occurrence of the right symbol without reliably tracking
the tagged occurrence. Both early attention alone and full Pass 2 used
the positional calculation 13 − 7 + 1 = 7 or 13 − 6 + 1 = 8. The
full Pass 2 answer on 03 first repeats the wrong 3 and then explicitly
switches to the index method. These are different ways of **selecting the
next calculation**, not evidence that the final subtraction was learned.

There are direct checks against an easier explanation:

- The first CPU disagreement with Stock under the full edit came at
  formatting steps 25 and 105, whereas early-only first differed at 145
  and 245 on 01 and 03. The two successful routes do not require the same
  first textual fork. Cases 02 and 06 instead took the full edit's first
  fork under early-only, but **did not** become exact.
- On 01 and 03, asking directly for the final position left Stock and both
  revisions choosing the same wrong leading digits 5 and 1. Supplying
  the formula produced the intended leading digit in 10/10 for **all**
  three. The post-deletion comparison moved away from the intended digit
  on all ten cases. There is no direct evidence of a repaired digit rule.
- **05** was a native Stock cutoff. CPU Stock actually computed 8, then
  contradicted it and reached the limit. CPU Pass 2 gave 11, not the
  archived 8. Do not credit the same mechanism for this gain.
- Correct index output can conceal two errors: on CPU Pass 4, 01 uses
  14 − 8 + 1 instead of 13 − 7 + 1; 07 uses 15 − 6 + 1 instead of
  14 − 5 + 1. In each case the two unit errors cancel. Even the early-only
  07 continuation computed the right 10 and ultimately reported 5.

The early-only physics arm got 10/16 exact, the same count as CPU Stock,
but **four gains and four losses**. Its gains included A06 and A08, where
it replaced the original downhill subtractions with additions. On the
index task it is sufficient to reproduce 01 and 03 under these CPU
conditions. Necessity, input-to-middle mediation of those specific
index gains, and the cause of the remaining gains are **unresolved**.
No slice is recommended for deployment or optimization.

[CPU records](fresh-fields.json) · [early-only outputs](continuation-1.json)
· [first forks](forks.json) · [reviewed natural events](natural-events.json)
· [what remains unmeasured](continuation-plan.md)
