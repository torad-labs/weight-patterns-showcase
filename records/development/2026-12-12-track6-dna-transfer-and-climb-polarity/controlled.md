# What the controlled histories test

These are deliberately matched **questions about an operation**. They do not
reconstruct a missing prompt continuation. [Inputs](fixed-ids.json) ·
[events and alternatives](fixed-events.json) · all first choices and margins
· [case and group contrasts](fixed-comparisons.json).

The identical incoming prefix within each comparison ends just before
the candidate sign. In each of 16 histories the same symbolic calculation
first reaches the downhill operation, then the friction operation after the
correct descent, then the remaining-energy operation after the correct
friction step. The numerical version plugs in the relevant numbers. The
last line explicitly requests remaining energy at the summit. It is a
separate task from **reporting available energy before climbing**.

## A shift in preference, not a wrong sign

Means before the final monotone softcap. Positive changes favor plus.
The last column counts questions with positive change for Pass 2 / Pass 4.

| Conditional choice | Stock | Pass 2 | Pass 4 | Δ2 / Δ4 | Positive /16 |
|---|---:|---:|---:|---:|---:|
| Prior historical downhill scaffold | 12.745 | 12.864 | 13.103 | +.118 / +.358 | 14 / 16 |
| Symbolic descent d | 5.594 | 6.107 | 6.672 | +.513 / +1.078 | 12 / 12 |
| Symbolic friction f | −15.964 | −16.601 | −16.588 | −.637 / −.624 | 0 / 0 |
| Symbolic ascent c | −12.926 | −12.191 | −11.625 | +.735 / +1.301 | 14 / 16 |
| Numeric friction | −16.828 | −17.008 | −16.964 | −.181 / −.137 | 4 / 5 |
| Numeric ascent | −13.637 | −13.379 | −12.992 | +.258 / +.645 | 12 / 12 |

Symbolic d−f widened by +1.150 / +1.702 and c−f by +1.372 / +1.925,
both in all 16 cases at each pass. But d−c **narrowed** on 14/16 at
each pass (mean −.222 / −.223). Every one of the 78 conditions per
revision still chose the intended symbolic signs in every question; all
numeric ascent choices were also minus. The numeric descent probe was
*unsupported*: none of the 16 original or revised winners was the scored
plus or minus. A number, unit, line break or other continuation is a real
alternative. Its negative average shift (−.352 / −.382) is not evidence of
a flipped downhill operation. The standalone product control also had no
plus/minus winners at Stock or either full revision.

## Which weights change the sign preference?

Each entry is a mean on-minus-off change over the 32 matched settings of
the other switches, then averaged over the 16 questions. They need not sum
to the observed total. O and F denote only the two **output** matrices.
E = 0–19, M = 20–26, L = 27–34.

| Probe | Pass | E-O | E-F | M-O | M-F | L-O | L-F |
|---|---:|---:|---:|---:|---:|---:|---:|
| Symbolic d | 2 | +.439 | +.129 | −.278 | +.496 | −.134 | −.140 |
| Symbolic f | 2 | −.600 | +.064 | −.176 | +.351 | −.031 | −.254 |
| Symbolic c | 2 | −.136 | +.437 | −.156 | +.601 | −.011 | −.001 |
| Numeric c | 2 | +.022 | +.170 | −.321 | +.453 | −.067 | −.002 |
| Symbolic d | 4 | +.832 | +.259 | −.417 | +.722 | −.192 | −.129 |
| Symbolic f | 4 | −.845 | +.134 | −.061 | +.421 | −.055 | −.231 |
| Symbolic c | 4 | −.006 | +.579 | −.130 | +.842 | −.016 | +.032 |
| Numeric c | 4 | +.127 | +.258 | −.317 | +.635 | −.104 | +.040 |

On the symbolic calculation, early O pulls d and f **apart** (+1.039 /
+1.677) but barely raises c or pushes it down. Middle F pushes **all three**
toward plus. Early F especially raises c. The O24 projection on the full
background opposes the c change (symbolic −.189 / −.196, numeric −.259 /
−.264). The two true Pass 4 flagged losses A02 and B02 also exhibit positive
controlled c shifts (+1.637 / +1.113 symbolic and +.642 / +.739 numeric).
Their terminal controlled decisions did not flip.

When only early O changes on Stock, swapping X20 alone moves symbolic d
+.426 / +.792 versus both banks −.001 / +.018. Transplanting its middle
FFN outputs gives +.411 / +.799; holding them at Stock leaves +.016 /
+.016. For symbolic c, X alone gives −.208 / −.087; both banks +.030 /
+.027. Holding the whole revised model's middle FFN outputs to Stock
moves c back past Stock to −.123 / −.132 relative to it. Holding only
FFN29–33 leaves +.535 / +.809. This supports a **different source of
ascent pressure** in that particular history, not an identified cause of
the archived answer errors.

## Does the index gain occur at a single digit?

The following are unrestricted winners matching the target first differing
digit, out of ten. These are *not* whole answers. The alternate is ignoring
the shift caused by the deletion; for the length comparison it is counting
one extra element. At the last comparison the correct formula is already
in the prefix.

| Context | Stock | Pass 2 | Pass 4 | Δ target vs alternate, P2 / P4 |
|---|---:|---:|---:|---:|
| Direct report, no working | 0 | 0 | 0 | +.271 / +.278 |
| Tag after deletion | 1 | 1 | 1 | −1.251 / −1.525 |
| Length after both changes | 0 | 0 | 0 | +.082 / +.076 |
| Given length and shifted tag | 4 | 2 | 2 | +.364 / +.485 |
| Evaluate supplied reverse-index formula | 10 | 10 | 10 | −.514 / −.566 |

On the two completed native Stock mistakes that Pass 2 gained, compare
the correct index against the **actual wrong number** rather than the
one-step foil. Mean preference rose +1.421; mean early O toggle +.053,
middle O +.628, middle F +.515. Yet the direct index choices stayed
**5 on case 01 and 1 on case 03**, neither the target nor the archived
mistake. On all three native gains the controlled post-deletion preference
actually went down (−1.726, −1.038, −1.864). Better direct digit selection
or a repaired final arithmetic operation cannot be inferred from the
native success counts.
