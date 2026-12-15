# The same prompt change reaches two different receivers. The entering state changes the pattern.

**The predicted separation appears with prompt memory alone, but not on the full path.** At attention 22, 23, 24 and 32 in all seven checkpoints, the available-energy cue responded more to the drop and the required-energy cue more to the rise on **both** backgrounds when only the stored prompt changed. Restoring the changed residual entering layer 20 erased this joint ordering. Restoring only the changed cue memory did not. No full path had that two-background turn ordering at any of its 70 merges.

This is one fitting-side square with related checkpoints, not seven independent replications. Stock already has the pattern. Its presence does **not** distinguish successful repairs and is not a proposed loss.

[Prospective design](../2026-12-13-four-mate-receiver-control/README.md) · [All results](result.json) · [Per-merge observatory file](receiver_star_summary.json) · [Array guide and methods](methods.md) · [Exploratory comparisons](edge_readback.json)

## What the comparison asks

One extra metre adds 50 J to available energy **only** for the drop and to required energy **only** for the rise. The four cells 00, 10, 01, 11 have physical surpluses +16, +66, −34, +16 J. These numbers explain the design; none were supplied as answers. The same numerical substitution was made in one location or the other. Each question was independently followed by a cue for initial kinetic energy (K), available energy (A), required energy (R), or verdict (V). The captured endpoint precedes any generated answer.

We measured changes in all 1,536 coordinates of the direction turned by each merge and, separately, its log gain. The question was not simply whether **G = (A10 − A01) − (R10 − R01)** was nonzero. We compared the lengths of the drop and rise responses at each receiver, once from the low background and once from the high background. Gains use absolute magnitude for ordering; the signed measurements are retained.

X = residual entering 20a, P = prompt memory in both shared banks, S = the cue portion of both banks. A 1 supplies that component from the changed cell. In 010, A and R receive **the same replacement keys and values** while keeping their own base X and S. A and R differ by only their cue's first input and are position matched.

## The frozen test

Counts are merges, not independent samples. “Both” requires **all four inequalities**. The G columns are the medians of turn lengths over the same 30 merges, 20a through 34f. The full-path count additionally includes the 40 earlier merges. The second pair of counts applies the same test to log-gain magnitudes.

| Model | Full turn both /70 | 010 both /30 | 010 low only test /30 | Median ‖G‖ full | Median ‖G‖ 010 | Gain both full /70 · 010 /30 |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 0 | 5 | 23 | .007768 | .003544 | 3 · 2 |
| I-A P2 | 0 | 4 | 22 | .007063 | .003409 | 4 · 1 |
| I-A P4 | 0 | 4 | 21 | .007052 | .003422 | 5 · 1 |
| I-B P3 | 0 | 4 | 21 | .006944 | .003419 | 2 · 1 |
| I-B P5 | 0 | 4 | 21 | .007045 | .003458 | 3 · 1 |
| I-C P5 | 0 | 4 | 20 | .007006 | .003388 | 2 · 1 |
| I-C P7 | 0 | 4 | 22 | .007035 | .003393 | 2 · 1 |

**Why the fourth cell matters:** using only the two changes out of 00 would give the predicted 010 ordering at 20–23 of 30 sites. Testing both backgrounds leaves four or five. A favored drop at all 30 sites on both backgrounds in 010. The limiting comparison was R. Only Stock added 24f to the four common attention sites. The 010 gain hits were 27a for all models and 27f for Stock alone, **not** the same sites as turn. The full-path gain hits were all before the crossing boundary. G itself was nonzero in turn at every full-path site, and its median in the crossed interval was larger on the full path than on 010 for every model.

For example, in I-C P7 at 24a the required cue changes ordering when the full path is restored. Higher and lower here refer to the other height; each comparison varies one height at a time.

| Route / receiver | Drop low | Rise low | Drop high | Rise high |
|---|---:|---:|---:|---:|
| 010 A | .006419 | .004189 | .007426 | .004965 |
| 010 R | .014078 | .017745 | .016737 | .018400 |
| Full A | .007664 | .005935 | .008025 | .006161 |
| Full R | .014729 | .023641 | **.020122** | **.019612** |

[All 490 per-merge rows](receiver_star_summary.json) include the signed gain edges and Stock differences. The example illustrates the criterion, not a site selected for training.

## Which component changes the ordering?

- **010 → 011, adding cue memory:** the exact same sites passed the turn comparison in each checkpoint. This says nothing about equality of the vectors.
- **010 → 110, adding X instead:** none passed, in any checkpoint. **011 → 111** likewise removed the ordering. X alone (100) and X with cue memory (101) never passed. Cue memory alone (001) had one exception: I-B P5 at 31a.
- **Magnitude is not selectivity.** For Stock the median turn ‖G‖ over 20a–34f was .006130 for X alone, .003544 for P alone and .000339 for S alone. For I-C P7 those values were .005386, .003393 and .000269. The corresponding XP interaction lengths were .000746 and .000588. The [factorial arrays](methods.md) retain all three pairwise and the three-way term. Lengths are not additive shares.

## What the middle writes carry

Exchange the seven actual normalized FFN20–26 writes between base and changed paths **without** exchanging weights. Read only the 16 subsequent merges, 27a–34f, here. Holding the changed path to the base writes made ‖G‖ smaller at all 16 in every model. Importing the changed writes into the base brought the G **vector** nearer to the full G than holding did, also at all 16. It did not exactly reproduce G. The analogous comparison for 010 was weaker: import beat hold on 9–10 of 16.

| Full crossing | Median ‖G‖ | Held | Imported | ‖Full − held‖ | ‖Full − imported‖ |
|---|---:|---:|---:|---:|---:|
| Stock | .006860 | .001805 | .006867 | .006847 | .001891 |
| I-A P2 | .006241 | .001742 | .006072 | .006064 | .001793 |
| I-A P4 | .006250 | .001800 | .006022 | .006015 | .001826 |
| I-B P3 | .006141 | .001705 | .005899 | .005900 | .001741 |
| I-B P5 | .006213 | .001745 | .005960 | .005964 | .001774 |
| I-C P5 | .006096 | .001707 | .005872 | .005877 | .001742 |
| I-C P7 | .006124 | .001702 | .005905 | .005911 | .001742 |

Yet the imported full writes **never** produced the predicted A/R ordering. Holding the full path to base writes uncovered it at 32a after release in all seven. The activity can carry a large receiver difference without carrying the desired role ordering. This is a conditional effect of those writes together, not attribution to the FFN weights or a percentage mediated.

## An unexpected pattern: one corner rather than one height

This reading is **exploratory**, not a new pass criterion. At R on X alone, **both** edges touching 01 (raising the rise at low drop, or raising the drop at high rise) were longer than **both** edges touching 10 at every one of the 30 downstream sites in every checkpoint. On the full path it happened at 29 sites for Stock and I-A, 30 for I-B and I-C. An observer looking only at low drop would call it rise sensitivity. Viewed from 11 it is drop sensitivity instead.

A stricter check uses all six pairwise distances: is **each** distance out of 01 greater than **every** distance among 00, 10 and 11? Over 27a–34f the following counts apply at R. The same check on the full path gave zero for K, A and V in every model.

| Model | P only | X only | Full | Full held | Full imported |
|---|---:|---:|---:|---:|---:|
| Stock | 0 | 9 | 7 | 0 | 10 |
| I-A P2 | 0 | 11 | 8 | 0 | 10 |
| I-A P4 | 0 | 11 | 7 | 0 | 11 |
| I-B P3 | 0 | 10 | 8 | 0 | 11 |
| I-B P5 | 0 | 11 | 9 | 0 | 11 |
| I-C P5 | 0 | 10 | 8 | 0 | 11 |
| I-C P7 | 0 | 10 | 9 | 0 | 11 |

At 33f in every model the separated R corner was 01 on the full path, **11** with writes held, then 01 on import. The overlap is not perfect: import missed one of I-A P2's eight original sites. The [readback](edge_readback.json) lists each site and signed separation margin for **every** corner and receiver. [Code](edge_readback.py) uses the two actual diagonals, not the interaction norm.

01 is the sole case where the rise exceeds the drop, also the only negative physical surplus here. This square **cannot distinguish** those properties from each other or from a cue-by-position or numeral-order effect. In particular the strict pattern was absent at the verdict cue. The observation is a change in the geometry of the required-energy request, not proof of a latent decision, a wrong operator, or successful arithmetic.

## Initial-energy anchor

The K cue moved even when changes in its height responses were much smaller. The table gives per-cell median ‖K checkpoint − K Stock‖ for turn over all 70 merges, followed by the range of the four median **edge-vector** changes. All numbers are in turn units, not joules.

| Model | 00 | 10 | 01 | 11 | Median edge changes |
|---|---:|---:|---:|---:|---:|
| I-A P2 | .015103 | .015122 | .015144 | .015161 | .000315–.000412 |
| I-A P4 | .016027 | .015951 | .016036 | .016007 | .000330–.000448 |
| I-B P3 | .019687 | .019705 | .019758 | .019773 | .000470–.000592 |
| I-B P5 | .019786 | .019825 | .019874 | .019878 | .000480–.000604 |
| I-C P5 | .019697 | .019705 | .019765 | .019780 | .000466–.000581 |
| I-C P7 | .019688 | .019728 | .019757 | .019770 | .000467–.000582 |

At the same merge, even the smallest of the four level shifts exceeded the largest edge change at 61/70 sites for each I-A model and 69/70 for each I-B and I-C model. Gain does not follow the same ranking: the base-cell median absolute gain shift was .001103 in A4 versus .000916 in C7. This is not evidence that any one K value is correct or that drift caused a particular arithmetic failure.

## Integrity and scope

- **7 × 136 = 952 paths**, 33,040 retained merge pairs. No missing paths, no norm clamps, no excluded comparisons. All 33 identity checks per model were bit-exact, including the first attention write, turn and gain for identical inputs, common prompt K/V, coherent corners, self-exchanges and donor writes. [Verification](data/verified.json) · [Saved-array audit](data/audit.json) · [30 returned file digests](return.json).
- One RTX 5090, PyTorch 2.9.0+cu128, FP32 matrix products and FP64 contrasts, after [synthetic timing](timing.json). The event log closed FINISHED, ten completed spans. The native verifier reported no drift. This readout changed no solver, weights, protocol, sealed run or viewer source.
- The sequential staging process encountered C5 already being streamed and refused to overwrite it. The original stream completed, and both the transfer receipt and independent worker hash matched the seal. No checkpoint was staged on the shared server. [Dedicated worker](rental.json) destroyed and [confirmed absent](release.json) at 7:54 PM Chicago time, Dec 13 (the external workspace estimate 0.79 h, about [rental cost withheld]; not an invoice). Numerical outputs remain here, not in the model store.
- The existing [observatory endpoint](http://127.0.0.1:8797/api/live) returned the exact seven-model summary under `four_mate_readout`. No separate chart or new service. See [methods](methods.md) for the preflight correction, test record, array schema and limitations.
