# What a changed write predicts about the next read

**Track II · December 12, 2026 · Retrospective, CPU only.** [Design](declaration.json) · [Readout plan](readout-plan.md) · [Native comparisons](result.json) · [Paired tables](tables.json) · [Weights](weights-read.md) · [Methods and provenance](methods.md)

**There is a useful signal about which rule the network will look toward next. It does not tell us whether the network will execute that rule.** The signal is the change in preference when the requested person changes, crossed with a reassignment of the facts. The block-19 calculation predicted the relative size of the change in this dependency at block 24 better than the size of the write alone in three of four tasks. The fourth, arithmetic, is the task on which the intervention changed the most answers.

**Do not use this as a repair loss.** Paired measurements reveal differences hidden by single-input movement. They did not cleanly distinguish a rule error from a quantity or use error. The available data do not establish what mediated the 13/16 Fisher result, or that adding a relational term to Track I-A improves anything. These comparisons use old data, not a trained objective or a held-out test.

## 1. A preference can move correctly without ever being used

Take two people with different properties and two written rules. Change only whom the question asks about. Then reassign the properties and ask both questions again. A fixed preference for one person or one rule cannot follow both reversals. The four questions keep the rule menu and presentation order fixed.

At the last prompt input, let **G** be the sum across heads of the block-24 query scores on the first rule's action key minus the second's. This measures relative addressing, not the answer or the entire retrieved value. Let **u** swap the property binding, **j** swap the request, and **o** reverse the printed order of the rules. The crossed response is

    B = (−1)^o (G₀₀ − G₀₁ − G₁₀ + G₁₁) / 4     (subscripts u,j)

The sign correction puts the two printed orders in one property order. The assignments come from the experimental design, not output grades. B is unchanged by adding a cue-only bias, a binding-only bias or a constant to G. It **can** reflect a shortcut involving both factors. For each family there are eight tables: two fact orders × two rule orders × two action mappings. All 32 rows are used. [Factorial design](../../../studies/04-round-2-overlap/runs/next-address-relay/puzzles.py) · [Exact identities](Cross.lean) · [Full signed tables](crossing.json)

| Stock, native reads | B positive /8 | Request moved G toward the correct row /16 | Both row preferences correct /16 | Both first responses correct /16 |
|---|---:|---:|---:|---:|
| Add/subtract | 8 | 16 | 11 | 11 |
| Turn facing north | 8 | 16 | 7 | 6 |
| Turn facing south | 8 | 16 | 6 | 0 |
| Country → capital → letter operation | 8 | 10 | 1 | 0 |

**South, rows 00000 and 00001:** the gap went from +0.0819 to −0.6117. Both rule preferences were right. The expected directions were east and west. Both first fields were west, as were all 32 in that family. On arithmetic the two counts of 11 hide **three mismatches each way**. Positive paired movement can fail to reverse a biased preference, and reversing it can still fail to change execution. South native gaps · South observations · Number observations

A control replaces binding × request with **fact order × request**. The RMS binding/control magnitudes in native score units were 7.44/1.10, 2.15/1.07, 1.36/0.66 and **0.40/1.30** respectively. The last family shows why even eight positive signs need not imply substantial control over individual choices.

### What block 19 predicts before block 24 reads

The [earlier forecast](../../../studies/04-round-2-overlap/runs/next-address-relay/forecast.py) uses the actual block-19 attention difference on two facts, their value difference, the output and later query maps with their gains, and the two earlier-stored rule keys. It does **not** use the live Q24. The [archived native intervention](../../../studies/04-round-2-overlap/runs/next-address-relay/exchange.md) exchanged the two facts' value contributions in specified block-19 heads at the final input. It did not change weights. The groups were discovered on arithmetic: pro = 0,1,4; anti = 5,6,7; both = their union. These are not universal head labels.

Subtracting the selected heads' signed forecast predicted the sign of native gap change **372/384** times, of change in paired request motion **188/192**, and of change in B **96/96**. **The perfect count is not evidence of context sensitivity:** a constant sign for each intervention also gets 96/96. Pro and both always decreased B, anti always increased it. The same pressure estimated separately from facts and rule menus got 193/384, 111/192 and 60/96. The joined context matters for this forecast.

The harder question is **which of two contexts changes more under the same intervention?** Within one family and one head group compare all 28 orderings of the eight tables by absolute native change in B. The entry is the number ordered correctly, summed across the three arms. No scale fit, ties or cross-domain rankings.

| Family | Crossed forecast at 19 | RMS of the same individual forecasts | RMS relative write change at 19 | Separate-context crossed forecast |
|---|---:|---:|---:|---:|
| Add/subtract | 48/84 | 48 | **59** | 40 |
| North | **79/84** | 75 | 61 | 60 |
| South | **79/84** | 74 | 63 | 58 |
| Capitals | **76/84** | 59 | 35 | 60 |
| Total, dependent comparisons | **282/336** | 256 | 218 | 218 |

The corresponding pre-projection mixture-size control got 216/336. On comparisons differing in just one factor, the joined crossed forecast got 41/48 for fact order, 39/48 for rule order and 41/48 for action mapping. These are repeated contrasts of the same rows, **not** 336 independent tests. North and south share the same template. The crossing was proposed after seeing the route-control result; the ranking check followed the constant-sign finding. [Crossing rationale](crossing-plan.md) · [Specificity check](specificity.md) · [Each arm and net changes](tables.json)

In arithmetic and north, pro took correctly answered pairs from 11→0 and 6→2; anti took them to 13 and 8. Both gave 1 and 3. South and capitals remained at **zero pairs in every arm**, despite well-predicted changes at the next read. The forecast is strongest in some of the very places where execution never improved.

## 2. Which route carried the change?

A separate, controlled calculation used the archived Harmony v1 or v2 attention output matrix **at the sender alone** on the Stock mixture. Every receiver parameter, including Q, stayed Stock. Each question kept its own Stock memory. The altered last-position write passed through the intervening nonlinear network. At the receiver, I crossed the original and changed incoming residuals with the original and changed attention writes. The exact split keeps residual carry separate and counts the attention-induced change in the receiver FFN on the read side. See [equations and both orders](methods.md#the-receiver-crossing).

The entries are **read-mediated / direct FFN** Euclidean norm of the *change in the matched response*, pooled over the indicated pairs. Each cell shows **v1 / v2**, not a ratio of checkpoints. A route ratio above one means a larger read component, not a fraction explained. The first three columns cover all four 32-row address families. [Every edge and factor](tables.json) · [Per-family data](effects.json)

| Sender → receiver | Request | Fact order only | Reassign facts | Depth + | Loss + | Required height + | Active ledger amount | Rival amount | Queue position |
|---|---|---|---|---|---|---|---|---|---|
| 13→15 | .78 / .81 | .62 / .58 | .59 / .59 | .74 / .46 | .75 / .49 | .57 / .49 | .57 / .46 | .52 / .38 | .50 / .37 |
| 14→19 | 1.80 / 1.97 | 1.26 / 1.55 | 2.20 / 2.28 | .57 / .73 | .53 / .75 | .59 / .71 | .79 / 1.03 | .76 / 1.02 | .58 / .71 |
| 15→16 | 1.31 / .88 | 1.01 / .67 | .99 / .81 | .94 / .93 | 1.15 / 1.18 | .87 / 1.04 | .77 / .91 | .86 / .88 | .45 / .58 |
| 16→17 | .92 / .71 | .89 / .71 | .79 / .81 | .62 / .67 | .54 / .75 | .82 / .64 | .58 / .70 | .51 / .85 | .52 / .64 |
| 19→24 | **1.74 / 1.14** | **1.82 / 1.39** | 1.88 / 1.10 | **.40 / .45** | **.55 / .50** | .54 / .60 | .73 / .63 | .61 / .62 | .56 / .44 |

Three results matter:

1. **The ordering reverses when we ask about dependence rather than movement.** Over the same 128 address inputs the two pointwise read/direct ratios at 19→24 are **0.873 and 0.837**. Switching the request gives **1.739 and 1.144**. In v1, subtracting the two endpoints leaves .670 of the root-summed read norm but only .336 of the direct norm; in v2, .601 versus .440. Much of the direct effect is common to both requests. Neither route was absent. The read component was larger on 38/64 and 51/64 pairs, not all of them.
2. **This is not selective for requesting a rule.** Reversing only the fact order gives an even larger ratio in both slices. Changing the requested position in the queue is direct-FFN dominant in all 12 pairs in both. In the original pro/anti/both exchanges the pooled request ratios were .959/.846/.928, yet those interventions really changed some answers. The ratio depends on the intervention as well as the task. At 14→19 binding was stronger than order in both slices, a contrast, not a replacement primary edge.
3. **At 19→24 direct FFN dominates every depth, energy-loss and active-ledger contrast** in both slices. That is not proof it carries numerical arithmetic. The separate historical single-O16 D1 boundary, passed through reader 17 with reconstructed Stock memory, also favored direct FFN on all 16 **base** inputs (pooled ratio .331). Those are levels, not shifted D1 pulses.

At 19→24 the two attribution orders gave 1.7388/1.7390 for v1 requests and 1.1434/1.1440 for v2; the interaction norms were 1.66% and .31% of the direct norm. So the ordering is not an artifact of splitting that interaction equally. For the **signed** B response, the v1 O19 pulse increased it on 8, 4, 3 and 0 of eight tables, respectively; v2 on 4, 4, 7 and 2. Neither is a cross-domain repair direction. These are small same-replay changes with no behavioral arm of their own.

## 3. Does the relationship isolate a quantity error?

**No clean separation.** Here the full output slices use both attention output and FFN down maps throughout the prefix, unlike the one-sender calculation. The 201-matrix arm also changes inner projections. The outcome is an independently recorded terminal triple, not proof of a clean chain.

For physics let d increase depth and Q increase energy loss by the same number of joules. Use all 12 FFN input→output turns and log gains together. If that whole observation isolated available energy, the simultaneous change should be small. Measure K = ‖R_both‖ / √(‖R_d‖² + ‖R_Q‖²). The height control changes **required**, not available energy. No fitted direction or best layer.

| Historical arm | Exact /16 | Gained / lost vs Stock | Median K | Lower K on successes¹ | Smaller base displacement¹ | K decreased on gains or increased on losses |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 8 | — | .997 | .609 | — | — |
| v1 output slice | 7 | 5 / 6 | 1.001 | .730 | .238 | 7/11 |
| v2 output slice | 6 | 1 / 3 | .997 | .667 | .467 | **0/4** |
| v2 201 matrices | 8 | 6 / 6 | 1.005 | .188 | .703 | 5/12 |

¹ Fraction of within-arm success/miss comparisons ordered as shown, half credit for ties. The pointwise comparison is distance from Stock, **not Track I-A's fitted tube**. [All cases, matched nouns and per-site ranks](result.json) · Geometry before the join

In the v2 output slice, K **rose** .965→.973 on its only gain A06 and **fell** on all three losses. The A06/B03 block/cart twins have identical physical quantities. The v2 output slice got A06 right and B03 wrong (−16 rather than 224 J available); the 201 arm did the opposite. Their K values were .973/.975 and .888/.892, respectively. Neither a low score nor its direction identifies the repair. The direct comparison to archived Stock turn differences also exposes a **34.35% relative replay discrepancy**. For this slice that is larger than the measured change; do not read small rank differences as native effects. [Calibration](calibration.json) · [Per-variable comparison](tables.json)

Independent checks:

- **Native D1, separate 1,280-token records.** Base/depth/loss exact counts improved 8/9/6 → 9/10/8 out of 16 each. Yet the same **two** cases (A03, B01) got all three right. Among 15 cases with usable levels the same four got both available-energy slopes right; B02 and B04 still misstated required energy on the depth change. On B03 the base improved 384→224 J and the loss variant 344→184 J while the depth variant stayed at **104 instead of 264 J**. The depth slope went −7→−3, not +1. Native prompt FFN responses changed by median 25.0% (depth) and 35.9% (loss) over blocks 16–24, exactly zero before 16. A change in response is not itself correction. [D1 by case](result.json) · [Original Stock](../2026-12-02-faraday-p2-probe/results/result_stock.json) · [Original D1](../2026-12-02-faraday-p2-probe/results/result_d1.json)
- **Ledger.** In the 201 arm cond03's active amount produced +60,000 error. The active/rival ratio of changes in response was 1.53 in Q and 1.44 in FFN turn/gain, **inside** the completed correct ranges 1.25–2.65 and 1.40–2.78. Its base movement was larger than the other four completed families in both. cond06 was cut off, not a second measured arithmetic miss. There is no independently verified wrong-rule cohort here.
- **Queue.** The 201 arm got both questions right in two pairs; one more gave both correct orders but failed their use. That failure's query contrast (.546) lay between the two complete successes (.539 and .577), as did the FFN contrast (.0149 vs .0146 and .0157). Four pairs gave different valid orders, four the same wrong order and one was cut off. Position and expected yes/no were confounded. [Archived 201 cases](../2026-12-12-joint-deliberation-and-proposal/carbon_test5_round3a_results.json)
- **Fisher is not one of these replays.** The [Test 6 archive](../2026-12-12-joint-deliberation-and-proposal/carbon_test6_fisher_star_69core_results.json) links the Clean + Prose-8 Fisher arm's training and in-memory evaluation by the same core digest. It changed 30 of 69 eligible maps, kept seven and gained six physics cases (one loss), held 30/30 ledger cases and got 8/24 queue questions, but only 2/12 pairs. The archived target-only arm got 7/24 yet 3/12 pairs. The Fisher matrices were not retained with these observations. No attribution to that model or the live Track I-A run follows.

## 4. Mathematical design note: what to keep

For a computation z at a specified event, keep **both levels and the signed change**. Write D(x) = z₁(x) − z₀(x), Rₜ(x;δ) = zₜ(x+δ) − zₜ(x), C = R₁ − R₀. Then

    C = D(x+δ) − D(x)
    ‖C‖² = ‖D(x+δ)‖² + ‖D(x)‖² − 2〈D(x+δ),D(x)〉.

The cross term is missing from two separate distances. It is **not** extra information beyond the two full states. For a scalar oriented gap pair a,b that should favor opposite rows, a−b > 0 is too weak: both preferences are right exactly when **a−b > |a+b|**. The four-corner contrast removes additive biases, but the table (2,1,1,2) has B > 0 in canonical order while preferring the same row every time. [Proofs](Cross.lean)

The informative object here is a linked set of observations from the **same execution family**: the absolute read, the signed request change, how that change reverses under rebinding, what survives presentation changes, and the receiving computation that uses it. Treating four unrelated valid donor endpoints as a valid joint response would discard the very dependency being measured. Comparing such linked observations can diagnose an assignment response hidden inside a common offset. There is no evidence here for forcing every path toward the same vector, zero cancellation error, maximal B, or a fixed attention/FFN balance. The result supports a **read diagnostic at 19→24**, not a new loss, threshold or stopping rule.
