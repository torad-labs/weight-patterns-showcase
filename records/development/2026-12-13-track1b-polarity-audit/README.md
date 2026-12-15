# Track I-B: A02 is not the recorded uphill reversal

**A02 reports 767 J available and 80 J required at both I-B checkpoints.** The correct values are 119 and 80. The earlier I-A Pass 4 addition gives **199**, not 767. The two proposed explanations — weak regularization or no example of uphill subtraction — do not exhaust what happened. There is evidence for an error upstream of the climb. The build records also contradict a zero clean validation cost for the 21 low-ridge winners.

Researcher-challenger · December 13, 2026 CT. Retrospective reading of [I-B](../2026-12-13-track1b-v4-stock-deadzone-eval/summary.json), [I-A](../2026-12-12-track1a-v3-69core-fisher-eval/summary.json) and [Track VI](../2026-12-12-track6-dna-transfer-and-climb-polarity/README.md). [Case tables, individual first-pass rows, counts and 27 source hashes](evidence.json). No model access, new experiment, training, selection, or I-C result. No claim of independently reproducing native generations.

## Where 767 could have come from

The correct calculation is 81 + 60 − 22 = 119. The observed 767 is **729 + 60 − 22**. A complete earlier CPU continuation of this **same question**, with I-A Pass 2 changes except early attention, explicitly evaluated initial kinetic energy as **9 × 81 = 729**. That path then subtracted 60 and 22 and eventually reported 707, **not** 767. The [late-only control](../2026-12-12-track6-dna-transfer-and-climb-polarity/remote/continuation-32.json) also used 9 × 81 but divided again by two. [Complement history](../2026-12-12-track6-dna-transfer-and-climb-polarity/remote/continuation-62.json), key `p2a-02-m2-v9-d3-q22-h4`.

The leading explanation is an extra factor of speed in the initial energy, followed by **correct** drop and loss operations. It predicts that a complete I-B history would contain 729 before the drop and 789 before friction. A correct 81 followed by an error later would refute that chain. The two saved I-B endings retain only the last 200 characters, so neither the operand nor its cause is established. A02 has speed 9; the fitted half contains speeds 4, 6, 8, 10 and 12. That is a support gap, not proof of its effect.

There is a second, fully observed instance of the arithmetic pattern in the [I-B Clean-60 responses](../2026-12-13-track1b-v4-stock-deadzone-eval/clean60_responses.json). Two questions have mass 6, speed 8, drop 2, rise 5 and friction differing by 1 J. Both I-A and I-B explicitly compute **24 × 64 = 1,536** instead of 3 × 64 = 192, then correctly add 120 and apply friction. I-B then also adds the 300 J climb to reported availability.

| Loss | Correct available | I-A P2 | I-B P3 before climb | I-B P3 final |
|---|---:|---:|---:|---:|
| 19 J · `cleanv2-d2-193-m6-v8-q19-r5` | 293 | 1,637 | 1,637 | 1,937 |
| 18 J · `stylew-d2-6m-8v-18q-5r` | 294 | 1,638 | 1,638 | 1,938 |

Both responses contain the pre-climb amount in a comparison and then report the larger number. **The recorded effect of changing friction is exactly right in every column.** The level is wrong by 1,644 J in the last column. A test for true available + true required misses both explicit additions, because the starting amount is already wrong. A relational difference without its starting state also misses the problem. This is an observed example of [the offset ambiguity](../../../spec/lean/CapabilityRelationships.lean#L240), not a novel proof.

## What improved and what changed hands

**Clean-60, unseen half.** I-B P3 moved from 7/30 to 21/30: 16/23 newly exact, 5/7 retained, two lost. The [original classifications](../2026-12-13-track1b-v4-stock-deadzone-eval/clean60_responses.json) are final-field tests. Reading all 16 improvements:

- Eleven Stock answers explicitly subtracted the drop and reported the resulting availability. The revised work added the drop. One of these also corrected the requirement.
- Three Stock answers skipped the gain, discarded a negative descent result, or added back a reference term. Their identifiers and interpretations are under `evaluation_fields → repair_observation` in the case table.
- Two already had the correct availability. Both used height 2 + 5 rather than 5 for the requirement (280 → 200 J). This is a change in the height reference, not an inline uphill sign reversal.

Nine improvements changed the verdict. Seven came from the original correct-trace cohort and nine from the wrong-trace cohort: cohort membership is not the new greedy outcome. The two losses were the 293 → 1,937 example above and `expanded-015-h1` (52 → 34 after 36 became 18 at initial energy). Both also failed under I-A. The [I-A](../2026-12-12-track1a-v3-69core-fisher-eval/clean60_responses.json) and I-B Stock controls agreed on full text for only 20/30 and on success for 28/30: the same 7/30 total hides one exchange. Compare each with its own Stock. No whole Clean-60 greedy P5 data are present.

**Faraday.** The archived comparison is 8/16 Stock → **9/16 P3 → 8/16 P5**, not a flat nine. A04 and A05 recovered while A06, A08 and C03 went from right to wrong. Four of the eight Stock successes survived at P3, five at P5. The climb signature migrated from **A04, A05** to **A06**. P3 A05's ending correctly compares 112 to 80, then reports 192. P5 A06 compares 224 to 160, then reports 384. Neither tail alone identifies the preceding operator. B02 stayed correct and B03 was repaired at both checkpoints. All 16 ground-truth verdicts are YES; verdict accuracy cannot establish that the model can discriminate an insufficient amount here.

- B01 P3 reports −19/60, the downhill-subtraction signature. P5's parsed values are null, but the tail says −19/60 inside math delimiters. The verdict is still wrong. P5 has **three parsed** subtraction signatures (A08, C02, C03) and **four visible amounts** if B01 is included. This does not change exact-answer counts.
- C01 reports 49/60 then 59/60 versus 89/60. It is not a clean 89 + 60 signature either. The tails do not determine the chain.
- Index 01 and 03 are both wrong at P3 and P5. Only 06 is exact at P3; 04 joins at P5. Neither their terminal fields nor the ridge histogram identifies which strategy they attempted.

## The 21 low-ridge updates were not free of clean cost

I used the reported below-0.05 grouping to reproduce the count, not as a new threshold. I-A first sweep · I-B first sweep · [I-B seal](../../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone/result.json).

| I-B pass | Writes /69 | Nonzero pre-step restoring cost /69 | Low ridge | Positive clean CV among low | Positive prose CV among low |
|---|---:|---:|---:|---:|---:|
| 1 | 56 | 61 | 21 | 21 | 9 |
| 2 | 47 | 63 | 6 | 6 | 6 |
| 3 | 33 | 63 | 1 | 1 | 1 |
| 4 | 18 | 63 | 1 | 1 | 0 |
| 5 | 15 | 63 | 2 | 2 | 2 |

The [dead zone](../../../code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py#L91) is zero for an individual inside-radius residual. **Starting a pass at Stock does not mean starting every block at Stock.** Earlier installations change later inputs. All 21 low-ridge winners already had a positive full clean cost before their step. All 21 also had a positive *held-out* clean term at the winning ridge (0.000223–0.026578). The only written P1 row showing both CV terms as zero is **4a at 100**. Displayed zeros are rounded to six decimals. Across the 21, the full clean component went up in 13 and down in eight. Do not compare full before/after costs to held-out costs as if they were the same objective.

| Early attention block | I-A P1 ridge | I-B P1 ridge | I-A → I-B relative update (%) | I-B winning clean CV |
|---|---:|---:|---:|---:|
| 13a | 10 | .001 | .23577 → .24225 | .026578 |
| 15a | 10 | .001 | .17425 → .18977 | .001964 |
| 16a | 10 | .001 | .23270 → .24370 | .000223 |
| 18a | .0001 | .001 | .21501 → .21690 | .000413 |
| 19a | .1 | .001 | .15461 → .13157 | .000247 |

The first below-0.05 I-B choice is 13a. **Before it**, I-B already wrote 16 blocks versus seven in I-A, including 0f at 100. All 16 used ridges ≥1. Of 14 additional P1 writes, 13 were outside the low group. P1 changed 115,159,985 values across 56 blocks; 167,957,827 across 60 is cumulative **P3**, not P1. At the 20 low sites also written in I-A, relative update magnitude rose at 11 and fell at nine. This says nothing by itself about direction.

[Validation](../../../code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py#L1395) combines wrong, clean and prose terms. The [accepted diagnostics](../../../code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py#L1630) and [build rows](../../../code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py#L3506) report the winner, not the runner-up costs or per-case effects. The I-B solver source hash matches its declaration; I-A comparisons use its saved rows, not an assumption that today's source ran I-A. The [ridge bound](../../../spec/lean/EquivariantRelayAndExecution.lean#L849) concerns modal gain, not measured amplification or behavior. The [uphill theorem](../../../spec/lean/EquivariantRelayAndExecution.lean#L885) assumes inequalities on signed effects that these logs do not supply.

A flat cost on individual steps could still change the ranking. The evidence rules out **all-zero clean cost on the low winners**, not a ridge effect. A floor applied every pass changes the available choices on every pass, then changes downstream states. Recovery under I-C would implicate the grid in that trajectory, not isolate P1, early attention or a zero penalty. Persistence would not establish a data limit. The existing 13a boundary is useful for interpretation: a pure floor cannot directly remove any earlier I-B winner. Compare the earlier realized writes before attributing a later difference to that first excluded choice.

## Minimal computation-only contrast, conditional on the question

The fitting half has climb information: all 15 correct donors compute a separate requirement and compare it with available energy. I found no explicit remaining-energy subtraction of that requirement in the correct histories. A potential difference relative to zero is not such a subtraction. Among all 30 fitted rows there is one numerical pair differing only in drop (correct/wrong), one differing only in rise (wrong/wrong, also different wording), and **no correct/correct pair** for either. Thus the missing evidence is a matched role change or an example of inline subtraction, not absence of a climb variable.

Use the existing [response and difference-of-differences](../../../spec/lean/CapabilityRelationships.lean#L236) as a **diagnostic**, not a loss. A base plus two mates is the smallest shared-base comparison for two separately varied inputs. Take an independent fitting-side case, keep mass, speed, loss, wording and the other height fixed; vary drop alone or rise alone by the same physical increment. A metre is the adjacent spacing already present on both fitted axes. The natural fourth control varies both. No Faraday, unseen or reserved row supplies a direction, reference, threshold or selection. This would require new independently curated development controls; none was constructed here.

1. Keep the base state and both responses. At each matched computational event use the existing layer input-to-output **turn and gain** separately. Compare the drop and rise responses with the corresponding responses on a spotless reference, and the change in each response from Stock. Keep the original coordinates, not a scalar norm or token projection. Compare the full receiver response to the one with its middle feed-forward writes held to the base as in Track VI. Matching is by supported computational relationship; if there is no counterpart, leave it unpaired.
2. Distinguish *available* from *required* before the comparison. Extra drop should affect the former, extra rise the latter. Only a common surplus has opposite physical signs. In the joint control both quantities rise together and the surplus is unchanged. **Do not require opposite hidden vectors, unchanged full traces, or an inline subtraction** on a valid two-quantity path. For a genuine inline path, use only a correct inline reference. The [accounting identities](../2026-12-12-track6-dna-transfer-and-climb-polarity/Roles.lean#L3) do not identify a latent joule axis.
3. Treat the initial kinetic computation as a separate anchor: neither height changes it. A wrong anchor can leave both response differences intact. A shared shift in the two height responses can disappear if only their difference is kept. Report those failures, the residual-versus-memory controls and the two routes separately. This cannot by itself prove execution or identify a repair direction.

The hard distinction is **which quantity receives the influence**, not whether the model likes addition. The proposed reading reuses existing identities only. No new mathematical guarantee, objective, pass condition or intervention is claimed.
