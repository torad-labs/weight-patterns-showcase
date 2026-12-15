# From recognizing an input to using it correctly

[December 14 science correction](../../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost.

- Harmony v1 met 66/66 state criteria while greedy physics fell 7/30 → 0/30. That state criterion was insufficient. v6 P7 (selected) = **36.62%** closure, **0.0580** right drift, **19/30** Clean, **6/16** P2. P9 (terminal) = **37.82%**, **0.0578**, **16/30**, **8/16**. Drift fell **36.5%** from 0.0910, not to zero. v7 was prepared, not executed.
- X-Ray cosine **+0.0837** leaves 99.3% of energy orthogonal to one [+]−[−] embedding axis after friction removal; the cause is not identified as formatting. F1 was an edit: P2 C 4/4 but A 0/8, B 0/4 and Clean **1/30**.
- KV producers are layers **13 and 14**. Historical bank comparisons sampled the first **16 prefixes**, maximum absolute float difference rounded to eight decimals (1e−8 reporting granularity). Not an all-prefix bit audit, a 0a test, or proof about diverging generations. Post-bank ordering is conditional on identical inputs.
- S4: fitting leak −69.7%/−81.5%, Tier A 7/8, Clean 21/30 [6/15/1], P2 12 raw → 13 adjusted /16 [8/5/1], Symbolic 7/24 [3/4/3].
- S5: −64.1%/−70.0%, Tier A 8/8, Clean **21/30 [5/16/2]** (11 originally right + 10 originally wrong), P2 **12 raw → 13 adjusted /16 [8/5/1]**, Symbolic **5/24 [3/2/3]**. Three of 538 tensors; 10,191,937 of 12,582,912 eligible BF16 entries changed (≈0.20% of 5.1B). The ≈0.16% figure belongs to S2a.
- C1b/C2: 9/13 tensors, including six O projections at 18,19,21,24,25,26. Both Clean 21/30 [7/14/0], P2 respectively 9/16 [7/2/2] and **6/16 [6/0/3]**. C3: six tensors, Clean 21/30 [5/16/2], P2 13/16 [8/5/1]. Removing 18,19,21 while changing order and parent does not isolate a relay.
- B1–B3 use labelled sites and polarities but not a vocabulary vector for the Symbolic tasks. B2 Clean 14/30 [5/9/2] accompanies P2 3 raw → 4/16 [4/0/5]. B3 **15/24 [6/9/0]** Symbolic = **6/12** both correct, with one M_time loss, Clean **11/30 [5/6/2]**, P2 **4/16 [4/0/5]**.
- B4 starts from S5 and uses physics constraints: Clean **18/30 [5/13/2]**, P2 **12/16 [8/4/1]**, Symbolic **11/24 [5/6/1]**, DNA **+2/−2**. Not a no-physics control.
- Proposed only: left SO(256), SO(512), SO(256) per head at 23,24,25. A right input rotation is different. Norm preservation before rounding does not guarantee correct retrieval, commuting RMSNorm gain/epsilon, RoPE or BF16. Record rank per head; below full rank O(d) is unidentified, SO(d) can still have freedom if at least two directions are missing. Reject deficient fits for installation.

**Research report and index · Gemma 4 E2B · December 2–3, 2026 · Compiled December 11**

**A repair can change what the model does with information it has already retrieved.** The clearest example is D1. It corrected two calculations by changing a single projection *after* attention had mixed the stored values. The input to that projection was unchanged on every measured prediction with a shared history. A similarly sized edit at the same site left both mistakes intact. This is evidence about those particular repairs, not a general recipe.

The most important negative came from a different model revision. Exchanging two readers' queries changed internal signals but **none of eight downhill outcomes**. The unmodified CPU models also failed to reproduce two historical repair contrasts. We could change how an operation was executed without establishing what caused those historical repairs.

**Start here:** [The repair evidence](../../studies/04-round-2-overlap/runs/repair-memory-use/README.md) · [Historical review](historical-review.md) · [Original research designs](investigations.md) · [Independent comparisons and a correction](peer-comparisons.md)

## December 12 follow-up: what tells the model which operation is needed?

[From a selected fact to the next rule](../../studies/04-round-2-overlap/runs/next-address-relay/README.md) · [Prospective field switch](../../studies/04-round-2-overlap/runs/next-address-relay/request.md) · [Native exchange](../../studies/04-round-2-overlap/runs/next-address-relay/exchange.md)

A read made without seeing the available operations pointed to the required instruction in separate menus, including Spanish turns from English color assignments (126/128 combinations of 32 requests and four menus). Giving all heads the average allocation preserved total attention per fact but reduced that result to 74/128. This was a choice between two supplied instructions, not a prediction of a correct answer. In simpler tasks, exchanging just one group's read at the final prompt input affected both the later preference and some actual answers. The original timing choice and a bare assignment without the full request were unreliable.

## December 12 follow-up: what gives a transformation its function?

[Same geometry, different use](../../records/development/2026-12-12-receiver-function/README.md) · [Fixed signals at different receiving states](../../studies/04-round-2-overlap/runs/receiver-state-function/README.md) · [Methods and controls](../../records/development/2026-12-12-receiver-function/methods.md)

A rigid rotation preserved every query length and pairwise angle but changed the impact of the same stored value at fixed keys. Co-rotating the corresponding keys restored the effect. The new report connects that result to Carbon's output-overlap findings, the D1/B timing comparison, a one-noun reversal in which edit succeeded, and the loss of input sensitivity under Harmony v1. It separates historical behavior from local counterfactuals and corrects the interpretation of the two disappearing subtraction markers.

## Request-by-request record

All eight research requests are below in the order they arrived on December 2, Chicago time. The original review and research designs were delivered in conversation. They are now separate reports. The six experimental studies retain their own methods, measurements and limits; the panel and its weight reading share a folder but have separate reports.

### 1. What does the archive establish? · 03:39

[Historical evidence review](historical-review.md) · [Three prioritized investigations](investigations.md)

The original question was whether a reusable relationship within computation explains why an existing capability succeeds on some executions and fails on others. The review distinguishes local repairs, transfer, regressions and destructive changes. It covers D1, both A2 constructions, localized path editing, the clean cohort, `cont5`, `subspace-signal/2`, separate attention and feed-forward repairs, checkpoint reversals, both Harmony models, Faraday P2, the Observatory and the Lean counterexamples.

A decisive warning came from Harmony v1: **66/66** diverging blocks passed its recorded trace-resolution test, yet unseen greedy completions fell from **7/30 to 0/30**. Moving measured states closer did not establish correct execution. The designs explain what to compute, what a useful picture would show and what would count against each interpretation. The four-configuration comparison was chosen first. The other two designs were **not run as proposed**.

### 2. Test the four historical configurations · 04:14

[Panel report](../../records/development/2026-12-02-frozen-panel-relationships/README.md) · [Geometry](../../records/development/2026-12-02-frozen-panel-relationships/geometry.json) · [Original operation grades](../../studies/04-round-2-overlap/runs/frozen-energy-generalization/paired-outcomes.json)

Four physical configurations × two wordings × four related checkpoints gave 32 archived captures. At checkpoint 390, adding one metre of descent at 5 m/s changed the model's stated bottom energy by **+20 J** in one wording and **−20 J** in the other. Yet before generation the two responses at feed-forward block 20 had cosine **0.714** in 1,536 dimensions. Much of the similarity was already present at the block input. Sensitivity to an operand, or to the numeral that changed with it, is not proof that the model used it correctly.

### 3. Read the actual weights alongside the traces · 04:21

[Weight report and derivations](../../records/development/2026-12-02-frozen-panel-relationships/ffn20-weights-read.md) · [Weight measurements](../../records/development/2026-12-02-frozen-panel-relationships/ffn20-weights-read.json) · [Independent reconstruction](../../records/development/2026-12-02-frozen-panel-relationships/normalization-readback.json)

The largest raw output row in Stock's block-20 feed-forward matrix had the smallest gain after normalization. At the eight prompt endpoints, coordinate 1207 contributed **24.23–24.85%** of the squared magnitude used to normalize the output, but only **about 0.000032%** of the squared signal added to the residual stream. The report also covers weight spectra, inactive rows, numeral embeddings, the 175/189 weight overlays and numerical precision. The finding suggested a test of influence, not a claim about an arithmetic neuron.

### 4. Separate the normalization term from the visible write · 05:05

[Intervention report](../../studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/README.md) · [Measurements](../../studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/measurements.json) · [Next-block read](../../studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/read-through.json) · [Algebra](../../studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/Split.lean)

In a local CPU replay, removing only 1207's denominator term increased the other 1,535 outputs by **14.88–15.36%**. Muting only its own emitted value left those outputs unchanged. Its small direct signal was easier to detect at the next learned read, where the gain was **85**.

The apparent discrepancy between two results is informative. Redistributing the coordinate's **normalized share** accounted for **83–93%** of the drop in mean squared output with depth. Substituting its reconstructed **raw square** gave **85–130%**; other changes could oppose the effect. The latter displacement projected at most **0.55%** along the observed change in the block's direction. These are different measurements, none a percentage of reasoning explained.

### 5. What regulates a regulator? · 06:09

[Upstream and sensitivity report](../../studies/04-round-2-overlap/runs/stock-regulatory-relationships/README.md) · [Cross-layer weight report](../../studies/04-round-2-overlap/runs/stock-regulatory-relationships/weights-read.md) · [Drivers](../../studies/04-round-2-overlap/runs/stock-regulatory-relationships/drivers.json) · [Gate intervention](../../studies/04-round-2-overlap/runs/stock-regulatory-relationships/gate-read.json) · [Algebra](../../studies/04-round-2-overlap/runs/stock-regulatory-relationships/Relationships.lean)

- **What drove 1207?** Coordinate 221 supplied about half the squared input to the normalizer. Removing its denominator term made 1207's raw magnitude **48% larger** while reducing its share from **24.45% to 17.97%**. Swapping the observed 221 values between depth mates did not reproduce the change. A powerful control point need not carry the varying signal.
- **What explained the 8% interaction?** Ordinary root-mean-square rescaling predicted the attenuation of 1207's direct-write effect within **0.044 percentage points**. No selective gate was needed to explain that measurement.
- **Was any effect selective?** The comparison coordinate, 195, shifted the operating point of per-layer gate 53. Seven query heads became more responsive to a fixed change and one less responsive. Holding the gate's response fixed removed that split, not the entire interaction. The split did not recur at the smaller depth-change scale in smooth replay.
- **Did the arrangement recur?** Smaller output gains tended to pair with stronger effective query reads in **34/34** adjacent block pairs. This is an association in weights, not proof of a hierarchy or a repair mechanism.

### 6. Can one operating point change how two later signals interact? · 06:57

[Distributed-interaction report](../../studies/04-round-2-overlap/runs/stock-distributed-regulation/README.md) · [Protocol](../../studies/04-round-2-overlap/runs/stock-distributed-regulation/protocol.md) · [Measurements by block](../../studies/04-round-2-overlap/runs/stock-distributed-regulation/tables.md) · [Length and direction controls](../../studies/04-round-2-overlap/runs/stock-distributed-regulation/conditional-geometry.json) · [Primary](../../studies/04-round-2-overlap/runs/stock-distributed-regulation/Coordination.lean) and [follow-up algebra](../../studies/04-round-2-overlap/runs/stock-distributed-regulation/Conditional.lean)

At the original operating point, a fixed incoming residual change made block 21's feed-forward transformation **21.1%** more responsive to a fixed attention write. After changing only 195's denominator contribution, that amplification was **15.6%**. It fell on **7/8** native histories. Shortening the incoming vector strengthened the response; turning it weakened the response. The length effect weakened even on the exceptional history.

The large probe did not imply a large change in the interaction of complete branch writes. The measured direction-only contribution at block 21 was **0.042%** of their summed squared lengths. At actual depth-change sizes, smooth amplification was essentially absent and small native effects were sensitive to rounding. That motivated leaving this coordinate and examining natural states.

### 7. Look for selective interaction in naturally occurring states · 08:12

[Shared-memory report](../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/README.md) · [Protocol](../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/protocol.md) · [Architectural transition](../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/weights-read.md) · [All-natural comparison](../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/panel-comparison.md) · [Results by condition](../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/tables.md) · [Query controls](../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/query-regulation.json) · [Algebra](../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/MemoryRead.lean)

The write/read gain pattern changed sharply near the boundary where blocks 15 and 16 begin reading the same keys and values from block 13. Holding old memory fixed while moving to the next real queries made one reader more sensitive to a fixed earlier value change and the other less sensitive on **53.4%** of paired signal weight. The corresponding numbers were **33.2%** for the full natural transition and **3.5%** for adding a new slot at fixed queries. These are weighted comparisons across 2,360 linked positions and sources in eight histories, not task rates.

The redistribution survived holding head lengths and positional rotation fixed. In one head, 212 coordinates supplied half the absolute contribution to the measured change in relative attention odds. The gain arrangement suggested where to look; it did not establish a single controller. The first launch had an invalid declaration and was excluded. Only the fresh, admitted [56-prefix capture](../../studies/04-round-2-overlap/runs/stock-natural-memory-regulation/native-checks.json) supports the report.

### 8. Does changed use of information explain an actual repair? · 10:13

[Repair report](../../studies/04-round-2-overlap/runs/repair-memory-use/README.md) · [Protocol](../../studies/04-round-2-overlap/runs/repair-memory-use/protocol.md) · [Result inventory](../../studies/04-round-2-overlap/runs/repair-memory-use/result.json) · [Historical arithmetic audit](../../studies/04-round-2-overlap/runs/repair-memory-use/historical-audit.md) · [Common histories](../../studies/04-round-2-overlap/runs/repair-memory-use/common-history.md) · [Masked readings](../../studies/04-round-2-overlap/runs/repair-memory-use/behavior/masked-readings.json) · [Unblinded outcomes](../../studies/04-round-2-overlap/runs/repair-memory-use/grades.json)

**Historical evidence.** The [D1 measurements](../../studies/04-round-2-overlap/runs/repair-memory-use/d1-reanalysis.json) showed zero difference in the 2,048-element retrieved vector and a changed projection on **3,228/3,228** shared-history predictions across 16 cases. On the block problem, both models said NO, but D1 corrected the required energy from 120 to **90 J**. On the sled problem, D1 added 40 J instead of subtracting it and carried **80 J** past friction. [Edit B](../../studies/04-round-2-overlap/runs/repair-memory-use/same-site-failure.json) changed the same matrix by nearly the same relative norm and retained both original errors. D1 preserved all seven originally correct chains but fixed none of the three failures among four extra physics questions.

**Separate CPU test.** Six discovery cases included repairs, a contradictory partial repair, an unchanged failure and prior successes. Altering block 15's write changed the next query even on unchanged outcomes. Four other questions were tested with eight conditions each: **32 generations**, graded as **15 distinct masked transcripts**. The questions were outside discovery but inside the historical fitting pool.

On a question both intact CPU models solved identically, Stock memory banks with revised late weights gave **160 − 100** with the revised incoming state, but **160 + 100** with the Stock incoming state. The bank *source* was controlled; after a wording fork, the donor followed each hybrid's own history. No equality of later memory contents is implied. The [history checks](../../studies/04-round-2-overlap/runs/repair-memory-use/behavior/history-checks.json) and unmodified controls prevent attributing the two earlier historical repairs to this crossover.

## Answers to the original research questions

| Question | Answer supported by this investigation |
|---|---|
| What persists across executions? | Some response directions recur even when the operation reverses. No universal signature of successful execution was established. |
| What changes in a repair? | In D1 the first change was the projection of already retrieved information. Its location and the edit's size alone did not predict success. |
| How do local and distributed effects relate? | A local write can affect a later gate or query. A large change in sensitivity need not produce a large change in how complete branch writes combine. |
| What does the candidate observable measure? | A finite response under specified inputs and receiving conditions. It can reflect input registration, a change of route or broad damage rather than the rule being executed. |
| Is there a transferable repair objective? | **Not established.** Neither the attention pattern nor the geometry was made a target. Transfer and composition remain open. |

## Scope of the report audit

The review covered the original human turns, the weight suggestion delivered during a run, the study records, intermediate findings and the concluding replies across five context compactions. It distinguishes reports of completed work from proposals, notifications, peer work and session controls. [Peer comparisons](peer-comparisons.md) preserves the separate findings, communication record and the correction to the two block-33 comparisons.

The December 11 request to check report coverage produced this index and the linked retrospective reports. No new experiment, model change or evaluation was performed for the audit. The links point to local research records; access to the private transcript is not needed to read the findings.
