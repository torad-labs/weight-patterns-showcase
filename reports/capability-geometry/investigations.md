# Three archive investigations, in the order originally proposed

[Research index](README.md) · [Evidence behind the priorities](historical-review.md)

**Designs presented December 2, 2026, before the panel was analyzed.** Reconstructed from the research discussion on December 11. This is not a new declaration. Only **1** was taken up as designed. **2** and **3** were proposals, not missing results. The later studies of normalization and shared memory arose from what the first investigation revealed.

## 1. Does a repeated response track the operand or its correct use?

**Status: completed.** [Panel report](../../records/development/2026-12-02-frozen-panel-relationships/README.md) · [Full-dimensional measurements](../../records/development/2026-12-02-frozen-panel-relationships/geometry.json) · [Reading the weights](../../records/development/2026-12-02-frozen-panel-relationships/ffn20-weights-read.md)

**Why first.** The [frozen panel](../../studies/04-round-2-overlap/runs/frozen-energy-generalization/declaration.json) already had [blinded judgments for each operation](../../studies/04-round-2-overlap/runs/frozen-energy-generalization/blinded-readings.json). Increasing the drop from 1 to 2 m always adds 20 J. At 5 m/s the correct available energy goes from 32 to 52 J, both short of 60 J. At 7 m/s it goes from 56 to 76 J, crossing the decision boundary. This separates an operand change from a necessary change of verdict in a way that a single repair cannot. Two wordings and four related weight states give 32 captures but just **four physical configurations**.

**Measurement.** At the last consumed prompt position, let \(u,y\) be the recorded input and output of feed-forward block 20. For each wording and weight state separately, use the change of unit direction \(T=y/\|y\|-u/\|u\|\) and retain the radial term \(\log(\|y\|/\|u\|)\) separately. The two energy-normalized responses are

$$
r_d(v)=\frac{T(v,2)-T(v,1)}{20\,\mathrm{J}},\qquad
r_v(d)=\frac{T(7,d)-T(5,d)}{24\,\mathrm{J}}.
$$

The second denominator is the change in initial kinetic energy. Compare the original 1,536-component vectors, their lengths and pairwise inner products. Within each physical input and wording, all weight states must have consumed the same prompt. Between physical inputs, one operand deliberately differs. Block 20 was the recorded boundary, not a presumed location of arithmetic.

**What to show.** Put the four physical configurations at the corners of a square. Label each with the audited descent, friction and complete chain. Put the measured lengths on the four edges and the full-dimensional angle comparisons alongside. Repeat for each wording and checkpoint. The square indexes inputs; it is not a projection of activation space.

**Competing explanations.** Recurrence restricted to valid use and changing with both repairs and regressions would warrant independent replication. Recurrence on wrong operations too would favor registration of the input. A pattern restricted to the verdict-changing edge would also be compatible with speed-dependent computation. A numeral substitution tied to one position cannot identify a physical role by itself. The edges always telescope around the square; loop closure proves nothing about execution.

**What happened.** At checkpoint 390 the two 5 m/s wordings gave a response cosine of **0.714**, yet carried the extra metre as **+20 J** and **−20 J**. Much of the alignment was present before the block. The finding challenges a sufficient signature of correct use, not every possible response measurement. The weight reading opened a separate question about why a coordinate almost absent from the visible write could still affect the whole block.

## 2. Did a local edit reinforce, cancel or transmit an inherited change?

**Status: proposed, not executed as this comparison.** Successful mixed-input records · [Failed edit](../../studies/04-round-2-overlap/runs/same-input-failed-repair/README.md) · [Reversal inventory](../../final-experiment/trace-capture-inventory.json)

**Why second.** The two sufficient edits on the 91 J question have opposite local distance changes. Their mixed-input records can separate a local map change from an arriving input change, but they share a donor and one fitted question.

Let \(F_0,F_1\) be the old and revised local transformations and \(u_0,u_1\) their complete incoming operands, including attention context. Taking the input change first gives

$$
D=F_1(u_1)-F_0(u_1),\qquad I=F_0(u_1)-F_0(u_0),
$$

$$
\|D+I\|^2-\|D\|^2-\|I\|^2=2\langle D,I\rangle .
$$

\(D\) is the effect of changing local weights **on the same input**. \(I\) is what the original map does differently because its input changed. The last expression is positive for reinforcement and negative for opposition. It can be recovered from three matched norms **per row before averaging**. It depends on the boundary and order of the comparison. It is not the share of an answer caused by a layer.

**What to show.** Plot direct, inherited and signed interaction terms by event and merge for the two repairs and the failed edit. Mark the first unequal token **as it is consumed**, separating subsequent history-conditioned measurements. Compare unchanged local maps and same-weight replays. For 355→356→357, 371→372, 387→388 and the separate subspace relapse, show **total change only** where mixed counterfactuals were not retained. Adjacent transitions sharing a middle checkpoint are not independent.

**What would distinguish accounts.** A pattern preceding the fork, moving with a specific operation in both directions, absent on failures and on the arithmetic-preserving 175→189 route change, would identify a candidate participant. A pattern following the supplied history at fixed weights would favor a downstream readout. Different patterns in two successes would argue against requiring a single local correction. Similar effects for all outcomes would make the comparison nondiagnostic for repair.

The later [interacting-writes experiment](../../studies/04-round-2-overlap/runs/stock-distributed-regulation/README.md) varied activations at fixed Stock weights. The [repair crossover](../../studies/04-round-2-overlap/runs/repair-memory-use/README.md) exchanged queries, memory and incoming state. Neither is the proposed historical decomposition across reversals.

## 3. Does sensitivity to each operand survive a change of context?

**Status: proposed, not executed as this comparison.** [Faraday P2 protocol](../../records/development/2026-12-02-faraday-p2-probe/protocol.json) · [Saved channels](../../records/development/2026-12-02-faraday-p2-probe/run_p2_remote.py#L463) · [Outcome and retention limits](../../records/development/2026-12-02-faraday-p2-probe/RESULTS.md)

**Why third.** This archive covers many blocks and conditions but has weaker behavioral labels for the perturbed answers. The fixed assistant scaffold is an imposed context, not necessarily the moment the model naturally selects an operation.

At layer \(\ell\) and site \(s\), put the per-joule descent and friction responses in the columns of \(B_{s,\ell}=[r_d,r_Q]\). Compare

$$
K_\ell=B_{\mathrm{prompt},\ell}^{\mathsf T}B_{\mathrm{scaffold},\ell}.
$$

The four entries ask whether sensitivity to one operand at prompt end appears in the same operand's response or the other operand's response at the scaffold. Retain the norms and \(B_{s,\ell,\theta_1}-B_{s,\ell,\theta_0}\) in native coordinates. A falling inner product can mean rotation or disappearance. A common orthogonal basis change preserves the comparison; arbitrary reparameterization does not.

**What to show.** Present four curves across depth per matched case, with both response magnitudes. Separate repair, regression, preservation and unresolved operation labels. Keep noun variants with their numeric parent. Use hinted Stock as a context change, destructive Harmony v1 as an erasure control, and D1's unchanged upstream layers as a structural control under matching histories and capture conditions.

**What would distinguish accounts.** A role-specific pattern tracking just the operation that changed across unrelated edits and wordings would be worth testing causally. A pattern separating v1 alone would more likely detect broad damage. A scaffold-only pattern could reflect answer preparation. Where raw perturbed answers were not retained, a parsed change is **reported energy sensitivity**, not an independently verified operation. A base-answer grade is not a substitute.

## What would justify moving beyond discovery?

The proposed comparisons are tests of observables, not objectives. Neither matching trajectories nor preserving inner products ensures that the model executes the right operation. A credible candidate would need to distinguish repairs **and** regressions after accounting for wording, unaltered arithmetic, raw state displacement and erasure. Existing panels remain exploratory even if partitioned again.

A causal result would then require an intervention on the proposed relationship that selectively changes the intended operation in free execution on different cases while preserving matched valid operations and alternative successful strategies. A useful weight-update objective and transferable repair are further claims. No such objective was designed or trained in this investigation.
