# Separate note to the Track I-B designer

Historical review of the **pre-fix** simulator, separate from Track VI.
The designer subsequently reported correcting the fold layout and radii,
recomputing the simulation, and clarifying the scaling and surrogate.
Line numbers below refer to the version reviewed, not a finding about
current code. I did not change production or independently retest that revision.

In the [simulator](../../2026-12-12-track1b-design/track1b_fast_dissection_and_sim.py),
lines 601–639 concatenate a block of N×D turn entries followed by N gains.
At lines 659–671 the split uses n(D+1). For n=8, fold 0 takes eight
turn entries from the other fold in lieu of its eight gains; the second
fold includes every gain. The background fold has the analogous problem
with n=4. The comparison should differentiate the actual per-fold functions
or gather turn and gain blocks separately. Lines 594–598 use shared clean
radii even for background; lines 641–645 compute pooled trace ratios.
Do not interpret the resulting percentages as isolated validation of
the proposed per-fold, between-document rule. This does not show the
same defect in production.

The clean radius can be a hypothesis. It is not a sampling standard error:
leave-one-out hull distance is not between-member variance. The
[method](../../../../studies/04-round-2-overlap/round-2-method.json)
at lines 59–76 distinguishes mean from row movement, specifies original
rather than fold N and does not give a sampling-confidence interpretation.

For a convex ball, evaluating the next linearized point against the old
closest point gives an upper bound on distance squared; it gives a
legitimate full-curvature surrogate even inside the ball. The displayed
gradient corresponds to **half** the squared loss, and the zero-distance
case needs the continuous zero value. The [scalar identity](../../../../spec/lean/EquivariantRelayAndExecution.lean)
at lines 758–774 does not imply global descent of nonlinear maps under
finite PCG and BF16 rounding. Exact evaluation of the actual proposal
remains pertinent. These points were sent to the designer as a pre-launch note.
