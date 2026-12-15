# Follow-up after reading the factorial — explanatory, not preregistered

The first comparison located a dependency: none of the 32
masks without early attention changed any downhill choice, but adding it
always changed at least three. This remains true whether the early down
matrices are revised or not. The [held-write tests](routes.json) on full
models implicated the middle FFNs. Neither result locates how the early
change arrives at those transformations. Earlier bank reads and the state
carried through 19 can both change, even though no bank weights were edited.

At the **entrance to 20**, the only mutable inputs from earlier computations
are each request's current 1,536-vector X, local K/V memory from 13 and
global K/V memory from 14. Positions and the token-specific side input are
fixed; no later reader builds a new bank. Compare all 2³ choices of these
three sources from the same history with early attention outputs switched
off/on; repeat on Stock/revised early F and Stock/revised complete suffix
(2×2 backgrounds). Keep each K with its corresponding V. Source on/off
means actual Pass 2/Stock attention-output **weights** before 20, never
crossing histories. Check that both coherent corners reproduce the original
factorial exactly. The existing [three-input identity](Slices.lean) applies
unchanged. Compare the same 19 decisions, B and 64 compass endpoints.
For the two coherent physics corners also exchange their complete FFN20–26
writes in each direction on each background, leaving the later maps live.

If the decisive change is in stored data, swapping the banks alone should
supply the sign changes and restoring them should interrupt those changes.
If carried conditioning dominates, X should convey them even with the
other memories; the bank-only and reverse tests could contradict that
reading. Test whether the same route carries collateral changes. Do not
count crossed states as natural trajectories or label a subset a candidate.
No further checkpoint, data access, weight modification or optimization.
Use the earlier CPU shapes and threads at low priority, one job; reuse
physics frames for the two saved prefixes, stream the others, and retain
only endpoint vectors, group norms and rule contrasts. The main replay
peaked at 11.1 GiB including mappings; 63 GiB available at this decision.
