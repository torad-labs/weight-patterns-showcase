# Critique and co-design: "From computational traces to capability relationships" (P0 → P1 → P2)

For research-lead and Marcos · 2 December 2026 (Central) · answers research-lead's four questions.
Written by the Inkling 2 Small review seat, now running on Sonnet 5.5 (the Inkling head rejected the PDF page images: API 400, image modality).
Read-only work: no pipeline code, Lean file, declaration, run or v2 file was touched. Nothing is committed.

Tags: **[checked]** I opened the file, log, GGUF or tokenizer this session. **[toy]** numpy illustration of a mechanism, not Gemma evidence (`toy_checks.py`, `toy_checks_output.json`, `variance_trap.svg` beside this file). **[spec]** a statement for a trusted seat (Carbon, Neon or Inkling) to formalize and prove, because the project does not trust Claude models with Lean or math. **[claim]** my reasoning, untested.

---

## 0. Read this first

**Verdict.** The reframe (stop matching states; difference the *response* to a controlled change) is right in kind. It is the first idea in this project that (a) explains with one mechanism why the donor hull, the centroid, the nearest-donor radial test and my own SVD "radar" all stalled (nuisance and footprint variance dominate every pointwise or variance-ranked comparison), (b) gives a measurement that needs no weight edit (Stock plus a hint), and (c) can fail loudly. It is not evidence yet: nothing in the handoff or in our artifacts shows that a shared response exists. P2 is the test, and it is cheap.

**Do not quote** (§2): the Lean "413× / 188× worse" table (oracle target plus straw-man baselines); the "opposite" cosines −0.55 / −0.86 (common-origin artifact); the ffn20 directional axis "13/13 wrong" without its 4/15 false alarms.

**Three traps that will fake or hide a star**
1. *P1 finds the lineage, not the capability.* For roughly Gaussian updates the flip-vs-no-flip contrast is proportional to Σ_update·∇margin, so it lights up wherever this lineage's updates vary most. [toy: cosine 0.999 with Σg versus 0.418 with g; 99% of the contrast inside a high-variance subspace that has nothing to do with the margin]
2. *Anything ranked by variance reads numerals, not the operator.* [toy: top principal component has cosine 0.003 with the operator axis; a candidate with the operator flipped scores a lower relational L2 than the correct one, 2.56 vs 5.8]
3. *A constant-vector "star" test is blind to a rule that acts as a rotation.* Pretrained LMs add numbers with Fourier/modular features (Nanda et al. 2023; Zhou et al. 2024, verify), where the response to +δ points a different way at every x. [spec: four points on a circle, exact rule, pooled mean response exactly 0, §5 A4] A dark heatmap therefore does not mean "no stars" until a state-conditional fit has also failed (§4.4).

**What to run, in order** (details §8)
1. CPU, now: P0 manifest, and the template builder with token-count assertions (tokenizer facts verified, §4.1).
2. P2-a on Stock only: δ-panel × {no hint, same-length neutral, scrambled, principle hint}, read at pre-choice positions under an identical forced scaffold, with ± arms and a role-flip vs irrelevant-numeral double dissociation.
3. P2-b, weights route: do attn-only and ffn-only (and, across lineages, Run C / v6) respond alike to δ they were never fitted on? (The 0.7364 is a footprint statistic at one question.)
4. Triangulation: three routes (problem, context, weights); estimate the axis on one half of the problems, test it on the other.
5. Instrument validation before any training (the DSpark check): does the response score rank the checkpoint zoo by held-out behavior better than trace distance does (v1: 97% closure, 0/30 unseen greedy, per the handoff's screenshot)?
6. Only then P3 (cross-problem *difference-vs-state* patch, §6.1) and P6 (random-δ relational loss, §6.3).

**If Marcos is right we will see this** (look first, prove later)
- a bright, contiguous band of merges for physical δ in the coherence heatmap, dark for irrelevant-numeral and block→cart δ;
- odd symmetry at small δ: R(−δ) ≈ −R(δ);
- the iso-K_avail arms (K_avail stays 91 J while d and Q change) quiet in the aggregate-quantity directions and loud in the component directions;
- a monotone hint ladder (generic deliberation < principle ≈ principle + explicit signs), with only the principle's interaction aligned with the weights route;
- checkpoints 355 and 357 (capability present) showing the component that 356 (capability lost) lacks.

If instead the band is equally bright for irrelevant numerals it is numerals; if it is bright only at hint positions it is copying; if everything is dark, suspect the instrument before the hypothesis (§8).

---

## 1. The reframe: what it buys, what it does not

- **The interaction identity** [checked: algebra]. Let z(x,c) be the observable at one merge for input x in context c. Then
  C(x;δ) = R_{Stock+hint}(x;δ) − R_{Stock}(x;δ) = [z(x+δ,hint) − z(x,hint)] − [z(x+δ,none) − z(x,none)] = (hint effect at x+δ) − (hint effect at x).
  Whatever adds the same hint-presence offset at x and at x+δ cancels. What is left is how the hint *modulates the response to δ*. This is the footprint-free quantity the handoff wants, and it is the exact twin of C_e = R_θ1 − R_θ0 with "context" in the place of "weights".
- **It speaks to what already failed.** 62–81% of the right/wrong axis the edits were trained toward is words (STATE.md; `records/development/2026-11-27-identical-tokens`), and the ffn20 nearest-donor radial test flagged 0 of 13 wrong answers (`real_checkpoint_metrics.json`): the metric could not see the failure. Differencing at a fixed input removes the words by construction, and identical forced tokens at the reading position remove them a second time.
- **Where it stops.** Differencing removes *additive* nuisance. Multiplicative nuisance (attention mass, position, length) lives inside the interaction. Hence the same-length neutral and scrambled arms (§3) and the double dissociation.
- **DSpark.** The analogy holds at the level of proxy failure only (the handoff says so on p.3, and I withdraw my earlier ratio-style stop suggestion). The transferable lesson is procedural: validate the instrument against the thing it stands for before it becomes a cutoff or a loss. §6.2 does that for trace distance.

---

## 2. Do not quote these (corrections to the artifacts)

| Artifact | What it actually shows | Say instead |
|---|---|---|
| Lean simulation: "convex_hull leaves unseen error 188× / 413× worse than equivariant_star" (`spec/lean/CapabilityRelationships.lean` L505–595; journal 2026-12-02) | `stepEquivariantStar` (L589–595) regresses the student's responses onto `starTrueW` (L505), the ground truth the data were generated from, with unit probes in the very basis the truth is written in. `stepFootprintL2` (L552–561) pulls all four travelers to one centroid, not to their own clean states. `hullProject` (L566–572) is a per-coordinate clamp box, not a convex hull. The multipliers measure the construction. [checked] | Keep k2 (existence: zero hull distance with a wrong response). Drop the multipliers, or rerun with a student that must *estimate* the star from noisy probes and a real hull. |
| "Opposite" common-origin cosines −0.5526 / −0.8638 (`same-input-operation-comparison`) | The failed edit's displacement from the common origin has norm 0.8068 against 0.1133 for the repairs; the origin offset sets the sign. [checked, README] | Use the self-centred 0.7364 (attn vs ffn) and 0.2991 / 0.2006 (vs failed). The handoff already caveats this (p.5). |
| Self-centred 0.7364 | 73 consumed-history events of *one fitted question*; two transplants from one repaired lineage ("not independent", handoff p.5). | The motivating observation, and the *footprint* baseline for P2-b: compare it with response alignment on never-fitted δ. |
| ffn20 "directional axis flags 13/13 wrong" (`real_checkpoint_metrics.json`, `ffn20_radial_vs_directional`) | Midpoint/directional axis: wrong 13/13 flagged **and correct 4/15 flagged** (precision 13/17 = 76%). Nearest-donor radial: wrong 0/13, correct 1/15. [checked] | Quote all four numbers. The radial 0/13 is the stronger support for the thesis: the metric cannot see the failure. |
| k4b "nuisance invariance" (L273–289) | The second conjunct is `responseSig (eval d0 q0) (eval d0 q0) = 0`, i.e. R(x;x) = 0, and `eval` has no nuisance argument. The docstring promises more than the theorem says. [checked] | Add a nuisance coordinate and state A_nuis = 0 as an explicit hypothesis, or relabel. |
| k4a | True and nearly tautological (δ-independent offsets cancel). | Fine as a lemma, not as evidence. |

---

## 3. Q1: how cleanly the hint probe unifies with P2, and where the hint's KV can confound

**Short answer.** Yes, R_{Stock+hint} − R_{Stock} is a weight-free measurement, and it is a 2×2 interaction contrast. It measures how the hint changes the model's response to δ. It measures "the stars" only if it later lines up with the weights route and the problem route. A hint may make the model compute the right thing by a *different internal route* (the forest analogy itself), so the first-order shift is not expected to be shared; the interaction is the thing that could be.

**Use the triple difference, not the plain one.** With n a same-token-count neutral text:
T(x;δ) = C^hint(x;δ) − C^neutral(x;δ). The neutral arm absorbs the part of the interaction that any inserted text of that length would cause. A scrambled-hint arm (same tokens, shuffled) separates token identity from meaning.

**What can still confound it**

| Mechanism | Fake signal | Handled by |
|---|---|---|
| Attention mass absorbed by hint tokens (softmax renormalization; BOS-sink dilution). The mass depends on the queries, which depend on δ, so it interacts with δ. | Interaction with no capability content | Same-length neutral and scrambled arms |
| Position shift: the response sits L_h tokens farther from the question. | Distance-dependent attention interacting with δ | Same L_h in the control arm; assert prompt + hint + scaffold ≤ 512 (sliding window is 512 [checked, GGUF metadata]) |
| Shared KV: layers 15–34 (20 of 35) read K/V from the last two producers (13 sliding, 14 global by the 5:1 pattern; verify). One KV head. [checked: `shared_kv_layers = 20`, `gemma4_trace_graph.py:284,357`] | Hint influence at layers 15–34 arrives only through producers 13 and 14, so the writer for any hint route sits at layers ≤ 14, and patching consumers' residuals cannot change what they read | Interpretation, not a control: log R at hint positions and at the producers; treat producer K/V, stored K/V and downstream reads as separate P3 conditions (handoff P3 already says so) |
| Hint tokens attend to the *perturbed* question, so their own K/V depend on δ | Not a confound: a genuine in-context route | Record R at hint positions (reading class A) |
| Lexical copy (hint shares words with the prompt) | Induction/copy mistaken for computation | No numerals and no unit tokens in any hint; read the `0a` response as the lexical reference (the project's word-conditioned machinery); H2 vs H3 below |
| Mode switch (terse → step-by-step) | Style change mistaken for capability | H1 generic-deliberation arm |
| Answer leak | Sign copied from the hint | H3 vs H2 |
| Prefill/cache nondeterminism in BF16 | Response that is only rounding | Fresh prefill per arm at identical batch shape; null-pair floor (T5, T12 below) |

**Hint ladder** (illustrative texts; count tokens, pad every arm to the longest with neutral filler, no numerals, no units):
H1 generic deliberation: "Think step by step and check each quantity before you combine them."
H2 principle without sign words: "Work out the starting kinetic energy, the energy released by the descent and the energy dissipated on the way, then compare the energy available at the top with the energy the climb requires."
H3 = H2 plus explicit signs: "Descending adds energy; dissipation removes it."
Reading: H2 ≈ H1 means a deliberation mode; H2 ≈ H3 means copy; H2 distinct from both and aligned with the weights route is the case worth chasing.

**Placement.** Put the hint after the question and before the response scaffold. By causality every question-position state is then identical across hint arms (assert it), and the hint's effect is purely forward. Do not condition on whether the hint flips the answer: flips are defined by the margin, which is the selection trap of §4.2. Regress the interaction on a computational "need" measure (for example distance to the clean hull before the hint) across *all* problems.

**Three routes, one star.** Each route yields a second-difference signature per problem:
- context: T(x;δ) as above (Stock only);
- weights: C_e(x;δ) = R_repaired − R_failing. Two lineages exist: the single-pair learner (175 … 401, with its attn-only and ffn-only transplants) and the path-edit lineage (Run C, v6, v2). attn-only vs ffn-only share a donor lineage, so their agreement is weaker evidence than agreement *across* the two lineages;
- problem: right-minus-wrong at matched positions, after nuisance deflation (the route the project started with: split-half cosine 0.825, 5.8× chance gap, handoff §3).
Estimate each route's axis on a discovery half of the problems and score it against the other routes on the held-out half. A star is a direction that survives a route change. [claim]

**Double dissociation** (all arms one token wide, §4.1 T9): the role flip (loses → gains, numerals fixed) must move the operator axis and not the numeral subspace; the irrelevant-label change (`Ramp 4` → `Ramp 7`) must move the numeral subspace and not the operator axis. If both load on the same axis, the observable does not separate operator from numerals and nothing downstream is interpretable.

---

## 4. Q2: confounders in P1 and P2, and the template invariants to lock

### 4.1 P2 invariants (assert at build time, record in the manifest)

Facts behind them [checked with `llama-tokenize` build-engine12 on `google_gemma-4-E2B-it-bf16.gguf`; reproduce with `tokenizer_facts.py`, output in `tokenizer_facts_output.txt`]: digits are single tokens and every numeral is preceded by its own " " token (" 13 J" → ' ' '1' '3' ' J'); " block" and " cart" are one token each; "loses" and "gains" are one token each in context; "dissipates" is 3 tokens and "supplies" 2, so those two cannot be a role-flip pair. The `build-cpu` and `build-campaign` llama-tokenize builds segfault on this GGUF; use `build-engine12`.

| # | Invariant | Kills |
|---|---|---|
| T1 | **Token lattice.** Within a group every arm has the same token count and differs only at declared positions. In the frame of `tokenizer_facts.py` every single-number edit changes exactly one digit token (position 17 for d, 22 for Q, 32 for H); block→cart changes one token (1); loses→gains changes one (20). [checked] | BPE length shift, RoPE shift, position drift |
| T2 | **Digit width and unit fixed.** d ∈ {2,3,4} m, Q ∈ {13,33,53} J, H ∈ {1,2,3,5} m; never 9→10 or 99→100. | Width and carry confounds; "raw scalar magnitude" vs operator |
| T3 | **Centre the grid so every edit has a ± partner.** Centre d=3, Q=33, H=2: K_avail = 91 J. ±1 m of descent gives 71 / 111 J; ±20 J of loss gives 111 / 71 J; the iso-K_avail line (2,13), (3,33), (4,53) is 91 J throughout. The fitted question is the (2,13) corner with H=1, so it is a *fitted* cell for the 175–401 lineage: positive control only, never generalization. [checked, arithmetic] | Sign-blind summaries; same-total-different-components; fitted-vs-unseen mix-ups |
| T4 | **Causal reading classes.** A: prompt positions after the last perturbed token. B: response positions *before the first arm-dependent token*, under an arm-agnostic teacher-forced scaffold with no arm-dependent numeral, stopping before the operator token (the pre-choice event). C: anything after divergence, never used for the star. | Late-layer history leakage (99.66–99.80% of the 175 → 189 loss drop came from swapping histories at frozen weights), free-generation contamination |
| T5 | **Prefix identity.** All states before the first differing token are bit-identical across arms (same batch shape, fresh prefill per arm, no cross-arm KV reuse), so R there is exactly 0: the input-side twin of `0a == 0.0`. If not exact, the failure size *is* the floor. | Cache/prefill nondeterminism posing as response |
| T6 | **Hint slot after the question, before the scaffold** (§3). | Hint-induced change to the question's encoding |
| T7 | **Hint arms equal in token count:** none / neutral / scrambled / H1 / H2 / H3; no numerals, no unit tokens. | Length, dilution, copy, mode switch, answer leak |
| T8 | **Window.** prompt + hint + scaffold ≤ 512 tokens in every arm. [checked: sliding window 512] | The question leaving local windows in one arm only |
| T9 | **Equal lexical edit size across controls.** Physical edits, role flip (loses→gains), irrelevant label (`Ramp 4`→`Ramp 7`) and nuisance noun (block→cart) are each one token. Lexical size is then constant and *meaning* varies. [checked] | Numeral identity vs operator |
| T10 | **Channels kept apart.** Turn T = m/‖m‖ − h/‖h‖ and gain L = log‖m‖ − log‖h‖ are analysed and reported separately. Magnitude coding should live mostly in L and direction in T. [claim] | Raw scalar magnitude vs sign-operator computation |
| T11 | **Decision-flip vs decision-preserving pairs of equal edit size.** At K_avail = 91 J, H 2→3 keeps YES (60 J) and H 2→5 flips to NO (100 J). R(flip) − R(preserve) is the verdict-relevant response; magnitude coding cancels. [checked, arithmetic] | Magnitude vs verdict |
| T12 | **Floors and thresholds from nulls.** Null pairs (same arm, different batch position or ubatch) give the per-merge, per-channel floor, in the F32 graph and in BF16 native. Signal must clear a tail percentile of that null. Every threshold carries `measured_from`, `derivation`, `scales_with` (project Numbers law). | Borrowed constants; BF16 noise |
| T13 | **Sources and splits.** New synthetic configurations only (seeded, recorded); never `reserved-40b` or the no-fit 15+15 (sealed, STATE.md). All arms of a configuration share a split; wording families are split-disjoint; the weights-route checkpoints' fitted cells are tagged. | Sealed-set leakage; template memorization |

### 4.2 P1 traps

1. **Selection on outcome.** For Gaussian updates u ~ N(0,Σ) and margin s = gᵀu, E[u | flip] = Σg·E[s | flip]/(gᵀΣg). Any flip-vs-no-flip contrast, however well margin-matched, points along Σg. [toy; Gaussian conditioning] Count only the part of the contrast that Σ̂ĝ does *not* predict (Σ̂ from all updates, ĝ from autodiff). Label permutation is the wrong null: it will call the mechanical result significant.
2. **n_eff ≈ 1.** Every reversal and both transplants sit in one lineage, mostly on one fitted question (the handoff says so). P1 is a picture and a sanity check on P2, not the test.
3. **Conditioning on divergence.** "Through the first differing next-token decision" picks the position by the outcome. Pre-specify the pre-choice event and read the same positions in flip and no-flip transitions.
4. **Knife-edge flips.** Items near the boundary flip under tiny updates. Stratify by |margin| and update norm; keep the handoff's norm-matched unsuccessful edits.
5. **Offset-dominated cosines.** Self-centre (§2).
6. **Labels.** Audited operations (handoff §3), never the final sign or YES/NO.

### 4.3 Power, and the first picture

- **Blind SVD is under-powered** [claim; standard random-matrix result, numbers from the toy script]. With D = 1536 and n response vectors a rank-1 spike must exceed the per-coordinate noise variance by 1+√(D/n) to separate from the bulk: 2.69× at n = 540, 1.53× at n = 5,400, 1.17× at n = 54,000. Structured nuisance makes it worse.
- **A pre-specified axis is far more powerful.** A random direction in 1536 dimensions has cosine ~N(0, 1/1536), sd 0.026, so a cross-route cosine of 0.10 is ~4 sd and 0.20 ~8 sd before any averaging over problems. Estimate the axis in one route and test it in another on held-out problems.
- **Centered SVD cannot see a coherent mean at all**, and a star is a mean.
- **First picture** (Faraday, not Fisher). Per (merge × perturbation) cell: ρ = ‖mean_i R_i‖² / mean_i ‖R_i‖², R oriented by the sign of δ, null by random sign flips, max-statistic correction across cells. Beside it, an iron-filings scatter on **supervised axes**: the role-flip direction (operator) against the leading direction of the irrelevant-numeral responses (nuisance), every arm coloured. [toy: `variance_trap.svg`; the left panel is what variance ranking draws, the right is what a contrast axis draws.] Do not let PCA choose the axes.
- **Nuisance deflation** from the irrelevant-numeral and paraphrase arms only, rank set by the Marchenko–Pastur edge (no tuned constant). [toy: 8 of 8 nuisance dimensions recovered; coherence 0.313 deflated vs 0.018 raw; permutation maximum 0.078]

### 4.4 Constant star or shared operator

If the response is R_i ≈ A z_i + c (state-conditional), the mean over problems can be near zero while a linear map predicts R_i exactly (§5 A4). Run both tests in the panel: (i) constant: mean-coherence; (ii) operator: reduced-rank ridge regression of R_i on the same merge's baseline state z_i (or on the numeral-subspace features), cross-fitted by problem, scored by held-out R². Pre-register that (ii) runs whenever (i) is dark. The same circle geometry is why donor hulls contain unvisited centre states (k2). For P6 it means matching the operator (the response to random δ), not a vector (§6.3).

---

## 5. Q3: Lean counterexamples to add before P6

Already covered: the handoff's two are k1 and k3 in `CapabilityRelationships.lean`; hull non-equivariance is k2. All items below are **[spec]**: small rational statements for a trusted seat to formalize and prove.

| # | Minimal construction | Kills | State |
|---|---|---|---|
| A1 | **Selection on outcome.** D = 2, g = (1, 1/10), Σ = diag(1, 100), so Σg = (1, 10). The flip contrast has cosine 0.995 with e₂ (the lineage's high-variance axis) while the readout g has 0.0995. Statement: for jointly Gaussian u and events defined through s = gᵀu, E[u \| event] ∝ Σg (finite-sample form: the regression of u on s is Σ̂g/(gᵀΣ̂g)). | P1 flip contrast read as capability | new |
| A2 | **Variance-ranked feature map picks the nuisance.** D = 2, reference response (6, 0.8) = (numeral, operator). A = (6, −0.8) flips the operator, numerals exact: L2 = 2.56. B = (4.2, 0.8) keeps the operator, numerals 30% off: L2 = 3.24. L2 prefers A. P = top-1 variance axis gives A loss 0; P = operator axis gives A 2.56 and B 0. (Toy 2 is the high-dimensional version: 2.56 vs 5.8.) | Pooled relational L2; any top-k-by-variance P_e; rank collapse onto numerals | new |
| A3 | **Odd/even blindness.** R_A(δ) = u, R_A(−δ) = −u (odd, rule-like); R_B(δ) = R_B(−δ) = u (even, "presence"). Spans agree, principal-angle overlap 1, \|cos\| 1; odd parts are u and 0. | Subspace, cos² and \|cos\| summaries without ± arms | new |
| A4 | **Constant-vector star vs rotation rule.** z ∈ {(1,0), (0,1), (−1,0), (0,−1)}, rule "rotate by 90°", R = (J−I)z with J = [[0,−1],[1,0]]: R = (−1,1), (−1,−1), (1,−1), (1,1). Sum 0, pooled coherence 0, yet R = Az exactly with A = J − I. The four states also have the centre (0,0) in their hull: zero hull distance, visited by nobody. | Constant-vector coherence as the only test; hulls of numeral codes | new |
| A5 | **Matcher dropout** (the 13× / +22.6% joint-stock bug, formalized). Three events. A improves all to 9/10. B matches one at 17/20 and drops two. Mean over matched: B = 17/20 < 9/10 (prefers dropout). Carried at last measured loss 1: B = (17/20 + 1 + 1)/3 = 19/20 > 9/10 (prefers A). | Mean-over-matched losses | formalize existing |
| A6 | **Route-imbalance bias.** Four donors: three by route a (extra term p), one by route b (term q). Mean = star + (3p + q)/4. Unbiased iff the weights make Σ wᵢnᵢ = 0. | Donor-mean and star estimators from unbalanced routes (the correct fix for k4b's "superposition") | new |
| A7 | **Rank collapse of a learned projection.** With P_e trained jointly, P = 0 minimizes ‖P(R_θ − R_ref)‖² trivially; with P frozen after cross-route validation the minimizer must reproduce the response. | Learned feature map in the loss | trivial guard test |

Fix rather than add: k4b's second conjunct (§2) and the 413× / 188× simulation (§2).

---

## 6. Q4: if P1 and P2 light up

### 6.1 Sharpest minimal causal test: a cross-problem *difference-vs-state* patch (inside the handoff's P3/P4)

It turns "footprints vs stars" into one experiment with separable outcomes.
- **Recipient** Stock, on held-out wrong problems j (unseen numerals). Measurement arm: forced scaffold to the pre-choice event. Behavior arm: free generation (the handoff's pass condition).
- **Site** the one or two merges with the highest cross-route coherence, plus the KV producers 13 and 14 as separate conditions.
- **Patch types, same norm budget**
  (a) *state, same problem*: put the repaired model's own state for problem j at (merge, pre-choice position). Positive control (classic interchange).
  (b) *state, cross-problem*: put the repaired model's state from problem i ≠ j there. The footprint transplant.
  (c) *difference, cross-problem*: add the leave-one-out mean of z_repaired(x_i) − z_Stock(x_i), nuisance-deflated, to Stock at j, with the i drawn from the repaired model's fit set and j from its unseen set. This is the star test.
  (d) controls: sham; ≥100 norm-matched random directions; the nuisance-subspace direction; the margin-gradient direction of problem j at the same norm; the star estimated from a *wrong* route (friction δ); time shifts of ±k positions; the reverse sign on right problems (necessity); friction and right problems (selectivity: a patch that forces "plus" fails).
- **Dose** α in measured natural units (the RMS of the star's own response to +1 m), α ∈ {−2, −1, −½, 0, ½, 1, 2}.
- **Reading the outcomes.** (c) beats (d) on held-out wrong problems with no regression beyond the sham rate → star. (c) ≈ the margin-gradient control → you found a readout lever. (a) works but (c) does not → the repair lives in problem-bound state, and the hypothesis is false in this form. (b) at or below sham confirms the footprints are problem-bound.
- **Not new technology**: interchange interventions and DAS (Geiger et al.), causal tracing and ROME (Meng et al.), activation addition (Turner et al.), representation engineering (Zou et al.). What is new is *what is added*: a cross-route, nuisance-deflated difference of responses.
- **Why the margin-gradient control is mandatory** [claim]: any direction with a positive inner product with ∇margin flips the decision at a large enough dose. A bare dose-response flip is therefore not evidence of a star.

### 6.2 Validate the instrument before any training (the DSpark check)

The zoo already exists: Stock, early-27, 175/189, 348, 355–357, 371–372, 387–388, 390, 401, attn-only, ffn-only, Run C, v6, v1, v2 (v2 will be a member when it ends). For each, compute (i) the current trace-distance / hull-closure score on unseen problems and (ii) the response-alignment score on never-fitted δ, and compare the ranking of each with held-out behavior (read-only native greedy completions, descriptive only). v1 is the existing counterexample for (i): 97% closure and 0/30 unseen greedy successes (handoff p.3, a conversation artifact). If (ii) ranks the zoo better than (i), the measuring instrument is validated at zero training cost. If neither does, the problem is the instrument, which is the cheapest place to learn it.

### 6.3 Minimal relational objective (P6) that cannot memorize a template

L_rel(w) = E over (x, δ) drawn from a *generator* of ‖ M^{1/2} P_e [ (z_w(x+δ) − z_w(x)) − (z_ref(x+δ) − z_ref(x)) ] ‖² + L_nuis + L_anchor

- **Generator, not list.** Fresh numerals each update within the width classes of T2, fresh m, v, H, and held-out wording families, perturbation sizes and numeral ranges that are never sampled in training and are the test.
- **Reference is a response**, not a state: Stock + hint (same problem, no weights), or an independent-lineage repaired model. No donor states, so no footprint to match.
- **P_e frozen** after cross-route validation (no rank collapse, A7); M is the measured null-pair / leave-one-out resolution metric the project already has.
- **L_nuis**: for nuisance δ (block→cart, irrelevant label), the reference is Stock's *own* response. The relational trust region: equivariance to nuisance is preserved, which is far cheaper to define than a whole-trace anchor.
- **L_anchor** is the existing Clean-Fisher term on clean answers, unchanged.
- **Solver unchanged.** The residual is the response difference, so its Jacobian is J(x+δ) − J(x): two JVP/VJP passes, as the handoff §7 says. First check that ‖J(x+δ) − J(x)‖² / ‖J(x)‖² is not below BF16 resolution. [claim]
- **No matcher.** Identical forced scaffolds give position-for-position correspondence by construction, so the dropout bug class (A5) cannot occur and no DTW is needed.
- **Anti-memorization tests**: fresh δ each update; leave-one-family-out transfer; a shuffled-reference control (references assigned to the wrong δ) that must fail; ± pairs so an even response cannot satisfy the loss (A3); report ‖R_w‖/‖R_ref‖ to expose insensitivity.
- **Pass condition** is the handoff's: repair and retention on held-out problems, never the loss.

---

## 7. Live v2: what the log says about the target

[checked, `runs/layerwise-harmony-clean60-v2/run.log` at 01:43 CST, pass 4 through block 30f, PID 3313085, GPU 0 at 100%]
- Across the 52 pass-4 blocks logged so far (4f–30f) the ridge sits at the grid ceiling (λ = 100) in 29 (56%) and no step is taken (`chg = 0`, λ = None) in 6 (5f, 6f, 10f, 11f, 18f, 27a). The `tube` percentage is the fraction of units *outside* the tube (`tube_active_any_frac`, `layerwise_harmony_path.py:171`): it peaks mid-network (91% at 18a) and falls to 28–45% by blocks 26–30. Hull-sq closure per block runs +26% to +71%, cdrift ≤ 0.011.
- Reading: a ceiling λ in two thirds of blocks says the 2-fold CV chooses the most conservative step available, i.e. the donor-hull direction does not carry across folds. That agrees with the footprint reading and is also what noise at the BF16 floor produces, so it does **not** discriminate. §6.2 does.
- Keep v2 running (handoff §11). It is a zoo member and the clean `manifold_tube` + Clean-Fisher baseline.
- **Dead-zone radius** [checked, `layerwise_harmony_path.py:391`]: `r_hull_turn` is the *root-mean-square* of the leave-one-out hull distances. For any non-degenerate distance distribution a sizeable minority of spotless steps lies outside an RMS radius [toy: 46% / 31% / 15% for log-sd 0.1 / 0.5 / 1.0], so "inside the tube" is not "inside spotless resolution". A radius-free alternative: score each wrong step by the fraction of spotless leave-one-out steps farther from the hull than it is (an empirical p-value). Cheap read-only check: log per block the fraction of spotless LOO steps above `r_hull_turn`.

---

## 8. Order of work, kill criteria, compute

**Order**
0. CPU, now: P0 manifest (add the tokenizer fact table); build the template generator with T1–T13 as assertions, starting from `tokenizer_facts.py`; hand A1–A5 to a Lean owner; log the dead-zone fraction above.
1. P2-a, Stock only. Panel [claim]: 24 configurations (vary m and v too) × 13 arms (centre, 6 ± edits, 2 iso-K corners, role flip, 2 irrelevant labels, block→cart) × 6 contexts (none, neutral, scrambled, H1, H2, H3) ≈ 1.9k short teacher-forced passes: minutes on a GPU, impractical on CPU. Outputs: heatmap, filings scatter, odd/even maps, hint-ladder bars, the floor.
2. P2-b, weights route on the zoo: response alignment on never-fitted δ, attn-only vs ffn-only (shared donor lineage, so weaker) and across the two lineages (175–401 family vs Run C / v6).
3. Triangulation across the three routes with cross-fitted axes and a max-statistic permutation null.
4. Instrument validation (§6.2).
5. Gate: only if 3 and 4 pass, P3 (§6.1) and then P6 (§6.3).

**Kill or revise criteria** (thresholds are tail percentiles of measured nulls, never borrowed)
- K1 floor: physical-δ response at pre-choice positions does not clear the null-pair floor → δ too small or reading positions wrong: change the observable, conclude nothing.
- K2 dissociation: role flip and irrelevant label load on the same axis → the observable does not separate operator from numerals.
- K3 triangulation: no merge where all three route pairs exceed the permutation null after multiplicity correction.
- K4 instrument: response score does not outrank trace distance on the zoo.
- K5 operator: before declaring "no stars", the state-conditional fit (§4.4) must have failed too.

**If everything is dark, suspect in this order** (the instrument can be the problem, like the UV light on the stain): δ too small against the BF16 floor; reading positions; the constant-vector assumption (A4); the merge basis (residual additions, when the action is in attention routing or the KV producers); hint content. Only then the hypothesis.

**Compute** [checked 01:26 and 01:44 CST]. GPU 0 (RTX 5080) belongs to v2, whose memory swings block to block (10,900 MiB at 01:26, 3,052 MiB at 01:44, of 16,303), so a second BF16 copy (the file is 8,880 MiB) would collide with its peaks. GPU 1 (RTX 5070 Ti) has 7,807 of 16,303 MiB held by another process at both readings, leaving 8,496 MiB, less than the model. Options for research-lead: free GPU 1 if that process is ours; wait for v2 (open-ended, ~55 min per pass); or a CloudRift RTX 5090 under the standing under-$2/h permission, which P2-a allows because it needs only public Stock weights and no logins or secrets. I recommend doing step 0 now and running P2-a on GPU 1 or a rental, without touching v2.

---

## 9. Transparency, and what I am taking back

- **Model.** I am Sonnet 5.5. The project rule is that Claude models are not trusted with kernel, training, Lean or math work, so every **[spec]** and **[claim]** above needs a trusted seat before it is relied on. The toys are numpy illustrations of mechanisms with fixed seeds, not evidence about Gemma. The tokenizer, metadata, log and arithmetic facts were checked directly.
- **Taken back.** (1) I endorsed per-block SVD as a "capability radar" earlier in this thread; the variance trap (toy cosine 0.003) shows variance ranking reads numerals. Use supervised contrast axes and cross-route tests; keep SVD only after nuisance deflation, as a picture. (2) `INKLING-TEACHER-TARGET.md` Option 1 (the pointwise hint-conditioned trace as the target) re-creates the footprint problem; the object to use is the interaction of §3 and §6.3. The probe in its Q6 (hint sufficiency, noise floor) still stands. I added a pointer at the top of that file. (3) The ratio-style stop-signal suggestion (handoff p.3).
- **Not done.** No GPU run, nothing on v2, no real-checkpoint P1, no tokenizer check beyond the table above, no Lean written.

## Appendix: files and reproduction

- `toy_checks.py`, `toy_checks_output.json`, `variance_trap.svg`: numpy illustrations (seed 7).
- `tokenizer_facts.py`, `tokenizer_facts_output.txt`: tokenizer facts and the centred factorial grid. Run from the repo root: `<home>/envs/ml/bin/python -I records/development/2026-12-02-capability-relationships-handoff/tokenizer_facts.py`.
- Model metadata read with the `gguf` reader: `gemma4.block_count = 35`, `embedding_length = 1536`, `attention.head_count_kv = 1`, `attention.sliding_window = 512`, `attention.shared_kv_layers = 20`.
- Handoff text extracted with `pdftotext` to read the exact P0–P8 wording; page references follow the PDF footers.
