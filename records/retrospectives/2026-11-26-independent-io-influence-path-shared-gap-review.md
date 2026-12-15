# the independent reviewer independent whole-build review: `io-influence-path-shared-gap` (`io-influence-path/5`)

- **Date:** November 26, 2026, about 10:00 PM CT.
- **Reviewer:** the independent reviewer subagent. I have no stake in the run.
- **Scope:** the whole path of the declared run against the goal in `STATE.md`, Marcos's November 7 and November 26 clarifications, the November 18 `current_objective` in `round-2-method.json`, and the four papers, which I read myself, equations included. The equations in the docx are images (`word/media/image1-3.png`), and I read them as images. The path covers trace, correspondence, reference, loss, inverse update, weight installation, regeneration, stopping and evaluation. The code change is `git diff HEAD` (HEAD `43b4b1bd`) in the three `weight_edit` files. I also reviewed the declaration, the derivation (`derive_parameters.py`, `derived-parameters.json`), the measurement it rests on (`measure.py`, `result.json`, `README.md`), and iter3's declaration, result and review for comparison.
- **Verdict: YES with required changes (R1 to R4 below).** The code does what the declaration says. With the discount off it reproduces iter3 exactly. The two re-derived numbers are correct, and I recomputed `stay_ceiling` independently. Four things must change in the declaration before launch. The premise needs restating: what kappa keeps is two-sided, and a Half-0 split-half check shows the discarded part is reproducible. The prediction's reading instrument must be fixed, and the prediction must cover approximation to the run's own goal. The comparison with iter3 has confounds that must be named. And the "no decoded text" statement is not accurate.

## Files reviewed (SHA-256, working tree at review time)

| File | SHA-256 |
|---|---|
| `reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf` | `a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080` |
| `reports/how-the-trace-derived-edit-works.pdf` | `10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410` |
| `reports/how-the-path-edit-works.pdf` | `fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2` |
| `reports/Iterative_Learning_from_Computational_Traces.docx` | `71cc3dfcfbf386898f706c571ad5539ef2f20629e510abc5710b003d2eb07149` |
| `code/signal-trace/pipeline/weight_edit/io_influence_path.py` | `041d77ac192191c6be4d3c489841af9ec7881f7344a3f2dd35ec6e9970dceabc` |
| `code/signal-trace/pipeline/weight_edit/io_influence_experiment.py` | `c3b334f416250b3e4a8c2891c71ab2811b3980f4db628d26a5f18b45f2fec598` |
| `code/signal-trace/pipeline/weight_edit/test_io_influence_path.py` | `3fa135f89666db5c443207f783008cb0556fdeb7987b9a294d33821b05fee88c` |
| `studies/04-round-2-overlap/runs/io-influence-path-shared-gap/declaration.json` (pre-acceptance) | `e0b071e74643a89fddd1d023792866773732dd3b20ef2c62c0c5afd498b770bb` |
| `studies/04-round-2-overlap/round-2-method.json` | `6d456542b788d5b166c3b3002e5bf79572fca3fed300c8ce37c4144c0dab74c7` |
| `records/development/2026-11-26-shared-vs-disagreeing-movement/derive_parameters.py` | `bab12079936ad4ec6657240824494e3ec83a105cacb00d222106eacc70805d2e` |
| `records/development/2026-11-26-shared-vs-disagreeing-movement/derived-parameters.json` | `522056531accbd9ee40d054f9348d6e074b5084dd8eefa50c36e252788813136` |
| `records/development/2026-11-26-shared-vs-disagreeing-movement/measure.py` | `0694b062c49c8c6c7ae6859d64ed7971d5925acd7e370dea1b4efd229c3abb0a` |
| `records/development/2026-11-24-trace-overlap-visuals/build_trace_lines.py` | `e38b2ac33ccdc17893a228ca674606ae8462b4f6c15c523a4a02768ebe89a51e` |

All 12 `implementation` bindings in the declaration match the files on disk. The code, the derivation and the run folder are uncommitted at review time.

## What I ran

- **Unit tests** (`nice -n 10`, with CUDA hidden as instructed): 32 of 33 pass, including the four new tests at `test_io_influence_path.py:1470`, `:1494`, `:1502` and `:1528`. The one error is `test_multipass_refine_1000x_deterministic_and_gguf_readback` (`:911`). It fails only because `ladder.matrix_in` moves its result to CUDA and I hid the GPU. That code is untouched by this diff.
- **`verify_round2.py`**: "no drift", exit 0.
- **Independent J_nat(Stock)** in plain numpy, with no runner code, on `wide-overlap/exported` Half 0. Without the discount: diff_T 1.754414, diff_L 2.295606, total 4.050020 (iter1 recorded 4.05002). With the discount: diff_T 1.104001, diff_L 1.148572, total 2.252572. This matches the declared `stay_ceiling` exactly.
- **Half-0 split-half check of the discount** (Appendix A). It uses the run's own internal CV folds (8W+8C and 7W+7C, alternating within each group, as at `io_influence_experiment.py:928-930`), turn means only, and no Half-1 data. It reads `turns.npy` and `norms.npy` only, never `result.json`. I did not rerun `derive_parameters.py`: its imports put arrays on CUDA. My numpy recomputation reproduces its `stay_ceiling`. Its `max_passes` arithmetic I checked from its recorded inputs.

## Findings, along the path

### Trace and correspondence: unchanged from iter3
The observable is still turn and log-gain at the 70 matrices. The solver's target comes from the same-mode baseline (`acquire_same_mode_baseline`, `io_influence_experiment.py:129-176`), and the J_nat goal from natural Stock traces (`:854-861`). Each answer is reduced to its own mean over its steps, with no token alignment and no DTW. The discount's directions are computed from the baseline for the target and from the natural traces for J_nat. The two give the same median disagreeing share (0.4925 against 0.4922 in the measurement), so they agree.

### Reference: the discount
1. **The identity is right.** For any unit u, mean_i <c_i − w̄, u>² = λ + a², because the deviations c_i − c̄ sum to zero. Here λ is the ddof=0 variance, which is what the code uses (`io_influence_path.py:209`). The code keeps kappa_j·a_j along each eigen-direction and the rest of the gap whole (`:204-212`). Sign flips of the SVD cancel. The rank tolerance is NumPy's `matrix_rank` default (`:206`), so the 15 centered answers give rank 14 at every matrix. No division by zero is possible. The shrinkage depends on the basis, and the eigenbasis of the right answers' scatter is the natural choice: it is the only basis in which each λ_j is a variance with no cross terms. The tests check the identity, the kept-whole complement and the no-variation identity (`test_io_influence_path.py:1470-1500`).
2. **What kappa keeps is two-sided** (declaration line 9). Take a direction where right answers sit at one of two values. kappa equals the share of right answers that depart from the wrong answers' value along it:
   - A piece that a fraction p of right answers carry and no wrong answer carries gets kappa = p. The target keeps p²·m of it where iter3 kept p·m. This is the case the hypothesis describes, and here the discount pulls less toward that piece.
   - A wrong piece that every wrong answer carries and a fraction p of right answers also carry gets kappa = 1 − p. The target sheds (1 − p)²·m of it where iter3 shed (1 − p)·m. The wrong answers' goal then keeps m·p(2 − p) of the wrong piece instead of iter3's p·m: for p = 0.3, 0.51·m instead of 0.30·m.
   - A wrong piece that no right answer carries shows no right-answer variation, so it is shed whole, as before.

   So in the natural reading of Marcos's November 26 point (right answers carry pieces of the wrong answers' computation), the discount makes the goal keep *more* of such a piece, not less. Within one direction no output-free rule can tell the first case from the second. kappa shrinks both. The declaration's hypothesis claims only the first.
3. **On Half-0 evidence the discarded part is reproducible, and the discount makes the target less reproducible** (Appendix A, folds of 7 to 8 right answers, rank 6 to 7). Paper 3 checks a gap's reality by splitting a group into halves and comparing directions (`how-the-path-edit-works.pdf` §4.2). Applied to the two parts:
   - **Reproduction.** Fold B's gap reproduces fold A's disagreeing part at a median of 0.84, and its shared part at 0.82. In the other direction the figures are 0.84 and 0.51. The shared part beats the disagreeing part at 35 of 69 matrices, a coin flip. The part the discount discards recurs across disjoint questions at least as well as the part it keeps.
   - **Agreement of the two folds' targets.** The median cosine is 0.694 for the whole gap and 0.575 after the discount. The discount lowers agreement at 68 of 69 matrices. The same discount with the sampling variance of the mean (λ/n) in place of λ gives 0.660, still lower than the whole gap at 65 of 69 matrices. Discounting the in-sample directions removes reproducible gap under either scale.
   - **"Shared" is an in-sample property.** Only 33 to 34% of the out-of-fold right answers' scatter lies inside the in-fold directions (chance would be 0.4%). The other 66% lies in directions the discount calls shared, where the right answers do disagree out of sample. The measurement README already calls the shared part an upper bound.

   With 15 answers per group (rank 14) the run's directions hold more of the gap (median 49%, against 22 to 34% for the folds), so the magnitudes will differ. The direction of each comparison is the evidence. This does not show the disagreeing part is correct computation: a stable fraction of right answers carrying a piece would also reproduce. It does contradict the declaration's premise that the shared part is the recurring difference and the part that carries. Even so, the run's prediction can still fail informatively, and the method's November 18 objective asks for this discount, so I do not block on it. It must be stated (R1).
4. **The 1-D gain case: the arithmetic is right, but it is a second change.** With D = 1 the code computes kept = kappa·d with kappa = d²/(d² + s²), s² the ddof=0 variance (`io_influence_path.py:409-410`, `:279`). In one dimension the right answers always vary, so the gain is discounted at all 70 matrices: median kept share 0.224, median kappa_L 0.47. The gain half of J_nat(Stock) halves, from 2.295606 to 1.148572. That is a per-answer effect-size shrink, not a separation of directions. The 44% turn measurement did not motivate it, and the prediction says nothing about gain. In the turn, only 14 of 1,536 directions are discounted, because 15 answers cannot span more. The turn and the gain are therefore treated differently by sample size alone.
5. **Keeping sigma and the gate on the whole gap holds together as "change one thing", but it is not consistent with `max_passes`.** The in-sample correct chance s_c²/n_c lies entirely inside the right answers' directions, so sigma's chance correction and kappa both discount those directions. Meanwhile `max_passes` reads the kept gap's noise as C/G′ (declaration line 36), while sigma and the G > 2C gate read C/G (`io_influence_path.py:389-393`). Under the `max_passes` reading, 31 of 69 matrices have G′ ≤ 2C, failing Paper 3's divergence criterion (Eq. 3) on the kept gap: every matrix 0f to 8f, plus 21a, 24a, 24f, 25a, 27a, 27f, 28a, 29a, 29f, 30f, 31a, 33f, 34a and 34f. Yet they keep sigma from the whole gap (median 0.702). Neither reading is the kept gap's actual chance, and it cannot be estimated in-sample. Since `max_passes` only sets the horizon, this does not block (recommendation 2).
6. **The word "shared" has two meanings.** Paper 3 calls σ(c̄ − w̄) "the shared part": shared beyond chance (Eq. 3). This run calls the part outside the right answers' directions "the shared part". The target is σ times the kept vector, a product of two different "shared parts". Readers of the result will conflate them.

### Loss and J_nat
The J_nat goal uses the same discounted gap as the solver's target (`io_influence_path.py:276-281` and `:403-417`), which is consistent. One side effect: the diff terms at Stock halve (4.05 to 2.25) while the stay terms are unchanged. Pass selection by lowest J_nat therefore weighs correct-answer drift about 1.8 times more against approximation than iter3 did. Any comparison with iter3's selected pass includes this (R3).

### Inverse update, installation, regeneration: unchanged
`dataclasses.replace` (`io_influence_experiment.py:921`, `:1080`) copies every field and moves `delta_turn` exactly as the hand-written constructors it replaces. With the flag off, `kept_T = diff_T` and `kept_L = diff_L`, so `delta_turn` and `delta_gain` are the same expressions as before (`io_influence_path.py:403-417`). The J_nat goal is unchanged too (`:276-281`), the format stays V4, and the edit and row documents gain keys only when the flag is on (`io_influence_experiment.py:1169-1173`, `:1365`). The independent recomputation reproduces iter1's 4.050020. Discount off reproduces iter3 exactly. The flag is refused outside `projected_local_cmean` (`:839-842`).

### Stopping
`stay_ceiling` = 2.252572 is J_nat(Stock) under the discounted goal. I confirmed it independently, and the runner recomputes it and refuses the run on a difference over 1e-4 (`io_influence_experiment.py:864-868`). The derivation reproduces iter3's `max_passes` = 6 without the discount (5.618948) and gives 4 with it (3.331931), using the runner's own `compute_stock_target`. It takes c_closed = 0.3436 from Pass 2's edit.json and eta from iter3's declared value. Every parameter has `measured_from`, `derivation` and `scales_with`. Under `stay_ceiling_full_horizon`, a run where no pass beats Stock still seals its lowest-J_nat pass and records `improved_over_stock_j_nat = false` (`:610-633`). That is the same as iter3.

### Evaluation: computation only, but the text is on disk
With `computation_only_evaluation`, `evaluate_fresh_generation` writes `io-influence-fresh-eval/2` with no audit and returns before any decoding (`io_influence_experiment.py:1625-1629`). `run_experiment` handles the missing audit everywhere (`:1769`, `:1799`, `:1845`, `:1862-1866`). Training, stopping and evaluation use token IDs only to drive the model, and correct/wrong only as the original model's group labels.

However, the native engine writes the decoded answer into every `result.json`: the fields `content`, `content_bytes_hex`, and per step `piece` and `piece_bytes_hex`. I checked the field names in iter3's `own-traces`, not their values. The runner copies that file into `own-traces/<id>/result.json` (`:1602`) and into `pass-<p>/half0-traces/<id>/result.json` (`:234`). So the declaration's "no decoded text" (line 27) and "decodes no answer text" (line 12) are not accurate. The evaluator reads no text, but the answers' text will be in the run folder (R4).

### Prediction and would_weaken_it
- **The predictions are computational, comparable and can fail, with three gaps.**
  - The fitted "disagreeing progress < 0.264" is close to guaranteed by construction, as the declaration itself says ("the matrices couple them"). The kept target retains a median 0.20 of the disagreeing part's energy. It tests coupling, not the hypothesis.
  - Nothing bounds the unseen wrong answers' movement off both parts. iter3 put 23% of its unseen movement energy in "other". A run can meet every stated threshold while ending farther from its own goal point.
  - The thresholds are iter3's pooled values rounded to three decimals. The instrument that will read them, `measure.py`, still takes its run from `build_trace_lines.RUN = io-influence-path-iter3` and is not bound in the declaration. Its "generalization" would be written after the outcome exists (R2).
- **would_weaken_it is confounded.** The correct-drift clause attributes a rise to "the smaller ask". The per-correct Stock anchor that iter1's Pass 1 had is gone from this run's Pass 1, and that alone predicts a rise (R3).

### Starting from Stock
Starting from Stock is the right design for testing this target, since every pass uses it. The Pass-1 equivalence the declaration claims holds: at cur = Stock, `cur_m_T = sm_T` (`io_influence_experiment.py:1091-1094`), so `rem_all_T = delta_turn`, `frac_T = 1`, and the ask is η·delta_turn, the same as `stock_anchored`'s η(goal − cur) (`io_influence_path.py:576-611`). The only other difference is the per-correct anchor terms (`:636-646`).

The comparison with iter3's numbers is still confounded, in four ways:
- iter3's lineage is iter1's Pass 1 with the per-correct anchor, and that pass moved the Half-0 wrong answers *away* from the right ones: after/before 1.137, J_nat 6.523 against 4.050 (iter3 `result.json`, `pass_history`).
- The horizon is 4 total passes here against iter3's 6. iter3 selected its 4th, so its best pass falls inside this run's horizon.
- The J_nat exchange rate between diff and stay changes (above).
- The ceiling changes from 4.05 to 2.25.

### Other
- Per-pass `edit.json` does not carry `correct_variation_discount` (`io_influence_experiment.py:1252-1268`). Only the format V5 implies it. This is trivial.
- `/` had 60 GB free (97% used) at review time. The run writes a baseline, per-pass baselines and models, and `own-traces` with `turns.npy` for 60 answers.
- Paper 4 warns that "a single centroid can erase legitimate computational differences" and asks for a family of references where valid routes differ. The discount is in that spirit. But the fold check suggests the right answers' variation directions also carry a reproducible group difference, which a family of references would condition on rather than shrink.

## Verdict: YES with required changes

Launch as declared after these four changes to `declaration.json`. None of them changes the code.

- **R1, premise (line 9 `hypothesis`, and `what_went_wrong_before` or `why_this_direction`).** State that kappa_j is the share of right answers that depart from the wrong mean along u_j. The discount therefore reduces both the pull toward a piece that some right answers carry and the shedding of a wrong piece that some right answers share: for a wrong piece every wrong answer and a fraction p of right answers carry, the goal sheds (1 − p)² of it instead of iter3's (1 − p). Also record the Half-0 fold evidence:
  - the disagreeing part is reproduced across the 8/7 folds at 0.84, against 0.82 and 0.51 for the shared part;
  - the discount lowers fold agreement from 0.694 to 0.575, at 68 of 69 matrices;
  - 66% of out-of-fold right-answer scatter lies outside the in-fold directions.

  Then say what the run tests given that: whether giving up a reproducible part of the gap where right answers vary helps transfer and spares the right answers.
- **R2, prediction instrument and approximation (lines 27 and 92).**
  - Before launch, generalize `measure.py` to take a run without changing its definitions. Bind its SHA-256 and `build_trace_lines.py`'s in the declaration.
  - Compare against iter3's unrounded pooled values in `records/development/2026-11-26-shared-vs-disagreeing-movement/result.json`.
  - Add a prediction for the wrong answers' distance to the run's own goal point. Name it exactly: w0 + σ·kept, J_nat's goal, or w0 + kept, as line 27 says. Give it for unseen and fitted, as after/before against Stock and against iter3 by the same instrument.
  - State the expected direction of the distance to c0, which this target is designed not to close along the disagreeing part.
- **R3, confounds (lines 11 and 95).** Name what differs from iter3 besides the discount: iter1 Pass 1's per-correct Stock anchor and its effect (J_nat 6.523, after/before 1.137), the horizon (4 against 6 total passes), the J_nat diff/stay exchange rate, and the ceiling. Attribute the correct-drift clause accordingly. Alternatively, run a matched control alongside: the same declaration with `correct_variation_discount: false` and the undiscounted `stay_ceiling` and horizon. Then the discount is the only difference.
- **R4, text (lines 12 and 27).** Replace "no decoded text" and "decodes no answer text" with what is true. The evaluator reads no answer text and writes no outcome audit. The native engine still writes each answer's decoded text (`content`, `content_bytes_hex`, `steps[].piece`, `steps[].piece_bytes_hex`) into `result.json`, which the runner copies into `own-traces/<id>/` and `pass-<p>/half0-traces/<id>/`. Alternatively, strip those fields at export.

Recommended, not required:
1. The fold check shows any discount of the in-sample directions costs reproducibility. If the seat wants a target whose parts are chosen by recurrence, Paper 3's own split-half test could decide what to keep, rather than right-answer variance. With a second GPU, the matched control (R3) and such a variant can run alongside this one.
2. State which reading of the kept gap's chance holds: C/G′, as in `max_passes`, or C/G, as in sigma and the gate.
3. Report the gain movement, which is discounted at every matrix (median kappa_L 0.47), in `failures_only`. The prediction is silent on it.
4. Use distinct names for Paper 3's σ "shared part" and this run's outside-U "shared part" in the records.

## Appendix A: Half-0 fold check (reviewer's script, reproduces the numbers above)

Run as `python3 -I fold_check.py <repo root>`. It reads only `turns.npy` of the 30 Half-0 answers in `wide-overlap/exported`.

```python
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1])
members = json.loads((ROOT / 'studies/04-round-2-overlap/runs/trace-overlap-complete-registered/members.json').read_text())['members']
correct = np.array([bool(m['correct']) for m in members])
half0 = np.zeros(len(members), bool)
for grp in (~correct, correct):
    half0[np.flatnonzero(grp)[::2]] = True
fit = [m for m, f in zip(members, half0) if f]
cf = np.array([bool(m['correct']) for m in fit])
fold = np.zeros(len(fit), bool)                      # the run's internal CV folds (8W+8C / 7W+7C)
for grp in (~cf, cf):
    fold[np.flatnonzero(grp)[::2]] = True
M70 = [3 * L + o for L in range(35) for o in (0, 1)]
EXP = ROOT / 'studies/04-round-2-overlap/runs/wide-overlap/exported'
T = np.zeros((len(fit), 70, 1536))
for i, m in enumerate(fit):
    t = np.load(EXP / m['id'] / 'turns.npy', mmap_mode='r')
    T[i] = np.asarray(t[:, M70, :], dtype=np.float64).mean(0)

def disc(C, g, per_mean=False):                      # discount_correct_variation, optionally lambda/n
    E = C - C.mean(0); _, S, Vt = np.linalg.svd(E, full_matrices=False)
    k = S > S.max() * max(E.shape) * np.finfo(float).eps
    U = Vt[k]; lam = S[k] ** 2 / C.shape[0] / (C.shape[0] if per_mean else 1); a = U @ g
    return g - U.T @ ((1 - a * a / (a * a + lam)) * a), U
cos = lambda a, b: float(a @ b / np.sqrt((a @ a) * (b @ b)))

for A, B, tag in ((fold, ~fold, 'A->B'), (~fold, fold, 'B->A')):
    r_s, r_d, c_w, c_k, c_kn, oos = [], [], [], [], [], []
    for k in range(1, 70):
        CA, WA, CB, WB = T[A & cf, k], T[A & ~cf, k], T[B & cf, k], T[B & ~cf, k]
        gA, gB = CA.mean(0) - WA.mean(0), CB.mean(0) - WB.mean(0)
        kA, UA = disc(CA, gA); kB, _ = disc(CB, gB)
        dA = UA.T @ (UA @ gA); sA = gA - dA
        r_s.append(sA @ gB / (sA @ sA)); r_d.append(dA @ gB / (dA @ dA))
        c_w.append(cos(gA, gB)); c_k.append(cos(kA, kB))
        c_kn.append(cos(disc(CA, gA, True)[0], disc(CB, gB, True)[0]))
        EB = CB - CB.mean(0); oos.append(((EB @ UA.T) ** 2).sum() / (EB ** 2).sum())
    print(tag, 'reproduced shared %.4f disagreeing %.4f | fold cos whole %.4f kappa %.4f kappa(lambda/n) %.4f | out-of-fold spread in U %.4f'
          % tuple(np.median(v) for v in (r_s, r_d, c_w, c_k, c_kn, oos)))
```

Output at review time:
- **A→B:** reproduced shared 0.8168, disagreeing 0.8393; fold cosine whole 0.6939, kappa 0.5746, kappa(λ/n) 0.6598; out-of-fold spread in U 0.3388.
- **B→A:** reproduced shared 0.5118, disagreeing 0.8441; out-of-fold spread in U 0.3331. The fold cosines are symmetric.
- **Per-matrix counts** come from the same per-matrix quantities, which this script does not print (two earlier versions of it did): kappa beats the whole gap at 1 of 69 matrices, kappa(λ/n) at 4 of 69, and shared beats disagreeing (A→B) at 35 of 69.

The independent J_nat(Stock) recomputation used the same Half-0 loading plus `norms.npy` log-gain means. It applies Paper 3's Eq. 2 and Eq. 3 per matrix, with σ_T at 0a set to 0, and evaluates at Stock the residual −σ·kept normalized by C. It gives the numbers in "What I ran".
