# Why the narrow-spread simulator stopped

The original synthetic review recorded a two-revision stop and checked that it was **not** reported as trace approximation. It did not diagnose the rejected proposals. This replay at `8186727c8` recovers the reported CPU result and distinguishes an unchanged installation from a limit of BF16 precision. No native model, cohort, held-out evaluation, or training code was changed or used.

## The original endpoint

With the original x86-64 PyTorch 2.10.0 environment and the committed `NARROW_COHORT`, the controller's spread-scaled mean distance went **356.773764 → 5.827169 → 5.827169**. Revision one wrote 1,021 BF16 values in four matrices. Revision two wrote none. The control matrix had zero loss. The four editable matrices stopped **before** the full-data fit: the two-fold cross-evaluation asks that a changed proposal improve the combined held-fold score both before and after rounding. This is a comparison of the sum across folds, not a requirement that each individual answer or fold improve.

| Block | Ridge settings tested | Changed a fold proposal | Better after rounding | Better before rounding | Wrong answers within resolution | Largest turn error / clean radius |
|---|---:|---:|---:|---:|---:|---:|
| 1a | 22 | 17 | 0 | 0 | 0/6 | 1.33 |
| 2a | 19 | 14 | 0 | 0 | 0/6 | 1.39 |
| 3a | 20 | 20 | 5 | 0 | 6/6 | 0.86 |
| 4a | 21 | 19 | 5 | 0 | 0/6 | 2.02 |

The gain errors were within clean spread for all six wrong answers in all four blocks. The remaining failures were in **direction**, and clean-trace preservation also failed. The ten candidates that improved the rounded cross-fold score were not ten installable repairs: none also lowered the unrounded cross-fold score. [Original replay](linux-original.json).

## A representable move still existed

We tested the 512 single-weight neighbors of the final 16×16 matrix (each of 256 values moved one representable BF16 value up or down). No other weight, reference, input, or tolerance changed. **72** of those neighbors lowered the data loss on each of the two fitting folds and on the full fitting set, evaluating the *same* candidate on all three. One moved row 12, column 10 from −0.216796875 to −0.2158203125. The full loss went **1.579902 → 1.569843**, and a fresh complete forward pass put the whole-model distance at **5.823425**, below **5.827169**. This did not restore preservation or resolve all the wrong traces. [BF16 witness](one-ulp-linux.json).

That rules out “no representable improving step exists” at the endpoint. It does not rule out an eventual floor, establish reachability of the clean reference, or validate coordinate search as a training method. The witness was selected using the fitting rows; it is an existence test, not out-of-sample evidence.

Two other checks narrow the interpretation:

- Restoring the simulator's planted defect-free weights on the original inputs gave a distance of **67.136857**, not zero. Removing the synthetic fault feature from the inputs as well gave **62.728410**, with the original Stock clean references, donor matches, and radii unchanged. The planted weights are **not** a known solution to this particular donor-matching problem.
- The private Mac reproduced the same stop at a slightly different numeric endpoint (5.830007). There the solver ranked by rounded score **before** testing admissibility: at 4a it rejected the top candidate even though another tried candidate passed both cross-fold conditions and the full BF16 write condition, changing one value. Whole distance would have moved to 5.829963. **This was not the cause of the original x86 stop**: no x86 trial met both conditions. [Mac replay](macos-arm64.json) · [Mac candidate and neighbor check](one-ulp-macos.json).

## Reproduction and scope

[replay.py](replay.py) reads the named fixture parameters from the committed test, observes unmodified solver returns, and retraces the final and counterfactual weights. With `code/signal-trace` from `8186727c8` on `PYTHONPATH`, run it without arguments for the revision records or with `--one-ulp` for the discrete-neighbor check. Only scalar results and counts are retained. The round-two verifier reported no drift. The November 29 native `34a` interruption was not replayed and is not diagnosed by these results.
