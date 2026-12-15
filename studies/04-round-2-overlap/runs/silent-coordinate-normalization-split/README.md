# What coordinate 1207 controls when its two paths are separated

**Stock Gemma 4 E2B · FFN20 · December 2, 2026 · CPU counterfactuals on archived activations.** No training, parameter changes, GPU interventions, generation, or answer scoring.

Coordinate 1207 regulates the size of the **other 1,535 FFN outputs**. Its own small write is a different signal: weak where the block emits it, much more visible where the next attention block reads it. The large change in branch size does **not** mean this coordinate supplies the direction of the model’s response to a deeper descent.

## The two paths, varied independently

Eight frozen Stock prompt endpoints: four physical configurations, each in two wordings. The untouched physical operands and prompt histories are identical across interventions on a given endpoint. The baseline is the native FFN20 write at the last consumed prompt position; subsequent computations are local CPU replays from that boundary.

| Intervention at 1207 | Other 1,535 FFN writes | Rotation after adding the FFN write to the incoming residual | Rotation at the next block’s normalized attention input |
|---|---:|---:|---:|
| Remove its squared term from the denominator; **keep its emitted value fixed** | +14.88% to +15.36% | 4.266–4.379° | 4.729–4.825° |
| Double its **squared term**; keep its emitted value fixed | −10.50% to −10.28% | 3.440–3.507° | 3.456–3.524° |
| Keep the denominator fixed; **mute only its emitted value** | No change | 0.0264–0.0267° | 0.575–0.583° |
| Keep the denominator fixed; reverse its emitted sign | No change | 0.0529–0.0535° | 1.151–1.166° |

The first and third rows are not the same ablation: the often-used operation “zero this raw coordinate” would change both paths. The control interventions had zero measured leakage between the two paths at the manipulated branch. Removing both gave exactly the sum of the two branch displacements in the stored calculation. Across the 107 common suffix positions of each prompt, rather than only the final position, removing the denominator term multiplied the other writes by **1.069–1.392**. These are linked positions, not independent samples.

The denominator-only removal caused **267–270 times** the Euclidean displacement of muting only the direct write at the first merge. At the next normalized read it was **9.17–9.30 times**, still dominant but no longer separated by two orders of magnitude. A pure rescaling of the entire merged residual to match the denominator intervention’s norm produced only **1.03–1.06%** relative change at the next read, versus **9.24–9.42%** for the actual intervention. Changing the size of one branch relative to the incoming stream changes the *direction* seen downstream.

**Same-block comparison.** At coordinate 195, which writes loudly as well as participating in the denominator, muting the direct write rotated the merge **33.86–34.22°**, versus **6.11–6.26°** for removing its denominator term. The assay does not mechanically rank the denominator first.

## What happened at the scale of an actual change in depth?

A normalized share can rise merely because other coordinates shrink. I therefore swapped the **reconstructed absolute raw square** from the 2 m prompt into the matching 1 m denominator, holding all other terms and the local emitted value fixed. I also made the reverse swap on the 2 m background. The symmetric estimate below is the mean of the two changes oriented 1→2 m. The two backgrounds are retained separately in [measurements.json](measurements.json).

| Wording, speed | Raw square at 1207: change with depth | Observed change in FFN write mean square | Isolated denominator contribution | Fraction of observed change |
|---|---:|---:|---:|---:|
| Channel, 5 m/s | +1.27% | −0.01863 | −0.02081 | 112% |
| Channel, 7 m/s | +1.62% | −0.02048 | −0.02663 | 130% |
| Reordered, 5 m/s | +2.34% | −0.04543 | −0.03853 | 85% |
| Reordered, 7 m/s | +1.81% | −0.03501 | −0.02999 | 86% |

Units in the middle columns are internal squared amplitude per residual dimension, **not physical joules**. More than 100% is possible: other changes offset part of the decrease in the two channel pairs. The direct emitted-coordinate term was less than one millionth of the observed decrease in absolute proportion on each depth edge, and of the opposite sign. On the four speed edges the denominator path also acted; its contribution ranged from 46% to 119% of the observed change. This was not a depth-specific detector.

The [previous reading](../../../../records/development/2026-12-02-frozen-panel-relationships/ffn20-weights-read.md) attributed 83–93% of the fall to **redistribution of normalized share**. Forcing that share to the donor value reproduces essentially those percentages. Swapping the raw square is a different question and gives the different values above. The raw square was reconstructed, not recorded; the precision comparison below matters here.

**Scale and direction separate.** On the 1 m background, the realistic raw-square swaps reduced the other 1,535 writes by only **0.15–0.28%**. Yet that small coordinated change accounted for much of the measured drop in mean square. Its displacement projected onto the *actual 1→2 m change in normalized FFN turn* by at most **0.55% of that turn change**, over both swap directions in the BF16-operand replay. This is a signed projection, not a fraction of squared variance. Even taking the denominator term out altogether at both physical endpoints preserved the direction of the original depth-response vector (cosines **0.995–0.997**), although its length increased **6.4–7.3%**. This distinction is why the scalar percentages are not evidence that one coordinate represents the operation.

## Why “silent” is local, not permanent

Muting 1207’s write moved the residual by about **0.027°** immediately after the FFN and still by about **0.027°** after block 20’s per-layer embedding branch. Most of the angular magnification came at the next *learned read*: block 20’s post-FFN multiplier for this coordinate is **0.0029602**, while block 21’s attention-input multiplier is **85**, the tenth highest, versus a median of **2.992**. Dividing by a common positive RMS cannot change a direction; applying unequal learned multipliers can. More than **99.94%** of the squared change at that next read lay on 1207 itself in both arithmetic readings. Coordinate 195 showed the opposite ordering of write and read gains (3.171875 and 1.28125, respectively).

The paths are independent at the branch by construction, but **not exactly additive downstream**. With 1207 removed from the denominator, the next-read displacement caused by muting its direct write retained about **92%** of its original length and nearly the same direction (cosine above **0.9997**). This is a measured local interaction, not a claim that the model has two separate semantic channels. [Post-hoc read-through](read-through.json) · [source](read_through.py).

## What was computed, and how firmly is it known?

Write `z` for the pre-normalization down-projection vector, `w=1536`, `γ` for the learned per-coordinate gain, `h` for the incoming residual, and `b` for the archived FFN write (outgoing minus incoming at the native residual add). For coordinate `j`:

- `b_i = γ_i z_i / sqrt(Σ z²/w + ε)`.
- Its epsilon-inclusive denominator fraction is `s = z_j²/(Σ z²+wε) = (b_j/γ_j)²/w`. Unlike an absolute raw square, this is recoverable from the recorded boundaries and weights.
- Multiply the squared denominator term by `a`, and independently set its final emitted scalar to `v`. For every `i ≠ j`, `b'_i = b_i / sqrt(1+(a−1)s)`; `b'_j=v`. Add only the resulting difference to the native merged vector. A doubled term means twice the **square**, not twice the pre-normalization amplitude. The no-op reproduces the stored boundary exactly.
- For raw-square swaps, define `E(A,u)` as the mean squared write of the *other* coordinates in receiver A, with denominator square `u`. The two-background contribution is `[E(A,uB)−E(A,uA)+E(B,uB)−E(B,uA)]/2`. The emitted j contribution is separate. No percentage is clipped. [Three kernel-checked algebraic identities](Split.lean) cover the squared-denominator ratio, branch independence and symmetric accounting. They do not establish any empirical effect.
- The recorded graph contained the two FFN boundaries, **not** the absolute pre-RMS projection, the perturbed next-block read, or an answer under intervention. Absolute swaps therefore use CPU-reconstructed raw values. The replay with BF16-rounded operands at the three FFN weight multiplies matched the native **operand response vectors** to **0.27–1.63% relative error** (cosines 0.99987–0.999996 across all eight depth and speed edges). Using unrounded FP64 operands gave 9.76–29.48% error. The four raw-swap percentages with that alternate calculation were **119%, 108%, 82%, 87%**, in table order: it preserves the principal result, not each exact percentage. Downstream numbers are predictions through block 20’s per-layer gate/projection, residual add, layer scale, and block 21’s attention input normalization. Their large/small ordering survives a separate BF16-operand downstream sensitivity check. **No perturbed native inference or later attention was run.**
- The original 32 archive members (four files × eight Stock captures), the Stock GGUF SHA-256 and the source bindings are recorded in [measurements.json](measurements.json) and [declaration.json](declaration.json). No recorded text was used for scoring; the common last consumed input ID only reconstructs the unchanged per-layer embedding. These are four physical tuples in two wordings, not a population-level validation.

**Interpretation:** This is a measured example of a coordinate doing two things at different scales: regulating a whole branch through a shared denominator, and leaving a small direct signal that a later gain can selectively amplify. It does not show what the model would answer, that either path is necessary for arithmetic, or that either should be made into a repair objective.

## Reproduction

The [primary replay](replay.py) reads only Stock, the eight verified captures selected from [the frozen panel](../frozen-energy-generalization/paired-outcomes.json), and its bound local readers. The public weight pack is opened read-only. Use a fresh output directory, a previously restored archive root, and a trusted gguf-py source directory. Primary operation events are local in observability/events.jsonl.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I -B studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/replay.py "$MEMBERS" "$GGUF_PY" "$OUT"
```

```bash
python3 -I -B studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/summarize.py "$OUT"
```

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I -B studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/read_through.py "$MEMBERS" "$GGUF_PY" "$OUT/read-through.json"
```
