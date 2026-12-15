# Which quantity receives the height change?

**The drop and climb interventions replace exactly the same input ID with the same new ID. Only the location differs.** The “available” and “required” requests in turn differ in one ID, at the same position. This gives a crossed test: does the same stored change affect these two requests differently when nothing else about the recipient is allowed to change upstream?

Researcher-challenger · December 13, 2026 CT · Prospective, read-only development control. **No model replay or performance result.** This is a diagnostic of a specified receiver, not a training objective, an answer benchmark, or evidence of free-running execution.

[Machine protocol](protocol.json) · [16 fixed input rows](inputs.json) · [Arithmetic](PairedControl.lean) · [Motivation](../2026-12-13-track1b-polarity-audit/README.md)

## Four questions, not four unrelated examples

The template is the correct **Half 0** member `expanded-079-h1` of [Clean-60-v2](../../../studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json). Its `half` field is 0 despite its name. Among 15 fitted clean members it alone has both room for the adjacent higher drop and a positive initial kinetic energy minus loss smaller than one metre’s energy. This puts a decision boundary inside the square without using any model outcome. No Faraday, unseen, no-fit or reserved example supplies an input, label, reference or selection. No search through sealed material was made.

Keep the original mass 5 kg, speed 4 m/s, dissipation 24 J, gravity 10 m/s² and complete wording. Use the original 2 m drop as **both** starting heights (the source rise was 1 m). Change only the number after “descends” or “destination”. One metre is the adjacent spacing of both fitting axes. All four cells are derived controls, **not** four observed clean traces.

| Cell | Drop / rise (m) | Initial K (J) | Available A (J) | Required R (J) | A − R (J) |
|---|---:|---:|---:|---:|---:|
| 00 · base | 2 / 2 | 40 | 116 | 100 | +16 |
| 10 · drop only | 3 / 2 | 40 | 166 | 100 | +66 |
| 01 · rise only | 2 / 3 | 40 | 116 | 150 | −34 |
| 11 · both | 3 / 3 | 40 | 166 | 150 | +16 |

These are physical identities, **never replay inputs or grades**. Drop and rise separately add 50 J to different quantities. Only their difference has opposite signs. Joint variation should not erase the two distinct changes. Even an ideal binary decision would distinguish only one corner; nonadditivity in its representation is not necessarily a fault.

## Where to observe

Prepare once, then never ask the numerical path to find a word or decide what a model meant. The trusted input-only tokenizer encoded the original user text between the fixed chat delimiters and appended one independent assistant cue after the model-turn opener. Each cue starts from the same question, **not** the work generated for another cue. No cue contains an answer, intermediate value, sign instruction, or prior formula. These are elicited conditions, not assertions about spontaneous internal events.

| Receiver | Entire appended cue | Endpoint (zero-based, inclusive) | Interpretation |
|---|---|---:|---|
| K | `Initial kinetic energy =` | 176 | Anchor before the first quantity |
| A | `Available energy =` | 175 | Energy after the rough section, before climbing |
| R | `Required energy =` | 175 | Cost of the climb, not energy remaining at the top |
| V | `Verdict =` | 174 | Demand for a comparison, not an inline subtraction |

Rows are cell-major in the order above, then K, A, R, V. The common prompt is positions 0–172 inclusive. The only height changes are ID 236778 → 236800 at 28 (drop) and 58 (rise). A versus R differs only at 173; their last two inputs are identical. Every endpoint is 578. K and V have different cue lengths, so **do not** compare their raw levels to A/R as position-matched effects. The ID facts are preparation checks only. No textual position is used to align generated answers, identify a learned direction or judge a repair.

Feed each **entire** array as one causal prefix. Capture the final input position, not a generated token or a padded position. An observer that requires a one-step request consumes the supplied prefix once; discard its prediction, do not append it, and do not drop the final input as if it were a recorded answer. There are 596 distinct causal prefix nodes. Use the same row order, arithmetic and batching for every checkpoint.

## Immutable measurement

Use Stock, I-A P2 and P4, I-B P3 and P5, then I-C's originally selected and final seals as specified by its own result. The first five digests are fixed in the [protocol](protocol.json); only the pre-existing I-C declaration and selection rule were bound, not outcomes. If two sealed roles have one digest, measure once and retain both names. A missing file or seal remains missing. No other candidate, no choice by this diagnostic.

For each checkpoint and input capture every attention and feed-forward merge from 0a to 34f. Use the actual normalized branch output and incoming residual. For attention the pair is `inp_scaled` (or previous `l_out`) → `attn_out`; for feed-forward it is `attn_out` → `pe_in`. The embedding side write and output scale follow the latter merge; propagate them but do not substitute the final layer exit for the merge. See [label map](../../../code/signal-trace/pipeline/weight_edit/a2_pattern.py#L26), [MergeIO](../../../code/signal-trace/pipeline/weight_edit/io_influence_path.py#L72), [actual turn/gain](../../../code/signal-trace/pipeline/weight_edit/layerwise_harmony_path.py#L425).

For incoming h and merged y, take n(x) = max(‖x‖₂, 10⁻¹²) as in that implementation. Keep **both** T = y/n(y) − h/n(h) in all 1,536 coordinates and L = log n(y) − log n(h) in natural-log units. The logarithm is of vector norm, not squared norm. Keep the two raw norms and report any clamp. Do not subtract untransformed activations in place of MergeIO. Use the same FP32 state convention as the paired CPU reference, promote stored channels before FP64 differences. Keep T and L separate, not an arbitrary weighted score.

Use one execution backend for every comparison. The CPU intervention reference is [the layer graph](../2026-12-12-track2-equivariant-relay-probe/graph.py#L104) with [causal histories and bank reuse](../2026-12-12-track6-dna-transfer-and-climb-polarity/transport.py#L29): released BF16 operands, FP32 work, FP16-round-tripped K/V, actual positional transforms and causal masks, scaled dot product with scale 1. The old endpoint harness does **not** by itself emit this protocol: retain both merges at every depth and split banks as below. A native observation is a separate calibration, not an interchangeable donor.

## Isolate the same message at two receivers

At entry to block 20 every later attention reader uses an existing local bank from 13 or global bank from 14. Save three inputs **within one model** at that boundary:

- **X**: current endpoint residual entering 20a.
- **P**: both banks’ complete key/value rows for positions [0,173), including positions downstream of the changed height. A changed input can affect all later prompt rows. These rows precede every receiver cue.
- **S**: both banks’ remaining rows, from 173 through that receiver’s endpoint. They can already carry a contextualized interpretation of the question.

For each receiver, cross 00 with each of 10, 01 and 11. A three-bit code in **X P S** order selects a source independently: 0 takes that part from 00, 1 from the mate. Use all eight corners; copy the corresponding K **and** V rows from each of the two banks without re-rotating or renormalizing them. Preserve recipient positions, masks and endpoint side inputs; the last input is fixed. Recompute all queries, mixes, projections, feed-forward computations, side writes and scales from 20a onward. No replacement crosses checkpoints or receiver cues.

**010 is the primary isolation.** The recipient retains its base residual and cue memory. For a given mate, the incoming prompt bank substitution is identical at A and R because those rows predate either cue. Confirm the common-bank bytes agree across receivers first. 100 is residual alone, 001 is cue memory alone, 011 is both banks with base residual, 111 is the natural mate. Retain 101 and 110 as well: the dependence of a bank on the other inputs is evidence, not error. No artificial path has a single observed early history; its reported merges begin at 20a.

For each of the pairs (000,111) and (000,010), save the actual normalized feed-forward writes **before residual addition** at the endpoint of 20f…26f. In two extra replays, give each recipient the other path's seven saved writes, keeping the recipient's own other inputs. Donors are the *unclamped* corners, not successively recomputed hybrids. This exchanges activity, not parameters. If B and M are the base and changed corner, H is M with B's writes, and I is B with M's writes, report M−B, M−H, I−B and H−B at each downstream merge. Report (M−H)−(I−B) as interaction, not a percent mediated. The cleanest downstream reading starts at 27a, after the last held write. A changed MergeIO at a held site can arise from a changed incoming state even when its write is fixed.

Per checkpoint: 16 natural paths, 4 × 3 × 6 = 72 mixed paths, 4 × 3 × 2 × 2 = 48 write exchanges. Reuse coherent corners only after checking them. This is **136 distinct paths**, not 136 independent samples. At 70 natural and 30 post-boundary merges that is 4,720 endpoint pairs of T and L, 29,018,560 bytes in FP32 before norms, intervention states and receipts.

## Readout and interpretation

For **each** merge, checkpoint, path and channel separately let B,D,R,J denote its four values in order 00,10,01,11 for one receiver. R in this paragraph is the *rise-only cell*. For a crossed path the 00 reference is its coherent 000 outcome. For write exchanges the 00 reference is the self-exchange, which must reproduce that outcome.

- Keep **B** and all other levels. For the anchor receiver report its checkpoint-minus-Stock change in **each cell**, even if the height responses vanish. A fixed offset can hide in a perfect difference. Stock is a baseline, not a verified answer to these new questions. A flat K readout could equally be inert.
- Keep both drop edges (D−B, J−R), both rise edges (R−B, J−D), the joint change J−B and the interaction J−D−R+B. The interaction is a change in sensitivity, **not** the effect of increasing both. The upper minus lower parallel edge equals the interaction on either axis.
- The primary cross at A versus required is **G = (A₁₀ − A₀₁) − (R₁₀ − R₀₁)**. Here A and R label receivers. G removes an additive receiver offset and any additive input effect common to both. Use both the full and the prompt-bank-only 010 results, with V and K as distinct probes, never additional replicates. For every reported quantity retain its difference from the matching Stock quantity. The prompt bank is identical **between receivers within a checkpoint**, not assumed identical between checkpoints.
- Report the original vectors, each edge’s Euclidean norm and the Gram matrix of the four turn edges in the order above. For gain report the signed values as well as absolute magnitudes. The norms and Gram matrix survive a shared orthogonal coordinate change; coordinate differences require a shared basis. Neither tells whether a hidden vector points toward a correct answer. No dimension search, combined turn/gain metric, fitted direction, threshold, or layer picked by the outcome.

**Prediction.** At a role-selective receiver, the A turn should respond more to drop than rise and the R turn more to rise than drop. Report both edge backgrounds, not just an average. Inspect the corresponding gain responses independently; do not require gain and turn to agree. A nonzero G with the reverse ordering is interaction, not the predicted separation. Equal edge lengths can hide a directional distinction. A common nonzero height response at K deserves inspection; zero response is not proof of a correct kinetic calculation.

**What would distinguish explanations?**

| Observation | Supported reading | What it would not establish |
|---|---|---|
| A/R separation survives in 010 | The same stored prompt difference is used differently by the two receivers after block 19 | That a particular memory row is a gravity variable |
| Full response separates but 010 does not | Check 100, 001 and their combinations for an earlier residual, cue-memory or joint effect | That prompt banks are irrelevant |
| Holding the middle writes removes the later difference and importing them restores it | Those observed writes can carry the effect under that crossing | That changing the middle weights alone causes it |
| K shifts across checkpoints while all height contrasts agree | A difference-only comparison missed a level shift | Which operand, if any, is wrong |
| V distinguishes one cell but A and R do not separate | A decision or cue response is still possible | A working two-quantity computation |

The 10 versus 01 contrast is especially useful: both questions contain one 2 and one 3 in the two height slots, in opposite order. A count of the numbers alone cannot distinguish them. But position, recency or an interaction between the two cue words and the height slots still can. G does not remove such interactions. Also, G on the top and bottom edges is the same algebraic comparison, **not two confirmations**. All four cells are needed to see interaction and baseline drift. No answer is generated to assign a correct role to a trace. A separate correct reference would be necessary for a claim of repair.

## Execution boundary and receipts

This is a frozen input and analysis specification, **not a run declaration**. A future run must use project admission, sealed model receipts and Recorder, a separate output directory and a single measurement schedule. Bind the input-array, protocol, implementation and checkpoint hashes before looking at outputs. Keep fitting-side diagnostic data out of the solver and leave independent panels untouched. Store numerical arrays separately from case labels and human interpretation. No scorer, model decoding, vocabulary lookup, new loss, training step, or checkpoint veto belongs in this calculation.

Keep per-path provenance (model digest, cell, receiver, source bits, write donor, merge, channel), original checkpoint levels, control discrepancies, and absent paths. The 0a turn and gain must be unchanged **for identical inputs across checkpoints**, not across different problem cells. Check common P rows before swapping; compare both reconstructed corners with independent coherent endpoints under the same arithmetic, and compare held writes with their donors. Keep raw discrepancies, not a hand-chosen tolerance or a fabricated zero. If an identity fails, isolate that contrast from interpretation. These are checks on the instrument, not on training.

The only arithmetic assertions concern the 2 × 2 bookkeeping and physical example. [PairedControl.lean](PairedControl.lean) works coordinate by coordinate, including a three-source interaction identity and the two directions of write replacement. These extend the existing [response identities](../../../spec/lean/CapabilityRelationships.lean#L236) without changing the canonical solver or its specification. The equations do not prove receiver semantics, hardware agreement or any model outcome.

## Verification record

The repository verifier reported no drift. An initial remote shell quoting error prevented a compiler launch. On the first actual compile, the general identities passed but `decide` did not reduce rational inversion in the numerical witness. The corrected witness checks the same exact equality as 2K = mv² in integers. Lean 4.36.0 receipt: all 12 theorems passed, no admitted proofs; only the project's permitted axioms, none for the numerical witness. The compiler ran on the build machine with only the standalone arithmetic source, not a checkout or a checkpoint.

The input-only audit compared all 16 arrays, the 14 source bindings, and the intervention count. The fixed files are `inputs.json` (SHA-256 `3838972c5fbb3589a8cb218ca7a7b095e91e3d9d4bf05e36e984413846dc0b13`) and `protocol.json` (`9178764664c2193ea22dc251e8ced5a84d481948a8bf3cb72864729ad8354465`). The design is encoded as a Markdown article with an adjacent table and linked receipts; no separate visualizer or interactive surface was added.
