# Track V — measurement and reproduction

This is a retrospective, CPU-only development analysis, not another model
run or a checkpoint proposal. [Initial declaration](declaration.json) •
[post-factorial question](boundary-plan.md) • [interpretation](README.md) •
[compact tables](result.json). No new model, training examples, generation,
native evaluation, holdout reading, or edits in the run directory.

## What is frozen

[Actual training seal](../../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher/result.json);
[original model reference](../../../studies/04-round-2-overlap/runs/receiver-state-function/models.json).
The [inventory](inventory.json) contains file identities, sizes, per-tensor
types, shapes and payload digests, scope, entry counts and fitting IDs. Each
file was hashed end to end, with stat identity checked before and after.
Reopens check the recorded size, timestamp, device and inode, **not** a second
full hash. Files are memory mapped read-only; no hybrid file exists.

| Pack | Observed whole-file SHA-256 |
|---|---|
| Stock | `6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c` |
| Selected Pass 2 | `5f330bcdc13a4f007dfc49f40dc96481f9006bcc24357741ac56bd1c7aa764ed` |
| Final Pass 4 | `614e5506b02e6b7bd4bc3fb913a6ac07dab18e62a28445d9f3899e075b47f67a` |

[panel5.py](panel5.py) checks original panel ordering, IDs, positions and
earlier source receipts before emitting [panel.json](panel.json). Physics
contains [Track IV's original histories](../2026-12-12-track4-physics-conditioning-gate/panel.json)
only, in original order. The last input precedes the operation; a friction
history retains the historical intervening computation, **not** a continuation
sampled from a new downhill choice. The [energy boundaries](../2026-12-12-track4-physics-conditioning-gate/closure.py)
are the last two completed quantities (kinetic and potential before descent,
potential and bottom before friction). Nine paired roles plus 087 downhill.
The exact fitting-ID intersection with the recorded Half-0 index is 095,
two rows. Lack of an ID match is not proof of statistical independence.
No data from the closed two-property challenge, native post-run panel, unseen
half, or reserved cohort were used.

Four single-property families follow [the original presentation](../../../studies/04-round-2-overlap/runs/next-address-relay/protocol.md).
Each has 32 rows in binary order i,u,o,v,j: fact order, binding, rule order,
rule-to-action map, requested person. North and South are the middle two sets.
The four joint-preference contexts 1000, 1001, 1011, 1100 are fixed by the
[prior Stock comparison](../2026-12-12-track3-downstream-rule-composition/panel.json),
not by the revised outcomes. All 16 pairs in each family remain in the tables.

## Internal calculations

[Replay](replay5.py) uses the existing [prefix and layer arithmetic](../2026-12-12-track2-equivariant-relay-probe/graph.py):
actual BF16 entries expanded to FP32, Stock gains and side path, normalized
queries and keys, rotary positions, attention scale 1, FP16-rounded K/V,
causal attention, exact GELU formula and actual per-block scale. No generated
histories. There are 3,695 distinct physics and 1,756 symbolic causal prefixes.
All histories fit the 512-position window. Through 13 use full causal rows.
Form bank 14 **before** retaining endpoint residuals only. Blocks 15–34
reuse one of banks 13 and 14; the side signal still uses the recipient's own
input. Rebuild both banks for each early variant. The suffix uses
x′ = scale · (z + side(z)), z = x + a + f, f = FFN(x+a).
The replay does not read output scores, grade cases or select interventions.

[Factorial key and controls](factorial.json): decimal mask with additive bits
1/2 early O/F (0–19), 4/8 middle O/F (20–26), 16/32 late O/F (27–34).
O is attention output only; F is feed-forward down only. O0 is always Stock.
One bit selects the corresponding **stored** Pass 2 matrix, not a rescaled
delta. Names in the design denote eligible sites, not evidence of a payload
change. 0/63 = Stock/Pass 2; 21/42 = O only/F only (mask 21 is not O21).
`add21`, `add24`, `addboth` insert specific O maps on Stock.
`drop21`, `drop24`, `dropboth` restore them to Stock on Pass 2.
`current` is the complete Pass 4 model. Grouping by shared prefix and then
middle choice leaves each condition's matrix batch shape unchanged.
Checks include bit-exact endpoint O0 writes for every prefix, full Q24 scores
against the independent forward route, no earlier write change from a
later-only switch, and unchanged gaps from O24 at fixed incoming state.
The stored training `control_0a_turn` diagnostic of 1e−6 in Passes 2 and 4
is not relabeled as zero; these checks compare bytes and same-input CPU writes.

[Route experiment](routes5.py) uses each checkpoint's own
Stock, Pass 2 or Pass 4
frame. A swap at fixed probabilities p changes a head mixture by
(pⱼ−pₖ)(Vₖ−Vⱼ). It does not exchange keys or prompts. Recompute O,
normalization and all downstream transformations. In joint swaps, 24 reads
with its **live** new query after 21. Slots coincide by role; the banks differ.
Each of 21 head 6, 24 head 3, each complement, each whole reader and both
whole readers gets four conditions: live, hold FFNs 20–26, hold attention
25–34, or hold FFNs 29–33. Holds replace branch **outputs**, not weights;
use the same model's natural writes for a swap. Separate `cross` conditions
replace the unperturbed model's indicated writes with the other model's,
on the same history, between Stock and Pass 2. Every model's self replay
reproduces each archived branch and endpoint exactly. [Doses](routes.json)
record changes before and after O for the live exchanges.

[Boundary follow-up](boundary5.py): only after seeing the factorial. For
backgrounds 0, 2, 60, 62, compare early O absent and present. Within each
background mask the independently sourced bits are 1 = incoming residual
at 20, 2 = entire local K/V, 4 = entire global K/V. Both 0 and 7 are
coherent. Physics only: 8 puts the on-condition middle FFN writes in the
off-condition, 9 does the reverse. Non-switched maps and side inputs stay
fixed. Mixed states need not arise in a natural model. All coherent corners
must reproduce their original endpoints and, for symbolic inputs, Q24 gaps.

## Accounting and external readout

The [Lean identities](Slices.lean) have 11 kernel receipts;
only propext, Classical.choice and Quot.sound. These identities concern
exact rational finite differences, not the validity of a model approximation.
For any observable y and two switches, the interaction is
y₁₁−y₁₀−y₀₁+y₀₀. This is also (full minus restored) minus
(inserted minus Stock). Positive removal columns denote **presence**
on the edited background. [Analysis](analyze5.py) applies differencing
along each of the six axes, retaining the entire subset expansion and
its inverse error, and separately groups the masks into three windows and
two families. Norms are Euclidean over original coordinates, never additive
effect shares. No threshold, fit, rank cutoff or claim of probability.

[Primary readout](external5.py) and [follow-up readout](boundary_read.py)
run **after** state capture. The tied, unchanged embedding table is streamed
over all 262,144 rows for an unrestricted first decision. The margin is a
separate float64 projection of the normalized final vector onto the difference
of two rows: plus minus minus for physics (900, 753), east minus west for
compass (42147, 10958). A different winning row stays a different choice.
The monotone softcap leaves ordering invariant; for native comparisons apply
30 tanh(logit / 30) to **each** physics logit before differencing. Historical
[compass IDs](../2026-12-12-track3-downstream-rule-composition/methods.md)
and [native physics fields](../2026-12-12-track4-physics-conditioning-gate/observed.json)
are external checks, not inputs to the internal paths.

For the final residual y, D(y) = sqrt(mean(y²) + ε), w = difference of
the two embedding rows multiplied by the final gain. A tracked subtotal
g sums the actual writes through every remaining scale including their own.
The carried x20, middle FFNs, FFNs 29–33 and attention 25–34 are **selected**
subtotals; they omit other writes and the side path. The fixed comparison is
w·(g₁−g₀)/D(y₀); the moving comparison is w·g₁/D(y₁)−w·g₀/D(y₀).
The whole-state calculation g=y checks the projection against the actual
normalized endpoint, not a sum of the four incomplete subtotals.
The fixed calculation is an accounting convention, not a changed model.
A positive denominator alone cannot reverse a choice. Report d, f,
(d+f)/2 and d−f, and their changes. No downstream trajectory is inferred
from the correct first sign.

For address preference G, sum the eight raw Q24 first-minus-second printed
rule scores. At fixed i,o,v, B = (−1)^o (G₀₀−G₀₁−G₁₀+G₁₁)/4,
subscripts u,j. [The original contrast reader](../2026-12-12-track2-equivariant-relay-probe/crossing.py)
also takes the half difference of the request effect across **fact order**
at fixed u,o,v as a presentation control. Report cue, common bias, actual
paired preferences and the eight B and order values per family. A positive
B need not imply both correct requests. For the compass label pairs in the
original left/right order, center is (mᵣ+mₗ)/2 and slope is mᵣ−mₗ.
Right means east for North, west for South. A non-east/west winner cannot
be inferred from these two scores. Compare choices directly.

## Data and execution

- Physics, symbolic and route
  arrays are ordered by their phase labels, then panel rows. The first two
  contain the endpoint x; physics includes scaled subtotals; route subtotals
  are *changes* from the same model. Symbolic gap arrays keep all eight heads.
  [All scores](external.json) use the same labels. Detailed contrast tables
  include calibrated errors, complete interaction terms, every pair, gain,
  loss and control; [follow-up tables](boundary-effects.json) refer to the
  [boundary order](boundary.json), physics and
  symbolic endpoints.
- Run in an empty **output** copy at this repository depth, preserving all
  historical inputs and source hashes; records are created exclusively.
  Use the isolated CPU Python with torch 2.9.0+cpu and NumPy 2.5.5, no
  bytecode, nice 10, OMP/MKL 4, OpenBLAS 1, pinned Lean 4.36.0 single-threaded.
  Run the [project verifier](../../../code/signal-trace/pipeline/research_guard/verify_round2.py)
  before each invocation. Compile Slices.lean and keep the printed axioms.
  Execute inventory → battery → panel5 → replay5 → routes5 → external5 →
  analyze5 → boundary5 → boundary_read → assemble5. The four test modules
  check selection, exchanges, paired accounting and boundary sourcing.
  Local Recorder stages use the [shared setup](study5.py); no live trainer,
  MLflow delivery or network operation is implied. Hashes below identify this
  measurement, not a promise of identical run times or process metadata.

## Version and artifact ledger

The manifests contain the full input digests (including historical comparisons and numerical archives); adjacent event logs identify their Recorder scope. Direct sources below are the union named in those records, not a claim to hash an entire interpreter or every transitive module. The verifier and final result digests are close-time measurements. All paths in the digest list are repository-relative.

Stage | Manifest SHA-256 | Recorder
---|---|---
[assembly](assembly-bindings.json) | `cd61ef2038d0d6dc4e99a09718e1adbccc11eb298d451449903ae0490d587816` | events
[battery](battery-bindings.json) | `14c257960d82792bce29dfd1a5cc98a0cba9795a14dc90bb16d37f1f64978ba5` | events
[boundary](boundary-bindings.json) | `31639800637cee336b4eb2bc37f28553dc212947ed024b5896163bac13ffa274` | events
[boundary-read](boundary-read-bindings.json) | `16e034ebd70f5b9a05814a9276397136bc05cc03894390254d03ca2e96ce55af` | events
[contrasts](contrasts-bindings.json) | `2295a88dfae7d191e9f92f566684cb5e9602fb7219b0796a83c40b2b95ab2c8f` | events
[external](external-bindings.json) | `4d3c391a27bdfe8234bb2fd8fa4acf7f1f633c5820c6bf5f46b94a68059c5bbb` | events
[factorial](factorial-bindings.json) | `911c2d32096de9cdf022a741f43420c75bd0ac74fa61610153be7c475dd1c361` | events
[inventory](inventory-bindings.json) | `28ff62fb024a0decafc1ecd657b7afb192a002356bbdc8574bac7d3387ae4412` | events
[panel](panel-bindings.json) | `cc5e0b697a63350ae616b4cc991e9e72684e5f06badb6583ddef7cc9eb830cea` | events
[routes](routes-bindings.json) | `cd6659aed75866ecd720c8ad2c527fda25cd5e62815de1d47cb6959ff3ac6883` | events

```text
0ace65e3f78322a5a52aa21ce515fe2624f4e6d30156934ea51315a8db2a6ffa  code/signal-trace/pipeline/native_records/run_declaration.py
ee44e63a8db720e22541724bd30b431879de20bc735ef78eb6525923559be991  code/signal-trace/pipeline/observability/recorder.py
a7454270238a97fabbfd3648f17fdfbe66d077e6c9d7e237d3d739de9d499cd8  code/signal-trace/pipeline/research_guard/verify_round2.py
62dc15e5c0dccff5ed37db22b3772c3a91242a1d96804a03059c0bf6ff45b3ec  code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py
d0ea743200e19d7ef0a4c969edcc4a6dba8e3656a790b217e3bdc7b31170718e  dependencies/llama.cpp-f089c9c/gguf-py/gguf/gguf_reader.py
8e19e703e3c0a7cfa54777a148108eccdbc670c690731aeb3448c2d21e4f7230  dependencies/llama.cpp-f089c9c/src/models/gemma4.cpp
2d3839f64200ef5605622df90dc31024867b705578daf89acb20ff3b39aeb47c  records/development/2026-12-02-frozen-panel-relationships/read_panel.py
21fe0ec1d7df0f9df591f2c3d43cf5886e28f34df00035c8fb6d40c68608e50e  records/development/2026-12-12-track2-equivariant-relay-probe/crossing.py
fac91c4048d2a950407b9fc43c3eb63cbc294722c3651edc3e97d3a4f490d1e8  records/development/2026-12-12-track2-equivariant-relay-probe/graph.py
db141e4eaba876f1f26426a055dde9cf34d6edf4504f8380d8c35639d40f85f7  records/development/2026-12-12-track2-equivariant-relay-probe/record.py
b1a582ef838d1ccca61d5ed17abfdc2561ae203aff95e7b82aa5d5ba0a2c27e5  records/development/2026-12-12-track4-physics-conditioning-gate/closure.py
20c06b942082f469eedf3acd5d2563cedd9e4071e7ad2a392500ee0a669df94e  records/development/2026-12-12-track4-physics-conditioning-gate/evidence.py
8ac3ebf9103f4973787ad1a5fc0991bd2dd76d61d02a25bf8370c7b3fc3519b8  records/development/2026-12-12-track4-physics-conditioning-gate/exchange.py
121229d91a795e9c0cf7aa4e578a578d7988fa189e460719595f099d07ac6d38  records/development/2026-12-12-track4-physics-conditioning-gate/paths.py
3ca3360f7357a5be7ac1cd596f0dfd1ed7e44d0ba437b9bd9699732211539349  records/development/2026-12-12-track4-physics-conditioning-gate/physics.py
31f0ca18bf960a663d220b5c0284bb6f792d5d8f0fe5f8d62a6f76df87262bf1  records/development/2026-12-12-track4-physics-conditioning-gate/terminal.py
2035d1990a3192ede9e39926b7809b051ce6686669ae45e038d9c68611acc47e  records/development/2026-12-12-track5-sealed-69core-attribution/Slices.lean
18b0e86fe738bcd679d76e8b1c315fd9222eaa3f1f4eb6e88d89230bb52b45f7  records/development/2026-12-12-track5-sealed-69core-attribution/analyze5.py
541fd6778f3de3ab52d7cbd5ab94f1ea7daf3269ca848a64b87cf7340a8938b9  records/development/2026-12-12-track5-sealed-69core-attribution/assemble5.py
942f3c0000352b4b929a6d5c8d52427ba9991f3326a2a76b4eaac36e43e3a5ce  records/development/2026-12-12-track5-sealed-69core-attribution/battery.py
4fe3f743856894c80101e1d8882e2076601c69f13dbca12ecba7e379b7f3821a  records/development/2026-12-12-track5-sealed-69core-attribution/boundary-plan.md
57bf5ffb3124e9297a3879dcf8c75c456f5574cdd4ecf8c1a7290795cc0fd07b  records/development/2026-12-12-track5-sealed-69core-attribution/boundary5.py
94fbe4837e7b4e646f1d0ae557f7fd35eb73ab84760703fc3f32a20b34b65c70  records/development/2026-12-12-track5-sealed-69core-attribution/boundary_read.py
d56c91f93a235ac929c219ce43703472175f47f8f92174032bc155d1c8c97c83  records/development/2026-12-12-track5-sealed-69core-attribution/declaration.json
045c5797252df477c1a7917c1d4d10f923e223e0fa9fa6f3b599e15ef5156e69  records/development/2026-12-12-track5-sealed-69core-attribution/external5.py
6866d3e1769714843b8836df914fc9c9b0cc2800837eac637a3237a4b3959cd8  records/development/2026-12-12-track5-sealed-69core-attribution/inventory.py
857393a87ad3c36cb3685cecdce8c987e6a95812f4daa74dd5f44caf9d224a92  records/development/2026-12-12-track5-sealed-69core-attribution/panel5.py
30fbfff1370275548dc23b014dc3c883305e7739bac367e1c685287730adb3de  records/development/2026-12-12-track5-sealed-69core-attribution/proof.txt
95e1b8778aa3bad2f5b49b4bcc1cd4d60ab2eeceae82b8b3b2853f6e5a0b49a8  records/development/2026-12-12-track5-sealed-69core-attribution/replay5.py
07dc43c8d818095ee0550fe0d71dc9cfeff17e5a08c43197f2e1e1959d5bf172  records/development/2026-12-12-track5-sealed-69core-attribution/result.json
8af92eb646b821b9943b1b8a363717dd428e9b7cd3116549f161c9035c4b6577  records/development/2026-12-12-track5-sealed-69core-attribution/routes5.py
28cb6a2aac52fae1d8cf1795af2424adc4c2bd2018d327c37ed6b26e48d1f78e  records/development/2026-12-12-track5-sealed-69core-attribution/study5.py
1e1490aac50d0475f0334a4459b1e830c97767e61e9065fd2e6c9560507a141d  records/development/2026-12-12-track5-sealed-69core-attribution/test_analysis.py
e8b1460d72c9b6932ff4e8cc300a76ebc6923af62a1fb87267c15a84dde79046  records/development/2026-12-12-track5-sealed-69core-attribution/test_boundary.py
266be12fb7757a48b39bb524fa2b03a13533950cbc3bc24d4fbf797b4627f952  records/development/2026-12-12-track5-sealed-69core-attribution/test_routes.py
ea0e31214e3c5d0a8f51d62403e5339834e3f6b4157ac3611af853f717dde520  records/development/2026-12-12-track5-sealed-69core-attribution/test_slices.py
cbd533e10230a04902bb6938e6090e9379ab7c551f85a312dfce94be50f78b8b  studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher/declaration.json
e762121ab3f5652167405c7a73bf5dd6c50028cf57155892822dc9a8aaa65102  studies/04-round-2-overlap/runs/receiver-state-function/declaration.json
fe63513f2a75809f1c4bce0234d621065b118a61c05f59505d2f8d43a6b5d3f7  studies/04-round-2-overlap/runs/receiver-state-function/readback.py
20399fbb58436b8ed228748d0c760315ed82f084102a00746d0ac96d9de2ce8a  studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/replay.py
```

## Close checks

- The project verifier reported no drift. The four focused suites first
  failed on missing implementation imports, then passed (2 + 2 + 3 + 1 tests).
  The 11 statements in the proof receipt use only the stated standard axioms.
  All 10 Recorder sessions closed FINISHED. All 290 input references agreed;
  82 distinct paths including the close-time ledger matched their SHA-256s.
- Parsed 15 Python sources and 21 JSON files, checked 163 finite numerical
  arrays and 82 local links. Reconciled the recorded choices against the
  row tables: 3,876 conditional physics and 6,592 compass decisions, including
  controls and the follow-up. Recomputed all 3,296 B entries and as many
  order controls from their four raw corners. None of these counts represents
  independent examples.
- An extra check that added the stored interaction terms in ordinary
  sequential floating-point order failed an exact equality on a compass
  margin (4.066425284843817 versus 4.066425284843818). Across the whole
  table the largest such discrepancy was 1.77636e−15, with no sign change.
  Summing the **same recorded binary values** as exact rationals reproduced
  all 1,216 physics, 2,048 B and 4,096 compass entries exactly; so did
  compensated summation and the original inverse transform. No recorded
  number or acceptance tolerance was changed.
- The initial inventory took 110.2 s, battery 55.1 s, factorial 202.9 s,
  route interventions 73.7 s, external first read 27.3 s and follow-up
  internal crossing 121.8 s. Peak RSS including file-backed mappings was
  20.1 GiB in the payload census, 11.1 GiB in the factorial, 9.9 GiB in
  the boundary crossing. The private packs, receipts and pinned kernel
  were local. No accelerator, bucket operation or publication was used.
