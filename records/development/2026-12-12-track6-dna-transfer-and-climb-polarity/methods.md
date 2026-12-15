# Track VI — what is measured

## Evidence boundaries

[Declaration](declaration.json) • [native records and corrections](sources.md)
• [frozen comparison points](contexts.md) • [CPU history protocol](natural-plan.md).
This retrospective development study does not fit, select, install or publish
a model. The calculations used CPUs only. Records are here; bulk natural
arrays are in the approved private archive.
The empirical questions are whether the early attention path changes
*both* gravity signs, whether those signs actually occurred in the recorded
losses, and whether a separately observed index gain can be localized to
the same path. These are different questions.

[Archive curation](curate.py) uses the explicit cross-domain subtree only
for the two revisions, with Stage 4B and 4C controls. The short string
task is a positional bookkeeping exercise. The original rendering and
inputs are fixed by the prior source. For these ten problems the removed
element precedes the tag. With original length n, one-based tag j and
extension length t, the reversed index is (n−1+t)−(j−1)+1 = n+t−j+1.
The two deletion effects cancel. Omitting just the tag shift gives one less.
Correct final digits do not establish what algorithm the model used.
The [exact identities](Roles.lean) have twelve kernel receipts.
They do not certify a floating-point run or a biological claim.

## Checkpoints and numerical path

Use [Track V's complete SHA and tensor receipts](../2026-12-12-track5-sealed-69core-attribution/inventory.json).
Originally the controller checked the declared whole digest and local
size, modification time, device and inode against those receipts. The
worker independently verified the file bytes before using its own file
identities. The tied output table, normalization, Q/K/V, gates, up maps,
position transforms, scales and per-layer side path are identical.
Only 44 of the 69 eligible output tensors differ from Stock in either pass.

| Model | SHA-256 |
|---|---|
| Stock | `6a737131362433969a148503c92ef28cf7cf80648ac8ec74af19413a331b575c` |
| Pass 2 | `5f330bcdc13a4f007dfc49f40dc96481f9006bcc24357741ac56bd1c7aa764ed` |
| Pass 4 | `614e5506b02e6b7bd4bc3fb913a6ac07dab18e62a28445d9f3899e075b47f67a` |

[External CPU capture](fresh.py) uses the [original prompt IDs](prompts.json),
batched full histories before the first continuation and then one position
at a time. It applies the existing [CPU arithmetic](../2026-12-12-track2-equivariant-relay-probe/graph.py)
to the model's own prior choices, not a reference answer. BF16 tables
expand to FP32; K/V are rounded to FP16 as previously. Use every vocabulary
row, greedy maximum with original end IDs 1, 106, 50 and the historical
external response budgets (1,792 physics, 1,408 index). These are limits
on the detached behavioral comparison, not training stops or filters.
New choices are not the archived GPU choices. [External reading](fresh_fields.py)
uses the original final-field conventions. A matching tail or length is
not a hash match for a complete history.

[Matched replay](transport.py) retains the original causal path for long
inputs. Each full-history row has one actual parent. The attention mask
allows 0 ≤ current−key < 512 in local layers and all prior positions plus
self in global layers, not a truncation of the input. All positions run
through 13; 14 constructs its full global bank before endpoint-only
processing. The two shared banks are recomputed separately for every
early combination. The independent endpoint inputs are X20, the two
banks, and unchanged side and position signals. Attention reads use the
matching live query. The code does not import outcome scorers, tokenize
or choose arms using results. Store full 1,536-D X20, exits of 26 and 34,
scaled middle and late FFN contributions, and 0a. Euclidean differences
are measured in original coordinates. No projection is fitted.

## Counterfactual design

Ordered mask bits: **1** early O, **2** early F, **4** middle O, **8** middle F,
**16** late O, **32** late F. Early 0–19 excludes O0, middle 20–26, late
27–34. O means attention output only; F means feed-forward down only.
Each bit swaps entire existing BF16 tensors to that pass, not a fraction
of a delta. No model file is made. Run the full 64 separately for each
revision. For group g and response y, report insertion y(g)−y(0),
presence y(63)−y(63 xor g), and every matched on-minus-off difference
over all settings of other groups (32 settings for a single bit). The
difference between presence and insertion is contextual interaction,
not additive attribution. Masks 21 and 42 select all O and F respectively;
`add24` and `drop24` are specific O24 comparisons.

For b=0 or 62, early O off and on correspond to b and b+1. `b.X`
takes X20 from on, K/V from off; `b.K` does the reverse. Post-19
weights and the history are identical within a background. `b.mid_on`
takes the observed FFN20–26 outputs from on into off. `b.mid_off`
takes them from off into on. Each result is relative to b in the path
tables. `full.mid_on/off` and `full.late_on/off` exchange middle
or late (FFN29–33) writes between masks 0 and 63, reported relative to
0. Unheld operations, including the side path and later attention,
remain live. These are artificial but matched states, not independent
natural trajectories. The two-sided controls distinguish a weight change
from what upstream changes make the same weights produce.

## Readouts

[Fixed events](contexts.py) are teacher-supplied comparisons. A separate
[external audit](read6.py) runs on frozen hidden states only. For each
event, use the unrestricted top row and also a paired raw margin
m = (embedding[a]−embedding[b])ᵀ output_norm(y) before the monotone
softcap. Signs use space-plus versus space-minus (900 vs 753) in the
controlled contexts, whereas real events use the actual spacing and
minus symbol. A positive change means *more addition preference*, not
a better uphill decision. The standalone product has no expected binary
sign. Digit comparisons stop immediately before the first differing digit;
a shared leading digit is supplied in both alternatives. Neither a digit
nor an isolated operator is an answer. At first divergences a and b are
the revised and original choices. If another row wins, retain it.
No output is used as a learning objective.

For a group subtotal, propagate its writes through all layer scales to
the endpoint and apply the corresponding endpoint's final denominator
and gain. This accounts for a direct contribution, not the total causal
effect of replacing the group. The entire-state projection checks the
readout numerically. [Paired comparisons](contrasts6.py) preserve
absolute levels, match roles by ID and compute changes in d−f, c−f
and d−c without treating histories, switches or checkpoints as independent.
No threshold, best-arm selection, significance test or missing-as-zero
coding is used.

## Coverage, reproduction and interruption

The controlled set has 198 comparisons at 194 [distinct input prefixes](fixed-ids.json).
[Events](fixed-events.json), [partitions](fixed-internal.json), all scores,
[decompositions](fixed-comparisons.json). The Pass 2 and
Pass 4 arrays follow mask then input row; X20 has
the four early settings. Stock corners were bit-identical between
revisions. Maximum independent whole-state projection errors: 3.20e−6,
3.97e−6.

[Original prompts](prompts.json) and CPU IDs for [Stock](fresh-stock.json),
[Pass 2](fresh-best.json), [Pass 4](fresh-current.json). The [field audit](fresh-fields.json)
matched native termination and requested fields on 13, 14 and 14 of 16
physics questions and 7, 8 and 8 of 10 index questions. Tails matched
on 11, 12 and 11 physics and 5, 7 and 6 index. Matching a fragment is
not replication of a native history.

The [natural inventory](natural-events.json) comprises 300 events on 232
[unique prefixes](natural-ids.json), 130 longer than 512 positions.
All matched the actual captured prompts and prior CPU decisions.
[Reviewed positions](reviewed.json) are zero-based generated indices.
[Curation](natural.py) distinguishes availability additions, reversed
operands, reference-frame arithmetic, signed losses and later revisions
from the primary d/f/c events. These are examined instances, not an
exhaustive parser. [First forks](forks.json) cover all 26 questions
against each revision.

The original sequence was [curation](curate.py), [CPU capture](fresh.py)
per model, and [field reading](fresh_fields.py). Separately the frozen
panel went through contexts, transport, external score reading and
comparisons. [Location review](locate.py) and [curation](natural.py)
preceded the natural-history panel. Lean used version 4.36.0. Both CPU
hosts used four OMP/MKL threads and one OpenBLAS thread.

The verifier reported no drift on completed launches. Five focused suites
first failed on missing implementation imports and subsequently passed
all ten tests. They cover causal history masks, switch identity, digit
alignment, interactions, non-operator outcomes, pairing, cutoffs and first
differences. CPU Stock/Pass 2/Pass 4 captures took 1,021 / 951 / 854 s;
early-only 1,178 s. Fixed replay 667 s, readout 86 s. No live training
or network delivery of local Recorder logs is implied.

## Completion after the local stop

The [first report](initial-README.md), [original methods and receipt ledger](initial-methods.md)
and [original result](initial-result.json) preserve what was known when
the host stopped local work. Eleven local stages finished. The original
`replay-natural` and `continuation-62` streams end without a closing event;
neither supplied evidence. The completed [local early-only comparison](continuation-1.json)
and the three local [CPU histories](fresh-fields.json) stand on their own.

After approval we staged the [fixed inputs](remote/staging.json) privately
and ran the remaining calculations on the CPU of the dedicated worker.
[Protocol](offhost.json) · [numerical package](kit.json) · [SSH and receipt model](remote/methods.md)
· [worker environment and SHA-256s](remote/remote-receipt.json). The
[host](relay.py) supplies admission and the local Recorder. The
[worker](cpu_worker.py) first hashed each whole file, checked it against
the sealed digest and bound it to local size, mtime, device and inode;
it checked those identities on reopen. No numerical run used a GPU or
wrote a model.

After the worker Stock control, the host's first attempt at mask 63 was
refused **before execution**: `Archived inputs of this run are not
restored`. The original host controller
requested admission for the older receiver-state study, which needs
iter1, iter3 and Harmony 1 and 2. These are not inputs to this comparison.
The two local Harmony 3 working files were also gone by then. None of
those observations establishes who moved a file. All three approved
worker copies were present, read-only, with the original receipt.
There was no failed numerical run or Recorder event to relabel.

The [corrected controller](study6.py) supplies the actual [Track VI worker
declaration](remote/declaration.json) to the **same** `check_native_run`,
including the three original model paths for the archive and loss checks.
It binds the previously verified worker receipt rather than requiring
inodes from a machine that does not open the files. The guest sources, calculations, project gates, controls
and files under studies were not changed by this correction. The global verifier runs before each invocation. Keep
the older host source at the linked path for bindings made through mask
0. For the five subsequent masks and the assembly use the corrected
source. The assembly uses returned JSON only, not model data.

### What was replayed

The [worker replay](remote/natural-internal.json) ran in seven causal
partitions for 6,685 s, with 14,909,368 KiB peak mapped RSS. Both
endpoint arrays are float32. Each has four
78 × 232 × 1,536 arrays (exit 26, exit 34, middle and late terms),
four 232 × 1,536 block-20 inputs, and one 232 × 1,536 control.
All arrays were finite and all corresponding Stock entries, including
the full control array, agreed exactly. The independent score audit
took 215 s; the largest absolute difference between complete-state
projection and paired score was 5.62e−6 (Pass 2) or 6.62e−6 (Pass 4).
A margin is a raw score difference in one schedule, not a probability
or a bound on another backend.

The five uphill histories in the Pass 4 source are A02, A06, A07,
B02 and C02. Other sources contain one each: C03 at Stock and A02 at
Pass 2. `natural.c_available` describes a different operation. The
counterfactual at the same position on another source is not a new
independent history. `natural.calculation` and `observed.calculation`
can point to one row, as can first/last reports and alternate foils.
Count distinct input indices for winner comparisons. Calculation and
report digits are external readouts, not solver inputs.

[Case records](remote/result.json) come from the [join](finish6.py)
using [matched-event comparisons](join6.py) and [regional contrasts](contrasts6.py).
The [group table](remote/natural-comparisons.json) includes the cross-pass
histories. The compact within-pass table uses the Stock and corresponding
revision sources only. A join on first divergence is valid only up to
the last identical input. An answer whose path left earlier does not
enter that comparison. Each model's own histories reconstructed 80/80
Stock labels, 85/85 Pass 2 labels and 83/83 Pass 4 labels, plus both
sides of 26/26 first forks per revision. Counting the same Stock
label twice, or two labels at one prefix, would inflate support.

[Worker continuations](continuation-plan.md): [Stock](remote/continuation-0.json),
[full Pass 2](remote/continuation-63.json), [early attention only](remote/continuation-1.json),
[all but early attention](remote/continuation-62.json), [middle down only](remote/continuation-8.json)
and [late down only](remote/continuation-32.json). The off-host Stock
control is the comparator for all five. There was no new off-host
whole Pass 4 generation. Its weights were replayed on the original CPU
prefixes. No cut-off is counted as a completed arithmetic error.

### Matched decisions and the one disagreement

All 156 returned records met their end-marker or cutoff convention; 147
ended and nine reached their limits. There were 126,471 generated IDs
including end markers. Peak mapped RSS was 18,846,604 KiB. Relative to
the original CPU, complete ID lists agreed on 26/26 Stock, 26/26 early-only
and 25/26 full Pass 2. All 78 sets of fields and termination indicators
agreed. Pass 2 index 01 first differed at generated position 372: the
worker first computed 13 − 8 + 1 = 6, then used 13 − 7 + 1 = 7. The
original history also ended at 7. This is not a bit-identical replication.

For each arm, compare its emitted next ID with the unrestricted replay
winner only when the prompt and **every** preceding generated ID match.
Deduplicate by (mask, input index), not by label or answer.

| Pass 2 mask | Stock and Pass 2 sources | Including matching Pass 4 prefixes |
|---|---:|---:|
| Stock (0) | 96/96 | 101/101 |
| Full (63) | 100/100 | 105/105 |
| Early attention (1) | 30/30 | 35/35 |
| Complement (62) | 25/25 | 30/30 |
| Middle down (8) | 31/32 | 36/37 |
| Late down (32) | 49/49 | 54/54 |
| Total | **331/332** | **361/362** |

On index 07, mask 8, generated position 208 (event row 241, prefix 183,
443 inputs), the full-prefix calculation preferred ` to` (531) over
`).` (769) by 0.001299 raw units. Incremental generation emitted `).`.
Retain both; the arithmetic schedule differs, and the precise numerical
cause was not isolated. It was a wording fork, not a calculation or
report digit. This discrepancy is separate from the cross-CPU difference
on 01 and from the whole-state projection residual.

The [combined result](result.json) keeps the initial archive, fixed
comparisons and CPU fields separately from the within-worker transitions.
The raw audit yielded 46,800 exact score differences by direct subtraction
of the two recorded scores. All six masks' gain/loss sets were reconstructed
from their own final fields. The 64 settings, crossed states, duplicate
labels, related passes and repeated prompts are **not** independent trials.

### Remote receipts and closeout

The ten finished remote phases bind 466 source references across 67
paths with 68 distinct path/version pairs. Both host controller versions
are accounted for. Masks 63, 1, 62, 8 and 32 use the same source manifest
but different operations and returned files. The Recorder's model field
names the parent edit, not a digest of a hybrid. The mask, full baseline
identity and case inputs identify the actual comparison.

Stage | Binding SHA-256 | Recorder
---|---|---
[verify](remote-verify-bindings.json) | `e67027c80b67c322617e2a21d8cae16e24b42e2c54c34e0c6d26b45d40f0a911` | finished
[natural](remote-natural-bindings.json) | `6d0e972155347d38360e5cfdd833bdb617e04219cb386944b46ed7e8bb696ac7` | finished
[audit](remote-audit-bindings.json) | `4ecd5cdd8b8f9067b624d57156abe936ef25f55f66f876f5f980eb7a4bf881f4` | finished
[0](remote-0-bindings.json) | `6d0e972155347d38360e5cfdd833bdb617e04219cb386944b46ed7e8bb696ac7` | finished
[63](remote-63-bindings.json) | `0a91cd8d3c733a41d520968a5c692393dd796345880e9efa8b632d3b9f73420a` | finished
[1](remote-1-bindings.json) | `0a91cd8d3c733a41d520968a5c692393dd796345880e9efa8b632d3b9f73420a` | finished
[62](remote-62-bindings.json) | `0a91cd8d3c733a41d520968a5c692393dd796345880e9efa8b632d3b9f73420a` | finished
[8](remote-8-bindings.json) | `0a91cd8d3c733a41d520968a5c692393dd796345880e9efa8b632d3b9f73420a` | finished
[32](remote-32-bindings.json) | `0a91cd8d3c733a41d520968a5c692393dd796345880e9efa8b632d3b9f73420a` | finished
[assembly](remote-assembly-bindings.json) | `5b51a59ab840ad51f2db8a1dc415cfddc325c2c591d4f6f4b451756fb561cbca` | finished

The worker manifest gives both sizes and
digests. The first transfer left only the Pass 2 object. A separate
stream with SSH input disconnected from the manifest transferred only
Pass 4. Both full readbacks from private R2 matched the worker SHA-256s:
451,855,808 bytes per object, 903,711,616 in total. Keys are
`private/replay-v6/5f330bcdc13a-614e5506b02e/arrays/<sha256>/<filename>`.
The [result](result.json) records both full keys and the source ledger.
No storage secrets are needed to read the numerical summary.

The external workspace confirmed destruction of the one [dedicated rental](rental.json),
and its ID was absent from the active inventory. Last observed usage:
6.84 hours × [rental cost withheld]/hour ≈ **[rental cost withheld]** before release, not an invoice.
The [separate pre-fix simulator note](remote/review-design.md) is historical
correspondence, not part of these observations.

The reading layout is a plain Markdown article. Headings, inline links
and tables carry the result, evidence and units; the reader's renderer
controls type and color.

## Original SHA-256 source ledger

The initial ledger is reproduced below. Its `study6.py` refers to the
preserved controller and `result.json` to the
[interrupted result](initial-result.json), not their later replacements.
The source manifests are original and have not been relabeled.

Stage | Manifest SHA-256 | Event stream
---|---|---
[archive](archive-bindings.json) | `4654695c1f8bd6f3d9290e8def84a25f84592d8c4a4147f1af5d0456e5fd2bef` | finished
[audit-fixed](audit-fixed-bindings.json) | `ed7c893cb6d17427e427098be3249cddb206d0a5abb86f597a8c0f32728580d5` | finished
[continuation-1](continuation-1-bindings.json) | `8f3ddfaba375c2eb7fea9c31dabb2dfbabf06ad605f0c3a674c31b84a673ea7b` | finished
[continuation-62](continuation-62-bindings.json) | `8f3ddfaba375c2eb7fea9c31dabb2dfbabf06ad605f0c3a674c31b84a673ea7b` | interrupted
[fixed](fixed-bindings.json) | `5fb0072a7959c014d354546c143841d63719c65d7080868f4d07c0829b80fc6a` | finished
[fresh-best](fresh-best-bindings.json) | `414a52d071766a70b778946494519bca959974037a23f0426078e127d36d9927` | finished
[fresh-current](fresh-current-bindings.json) | `414a52d071766a70b778946494519bca959974037a23f0426078e127d36d9927` | finished
[fresh-fields](fresh-fields-bindings.json) | `9ebfa1a512f78cf065fd7ca4370fef7fc76ffb81b02f5ddd7589d8800ef9bbc6` | finished
[fresh-stock](fresh-stock-bindings.json) | `414a52d071766a70b778946494519bca959974037a23f0426078e127d36d9927` | finished
[natural](natural-bindings.json) | `630fa47242168a7bf1e22a95d69e7a35ac85a0effb2c3c6f5054160bb353fbc5` | finished
[replay-fixed](replay-fixed-bindings.json) | `2cee2088ddc29932aebcae2c7ce678320384da4d137e617ac45deb98f7ddb754` | finished
[replay-natural](replay-natural-bindings.json) | `82cec803a58bab91c15f59518ffe81f7560eaba4a56005acab70ac25c632a413` | interrupted
[tables-fixed](tables-fixed-bindings.json) | `89f61047c81e84c53caf1a7543389e522048704aeff11baa15dba5935e4cfc62` | finished

```text
0ace65e3f78322a5a52aa21ce515fe2624f4e6d30156934ea51315a8db2a6ffa  code/signal-trace/pipeline/native_records/run_declaration.py
ee44e63a8db720e22541724bd30b431879de20bc735ef78eb6525923559be991  code/signal-trace/pipeline/observability/recorder.py
a7454270238a97fabbfd3648f17fdfbe66d077e6c9d7e237d3d739de9d499cd8  code/signal-trace/pipeline/research_guard/verify_round2.py
62dc15e5c0dccff5ed37db22b3772c3a91242a1d96804a03059c0bf6ff45b3ec  code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py
525851af115b09caa161ea2adcbd657bd2069cf5e744371079446c1ef74b750f  code/signal-trace/recorder/observe_stream.cpp
d0ea743200e19d7ef0a4c969edcc4a6dba8e3656a790b217e3bdc7b31170718e  dependencies/llama.cpp-f089c9c/gguf-py/gguf/gguf_reader.py
ef608acfbda39dff01423d5d5e4d37f29205724c4f1fb0c24166df0f38ca116d  dependencies/llama.cpp-f089c9c/src/llama-hparams.h
8e19e703e3c0a7cfa54777a148108eccdbc670c690731aeb3448c2d21e4f7230  dependencies/llama.cpp-f089c9c/src/models/gemma4.cpp
2d3839f64200ef5605622df90dc31024867b705578daf89acb20ff3b39aeb47c  records/development/2026-12-02-frozen-panel-relationships/read_panel.py
fe1513ddcc6bcadfd7e0926f73428ba6540c73c3cd2976da6e6397b3f8a24d13  records/development/2026-12-02-stage1b-relational-and-ple-ablation/run_stage1b2_ple_mask_p2.py
d13e105b1c39540f6ad547aae1ad28258f12708bea43a3594ac6dafe0eca32ea  records/development/2026-12-02-stage4-crossdomain-primitive-organization/stage4b_split_instrument_zones.py
fcc5408009c019c14ccec44824ee93d132a86befb2ef37abba2387b4f21b3ee8  records/development/2026-12-02-stage4-crossdomain-primitive-organization/stage4c_part2_nonceiling_probe.py
ed11c20678ed930114c6737f34a6412af834e8129e4ccaab47642522b5ed85e2  records/development/2026-12-12-joint-deliberation-and-proposal/carbon_test5_round3a_counterexamples_and_scope.py
b564029fc93da5f963f7985d260ddbc816e7b5ab67a4311c466e71a85e27cfef  records/development/2026-12-12-track1a-v3-69core-fisher-eval/eval_track1a_v3.py
fac91c4048d2a950407b9fc43c3eb63cbc294722c3651edc3e97d3a4f490d1e8  records/development/2026-12-12-track2-equivariant-relay-probe/graph.py
db141e4eaba876f1f26426a055dde9cf34d6edf4504f8380d8c35639d40f85f7  records/development/2026-12-12-track2-equivariant-relay-probe/record.py
d56c91f93a235ac929c219ce43703472175f47f8f92174032bc155d1c8c97c83  records/development/2026-12-12-track5-sealed-69core-attribution/declaration.json
95e1b8778aa3bad2f5b49b4bcc1cd4d60ab2eeceae82b8b3b2853f6e5a0b49a8  records/development/2026-12-12-track5-sealed-69core-attribution/replay5.py
28cb6a2aac52fae1d8cf1795af2424adc4c2bd2018d327c37ed6b26e48d1f78e  records/development/2026-12-12-track5-sealed-69core-attribution/study5.py
7bb5ec934283bb407c210d97c51d30ae5ebe77e330b86af05aa5e16ee09a84e9  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/Roles.lean
c6e14244d66b4c30168e1eac14b32330645e79ef6be4ec279af1686065a0b823  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/contexts.py
536af5428d40cc63e880f0ceb5a793e9cc12f086c66f6ef276d1168f5cc77c20  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/continuation.py
f106ce01193d763a5baea777d401a5d038540fb4e1ab3935f178cadf9bc9f0f6  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/contrasts6.py
975bb4f0f437e03efb409d6a834be273eb98ad5c2a62352c11e684466d24919d  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/curate.py
e84bc46babe8b6292c49768ebf6a2d372aa5ea001bfcfcaaee68b2ecedd1ef79  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/declaration.json
0031e34374d7793544b05c2256471dbf1fe5495c35fc6a81c995b8fdce571fcf  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/fresh.py
72b6b3da910984eb394ac2ed7c00bd31ed05bdd66395ac52ef3dea69f9f61a57  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/fresh_fields.py
01cea99a7deebb6bc6e57d20c24aa479f9e885a6d5993254b9d6cebc5b24895f  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/join6.py
2e24d2cff4e23082987de664f899e8893db43cc022c7375782fdb358d16cb5d9  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/locate.py
bcc469132b2b410ee9e3f2dd555909d939fca4739f1ff67f095ba91392fa953b  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/natural.py
35d69d95f76404430c3c0fb5ec0eff9b0f28b9d780da7b8aba828c83f3d34bb9  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/proof.txt
de5538effa25630beb9a83268391d98b5ef8a902c2cd2ad216e4c654d5ad72c1  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/read6.py
746b37f8067ef2720823662a28621cd0bcb7834929b1c6d7dc803f427d49fa97  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/result.json
20f878baf5b335ff8a9ee0356c8d8428b2b3d0f52c7c64aa80038ba39296f717  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/study6.py
526a1517229b614621784ad5bdf9be40a9b928b3ef6ba78c9bd52173d5573b80  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/test_capture.py
ccf4f9f405a25b44443aeb59c729fc56486eb1ba8c96b3003650b29231c844a1  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/test_compare.py
deceec430450e15062198b20f22a5fa73a111c6cbc6fdd06e4c37344e83edb76  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/test_external.py
75a6afac094f324b754c9a3a7c4d2369628fb640d1707f8d233472a730d6a377  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/test_join.py
1bbc4158312e5788b3fbcea43d9efe4ee7405ee0c6cd03b710f4fb0cd21ab937  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/test_report.py
b1f6345d2ff3caf2deb4ef67a117f4107e5dd03d1dbf414bfba40ba588027ee5  records/development/2026-12-12-track6-dna-transfer-and-climb-polarity/transport.py
cbd533e10230a04902bb6938e6090e9379ab7c551f85a312dfce94be50f78b8b  studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher/declaration.json
e762121ab3f5652167405c7a73bf5dd6c50028cf57155892822dc9a8aaa65102  studies/04-round-2-overlap/runs/receiver-state-function/declaration.json
fe63513f2a75809f1c4bce0234d621065b118a61c05f59505d2f8d43a6b5d3f7  studies/04-round-2-overlap/runs/receiver-state-function/readback.py
20399fbb58436b8ed228748d0c760315ed82f084102a00746d0ac96d9de2ce8a  studies/04-round-2-overlap/runs/silent-coordinate-normalization-split/replay.py
```
