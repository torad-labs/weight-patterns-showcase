# Four-mate receiver readout | how to read the record

[Prospective question and limits](../2026-12-13-four-mate-receiver-control/README.md) · [Machine protocol](../2026-12-13-four-mate-receiver-control/protocol.json) · [Declaration](declaration.json) · [Input identities](seals.json) · [Numerical package](kit.json) · [Source ledger](source-bindings.json) · [Execution plan](run-plan.md)

## What changes

One fitting-side template, four height settings and four **independently supplied** cues. The source is Half 0 even though its ID ends with h1. The 16 complete rows have 596 distinct causal prefixes. There is no appended model output. The only stimulus changes are at indices 28 and 58. A and R differ only at 173; both end at 175. K and V end at 176 and 174, respectively. Their raw levels are not position-matched to A/R. No independent evaluation panel, completion, decoder, text score or candidate search enters the experiment. These are four controlled contexts, not four known correct computations.

At a merge with incoming h and merged y, the turn is y/n(y) minus h/n(h) and the gain is ln n(y) minus ln n(h), where n is Euclidean length clamped below at 10⁻¹². The raw lengths are retained. The two merge pairs are (incoming, after attention) and (after attention, after FFN). The embedding side branch and layer scale propagate **after** the second pair. The 1,536-dimensional turn and the signed scalar gain remain separate. The twelve Lean identities concern exact bookkeeping, not floating-point execution or semantics.

[Replay](replay.py) reuses the frozen CPU graph's functions via [source extraction](bundle.py). It evaluates each distinct prefix once with causal attention, unscaled dot product (scale 1), normalized Q/K and normalized V, actual rotary factors, and stored banks rounded through FP16. All histories fit inside the local window. After building bank 14, later layers require only endpoints and the existing shared memories. Each independent natural batch and each downstream replay keeps the 16-row ordering. No weight is swapped or updated.

At 20a bits X, P, S choose the entering endpoint residual, the complete pre-cue prompt bank at [0,173), and the remaining bank at [173,endpoint] respectively. A zero selects the same receiver's cell 00, a one the corresponding mate. Both keys and values move in both banks. Padding past the endpoint is masked. A and R share exactly the same changed P **within** a model, not necessarily between models. The causal trie makes pre-cue rows common by construction; the byte check is a test of correct gathering, not a second discovery.

The 000 and 111 reconstructions test the base and complete mate. H111 gives 111 the original 000 FFN writes; I111 gives 000 the original 111 writes. H010 and I010 do the same for the common-prompt-only intervention. Copy the actual normalized branch output at 20f through 26f, before residual addition, from the independently evolving **unclamped** path. Hold no write from 27a onward. A held branch can still show a different MergeIO because its input changed.

## Coordinate and array index

Each raw model NPZ is an ordinary, non-pickled array archive. Index the pair by model name in [the result](result.json). All coordinates are stored at FP32 before differencing. [measures.py](measures.py) contains the exact FP64 accessors for every vector. Retaining raw levels once avoids duplicating a vector for every linear combination. No PCA, projection, sign-based channel selection, or average across receiver roles is needed.

| Array | Index |
|---|---|
| early | [40 merges 0a..19f, 16 rows, 1539 channels] |
| late | [30 merges 20a..34f, 136 paths, 1539 channels] |
| a0, x20 | [16 rows, 1536 coordinates], actual attention write and boundary residual respectively |
| writes | [7 layers 20..26, 12 paths, 16 rows, 1536 coordinates]. Paths in binary order 000..111, then H111, I111, H010, I010. |
| check_* | [comparisons, rows, 2]: max absolute difference and count of FP32 entries with unequal bit patterns, not a numerical tolerance. |

Channels are turn (0 through 1535), signed log gain (1536), raw input and output lengths (1537, 1538). The first 16 paths in late and all rows in early are cell-major 00,10,01,11, then K,A,R,V. The other 120 slots are ten groups of 12 in this order: 001,010,011,100,101,110,H111,I111,H010,I010. Each group holds 10,01,11, then K,A,R,V. Each shares the matching 00 row only after testing its self-crossing. No artificial path has early-layer data. 000 and the independent 111 replay count as controls, not new observations.

For a single model, `vectors(capture)` yields (route, signed levels, signed edges, signed G). For the ordinary routes, levels are [merge, cell, role, coordinate] and effects are [merge, role, effect, coordinate]. In either, the last coordinate alone is L. For the extra write and factorial terms, the second return has an additional leading contrast index, with G returned for each contrast. For Stock-relative vectors, subtract the corresponding yielded arrays from the two models, never their lengths.

| Metric NPZ key | Meaning |
|---|---|
| route__turn, gain, abs_gain | [merge, role, effect]. Effects: drop at low/high rise, rise at low/high drop, joint, interaction, drop minus rise. |
| route__gram | [merge, role, 4, 4] Gram matrix of the four turn edges in that order. |
| route__level_turn, level_gain, level_abs_gain | [merge, cell, role]. Full turn coordinates are in the raw NPZ. |
| route__G | [merge, 1537], (A10 − A01) − (R10 − R01) before norm; G_turn, G_gain, G_abs_gain keep the distinct readings. |
| route__delta_* vs route__change_* | delta is the measurement **of the vector difference from Stock**; change subtracts the Stock measurement **after** taking the norm, absolute value or Gram matrix. delta_G is the full coordinate difference. |
| write111, write010 | [term, merge, cell, role] for turn or gain, [term, merge] for G summaries. With B base, M moved, H held and I imported: M−B, M−H, I−B, H−B, (M−H)−(I−B). |
| factorial | Same axes, terms X, P, S, XP, XS, PS, XPS. Nonempty inclusion-exclusion coefficients; they sum coordinate-wise to 111 minus 000, not in length. |

[Observatory file](receiver_star_summary.json) is standalone. `models[name].merges[site].live` has G, K and the four T and L edges per receiver. `prompt_only` is 010 and starts at 20a. `other_G` names the remaining mixed paths and write recipients. The five write and seven factorial terms are identified by top-level arrays. A G row contains turn length, signed gain, Stock-relative turn-difference length and signed gain change. A K row is Stock-relative turn-difference length and signed gain change, separately in each cell. No absent pre-boundary datum is encoded as zero. This is a data file, not a change to the observatory.

## Interpretation

Compare drop with rise on each of the two parallel backgrounds **within** each role. For turns use Euclidean length, for gains absolute magnitude while retaining sign. The predicted pattern requires the larger effect to be drop at A and rise at R. Ties satisfy neither. A nonzero G can arise without this ordering. The same G on the upper and lower differences is one identity. V and K are separate probes, not replicates. The joint change and interaction are not interchangeable. A stable response does not exclude a new level offset; Stock is a baseline, not an oracle. The matched positions control a simple number count but not semantic, positional, recency or cue-by-position interactions. Counts over depth are descriptive coverage of a path, not sample sizes or tests of independence.

## Operational record

[Timing](timing.json) compares a warmed synthetic dense workload of the observed widths on four CPU threads and on one RTX 5090. The GPU won at FP32; it was selected before any model measurement. This times products only, not network transfer, complete inference or evaluation. BF16 operands were expanded to FP32; results on a GPU need not bit-match the old CPU studies. All comparisons here use the same worker, not historical CPU levels as donors.

The project-local the external workspace binary rejected the ownership flag before creating a machine. The installed the external workspace supported it. The first disposable Python bootstrap found pip inside its own wheel and left no installed pip module; the corrected setup uses that verified wheel directly. The original synthetic test invocation lacked the numerical module. In the first bundled test, four checks passed and one failed because the fixture indexed the source bits with H/I labels. Initializing test recipients from the same explicit role map as the replay fixed the fixture. The worker's output parent was also corrected for the content-addressed package directory. Five [tests](test_readout.py) passed before the run.

[Initial preflight](initial-admission/declaration.json) stopped on the controller's version assertion for the concurrently revised training solver, **before any model measurement**. The project verifier itself passed. The [original binding](initial-admission/source-bindings.json) and controller remain here. All 14 design sources matched at the initial seal check. Only the historical training solver changed at preflight; the cited formula still uses the same turn and gain. The admitted declaration preserves both solver digests as provenance, not executable inputs. Identical numerical package, input arrays, seals, predictions, analysis and admission functions. No training file, historical study, verifier or frozen protocol was altered.

[Controller](control.py) submits the actual development declaration to native admission, records small local Recorder events, confirms worker input identities and reconciles returned SHA-256s. [Transport](transport.py) reads the seven archived objects using only local credentials and pinned encrypted streams. The five later transfers ran concurrently with the initial stream, using the same per-file digest and read-only staging checks. No login, signed storage URL, checkout, external answer set or model-generation program went to the worker.
