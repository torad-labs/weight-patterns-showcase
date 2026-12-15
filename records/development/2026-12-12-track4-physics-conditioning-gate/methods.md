# Physics conditioning — methods and provenance

[Findings](README.md) · [Scope fixed before replay](declaration.json) · Results

This is retrospective CPU arithmetic on already admitted development histories. It is not a new training or native generation run. All methods use the unmodified Stock tensors. Known outcomes and prior [compass measurements](../2026-12-12-track3-downstream-rule-composition/README.md) motivated the design. There is no holdout inference. No isolated contrast was fitted, scaled, installed in a model, or used to select a training checkpoint.

## Histories and event identity

[inputs.py](inputs.py) takes the ten exact case IDs from [repair-memory-use](../../../studies/04-round-2-overlap/runs/repair-memory-use/cohort.json). The earlier [cohort builder](../../../studies/04-round-2-overlap/runs/repair-memory-use/study.py) verified their development membership. Suffixes h1 and h3 are part of the historic problem identifiers, not dataset half numbers. Only those individual prompt and original response files were opened, not a mixed-cohort response list. Each prompt is checked against its stored case digest and each original input against the prior common-prefix digest. All 173 prompt positions and every consumed continuation position before the designated sign are retained. Neither that sign nor future tokens at that decision enter the replay. At the later friction decision the original downhill computation is necessarily already present. No new continuation follows an intervention.

The table shows the zero-based **decision index in the original continuation**. The pre-sign state is at absolute position 173 + index − 1. These are the first symbolic operations, not the later numerical restatements. A correct operation need not make the full answer correct. See [earlier independent arithmetic review](../../../studies/04-round-2-overlap/runs/repair-memory-use/historical-audit.md), [curated panel](panel.json) and [original decision fields](observed.json).

| Short ID | Actual case | Descent | Friction | Stock downhill sign |
|---|---|---:|---:|---|
|045|expanded-045-h1|141|201|−|
|029|expanded-029-h1|141|204|+|
|05|discovery-05-channel-h1|141|201|−|
|01|discovery-01-channel-h1|141|195|+|
|042|expanded-042-h3|207|288|−|
|034|expanded-034-h3|207|288|−|
|020|expanded-020-h1|154|226|−|
|087|expanded-087-h3|141|—|−|
|06|discovery-06-channel-h1|151|205|+|
|095|expanded-095-h1|142|223|−|

087 repeats the mistaken operation and has a later numerical friction calculation, but no corresponding symbolic friction operator. It remains in every supported downhill comparison. The opposite-role test uses genuine subtraction for dissipation; a prompt climb mention is an alternate cue control, not a scored climb operation.

The three paired prompts each differ only at the starting speed. A = 045/029 (8 vs 4 m/s, 96 vs 24 J, same 60 J descent), B = 05/01 (8 vs 4, 64 vs 16 J, same 40 J descent), C = 042/034 (8 vs 6, both wrong). The pre-sign histories contain 314, 314 and 380 positions respectively. In A exactly four IDs differ: speed in the prompt and in the formula, and both initial-energy digits. In B the equation descriptions and line offsets also differ. C has six differing positions. Compare both directions, with C testing whether the same routing pattern can exist without a paired repair.

## Frozen computation

[physics.py](physics.py) uses the earlier [CPU graph](../2026-12-12-track2-equivariant-relay-probe/graph.py), [verified pack receipts](../../../studies/04-round-2-overlap/runs/receiver-state-function/models.json) and the model's [actual operations](../../../code/signal-trace/pipeline/weight_edit/gemma4_trace_graph.py). It shares 3,695 distinct causal prefixes. The longest history is 461 rows, within the 512-position local window. K/V are FP16-rounded as in the earlier replay. Stock BF16 weights are unpacked to FP32, with real attention normalization, rotary phase, gains, feed-forward nonlinearities, gated per-layer branch and layer scales. Later readers use fixed banks 13 (local) or 14 (global). Only the last position is recomputed after the final bank is formed. Stock originals are unchanged at the first attention site by construction; there is no revised checkpoint. The six supported historical native attention checks at 16/19 use the three original discovery histories, both roles. Relative errors range .309%–.930%. The independently recorded first choices are the stronger check below.

At a sender, the natural mixture in head h is the full probability-weighted sum of stored values. For a same-index donor change at position j, the mixture change is pₕⱼ(V′ⱼ−Vⱼ); exchanging positions j,k gives (pₕⱼ−pₕₖ)(Vₖ−Vⱼ). All recipient queries and keys are held for a value-only substitution. This is exact **before** the output projection and normalization. The actual changed mixture passes through both. The calculation does not replace hidden states by a direction inferred from grades.

[sites.json](sites.json) measures every head’s largest isolated local dose over all causal slots, defined by ‖pₕⱼ Oₕ(V′ⱼ−Vⱼ)‖ before output normalization. All slot doses and probabilities are in stock.npz. A sum of squared isolated doses is **not** a fraction of the squared sum. The peak is chosen without seeing its sign effect and is case- and head-specific. The test is not a search for the best terminal prediction.

In [paths.py](paths.py) a changed sender write proceeds through all subsequent computations. Controls hold the corresponding recipient's **actual Stock writes** fixed: `mid` freezes FFNs 20–26 from the sender onward, including its own FFN when applicable; `reads` freezes A25–34; `terminal` freezes FFNs 29–33. Earlier blocks cannot be affected. At A24 the mid window therefore contains only FFNs 24–26. FFN34 and all side branches are live. Single FFN holds on group transfers are named f20 through f26. A held attention write is different from a held memory bank, under which queries can still move. Effects are not additive. Self controls reproduced the unmodified residual exactly, including the grouped-query implementation.

[Closure follow-up](closure-plan.md): [closure.py](closure.py) compares corresponding quantity boundaries and direct ID controls. At a single reader the original query is used. In `joint`, the substitutions are made at all six named readers, each with its then-live recipient query, leaving intervening functions active. `absolute` uses the same position index; `pe` maps the end of the potential-energy result to its counterpart, even on the shifted B pair. `except_absolute` omits the same-index slot, not the role-aligned slot. `unit` uses the preceding J position. Full-value repeats at each of the six readers were bit-exact with the earlier replays.

[Exchange follow-up](exchange-plan.md): [exchange.py](exchange.py) inspects two different within-history value exchanges, separately on the descent and friction prefixes. For descent the earlier completed quantity is initial kinetic energy and the later one is gravitational potential; for friction they are potential and the computed bottom result. A newly mentioned amount lost is not the bottom result. The fixed [position triples](closure.json) are in panel order; an empty third position denotes 087. This probes the stored **contexts at line ends**, not a literal exchange of the operands of an arithmetic expression. An earlier-only change copies the later value into the earlier read, leaving the later read intact, and vice versa. Holding out one head tests its complement at natural dose.

## Operator levels, not a training signal

All decision reads are separate from the activation graph. [terminal.py](terminal.py) applies the immutable tied output table over **all 262,144 rows** at the final normalized state. The two operator IDs are provided by the archived decisions. No output is decoded or used for the computation. Natural first choices match 19/19. The median absolute difference between replay and archived post-softcap operator gaps is .0078, maximum .142. Counterfactual figures describe the CPU model arithmetic; no claim of bitwise native counterfactual agreement. Raw (before softcap) margins are used for linear accounting, not mixed with native stored scores. A gap is not a guarantee of winning over unrelated choices, so the reported decisions use the unrestricted winner.

For a write w at site n the terminal residual contribution is w multiplied by the product of remaining layer scales, including n. The complete expanded residual is the carried input to block 16 plus every attention, FFN and side addition with those factors. Summing its output components reconstructs the raw natural margin within 2.93×10⁻⁶. In [audit.py](audit.py), `change` is the actual terminal margin change. `mid_fixed` and `late_fixed` apply the original row's final RMS denominator to the change of the corresponding FFN subtotal, so a held window scores exactly zero. `mid` and `late` instead use each endpoint's own denominator, which can move even when the subtotal does not. The direct terms are group net terms, not causal effects or evidence of an orthogonal hidden subspace. All individual results and the readout under both conventions are retained.

The [exact identities](Gate.lean) distinguish a common scalar shift of two terminal levels, a common hidden vector, and a common replacement write. The scalar can put descent above zero and friction below it iff the downhill margin is greater. A common hidden displacement preserves the immediate input difference, but a nonlinear suffix need not preserve the terminal difference. A fixed replacement can remove the difference in the old writes at once. The scalar interval is descriptive: no shift of a model's output scores was performed.

The [D1 reanalysis](d1.py) reads archived paired per-decision scores inside the original recorded common histories, not regenerated or inferred results. It verifies the original source hashes in [repair-memory-use](../../../studies/04-round-2-overlap/runs/repair-memory-use/d1-reanalysis.json), equality of each prompt, equality through each prefix, and unchanged mixed block-16 value at each examined event. The standalone D1 pack and projection were not present at their recorded local locations. No unverified D1 reconstruction or remote restore was used. A small D1 contrast change at a recorded decision is not an intervention measurement inside the D1 network.

## Sources and checks

All files are in this development record. The [stage helper](evidence.py) checks the inherited admission and binds the actual sources by digest. Stock is memory-mapped under the prior size/time and whole-pack receipt protocol. The round-two verifier preceded each stage. The CPU reader uses the private local inputs and pinned Lean 4.36.0, isolated Python, four OpenMP/MKL threads, one OpenBLAS thread and low scheduling priority. The Stock capture took 70.16 s, peak RSS 6,097,104 KiB including file mappings. The primary crossings took 91.95 s and 5,019,432 KiB. No GPU or active training files, no service launch or network telemetry. Local event completion is not proof of MLflow delivery. Each output is created once.

|Stage|Data|Sources|Recorder|
|---|---|---|---|
|Curation|[panel](panel.json), [outcomes](observed.json)|[bindings](inputs-bindings.json)|events|
|Replay|states, [doses](sites.json)|[bindings](stock-bindings.json)|events|
|Base read|[natural](natural.json)|[bindings](natural-bindings.json)|events|
|Common history|[D1](d1.json)|[bindings](d1-bindings.json)|events|
|Primary paths|[arms](arms.json), states|[bindings](paths-bindings.json)|events|
|External read|audit|[bindings](audit-bindings.json)|events|
|Slot controls|[indices](closure.json), states|[bindings](closure-bindings.json)|events|
|[Slot read](audit_closure.py)|[output](closure-results.json)|[bindings](audit-closure-bindings.json)|events|
|[Paired summary](summarize.py)|result|[bindings](summary-bindings.json)|events|
|Within-history exchange|[doses](exchange.json), states|[bindings](exchange-bindings.json)|events|
|[Exchange read](audit_exchange.py)|[routing](routing.json)|[bindings](exchange-read-bindings.json)|events|

Kernel audit · [Value-exchange tests](test_gate.py) · [Clamp and common-write tests](test_paths.py). The first two studies and this one are development evidence, not independent demonstrations of generalization.
