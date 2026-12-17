# Weight-Edit Solver Modules (`pipeline.weight_edit`)

Active computation-only solver and experiment modules under the [Canonical Active Method](../../../../STATE.md) and [Anti-Drift & Token-Purity Lock](../../../../AGENTS.md). Every live module is AST-checked by [`purity_guard.py`](../research_guard/purity_guard.py) (`0` vocabulary decodes, answer parsers, DTW aligners, or arbitrary `max_passes` caps). Completed run declarations bind the exact SHA-256 of the modules that executed them; preserve historical hash-bound files intact and extend forward cleanly.

## 1. Canonical Baseline & Open-Ended Trace Stopping (`io-influence-path/6`)

- [`io_influence_path.py`](io_influence_path.py) — Canonical zero-token, zero-DTW `0a`-orthogonalized causal `Emergent` step localizer and context-matched `C`-donor multi-rank `MergeIO` BF16 solver (`test_io_influence_path.py`, `test_io_influence_perf_parity.py`).
- [`io_influence_experiment.py`](io_influence_experiment.py) — Open-ended trace revision controller and canonical stop signal `evaluate_wrong_to_correct_trace_stop_signal` (`wrong_trace_approximated_correct_trace`, exact BF16 fixed point, or two causal steps without improvement; untouched `0a == 0.0`).
- [`io_influence_ops.py`](io_influence_ops.py) — Pure numerical BF16/FP32 matrix and I/O influence primitives.

## 2. Layerwise Harmony & Equivariant Star Geometry

- [`harmony_path.py`](harmony_path.py), [`layerwise_harmony_path.py`](layerwise_harmony_path.py), [`layerwise_harmony_experiment.py`](layerwise_harmony_experiment.py), [`layerwise_harmony_stars_path.py`](layerwise_harmony_stars_path.py), [`layerwise_harmony_stars_experiment.py`](layerwise_harmony_stars_experiment.py) — Convex-hull manifold tube, dead-zone resolution ball, Clean-Fisher Natural Gauss-Newton, and equivariant star solvers (`Harmony v1–v6`; `ComputationalTraining.lean`, `CapabilityRelationships.lean`).
- [`trace_simulator.py`](trace_simulator.py) — Coupled BF16 trace simulator used to validate new objectives before native GGUF runs.

## 3. Mixed-Width Post-Bank Rotational Receiver Hub (`Phase VI – VI-D`)

Edits only the three post-bank mixed-width query matrices (`Hub-3`: `blk.23.attn_q.weight` `[2048, 1536]`, `blk.24.attn_q.weight` `[4096, 1536]`, `blk.25.attn_q.weight` `[2048, 1536]`; head widths `{256, 512, 256}`, `12,582,912` BF16 entries) via identity-extended `SO(d_h)` Cayley rotations:

- [`postbank_receiver_hub.py`](postbank_receiver_hub.py) & [`postbank_rotational_experiment.py`](postbank_rotational_experiment.py) — Shared Layer-23 post-bank cache engine (`0`-ULP parity), mixed-width `SO(d_h)` Cayley and RoPE-planar parameterizations, post-install bit audit (`13k/13v/14k/14v/0a`), and Phase VI runner (`LowRankReceiverRotations.lean`, `test_postbank_receiver_hub.py`).
- [`postbank_orthocomp_hub.py`](postbank_orthocomp_hub.py) & [`postbank_orthocomp_experiment.py`](postbank_orthocomp_experiment.py) — Phase VI-B `so(U_1^perp)` orthogonal-complement decoupling and rank-1 operational-axis contrast (`OrthogonalComplementReceiverRotations.lean`, `test_postbank_orthocomp_hub.py`).
- [`postbank_multirank_tower_hub.py`](postbank_multirank_tower_hub.py) & [`postbank_multirank_tower_experiment.py`](postbank_multirank_tower_experiment.py) — Phase VI-C `k_op = 4` Clean-Whitened Multi-Rank Operational Subspace (`u = M_C^{-1/2} \tilde{v}`) and inductive 3-domain `so((U_1 ⊕ U_2)^perp)` tower (`MultiRankSubspaceAndThreeDomainTower.lean`, `test_postbank_multirank_tower_hub.py`).
- [`postbank_samehistory_tower_hub.py`](postbank_samehistory_tower_hub.py) & [`postbank_samehistory_tower_experiment.py`](postbank_samehistory_tower_experiment.py) — **Latest active rotational-hub solver (Phase VI-D):** same-history `star_ref_var` preservation damping, 24-head Pythagorean 3-domain `SO(d_h)` towers, and zero-answer prompt-end KAR nullspace alignment (`SameHistoryDampedMultiRankAndRelationalTower.lean`, `test_postbank_samehistory_tower_hub.py`).
