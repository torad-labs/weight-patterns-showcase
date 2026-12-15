# Capability shaping as a third technique

December 6, 2026 (CT). Marcos, in conversation with Claude (chat), after Claude read the `researcher-exploratory` session (Carbon, `e6387654`) and the `researcher-challenger` session (Astra, `06b18a28`). This page records his position and the evidence it rests on. The records named below hold; this page points to them.

## Marcos's position

- Capability is understanding why something works, well enough to apply the same logic to a problem never seen and unrelated on the surface. Knowledge and capability are different things: a model can know a lot and be capable of little, and a smaller model whose knowledge is self-organized can be more capable than a larger one.
- Pretraining gives the substrate: language, numbers, concepts. That a capability needs a substrate is obvious and is not the claim. The capability itself is not what pretraining gives.
- SFT copies the surface. In March the SFT Hamiltonian adapter invented scene details from its training outputs, while GRPO taught a method that carried to unseen geometry (the independent reviewer Brain episodes #340, #364). RL organizes what exists; it does not teach knowledge.
- Spending so much on pretraining scale makes models expensive to train, huge to serve and expensive to post-train. It is a price moat that can be broken.
- There is enough evidence that capability can be measured, identified and shaped directly in computation, without RL and without large-scale pretraining: a third technique. The direction is proven; the right computational signal is still being found.

## Evidence in this repository

1. **Measured.** Stock `33f` intra-trajectory cosine separates correct from wrong on unseen `Clean-60-v2` Half 1 at AUROC 0.9286, `0a` control 0.5286 (`records/development/2026-12-02-stage1b-relational-and-ple-ablation/`). The symbolic pre-fork axis separates physics correct from wrong zero-shot at `12a`, `13a`, `16a`, `28a`, `29a` (AUROC 0.71 to 0.82; `records/development/2026-12-02-stage4-crossdomain-primitive-organization/`).
2. **Identified.** Three disjoint mechanisms, each with its own weights: temporal query addressing (16 Stage-II query heads), the `L24–27` state tag, and the pre-deduction operation fork. On identical unseen tokens each edit moves its own readout and leaves the other two within 0.0007 (`records/development/2026-12-02-stage3-primitive-double-dissociation/`). Three heads bind the same roles in symbolic ordering and in physics: `L19.H2` the reference anchor, `L20.H2` the transformation clause, `L21.H7` the committed stage boundary (stage 4).
3. **Shaped, both ways, fitted on Half 0 only.** `±dir_op_prefork` moves unseen operation accuracy from 9/24 to 16/24 or down to 6/24 while temporal selection holds at 77–78% (stage 3).
4. **Transferred without fitting.** The instrument built only from non-numeric queue ordering takes physics Tier A from 4/8 to 8/8, and its reverse drops it to 2/8. Its `L13–21` part takes antiparallel DNA indel indexing from 4/10 to 6/10 (reverse: 1/10), knights and knaves from 11/12 to 12/12, and its reverse breaks short-selling 10/10 to 8/10 with inverted-short errors. A non-ceiling 3-digit arithmetic control stays 6/10, item for item (stage 4).
5. **Use, not memory.** D1 changed only block 16's attention output. The vector entering that projection was identical on 3,228 of 3,228 shared-history decisions, and what it wrote changed on all of them; an equal-size edit at the same matrix left both failures token-identical (`studies/04-round-2-overlap/runs/repair-memory-use/README.md`). Editing only `19a–21a` attention outputs, with memory and queries untouched, removed physics subtraction errors 2 to 0 (stage 4).
6. **Why some repairs generalized.** Every historical repair that carried to new questions shares output subspace with the symbolic instrument while being orthogonal to it on the input side (`a2-path` 3.15x, `harmony_v1` 2.85x, `iter3` 2.49x). The single-prompt `subspace_v2`, which scored 0/16 on rewording, does not (0.71x) (stage 4).
7. **A full path edit transfers.** `io-influence-path/6` repaired 11/15 unseen wrong answers strictly while keeping 13/15 unseen right answers and 18/18 ordinary tasks (`STATE.md`).

## Where the evidence stops

- One model, Gemma 4 E2B, and panels of 8 to 24 per arm.
- Stock had the pieces, not the capability (queue operations 9/24, DNA indel indexing 4/10). The edits assembled those pieces into a capability that is reliable and carries to unrelated domains. Where a piece was missing, shaping did nothing: on `git_patch_line_frame_shift` the model holds a false domain fact ("the line number stays the same after a cut and paste") and every arm scored 0/10. That boundary is a knowledge gap, not a capability gap: the technique builds capability from the knowledge present and cannot supply missing knowledge. What still has to be measured is how small the knowledge substrate can be, and whether a capability can be built when its pieces are spread thin (pass@k near 0), the line parked for Paper 2/3.
- The challenger's reading: attention patterns alone do not establish a shared rule. The causal evidence is the bidirectional edits and the untouched controls.
- No head-to-head with RL yet on the same capability for cost and transfer.

## Tests that would settle it

- The same frozen instrument on a second model of a different size or family.
- Cost and transfer against GRPO on one capability.
- A capability Stock almost never executes (pass@k near 0), built from teacher-forced donor traces, checked with paraphrase arms.
- The same instrument on a smaller substrate, to measure how much knowledge the capability needs underneath it.
