# Did a repair change the information, or what the model did with it?

**For the historical D1 repair, we can distinguish them. The model changed what it wrote from an unchanged attention read.** For the later multi-block revision, exchanging two readers’ queries did not exchange the arithmetic on four separate questions. Exchanging the stored memory could change the arithmetic, but the effect depended on the state delivered to the later blocks. The CPU controls did not reproduce the historical success/failure contrast for that revision; the new intervention is evidence about execution, not a localization of its historical repairs.

## 1. A repair downstream of retrieval, with a matched failure

D1 changed **only block 16’s attention output projection**, after attention had already mixed the stored values. The archived whole-file comparison checked 9,311,304,896 bytes against Stock and found zero changes outside that tensor. Blocks 15 and 16 read block 13’s windowed memory; the global memory is written by block 14. On identical consumed tokens there is no path from an edit at the output of block 16 back to either producer or to the query and attention mix entering that same projection. Once emitted words differ they can, of course, lead to different future memories.

This is not only an inference from the layer numbers. We rejoined the original and D1 native-capture measurements with the independently graded generations. On **3,228/3,228 common-history predictions** from 16 cases, the 2,048-component input to the edited matrix had **zero measured difference**. Its projected output differed at **all 3,228**. The following two ordinary, freely generated answers changed numerically:

| Question | Stock and same-site failed edit B | D1 | Identical-input decisions, including the fork |
|---|---|---|---:|
| Block: required climb energy | Available 60 J; required **120 J**; NO | Available 60 J; required **90 J**; NO | 270 |
| Sled: energy gained on descent | 50−40=10; after friction **0 J** vs 40 J; NO | 50+40=90; after friction **80 J** vs 40 J; YES | 34 |

B was a separate stored edit to **the very same matrix and original checkpoint**, of nearly the same relative norm (B **0.04454%**, D1 **0.04522%**). B reproduced the original wrong continuations exactly: all 480 block and 470 sled tokens. The two sizes are close, not dose-matched; this does not isolate a particular direction. D1 also reproduced all seven originally correct numerical chains in the old 28-case panel token-for-token. None of the three failures among four extra physics questions became a correct chain. A third previously tested disc case had a numerical improvement with an inconsistent intermediate equation. These are numerical repairs, not spotless prose or universal transfer.

The useful distinction is **where the first changed computation is**: D1 neither stored new values in those banks nor selected different values with block 16’s query on the shared prefix. It applied a different map to the same retrieved vector. That map can carry something learned from the donor; this does not establish that an explicit correct arithmetic rule was already encoded in memory, or which later block finally selected addition. Similarly, measurable local action on an already correct answer need not change its behavior.

[Joined native measurements and original grades](d1-reanalysis.json) · [Matched failed-edit bytes and histories](same-site-failure.json) · Historical whole-file audit

## 2. A real regulatory link is not a repair signature

The new discovery comparison used Stock and two retained revisions (iter1 and iter3) on six historical development prompts. All three received exactly the same consumed history up to the first different prediction, or through the last preterminal input when the whole answer matched. All query weights were byte-identical across checkpoints. Switching just the earlier block-15 attention write, with memory fixed, moved block 16’s next query toward its revised value on the last prompt position for all six cases. The effect occurred on two genuine numerical repairs, a partial repair, a persistent failure and already-correct calculations. At that position a query-only swap changed block 16’s write by **0.134** units on one repair and **0.135** on an unchanged correct answer; the corresponding bank-only effects were **0.298** and **0.300**. An effect of this size does not single out successful execution.

[Case-by-case values and control definitions](common-history.md) · [Independent arithmetic readings](historical-audit.md) · [All three readers and full-dimensional measurements](geometry.json)

## 3. What happened when a different model supplied the memory or the queries?

We froze four different physical questions before measuring the discovery geometry. Each was outside this study’s six discovery cases, but **inside the historical fitting pool**, not a new transfer set. Eight forward-only conditions freely generated a whole answer per question. At each step every donor saw exactly the tokens consumed by that hybrid, never a future answer. We scored the explicit downhill operation, its carried energy and the complete numerical chain before unmasking which arm generated each transcript: 32 generations, 15 distinct masked texts. All four questions happen to have the physical verdict YES; that word alone is not a useful check.

The memory swap includes **both keys and values** from both shared banks. To separate those from the current computation, the experiment independently reinstated the live 1,536-coordinate residual after block 14. That is the input to block 15; the other per-token side inputs and final output head were unchanged in the actual weights. “Late weights” means blocks 15–34 together, not just two queries.

| On the 160 J, 2 m descent | Bank source | Current residual source | Late weights | Downhill operation | Available vs required |
|---|---|---|---|---|---|
| Original | Stock | Stock | Stock | 160+100=260 | **236 vs 50**, YES |
| Unmodified later checkpoint | Revised | Revised | Revised | 160+100=260 | **236 vs 50**, YES |
| Original banks only in later checkpoint | Stock | Revised | Revised | 160−100=60 | **36 vs 50**, NO |
| Also restore original current residual | Stock | Stock | Revised | 160+100=260 | **236 vs 50**, YES |
| Original late blocks on revised inputs | Revised | Revised | Stock | 160−100=60 | **36 vs 50**, NO |
| Revised banks only in original | Revised | Stock | Stock | 160+100=260 | **236 vs 50**, YES |

The two intact models produced **the same 435 tokens**. The middle comparison holds the bank source and late weights fixed: changing the incoming residual changed the operation. Those two hybrid answers shared 69 generated tokens before taking different paths. The first fork was in the heading before the descent calculation, not the printed plus/minus sign. Conversely, with the revised residual and late weights fixed, changing only the bank source also flipped the operation. This is a conditional causal result. It is not a rule that all components must come from one checkpoint, nor proof that either stored representation is intrinsically better. After a wording fork, the memory source is still controlled, not the literal content of future memories.

- **Two-reader query swap:** exchanging only the block-15/16 queries in either direction changed **zero downhill outcomes in eight comparisons** (four questions, two directions), although it changed some wording. This does not exclude other readers, combinations of readers, or untested histories.
- **A partial gain:** on the 96 J, 1 m descent, both native CPU models used 96−30=66 and reached the generation limit. Original late blocks on the revised banks and residual instead carried **96+30=126, then 106**. The same answer required **120 J instead of 90 J** and said NO. A different arm said YES using the wrong quantities (76 vs 74). Neither was a complete repair.
- **Controls:** on the 96 J, 2 m persistent failure every arm emitted the same wrong 412 tokens. On the 24 J, 2 m original success every arm carried **84−16=68** and used the correct 30 J requirement.
- **The historical contrast did not replicate on CPU.** On the 96 J, 1 m question, the archived later revision repaired the numerical result but the native CPU revision did not. On the 160 J question the archived Stock failed, while CPU Stock succeeded. The study did not isolate which runtime difference caused this. These two cases cannot be counted as fresh evidence that the multi-block historical repair was mediated by the tested route. No replacement cases were selected.

[All eight arms and arithmetic grades](grades.json) · [Exact historical/CPU prefix checks](behavior/history-checks.json) · [Masked transcripts](behavior/masked.json) · [Frozen intervention definitions](behavior-protocol.json)

## Scope and reproduction

[Prospective declaration](declaration.json) · [Protocol](protocol.md) · [Source and input hashes](source-bindings.json) · [CPU adapter](behavior_cpu.cpp) · [Behavior bindings](behavior-bindings.json) · [Result inventory](result.json). The native same-state capture reinstated the original measurements exactly; the behavioral self-swaps reproduced both tested greedy choices for every model/prompt. The masked readings are [separate from the arm key](behavior/masked-readings.json). Raw CPU captures are in `native/` and local Recorder events in `observability/`. The D1 join reads retained per-prediction measurements; it did not regenerate or re-extract the earlier GPU traces. No training, GPU intervention, sealed evaluation, weight edit, or new optimization target was involved.
