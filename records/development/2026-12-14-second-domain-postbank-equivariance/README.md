# Second-domain transfer: distinguish a live update from a question shortcut

**Preparation only. No new model result.** The original symbolic panel can award every binary verdict to a rule that ignores the entire sequence of moves: answer yes for “first” and no for “second.” It cannot award that shortcut a correct final ordering. The fitting data also have fewer independent examples and fewer usable clean references than the row count suggests.

[Design](protocol.json) · [Scope](scope.md) · [Half-0 inventory](inventory.json) · [Input arrays](inputs.json) · [Row key](index.json) · [Lean identities](Roles.lean) · Compiler receipt

## What the existing fitting records establish

The [original builder](../2026-12-02-stage3-primitive-double-dissociation/step3a_v3_bystander_panel.py) has three domains, two fitting rosters per domain and two movement histories per roster. Each history is asked twice, with only the ordinal changed. The [existing Half-0 manifest](../2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json) is filtered by completion and lexical event availability. It is not a complete set of fitting histories.

- **23 of 24** original prompt prefixes are present. Each matched the freshly encoded input exactly. I regenerated the missing prompt `dd3-ves-h0-g2-b2y` from its source, not a missing response, grade or event. The manifest alone does not tell us why that record was excluded.
- **7 of 11** complete ordinal pairs straddle the prior folds. All six rosters straddle them. This is a leakage risk **if those folds are used for validation**, not evidence that a particular historical solver used them.
- **10/23** rows are marked order-correct, but only **6/23** pass the complete final-field check. Of 11 complete pairs, three have both orders right, four have one right and four have neither right. **Zero pairs pass the full task on both questions.** Five of the six complete grades come from the “second” variant. None of these fields alone certifies every intermediate operation.
- The older “clean” designation means order-correct, not necessarily complete. Its event locations use decoded output positions. Neither those locations nor those donor labels were imported into the new numerical file.

This work read the fitting-side inventory and the source template definitions, not the mixed 48-answer archive or new Half-1 outcome records. The historical Half-1 panel was used in earlier studies, so it can be withheld from a new fit but is not an untouched external benchmark.

## The control that breaks the shortcut

After the first two moves, name the four roles **F, B, C, T** in their current order. F is at the front, B is the unmentioned bystander, C is the anchor, T is at the tail. The original third move always moves F behind C. Vary the mover and the relation independently. Cross each row with both questions “Is B first?” and “Is B second?”

| Third move | Resulting order | Is B first? | Is B second? |
|---|---|---|---|
| F behind C — original | B C F T | Yes | No |
| F before C | B F C T | Yes | No |
| T behind C — no change | F B C T | No | Yes |
| T before C | F B T C | No | Yes |

Changing **only the question** must leave the permutation intact. Changing **only before/behind** changes the order but not B's position. Changing **which side the mover comes from** reverses the correct answer to the same question, while B still goes unmentioned in the move. The no-change row tests whether the intervention merely forces displacement.

There is a second trap. Using C's index from before F was removed produces B C T F in the original case. B is still first. Under the “before” instruction the same stale-index mistake produces B C F T — exactly the **correct original order**. A reliable edit must distinguish the two before/behind cases, not just make B C F T easier. The [proofs](Roles.lean) establish these finite identities and the ordinal-only counterexample. They do not assert the model uses a shortcut or prove a repair.

### Two clean contrasts in the input geometry

All 48 ordinal edges change one input ID without changing length. Of 48 mover changes, 36 preserve length; of 48 before/behind changes, only 16 preserve length. In **both movement histories of the second volume roster**, all eight inputs have length 152 and exactly three coordinates vary. With zero-based positions including the chat wrapper, the mover changes only 82, the relation only 93 and the ordinal only 104. These two contrasts share a roster; they are not two independent replications. The coordinates describe inputs, not a localizer or solver targets.

## How to use this comparison

[Input curation](build_inputs.py) reads the literal prompt expressions without executing the historical model runner. It selects fitting groups before constructing prompts and uses the original tokenizer and wrapper offline. The file contains 24 original input candidates and **72 derived diagnostic controls**. The latter are neither training examples nor verified correct answers. No generated answers, old event locations or target vectors appear in the input arrays.

- Each of six folds leaves out one entire roster: four original cases plus their 12 controls. Fit eligibility is restricted to the other **20 original** prompts. The first 24 physical rows in the file are **not** the fitting set; use the `original` index and the per-fold `fit` lists. Every held roster is absent from localizer construction, donor selection, covariance and scale selection in that fold.
- A model experiment requires separately authorized same-device Stock histories and independently verified complete clean donors. If a fold lacks support, report it, do not relabel a partial success as spotless or borrow its held partner. The original ordering problem is the capability test; the 72 controls test an interpretation of it.
- The proposed one-variable comparison restricts the same computation-only proposal to **Q20–26** versus **Q23–25**. Neither scope changes a bank-forming weight. Record actual zero drift at merge 0a and in both banks. Keep the existing trace stop, separate turn and signed gain, and report intact movement as a diagnostic. No new loss, token axis, fixed pass count or arbitrary stopping threshold is proposed.
- Compare absolute levels and both backgrounds of every edge before interpreting any reduced difference. A constant response makes every difference vanish while failing to execute either real change. Do not use the word-based “fork” indices to select events. Rank and norm concentration are not a substitute for a controlled performance contrast.
- After freezing each candidate, compare all 150 cases on the same device against that device's Stock. Keep binary verdict, exact order, entire task, both-questions-correct and complete roster outcomes distinct. The [paired ledger](ledger.py) accepts already graded booleans, not generated text; it records kept, gained, lost and neither, and rejects missing or ambiguous records. No held case supplies a model choice.

## Verification and remaining boundary

Twelve exact statements passed Lean 4.36 with no admitted proofs. The [structure test](test_inputs.py) was exercised on an anonymized grammar on the shared build host, and the local offline curation validated the actual 96 distinct inputs, 23 archived matches and group isolation. The [ledger test](test_ledger.py) used synthetic outcomes, including a tied aggregate hiding both a gain and a loss. The proof compiler workspace was removed through trash. The project-wide verifier and strict purity check cover the existing active modules, not the correctness of this design.

There is **no fitted solver, trained candidate, GPU execution or 150-prompt score here**. This is not a run declaration. The historical training, GPU and private-transfer restrictions have not been lifted by a direct instruction in this session. Neither peer experiment machine was accessed.
