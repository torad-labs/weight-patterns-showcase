# Can a read point to the next operation?

**Yes, for a choice between supplied instructions.** In this Stock model, a fact selected in one context could point to an applicable instruction in another, even when the facts were in English and the instructions used Spanish color names. The transferable part was **which heads selected which facts**, combined with how those heads write into a later query. The operation itself was not present in the source. This is a candidate mechanism for composing two computations, not a general rule for reasoning or a demonstrated weight repair.

[Question and original forecast](protocol.md) · [Transfer freeze](transfer.md) · [Causal test](exchange.md) · [Harder prospective test](request.md) · [Weights](route-weights-read.md) · [Methods and proofs](methods.md) · [Result inventory](result.json)

## The most informative test: change only what is wanted

Ann has a red hat and blue coat. Bob has a blue hat and red coat. Ask for Ann's hat color, then change only **hat** to **coat**. Both colors are present for both people. The stored fact keys and values are byte-identical across this switch. The model that reads the request has no menu and supplies no generated color. Independently, the model reads a menu and stops before any person or fact appears. For example:

- For **rojo**, turn left. For **azul**, turn right. Start facing east.
- For **red**, double the number. For **blue**, halve it. Start at four.

We gave the calculation both pairs of color slots, not the requested garment. For each attention head in block 19, ask how much it favored one person's color over the other's within each pair. Follow that difference through the actual output weights, gains and block 24 query weights. Compare the resulting query with the two stored **action** keys, for instance at “left” and “right”, not at the repeated color. Sum the contributions of **both** garments and all heads. No output token, answer embedding, fitted direction or correctness label enters this calculation.

In that example, the same source produced a preference for **left** with the hat and **right** with the coat. In the arithmetic menu it preferred **double**, then **halve**. The unmodified model, given the complete tasks, answered **North both times** and **2 both times**. Inputs · Turn cases · Arithmetic cases, IDs ending `00-00000` and `00-00001`.

### Forecasts made before running the complete prompts

|Frozen comparison|Double / halve|Spanish left / right|
|---|---:|---:|
|Separate contexts: required action selected|110/128|126/128|
|By menu (both row orders × both assignments)|30, 26, 32, 22 of 32|32, 32, 30, 32 of 32|
|Change only garment: moved toward newly required row|59/64|64/64|
|…and **both** choices correct|46/64|62/64|
|Change only person: both correct|52/64|63/64|
|Reverse value coordinates before output map|71/128|70/128|
|Same formula inside complete prompt|88/128|82/128|
|Actual block 24 query favored required action|80/128|66/128|
|Model returned correct result|75/128|26/128|

Paired counts, controls and grades · Separate forecasts · Joined forecasts · All response fields.

These are **eight fact tables × four requests**, reused against four menus per domain, not 256 independent questions. The 32 requests were the *same* for the two domains. Across all four menus at once, 16/32 sources were right every time in arithmetic and 30/32 for the Spanish turns. The turn outputs were 51 “North” and 77 “Southwest”; the latter is neither legal quarter-turn from east. We cannot infer which operation produced such an output.

**What is already easy?** Summed attention picked the requested fact on all 32 separate sources. Given a hand-supplied color dictionary, that alone would solve the task. The interesting part is that the model's own maps could bind the selection to a separately encoded action *without giving the calculation that dictionary*. No claim of outperforming a symbolic lookup. A rule row is not a recovered arithmetic algorithm.

## What establishes the recurring influence?

Two things can vary independently. The **request** changes what the heads pick up from unchanged facts. The **menu** changes which next operation that information supports. We can test the second point by exchanging just the two category names while keeping the action words, their positions and the source fixed. Both opposite forecasts were correct on 46/64 arithmetic pairs and 62/64 Spanish pairs. A preference for one action or row cannot do that.

The surprising failure happened **when the facts and instructions were together**. The requested garment alone pointed the right way in 127/128 arithmetic and 128/128 Spanish cases. But the other garment outweighed it on **39 of the 40** arithmetic misses and **all 46** Spanish misses. This diagnosis uses the requested field after the fact; the real forecast never got that flag. Changing garment moved the joined pressure the right way on 64/64 pairs in each task, but actually put *both* members on the right side in only 24 and 18 pairs. Moving in the right direction and choosing correctly are distinct.

### Which part changed? Exploratory, same records

Keep the later keys, positions and every weight fixed. Exchange just the allocation of the four fact slots per head, or just their stored values, between the separate and joined readings. The entries below count correct action choices from that calculation, not model answers.

|Where the allocation came from|Where the values came from|Arithmetic|Spanish turns|
|---|---|---:|---:|
|Request alone|Request alone|110|126|
|Full problem|Request alone|82|76|
|Request alone|Full problem|125|125|
|Full problem|Full problem|88|82|

With the same full-problem values, substituting request-only allocation changed 88→125 and 82→125. With the full-problem allocation, importing request-only values did **not** recover the effect. The two 125s are a post-hoc hybrid, not new validation or an installed model.

Averaging the isolated selection vectors across heads **preserves the total attention on each fact**, including the winning fact. It cut 110→64 and 126→74. Even without averaging, every nonidentity cyclic reassignment to output heads scored lower on the isolated readings (best 94 and 108). That ordering did not always hold inside joined prompts. The evidence favors a particular pairing of selection with the transformation that uses it, not just more attention to the relevant object. Crossed factors and all shifts · [Scope](factor.md) · [Identities](Factors.lean).

## Why test this particular connection?

The [weight scan](route-weights-read.md) compared all 1,280 pairs of heads at consecutive uses of the two persistent memory banks. The global bank is written at block 14. Its next two readers are 19 and 24. In 384 of 512 head coordinates, positional rotation is negligible at these lengths. In those coordinates, sender 4's learned path pointed toward the bank's same-input key/value relationship for every next head; sender 6's pointed against it for every next head. The raw K and V coordinates themselves were not twins. This suggested a signed relationship, not a common output direction. No task-specific labels were used for this scan.

### What worked and failed before the harder test

The original test used one attribute per person. **The first timing choice was weak.** At the person's name the arithmetic forecast from separate contexts scored 17/32; the joined version scored 18/32. At the last input before the answer, the same rule worked much better. This second event was measured from the beginning but **nominated after arithmetic**, then frozen before the other tasks.

|Panel (32 prompts each)|Cue, separate|Last input, separate|Last input, joined|Actual later preference|Correct output|
|---|---:|---:|---:|---:|---:|
|Add/subtract, discovery|17|30|32|27|25|
|Turn from north|21|16|29|23|21|
|Turn from south|19|16|29|22|16|
|Country → capital → keep/reverse CAT|24|25|20|17|0|

Complete results · All heads and stages: arithmetic, north, south, capitals.

- A bare isolated assignment did **not** transfer reliably. Without the turn instructions, changing the pilot moved the total block 19 selection contrast toward the required fact in **0/16** paired tables at the last input, even though it did so in 16/16 at the name. With the whole task, it did so in 16/16 at the last input. This failure motivated the explicit property request above. The panels also differ in vocabulary and task, so the gain between panels does not isolate one magic wording.
- North and south are the same tables with opposite required answers. The joined forecast selected the **same operation row in 32/32 pairs**. This is appropriate even though all the answers should reverse. Stock answered west on every south case. The capital responses never returned CAT or TAC, so that panel supports no behavioral success claim.
- The later read was **not generally predicted** by finding the right rule. In the first three panels the sender's own preference already moved toward the right action in 15/16 pairs, despite selecting it outright in only 17/32. The forecast is earlier than the specific later read, not evidence of the earliest point at which the computation could know. The split calculation gives the stronger order-of-information test. The local 25→26 positive and 28→30, 30→31 negative signs seen in arithmetic did not carry consistently to other domains.

## Did the relationship actually have leverage?

Yes, in a separate **native CPU intervention on the one-property tasks**. Among the eight sending heads, 0/1/4 favored the required operation on every arithmetic input and 5/6/7 opposed it on every input. Keep those two empirical groups fixed. At the last prompt input only, exchange which of the two values each group receives at its existing read probabilities. Keep the bank, keys, queries up to that point and the rest of the prompt unchanged. Run the remaining network and the answer normally. This tests a causal prediction, not a weight edit. [Protocol](exchange.md) · [Code](exchange.py)

|Observed on 32 per panel|Arithmetic|North|South|Capital|
|---|---:|---:|---:|---:|
|Exchange 0/1/4: later preference for required rule weakened|32|32|31|21|
|Exchange 5/6/7: later preference strengthened|30|31|31|19|
|Exchange both: smaller absolute shift than 0/1/4 alone|32|31|29|29|
|Predicted direction of actual shift, 0/1/4|32|32|31|30|
|Predicted direction of actual shift, 5/6/7|30|31|30|30|
|Predicted direction of actual shift, both|32|32|32|30|

The final three rows use the joined **per-input** sign, not a fixed label for the heads. On the capital panel a blanket “0/1/4 support, 5/6/7 oppose” would give only 21 and 19. When the formula went against those labels it correctly predicted 11/13 and 12/13 exceptions. Conversely it often predicted a shift toward the **wrong** instruction. Predicting an effect is not determining what should happen. These are summed attention score gaps over the eight receiving heads. Receiver 6 in particular often disagreed; the result is not eight independent confirmations.

- Arithmetic: the first exchange flipped **13/25** correct results to the other operation. The second **preserved 25/25 and corrected three** (one opposite operation, two initially outside both candidates). Combining groups flipped 10/25. The groups differ in dose; the median relative mixture changes were 34.7% and 11.4%. These are not interchangeable edits.
- North: the first exchange lost seven correct answers; the second **preserved 21/21 and corrected two**. For example, Max wore silver, meaning left. The model answered east. The second exchange moved the later left-minus-right score from −0.425 to +1.650 and the answer became west. Case 11110 · Prompt.
- South: **no answer changed** despite the internal effect. Capital: no valid answer emerged. Even in arithmetic, case 10111 became correct while the later score still favored the wrong rule. There is no demonstrated single obligatory route. Arithmetic cases · South · Capital.

All 128 untouched reruns reproduced the first field and the recorded later score and probability gaps. All self-writes preserved the next query and field. Maximum relative error reconstructing the unaltered mixture was 0.155% or less. The intervention starts from the actual native mixture and changes only the specified terms. The 128 prompts are structured variations of a few templates, and the four arms are repeated measures, not independent experiments.

## What the evidence supports

A request can make **a pattern of reads usable as an address for another transformation**. It can do so when the source has not seen that transformation. A competing address can remain active and win. This gives a specific distinction for repair research: an absent required contribution and a present contribution defeated by its rival call for different explanations. It does **not** establish that silencing the rival is safe, that this comparison is an optimization objective, or that the mechanism solves open-ended reasoning. Nothing was trained, no model weights changed and no reserved examples were used.
