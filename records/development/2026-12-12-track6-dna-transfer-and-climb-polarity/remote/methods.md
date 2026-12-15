# Completing the interrupted work off-host

[Additional declaration](../offhost.json) · [original controls](../controlled.md) ·
[original scope at interruption](../initial-methods.md) · [staging receipt](staging.json)
· [worker receipt](remote-receipt.json) · [source and package hashes](../kit.json)

## Data movement

The transfer was approved after the local resource stop. Stock already
had the exact recorded SHA-256 in private R2. The two revisions were
streamed at idle disk priority, one file at a time, while checking their
original file identities and hashing the byte streams. No second local
checkpoint copy was made. Only local processes used the bucket credentials;
object bytes traveled over pinned SSH, without forwarding login agents or
putting the keyring, repository, signed URLs or an AI session on the rental.
The disposable worker received only the three model files, CPU numerical
code, public dependencies and required inputs. The CPU-only package and
its individual members were verified, as were all three 9,311,304,896-byte
model files on the worker. The worker opens the models read-only.

[make_kit.py](../make_kit.py) takes the function definitions from the recorded
numerical sources. The guest uses a [local reader](../cpu_worker.py)
and explicit imports rather than the host project tree. The only arithmetic
batching dependency on an unrelated earlier panel is its 29,813-position
workspace bound; that integer replaces the two lines which compute it, so
the earlier prompt array never travels. Architecture fields are reduced
to layer source, window, head count and width. The natural input IDs and
event order are unchanged. Host admission through the round-two verifier
and the recorded native reference, source binding and Recorder remain
on the project side of [the SSH controller](../relay.py). Failed or interrupted
local streams were not changed to report success.

## Why repeat the controls?

The worker is AMD EPYC 7542, AVX2, not the original Ryzen. Both used
CPU torch 2.9.0+cpu, NumPy 2.5.5, tokenizers 0.23.3 and four threads.
Autoregressive generation can depart after one near tie; neither an
identical prompt nor a whole-file digest guarantees identical choices.
The worker therefore compares all six Pass 2 settings on **its own**
continuations. The two anchors are mask 0 (Stock) and 63 (Pass 2);
1 = early attention only; 62 = everything except early attention;
8 = middle F only; 32 = late F only. All 26 inputs, order, native end
markers and external budgets are the same. These control continuations
are not the source of the 300 event locations.

The other experiment replays the **previously frozen** [232 prefixes](../natural-ids.json)
and [300 events](../natural-events.json), including 130 prefixes longer than
512 inputs. It uses both Pass 2 and Pass 4 weights at all 78 settings,
including crossed residual/memory and observed-write controls. In this
comparison the history is immutable within each row. The shared decision
at a Stock/revision fork is measured in favor of the revised first
choice, not in favor of correctness. Named sign and digit margins use the
original conventions in [methods](../methods.md). The score after a
counterfactual is not a claim that the altered model would have reached
the supplied prefix on its own. At each available *identical* prefix the
[comparison join](../finish6.py) reconciles actual worker choices with the
replay; a shared input occurring under multiple labels counts once.

Whole comparisons are conditional on the experiment, not independent
replications. Changes in arithmetic, reporting and the decision to stop
are distinct. An isolated continuation can show sufficiency for a
particular observed outcome; the complement and other windows test the
limits of that inference. No best-performing arm is selected.
