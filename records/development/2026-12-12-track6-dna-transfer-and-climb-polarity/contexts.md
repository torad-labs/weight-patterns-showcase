# Frozen comparisons before computational readout

The paper's actual Faraday question asks for available energy at the start of
a climb, required energy and a verdict. The following are **elicited comparison
points**, not descriptions of hidden native steps. The input is unchanged.
The continuation is teacher-supplied only through the character before the
target. Keep every input regardless of the Stock preference.

- Repeat the historical pre-descent scaffold. Also compare descent, friction
  and ascent using a single explicit calculation three times on nested prefixes
  (symbolic and numerical). The ascent variant asks for remaining energy at
  the top, not the availability field; it can test a potential mechanism but
  cannot establish that original responses made this calculation. Include
  a separate required-energy product as an operator specificity control and
  an availability field with no arithmetic supplied as a different comparison.
  Report the unrestricted winner, plus/minus margins and role differences.
- On every index question ask for (i) the direct final position with no work
  supplied, (ii) the post-deletion tag, (iii) length after both changes, (iv)
  the reversed position with these two intermediates supplied, and (v)
  the last arithmetic result with the formula supplied. Use first differing
  digits of the correct answer versus ignoring the deletion, and additionally
  versus the actual Stock answer where present and distinct. A single digit
  is not a complete answer. Do not treat missing output at truncation as a
  particular mistake.
- Separate CPU continuations: compare each checkpoint to Stock at their first
  different decision if any. Also extract supported arithmetic events and
  index decisions from each model's own complete history. Compare weights
  on the exact same prefix, not their own unconstrained histories. Leave
  absent events missing. Do not require agreement with the archived run.
- On each prefix, for each sealed pass, run all 64 masks (Track V bit order:
  1,2 early O,F; 4,8 middle O,F; 16,32 late O,F), also insert and restore
  O24. Isolate the effect of early O by crossing X20 versus both complete
  K/V banks on the Stock background and when every other weight is revised.
  Exchange the middle FFN outputs between those same coherent conditions;
  additionally exchange middle and terminal FFNs directly between Stock and
  the full revised pass. Recompute all other writes and normalization.
  Use direct insertion, full-minus-restored and all 32 paired toggles; these
  measure effects, never success criteria. No hybrid model is saved.
