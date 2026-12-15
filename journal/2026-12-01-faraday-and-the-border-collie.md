# Faraday and the Border Collie — Discovery Before Proof

**Date:** December 1, 2026 (11:12 PM CT)
**Source:** Marcos (conversation across `research-lead` and `Inkling 2 Small`, December 1 evening)

---

## 1. Observation Is the Compass; Math Is the Microscope

Faraday did not wake up one morning and deduce electromagnetic fields from equations. He scattered iron filings and saw the **trace** the field left behind — the influence itself. Often, the influence is far easier to see and measure than it is to solve in advance.

In this research, every real breakthrough has come from **seeing the pattern directly first**, not from trusting a scalar score:
- **Step 13 vs. Step 4:** Every scalar metric we had said Step 4 was better, yet Marcos looked at the actual behavior and pattern and called out that Step 13 was better (and Step 4 was actually one of the worst). The math did not tell us what was wrong — it helped diagnose and prove what went wrong *after* observation pointed at it.
- **Simultaneous backprop (`harmony-allweights-v2`):** Watching the live curved 3-trace trajectory on port `8793` immediately exposed early-layer starvation (`0a → 15a`), leading directly to the causal `0a → 34f` sweep.
- **Cross-problem donor stitching:** Questioning whether stitching pieces from 15 unrelated problems preserves coherent attention influence led directly to discovering `55%–95.2%` operand noise and the same-problem hint-elicited trace probe.

**The rule:**
- **Math and Lean 4 are extraordinary tools for verification, rigor, and preventing self-deception** once we know which direction to move.
- **They are NOT the compass for discovery.** Do not wait for a proof or demand a metric before an intuition is allowed to speak. When something looks or feels off in the trace or behavior, treat it as a leading indicator: ask **"what would we see if that's right?"** and build the cheapest, fastest visual or empirical check (`30 seconds` to `15 minutes`) to let the phenomenon speak.

---

## 2. The Border Collie Principle

> *"Compression is organization; geometry is what compression looks like."* — Marcos, December 1, 2026

A herding dog does not measure a sheep's weight in kilograms. It reads **pressure, distance, and direction** — the live geometry of the flock — and shapes the flock into place by feel.

That is how we read a neural network here:
- **Not** as isolated weight magnitudes or a single scalar loss number,
- **But** as a living computation being shaped into place:
  - The **curved computational trace** (`http://127.0.0.1:8793/`) is our eye — **visualization is a discovery instrument, not merely a report.**
  - The **correct trace** is not a rigid coordinate point; it is a coherent **shoal / flock** of computation.
  - The **resolution ball / hull** is the pen; the **stop signal** is the release cue.
  - **Per-block residual geometry** (e.g., SVD spectrum, spectral gap `σ₁/σ₂`, participation ratio `(Σσᵢ²)² / Σσᵢ⁴` of `ΔT`) is the **capability radar** — making the shape of the computation visible independent of tokens before we decide how to edit it.

---

## 3. Operating Standard for Every Future Session

1. **Intuition first, cheapest observable second, Lean/solver third.** When Marcos flags something that feels off, never push back with *"unproven"* — respond with *"here is the cheapest observable that moves if you're right"* and measure it immediately.
2. **Look at the picture before trusting the scalar.** Before launching a run and after every run, inspect the actual curved trace geometry and per-block patterns, not just aggregate summary numbers.
3. **Use Lean 4 to lock down what discovery reveals** — never let formal proofs or scalar losses blind us to what the model is actually doing.
