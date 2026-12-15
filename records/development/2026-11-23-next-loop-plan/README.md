# Plan for the Next Training Loop (Review Page)

Prepared November 23, 2026 (CT) for Marcos's review before modifying any trainer source or declaring the next run.

- **Interactive review page:** [`index.html`](index.html)
- **Private GitHub rewind tag created before loop work:** `public-showcase-snapshot-2026-11-22` → commit `aaa89ac814ac6cc86c5c69959395f2416a5a86d3` on `https://github.com/torad-labs/weight-patterns.git` (`PRIVATE`)

## What the page covers

1. **Interactive 11-revision post-mortem (`recheck.py` / `lineage.json`):** Shows why `joint-stock-prechoice-training` → `streamed-recovery-5` reported a −25.7% logged decrease while carried loss ended +22.6% above stock (preserved-op loss 51× stock, whole-trace loss 13.2× stock, 3/3 descents wrong by revision 3).
2. **Combined objective & carried-loss invariant:** `L_diff = L_trace + lambda_pre * L_pre` in the 538-tensor pullback, paired with `L_carried` charging every unmatched prior cell its last measured weighted squared error.
3. **Dual-descent gradient-cone calibration (`lambda_pre`):** Exact generation-0 gradient-norm and inner-product condition ensuring the combined update strictly descends both `L_trace` and `L_pre` to first order.
4. **Six-step native update cycle, parameter derivation table (`measured_from`, `derivation`, `scales_with`), ordered pre-flight gates, and interactive decision builder.**
