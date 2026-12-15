# Influence observatory

```bash
python3 apps/influence-observatory/influence_organization_observatory.py
```

Open http://127.0.0.1:8097/. Drag the illustrative carrier field or focus it and use
arrow keys. The default [Track I-D run](../../studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz/result.json)
has nine archived passes, not a live matrix stream. The pass comparison distinguishes
the selected checkpoint from the final pass.

The other views read [development records](../../records/development/) and [Lean sources](../../spec/lean/).
Track V uses the paired margin changes in the exported external and panel files,
following [the analysis](../../records/development/2026-12-12-track5-sealed-69core-attribution/analyze5.py).
The app does not run proofs, solvers or models. To inspect a local telemetry folder,
use `--run DIR` with a matching live-progress.json and optional pass build logs.
