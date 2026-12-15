# Run monitor

```bash
python3 apps/run-monitor/live_monitor.py
```

Open http://127.0.0.1:8092/. In a public checkout, search the [run archive](../../studies/04-round-2-overlap/runs/),
open the declaration or recorded result, and select a pass where measurements exist.
A result file is not a claim that the run succeeded.

For live inspection point `--runs-dir` at a trusted local tree of run folders with
progress.jsonl. The monitor switches to the lineage, measurement, answer,
provenance and export views. The server binds to loopback. Host probes and the
tracking endpoint are opt-in (`--host-metrics`, `--mlflow-url`).
