# Trace paths

```bash
python3 apps/trace-path-card/trace_path_card.py
```

Open http://127.0.0.1:8093/. Inspect a merge by pointer or arrow key, pin it, and
compare Half 0 and Half 1 from the [localized edit](../../studies/04-round-2-overlap/runs/io-influence-path-localized/).
The default comparison uses [Run C](../../studies/04-round-2-overlap/runs/io-influence-path-clean60-c-livediff/).
These are **fixed-history** measurements. Smaller distance is not evidence of a
correct freely generated answer. The stock norm profile is included beside the reader.

Use `--run DIR` for a compatible archive or local live-progress.json, repeat
`--compare LABEL=DIR` for references, or use `--json` for a single snapshot.
No external feed service, weights or trace arrays are required.
