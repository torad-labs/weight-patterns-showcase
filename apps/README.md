# Weight Patterns workspaces

Run from the repository root with Python 3.10 or newer:

```bash
python3 apps/serve.py
```

Open [the launcher](http://127.0.0.1:8090/). Use `--port` to change the port.
The server is read-only and binds to loopback. Stop it with Ctrl+C. The
[shared runtime](shared/README.md) includes the local styles, fonts, React and Torad
components. No model files, CDN or GPU job are required.

| Workspace | What to inspect |
| --- | --- |
| [Faraday observatory](faraday-observatory/README.md) | Rotate the projected P2 field, compare seven checkpoints and inspect the k1–k8 proofs. The [offline page](faraday-observatory/index.html) also opens directly. |
| [Influence observatory](influence-observatory/README.md) | Examine Fisher pass summaries, carrier separation, relay and polarity, and proof sources. |
| [Trace paths](trace-path-card/README.md) | Follow a fixed-history comparison across 70 merges. Pin a merge and switch cohorts. |
| [Run monitor](run-monitor/README.md) | Search declarations and results. Local progress logs enable the live lineage inspector. |
| [Decode replay](decode-replay/README.md) | Inspect recorded block intervals or import a local replay bundle. |
| [Decode machine](decode-machine/README.md) | Step through a measured decode and a separate, illustrative teaching example. Requires the optional build below. |

The individual Python workspaces also run separately. See their guides for ports
and optional inputs. Only serve a checkout and local records you trust.

## Optional 3D machine build

With Bun and Node 22.12 or newer:

```bash
bun install --cwd apps/decode-machine --frozen-lockfile
```

```bash
bun run --cwd apps/decode-machine build:torad
```

Reload the launcher. The build lives in the ignored `dist` folder. For development,
the regular Vite dev server also hosts both machine pages at its own root.

## Checks

```bash
for dir in apps/faraday-observatory apps/influence-observatory apps/run-monitor apps/trace-path-card apps/shared; do python3 -m unittest discover -s "$dir" || exit 1; done
```

```bash
node --test apps/decode-replay/*.test.js
```

```bash
bun run --cwd apps/decode-machine test
```

The machine build checks TypeScript. See [Faraday](faraday-observatory/README.md)
for the deterministic rebuild command.
