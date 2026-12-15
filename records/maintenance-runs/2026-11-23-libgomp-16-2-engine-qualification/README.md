# Host `libgomp1 16.2.0-3ubuntu1` Native Engine Bitwise Parity Qualification (2026-11-23)

On November 21, 2026 at 02:07:00 CT (`/var/log/dpkg.log`), Ubuntu upgraded `libgomp1:amd64` from `15.2.0-4ubuntu4` (`fa075918dc2e...`) to `16.2.0-3ubuntu1` (`8a858bb9acb1...`). As documented in `records/development/2026-11-12-path-forward/README.md` (line 2525), because `dependencies/engine-f089c9c-sm120-kept/libggml-base.so.0.21.0` resolves `libgomp.so.1` from `/usr/lib/x86_64-linux-gnu/`, that OS package upgrade changed the composite `generation_engine.Generation().record` digests:

- `generation_sha256`: `27544c96710f...` → `957eba6782bd1dbe2cdfc098311503c0448ce3bd0c3773e00b1daff8d79c1fdf`
- `engine_sha256` (`libraries_sha256`): `8c8b96aaa287...` → `7d7e25e980ab2ff038cbbcfa836e00d17dbbb24f4020919dcb364cc8beb34783`

All five research engine libraries (`libggml-base.so.0`, `libggml-cpu.so.0`, `libggml-cuda.so.0`, `libggml.so.0`, `libllama.so.0`), the recorder binary (`dependencies/recorder-workers/observe-stream-workers`, `5c893cd7...`), and all scheduler settings (`GGML_SCHED_EVAL_KEPT=1`, `GGML_CUDA_DISABLE_FUSION=1`, `OBSERVE_STREAM_WORKERS=3`) are bit-for-bit unchanged.

## Bitwise Parity Verification on Pristine Stock (GPU 0, `discovery-05-channel-h1`)

Running `observe-stream-workers` on `models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf` with `studies/04-round-2-overlap/runs/joint-pristine-stock-origin/cases.json` on physical GPU 0 (`RTX 5080`) under `libgomp1 16.2.0-3ubuntu1` reproduced the November 18 `joint-pristine-stock-origin` capture bit-for-bit:

- `stream.f32` SHA-256: `4cd515c89ce6ece7b7b00b4c0ff3960ee1238f53985ac268fd443840a55c6980` (**exact match**)
- `stream.jsonl` SHA-256: `b7e277ff9e1ecc35bf0bd90a0b9dfd3153ce9045a247ddb6f24f287c6bb78756` (**exact match**)

The machine-readable binding is in `qualification.json`.
