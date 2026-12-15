# Cloudflare R2 Weights & Bulk Data Archival and Disk Cleanup — December 12–13, 2026

## Summary

Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`) hit `ENOSPC` during its first `Pass 0` `observe-stream` capture on December 12 at `22:47 CT` when `/` (`/dev/nvme0n1p2`, `1.8 TiB`) reached `100%` (`0 B` non-root available).

Across eight verified categories, **`361.66 GB` (`336.83 GiB`)** was archived to Cloudflare R2 (`torad-research` bucket), verified byte-for-byte via full remote SHA-256 readback (`torad-research verify` / `traces verify`), and released locally — keeping `/` healthy while passing `purity_guard.py --strict` (`0` violations) and `verify_round2.py` (`round-2 verifier: no drift`).

---

## Released Inventory & R2 Verification Receipts

| Category | Bulk Files Released | Freed (`GB` / `GiB`) | Manifest / Receipt | R2 Restore Command |
|---|---:|---:|---|---|
| **1. Sealed Track I-A (`layerwise-harmony-clean60-v3-69core-fisher`)** (`working/best.gguf`, `working/current.gguf`, `baseline-bg/*.f32`; `165/165` files verified in R2, all JSON/JSONL/logs retained locally) | `142` | `19.94 GB` / `18.57 GiB` | [track1a-v3-r2-manifest.json](track1a-v3-r2-manifest.json) | `TORAD_RESEARCH_TRACES=$PWD/studies torad-research traces download 04-round-2-overlap/runs/layerwise-harmony-clean60-v3-69core-fisher` |
| **2. Held FUSE Checkpoint Descriptors + Operator `backing/*.gguf`** (`a2-path.gguf`, `iter1.gguf`, `iter3.gguf`, `harmony-v1/working/best.gguf`, `harmony-v2/working/best.gguf` unmounted from idle `ro-checkpoint-fs-weightspace.service`, plus `io-influence-path-localized.gguf` and `d1-attention-output-16.gguf` freshly verified against R2) | `7` | `65.18 GB` / `60.70 GiB` | [backing-and-held-fds-r2-manifest.json](backing-and-held-fds-r2-manifest.json) | `python3 code/signal-trace/pipeline/research_guard/archive_inputs.py restore <record> --fetch` / `torad-research download` |
| **3. Quarantined Nov-24 Afternoon Pilot (`quarantine-2026-11-24-afternoon-pilot/records/development`)** (`411/411` files uploaded & byte-verified in R2; `34` `>1 MB` `.bin`/`.f32`/`.npy` files unlinked, all `377` `.md`/`.py`/`.json`/`.jsonl`/`.log` files kept locally) | `34` | `171.35 GB` / `159.58 GiB` | [quarantine-2026-11-24-r2-manifest.json](quarantine-2026-11-24-r2-manifest.json) | `TORAD_RESEARCH_TRACES=<home>/Documents/dev/research torad-research traces download quarantine-2026-11-24-afternoon-pilot/records/development` |
| **4. Strictly Uncited Finished Run `.f32` Captures (`studies/04-round-2-overlap/runs/`)** (`proportional-ratio-stock-calibration*`, `prechoice-trace-stock-*`, `subspace-trace-stock-*`, `io-influence-path-iter3/own`; cross-checked against `declared_inputs.py` so zero declared input of any run was touched; all `.json`/`.jsonl`/`.log` retained locally) | `13` | `12.91 GB` / `12.03 GiB` | [uncited-f32-r2-manifest.json](uncited-f32-r2-manifest.json) | `TORAD_RESEARCH_TRACES=$PWD/studies torad-research traces download <store_rel>` |
| **5. Disposable Scratch & Temporary `/tmp/wp-rank8-worktree`** (`v4` aborted `Pass-0` scratch `26.46 GB`, `v3/working/ef-remainder` `3.55 GB`, `/tmp/wp-rank8-worktree` `2.37 GB` with `code/` diff saved in wp-rank8-worktree-code.patch) | scratch | `32.38 GB` / `30.16 GiB` | wp-rank8-worktree-code.patch | Regenerable scratch / git branch `perf/rank8-eigenbasis-solver` |
| **6. Sealed Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`)** (`working/best.gguf` SHA `64f182d7…`, `working/current.gguf` SHA `776db7c8…`, `baseline-bg/*.f32`, `passes/*`; `265/265` files uploaded & byte-verified in R2 after full post-run evaluation, plus `3.55 GB` disposable `working/ef-remainder` removed; all JSON/JSONL/logs retained locally) | `238` | `19.96 GB` / `18.59 GiB` | [track1b-v4-r2-manifest.json](track1b-v4-r2-manifest.json) | `TORAD_RESEARCH_TRACES=$PWD/studies torad-research traces download 04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone` |
| **7. Sealed Track I-C (`layerwise-harmony-clean60-v5-69core-floored-ridge`)** (`working/best.gguf` Pass 5 SHA `8272aef0…`, `working/current.gguf` Pass 7 SHA `3cc013d2…`, `baseline-bg/*.f32`, `passes/*`; `305/305` files uploaded & byte-verified in R2 after full 6-stage remote RTX-5090 evaluation and CloudRift teardown; all JSON/JSONL/logs retained locally) | `270` | `19.96 GB` / `18.59 GiB` | [track1c-v5-r2-manifest.json](track1c-v5-r2-manifest.json) | `TORAD_RESEARCH_TRACES=$PWD/studies torad-research traces download 04-round-2-overlap/runs/layerwise-harmony-clean60-v5-69core-floored-ridge` |
| **8. Sealed Track I-D (`layerwise-harmony-clean60-v6-69core-stock-zero-dz`)** (`working/best.gguf` Pass 7 SHA `db85bdb4…`, `working/current.gguf` Pass 9 SHA `17167bc8…`, `baseline-bg/*.f32`, `passes/*`; `408/408` files uploaded & byte-verified in R2 after full 6-stage remote RTX-5090 evaluation and CloudRift teardown, plus disposable `working/ef-remainder` removed; all JSON/JSONL/logs retained locally) | `357` | `19.98 GB` / `18.61 GiB` | [track1d-v6-r2-manifest.json](track1d-v6-r2-manifest.json) | `TORAD_RESEARCH_TRACES=$PWD/studies torad-research traces download 04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz` |
| **Total** | **`1,061` + scratch** | **`361.66 GB` / `336.83 GiB`** | `round-2 verifier: no drift` | `/` healthy (`0` active rentals) |

---

## Guard Verification

- `python3 code/signal-trace/pipeline/research_guard/purity_guard.py --strict` → `purity-guard: CLEAN — 0 violations, 0 exceptions`
- `python3 code/signal-trace/pipeline/research_guard/verify_round2.py` → `round-2 verifier: no drift`
- Sealed `reserved-40b` was never opened, listed, or traversed.
- Stock base model (`models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf`) and reused `Clean-60-v2` Stock Half-0 baseline (`studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline`) remain intact locally for Track I-B.
