# Cloudflare R2 Storage Cleanup & Verification Record (November 28, 2026)

- **Date:** November 28, 2026 (19:15–20:18 CT)
- **Goal:** Safely upload, remote-byte verify, and release completed/historical bulk research arrays and checkpoints to Cloudflare R2 (`torad-research`), restoring host `/` disk headroom while keeping active GPU-0 run `io-influence-path-clean60-multipass`, `joint-pristine-stock-origin`, `io-influence-path-localized.gguf`, and all small JSON records local.
- **Result:** **`+217.5 GB` verified in R2 and safely released locally**; `/` moved from **`73 GiB` free (`96%` used)** to **`275 GiB` free (`85%` used)**, with `verify_round2.py` reporting **`round-2 verifier: no drift`**.

---

## Verified Waves Summary

| Wave | Scope | Files | Size (GB) | Verification & Release Path | Status |
|---|---|---:|---:|---|---|
| **1A** | Historical GGUF checkpoint | 1 | `9.31` | `archive_inputs.py` `42646d7012c5-model.gguf.json` | Verified & released |
| **1B** | Historical `native.bin` checkpoint | 1 | `9.26` | `archive_inputs.py` `ce37dfcf1051-native.bin.json` | Verified & released |
| **1C** | `prechoice-trace-stock-stage-a-cont5` `native.bin` + `remainder.f32` | 2 | `16.79` | `torad-research traces upload` + `verify` (`wave1-cont5-upload.log`, `wave1-cont5-verify.log`) | Verified & released |
| **2A** | Historical `original` trace bulk | 432 | `9.56` | `archive_inputs.py` `89316e5cc00c-original.json` | Verified & released |
| **2B** | Historical `baseline` trace bulk | 352 | `44.03` | `archive_inputs.py` `70985a4de25b-baseline.json` | Verified & released |
| **3A** | Historical input overlap arrays | 270 | `76.36` | Fresh `traces verify` + `archive_inputs.py` `0ac0603daa26-inputs.json` (`wave3a-input-overlap-270.txt`, `wave3a-verify.log`) | Verified & released |
| **3B** | Uncited `.f32` arrays in `io-influence-iter3-identical-tokens/{iter3,original/half0}` & `io-influence-path-localized/{identical-tokens,baseline}` (all JSONs & `io-influence-path-localized.gguf` retained local) | 840 | `52.17` | `torad-research traces upload` + `verify` (`840 verified`, `0 failed`; `wave3b-uncited-840.txt`, `wave3b-upload.log`, `wave3b-verify.log`) | Verified & released |
| **Total** | | **1,898** | **`217.48`** | Every file passed fresh remote-byte R2 hash verification prior to local unlink | **COMPLETE** |

---

## Final Integrity Checks (20:18 CT)
- `df -h /`: `/dev/nvme0n1p2  1.8T  1.5T  275G  85% /`
- `python3 code/signal-trace/pipeline/research_guard/verify_round2.py`: `round-2 verifier: no drift`
- Retained local untouched: active `studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/`, `studies/04-round-2-overlap/runs/joint-pristine-stock-origin/final-checkpoint/` (`8.7 GB`), `io-influence-path-localized.gguf`, and all sealed inputs (`reserved-40b` untouched).
