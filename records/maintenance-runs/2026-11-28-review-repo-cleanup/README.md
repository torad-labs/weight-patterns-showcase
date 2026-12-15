# November 28 repository cleanup

Scope: reclaim local disk from the stopped shared-gap run without losing its evidence, and put the November 27–28 findings where readers find the current work. No research run or GPU work was started.

## Before cleanup

`df -h /`: `/dev/nvme0n1p2  1.8T  1.6T  106G  94% /` (113,299,673,088 bytes available). The disk survey and declaration inventory covered 250 declarations and found 307.6 GiB of locally present declared inputs. No Round Two declaration was executing; the separately owned Stock diagnostic was excluded. The inventory used declared paths and last-read times to find candidates, not as proof that they were safe to release.

The disk survey excluded both reserved directories and the sibling diagnostic; the declaration inventory excluded both reserved directory names. An early Git status/search still attempted reserved-path directory or attribute lookups and received permission denials. Those broad commands were not reused. No reserved data was deliberately opened, copied, changed, or released.

## What stayed and what moved

- The iter1 Stock Half-0 baseline and the localized milestone GGUF stayed local. The stopped shared-gap run’s small records, including the baseline index and pass 3 edit and score records, stayed local. No Half-1/no-fit arrays were selected.
- Moved 12 local stdout/stderr logs (3,408,242 bytes) into `logs/` in the [cont5 development evaluation](../../development/2026-11-24-cont5-dev-cohort-eval/), [cont5 transfer evaluation](../../development/2026-11-24-cont5-fresh-transfer-eval/), and [subspace Stage A evaluation](../../development/2026-11-24-subspace-stage-a-eval/) folders. Their scripts and tracked results were not changed.
- Kept the November 24 visualization outputs at the locations used by their viewer index and generators. Kept untracked registry inventories, verification records, release receipts and other run evidence in place. No scratch artifacts were identified as safe to discard.

## Indexes

Updated the [repo README](../../../README.md), [Round Two runs list](../../../studies/04-round-2-overlap/ROUND-2.md#runs), [findings index](../../KNOWN.md), [archive index](../../../studies/04-round-2-overlap/input-archives/README.md) and [paper index](../../../reports/descent-trace-repair/README.md). The November 27 identical-token discovery, the November 28 localized edit tag, the descriptive native generation check and the ordinary-prompt spillover finding are distinct. The paper is still held. No change to `STATE.md`, the method, or its verifier.

## R2 and local release

**Shared-gap pass 3 model:** uploaded 1 file (9,311,304,896 bytes, 0 failed), verified against the full bucket readback at 3:35:01 PM CT, and released at 3:35:03 PM CT. Its SHA-256 is `13bd1e8837cd8dd8f0a61d0b1fb6004c3b62506be17cc6b2e7a86ecdfa992223`, matching the pass 3 write record; the exact bucket key is `traces/04-round-2-overlap/runs/io-influence-path-shared-gap/pass-3/model.gguf`. Upload · Readback · Release · Inventory and restore command. Available space measured after this release: 115G.

**Shared-gap Stock Half-0 baseline:** uploaded all 140 `.f32` arrays (8,500,040,360 bytes, 0 failed), verified against the full bucket readback at 3:38:30 PM CT, and released at 3:38:32 PM CT. The inventory enumerates the exact keys below `traces/04-round-2-overlap/runs/io-influence-path-shared-gap/baseline/` and their SHA-256 values. The membership source `index.json` stayed local. Upload · Readback · Release · Inventory and restore command.

## After cleanup

`df -h /`: `/dev/nvme0n1p2  1.8T  1.6T  123G  93% /` (131,197,538,304 bytes available). The two release receipts account for **141 files and 17,811,345,256 logical bytes** (16.59 GiB). The filesystem’s available space increased by 17,897,865,216 bytes; this is a shared host, so that delta also includes unrelated changes. The expected disk space returned without `held_deleted.py free`.

The post-release Round Two verifier exited 0 and printed `round-2 verifier: no drift`. The doc diff passed `git diff --check`. No changes were staged or committed.
