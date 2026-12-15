# Checkpoint retention, December 4, 2026

Marcos asked for the checkpoints to go to Cloudflare and the disk to be freed. Free space was 54 GB (97% used). No research run held the GPU or these files.

Fourteen checkpoint files of finished runs were not in the bucket. Each got a model archive record in `studies/04-round-2-overlap/input-archives/` (`archive_inputs.py make-model`). Each record binds the file's SHA-256 to a source that states it. Each file was then uploaded, read back from R2 and checked against that hash before `release` took the local copy off this disk. `archive_inputs.py restore <record> --fetch` brings any of them back.

| Run | Files | Source stating the hash |
| --- | --- | --- |
| `layerwise-harmony-clean60-v1` | `working/best.gguf` | `result.json` |
| `layerwise-harmony-clean60-v2` | `working/best.gguf` | `live-progress.json` |
| `layerwise-harmony-clean60-v2` | `working/current.gguf` | `working-current.sha256`, written here |
| `subspace-trace-stock-stage-a-v2` | `final-checkpoint/native.bin`, `remainder.f32` | `input-archives/provenance/2026-12-04-final-checkpoints.sha256` |
| `prechoice-trace-stock-stage-a` | `final-checkpoint/native.bin`, `remainder.f32` | same |
| `prechoice-trace-stock-stage-a-cont1` | `final-checkpoint/native.bin`, `remainder.f32` | same |
| `prechoice-trace-stock-stage-a-cont2` | `final-checkpoint/native.bin`, `remainder.f32` | same |
| `io-influence-path-iter1` | `model/io-influence-path-iter1.gguf` | `result.json` |
| `io-influence-path-iter3` | `model/io-influence-path-iter3.gguf` | `result.json` |
| `joint-pristine-stock-origin` | `final-checkpoint/native.bin` | `result.json` |

The eight `final-checkpoint` hashes are also in each run's untracked `final-checkpoint/state.json`, and the hashes in the provenance file match them. The records do not cite `state.json`. The pre-commit gate re-checks every run that has a staged file inside its folder. Those four runs' declarations cite historical inputs that were never in git, so committing `state.json` failed the gate with 148–190 violations. The provenance file sits inside the archive registry, which the snapshot exports without re-checking any run.

Four of the released files were restored the same night: iter1's and iter3's model and the two harmony `best.gguf`. `ro-checkpoint-fs-weightspace.service`, the researcher-weightspace study's read-only checkpoint view, lists them in `<home>/.local/share/weightspace-study-ops/manifests/checkpoints.tsv` and still held the deleted files open. Check that manifest before releasing a model file. Their records and bucket copies stay.

`/tmp/r2-d1` was a download of the bucket checkpoint `gguf-bf16-physics-background-edit-2026-11-07`, made for the Faraday P2 probe. Its three files matched the hashes in `records/checkpoints.json`, so it was deleted.

## Trace folders no run declares as input

Seven run folders are declared as input by no other run: `layerwise-harmony-clean60-v2`, `layerwise-harmony-clean60-v1`, `prechoice-trace-stock-stage-a-cont5`, `proportional-ratio-stock-stage-a`, `subspace-trace-stock-stage-a`, `prechoice-trace-stock-stage-a-cont3` and `subspace-trace-stock-stage-a-cont1`. Each folder went to the bucket whole with `torad-research traces upload`. `traces verify` then read every file back (620, 83, 7,390, 359, 61, 226 and 366 files, all matching). Only after that were the bulk captures over 1 MB deleted: 590 files, 44.6 GB. Every `.json`, `.log`, `.md`, `.txt`, `.png`, `.html` and `.gguf` stayed. The study's view reads only `.gguf` and `.json` files. `torad-research traces download <path>` brings any of it back.

## What stays here

About 75 GB of captures that finished runs declare as input stay on this disk: `wide-overlap`, `sent-overlap`, the iter1 and iter3 captures, `success-set-reference-original` and the vector-chance runs. Archiving one of them needs a membership record through `archive_inputs.py make`. The Stock Clean-60-v2 baseline in `io-influence-path-clean60-multipass/baseline/` stays because current runs reuse it. `runs/a2-path/model/a2-path.gguf` is restored on purpose (its `archive.json`), and many declarations name `runs/controlled-bf16-4/model/controlled-bf16-4.partial`.
