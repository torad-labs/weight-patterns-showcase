# Finished io-influence runs' bulk moved to the bucket, November 27, 2026

Why: free disk had to stay above about 80 GiB (splice-lead, at Marcos's word), and four finished runs held their
regenerable bulk here: the edited models, the 60-answer own-traces of each final evaluation, and pass2's baseline.

What left this disk, 1,344 files, 117,273,874,397 bytes:

| Folder | Files | Bytes |
|---|---:|---:|
| `io-influence-path-pass2/baseline` | 141 | 8,500,047,626 |
| `io-influence-path-pass2/model` | 1 | 9,311,304,896 |
| `io-influence-path-pass2/own-traces` | 300 | 20,314,025,055 |
| `io-influence-path-iter1/own-traces` | 300 | 20,720,512,315 |
| `io-influence-path-iter2/model` | 1 | 9,311,304,896 |
| `io-influence-path-iter2/own-traces` | 300 | 20,438,415,449 |
| `io-influence-path-iter3/model` | 1 | 9,311,304,896 |
| `io-influence-path-iter3/own-traces` | 300 | 19,366,959,264 |

Every run's records (declaration, edit, evaluation, result) stay. No declaration names a released folder as an input:
the runs that resumed on earlier work (iter2, iter3, shared-gap) name `io-influence-path-iter1/baseline` and
`io-influence-path-iter1/model`, which stay on disk. No file had a second name on disk.

How: two batches. `torad-research traces upload` sent each (`batch1-upload.log`: 743 files, 67.9 GB;
`batch2-upload.log`: 601 files, 49.4 GB), then `traces verify` read every file back and matched its SHA-256
(`batch1-verify.log`: 743 verified; `batch2-verify.log`: 601 verified). `release.py` checked every file in a batch
before removing any: listed as verified, size matching what was read back, not changed since the verify log was
written, one name on disk. `released.jsonl` has one line per file with its bucket key and restore command.

After: free disk was 138 GB after the first batch (`df` at the end of its release) and 183 GB after the second. Claude Desktop's virtiofsd holds none of the released files
(`held_deleted.py look`: only its own memory regions), so nothing needed `free`.

Restore any file: `TORAD_RESEARCH_TRACES=$PWD/studies torad-research traces download <path under studies/>`.
