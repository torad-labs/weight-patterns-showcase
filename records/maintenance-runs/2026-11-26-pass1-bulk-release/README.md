# io-influence-path-pass1's bulk moved to the bucket, November 26, 2026

Why: the next run (`io-influence-path-shared-gap`) needs about 41 GB of working space, and free disk was 60 GB.

What left this disk: pass1's `own-traces`, `model` and `baseline`, 442 files, 40,268,912,287 bytes. pass1's records
(declaration, edit, evaluation, result) stay. No declaration names the released files: pass2's cites only
`io-influence-path-pass1/result.json`. No file had a second name on disk.

How: `torad-research traces upload` (`wp-pass1-upload.log`: 442 sent, 40.3 GB, 0 failed), then `traces verify`,
which read every file back from the bucket and matched its SHA-256 (`wp-pass1-verify.log`: 442 verified). `release.py`
removed a file only when the verify log listed it, its size matched what was read back, and it had not changed
since the verify log was written. `released.jsonl` has one line per file with its bucket key and restore command.

After: free disk went from 60 GB to 98 GB. Claude Desktop's virtiofsd holds none of the released files
(`held_deleted.py look`), so nothing needed `free`.

Restore any file: `TORAD_RESEARCH_TRACES=$PWD/studies torad-research traces download <path under studies/>`.
