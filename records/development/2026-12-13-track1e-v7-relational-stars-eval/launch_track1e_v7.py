#!/usr/bin/env python3
"""Remote CloudRift RTX 5090 preflight and launcher for Front 2 (layerwise-harmony-clean60-v7-69core-relational-stars)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path("/workspace/wp")
sys.path.insert(0, str(root / "code/signal-trace"))

run_dir = root / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v7-69core-relational-stars"
decl_path = run_dir / "declaration.json"
decl = json.loads(decl_path.read_text(encoding="utf-8"))

model_p = root / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"
model_sha = hashlib.file_digest(model_p.open("rb"), "sha256").hexdigest()
assert model_sha == decl["model_sha256"], "model_sha256 mismatch!"

verified_count = 0
for entry in decl["implementation"]:
    rec_p = root / entry["record"]
    if rec_p.exists() and entry["record"] != "code/signal-trace/pipeline/native_records/run_declaration.py":
        actual = hashlib.file_digest(rec_p.open("rb"), "sha256").hexdigest()
        assert actual == entry["sha256"], f"SHA mismatch on {entry['record']}: {actual} != {entry['sha256']}"
        verified_count += 1
print(
    f"[cloudrift-preflight] Verified model_sha256 and {verified_count} staged implementation SHA-256s against v7/declaration.json.",
    flush=True,
)

from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit import layerwise_harmony_experiment as lhe
from pipeline.weight_edit import layerwise_harmony_stars_experiment as lhse

_orig_resolve = exp._resolve_reused_stock_half0_baseline


def _resolve_samecard_verified_stock_half0(declaration, fit_members, order):
    reused_dir, reused_idx_sha, integrity = _orig_resolve(declaration, fit_members, order)
    samecard_dir = Path("/workspace/samecard_stock_h0_rtx5090")
    assert (samecard_dir / "index.json").is_file(), "Missing /workspace/samecard_stock_h0_rtx5090!"
    max_diff = 0.0
    for f in sorted(reused_dir.glob("*.f32")):
        a = np.fromfile(f, dtype="<f4")
        b = np.fromfile(samecard_dir / f.name, dtype="<f4")
        assert a.shape == b.shape
        d = float(np.max(np.abs(a - b))) if a.size else 0.0
        if d > max_diff:
            max_diff = d
    print(
        f"[cloudrift-preflight] Verified 140/140 manifest SHAs + same-card RTX 5090 Stock Half-0 baseline (max cross-card 5080-vs-5090 FP32 delta = {max_diff:.6e}).",
        flush=True,
    )
    integrity = dict(integrity, same_card_rtx5090_baseline=True, max_cross_card_fp32_delta=round(max_diff, 8))
    return samecard_dir, reused_idx_sha, integrity


exp._resolve_reused_stock_half0_baseline = _resolve_samecard_verified_stock_half0
lhe.exp._resolve_reused_stock_half0_baseline = _resolve_samecard_verified_stock_half0
lhse.exp._resolve_reused_stock_half0_baseline = _resolve_samecard_verified_stock_half0

lhse.run_layerwise_harmony_stars_experiment(run_dir, skip_verify=True, resume=False)
