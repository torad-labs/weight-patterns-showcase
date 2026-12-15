#!/usr/bin/env python3
"""Read-only 35-layer post-norm silent denominator-sink & harmony_v2 perturbation scan.

Preserves the exact read-only weight-inspection experiment executed in transcript Steps 221-230
(`task-223` and `task-228`, December 2, 2026 04:54-04:56 AM CT) following `researcher-challenger`'s
Stock FFN20 row 1207 observation.
"""
from __future__ import annotations

import json
from pathlib import Path
import gguf
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
STOCK_GGUF = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"
HV2_GGUF = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"
OUT_JSON = Path(__file__).resolve().parent.parent / "post_norm_denominator_sinks.json"


def load_tensor(tmap: dict[str, gguf.ReaderTensor], name: str) -> np.ndarray:
    t = tmap[name]
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        u16 = np.frombuffer(t.data, dtype=np.uint16).reshape(t.shape[::-1])
        return torch.from_numpy(u16.copy()).view(torch.bfloat16).float().numpy()
    return np.array(t.data, dtype=np.float32).reshape(t.shape[::-1])


def main() -> None:
    reader0 = gguf.GGUFReader(str(STOCK_GGUF))
    tmap0 = {t.name: t for t in reader0.tensors}

    layers = []
    ffn_sink_count = 0
    attn_sink_count = 0
    for l in range(35):
        wd = load_tensor(tmap0, f"blk.{l}.ffn_down.weight")
        pfn = load_tensor(tmap0, f"blk.{l}.post_ffw_norm.weight")
        rn = np.linalg.norm(wd, axis=1)
        idx = int(np.argmax(rn))

        wa = load_tensor(tmap0, f"blk.{l}.attn_output.weight")
        pan = load_tensor(tmap0, f"blk.{l}.post_attention_norm.weight")
        rna = np.linalg.norm(wa, axis=1)
        idxa = int(np.argmax(rna))

        is_ffn_sink = abs(float(pfn[idx])) < 0.02
        is_attn_sink = abs(float(pan[idxa])) < 0.02
        ffn_sink_count += int(is_ffn_sink)
        attn_sink_count += int(is_attn_sink)

        layers.append(
            {
                "layer": l,
                "ffn_down_max_row": {
                    "dim": idx,
                    "row_norm": round(float(rn[idx]), 4),
                    "median_row_norm": round(float(np.median(rn)), 4),
                    "post_ffw_norm_val": round(float(pfn[idx]), 6),
                    "median_abs_post_ffw_norm": round(float(np.median(np.abs(pfn))), 4),
                    "is_muted_sink_lt_0p02": is_ffn_sink,
                },
                "attn_output_max_row": {
                    "dim": idxa,
                    "row_norm": round(float(rna[idxa]), 4),
                    "median_row_norm": round(float(np.median(rna)), 4),
                    "post_attention_norm_val": round(float(pan[idxa]), 6),
                    "median_abs_post_attention_norm": round(float(np.median(np.abs(pan))), 4),
                    "is_muted_sink_lt_0p02": is_attn_sink,
                },
            }
        )

    hv2_sink_moves: dict[str, list[dict[str, float | int]]] = {}
    if HV2_GGUF.exists():
        r2 = {t.name: np.array(t.data, dtype=np.float32) for t in gguf.GGUFReader(str(HV2_GGUF)).tensors if "norm" in t.name}
        for kind in ("post_ffw_norm", "post_attention_norm"):
            sinks_moved = []
            for l in range(35):
                nm = f"blk.{l}.{kind}.weight"
                v0 = load_tensor(tmap0, nm)
                v2 = r2[nm]
                sink_mask = np.abs(v0) < 0.01
                if np.any(sink_mask):
                    idx = int(np.argmin(np.abs(v0)))
                    rel = abs(float(v2[idx] - v0[idx])) / max(abs(float(v0[idx])), 1e-9)
                    sinks_moved.append(
                        {
                            "layer": l,
                            "dim": idx,
                            "stock_val": round(float(v0[idx]), 6),
                            "harmony_v2_val": round(float(v2[idx]), 6),
                            "rel_change_pct": round(100.0 * rel, 3),
                        }
                    )
            sinks_moved.sort(key=lambda x: float(x["rel_change_pct"]), reverse=True)
            hv2_sink_moves[kind] = sinks_moved

    payload = {
        "format": "post-norm-denominator-sink-audit/1",
        "recorded_from_transcript_steps": "221-230 (2026-12-02 04:54-04:56 AM CT)",
        "mode": "strict_read_only_gguf_weight_scan",
        "summary": {
            "ffn_down_max_row_is_muted_sink_lt_0p02_of_35": ffn_sink_count,
            "attn_output_max_row_is_muted_sink_lt_0p02_of_35": attn_sink_count,
            "ffn_down_max_row_is_muted_sink_lt_0p01_of_35": sum(
                1 for r in layers if abs(r["ffn_down_max_row"]["post_ffw_norm_val"]) < 0.01
            ),
            "attn_output_max_row_is_muted_sink_lt_0p01_of_35": sum(
                1 for r in layers if abs(r["attn_output_max_row"]["post_attention_norm_val"]) < 0.01
            ),
        },
        "stock_35_layer_max_rows": layers,
        "harmony_v2_muted_sink_perturbations": hv2_sink_moves,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {OUT_JSON} (ffn_sinks={ffn_sink_count}/35, attn_sinks={attn_sink_count}/35)")


if __name__ == "__main__":
    main()
