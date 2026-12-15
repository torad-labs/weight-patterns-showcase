#!/usr/bin/env python3
"""Stage 1A Probe 3: Direct Weight-Space Reading of Stock Gemma 4 E2B & Archived Weight Edits.

Reads `google_gemma-4-E2B-it-bf16.gguf` directly via mmap (zero GPU, feather-light RAM) to inspect:
  1. Complete architectural & weight-scale anatomy across all 35 layers:
     - `layer_output_scale`, RMSNorm scales (`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`, `q_norm`, `k_norm`),
     - Per-Layer Embedding (`per_layer_token_embd`, `inp_gate`, `proj`) norms & spectra,
     - Attention (`attn_q`, `attn_k`, `attn_v`, `attn_output`) & shared-KV bottleneck (`L13` sliding, `L14` global -> `L15..34`),
     - GeGLU FFN (`ffn_gate`, `ffn_up`, `ffn_down`) neuron geometry: row norms, `cos(gate_j, up_j)` distribution
       (quadratic squaring neurons vs orthogonal conditional-routing gates!), dead/hyper-active neurons, spectral structure.
  2. Where existing repairs (`D1`, `E->T` attn/ffn transplants, `a2-path`, `iter3`, `harmony_v1`, `harmony_v2`)
     actually land inside Stock's native weight geometry (which heads, which singular modes, which GeGLU neurons!).
"""
from __future__ import annotations

import json
from pathlib import Path
import gguf
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
STOCK_PATH = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"


def tensor_to_f32(t: gguf.ReaderTensor) -> np.ndarray:
    """Losslessly view mmap'd GGUF BF16 or F32 tensor as float32 numpy array (reversed GGUF shape -> PyTorch out x in)."""
    # GGUF shape is [ne0, ne1, ...]; numpy data from gguf reader already has reversed shape or raw bytes:
    arr = t.data
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return np.asarray(arr, dtype=np.float32)
    elif t.tensor_type == gguf.GGMLQuantizationType.BF16:
        # arr is uint8 with last dim * 2 bytes or uint16 depending on gguf version
        u16 = arr.view(np.uint16)
        # Check shape match
        return torch.from_numpy(np.array(u16, copy=True)).view(torch.bfloat16).float().numpy()
    else:
        raise ValueError(f"Unsupported tensor type {t.tensor_type} for {t.name}")


def main() -> None:
    reader = gguf.GGUFReader(str(STOCK_PATH), "r")
    print("=== 1. GGUF METADATA & GLOBAL ARCHITECTURE ===")
    for k, field in sorted(reader.fields.items()):
        if any(w in k for w in ("gemma", "block", "embed", "head", "kv", "sliding", "rope", "layer", "ffn", "vocab")):
            try:
                val = field.contents()
                if isinstance(val, list) and len(val) > 12:
                    val = f"list(len={len(val)}, head={val[:6]}...{val[-4:]})"
                print(f"  {k}: {val}")
            except Exception as e:
                print(f"  {k}: <{e}>")

    tmap = {t.name: t for t in reader.tensors}
    print(f"\nTotal tensors in Stock GGUF: {len(tmap)}")
    top_names = [n for n in sorted(tmap) if not n.startswith("blk.")]
    for n in top_names:
        t = tmap[n]
        print(f"  Global tensor: {n:<32} shape={list(t.shape)} type={t.tensor_type.name}")
    blk0 = [n for n in sorted(tmap) if n.startswith("blk.0.")]
    blk14 = [n for n in sorted(tmap) if n.startswith("blk.14.")]
    blk15 = [n for n in sorted(tmap) if n.startswith("blk.15.")]
    print("  blk.0 tensors :", [(n, list(tmap[n].shape), tmap[n].tensor_type.name) for n in blk0])
    print("  blk.14 tensors:", [(n, list(tmap[n].shape), tmap[n].tensor_type.name) for n in blk14])
    print("  blk.15 tensors:", [(n, list(tmap[n].shape), tmap[n].tensor_type.name) for n in blk15])

    # 2. Layer-by-layer scalar & norm anatomy across all 35 blocks!
    print("\n=== 2. 35-LAYER WEIGHT ANATOMY OF STOCK GEMMA 4 E2B ===")
    hdr = (
        f"{'L':>2} {'Type':<4} {'OutScale':>8} | {' aNorm':>6} {'paNorm':>6} {' fNorm':>6} {'pfNorm':>6} "
        f"{' qNorm':>6} {' kNorm':>6} | {'|Wq|F':>6} {'|Wk|F':>6} {'|Wv|F':>6} {'|Wo|F':>6} "
        f"| {'|Wgate|':>7} {'|Wup|':>7} {'|Wdn|':>7} {'cos(g,u)':>8} {'|cos|>0.3':>9} | {'|PLE_g|':>7} {'|PLE_p|':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    # Extract windowing pattern from metadata if present
    win_field = reader.fields.get("gemma4.attention.sliding_window_pattern") or reader.fields.get("gemma4.sliding_window_pattern")
    for l in range(35):
        has_kv = f"blk.{l}.attn_k.weight" in tmap
        wq = tensor_to_f32(tmap[f"blk.{l}.attn_q.weight"])
        # Check head width from q_norm shape!
        qn = tensor_to_f32(tmap[f"blk.{l}.attn_q_norm.weight"])
        is_global = (qn.size == 512)  # Gemma 4 uses 512 head dim on global layers and 256 on sliding!
        ltype = ("G-KV" if has_kv else "G-sh") if is_global else ("S-KV" if has_kv else "S-sh")

        oscale = float(tensor_to_f32(tmap[f"blk.{l}.layer_output_scale.weight"]).reshape(-1)[0]) if f"blk.{l}.layer_output_scale.weight" in tmap else 1.0
        an = float(np.sqrt(np.mean(tensor_to_f32(tmap[f"blk.{l}.attn_norm.weight"]) ** 2)))
        pan = float(np.sqrt(np.mean(tensor_to_f32(tmap[f"blk.{l}.post_attention_norm.weight"]) ** 2)))
        fn = float(np.sqrt(np.mean(tensor_to_f32(tmap[f"blk.{l}.ffn_norm.weight"]) ** 2)))
        pfn = float(np.sqrt(np.mean(tensor_to_f32(tmap[f"blk.{l}.post_ffw_norm.weight"]) ** 2)))
        qnv = float(np.sqrt(np.mean(qn ** 2)))
        knv = float(np.sqrt(np.mean(tensor_to_f32(tmap[f"blk.{l}.attn_k_norm.weight"]) ** 2))) if f"blk.{l}.attn_k_norm.weight" in tmap else 0.0

        nq = float(np.linalg.norm(wq))
        nk = float(np.linalg.norm(tensor_to_f32(tmap[f"blk.{l}.attn_k.weight"]))) if has_kv else 0.0
        nv = float(np.linalg.norm(tensor_to_f32(tmap[f"blk.{l}.attn_v.weight"]))) if has_kv else 0.0
        no = float(np.linalg.norm(tensor_to_f32(tmap[f"blk.{l}.attn_output.weight"])))

        wg = tensor_to_f32(tmap[f"blk.{l}.ffn_gate.weight"])  # shape (n_ff, 1536)
        wu = tensor_to_f32(tmap[f"blk.{l}.ffn_up.weight"])    # shape (n_ff, 1536)
        wd = tensor_to_f32(tmap[f"blk.{l}.ffn_down.weight"])  # shape (1536, n_ff)
        ng, nu, nd = float(np.linalg.norm(wg)), float(np.linalg.norm(wu)), float(np.linalg.norm(wd))

        # Per-neuron cosine between gate read vector g_j and up read vector u_j!
        gnorms = np.linalg.norm(wg, axis=1)
        unorms = np.linalg.norm(wu, axis=1)
        dots = np.sum(wg * wu, axis=1) / np.maximum(gnorms * unorms, 1e-12)
        mean_abs_cos = float(np.mean(np.abs(dots)))
        frac_high = float(np.mean(np.abs(dots) > 0.30))

        ple_g = float(np.linalg.norm(tensor_to_f32(tmap[f"blk.{l}.inp_gate.weight"]))) if f"blk.{l}.inp_gate.weight" in tmap else 0.0
        ple_p = float(np.linalg.norm(tensor_to_f32(tmap[f"blk.{l}.proj.weight"]))) if f"blk.{l}.proj.weight" in tmap else 0.0

        print(
            f"{l:2d} {ltype:<4} {oscale:8.5f} | {an:6.2f} {pan:6.2f} {fn:6.2f} {pfn:6.2f} "
            f"{qnv:6.2f} {knv:6.2f} | {nq:6.1f} {nk:6.1f} {nv:6.1f} {no:6.1f} "
            f"| {ng:7.1f} {nu:7.1f} {nd:7.1f} {mean_abs_cos:8.4f} {frac_high:8.1%} | {ple_g:7.1f} {ple_p:7.1f}"
        )


if __name__ == "__main__":
    main()
