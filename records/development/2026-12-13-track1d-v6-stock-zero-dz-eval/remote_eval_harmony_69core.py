#!/usr/bin/env python3
"""Parameterized remote RTX-5090 6-stage post-run evaluator for 69-core Harmony runs (`v6`, `v7`).

Runs 100% on the rented CloudRift RTX 5090 (`/workspace/wp`, `< 2.5 GiB` RAM, zero private words,
zero writes inside `studies/04-round-2-overlap/`), reusing same-card Stock baselines across runs on
the same physical card (`/workspace/samecard_stock_h0_rtx5090` + `/workspace/samecard_stock_eval_cache`):
  1. Whole-GGUF byte integrity (`532/532` non-core69 tensors byte-identical to `ORIGINAL_MODEL`,
     `0a = 8/8`, `PLE = 73/73`, `0` NaN/Inf, SVD stable rank, regional sublayer/window breakdown,
     `best.gguf` vs `current.gguf` Frobenius delta cosine, and per-pass ridge/crosstalk audit).
  2. Cross-domain `90`-prompt native greedy generation (`Faraday P2 16`, `Cond30`, `DNA Indel 10`,
     `Arith3D 10`, `Symbolic Unseen Half-1 24`) on same-card `Stock`, `best.gguf`, and `current.gguf`,
     retaining 100% full response texts in `cross_domain_90_responses.json`.
  3-4. Low-memory (`< 2.5 GiB` RAM) strictly unseen `Clean-60-v2` Half-1 identical-token `(Turn, Gain)`
       manifold-tube closure on `best.gguf` and `current.gguf` + `9,999`-permutation
       `compare_identical_token_dirs` (`0a == 0.0` exact on same-card RTX 5090).
  5. `60`-prompt `Clean-60-v2` native greedy generation on same-card `Stock`, `best.gguf`, and
     `current.gguf` (`clean60_responses.json` with full texts).
  6. `30`-prompt Ordinary/General tasks (`18` verifiable + `70`-matrix identical-token computational
     spillover `0a == 0.0`) on same-card `Stock` vs `best.gguf` (`ordinary_responses.json`).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT = Path("/workspace/wp")
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.acquisition.export_stream_traces import StreamRows
from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit import io_influence_ops as io_ops
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit import layerwise_harmony_path as lhp
from pipeline.weight_edit.io_influence_experiment import (
    compare_identical_token_dirs,
    digest,
    load_cohort,
    matrices,
    split_halves,
    weights_of_from_model,
)

SAMECARD_ORIG_H0 = Path("/workspace/samecard_stock_h0_rtx5090")
SAMECARD_CACHE = Path("/workspace/samecard_stock_eval_cache")
SHARED_DIR = Path("/workspace/eval_shared")
TENSORS = ROOT / "studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json"
ARCH = ROOT / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
COHORT = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json"


def now_ct() -> str:
    return datetime.now(ZoneInfo("America/Chicago")).isoformat()


def _bf16_u2_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def _layer_and_kind_of_core69(name: str) -> tuple[int, str]:
    parts = name.split(".")
    layer = int(parts[1])
    kind = "attn_output" if parts[2] == "attn_output" else "ffn_down"
    return layer, kind


def _window_of_layer(layer: int) -> str:
    if layer <= 19:
        return "early_0_19"
    if layer <= 26:
        return "conditioning_20_26"
    return "terminal_27_34"


def verify_core69_gguf_and_extract_deltas(model_path: Path, expected_sha: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    t0 = time.monotonic()
    tensors = json.loads(TENSORS.read_text())
    arch = json.loads(ARCH.read_text())
    entries = g4.classify_inventory(tensors, arch, [1])

    class _StubModel:
        def __init__(self):
            self.layers = int(arch["layers"])
            self.keys_from = self.layers - int(arch["layers_sharing_keys"])
            self.entry_by_name = {e.name: e for e in entries}

    stub = _StubModel()
    editable_69: set[str] = set()
    for l in range(stub.layers):
        for kind in ("attention", "feedforward"):
            editable_69.update(lhp.block_participating_tensors(stub, l, kind, tensor_scope="core69_output_only"))
    assert len(editable_69) == 69
    assert "blk.0.attn_output.weight" not in editable_69

    orig_size = ORIGINAL_MODEL.stat().st_size
    edit_size = model_path.stat().st_size
    if orig_size != edit_size:
        raise ValueError(f"GGUF size mismatch: {orig_size} vs {edit_size}")

    ordered = sorted(tensors.values(), key=lambda d: int(d["offset_bytes"]))
    h_edit = hashlib.sha256()
    non_target_exact = 0
    zero_a_exact_count = 0
    ple_exact_count = 0
    target_changed_tensors = 0
    target_changed_total = 0
    bf16_nan_inf_total = 0
    per_tensor_rows: list[dict[str, Any]] = []
    deltas: dict[str, np.ndarray] = {}

    with ORIGINAL_MODEL.open("rb") as fo, model_path.open("rb") as fe:
        pos = 0
        for info in ordered:
            off = int(info["offset_bytes"])
            nbytes = int(info["bytes"])
            name = info["name"]
            if off > pos:
                gap = off - pos
                bo_gap = fo.read(gap)
                be_gap = fe.read(gap)
                h_edit.update(be_gap)
                if bo_gap != be_gap:
                    raise ValueError(f"Header/padding bytes [{pos}:{off}) modified before {name}!")
                pos = off
            bo = fo.read(nbytes)
            be = fe.read(nbytes)
            h_edit.update(be)
            pos += nbytes

            if name not in editable_69:
                if bo != be:
                    raise ValueError(f"Non-core69 tensor {name} modified!")
                non_target_exact += 1
                if name.startswith("blk.0.attn_") or name == "blk.0.post_attention_norm.weight":
                    zero_a_exact_count += 1
                if ("per_layer" in name) or ("inp_gate" in name) or (".proj.weight" in name):
                    ple_exact_count += 1
            else:
                u_o = np.frombuffer(bo, dtype="<u2")
                u_e = np.frombuffer(be, dtype="<u2")
                diff = int(np.count_nonzero(u_o != u_e))
                bf16_nan_inf_total += int(np.count_nonzero((u_e & 0x7F80) == 0x7F80))

                shape_2d = tuple(int(x) for x in reversed(info["shape"]) if int(x) > 1)
                w_o_f32 = _bf16_u2_to_f32(u_o).reshape(shape_2d)
                w_e_f32 = _bf16_u2_to_f32(u_e).reshape(shape_2d)
                dw_f64 = w_e_f32.astype(np.float64) - w_o_f32.astype(np.float64)
                frob_dw = float(np.linalg.norm(dw_f64))
                frob_w0 = float(np.linalg.norm(w_o_f32.astype(np.float64)))
                rel_pct = float(frob_dw / max(frob_w0, 1e-12) * 100.0)

                if diff > 0:
                    target_changed_tensors += 1
                    target_changed_total += diff
                    deltas[name] = (w_e_f32 - w_o_f32).astype(np.float32)
                    sv = torch.linalg.svdvals(torch.from_numpy(dw_f64).to("cuda:0", dtype=torch.float32)).cpu().numpy()
                    top_sv = float(sv[0]) if len(sv) else 0.0
                    stable_rank = float((frob_dw ** 2) / max(top_sv ** 2, 1e-24)) if top_sv > 0 else 0.0
                else:
                    stable_rank = 0.0

                layer_i, kind_s = _layer_and_kind_of_core69(name)
                per_tensor_rows.append({
                    "tensor": name,
                    "layer": layer_i,
                    "sublayer": kind_s,
                    "window": _window_of_layer(layer_i),
                    "shape": list(shape_2d),
                    "changed_bf16_values": diff,
                    "dw_over_w_pct": round(rel_pct, 5),
                    "dw_frobenius_norm": round(frob_dw, 6),
                    "dw_stable_rank": round(stable_rank, 4),
                })

        if pos < edit_size:
            bo_tail = fo.read(edit_size - pos)
            be_tail = fe.read(edit_size - pos)
            h_edit.update(be_tail)
            if bo_tail != be_tail:
                raise ValueError("GGUF tail modified!")

    sha_edit = h_edit.hexdigest()
    if sha_edit != expected_sha:
        raise ValueError(f"GGUF SHA mismatch on {model_path.name}: {sha_edit} != {expected_sha}")

    per_tensor_sorted = sorted(per_tensor_rows, key=lambda r: r["dw_over_w_pct"], reverse=True)
    changed_only = [r for r in per_tensor_rows if r["changed_bf16_values"] > 0]
    total_sq_frob = sum(r["dw_frobenius_norm"] ** 2 for r in per_tensor_rows)

    by_sublayer: dict[str, dict[str, Any]] = {}
    for sk in ("attn_output", "ffn_down"):
        sub = [r for r in per_tensor_rows if r["sublayer"] == sk]
        sub_chg = [r for r in sub if r["changed_bf16_values"] > 0]
        sq = sum(r["dw_frobenius_norm"] ** 2 for r in sub)
        by_sublayer[sk] = {
            "total_tensors": len(sub),
            "changed_tensors": len(sub_chg),
            "changed_bf16_values": sum(r["changed_bf16_values"] for r in sub),
            "energy_share_pct": round(100.0 * sq / max(total_sq_frob, 1e-24), 2),
            "median_dw_pct_all": round(float(np.median([r["dw_over_w_pct"] for r in sub])), 4),
            "median_dw_pct_changed": round(float(np.median([r["dw_over_w_pct"] for r in sub_chg])), 4) if sub_chg else 0.0,
            "max_dw_pct": round(max(r["dw_over_w_pct"] for r in sub), 4),
            "median_stable_rank_changed": round(float(np.median([r["dw_stable_rank"] for r in sub_chg])), 3) if sub_chg else 0.0,
        }

    by_window: dict[str, dict[str, Any]] = {}
    for wk in ("early_0_19", "conditioning_20_26", "terminal_27_34"):
        sub = [r for r in per_tensor_rows if r["window"] == wk]
        sub_chg = [r for r in sub if r["changed_bf16_values"] > 0]
        sq = sum(r["dw_frobenius_norm"] ** 2 for r in sub)
        by_window[wk] = {
            "total_tensors": len(sub),
            "changed_tensors": len(sub_chg),
            "changed_bf16_values": sum(r["changed_bf16_values"] for r in sub),
            "energy_share_pct": round(100.0 * sq / max(total_sq_frob, 1e-24), 2),
            "median_dw_pct_all": round(float(np.median([r["dw_over_w_pct"] for r in sub])), 4),
            "max_dw_pct": round(max(r["dw_over_w_pct"] for r in sub), 4),
        }

    key_mechanistic_sites = {
        r["tensor"]: {
            "dw_over_w_pct": r["dw_over_w_pct"],
            "changed_bf16_values": r["changed_bf16_values"],
            "dw_stable_rank": r["dw_stable_rank"],
        }
        for r in per_tensor_rows
        if r["tensor"] in {
            "blk.17.attn_output.weight",
            "blk.18.attn_output.weight",
            "blk.19.attn_output.weight",
            "blk.20.attn_output.weight",
            "blk.20.ffn_down.weight",
            "blk.21.attn_output.weight",
            "blk.21.ffn_down.weight",
            "blk.24.attn_output.weight",
            "blk.24.ffn_down.weight",
            "blk.25.ffn_down.weight",
            "blk.26.attn_output.weight",
            "blk.26.ffn_down.weight",
            "blk.29.ffn_down.weight",
            "blk.32.ffn_down.weight",
            "blk.33.ffn_down.weight",
        }
    }

    torch.cuda.empty_cache()
    audit = {
        "ok": True,
        "seconds": round(time.monotonic() - t0, 2),
        "model_path": str(model_path.relative_to(ROOT)),
        "size_bytes": edit_size,
        "model_sha256": sha_edit,
        "total_gguf_tensors": len(ordered),
        "editable_core69_tensors": len(editable_69),
        "non_editable_exact": non_target_exact,
        "zero_a_exact_tensors": zero_a_exact_count,
        "ple_shortcut_exact_tensors": ple_exact_count,
        "target_changed_tensors": target_changed_tensors,
        "target_changed_bf16_values": target_changed_total,
        "bf16_nan_inf_total": bf16_nan_inf_total,
        "cumulative_median_dw_pct_all69": round(float(np.median([r["dw_over_w_pct"] for r in per_tensor_rows])), 4),
        "cumulative_median_dw_pct_changed": round(float(np.median([r["dw_over_w_pct"] for r in changed_only])), 4) if changed_only else 0.0,
        "cumulative_max_dw_pct": round(per_tensor_sorted[0]["dw_over_w_pct"], 4),
        "cumulative_max_tensor": per_tensor_sorted[0]["tensor"],
        "median_dw_stable_rank_changed": round(float(np.median([r["dw_stable_rank"] for r in changed_only])), 3) if changed_only else 0.0,
        "by_sublayer": by_sublayer,
        "by_window": by_window,
        "key_mechanistic_sites": key_mechanistic_sites,
        "top15_dw_pct": per_tensor_sorted[:15],
        "per_tensor_69": sorted(per_tensor_rows, key=lambda r: (r["layer"], 0 if r["sublayer"] == "attn_output" else 1)),
    }
    return audit, deltas


def compare_delta_dicts(d_a: dict[str, np.ndarray], d_b: dict[str, np.ndarray]) -> dict[str, Any]:
    all_keys = sorted(set(d_a) | set(d_b))
    dot_all = n_a_all = n_b_all = 0.0
    by_sub = {"attn_output": [0.0, 0.0, 0.0], "ffn_down": [0.0, 0.0, 0.0]}
    per_tensor_cos: list[dict[str, Any]] = []
    for k in all_keys:
        a, b = d_a.get(k), d_b.get(k)
        na2 = float(np.sum(a.astype(np.float64) ** 2)) if a is not None else 0.0
        nb2 = float(np.sum(b.astype(np.float64) ** 2)) if b is not None else 0.0
        dt = float(np.sum(a.astype(np.float64) * b.astype(np.float64))) if (a is not None and b is not None) else 0.0
        dot_all += dt
        n_a_all += na2
        n_b_all += nb2
        _, sk = _layer_and_kind_of_core69(k)
        by_sub[sk][0] += dt
        by_sub[sk][1] += na2
        by_sub[sk][2] += nb2
        if na2 > 0 and nb2 > 0:
            per_tensor_cos.append({
                "tensor": k,
                "cosine": round(dt / max(np.sqrt(na2 * nb2), 1e-24), 5),
                "frob_a": round(float(np.sqrt(na2)), 5),
                "frob_b": round(float(np.sqrt(nb2)), 5),
            })
    return {
        "global_frobenius_cosine": round(dot_all / max(np.sqrt(n_a_all * n_b_all), 1e-24), 5),
        "attn_output_frobenius_cosine": round(
            by_sub["attn_output"][0] / max(np.sqrt(by_sub["attn_output"][1] * by_sub["attn_output"][2]), 1e-24), 5
        ),
        "ffn_down_frobenius_cosine": round(
            by_sub["ffn_down"][0] / max(np.sqrt(by_sub["ffn_down"][1] * by_sub["ffn_down"][2]), 1e-24), 5
        ),
        "overlapping_changed_tensors": len(per_tensor_cos),
        "median_per_tensor_cosine": round(float(np.median([r["cosine"] for r in per_tensor_cos])), 5) if per_tensor_cos else 0.0,
        "min_per_tensor_cosines": sorted(per_tensor_cos, key=lambda r: r["cosine"])[:8],
    }


def summarize_pass_build_logs(run_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p_dir in sorted(run_dir.glob("pass-*"), key=lambda p: int(p.name.split("-", 1)[1]) if p.name.split("-", 1)[1].isdigit() else 999):
        bfile = p_dir / "build.jsonl"
        if not bfile.exists():
            continue
        rows = [json.loads(line) for line in bfile.read_text().splitlines() if line.strip()]
        written = [r for r in rows if bool(r.get("written"))]
        ridges = [float(r["best_lam"]) for r in written if r.get("best_lam") is not None]
        sub_01 = [r.get("matrix") for r in written if r.get("best_lam") is not None and float(r["best_lam"]) < 0.1]
        ridge_hist: dict[str, int] = {}
        for rg in sorted(set(ridges)):
            ridge_hist[str(rg)] = sum(1 for x in ridges if x == rg)
        kar_after = [float(r["kar_crosstalk_after_rms"]) for r in rows[1:] if "kar_crosstalk_after_rms" in r]
        out[p_dir.name] = {
            "blocks_total": len(rows),
            "blocks_written": len(written),
            "ridge_histogram_written": ridge_hist,
            "sub_0_1_ridge_count": len(sub_01),
            "sub_0_1_ridge_blocks": sub_01,
            "median_kar_crosstalk_after_rms": round(float(np.median(kar_after)), 6) if kar_after else None,
        }
    return out


def compute_half0_tube_radii_lowmem(
    orig_h0_dir: Path,
    fit_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    dev: torch.device,
    hull_loo_stride: int = 5,
    hull_iters: int = 60,
) -> dict[int, dict[str, float]]:
    sub_counts = [int(m["steps"]) for m in fit_members]
    q_fit = sum(int(m["question"]) for m in fit_members)
    steps_fit = sum(sub_counts)
    sub_correct = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)

    t_sub = np.empty((steps_fit, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_sub[:, pos_i, :] = exp._read_turn_prefix(
            orig_h0_dir / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit
        )
    loc = core.localize_cohort_steps(t_sub, sub_counts, sub_correct, device=dev)
    del t_sub
    gc.collect()
    torch.cuda.empty_cache()

    offs = loc["offsets"]
    donors = loc["donor_global_rows"]
    c_m = loc["c_m"]
    n_c = len(c_m)
    loo_scale = ((n_c / (n_c - 1.0)) ** 2) / float(n_c)

    c_rows_parts, c_wt_parts = [], []
    c_loo_rows_parts, c_loo_don_parts, c_loo_wt_parts = [], [], []
    for c_slot, ci in enumerate(c_m):
        sw, ew = offs[ci]
        cnt = ew - sw
        c_rows_parts.append(np.arange(sw, ew, dtype=np.int64))
        c_wt_parts.append(np.full(cnt, 1.0 / float(n_c * cnt), dtype=np.float64))

        sub_rows = np.arange(sw, ew, hull_loo_stride, dtype=np.int64)
        sub_don_full = donors[sub_rows]
        loo_rows = []
        for r_i in range(len(sub_rows)):
            row_d = sub_don_full[r_i]
            other = row_d[(row_d < sw) | (row_d >= ew)]
            loo_rows.append(other if len(other) == n_c - 1 else np.delete(row_d, c_slot))
        c_loo_rows_parts.append(sub_rows)
        c_loo_don_parts.append(np.stack(loo_rows, axis=0))
        c_loo_wt_parts.append(np.full(len(sub_rows), 1.0 / float(n_c * len(sub_rows)), dtype=np.float64))

    c_step_rows = np.concatenate(c_rows_parts)
    c_step_wt = np.concatenate(c_wt_parts)
    c_don = donors[c_step_rows]
    c_loo_rows = np.concatenate(c_loo_rows_parts)
    c_loo_don = np.concatenate(c_loo_don_parts, axis=0)
    c_loo_wt = np.concatenate(c_loo_wt_parts)
    c_loo_wt = c_loo_wt / max(float(c_loo_wt.sum()), 1e-12)

    per_pos: dict[int, dict[str, float]] = {}
    for pos_i, layer_i, kind_i in order:
        if pos_i == 0:
            continue
        o_ts = exp._read_turn_prefix(
            orig_h0_dir / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit
        )
        g_mm = np.memmap(orig_h0_dir / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_fit + q_fit,))
        o_ls = np.asarray(g_mm[:steps_fit], dtype=np.float32)
        del g_mm

        var_t_parts = []
        for s_i in range(0, len(c_don), 512):
            sl = slice(s_i, s_i + 512)
            cdt = o_ts[c_don[sl]].astype(np.float64)
            var_t_parts.append(np.sum((cdt - cdt.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2)) * loo_scale)
        var_t_row = np.concatenate(var_t_parts)
        cdl = o_ls[c_don].astype(np.float64)
        var_l_row = np.sum((cdl - cdl.mean(axis=1, keepdims=True)) ** 2, axis=1) * loo_scale
        spread_t = max(float(np.sum(c_step_wt * var_t_row)), 1e-12)
        spread_l = max(float(np.sum(c_step_wt * var_l_row)), 1e-12)

        with torch.no_grad():
            sq_t_parts, sq_l_parts = [], []
            for start_i in range(0, len(c_loo_rows), 512):
                sl = slice(start_i, start_i + 512)
                xt = torch.from_numpy(o_ts[c_loo_rows[sl]]).to(device=dev, dtype=torch.float64)
                dt = torch.from_numpy(o_ts[c_loo_don[sl]]).to(device=dev, dtype=torch.float64)
                pt = lhp.project_convex_hull_batch(dt, xt, iters=hull_iters)
                sq_t_parts.append(((xt - pt) ** 2).sum(dim=-1).cpu().numpy())
                xl = o_ls[c_loo_rows[sl]].astype(np.float64)
                dl = o_ls[c_loo_don[sl]].astype(np.float64)
                dl_exc = np.maximum(0.0, np.maximum(dl.min(axis=-1) - xl, xl - dl.max(axis=-1)))
                sq_l_parts.append(dl_exc ** 2)
            r_hull_turn = math.sqrt(max(float(np.sum(c_loo_wt * np.concatenate(sq_t_parts))), 1e-12))
            r_hull_loo_l = math.sqrt(max(float(np.sum(c_loo_wt * np.concatenate(sq_l_parts))), 0.0))
            r_hull_gain = max(r_hull_loo_l, math.sqrt(spread_l))

        per_pos[pos_i] = dict(spread_t=spread_t, spread_l=spread_l, r_hull_turn=r_hull_turn, r_hull_gain=r_hull_gain)
    return per_pos


def _capture_projection_batch_in_out(
    model_path: Path,
    scratch_dir: Path,
    name: str,
    wanted: list[str],
    members: list[dict],
) -> list[np.ndarray]:
    raw = scratch_dir / name
    cases = scratch_dir / f"{name}-cases.json"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    cases.write_text(
        json.dumps([
            dict(id=m["id"], tokens=m["tokens"] + m["recorded"][:-1], max_tokens=1, stream_labels="|".join(wanted))
            for m in members
        ])
    )
    total_answer = sum(int(m["steps"]) for m in members)
    total_question = sum(int(m["question"]) for m in members)
    total_rows = total_answer + total_question
    unique_wanted = list(dict.fromkeys(wanted))
    outputs: dict[str, np.ndarray] = {}
    ans_cursor = 0
    q_cursor = total_answer

    observer = RECORDERS / "observe-stream"
    cmd = [str(observer), str(model_path), str(raw), str(cases), str(BACKENDS), "capture", "projection", "stream"]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0", GGML_CUDA_DISABLE_FUSION="1")
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    try:
        read_through(model_path)
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            with (scratch_dir / f"{name}.stdout.jsonl").open("w") as stdout, (scratch_dir / f"{name}.stderr.log").open("w") as stderr:
                subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True)
        for m in members:
            q_len = int(m["question"])
            s_len = int(m["steps"])
            count = q_len + s_len
            positions = list(range(count))
            dst_indices = list(range(q_cursor, q_cursor + q_len)) + list(range(ans_cursor, ans_cursor + s_len))
            stream = StreamRows(raw / m["id"], set(positions))
            try:
                for label in unique_wanted:
                    width = int(stream.metadata[label]["width"])
                    buf = outputs.get(label)
                    if buf is None:
                        buf = np.empty((total_rows, width), dtype="<f4", order="C")
                        outputs[label] = buf
                    stream.copy_positions_into(label, positions, buf, dst_indices)
            finally:
                stream.close()
            ans_cursor += s_len
            q_cursor += q_len
        return [outputs[label] for label in wanted]
    finally:
        shutil.rmtree(raw, ignore_errors=True)
        for p in (cases, scratch_dir / f"{name}.stdout.jsonl", scratch_dir / f"{name}.stderr.log"):
            p.unlink(missing_ok=True)


def _acquire_same_mode_dir_in_out(
    scratch_dir: Path,
    members: list[dict],
    tensors: dict,
    order: list[tuple[int, int, str]],
    *,
    model_path: Path,
    expected_model_sha256: str,
    folder: Path,
    tag_prefix: str,
) -> Path:
    model_sha = digest(model_path)
    if model_sha != expected_model_sha256:
        raise ValueError(f"Model SHA mismatch: {model_sha} != {expected_model_sha256}")
    folder.mkdir(parents=True, exist_ok=True)
    layers = sorted({layer for _, layer, _ in order})
    dev = torch.device("cuda:0")
    report = []
    for start in range(0, len(layers), 5):
        grp = layers[start : start + 5]
        wanted = [lbl for layer in grp for kind in io_ops.KINDS for lbl in io_ops.labels_of(layer, kind)]
        t0 = time.monotonic()
        rows = dict(zip(wanted, _capture_projection_batch_in_out(model_path, scratch_dir, f"{tag_prefix}-{grp[0]}", wanted, members)))
        secs = round(time.monotonic() - t0, 2)
        for layer in grp:
            for kind in io_ops.KINDS:
                _, w, g = weights_of_from_model(model_path, tensors, layer, kind)
                x_lbl, h_lbl = io_ops.labels_of(layer, kind)
                x = core.rounded_bf16_exact(torch.from_numpy(np.ascontiguousarray(rows[x_lbl])).to(dev))
                h = torch.from_numpy(np.ascontiguousarray(rows[h_lbl])).to(dev)
                with torch.no_grad():
                    m_io = core.MergeIO(x @ w, h, g)
                    h_norm = h.norm(dim=1, keepdim=True).clamp_min(1e-12)
                    orig_turn = (m_io.to - h / h_norm).cpu().numpy().astype("<f4")
                    orig_gain = (m_io.log_size - torch.log(h_norm[:, 0])).cpu().numpy().astype("<f4")
                orig_turn.tofile(folder / f"turn-{kind}-{layer}.f32")
                orig_gain.tofile(folder / f"gain-{kind}-{layer}.f32")
                report.append(dict(layer=layer, kind=kind, rows=int(orig_turn.shape[0]), pass_seconds=secs))
                del x, h, w, g, m_io, h_norm, orig_turn, orig_gain
                torch.cuda.empty_cache()
        del rows
    save(folder / "index.json", dict(format="io-influence-baseline/1", model_sha256=model_sha, members=[m["id"] for m in members], matrices=report))
    return folder


def run_observe(out_base: Path, model_path: Path, cases_payload: list[dict], tag: str, mode: str) -> tuple[Path, float]:
    out_dir = out_base / f"raw-{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cases_path = out_base / f"cases-{tag}.json"
    cases_path.write_text(json.dumps(cases_payload) + "\n")
    observer = RECORDERS / "observe-stream"
    if mode == "plain":
        cmd = [str(observer), str(model_path), str(out_dir), str(cases_path), str(BACKENDS), "plain"]
    elif mode == "capture_residual":
        cmd = [str(observer), str(model_path), str(out_dir), str(cases_path), str(BACKENDS), "capture", "residual", "stream"]
    else:
        raise ValueError(mode)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0", GGML_CUDA_DISABLE_FUSION="1")
    read_through(model_path)
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t0 = time.monotonic()
        with (out_base / f"{tag}.stdout.jsonl").open("w") as stdout, (out_base / f"{tag}.stderr.log").open("w") as stderr:
            subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True)
        elapsed = round(time.monotonic() - t0, 2)
    return out_dir, elapsed


def cleanup_temp(out_base: Path, tag: str) -> None:
    shutil.rmtree(out_base / f"raw-{tag}", ignore_errors=True)
    for fn in (f"cases-{tag}.json", f"{tag}.stdout.jsonl", f"{tag}.stderr.log"):
        (out_base / fn).unlink(missing_ok=True)


def prose_doubled_words(txt: str) -> int:
    clean = re.sub(r"\\[A-Za-z]+", " ", txt)
    words = re.findall(r"[A-Za-z]+", clean)
    return sum(1 for a, b in zip(words, words[1:]) if len(a) >= 3 and a.lower() == b.lower())


def parse_physics_answer(txt: str) -> dict:
    clean = txt.replace("**", "").replace("$", "")
    clean = re.sub(r"\\text\{([^}]*)\}", r"\1", clean)

    def _last_num(pat: str) -> float | None:
        ms = re.findall(pat, clean, flags=re.I)
        if not ms:
            return None
        try:
            return float(ms[-1])
        except ValueError:
            return None

    avail = _last_num(r"Available\s+energy\s*(?:\([^)]*\))?\s*[:=]\s*[^=\n]*?(-?\d+(?:\.\d+)?)\s*(?:J|joules?)?\b")
    req = _last_num(r"Required\s+energy\s*(?:\([^)]*\))?\s*[:=]\s*[^=\n]*?(-?\d+(?:\.\d+)?)\s*(?:J|joules?)?\b")
    vm = re.findall(r"Verdict\s*[:=]\s*(YES|NO)\b", clean, flags=re.I)
    verdict = vm[-1].upper() if vm else None
    return dict(avail=avail, req=req, verdict=verdict)


def grade_physics(txt: str, exp_d: dict) -> dict:
    p = parse_physics_answer(txt)
    av_ok = p["avail"] is not None and abs(p["avail"] - float(exp_d["availableJ"])) < 0.05
    rq_ok = p["req"] is not None and abs(p["req"] - float(exp_d["requiredJ"])) < 0.05
    vd_ok = p["verdict"] is not None and p["verdict"] == str(exp_d["answer"]).upper()
    return dict(
        parsed=p,
        avail_ok=bool(av_ok),
        req_ok=bool(rq_ok),
        verdict_ok=bool(vd_ok),
        complete_ok=bool(av_ok and rq_ok and vd_ok),
    )


def check_verifiable_answer(case: dict, txt: str) -> dict | None:
    qid = case["id"]
    exp_d = case.get("expected")
    t = txt.strip()
    if exp_d and "text" in exp_d:
        target = exp_d["text"].strip().lower().rstrip(".")
        norm = t.strip().lower().rstrip(".").strip('`"\'*')
        ok = (norm == target) or (target in norm and len(norm) <= len(target) + 20)
        return dict(ok=bool(ok), expected=exp_d["text"], actual=t[:160])
    if exp_d and "availableJ" in exp_d:
        a_val, b_val, verd = int(exp_d["availableJ"]), int(exp_d["requiredJ"]), str(exp_d["answer"]).upper()
        nums = [int(x) for x in re.findall(r"-?\d+", t)]
        has_a = a_val in nums
        has_b = b_val in nums
        vm = re.findall(r"\b(YES|NO)\b", t, flags=re.I)
        has_v = bool(vm and vm[-1].upper() == verd)
        return dict(ok=bool(has_a and has_b and has_v), expected=f"A={a_val}, B={b_val}, {verd}", actual=t[-160:])
    if qid == "gen-arithmetic":
        return dict(ok=bool(re.search(r"\$?\s*31\b", t)), expected="$31", actual=t[-160:])
    if qid == "gen-algebra":
        return dict(ok=bool(re.search(r"\bx\s*=\s*9\b", t, flags=re.I)), expected="x = 9", actual=t[-160:])
    if qid == "gen-logic":
        return dict(ok=bool(re.search(r"\bNO\b", t, flags=re.I)), expected="NO", actual=t[:160])
    if qid == "gen-factual":
        return dict(ok=bool(re.search(r"\bK\b", t) and re.search(r"\bTokyo\b", t, flags=re.I)), expected="K, Tokyo", actual=t[:160])
    if qid == "gen-coding":
        m = re.search(r"```(?:python)?\s*(.*?)```", t, flags=re.S | re.I)
        code = m.group(1) if m else t
        ok, err = False, None
        try:
            ns: dict = {"__builtins__": __builtins__}
            exec(code, ns)
            fn = ns.get("is_palindrome")
            if callable(fn):
                ok = (
                    fn("Race car") is True
                    and fn("A man a plan a canal Panama") is True
                    and fn("hello") is False
                    and fn("") is True
                )
        except Exception as exc:
            err = str(exc)
        return dict(ok=bool(ok), expected="is_palindrome passes 4 tests", actual=err or "passed" if ok else t[:180])
    if qid == "gen-physics-different":
        clean = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
        ok = bool(
            re.search(r"\b18\s*(?:m/s|meters per second)", clean, flags=re.I)
            and re.search(r"\b54\s*(?:m|meters)\b", clean, flags=re.I)
        )
        return dict(ok=ok, expected="18 m/s, 54 m", actual=t[-180:])
    return None


def extract_70_turns(case_dir: Path, n_positions: int) -> tuple[np.ndarray, np.ndarray]:
    positions = list(range(n_positions))
    sr = StreamRows(case_dir, positions)
    try:
        turns = np.empty((n_positions, 70, 1536), dtype=np.float32)
        gains = np.empty((n_positions, 70), dtype=np.float32)
        for layer in range(35):
            h_in_a = np.stack([sr.values("inp_scaled" if layer == 0 else f"l_out-{layer - 1}", p) for p in positions], axis=0).astype(np.float64)
            m_a = np.stack([sr.values(f"attn_out-{layer}", p) for p in positions], axis=0).astype(np.float64)
            m_f = np.stack([sr.values(f"pe_in-{layer}", p) for p in positions], axis=0).astype(np.float64)
            na_in = np.linalg.norm(h_in_a, axis=1, keepdims=True)
            na_out = np.linalg.norm(m_a, axis=1, keepdims=True)
            nf_out = np.linalg.norm(m_f, axis=1, keepdims=True)
            turns[:, 2 * layer, :] = (m_a / na_out - h_in_a / na_in).astype(np.float32)
            gains[:, 2 * layer] = np.log(na_out[:, 0] / na_in[:, 0]).astype(np.float32)
            turns[:, 2 * layer + 1, :] = (m_f / nf_out - m_a / na_out).astype(np.float32)
            gains[:, 2 * layer + 1] = np.log(nf_out[:, 0] / na_out[:, 0]).astype(np.float32)
        return turns, gains
    finally:
        sr.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Run directory name under studies/04-round-2-overlap/runs/")
    ap.add_argument("--out", required=True, help="Scratch/output evaluation directory (e.g. /workspace/eval_v6)")
    ap.add_argument("--prefix", required=True, help="Short arm prefix (e.g. track1d_v6 or track1e_v7)")
    args = ap.parse_args()

    run_dir = ROOT / "studies/04-round-2-overlap/runs" / args.run
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    SAMECARD_CACHE.mkdir(parents=True, exist_ok=True)

    best_model = run_dir / "working/best.gguf"
    final_model = run_dir / "working/current.gguf"
    res_doc = json.loads((run_dir / "result.json").read_text())
    decl_doc = json.loads((run_dir / "declaration.json").read_text())
    best_step = int(res_doc["best_step"])
    final_step = int(res_doc["final_step"])
    sha_best = str(res_doc["best_model_sha256"])
    sha_final = str(res_doc["steps"][-1]["model_sha256"])
    assert (SAMECARD_ORIG_H0 / "index.json").is_file(), "Missing /workspace/samecard_stock_h0_rtx5090/index.json"

    t_all = time.monotonic()

    # Stage 1: Whole-GGUF byte integrity audit
    ckpt1 = out_dir / "_ckpt_stage1.json"
    if ckpt1.is_file():
        c1d = json.loads(ckpt1.read_text())
        gguf_best, gguf_final = c1d["gguf_best"], c1d["gguf_final"]
        best_vs_final_alignment, build_log_summary = c1d["best_vs_final_alignment"], c1d["build_log_summary"]
    else:
        print(f"[1/6] Auditing whole-GGUF bytes on best (Pass {best_step}) & current (Pass {final_step})...", flush=True)
        gguf_best, deltas_best = verify_core69_gguf_and_extract_deltas(best_model, sha_best)
        gguf_final, deltas_final = verify_core69_gguf_and_extract_deltas(final_model, sha_final)
        best_vs_final_alignment = compare_delta_dicts(deltas_best, deltas_final)
        del deltas_best, deltas_final
        gc.collect()
        torch.cuda.empty_cache()
        build_log_summary = summarize_pass_build_logs(run_dir)
        save(ckpt1, dict(
            gguf_best=gguf_best, gguf_final=gguf_final,
            best_vs_final_alignment=best_vs_final_alignment, build_log_summary=build_log_summary,
        ))
    print(f"  GGUF OK: best={sha_best[:12]} ({gguf_best['target_changed_tensors']}/69), final={sha_final[:12]} ({gguf_final['target_changed_tensors']}/69), cos={best_vs_final_alignment['global_frobenius_cosine']}", flush=True)

    # Stage 2: Cross-domain 90 prompts (reusing same-card Stock cache when present)
    cross90_cases = json.loads((SHARED_DIR / "cross90_cases.json").read_text())
    cross90_stock_cache = SAMECARD_CACHE / "cross90_samecard_stock.json"
    if not (out_dir / "cross_domain_90_responses.json").is_file():
        print("\n[2/6] Running 90-prompt cross-domain native generation...", flush=True)
        cross90_raw: dict[str, Any] = {}
        if cross90_stock_cache.is_file():
            cross90_raw["samecard_stock"] = json.loads(cross90_stock_cache.read_text())
            print("  [Cross90 samecard_stock] loaded from /workspace/samecard_stock_eval_cache", flush=True)
        else:
            rdir, dt = run_observe(out_dir, ORIGINAL_MODEL, cross90_cases, "cross90-samecard_stock", "plain")
            arm_cases = {}
            for c in cross90_cases:
                cid = c["id"]
                rj = json.loads((rdir / cid / "result.json").read_text())
                arm_cases[cid] = {
                    "content": rj["content"],
                    "ended": bool(rj.get("ended", not rj.get("stopped_limit", False))),
                    "stopped_limit": bool(rj.get("stopped_limit", False)),
                    "steps": len(rj.get("steps", [])),
                }
            cleanup_temp(out_dir, "cross90-samecard_stock")
            cross90_raw["samecard_stock"] = {"elapsed_s": dt, "cases": arm_cases}
            save(cross90_stock_cache, cross90_raw["samecard_stock"])
            print(f"  [Cross90 samecard_stock] done & cached in {dt}s", flush=True)

        arms_ed: list[tuple[str, Path]] = [(f"best_pass{best_step}", best_model)]
        if sha_final != sha_best or final_step != best_step:
            arms_ed.append((f"final_pass{final_step}", final_model))
        for arm_name, mpath in arms_ed:
            if arm_name == f"final_pass{final_step}" and sha_final == sha_best:
                cross90_raw[arm_name] = cross90_raw[f"best_pass{best_step}"]
                continue
            rdir, dt = run_observe(out_dir, mpath, cross90_cases, f"cross90-{arm_name}", "plain")
            arm_cases = {}
            for c in cross90_cases:
                cid = c["id"]
                rj = json.loads((rdir / cid / "result.json").read_text())
                arm_cases[cid] = {
                    "content": rj["content"],
                    "ended": bool(rj.get("ended", not rj.get("stopped_limit", False))),
                    "stopped_limit": bool(rj.get("stopped_limit", False)),
                    "steps": len(rj.get("steps", [])),
                }
            cleanup_temp(out_dir, f"cross90-{arm_name}")
            cross90_raw[arm_name] = {"elapsed_s": dt, "cases": arm_cases}
            print(f"  [Cross90 {arm_name}] done in {dt}s", flush=True)
        save(out_dir / "cross_domain_90_responses.json", cross90_raw)

    # Stages 3-4: Unseen Half-1 manifold-tube closure + 9,999-perm identical-tokens eval (0a == 0.0)
    print("\n[3-4/6] Running low-memory Unseen Half-1 tube closure + 9,999-perm identical-tokens eval...", flush=True)
    members_c60, index_c60 = load_cohort(decl_doc)
    fit_members, unseen_members = split_halves(members_c60)
    tensors = json.loads(TENSORS.read_text())
    order = list(matrices(index_c60["layers"]))
    dev = torch.device("cuda:0")

    cached_orig_h0 = SAMECARD_CACHE / "orig_h0"
    cached_orig_h1 = SAMECARD_CACHE / "orig_h1"
    scratch_dir = out_dir / "_tmp_ident_scratch"
    tmp_h0_best = out_dir / "_tmp_h0_best"
    tmp_h1_best = out_dir / "_tmp_h1_best"
    tmp_h1_final = out_dir / "_tmp_h1_final"
    for d in (scratch_dir, tmp_h0_best, tmp_h1_best, tmp_h1_final):
        shutil.rmtree(d, ignore_errors=True)

    try:
        orig_sha = digest(ORIGINAL_MODEL)
        if not (cached_orig_h0 / "index.json").is_file():
            shutil.rmtree(cached_orig_h0, ignore_errors=True)
            _acquire_same_mode_dir_in_out(
                scratch_dir, fit_members, tensors, order,
                model_path=ORIGINAL_MODEL, expected_model_sha256=orig_sha,
                folder=cached_orig_h0, tag_prefix="orig-h0",
            )
        per_pos_radii = compute_half0_tube_radii_lowmem(cached_orig_h0, fit_members, order, dev)
        if not (cached_orig_h1 / "index.json").is_file():
            shutil.rmtree(cached_orig_h1, ignore_errors=True)
            _acquire_same_mode_dir_in_out(
                scratch_dir, unseen_members, tensors, order,
                model_path=ORIGINAL_MODEL, expected_model_sha256=orig_sha,
                folder=cached_orig_h1, tag_prefix="orig-h1",
            )
        _acquire_same_mode_dir_in_out(
            scratch_dir, fit_members, tensors, order,
            model_path=best_model, expected_model_sha256=sha_best,
            folder=tmp_h0_best, tag_prefix=f"{args.prefix}-best-h0",
        )
        _acquire_same_mode_dir_in_out(
            scratch_dir, unseen_members, tensors, order,
            model_path=best_model, expected_model_sha256=sha_best,
            folder=tmp_h1_best, tag_prefix=f"{args.prefix}-best-h1",
        )
        if sha_final != sha_best:
            _acquire_same_mode_dir_in_out(
                scratch_dir, unseen_members, tensors, order,
                model_path=final_model, expected_model_sha256=sha_final,
                folder=tmp_h1_final, tag_prefix=f"{args.prefix}-final-h1",
            )
        else:
            tmp_h1_final = tmp_h1_best

        fit_counts = [int(m["steps"]) for m in fit_members]
        fit_correct = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
        steps_fit = sum(fit_counts)
        q_fit = sum(int(m["question"]) for m in fit_members)

        unseen_counts = [int(m["steps"]) for m in unseen_members]
        unseen_correct = np.array([bool(m["correct"]) for m in unseen_members], dtype=bool)
        steps_u = sum(unseen_counts)
        q_u = sum(int(m["question"]) for m in unseen_members)

        t_h0_steps = np.empty((steps_fit, len(order), 1536), dtype=np.float32)
        t_u_stock = np.empty((steps_u, len(order), 1536), dtype=np.float32)
        for pos_i, layer_i, kind_i in order:
            t_h0_steps[:, pos_i, :] = exp._read_turn_prefix(cached_orig_h0 / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit)
            t_u_stock[:, pos_i, :] = exp._read_turn_prefix(cached_orig_h1 / f"turn-{kind_i}-{layer_i}.f32", steps_u, expected_total_rows=steps_u + q_u)

        loc_u = core.score_external_steps_with_localizer(t_h0_steps, fit_counts, fit_correct, t_u_stock, unseen_counts, device=dev)
        del t_h0_steps, t_u_stock
        gc.collect()
        torch.cuda.empty_cache()

        offs_u = loc_u["eval_offsets"]
        gam_u = loc_u["gamma_all"]
        donors_fit = loc_u["donor_fit_rows"]
        w_u_idx = [i for i in range(len(unseen_members)) if not unseen_correct[i]]
        c_u_idx = [i for i in range(len(unseen_members)) if unseen_correct[i]]

        act_rows_l, act_wt_l, intact_rows_l, pre_onset_rows_l, right_rows_l = [], [], [], [], []
        n_w_act_u = 0
        for wi in w_u_idx:
            sw, ew = offs_u[wi]
            gw = gam_u[sw:ew]
            act_loc = np.flatnonzero(gw > 0.0)
            intact_loc = np.flatnonzero(gw <= 0.0)
            intact_rows_l.extend((sw + intact_loc).tolist())
            if len(act_loc) > 0:
                n_w_act_u += 1
                a0 = int(act_loc[0])
                if a0 > 2:
                    pre_onset_rows_l.extend(range(sw + 2, sw + a0))
                g_sum = float(gw[act_loc].sum())
                act_rows_l.extend((sw + act_loc).tolist())
                act_wt_l.extend((gw[act_loc] / g_sum).tolist())
        for ci in c_u_idx:
            sc, ec = offs_u[ci]
            right_rows_l.extend(range(sc, ec))

        act_rows = np.asarray(act_rows_l, dtype=np.int64)
        act_wt = np.asarray(act_wt_l, dtype=np.float64) / float(max(n_w_act_u, 1))
        intact_rows = np.asarray(intact_rows_l, dtype=np.int64)
        pre_rows = np.asarray(pre_onset_rows_l, dtype=np.int64)
        right_rows = np.asarray(right_rows_l, dtype=np.int64)
        act_donors_h0 = donors_fit[act_rows]
        wt_t = torch.from_numpy(act_wt).to(dev, dtype=torch.float64)

        unseen_tube_eval: dict[str, Any] = {}
        for arm_name, arm_dir in (
            (f"{args.prefix}_best_pass{best_step}", tmp_h1_best),
            (f"{args.prefix}_final_pass{final_step}", tmp_h1_final),
        ):
            t0_st = np.memmap(cached_orig_h1 / "turn-attention-0.f32", dtype="<f4", mode="r", shape=(steps_u + q_u, 1536))
            g0_st = np.memmap(cached_orig_h1 / "gain-attention-0.f32", dtype="<f4", mode="r", shape=(steps_u + q_u,))
            t0_ed = np.memmap(arm_dir / "turn-attention-0.f32", dtype="<f4", mode="r", shape=(steps_u + q_u, 1536))
            g0_ed = np.memmap(arm_dir / "gain-attention-0.f32", dtype="<f4", mode="r", shape=(steps_u + q_u,))
            c1_turn = float(np.max(np.abs(np.asarray(t0_ed) - np.asarray(t0_st))))
            c1_gain = float(np.max(np.abs(np.asarray(g0_ed) - np.asarray(g0_st))))
            del t0_st, g0_st, t0_ed, g0_ed
            assert c1_turn == 0.0 and c1_gain == 0.0, f"Control C1 failed on {arm_name}: {c1_turn}, {c1_gain}"

            hull_sq_closed_69, tube_sq_closed_69, mean_donor_sq_closed_69 = [], [], []
            act_rms_69, pre_rms_69, intact_rms_69, right_rms_69, prompt_rms_69 = [], [], [], [], []

            for pos_i, layer_i, kind_i in order[1:]:
                sp_k = per_pos_radii[pos_i]
                th0_mm = np.memmap(cached_orig_h0 / f"turn-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_fit + q_fit, 1536))
                gh0_mm = np.memmap(cached_orig_h0 / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_fit + q_fit,))
                tst_mm = np.memmap(cached_orig_h1 / f"turn-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_u + q_u, 1536))
                gst_mm = np.memmap(cached_orig_h1 / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_u + q_u,))
                ted_mm = np.memmap(arm_dir / f"turn-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_u + q_u, 1536))
                ged_mm = np.memmap(arm_dir / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_u + q_u,))

                tst_s = np.asarray(tst_mm[:steps_u], dtype=np.float32)
                ted_s = np.asarray(ted_mm[:steps_u], dtype=np.float32)
                q_st = np.asarray(tst_mm[steps_u:], dtype=np.float64)
                q_ed = np.asarray(ted_mm[steps_u:], dtype=np.float64)
                turn_rms_k = max(float(np.sqrt(np.mean(np.sum(tst_s.astype(np.float64) ** 2, axis=1)))), 1e-12)

                dt_h0 = torch.from_numpy(np.asarray(th0_mm[:steps_fit], dtype=np.float32)[act_donors_h0]).to(dev, dtype=torch.float64)
                dl_h0 = torch.from_numpy(np.asarray(gh0_mm[:steps_fit], dtype=np.float32)[act_donors_h0]).to(dev, dtype=torch.float64)
                tb_k = torch.from_numpy(tst_s[act_rows]).to(dev, dtype=torch.float64)
                ta_k = torch.from_numpy(ted_s[act_rows]).to(dev, dtype=torch.float64)
                lb_k = torch.from_numpy(np.asarray(gst_mm[:steps_u], dtype=np.float32)[act_rows]).to(dev, dtype=torch.float64)
                la_k = torch.from_numpy(np.asarray(ged_mm[:steps_u], dtype=np.float32)[act_rows]).to(dev, dtype=torch.float64)
                del th0_mm, gh0_mm, tst_mm, gst_mm, ted_mm, ged_mm

                with torch.no_grad():
                    pb_hull = lhp.project_convex_hull_batch(dt_h0, tb_k, iters=60)
                    pa_hull = lhp.project_convex_hull_batch(dt_h0, ta_k, iters=60)
                    hull_b = float((wt_t * ((tb_k - pb_hull) ** 2).sum(dim=-1)).sum().item())
                    hull_a = float((wt_t * ((ta_k - pa_hull) ** 2).sum(dim=-1)).sum().item())
                    hull_sq_closed_69.append(100.0 * (1.0 - hull_a / max(hull_b, 1e-18)))

                    rt_b, rl_b, _ = lhp.compute_manifold_tube_targets(tb_k.float(), lb_k.float(), dt_h0.float(), dl_h0.float(), sp_k["r_hull_turn"], sp_k["r_hull_gain"], hull_iters=60)
                    rt_a, rl_a, _ = lhp.compute_manifold_tube_targets(ta_k.float(), la_k.float(), dt_h0.float(), dl_h0.float(), sp_k["r_hull_turn"], sp_k["r_hull_gain"], hull_iters=60)
                    exc_b = float((wt_t * (((tb_k - rt_b.double()) ** 2).sum(dim=-1) / sp_k["spread_t"] + ((lb_k - rl_b.double()) ** 2) / sp_k["spread_l"])).sum().item())
                    exc_a = float((wt_t * (((ta_k - rt_a.double()) ** 2).sum(dim=-1) / sp_k["spread_t"] + ((la_k - rl_a.double()) ** 2) / sp_k["spread_l"])).sum().item())
                    tube_sq_closed_69.append(100.0 * (1.0 - exc_a / max(exc_b, 1e-18)) if exc_b > 1e-12 else 0.0)

                    mu_don = dt_h0.mean(dim=1)
                    md_b = float((wt_t * ((tb_k - mu_don) ** 2).sum(dim=-1)).sum().item())
                    md_a = float((wt_t * ((ta_k - mu_don) ** 2).sum(dim=-1)).sum().item())
                    mean_donor_sq_closed_69.append(100.0 * (1.0 - md_a / max(md_b, 1e-18)))

                d_all = ted_s.astype(np.float64) - tst_s.astype(np.float64)
                dq = q_ed - q_st
                q_ref_rms = max(float(np.sqrt(np.mean(np.sum(q_st ** 2, axis=1)))), 1e-12)
                act_rms_69.append(float(np.sqrt(np.mean(np.sum(d_all[act_rows] ** 2, axis=1)))) / turn_rms_k)
                pre_rms_69.append(float(np.sqrt(np.mean(np.sum(d_all[pre_rows] ** 2, axis=1)))) / turn_rms_k if len(pre_rows) else 0.0)
                intact_rms_69.append(float(np.sqrt(np.mean(np.sum(d_all[intact_rows] ** 2, axis=1)))) / turn_rms_k)
                right_rms_69.append(float(np.sqrt(np.mean(np.sum(d_all[right_rows] ** 2, axis=1)))) / turn_rms_k)
                prompt_rms_69.append(float(np.sqrt(np.mean(np.sum(dq ** 2, axis=1)))) / q_ref_rms)

            med_act = float(np.median(act_rms_69))
            med_pre = float(np.median(pre_rms_69))
            med_int = float(np.median(intact_rms_69))
            med_rgt = float(np.median(right_rms_69))
            unseen_tube_eval[arm_name] = {
                "control_c1_0a_max_abs_turn_diff": c1_turn,
                "control_c1_0a_max_abs_gain_diff": c1_gain,
                "unseen_active_steps": int(len(act_rows)),
                "unseen_wrong_answers_with_active": int(n_w_act_u),
                "unseen_half1_median_hull_sq_err_closed_pct": round(float(np.median(hull_sq_closed_69)), 3),
                "unseen_half1_q1_hull_sq_err_closed_pct": round(float(np.percentile(hull_sq_closed_69, 25)), 3),
                "unseen_half1_q3_hull_sq_err_closed_pct": round(float(np.percentile(hull_sq_closed_69, 75)), 3),
                "unseen_half1_max_hull_sq_err_closed_pct": round(float(np.max(hull_sq_closed_69)), 3),
                "unseen_half1_positive_hull_blocks_of_69": int(sum(x > 0.0 for x in hull_sq_closed_69)),
                "unseen_half1_median_tube_excess_closed_pct": round(float(np.median(tube_sq_closed_69)), 3),
                "unseen_half1_median_donor_mean_sq_err_closed_pct": round(float(np.median(mean_donor_sq_closed_69)), 3),
                "unseen_half1_active_wrong_step_rms_over_turn": round(med_act, 5),
                "unseen_half1_pre_onset_wrong_step_rms_over_turn": round(med_pre, 5),
                "unseen_half1_intact_wrong_step_rms_over_turn": round(med_int, 5),
                "unseen_half1_right_step_rms_over_turn": round(med_rgt, 5),
                "unseen_half1_prompt_step_rms_over_turn": round(float(np.median(prompt_rms_69)), 5),
                "unseen_half1_selectivity_active_over_intact_x": round(med_act / max(med_int, 1e-12), 4),
                "unseen_half1_selectivity_active_over_right_x": round(med_act / max(med_rgt, 1e-12), 4),
            }
            print(f"  [Unseen H1 Tube: {arm_name}] tube={unseen_tube_eval[arm_name]['unseen_half1_median_tube_excess_closed_pct']}% hull={unseen_tube_eval[arm_name]['unseen_half1_median_hull_sq_err_closed_pct']}% right={unseen_tube_eval[arm_name]['unseen_half1_right_step_rms_over_turn']} sel={unseen_tube_eval[arm_name]['unseen_half1_selectivity_active_over_right_x']}x", flush=True)

        ident_doc = compare_identical_token_dirs(
            cached_orig_h0,
            cached_orig_h1,
            tmp_h0_best,
            tmp_h1_best,
            edit_model_rel=str(best_model.relative_to(ROOT)),
            edit_model_sha256=sha_best,
            stock_half0_ref_dir=None,
            stock_half0_baseline_manifest=None,
            expected_model_sha256=decl_doc["model_sha256"],
            permutations=9999,
            declaration=decl_doc,
        )
        assert ident_doc["control_0a"]["max_abs_turn_diff"] == 0.0 and ident_doc["control_0a"]["max_abs_gain_diff"] == 0.0
        save(out_dir / "identical_tokens_unseen.json", ident_doc)
        save(out_dir / "_ckpt_stage3_4_tube.json", unseen_tube_eval)
    finally:
        for d in {scratch_dir, tmp_h0_best, tmp_h1_best, tmp_h1_final}:
            shutil.rmtree(d, ignore_errors=True)

    # Stage 5: Clean-60-v2 greedy 60 prompts (reusing same-card Stock cache)
    print("\n[5/6] Running greedy native generation on 60 Clean-60-v2 prompts...", flush=True)
    cohort = json.loads(COHORT.read_text())
    cases_60 = [dict(id=c["id"], prompt=c["prompt"], max_tokens=1024) for c in cohort]
    c60_stock_cache = SAMECARD_CACHE / "clean60_samecard_stock.json"
    if c60_stock_cache.is_file():
        st60_cached = json.loads(c60_stock_cache.read_text())
        t_st60 = float(st60_cached["elapsed_s"])
        st60_by_id = st60_cached["cases"]
    else:
        st60_dir, t_st60 = run_observe(out_dir, ORIGINAL_MODEL, cases_60, "clean60-stock", "plain")
        st60_by_id = {}
        for c in cohort:
            qid = c["id"]
            st_j = json.loads((st60_dir / qid / "result.json").read_text())
            st60_by_id[qid] = {
                "content": st_j["content"],
                "tokens": [int(s["selected"]) for s in st_j["steps"]],
                "stopped_limit": bool(st_j.get("stopped_limit", False)),
            }
        cleanup_temp(out_dir, "clean60-stock")
        save(c60_stock_cache, {"elapsed_s": t_st60, "cases": st60_by_id})

    ed60_best_dir, t_ed60_best = run_observe(out_dir, best_model, cases_60, f"clean60-{args.prefix}-pass{best_step}", "plain")
    if sha_final != sha_best:
        ed60_fin_dir, t_ed60_fin = run_observe(out_dir, final_model, cases_60, f"clean60-{args.prefix}-pass{final_step}", "plain")
    else:
        ed60_fin_dir, t_ed60_fin = ed60_best_dir, t_ed60_best

    def _summarize_c60(ed_dir: Path, t_ed: float) -> tuple[dict, list[dict], list[dict]]:
        rows, dump = [], []
        for c in cohort:
            qid = c["id"]
            st_c = st60_by_id[qid]
            ed_j = json.loads((ed_dir / qid / "result.json").read_text())
            st_txt, ed_txt = st_c["content"], ed_j["content"]
            st_toks = list(st_c["tokens"])
            ed_toks = [int(s["selected"]) for s in ed_j["steps"]]
            st_g = grade_physics(st_txt, c["expected"])
            ed_g = grade_physics(ed_txt, c["expected"])
            rows.append(dict(
                id=qid, half=int(c["half"]), cohort_correct=bool(c["correct"]),
                stock_steps=len(st_toks), edited_steps=len(ed_toks),
                exact_token_identical=(st_toks == ed_toks),
                stock_cutoff=bool(st_c["stopped_limit"]), edited_cutoff=bool(ed_j.get("stopped_limit", False)),
                stock_doubled=prose_doubled_words(st_txt), edited_doubled=prose_doubled_words(ed_txt),
                stock_grade=st_g, edited_grade=ed_g,
            ))
            dump.append(dict(
                id=qid, half=int(c["half"]), cohort_correct=bool(c["correct"]),
                expected=c["expected"], stock_text=st_txt, edited_text=ed_txt,
                stock_grade=st_g, edited_grade=ed_g,
            ))

        def summarize_split(sub: list[dict]) -> dict:
            st_ok = sum(1 for r in sub if r["stock_grade"]["complete_ok"])
            ed_ok = sum(1 for r in sub if r["edited_grade"]["complete_ok"])
            return dict(
                n=len(sub), stock_greedy_complete=st_ok, edited_greedy_complete=ed_ok,
                edited_avail_ok=sum(1 for r in sub if r["edited_grade"]["avail_ok"]),
                edited_req_ok=sum(1 for r in sub if r["edited_grade"]["req_ok"]),
                edited_verdict_ok=sum(1 for r in sub if r["edited_grade"]["verdict_ok"]),
                stock_wrong_total=sum(1 for r in sub if not r["stock_grade"]["complete_ok"]),
                stock_wrong_repaired=sum(1 for r in sub if (not r["stock_grade"]["complete_ok"]) and r["edited_grade"]["complete_ok"]),
                stock_right_total=sum(1 for r in sub if r["stock_grade"]["complete_ok"]),
                stock_right_kept=sum(1 for r in sub if r["stock_grade"]["complete_ok"] and r["edited_grade"]["complete_ok"]),
                edited_cutoffs=sum(1 for r in sub if r["edited_cutoff"]),
                edited_doubled_words=sum(r["edited_doubled"] for r in sub),
                exact_token_identical=sum(1 for r in sub if r["exact_token_identical"]),
            )

        summ = dict(
            timings_seconds=dict(stock_plain_60=t_st60, edited_plain_60=t_ed),
            half0_all_30=summarize_split([r for r in rows if r["half"] == 0]),
            half0_cohort_W15=summarize_split([r for r in rows if r["half"] == 0 and not r["cohort_correct"]]),
            half0_cohort_C15=summarize_split([r for r in rows if r["half"] == 0 and r["cohort_correct"]]),
            half1_unseen_all_30=summarize_split([r for r in rows if r["half"] == 1]),
            half1_unseen_cohort_W15=summarize_split([r for r in rows if r["half"] == 1 and not r["cohort_correct"]]),
            half1_unseen_cohort_C15=summarize_split([r for r in rows if r["half"] == 1 and r["cohort_correct"]]),
        )
        return summ, rows, dump

    c60_best_sum, c60_best_rows, c60_best_dump = _summarize_c60(ed60_best_dir, t_ed60_best)
    c60_fin_sum, c60_fin_rows, c60_fin_dump = _summarize_c60(ed60_fin_dir, t_ed60_fin)
    cleanup_temp(out_dir, f"clean60-{args.prefix}-pass{best_step}")
    cleanup_temp(out_dir, f"clean60-{args.prefix}-pass{final_step}")
    save(out_dir / "clean60_responses.json", {
        f"best_pass{best_step}": c60_best_dump,
        f"final_pass{final_step}": c60_fin_dump,
    })
    print("  Clean-60-v2 best summary:", json.dumps(c60_best_sum, indent=2), flush=True)

    # Stage 6: Ordinary-30 greedy + 70-matrix identical-token spillover (reusing same-card Stock cache)
    print("\n[6/6] Running 30 ordinary/general prompts + 70-matrix identical-token spillover...", flush=True)
    ord_cases = json.loads((SHARED_DIR / "ord30_cases.json").read_text())
    ord_payload = [dict(id=c["id"], prompt=c["prompt"], max_tokens=c["max_tokens"]) for c in ord_cases]
    ord_stock_cache = SAMECARD_CACHE / "ord30_samecard_stock.json"
    if ord_stock_cache.is_file():
        ord_st_cached = json.loads(ord_stock_cache.read_text())
        t_st_ord = float(ord_st_cached["elapsed_s"])
        ord_st_by_id = ord_st_cached["cases"]
    else:
        st_ord_dir, t_st_ord = run_observe(out_dir, ORIGINAL_MODEL, ord_payload, "ord-stock", "plain")
        ord_st_by_id = {}
        for c in ord_cases:
            qid = c["id"]
            st_r = json.loads((st_ord_dir / qid / "result.json").read_text())
            ord_st_by_id[qid] = {
                "content": st_r["content"],
                "tokens": [int(s["selected"]) for s in st_r["steps"]],
                "stopped_limit": bool(st_r.get("stopped_limit", False)),
            }
        cleanup_temp(out_dir, "ord-stock")
        save(ord_stock_cache, {"elapsed_s": t_st_ord, "cases": ord_st_by_id})

    ed_ord_dir, t_ed_ord = run_observe(out_dir, best_model, ord_payload, f"ord-{args.prefix}-pass{best_step}", "plain")

    ord_rows, ord_dump, ident_cases = [], [], []
    for c in ord_cases:
        qid = c["id"]
        st_c = ord_st_by_id[qid]
        ed_r = json.loads((ed_ord_dir / qid / "result.json").read_text())
        st_toks = list(st_c["tokens"])
        ed_toks = [int(s["selected"]) for s in ed_r["steps"]]
        ident_cases.append(dict(id=qid, prompt=c["prompt"], teacher_tokens=st_toks, max_tokens=len(st_toks)))
        st_chk = check_verifiable_answer(c, st_c["content"])
        ed_chk = check_verifiable_answer(c, ed_r["content"])
        ord_rows.append(dict(
            id=qid, group=c["group"], stock_steps=len(st_toks), edited_steps=len(ed_toks),
            exact_token_identical=(st_toks == ed_toks),
            stock_cutoff=bool(st_c["stopped_limit"]), edited_cutoff=bool(ed_r.get("stopped_limit", False)),
            stock_doubled=prose_doubled_words(st_c["content"]), edited_doubled=prose_doubled_words(ed_r["content"]),
            stock_check=st_chk, edited_check=ed_chk,
        ))
        ord_dump.append(dict(
            id=qid, group=c["group"], prompt=c["prompt"], stock_text=st_c["content"], edited_text=ed_r["content"],
            stock_check=st_chk, edited_check=ed_chk,
        ))
    cleanup_temp(out_dir, f"ord-{args.prefix}-pass{best_step}")

    ord_ident_cache_dir = SAMECARD_CACHE / "ord30_ident_turns"
    ord_ident_cache_dir.mkdir(parents=True, exist_ok=True)
    max_0a_turn_diff = max_0a_gain_diff = 0.0
    group_names = ("all_30", "prose_12", "general_6", "arithmetic_6", "language_6")
    sq_diff_resp = {g: np.zeros(70, dtype=np.float64) for g in group_names}
    sq_orig_resp = {g: np.zeros(70, dtype=np.float64) for g in group_names}
    sq_diff_prompt = np.zeros(70, dtype=np.float64)
    sq_orig_prompt = np.zeros(70, dtype=np.float64)
    n_resp_toks = {g: 0 for g in group_names}
    n_prompt_toks = 0
    t_cap_st = t_cap_ed = 0.0
    case_group = {c["id"]: c["group"] for c in ord_cases}

    def bucket_of(grp: str) -> str:
        if grp in ("background-calibration", "background-heldout"):
            return "prose_12"
        if grp == "general-capability":
            return "general_6"
        if grp.startswith("control-arithmetic"):
            return "arithmetic_6"
        return "language_6"

    for start in range(0, len(ident_cases), 10):
        batch = ident_cases[start:start + 10]
        need_st = any(not (ord_ident_cache_dir / f"{ic['id']}.npz").is_file() for ic in batch)
        if need_st:
            st_cap, dt_s = run_observe(out_dir, ORIGINAL_MODEL, batch, f"ident-st-{start}", "capture_residual")
            t_cap_st += dt_s
            for ic in batch:
                qid = ic["id"]
                cap_res = json.loads((st_cap / qid / "result.json").read_text())
                n_pos = int(cap_res["steps"][-1]["input_position"]) + 1
                p_len = int(cap_res["prompt_tokens"])
                t_st, g_st = extract_70_turns(st_cap / qid, n_pos)
                np.savez(ord_ident_cache_dir / f"{qid}.npz", turns=t_st, gains=g_st, n_pos=n_pos, p_len=p_len)
            cleanup_temp(out_dir, f"ident-st-{start}")

        ed_cap, dt_e = run_observe(out_dir, best_model, batch, f"ident-ed-{start}", "capture_residual")
        t_cap_ed += dt_e
        for ic in batch:
            qid = ic["id"]
            st_npz = np.load(ord_ident_cache_dir / f"{qid}.npz")
            n_pos = int(st_npz["n_pos"])
            p_len = int(st_npz["p_len"])
            t_st = st_npz["turns"]
            g_st = st_npz["gains"]
            t_ed, g_ed = extract_70_turns(ed_cap / qid, n_pos)
            max_0a_turn_diff = max(max_0a_turn_diff, float(np.max(np.abs(t_ed[:, 0, :] - t_st[:, 0, :]))))
            max_0a_gain_diff = max(max_0a_gain_diff, float(np.max(np.abs(g_ed[:, 0] - g_st[:, 0]))))
            diff_sq = ((t_ed.astype(np.float64) - t_st.astype(np.float64)) ** 2).sum(axis=2)
            orig_sq = (t_st.astype(np.float64) ** 2).sum(axis=2)
            sq_diff_prompt += diff_sq[:p_len].sum(axis=0)
            sq_orig_prompt += orig_sq[:p_len].sum(axis=0)
            n_prompt_toks += p_len
            if n_pos > p_len:
                b = bucket_of(case_group[qid])
                for gk in ("all_30", b):
                    sq_diff_resp[gk] += diff_sq[p_len:].sum(axis=0)
                    sq_orig_resp[gk] += orig_sq[p_len:].sum(axis=0)
                    n_resp_toks[gk] += (n_pos - p_len)
        cleanup_temp(out_dir, f"ident-ed-{start}")

    assert max_0a_turn_diff == 0.0 and max_0a_gain_diff == 0.0

    def rms_summary(diff_vec: np.ndarray, orig_vec: np.ndarray) -> dict:
        ratio = np.sqrt(diff_vec / np.maximum(orig_vec, 1e-18))
        r1 = ratio[1:]
        mx_i = int(np.argmax(r1)) + 1
        return dict(
            median_1_69=round(float(np.median(r1)), 6),
            q1_1_69=round(float(np.percentile(r1, 25)), 6),
            q3_1_69=round(float(np.percentile(r1, 75)), 6),
            max_1_69=round(float(np.max(r1)), 6),
            max_matrix=f"{mx_i // 2}{'a' if mx_i % 2 == 0 else 'f'}",
            per_matrix_70=[round(float(v), 5) for v in ratio],
        )

    verif = [r for r in ord_rows if r["stock_check"] is not None]
    prose = [r for r in ord_rows if r["stock_check"] is None]
    ord_summary = dict(
        timings_seconds=dict(stock_plain_30=t_st_ord, edited_plain_30=t_ed_ord, stock_ident_cap=round(t_cap_st, 2), edited_ident_cap=round(t_cap_ed, 2)),
        verifiable_total=len(verif),
        stock_verifiable_ok=sum(1 for r in verif if r["stock_check"]["ok"]),
        edited_verifiable_ok=sum(1 for r in verif if r["edited_check"]["ok"]),
        exact_token_identical_all_30=sum(1 for r in ord_rows if r["exact_token_identical"]),
        exact_token_identical_verifiable_18=sum(1 for r in verif if r["exact_token_identical"]),
        stock_cutoffs_30=sum(1 for r in ord_rows if r["stock_cutoff"]),
        edited_cutoffs_30=sum(1 for r in ord_rows if r["edited_cutoff"]),
        prose_12_stock_doubled=sum(r["stock_doubled"] for r in prose),
        prose_12_edited_doubled=sum(r["edited_doubled"] for r in prose),
        verifiable_regressions=[r["id"] for r in verif if r["stock_check"]["ok"] and not r["edited_check"]["ok"]],
        verifiable_gains=[r["id"] for r in verif if (not r["stock_check"]["ok"]) and r["edited_check"]["ok"]],
    )
    ord_spillover = dict(
        control_0a=dict(max_abs_turn_diff=max_0a_turn_diff, max_abs_gain_diff=max_0a_gain_diff),
        prompt_tokens=n_prompt_toks,
        response_tokens=n_resp_toks,
        ordinary_prompt_rms_move_over_turn=rms_summary(sq_diff_prompt, sq_orig_prompt),
        ordinary_response_rms_move_over_turn={g: rms_summary(sq_diff_resp[g], sq_orig_resp[g]) for g in group_names},
    )
    save(out_dir / "ordinary_responses.json", ord_dump)

    raw_summary = dict(
        completed_at_ct=now_ct(),
        total_eval_seconds=round(time.monotonic() - t_all, 2),
        run_name=args.run,
        arm_prefix=args.prefix,
        best_step=best_step,
        final_step=final_step,
        best_model=str(best_model.relative_to(ROOT)),
        final_model=str(final_model.relative_to(ROOT)),
        gguf_audit_best=gguf_best,
        gguf_audit_final=gguf_final,
        best_vs_final_delta_alignment=best_vs_final_alignment,
        per_pass_build_ridge_audit=build_log_summary,
        unseen_clean60_half1_manifold_tube=unseen_tube_eval,
        identical_tokens_word_conditioned_test=ident_doc.get("word_conditioned_test"),
        identical_tokens_localized_step_summary=ident_doc.get("localized_step_summary_matrices_1_69"),
        identical_tokens_control_0a=ident_doc.get("control_0a"),
        clean60_greedy_diagnostic_best=c60_best_sum,
        clean60_greedy_diagnostic_final=c60_fin_sum,
        clean60_per_case_best=c60_best_rows,
        clean60_per_case_final=c60_fin_rows,
        ordinary_30_live_summary_best=ord_summary,
        ordinary_30_computational_spillover_best=ord_spillover,
        ordinary_30_per_case_best=ord_rows,
    )
    save(out_dir / "remote_summary_pre_cross90_grade.json", raw_summary)
    print(f"\nREMOTE EVAL COMPLETE ({args.run}) in {raw_summary['total_eval_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
