#!/usr/bin/env python3
"""Read-only post-run evaluation of Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`).

Evaluates the sealed checkpoints of `layerwise-harmony-clean60-v4-69core-stock-deadzone`
(`working/best.gguf` = Pass 3, SHA `64f182d7d272bb4ec1e10c55f64e8c85d82ced5a15ca2cc1764da52583eeca5a`,
and `working/current.gguf` = Pass 5, SHA `776db7c8cc5aab9b7a83bd997b37d92e7b527b776b048f62a4114bb9e1e0b61a`):

  1. Whole-GGUF byte integrity audit (`532/532` non-core69 tensors byte-identical to `ORIGINAL_MODEL`,
     including all `8` `0a` tensors, `token_embd`, all `105` PLE shortcut tensors, all `216` 1D norm/scale gains,
     and all `132` inner `Q/K/V` and `gate/up` tensors; `0` `NaN`/`Inf`; per-tensor `dW/W %`, changed BF16 counts,
     SVD stable rank, regional `attn_output` vs `ffn_down` / `0..19` vs `20..26` vs `27..34` breakdown, Pass 3 vs
     Pass 5 delta cosine, and per-pass chosen-ridge audit from `passes/pass-*/build.jsonl`).
  2. Strictly unseen `Clean-60-v2` Half-1 identical-token evaluation (`0a == 0.0`, zero Half-1 labels read):
     (2A) Out-of-sample Half-0 clean donor `(Turn, Gain)` convex-hull + LOO dead-zone manifold tube closure
          (`hull_sq_err_closed_pct`, `tube_excess_closed_pct`, `donor_mean_sq_err_closed_pct`, selectivities)
          across BOTH `best.gguf` (Pass 3) and `current.gguf` (Pass 5).
     (2B) Canonical native `observe-stream` `compare_identical_token_dirs` (`9,999` word-conditioned permutations,
          `0a == 0.0`) on `best.gguf` (Pass 3), using scratch folders strictly inside `OUT` so ZERO files are ever
          written inside `studies/04-round-2-overlap/`.
  3. Cross-domain 90-prompt native greedy evaluation (`Faraday P2 16` `$`-safe + case-level `A01, A02, B01, B02,
     C01, A06, A08` & `sub_err / climb_add / req_err` audit, `Conditional-30`, `DNA Indel 10`, `Arith3D 10`,
     `Symbolic Unseen Half-1 24` with 12-pair partner audit) across BOTH `best.gguf` (Pass 3) and `current.gguf`
     (Pass 5).
  4. Live `60`-prompt `Clean-60-v2` native greedy generation (`Half 0` & unseen `Half 1`) + `30`-prompt
     ordinary/general tasks (`18` verifiable + `70`-matrix identical-token spillover `0a == 0.0`) on `best.gguf`.

Strictly read-only on `studies/04-round-2-overlap/`; never touches `reserved-40b` or any sealed panel;
cleans up all scratch `.f32` and `raw-*` capture folders immediately after saving JSON summaries.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import gc
import hashlib
import json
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"))
sys.path.insert(0, str(ROOT / "records/development/2026-12-12-joint-deliberation-and-proposal"))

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

from step3a_v3_bystander_panel import build_bystander_48_panel
from stage4c_part2_nonceiling_probe import build_nonceiling_suite
from carbon_test5_round3a_counterexamples_and_scope import (
    build_prospective_conditional_30_panel,
    eval_90_prompts_preserving_all_case_ids,
)
from carbon_test6_fisher_star_69core import (
    P2_DIR,
    STAGE3_DIR,
    STAGE4_DIR,
    LIB_DIR,
    _build_fold_isolated_spec,
    audit_symbolic_12_pairs_and_cond30_strict,
)

OUT = Path(__file__).resolve().parent
RUN = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone"
BEST_MODEL = RUN / "working/best.gguf"
FINAL_MODEL = RUN / "working/current.gguf"
RESULT_JSON = RUN / "result.json"
DECL_JSON = RUN / "declaration.json"
ORIG_H0 = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline"
BG_ANCHOR_8 = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json"
TENSORS = ROOT / "studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json"
ARCH = ROOT / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
COHORT = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json"
ORD_CASES = ROOT / "studies/04-round-2-overlap/runs/d2-path/ordinary/cases.json"
GEN_CASES = ROOT / "records/development/2026-11-24-cont5-fresh-transfer-eval/eval-22-cases.json"
TRACK1A_SUMMARY = ROOT / "records/development/2026-12-12-track1a-v3-69core-fisher-eval/summary.json"


class _NoopRecorder:
    @contextmanager
    def span(self, _name: str, **_kw):
        yield {}

    def metric(self, *_a, **_kw) -> None:
        return None

    def event(self, *_a, **_kw) -> None:
        return None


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
    """Verify byte-for-byte integrity of all 532 non-core69 GGUF tensors and extract exact F32 deltas for the 69 core matrices."""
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
    assert len(editable_69) == 69, f"Expected 69 core editable tensors, got {len(editable_69)}"
    assert "blk.0.attn_output.weight" not in editable_69, "0a must never be in core69_output_only!"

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
    """Compute global and sublayer Frobenius alignment between two cumulative 69-core delta maps."""
    all_keys = sorted(set(d_a) | set(d_b))
    dot_all = 0.0
    n_a_all = 0.0
    n_b_all = 0.0
    by_sub = {"attn_output": [0.0, 0.0, 0.0], "ffn_down": [0.0, 0.0, 0.0]}
    per_tensor_cos: list[dict[str, Any]] = []
    for k in all_keys:
        a = d_a.get(k)
        b = d_b.get(k)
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


def summarize_pass_build_logs() -> dict[str, Any]:
    """Read-only summary of chosen ridges, dead-zone counts, and sub-0.05 low-ridge steps across Pass 1..5."""
    out: dict[str, Any] = {}
    for p_dir in sorted(RUN.glob("pass-*")):
        bfile = p_dir / "build.jsonl"
        if not bfile.exists():
            continue
        rows = [json.loads(line) for line in bfile.read_text().splitlines() if line.strip()]
        written = [r for r in rows if bool(r.get("written"))]
        ridges = [float(r["best_lam"]) for r in written if r.get("best_lam") is not None]
        sub_005 = [
            {
                "matrix": r.get("matrix"),
                "best_lam": r.get("best_lam"),
                "dw_over_w_pct": r.get("dw_over_w_pct"),
                "clean_dz_active_frac": r.get("clean_dz_active_frac"),
                "bg_dz_active_frac": r.get("bg_dz_active_frac"),
            }
            for r in written
            if r.get("best_lam") is not None and float(r["best_lam"]) < 0.05
        ]
        ridge_hist: dict[str, int] = {}
        for rg in sorted(set(ridges)):
            ridge_hist[str(rg)] = sum(1 for x in ridges if x == rg)
        out[p_dir.name] = {
            "blocks_total": len(rows),
            "blocks_written": len(written),
            "ridge_histogram_written": ridge_hist,
            "sub_0_05_ridge_count": len(sub_005),
            "sub_0_05_ridge_blocks": sub_005,
        }
    return out


def _capture_projection_batch_in_out(
    model_path: Path,
    scratch_dir: Path,
    name: str,
    wanted: list[str],
    members: list[dict],
) -> list[np.ndarray]:
    """Run identical-token native `observe-stream ... capture projection stream` strictly inside `OUT`
    (`ZERO` writes inside `studies/04-round-2-overlap/`), matching `io_influence_ops.passed` bit-for-bit.
    """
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
                    if label not in stream.metadata:
                        raise ValueError(f"Missing native row {label}")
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
    """Acquire exact same-mode native `(turn, gain)` `.f32` folder strictly inside `OUT`."""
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


def run_native_unseen_half1_tube_and_identical_tokens(
    sha_pass3: str,
    sha_pass5: str,
    spec_full: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run native `observe-stream` identical-tokens captures ONCE in scratch inside `OUT` (`< 3 GiB` RAM,
    `ZERO` writes inside `studies/04-round-2-overlap/`) and score BOTH:
      (a) Out-of-sample Half-1 `(Turn, Gain)` manifold-tube closure on Pass 3 (`best.gguf`) & Pass 5 (`current.gguf`),
      (b) Canonical `compare_identical_token_dirs` (`9,999` perms, `0a == 0.0`) on Pass 3 (`best.gguf`).
    """
    t0 = time.monotonic()
    decl = json.loads(DECL_JSON.read_text())
    members, index = load_cohort(decl)
    fit_members, unseen_members = split_halves(members)
    tensors = json.loads(TENSORS.read_text())
    order = list(matrices(index["layers"]))
    rule = decl.get("rule") or {}
    manifest_rel = rule.get("stock_half0_baseline_manifest")
    manifest_path = (ROOT / str(manifest_rel)).resolve() if manifest_rel else None

    scratch_dir = OUT / "scratch-passes"
    tmp_orig_h1 = OUT / "tmp-orig-half1"
    tmp_h0_p3 = OUT / "tmp-edited-half0-p3"
    tmp_h1_p3 = OUT / "tmp-edited-half1-p3"
    tmp_h1_p5 = OUT / "tmp-edited-half1-p5"
    for d in (scratch_dir, tmp_orig_h1, tmp_h0_p3, tmp_h1_p3, tmp_h1_p5):
        if d.exists():
            shutil.rmtree(d)
    try:
        _acquire_same_mode_dir_in_out(
            scratch_dir,
            unseen_members,
            tensors,
            order,
            model_path=ORIGINAL_MODEL,
            expected_model_sha256=decl["model_sha256"],
            folder=tmp_orig_h1,
            tag_prefix="lwv4-orig-half1",
        )
        _acquire_same_mode_dir_in_out(
            scratch_dir,
            fit_members,
            tensors,
            order,
            model_path=BEST_MODEL,
            expected_model_sha256=sha_pass3,
            folder=tmp_h0_p3,
            tag_prefix="lwv4-p3-half0",
        )
        _acquire_same_mode_dir_in_out(
            scratch_dir,
            unseen_members,
            tensors,
            order,
            model_path=BEST_MODEL,
            expected_model_sha256=sha_pass3,
            folder=tmp_h1_p3,
            tag_prefix="lwv4-p3-half1",
        )
        _acquire_same_mode_dir_in_out(
            scratch_dir,
            unseen_members,
            tensors,
            order,
            model_path=FINAL_MODEL,
            expected_model_sha256=sha_pass5,
            folder=tmp_h1_p5,
            tag_prefix="lwv4-p5-half1",
        )

        # (A) Out-of-sample Half-1 manifold-tube evaluation from `.f32` memmaps (`< 1.5 GiB` RAM)
        dev = torch.device("cuda:0")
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
            t_h0_steps[:, pos_i, :] = exp._read_turn_prefix(
                ORIG_H0 / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit
            )
            t_u_stock[:, pos_i, :] = exp._read_turn_prefix(
                tmp_orig_h1 / f"turn-{kind_i}-{layer_i}.f32", steps_u, expected_total_rows=steps_u + q_u
            )

        loc_u = core.score_external_steps_with_localizer(
            t_h0_steps, fit_counts, fit_correct, t_u_stock, unseen_counts, device=dev
        )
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
            ("track1b_v4_best_pass3", tmp_h1_p3),
            ("track1b_v4_final_pass5", tmp_h1_p5),
        ):
            t0_st = np.memmap(tmp_orig_h1 / "turn-attention-0.f32", dtype="<f4", mode="r", shape=(steps_u + q_u, 1536))
            g0_st = np.memmap(tmp_orig_h1 / "gain-attention-0.f32", dtype="<f4", mode="r", shape=(steps_u + q_u,))
            t0_ed = np.memmap(arm_dir / "turn-attention-0.f32", dtype="<f4", mode="r", shape=(steps_u + q_u, 1536))
            g0_ed = np.memmap(arm_dir / "gain-attention-0.f32", dtype="<f4", mode="r", shape=(steps_u + q_u,))
            c1_turn = float(np.max(np.abs(np.asarray(t0_ed) - np.asarray(t0_st))))
            c1_gain = float(np.max(np.abs(np.asarray(g0_ed) - np.asarray(g0_st))))
            del t0_st, g0_st, t0_ed, g0_ed
            assert c1_turn == 0.0 and c1_gain == 0.0, f"Control C1 failed on {arm_name}: {c1_turn}, {c1_gain}"

            hull_sq_closed_69, tube_sq_closed_69, mean_donor_sq_closed_69 = [], [], []
            act_rms_69, pre_rms_69, intact_rms_69, right_rms_69, prompt_rms_69 = [], [], [], [], []

            for pos_i, layer_i, kind_i in order[1:]:
                sp_k = spec_full["per_pos"][pos_i]
                th0_mm = np.memmap(ORIG_H0 / f"turn-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_fit + q_fit, 1536))
                gh0_mm = np.memmap(ORIG_H0 / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_fit + q_fit,))
                tst_mm = np.memmap(tmp_orig_h1 / f"turn-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_u + q_u, 1536))
                gst_mm = np.memmap(tmp_orig_h1 / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_u + q_u,))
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

                    rt_b, rl_b, _ = lhp.compute_manifold_tube_targets(
                        tb_k.float(), lb_k.float(), dt_h0.float(), dl_h0.float(), sp_k["r_hull_turn"], sp_k["r_hull_gain"], hull_iters=60
                    )
                    rt_a, rl_a, _ = lhp.compute_manifold_tube_targets(
                        ta_k.float(), la_k.float(), dt_h0.float(), dl_h0.float(), sp_k["r_hull_turn"], sp_k["r_hull_gain"], hull_iters=60
                    )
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
            med_pre = max(float(np.median(pre_rms_69)), 1e-12)
            med_int = max(float(np.median(intact_rms_69)), 1e-12)
            med_rig = max(float(np.median(right_rms_69)), 1e-12)
            med_prm = float(np.median(prompt_rms_69))
            unseen_tube_eval[arm_name] = {
                "control_c1_0a_max_abs_turn_diff": c1_turn,
                "control_c1_0a_max_abs_gain_diff": c1_gain,
                "unseen_half1_positive_hull_blocks_of_69": int(sum(1 for c in hull_sq_closed_69 if c > 0.0)),
                "unseen_half1_median_hull_sq_err_closed_pct": round(float(np.median(hull_sq_closed_69)), 2),
                "unseen_half1_peak_hull_sq_err_closed_pct": round(float(np.max(hull_sq_closed_69)), 2),
                "unseen_half1_median_tube_excess_closed_pct": round(float(np.median(tube_sq_closed_69)), 2),
                "unseen_half1_median_donor_mean_sq_err_closed_pct": round(float(np.median(mean_donor_sq_closed_69)), 2),
                "unseen_half1_active_wrong_step_rms_over_turn": round(med_act, 5),
                "unseen_half1_pre_onset_wrong_step_rms_over_turn": round(med_pre, 5),
                "unseen_half1_intact_wrong_step_rms_over_turn": round(med_int, 5),
                "unseen_half1_right_step_rms_over_turn": round(med_rig, 5),
                "unseen_half1_prompt_rms_over_turn": round(med_prm, 5),
                "unseen_half1_selectivity_active_over_right_x": round(med_act / med_rig, 3),
                "unseen_half1_selectivity_active_over_intact_x": round(med_act / med_int, 3),
                "unseen_half1_selectivity_active_over_pre_onset_x": round(med_act / med_pre, 3),
            }
            ev = unseen_tube_eval[arm_name]
            print(
                f"  [Unseen H1: {arm_name:34s}] C1=0.0 | pos={ev['unseen_half1_positive_hull_blocks_of_69']}/69 | "
                f"hull_closed={ev['unseen_half1_median_hull_sq_err_closed_pct']:+.2f}% (tube_exc={ev['unseen_half1_median_tube_excess_closed_pct']:+.2f}%, "
                f"mean_don={ev['unseen_half1_median_donor_mean_sq_err_closed_pct']:+.2f}%) | "
                f"act={med_act:.4f} pre={med_pre:.4f} right={med_rig:.4f} prm={med_prm:.4f} | sel(act/right)={ev['unseen_half1_selectivity_active_over_right_x']:.2f}x",
                flush=True,
            )

        # (B) Reuse the exact same captured folders for canonical 9,999-perm word-conditioned test on Pass 3!
        doc = compare_identical_token_dirs(
            ORIG_H0,
            tmp_orig_h1,
            tmp_h0_p3,
            tmp_h1_p3,
            edit_model_rel=str(BEST_MODEL.relative_to(ROOT)),
            edit_model_sha256=sha_pass3,
            stock_half0_ref_dir=ORIG_H0,
            stock_half0_baseline_manifest=manifest_path,
            expected_model_sha256=decl["model_sha256"],
            permutations=9999,
            declaration=decl,
        )
        c1 = doc["control_0a"]
        if c1["max_abs_turn_diff"] != 0.0 or c1["max_abs_gain_diff"] != 0.0:
            raise ValueError(f"Control C1 failed at 0a: {c1}")
        doc["eval_seconds"] = round(time.monotonic() - t0, 2)
        save(OUT / "identical_tokens_unseen.json", doc)
        return unseen_tube_eval, doc
    finally:
        for d in (scratch_dir, tmp_orig_h1, tmp_h0_p3, tmp_h1_p3, tmp_h1_p5):
            shutil.rmtree(d, ignore_errors=True)


def run_cross_domain_90_prompts(models_to_eval: dict[str, Path], lock_path: Path) -> dict[str, Any]:
    """Run the 90-prompt cross-domain native generation suite (`Faraday P2 16`, `Cond30`, `DNA Indel 10`,
    `Arith3D 10`, `Symbolic H1 24` with 12-pair partner audit) directly on the sealed `.gguf` files.
    """
    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [
        c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
    ]
    cond_30_cases = build_prospective_conditional_30_panel()

    s48_stock = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    stock_sym_task_ids = {str(r["id"]) for r in s48_stock if int(r["half"]) == 1 and bool(r["scores"]["task_exact"])}
    stock_sym_op_ids = {str(r["id"]) for r in s48_stock if int(r["half"]) == 1 and bool(r["scores"]["op_ok"])}
    s4b = json.loads((STAGE4_DIR / "stage4b_zone_isolation_results.json").read_text())
    stock_p2_ids = {str(p["id"]) for p in s4b["stock"]["physics_p2_1792"]["problems"] if bool(p["exact"])}
    s4c = json.loads((STAGE4_DIR / "stage4c_part2_nonceiling_results.json").read_text())
    stock_arith_ids = {
        str(c["id"])
        for c in s4c["stock"]["per_case"]
        if c["domain"] == "nonframe_3digit_alternating_arith" and bool(c["exact"])
    }

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    out_arms: dict[str, Any] = {}
    for arm_id, mpath in models_to_eval.items():
        read_through(mpath)
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            t_a = time.monotonic()
            res_90 = eval_90_prompts_preserving_all_case_ids(
                sym_h1_cases,
                p2_panel,
                dna_arith_cases,
                cond_30_cases,
                stock_sym_task_ids,
                stock_sym_op_ids,
                stock_p2_ids,
                stock_arith_ids,
                str(mpath),
                (),
                env,
                f"track1b-{arm_id}",
                only_cond_30=False,
            )
            dt = round(time.monotonic() - t_a, 2)

        strict_audit = audit_symbolic_12_pairs_and_cond30_strict(res_90)
        sym_s = res_90["symbolic_unseen_half1"]
        p12 = strict_audit["symbolic_12_pairs"]
        p2_a = res_90["physics_p2_dollar_safe_audit"]
        p2_raw = res_90["physics_p2_1792"]
        dna_s = res_90["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]
        ari_s = res_90["dna_and_arith"]["by_domain"]["nonframe_3digit_alternating_arith"]
        ari_tr = res_90["dna_and_arith"]["arith3d_transitions_vs_stock"]
        c30_st = strict_audit["cond30_strict_audit"]
        print(
            f"  [Cross-Domain 90: {arm_id:24s}] ({dt:5.1f}s) | "
            f"P2={p2_a['dollar_safe_exact_of_16']:2d}/16 (k={p2_a['kept_of_8']} n={p2_a['new_of_8']} l={p2_a['lost_of_8']} | "
            f"sub_err={p2_raw.get('sub_err')} climb_add={p2_raw.get('climb_add')} req_err={p2_raw.get('req_err')}) | "
            f"Cond30: end_rule={c30_st['ended_with_rule_of_30']}/30 full={c30_st['full_exact_answers_of_30']}/30 fam={c30_st['whole_families_exact_of_6']}/6 | "
            f"DNA={dna_s['exact']}/10 | Arith3D={ari_s['exact']}/10 (k={len(ari_tr['kept_ids'])} n={len(ari_tr['new_ids'])} l={len(ari_tr['lost_ids'])}) | "
            f"SymH1={sym_s['task_exact']:2d}/24 (pairs_both={p12['both_tasks_right_of_12']}/12)",
            flush=True,
        )
        out_arms[arm_id] = {
            "elapsed_s": dt,
            "model_path": str(mpath.relative_to(ROOT)),
            "round3b_strict_partner_and_family_audit": strict_audit,
            **res_90,
        }
    return out_arms


def run_observe(model_path: Path, cases_payload: list[dict], tag: str, mode: str) -> tuple[Path, float]:
    out_dir = OUT / f"raw-{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cases_path = OUT / f"cases-{tag}.json"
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
        with (OUT / f"{tag}.stdout.jsonl").open("w") as stdout, (OUT / f"{tag}.stderr.log").open("w") as stderr:
            subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True)
        elapsed = round(time.monotonic() - t0, 2)
    return out_dir, elapsed


def cleanup_temp(tag: str) -> None:
    shutil.rmtree(OUT / f"raw-{tag}", ignore_errors=True)
    for fn in (f"cases-{tag}.json", f"{tag}.stdout.jsonl", f"{tag}.stderr.log"):
        p = OUT / fn
        if p.exists():
            p.unlink()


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


def load_30_ordinary_prompts() -> list[dict]:
    ord_raw = json.loads(ORD_CASES.read_text())
    gen_raw = [c for c in json.loads(GEN_CASES.read_text()) if c["id"].startswith("gen-")]
    cases = []
    for c in gen_raw:
        cases.append(dict(
            id=c["id"],
            group="general-capability",
            prompt=c["prompt"],
            max_tokens=int(c["max_tokens"]),
            expected=None,
        ))
    for c in ord_raw:
        cases.append(dict(
            id=c["id"],
            group=c["group"],
            prompt=c["prompt"],
            max_tokens=int(c["max_tokens"]),
            expected=c.get("expected"),
        ))
    assert len(cases) == 30
    return cases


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
    t_all = time.monotonic()
    res_doc = json.loads(RESULT_JSON.read_text())
    decl_doc = json.loads(DECL_JSON.read_text())
    sha_pass3_expected = str(res_doc["best_model_sha256"])
    sha_pass5_expected = str(res_doc["steps"][-1]["model_sha256"])
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")

    ckpt_1 = OUT / "_ckpt_stage1_gguf.json"
    if ckpt_1.exists():
        print("[1/6] Loading cached Stage 1 GGUF byte audit...", flush=True)
        c1_doc = json.loads(ckpt_1.read_text())
        gguf_pass3 = c1_doc["gguf_pass3"]
        gguf_pass5 = c1_doc["gguf_pass5"]
        pass3_vs_pass5_alignment = c1_doc["pass3_vs_pass5_alignment"]
        build_log_summary = c1_doc["build_log_summary"]
    else:
        print("[1/6] Auditing whole-GGUF bytes & 69/532 tensor partition on best.gguf (Pass 3) & current.gguf (Pass 5)...", flush=True)
        gguf_pass3, deltas_pass3 = verify_core69_gguf_and_extract_deltas(BEST_MODEL, sha_pass3_expected)
        print(
            f"  Pass 3 (best.gguf) OK: SHA={gguf_pass3['model_sha256'][:12]} | non_edit_exact={gguf_pass3['non_editable_exact']}/532 "
            f"(0a={gguf_pass3['zero_a_exact_tensors']}, PLE={gguf_pass3['ple_shortcut_exact_tensors']}) | "
            f"changed={gguf_pass3['target_changed_tensors']}/69 ({gguf_pass3['target_changed_bf16_values']:,} BF16 vals) | "
            f"med_dW(all69)={gguf_pass3['cumulative_median_dw_pct_all69']}% med_dW(chg)={gguf_pass3['cumulative_median_dw_pct_changed']}% "
            f"max={gguf_pass3['cumulative_max_dw_pct']}% ({gguf_pass3['cumulative_max_tensor']}) | "
            f"med_stable_rank={gguf_pass3['median_dw_stable_rank_changed']}",
            flush=True,
        )
        gguf_pass5, deltas_pass5 = verify_core69_gguf_and_extract_deltas(FINAL_MODEL, sha_pass5_expected)
        print(
            f"  Pass 5 (current.gguf) OK: SHA={gguf_pass5['model_sha256'][:12]} | non_edit_exact={gguf_pass5['non_editable_exact']}/532 | "
            f"changed={gguf_pass5['target_changed_tensors']}/69 ({gguf_pass5['target_changed_bf16_values']:,} BF16 vals) | "
            f"med_dW(all69)={gguf_pass5['cumulative_median_dw_pct_all69']}% max={gguf_pass5['cumulative_max_dw_pct']}% ({gguf_pass5['cumulative_max_tensor']})",
            flush=True,
        )
        pass3_vs_pass5_alignment = compare_delta_dicts(deltas_pass3, deltas_pass5)
        del deltas_pass3, deltas_pass5
        gc.collect()
        torch.cuda.empty_cache()
        build_log_summary = summarize_pass_build_logs()
        print(f"  Pass 3 vs Pass 5 delta cosine: {pass3_vs_pass5_alignment['global_frobenius_cosine']}", flush=True)
        save(ckpt_1, dict(
            gguf_pass3=gguf_pass3,
            gguf_pass5=gguf_pass5,
            pass3_vs_pass5_alignment=pass3_vs_pass5_alignment,
            build_log_summary=build_log_summary,
        ))

    ckpt_cd = OUT / "_ckpt_stage2_cross90.json"
    if ckpt_cd.exists():
        print("\n[2/6] Loading cached cross-domain 90-prompt results...", flush=True)
        cross_domain_90 = json.loads(ckpt_cd.read_text())
    else:
        print("\n[2/6] Running cross-domain 90-prompt native generation suite (Faraday P2 16, Cond30, DNA 10, Arith3D 10, SymH1 24) on Pass 3 & Pass 5...", flush=True)
        cross_domain_90 = run_cross_domain_90_prompts(
            {
                "best_pass3": BEST_MODEL,
                "final_pass5": FINAL_MODEL,
            },
            lock_path,
        )
        save(ckpt_cd, cross_domain_90)

    ckpt_tube = OUT / "_ckpt_stage3_4_tube.json"
    if ckpt_tube.exists() and (OUT / "identical_tokens_unseen.json").exists():
        print("\n[3-4/6] Loading cached Unseen H1 tube + identical-tokens results...", flush=True)
        unseen_tube_eval = json.loads(ckpt_tube.read_text())
        ident_doc = json.loads((OUT / "identical_tokens_unseen.json").read_text())
    else:
        print("\n[3-4/6] Running low-memory (< 3 GiB RAM) native observe-stream Unseen Half-1 tube closure (Pass 3 & Pass 5) + 9,999-perm identical-tokens eval (0a == 0.0)...", flush=True)
        members_c60, index_c60 = load_cohort(decl_doc)
        fit_members, _ = split_halves(members_c60)
        order = list(matrices(index_c60["layers"]))
        fit_counts = [int(m["steps"]) for m in fit_members]
        steps_fit = sum(fit_counts)
        q_fit = sum(int(m["question"]) for m in fit_members)
        full_offsets = []
        cur_off = 0
        for c_len in fit_counts:
            full_offsets.append((cur_off, cur_off + c_len))
            cur_off += c_len
        t_h0 = np.empty((steps_fit, len(order), 1536), dtype=np.float32)
        g_h0 = np.empty((steps_fit, len(order)), dtype=np.float32)
        for pos_i, layer_i, kind_i in order:
            t_h0[:, pos_i, :] = exp._read_turn_prefix(
                ORIG_H0 / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit
            )
            g_mm = np.memmap(ORIG_H0 / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_fit + q_fit,))
            g_h0[:, pos_i] = np.asarray(g_mm[:steps_fit], dtype=np.float32)
            del g_mm
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            spec_full = _build_fold_isolated_spec(list(range(len(fit_members))), fit_members, order, t_h0, g_h0, full_offsets, torch.device("cuda:0"))
        del t_h0, g_h0
        gc.collect()
        torch.cuda.empty_cache()

        unseen_tube_eval, ident_doc = run_native_unseen_half1_tube_and_identical_tokens(
            sha_pass3_expected,
            sha_pass5_expected,
            spec_full,
        )
        del spec_full
        gc.collect()
        torch.cuda.empty_cache()
        save(ckpt_tube, unseen_tube_eval)
        print("  Native identical-tokens unseen word_conditioned_test:", json.dumps(ident_doc.get("word_conditioned_test"), indent=2), flush=True)

    print("\n[5/6] Running greedy native generation on 60 Clean-60-v2 prompts (Stock vs best.gguf Pass 3, GPU 0)...", flush=True)
    cohort = json.loads(COHORT.read_text())
    assert len(cohort) == 60
    assert all("reserved" not in c["id"].lower() for c in cohort)
    cases_60 = [dict(id=c["id"], prompt=c["prompt"], max_tokens=1024) for c in cohort]

    st60_dir, t_st60 = run_observe(ORIGINAL_MODEL, cases_60, "clean60-stock", "plain")
    ed60_dir, t_ed60 = run_observe(BEST_MODEL, cases_60, "clean60-lwv4-pass3", "plain")
    print(f"  Clean-60-v2 greedy done: Stock={t_st60}s, best.gguf={t_ed60}s", flush=True)

    c60_rows = []
    c60_dump = []
    for c in cohort:
        qid = c["id"]
        st_j = json.loads((st60_dir / qid / "result.json").read_text())
        ed_j = json.loads((ed60_dir / qid / "result.json").read_text())
        st_txt, ed_txt = st_j["content"], ed_j["content"]
        st_toks = [int(s["selected"]) for s in st_j["steps"]]
        ed_toks = [int(s["selected"]) for s in ed_j["steps"]]
        st_g = grade_physics(st_txt, c["expected"])
        ed_g = grade_physics(ed_txt, c["expected"])
        c60_rows.append(dict(
            id=qid,
            half=int(c["half"]),
            cohort_correct=bool(c["correct"]),
            stock_steps=len(st_toks),
            edited_steps=len(ed_toks),
            exact_token_identical=(st_toks == ed_toks),
            stock_cutoff=bool(st_j.get("stopped_limit", False)),
            edited_cutoff=bool(ed_j.get("stopped_limit", False)),
            stock_doubled=prose_doubled_words(st_txt),
            edited_doubled=prose_doubled_words(ed_txt),
            stock_grade=st_g,
            edited_grade=ed_g,
        ))
        c60_dump.append(dict(
            id=qid,
            half=int(c["half"]),
            cohort_correct=bool(c["correct"]),
            expected=c["expected"],
            stock_text=st_txt,
            edited_text=ed_txt,
            stock_grade=st_g,
            edited_grade=ed_g,
        ))
    cleanup_temp("clean60-stock")
    cleanup_temp("clean60-lwv4-pass3")

    def summarize_split(sub: list[dict]) -> dict:
        st_ok = sum(1 for r in sub if r["stock_grade"]["complete_ok"])
        ed_ok = sum(1 for r in sub if r["edited_grade"]["complete_ok"])
        st_w_repaired = sum(1 for r in sub if (not r["stock_grade"]["complete_ok"]) and r["edited_grade"]["complete_ok"])
        st_w_total = sum(1 for r in sub if not r["stock_grade"]["complete_ok"])
        st_c_kept = sum(1 for r in sub if r["stock_grade"]["complete_ok"] and r["edited_grade"]["complete_ok"])
        st_c_total = sum(1 for r in sub if r["stock_grade"]["complete_ok"])
        return dict(
            n=len(sub),
            stock_greedy_complete=st_ok,
            edited_greedy_complete=ed_ok,
            edited_avail_ok=sum(1 for r in sub if r["edited_grade"]["avail_ok"]),
            edited_req_ok=sum(1 for r in sub if r["edited_grade"]["req_ok"]),
            edited_verdict_ok=sum(1 for r in sub if r["edited_grade"]["verdict_ok"]),
            stock_wrong_total=st_w_total,
            stock_wrong_repaired=st_w_repaired,
            stock_right_total=st_c_total,
            stock_right_kept=st_c_kept,
            edited_cutoffs=sum(1 for r in sub if r["edited_cutoff"]),
            edited_doubled_words=sum(r["edited_doubled"] for r in sub),
            exact_token_identical=sum(1 for r in sub if r["exact_token_identical"]),
        )

    c60_summary = dict(
        timings_seconds=dict(stock_plain_60=t_st60, edited_plain_60=t_ed60),
        half0_all_30=summarize_split([r for r in c60_rows if r["half"] == 0]),
        half0_cohort_W15=summarize_split([r for r in c60_rows if r["half"] == 0 and not r["cohort_correct"]]),
        half0_cohort_C15=summarize_split([r for r in c60_rows if r["half"] == 0 and r["cohort_correct"]]),
        half1_unseen_all_30=summarize_split([r for r in c60_rows if r["half"] == 1]),
        half1_unseen_cohort_W15=summarize_split([r for r in c60_rows if r["half"] == 1 and not r["cohort_correct"]]),
        half1_unseen_cohort_C15=summarize_split([r for r in c60_rows if r["half"] == 1 and r["cohort_correct"]]),
    )
    print("  Clean-60-v2 greedy summary:", json.dumps(c60_summary, indent=2), flush=True)

    print("\n[6/6] Running 30 ordinary/general prompts + 70-matrix identical-token spillover (0a == 0.0) on best.gguf (Pass 3)...", flush=True)
    ord_cases = load_30_ordinary_prompts()
    ord_payload = [dict(id=c["id"], prompt=c["prompt"], max_tokens=c["max_tokens"]) for c in ord_cases]
    st_ord_dir, t_st_ord = run_observe(ORIGINAL_MODEL, ord_payload, "ord-stock", "plain")
    ed_ord_dir, t_ed_ord = run_observe(BEST_MODEL, ord_payload, "ord-lwv4-pass3", "plain")

    ord_rows = []
    ord_dump = []
    ident_cases = []
    for c in ord_cases:
        qid = c["id"]
        st_r = json.loads((st_ord_dir / qid / "result.json").read_text())
        ed_r = json.loads((ed_ord_dir / qid / "result.json").read_text())
        st_toks = [int(s["selected"]) for s in st_r["steps"]]
        ed_toks = [int(s["selected"]) for s in ed_r["steps"]]
        ident_cases.append(dict(id=qid, prompt=c["prompt"], teacher_tokens=st_toks, max_tokens=len(st_toks)))
        st_chk = check_verifiable_answer(c, st_r["content"])
        ed_chk = check_verifiable_answer(c, ed_r["content"])
        ord_rows.append(dict(
            id=qid,
            group=c["group"],
            stock_steps=len(st_toks),
            edited_steps=len(ed_toks),
            exact_token_identical=(st_toks == ed_toks),
            stock_cutoff=bool(st_r.get("stopped_limit", False)),
            edited_cutoff=bool(ed_r.get("stopped_limit", False)),
            stock_doubled=prose_doubled_words(st_r["content"]),
            edited_doubled=prose_doubled_words(ed_r["content"]),
            stock_check=st_chk,
            edited_check=ed_chk,
        ))
        ord_dump.append(dict(
            id=qid,
            group=c["group"],
            prompt=c["prompt"],
            stock_text=st_r["content"],
            edited_text=ed_r["content"],
            stock_check=st_chk,
            edited_check=ed_chk,
        ))
    cleanup_temp("ord-stock")
    cleanup_temp("ord-lwv4-pass3")

    max_0a_turn_diff = 0.0
    max_0a_gain_diff = 0.0
    group_names = ("all_30", "prose_12", "general_6", "arithmetic_6", "language_6")
    sq_diff_resp = {g: np.zeros(70, dtype=np.float64) for g in group_names}
    sq_orig_resp = {g: np.zeros(70, dtype=np.float64) for g in group_names}
    sq_diff_prompt = np.zeros(70, dtype=np.float64)
    sq_orig_prompt = np.zeros(70, dtype=np.float64)
    n_resp_toks = {g: 0 for g in group_names}
    n_prompt_toks = 0
    t_cap_st = 0.0
    t_cap_ed = 0.0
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
        st_cap, dt_s = run_observe(ORIGINAL_MODEL, batch, f"ident-st-{start}", "capture_residual")
        ed_cap, dt_e = run_observe(BEST_MODEL, batch, f"ident-ed-{start}", "capture_residual")
        t_cap_st += dt_s
        t_cap_ed += dt_e
        for ic in batch:
            qid = ic["id"]
            cap_res = json.loads((st_cap / qid / "result.json").read_text())
            n_pos = int(cap_res["steps"][-1]["input_position"]) + 1
            p_len = int(cap_res["prompt_tokens"])
            t_st, g_st = extract_70_turns(st_cap / qid, n_pos)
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
        cleanup_temp(f"ident-st-{start}")
        cleanup_temp(f"ident-ed-{start}")

    assert max_0a_turn_diff == 0.0 and max_0a_gain_diff == 0.0, f"0a control failed: {max_0a_turn_diff}, {max_0a_gain_diff}"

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
        timings_seconds=dict(
            stock_plain_30=t_st_ord,
            edited_plain_30=t_ed_ord,
            stock_ident_cap=round(t_cap_st, 2),
            edited_ident_cap=round(t_cap_ed, 2),
        ),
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

    # Check prospective predictions C1, C3, P1, P2, P3 from Track I-B declaration.json
    tube_p3 = unseen_tube_eval["track1b_v4_best_pass3"]
    tube_p5 = unseen_tube_eval["track1b_v4_final_pass5"]
    cd_p3 = cross_domain_90["best_pass3"]
    cd_p5 = cross_domain_90["final_pass5"]
    p2_audit_p3 = cd_p3["physics_p2_dollar_safe_audit"]
    p2_audit_p5 = cd_p5["physics_p2_dollar_safe_audit"]
    p2_raw_p3 = cd_p3["physics_p2_1792"]
    p2_raw_p5 = cd_p5["physics_p2_1792"]
    c30_audit_p3 = cd_p3["round3b_strict_partner_and_family_audit"]["cond30_strict_audit"]
    c30_audit_p5 = cd_p5["round3b_strict_partner_and_family_audit"]["cond30_strict_audit"]
    dna_p3 = cd_p3["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
    dna_p5 = cd_p5["dna_and_arith"]["by_domain"]["antiparallel_dna_indel_frame"]["exact"]
    wct_h1 = ((ident_doc.get("word_conditioned_test") or {}).get("half1")) or {}
    perm_p = float(wct_h1.get("p_greater", 1.0))
    perm_obs = float(wct_h1.get("observed", 0.0))

    prospective_check = {
        "C1_0a_exact_zero": bool(
            tube_p3["control_c1_0a_max_abs_turn_diff"] == 0.0
            and tube_p5["control_c1_0a_max_abs_turn_diff"] == 0.0
            and ident_doc["control_0a"]["max_abs_turn_diff"] == 0.0
            and max_0a_turn_diff == 0.0
        ),
        "C3_all_532_non_core69_tensors_byte_exact": bool(
            gguf_pass3["non_editable_exact"] == 532
            and gguf_pass5["non_editable_exact"] == 532
            and gguf_pass3["bf16_nan_inf_total"] == 0
            and gguf_pass5["bf16_nan_inf_total"] == 0
        ),
        "P1_late_pass_clean_drift_and_dz_restoring": {
            "pass3_half0_right_rms": res_doc["steps"][2]["right_rms"],
            "pass5_half0_right_rms": res_doc["steps"][4]["right_rms"],
            "pass3_half0_bg_rms": res_doc["steps"][2]["bg_rms"],
            "pass5_half0_bg_rms": res_doc["steps"][4]["bg_rms"],
            "pass3_unseen_half1_right_rms": tube_p3["unseen_half1_right_step_rms_over_turn"],
            "pass5_unseen_half1_right_rms": tube_p5["unseen_half1_right_step_rms_over_turn"],
            "pass3_dz_restoring_blocks": res_doc["steps"][2]["dz_restoring_blocks"],
            "half0_right_rms_lt_0_065": bool(res_doc["steps"][2]["right_rms"] < 0.065),
            "unseen_right_rms_lt_0_060": bool(tube_p3["unseen_half1_right_step_rms_over_turn"] < 0.060),
            "bg_rms_lt_0_050": bool(res_doc["steps"][2]["bg_rms"] < 0.050 and res_doc["steps"][4]["bg_rms"] < 0.050),
            "dz_restoring_active": bool(res_doc["steps"][2]["dz_restoring_blocks"] > 0),
        },
        "P2_unseen_half1_tube_excess_gt_30pct_and_selectivity_gt_2_0x": {
            "pass3_tube_excess_closed_pct": tube_p3["unseen_half1_median_tube_excess_closed_pct"],
            "pass5_tube_excess_closed_pct": tube_p5["unseen_half1_median_tube_excess_closed_pct"],
            "pass3_hull_sq_err_closed_pct": tube_p3["unseen_half1_median_hull_sq_err_closed_pct"],
            "pass5_hull_sq_err_closed_pct": tube_p5["unseen_half1_median_hull_sq_err_closed_pct"],
            "pass3_donor_mean_sq_err_closed_pct": tube_p3["unseen_half1_median_donor_mean_sq_err_closed_pct"],
            "pass5_donor_mean_sq_err_closed_pct": tube_p5["unseen_half1_median_donor_mean_sq_err_closed_pct"],
            "pass3_selectivity_active_over_intact_x": tube_p3["unseen_half1_selectivity_active_over_intact_x"],
            "pass3_selectivity_active_over_right_x": tube_p3["unseen_half1_selectivity_active_over_right_x"],
            "pass5_selectivity_active_over_right_x": tube_p5["unseen_half1_selectivity_active_over_right_x"],
            "word_conditioned_observed": perm_obs,
            "word_conditioned_perm_p": perm_p,
            "tube_gt_30pct_pass": bool(tube_p3["unseen_half1_median_tube_excess_closed_pct"] > 30.0),
            "selectivity_gt_2_0x_pass": bool(tube_p3["unseen_half1_selectivity_active_over_right_x"] > 2.0),
            "perm_p_le_0_001_pass": bool(perm_p <= 0.001),
        },
        "P3_cross_domain_climb_add_curbed_and_dna_retained": {
            "pass3_faraday_p2_dollar_safe_of_16": p2_audit_p3["dollar_safe_exact_of_16"],
            "pass5_faraday_p2_dollar_safe_of_16": p2_audit_p5["dollar_safe_exact_of_16"],
            "pass3_climb_add_count": p2_raw_p3.get("climb_add"),
            "pass5_climb_add_count": p2_raw_p5.get("climb_add"),
            "pass3_sub_err_count": p2_raw_p3.get("sub_err"),
            "pass5_sub_err_count": p2_raw_p5.get("sub_err"),
            "pass3_req_err_count": p2_raw_p3.get("req_err"),
            "pass5_req_err_count": p2_raw_p5.get("req_err"),
            "pass3_dna_indel_of_10": dna_p3,
            "pass5_dna_indel_of_10": dna_p5,
            "pass3_cond30_full_exact_of_30": c30_audit_p3["full_exact_answers_of_30"],
            "pass5_cond30_full_exact_of_30": c30_audit_p5["full_exact_answers_of_30"],
            "ordinary_verifiable_of_18": ord_summary["edited_verifiable_ok"],
            "climb_add_le_1_pass3": bool(int(p2_raw_p3.get("climb_add", 99)) <= 1),
            "climb_add_le_1_pass5": bool(int(p2_raw_p5.get("climb_add", 99)) <= 1),
            "p2_ge_11_pass3": bool(p2_audit_p3["dollar_safe_exact_of_16"] >= 11),
            "dna_ge_6_pass3": bool(dna_p3 >= 6),
            "cond30_ge_29_pass3": bool(c30_audit_p3["full_exact_answers_of_30"] >= 29),
            "ordinary_18_pass": bool(ord_summary["edited_verifiable_ok"] == 18),
        },
    }

    out_doc = dict(
        completed_at_ct=now_ct(),
        total_eval_seconds=round(time.monotonic() - t_all, 2),
        run_name="layerwise-harmony-clean60-v4-69core-stock-deadzone",
        best_model=str(BEST_MODEL.relative_to(ROOT)),
        final_model=str(FINAL_MODEL.relative_to(ROOT)),
        prospective_predictions_audit=prospective_check,
        gguf_audit_best_pass3=gguf_pass3,
        gguf_audit_final_pass5=gguf_pass5,
        pass3_vs_pass5_delta_alignment=pass3_vs_pass5_alignment,
        per_pass_build_ridge_audit=build_log_summary,
        unseen_clean60_half1_manifold_tube=unseen_tube_eval,
        identical_tokens_word_conditioned_test=ident_doc.get("word_conditioned_test"),
        identical_tokens_localized_step_summary=ident_doc.get("localized_step_summary_matrices_1_69"),
        identical_tokens_control_0a=ident_doc.get("control_0a"),
        cross_domain_90_prompts=cross_domain_90,
        clean60_greedy_diagnostic_best_pass3=c60_summary,
        clean60_per_case_best_pass3=c60_rows,
        ordinary_30_live_summary_best_pass3=ord_summary,
        ordinary_30_computational_spillover_best_pass3=ord_spillover,
        ordinary_30_per_case_best_pass3=ord_rows,
    )
    save(OUT / "summary.json", out_doc)
    save(OUT / "clean60_responses.json", c60_dump)
    save(OUT / "ordinary_responses.json", ord_dump)
    for ck in (ckpt_1, ckpt_cd, ckpt_tube):
        ck.unlink(missing_ok=True)
    print(f"\nDONE in {out_doc['total_eval_seconds']}s! Saved summary.json, identical_tokens_unseen.json, clean60_responses.json, ordinary_responses.json", flush=True)


if __name__ == "__main__":
    main()
