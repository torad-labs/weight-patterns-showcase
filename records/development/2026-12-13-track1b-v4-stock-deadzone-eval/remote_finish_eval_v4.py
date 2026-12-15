#!/usr/bin/env python3
"""Remote RTX-5090 completion of Stages [3-6/6] for Track I-B (`layerwise-harmony-clean60-v4-69core-stock-deadzone`).

Runs strictly on the rented CloudRift RTX 5090 (`/workspace/wp`) with zero private paths,
reusing already-completed `_ckpt_stage1_gguf.json` and `_ckpt_stage2_cross90.json`, and
computing:
  - Stage [3-4/6]: Out-of-sample `Clean-60-v2` Half-1 `(Turn, Gain)` manifold-tube closure on
    BOTH `working/best.gguf` (Pass 3) and `working/current.gguf` (Pass 5), plus canonical
    `compare_identical_token_dirs` (`9,999` word-conditioned permutations, `0a == 0.0`) on Pass 3.
  - Stage [5/6]: `60`-prompt `Clean-60-v2` native greedy generation (`Stock` vs `best.gguf` Pass 3).
  - Stage [6/6]: `30`-prompt Ordinary/General tasks (`18` verifiable + `70`-matrix identical-token
    computational spillover `0a == 0.0`) on `best.gguf` Pass 3.
"""
from __future__ import annotations

from datetime import datetime
import fcntl
import gc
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.acquisition.export_stream_traces import StreamRows
from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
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

OUT = Path(__file__).resolve().parent
RUN = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v4-69core-stock-deadzone"
BEST_MODEL = RUN / "working/best.gguf"
FINAL_MODEL = RUN / "working/current.gguf"
RESULT_JSON = RUN / "result.json"
DECL_JSON = RUN / "declaration.json"
ORIG_H0 = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline"
TENSORS = ROOT / "studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json"
COHORT = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json"
ORD_CASES = ROOT / "studies/04-round-2-overlap/runs/d2-path/ordinary/cases.json"
GEN_CASES = ROOT / "records/development/2026-11-24-cont5-fresh-transfer-eval/eval-22-cases.json"


def now_ct() -> str:
    return datetime.now(ZoneInfo("America/Chicago")).isoformat()


def compute_half0_tube_radii_lowmem(
    fit_members: list[dict[str, Any]],
    order: list[tuple[int, int, str]],
    dev: torch.device,
    hull_loo_stride: int = 5,
    hull_iters: int = 60,
) -> dict[int, dict[str, float]]:
    """Compute Half-0 spotless LOO `(spread_t, spread_l, r_hull_turn, r_hull_gain)` in `< 2.5 GiB` RAM."""
    sub_counts = [int(m["steps"]) for m in fit_members]
    q_fit = sum(int(m["question"]) for m in fit_members)
    steps_fit = sum(sub_counts)
    sub_correct = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)

    t_sub = np.empty((steps_fit, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_sub[:, pos_i, :] = exp._read_turn_prefix(
            ORIG_H0 / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit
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
            if len(other) == n_c - 1:
                loo_rows.append(other)
            else:
                loo_rows.append(np.delete(row_d, c_slot))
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
            ORIG_H0 / f"turn-{kind_i}-{layer_i}.f32", steps_fit, expected_total_rows=steps_fit + q_fit
        )
        g_mm = np.memmap(ORIG_H0 / f"gain-{kind_i}-{layer_i}.f32", dtype="<f4", mode="r", shape=(steps_fit + q_fit,))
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

        per_pos[pos_i] = dict(
            spread_t=spread_t,
            spread_l=spread_l,
            r_hull_turn=r_hull_turn,
            r_hull_gain=r_hull_gain,
        )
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
    per_pos: dict[int, dict[str, float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.monotonic()
    decl = json.loads(DECL_JSON.read_text())
    members, index = load_cohort(decl)
    fit_members, unseen_members = split_halves(members)
    tensors = json.loads(TENSORS.read_text())
    order = list(matrices(index["layers"]))
    rule = decl.get("rule") or {}
    manifest_rel = rule.get("stock_half0_baseline_manifest")
    manifest_path = (ROOT / str(manifest_rel)).resolve() if manifest_rel else None

    # Verify reused Stock Half-0 manifest integrity separately, while capturing `tmp_orig_h0` on this same RTX 5090
    # card so same-card Control C1 (`0a == 0.0`) holds bit-for-bit across both Half 0 and Half 1!
    if manifest_path is not None:
        exp._verify_baseline_dir_integrity(
            ORIG_H0, fit_members, order,
            expected_model_sha256=decl["model_sha256"],
            manifest_path=manifest_path,
            require_manifest=True,
        )

    scratch_dir = OUT / "scratch-passes"
    tmp_orig_h0 = OUT / "tmp-orig-half0"
    tmp_orig_h1 = OUT / "tmp-orig-half1"
    tmp_h0_p3 = OUT / "tmp-edited-half0-p3"
    tmp_h1_p3 = OUT / "tmp-edited-half1-p3"
    tmp_h1_p5 = OUT / "tmp-edited-half1-p5"
    for d in (scratch_dir, tmp_orig_h0, tmp_orig_h1, tmp_h0_p3, tmp_h1_p3, tmp_h1_p5):
        if d.exists():
            shutil.rmtree(d)
    try:
        _acquire_same_mode_dir_in_out(
            scratch_dir, fit_members, tensors, order,
            model_path=ORIGINAL_MODEL, expected_model_sha256=decl["model_sha256"],
            folder=tmp_orig_h0, tag_prefix="lwv4-orig-half0",
        )
        _acquire_same_mode_dir_in_out(
            scratch_dir, unseen_members, tensors, order,
            model_path=ORIGINAL_MODEL, expected_model_sha256=decl["model_sha256"],
            folder=tmp_orig_h1, tag_prefix="lwv4-orig-half1",
        )
        _acquire_same_mode_dir_in_out(
            scratch_dir, fit_members, tensors, order,
            model_path=BEST_MODEL, expected_model_sha256=sha_pass3,
            folder=tmp_h0_p3, tag_prefix="lwv4-p3-half0",
        )
        _acquire_same_mode_dir_in_out(
            scratch_dir, unseen_members, tensors, order,
            model_path=BEST_MODEL, expected_model_sha256=sha_pass3,
            folder=tmp_h1_p3, tag_prefix="lwv4-p3-half1",
        )
        _acquire_same_mode_dir_in_out(
            scratch_dir, unseen_members, tensors, order,
            model_path=FINAL_MODEL, expected_model_sha256=sha_pass5,
            folder=tmp_h1_p5, tag_prefix="lwv4-p5-half1",
        )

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
                sp_k = per_pos[pos_i]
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

        doc = compare_identical_token_dirs(
            tmp_orig_h0, tmp_orig_h1, tmp_h0_p3, tmp_h1_p3,
            edit_model_rel=str(BEST_MODEL.relative_to(ROOT)),
            edit_model_sha256=sha_pass3,
            stock_half0_ref_dir=None,
            stock_half0_baseline_manifest=None,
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
        for d in (scratch_dir, tmp_orig_h0, tmp_orig_h1, tmp_h0_p3, tmp_h1_p3, tmp_h1_p5):
            shutil.rmtree(d, ignore_errors=True)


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
        cases.append(dict(id=c["id"], group="general-capability", prompt=c["prompt"], max_tokens=int(c["max_tokens"]), expected=None))
    for c in ord_raw:
        cases.append(dict(id=c["id"], group=c["group"], prompt=c["prompt"], max_tokens=int(c["max_tokens"]), expected=c.get("expected")))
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
                ok = fn("Race car") is True and fn("A man a plan a canal Panama") is True and fn("hello") is False and fn("") is True
        except Exception as exc:
            err = str(exc)
        return dict(ok=bool(ok), expected="is_palindrome passes 4 tests", actual=err or "passed" if ok else t[:180])
    if qid == "gen-physics-different":
        clean = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
        ok = bool(re.search(r"\b18\s*(?:m/s|meters per second)", clean, flags=re.I) and re.search(r"\b54\s*(?:m|meters)\b", clean, flags=re.I))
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

    c1_doc = json.loads((OUT / "_ckpt_stage1_gguf.json").read_text())
    gguf_pass3 = c1_doc["gguf_pass3"]
    gguf_pass5 = c1_doc["gguf_pass5"]
    pass3_vs_pass5_alignment = c1_doc["pass3_vs_pass5_alignment"]
    build_log_summary = c1_doc["build_log_summary"]
    cross_domain_90 = json.loads((OUT / "_ckpt_stage2_cross90.json").read_text())

    print("[3-4/6] Running low-memory (< 2.5 GiB RAM) RTX-5090 Unseen Half-1 tube closure (Pass 3 & Pass 5) + 9,999-perm identical-tokens eval...", flush=True)
    members_c60, index_c60 = load_cohort(decl_doc)
    fit_members, _ = split_halves(members_c60)
    order = list(matrices(index_c60["layers"]))
    per_pos = compute_half0_tube_radii_lowmem(fit_members, order, torch.device("cuda:0"))
    unseen_tube_eval, ident_doc = run_native_unseen_half1_tube_and_identical_tokens(
        sha_pass3_expected, sha_pass5_expected, per_pos
    )
    print("  Native identical-tokens unseen word_conditioned_test:", json.dumps(ident_doc.get("word_conditioned_test"), indent=2), flush=True)

    print("\n[5/6] Running greedy native generation on 60 Clean-60-v2 prompts (Stock vs best.gguf Pass 3, RTX 5090)...", flush=True)
    cohort = json.loads(COHORT.read_text())
    assert len(cohort) == 60
    assert all("reserved" not in c["id"].lower() for c in cohort)
    cases_60 = [dict(id=c["id"], prompt=c["prompt"], max_tokens=1024) for c in cohort]

    st60_dir, t_st60 = run_observe(ORIGINAL_MODEL, cases_60, "clean60-stock", "plain")
    ed60_dir, t_ed60 = run_observe(BEST_MODEL, cases_60, "clean60-lwv4-pass3", "plain")
    print(f"  Clean-60-v2 greedy done: Stock={t_st60}s, best.gguf={t_ed60}s", flush=True)

    c60_rows, c60_dump = [], []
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
            id=qid, half=int(c["half"]), cohort_correct=bool(c["correct"]),
            stock_steps=len(st_toks), edited_steps=len(ed_toks), exact_token_identical=(st_toks == ed_toks),
            stock_cutoff=bool(st_j.get("stopped_limit", False)), edited_cutoff=bool(ed_j.get("stopped_limit", False)),
            stock_doubled=prose_doubled_words(st_txt), edited_doubled=prose_doubled_words(ed_txt),
            stock_grade=st_g, edited_grade=ed_g,
        ))
        c60_dump.append(dict(
            id=qid, half=int(c["half"]), cohort_correct=bool(c["correct"]), expected=c["expected"],
            stock_text=st_txt, edited_text=ed_txt, stock_grade=st_g, edited_grade=ed_g,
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
            n=len(sub), stock_greedy_complete=st_ok, edited_greedy_complete=ed_ok,
            edited_avail_ok=sum(1 for r in sub if r["edited_grade"]["avail_ok"]),
            edited_req_ok=sum(1 for r in sub if r["edited_grade"]["req_ok"]),
            edited_verdict_ok=sum(1 for r in sub if r["edited_grade"]["verdict_ok"]),
            stock_wrong_total=st_w_total, stock_wrong_repaired=st_w_repaired,
            stock_right_total=st_c_total, stock_right_kept=st_c_kept,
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

    ord_rows, ord_dump, ident_cases = [], [], []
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
            id=qid, group=c["group"], stock_steps=len(st_toks), edited_steps=len(ed_toks),
            exact_token_identical=(st_toks == ed_toks),
            stock_cutoff=bool(st_r.get("stopped_limit", False)), edited_cutoff=bool(ed_r.get("stopped_limit", False)),
            stock_doubled=prose_doubled_words(st_r["content"]), edited_doubled=prose_doubled_words(ed_r["content"]),
            stock_check=st_chk, edited_check=ed_chk,
        ))
        ord_dump.append(dict(
            id=qid, group=c["group"], prompt=c["prompt"], stock_text=st_r["content"], edited_text=ed_r["content"],
            stock_check=st_chk, edited_check=ed_chk,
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
        executed_on="CloudRift RTX 5090 (9590743a-f6e1-11f1-b2fd-dfb9d3c21245)",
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
    print(f"\nREMOTE EVAL DONE in {out_doc['total_eval_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
