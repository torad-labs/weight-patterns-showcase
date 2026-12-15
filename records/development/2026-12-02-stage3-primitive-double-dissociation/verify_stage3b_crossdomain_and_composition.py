#!/usr/bin/env python3
"""Stage 3B Verification: Full 16-Problem Faraday P2 Cross-Domain Transfer & Gentle 2-Primitive Composition.

1. Verifies live `stock`, `plus_op_prefork` (`+0.02`), and `minus_op_prefork` (`-0.02`) — derived 100% from
   ZERO-NUMBER symbolic queue ordering (`runners, volumes, vessels`) — across ALL 16 unseen Faraday P2 Physics
   problems (`Tier A [8] + Tier B [4] + Tier C [4]`, `base` + `plus_d` + `plus_Q` = 48 arms on `plus_op_prefork`!).
2. Tests whether `joint_plus`'s free-generation interference came from `alpha_time_q = 0.06` oversaturating `Q_time_q`
   to `+0.823` + uncalibrated `Set 2`, by testing the gentle 2-set composition
   `plus_op_prefork (+0.02) + gentle_time_q (+0.025)` on Unseen Half 1 (`n=24`).
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, io_influence_experiment as exp

OUT_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
Stage1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(Stage1B_DIR))
from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import copy_stock_to_memfd, run_panel_on_model, summarize_2x2, write_tensors_to_memfd
from step3b_eval_unseen_half1 import paired_flips_vs_stock
from run_stage1b2_ple_mask_p2 import evaluate_p2_free_arms


def main() -> None:
    p2_proto = json.loads((P2_DIR / "protocol.json").read_text())
    p2_panel = p2_proto["panel"]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))

    z_main = np.load(OUT_DIR / "step3b_half0_directions.npz")
    z_pf = np.load(OUT_DIR / "step3b_half0_prefork_op.npz")
    dir_time_q = {k[len("time__"):]: z_main[k].astype(np.float32) for k in z_main.files if k.startswith("time__")}
    dir_op_pf = {k[len("op__"):]: z_pf[k].astype(np.float32) for k in z_pf.files if k.startswith("op__")}

    all_names = sorted(set(dir_time_q) | set(dir_op_pf))
    base_f32 = {}
    for nm in all_names:
        spec = tensors_meta[nm]
        shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1)
        mm = np.memmap(ORIGINAL_MODEL, dtype="<u2", mode="r", offset=int(spec["offset_bytes"]), shape=shape)
        base_f32[nm] = (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()

    saved_s48 = json.loads((OUT_DIR / "step3b_stock_48.json").read_text())
    stock_h1_recs = [r for r in saved_s48["records"] if r["half"] == 1]
    half1_cases = [c for c in build_bystander_48_panel() if c["half"] == 1]

    app = baseline.controller(baseline.MEASURED)
    recorder_bin = Path(app.held.generation_engine.RECORDER)
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    work_root = Path("/tmp/stage3b-verify")
    work_root.mkdir(parents=True, exist_ok=True)
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")

    out_verify: dict[str, Any] = {}

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        # 1. Verify `plus_op_prefork` (+0.02) and `minus_op_prefork` (-0.02) across ALL 16 Faraday P2 problems (48 arms)!
        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()
        try:
            for lbl, sgn in (("plus_op_prefork", +0.02), ("minus_op_prefork", -0.02)):
                d_map = {k: (sgn * v) for k, v in dir_op_pf.items()}
                write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                p2_res = evaluate_p2_free_arms(
                    cid=lbl,
                    model_arg=mem_arg,
                    panel=p2_panel,
                    recorder_bin=recorder_bin,
                    engine_env=env,
                    pass_fds=(mem_fd,),
                    work_root=work_root,
                )
                out_verify[f"faraday_p2_full48_{lbl}"] = p2_res
                print(
                    f"[Faraday P2 Full 16 probs / 48 arms] {lbl:16s} -> "
                    f"base={p2_res['base_exact']}/16 (A={p2_res['by_tier']['A']['base_exact']}/8, "
                    f"B={p2_res['by_tier']['B']['base_exact']}/4, C={p2_res['by_tier']['C']['base_exact']}/4) | "
                    f"arms={p2_res['arms_exact_of_48']}/48 | sub_err={p2_res['base_sub_err']}/16 | climb_add={p2_res['base_climb_add_err']}/16 | "
                    f"slope_d={p2_res['mean_slope_d']}, slope_Q={p2_res['mean_slope_Q']}",
                    flush=True,
                )

            # 2. Gentle 2-primitive composition on Unseen Half 1 (`plus_op_prefork (+0.02) + gentle_time_q (+0.025)`)
            d_gentle = {
                **{k: (+0.02 * v) for k, v in dir_op_pf.items()},
                **{k: (+0.025 * v) for k, v in dir_time_q.items()},
            }
            w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_gentle, touched)
            recs_g = run_panel_on_model(half1_cases, mem_arg, (mem_fd,), env, "h1-gentle-joint", max_tokens=1536)
            sm_g = summarize_2x2(recs_g)
            fl_g = paired_flips_vs_stock(stock_h1_recs, recs_g)
            out_verify["gentle_joint_op002_timeq0025"] = {"write": w_info, "half1": sm_g, "paired_vs_stock": fl_g}
            print(
                f"[Unseen H1] gentle_joint_2p  | Exact={sm_g['task_exact']:2d}/24 | "
                f"M_op={sm_g['M_op_ok']:2d}/24 (net={fl_g['op_flips']['net']:+d}, bug={sm_g['op_unshifted_bug']:2d}) | "
                f"M_time={sm_g['M_time_live']:2d}/{sm_g['M_time_denom']:2d} (net={fl_g['time_flips']['net']:+d}, stale={sm_g['time_stale_op2']:2d}) | "
                f"2x2={sm_g['cells_2x2']}",
                flush=True,
            )
        finally:
            os.close(mem_fd)

    import shutil
    shutil.rmtree(work_root, ignore_errors=True)
    out_path = OUT_DIR / "stage3b_crossdomain_and_gentle_joint.json"
    out_path.write_text(json.dumps(out_verify, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
