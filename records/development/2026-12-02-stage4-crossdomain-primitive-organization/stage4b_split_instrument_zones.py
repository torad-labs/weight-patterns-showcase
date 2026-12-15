#!/usr/bin/env python3
"""Stage 4B: Dissecting Context Encoding (`Zone I`), Shared-Memory Writing (`Zone II`), & Projected Memory Use (`Zone III`).

Uses the EXACT FROZEN `dir_op_prefork` instrument (`alpha = +0.02`, zero refitting, zero physics data!)
split into its three natural architectural regions inside RAM `memfd` (`0` disk `.gguf` writes):

  - `Zone I   ONLY` (`{2f, 5f, 6a, 6f, 7f}`, 5 matrices): Early Stage-I lexical/context encoding.
  - `Zone II  ONLY` (`{13a, 13f}`, 2 matrices): Final sliding KV memory producer neck (`Information` written to shared bank).
  - `Zone III ONLY` (`{19a, 20a, 21a}`, 3 `attn_output` matrices): Pure Stage-II projected memory use!
      * Note: Just like historical `D1` (`blk.16.attn_output`), `Zone III ONLY` leaves ALL Stage-I KV banks (`L0-14`)
        AND ALL Stage-II query matrices (`attn_q`) 100% bit-identical to Stock on shared prefixes — changing ONLY
        how the retrieved `L14` global (`19a`) and `L13` sliding (`20a, 21a`) mixtures are projected!
  - `Zone II + III` (`{13a, 13f, 19a, 20a, 21a}`, 5 matrices): Memory writer + projected reader without early `L2-7`.
  - Plus matched `max_tokens = 1792` evaluation of `stock` and `full_plus_op` (`Zone I+II+III`) on all 16 Faraday P2
    `base` problems (`Tier A [8] + Tier B [4, cart/sled] + Tier C [4, narrative]`), testing whether `p2c-03` (`170 J`)
    and `p2c-04` (`171 J`) were genuinely repaired behind the earlier `1280`-token cap and isolating which Zone caused
    the `Tier B` (`cart`/`sled`) regression!
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, io_influence_experiment as exp

STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
STAGE1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
OUT_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"

sys.path.insert(0, str(STAGE3_DIR))
sys.path.insert(0, str(STAGE1B_DIR))
from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import copy_stock_to_memfd, run_panel_on_model, summarize_2x2, write_tensors_to_memfd
from step3b_eval_unseen_half1 import paired_flips_vs_stock
from run_stage1b2_ple_mask_p2 import parse_physics_full

ALPHA_OP = 0.02

ZONE_1_NAMES = (
    "blk.2.ffn_down.weight",
    "blk.5.ffn_down.weight",
    "blk.6.attn_output.weight",
    "blk.6.ffn_down.weight",
    "blk.7.ffn_down.weight",
)
ZONE_2_NAMES = (
    "blk.13.attn_output.weight",
    "blk.13.ffn_down.weight",
)
ZONE_3_NAMES = (
    "blk.19.attn_output.weight",
    "blk.20.attn_output.weight",
    "blk.21.attn_output.weight",
)


def eval_p2_16_base(
    p2_panel: list[dict[str, Any]],
    model_arg: str,
    pass_fds: tuple[int, ...],
    env: dict[str, str],
    tag: str,
    max_tokens: int = 1792,
) -> dict[str, Any]:
    wdir = Path(f"/tmp/stage4b-p2-{tag}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    cases = [{"id": e["config"]["id"], "prompt": e["arms"]["base"]["prompt"], "max_tokens": max_tokens} for e in p2_panel]
    cf = wdir / "cases.json"
    cf.write_text(json.dumps(cases))
    out_raw = wdir / "raw"

    cmd = [str(RECORDER), model_arg, str(out_raw), str(cf), str(LIB_DIR), "plain"]
    with (wdir / "stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        err = (wdir / "stderr.log").read_text(errors="replace")[-600:]
        raise RuntimeError(f"P2 eval failed on {tag}: rc={rc}: {err}")

    by_tier = {t: {"exact": 0, "tot": 0, "sub_err": 0, "req_err": 0, "climb_add": 0, "cutoff": 0} for t in ("A", "B", "C")}
    tot_ex = tot_sub = tot_req_err = tot_ca = tot_cut = 0
    per_prob = []

    for e in p2_panel:
        pid = e["config"]["id"]
        tier = e["config"]["tier"]
        r = json.loads((out_raw / f"{pid}/result.json").read_text())
        ps = parse_physics_full(r["content"])
        tr = e["arms"]["base"]["truth"]
        ended = bool(r["ended"])
        ex = (
            ps["avail"] is not None and abs(ps["avail"] - tr["avail"]) < 1e-3
            and ps["req"] is not None and abs(ps["req"] - tr["req"]) < 1e-3
            and ps["verdict"] == tr["verdict"] and ended
        )
        su = (ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3)
        rq_err = (ended and (ps["req"] is None or abs(ps["req"] - tr["req"]) >= 1e-3))
        ca = (ps["avail"] is not None and tr["req"] > 0 and abs(ps["avail"] - (tr["avail"] + tr["req"])) < 1e-3)
        cut = not ended

        by_tier[tier]["tot"] += 1
        by_tier[tier]["exact"] += int(ex)
        by_tier[tier]["sub_err"] += int(su)
        by_tier[tier]["req_err"] += int(rq_err)
        by_tier[tier]["climb_add"] += int(ca)
        by_tier[tier]["cutoff"] += int(cut)
        tot_ex += int(ex)
        tot_sub += int(su)
        tot_req_err += int(rq_err)
        tot_ca += int(ca)
        tot_cut += int(cut)

        per_prob.append({
            "id": pid, "tier": tier, "ended": ended, "gen_len": len(r.get("tokens", [])),
            "avail": ps["avail"], "req": ps["req"], "verdict": ps["verdict"],
            "truth_avail": tr["avail"], "truth_req": tr["req"], "truth_verdict": tr["verdict"],
            "exact": ex, "sub_err": su, "req_err": rq_err, "climb_add": ca,
            "tail_220": r["content"][-220:],
        })

    shutil.rmtree(wdir, ignore_errors=True)
    return {
        "exact_of_16": tot_ex, "sub_err": tot_sub, "req_err": tot_req_err, "climb_add": tot_ca, "cutoff": tot_cut,
        "by_tier": by_tier, "problems": per_prob,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))

    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    dir_op_pf = {k[len("op__"):]: z_pf[k].astype(np.float32) for k in z_pf.files if k.startswith("op__")}
    assert set(dir_op_pf) == set(ZONE_1_NAMES + ZONE_2_NAMES + ZONE_3_NAMES)

    base_f32 = {}
    for nm in sorted(dir_op_pf):
        spec = tensors_meta[nm]
        shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1)
        mm = np.memmap(ORIGINAL_MODEL, dtype="<u2", mode="r", offset=int(spec["offset_bytes"]), shape=shape)
        base_f32[nm] = (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()

    saved_s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())
    stock_h1_recs = [r for r in saved_s48["records"] if r["half"] == 1]
    half1_cases = [c for c in build_bystander_48_panel() if c["half"] == 1]

    zone_arms = [
        ("zone1_early_L2_7",      {k: (+ALPHA_OP * dir_op_pf[k]) for k in ZONE_1_NAMES}),
        ("zone2_kv_neck_L13",     {k: (+ALPHA_OP * dir_op_pf[k]) for k in ZONE_2_NAMES}),
        ("zone3_proj_use_L19_21", {k: (+ALPHA_OP * dir_op_pf[k]) for k in ZONE_3_NAMES}),
        ("zone23_no_early_L13_21",{k: (+ALPHA_OP * dir_op_pf[k]) for k in (ZONE_2_NAMES + ZONE_3_NAMES)}),
        ("full_zone123_plus",     {k: (+ALPHA_OP * dir_op_pf[k]) for k in dir_op_pf}),
    ]

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    app = baseline.controller(baseline.MEASURED)
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")

    results: dict[str, Any] = {
        "stock": {
            "symbolic_half1": saved_s48["summary_half1"],
            "physics_p2_1792": None,
        }
    }

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        # Matched `max_tokens = 1792` Stock baseline on 16 Faraday P2 problems
        results["stock"]["physics_p2_1792"] = eval_p2_16_base(p2_panel, str(ORIGINAL_MODEL), (), env, "stock1792", max_tokens=1792)
        sp = results["stock"]["physics_p2_1792"]
        print(
            f"[Stage 4B] stock                   | SymH1 M_op= 9/24, M_time=18/24 | "
            f"Phys P2={sp['exact_of_16']:2d}/16 (A={sp['by_tier']['A']['exact']}/8, B={sp['by_tier']['B']['exact']}/4, C={sp['by_tier']['C']['exact']}/4) "
            f"[sub={sp['sub_err']}, req_err={sp['req_err']}, cut={sp['cutoff']}]",
            flush=True,
        )

        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()
        try:
            for arm_name, d_map in zone_arms:
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                if arm_name == "full_zone123_plus":
                    # Symbolic H1 already evaluated for `full_zone123_plus` in `stage3b_double_dissociation_results.json`; reuse!
                    prev_dd = json.loads((STAGE3_DIR / "stage3b_double_dissociation_results.json").read_text())
                    sm_sym = prev_dd["unseen_half1_behavioral"]["plus_op_prefork"]["half1"]
                    fl_sym = prev_dd["unseen_half1_behavioral"]["plus_op_prefork"]["paired_vs_stock"]
                else:
                    recs_sym = run_panel_on_model(half1_cases, mem_arg, (mem_fd,), env, f"sym-{arm_name}", max_tokens=1536)
                    sm_sym = summarize_2x2(recs_sym)
                    fl_sym = paired_flips_vs_stock(stock_h1_recs, recs_sym)

                p2_res = eval_p2_16_base(p2_panel, mem_arg, (mem_fd,), env, arm_name, max_tokens=1792)
                results[arm_name] = {
                    "write": w_info,
                    "symbolic_half1": sm_sym,
                    "symbolic_paired_vs_stock": fl_sym,
                    "physics_p2_1792": p2_res,
                }
                print(
                    f"[Stage 4B] {arm_name:23s} | SymH1 M_op={sm_sym['M_op_ok']:2d}/24 (net={fl_sym['op_flips']['net']:+d}), "
                    f"M_time={sm_sym['M_time_live']:2d}/{sm_sym['M_time_denom']:2d} | "
                    f"Phys P2={p2_res['exact_of_16']:2d}/16 (A={p2_res['by_tier']['A']['exact']}/8, "
                    f"B={p2_res['by_tier']['B']['exact']}/4, C={p2_res['by_tier']['C']['exact']}/4) "
                    f"[sub={p2_res['sub_err']}, req_err={p2_res['req_err']}, cut={p2_res['cutoff']}]",
                    flush=True,
                )
        finally:
            os.close(mem_fd)

    out_file = OUT_DIR / "stage4b_zone_isolation_results.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_file}", flush=True)


if __name__ == "__main__":
    main()
