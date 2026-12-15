#!/usr/bin/env python3
"""Stage 1C Part 3 Runner: 4-Way Regional Split-Neck P2 Evaluation in RAM `memfd` (chunked `pread`/`pwrite`)."""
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
from run_stage1c_split_neck import (
    HV2_GGUF,
    LIB_DIR,
    OUT_DIR,
    P2_DIR,
    STAGE1B_DIR,
    copy_file_to_memfd,
    is_ple,
    parse_layer,
    parse_physics_full,
)

CHUNK = 64 * 1024 * 1024


def revert_regional_and_ple_chunked(mem_fd: int, stock_path: Path, tensors_meta: dict[str, Any], revert_layers: set[int]) -> int:
    reverted = 0
    with stock_path.open("rb") as sf:
        sfd = sf.fileno()
        for tname, spec in tensors_meta.items():
            # Skip huge untouched embedding tables (`token_embd.weight`, `per_layer_token_embd.weight` — 0 edits in harmony_v2!)
            if tname in ("token_embd.weight", "per_layer_token_embd.weight", "output.weight", "rope_freqs.weight"):
                continue
            l = parse_layer(tname)
            if is_ple(tname) or (l is not None and l in revert_layers) or (l is None):
                off = int(spec["offset_bytes"])
                rem = int(spec["bytes"])
                cur = off
                while rem > 0:
                    step = min(CHUNK, rem)
                    raw = os.pread(sfd, step, cur)
                    if len(raw) != step:
                        raise RuntimeError(f"Short pread on {tname}: {len(raw)} != {step}")
                    w = os.pwrite(mem_fd, raw, cur)
                    if w != step:
                        raise RuntimeError(f"Short pwrite on {tname}: {w} != {step}")
                    cur += step
                    rem -= step
                reverted += 1
    return reverted


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proto = json.loads((P2_DIR / "protocol.json").read_text())
    panel = proto["panel"]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    s1b2 = json.loads((STAGE1B_DIR / "stage1b2_ple_mask_p2_results.json").read_text())["checkpoints"]

    app = baseline.controller(baseline.MEASURED)
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    recorder_bin = Path(app.held.generation_engine.RECORDER)
    work_root = Path("/tmp/stage1c-work")
    work_root.mkdir(parents=True, exist_ok=True)

    p2_out: dict[str, Any] = {
        "stock_archived": s1b2["stock_archived"],
        "hv2_no_ple_full": s1b2["harmony_v2_no_ple"],
        "run_c_reference": s1b2["run_c"],
    }

    split_specs = [
        ("hv2_pre_neck_0_12",   set(range(13, 35))),
        ("hv2_thru_neck_0_14",  set(range(15, 35))),
        ("hv2_neck_post_13_34", set(range(0, 13))),
        ("hv2_post_neck_15_34", set(range(0, 15))),
    ]

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        for cid, rev_layers in split_specs:
            fd = copy_file_to_memfd(app, HV2_GGUF)
            try:
                n_rev = revert_regional_and_ple_chunked(fd, ORIGINAL_MODEL, tensors_meta, rev_layers)
                fcntl.fcntl(fd, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
                rfd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
                try:
                    w = work_root / f"work-{cid}"
                    shutil.rmtree(w, ignore_errors=True)
                    w.mkdir(parents=True, exist_ok=True)
                    cases = [
                        {"id": f"{e['config']['id']}__{an}", "prompt": e["arms"][an]["prompt"], "max_tokens": 1280}
                        for e in panel for an in ("base", "plus_d", "plus_Q")
                    ]
                    cf = w / "cases.json"
                    cf.write_text(json.dumps(cases))
                    out_raw = w / "raw"
                    t0 = time.monotonic()
                    cmd = [str(recorder_bin), f"/proc/self/fd/{rfd}", str(out_raw), str(cf), str(LIB_DIR), "plain"]
                    with (w / "stdout.log").open("w") as so, (w / "stderr.log").open("w") as se:
                        rc = subprocess.Popen(cmd, env=env, stdout=so, stderr=se, pass_fds=(lock_fd.fileno(), rfd)).wait()
                    if rc != 0:
                        raise RuntimeError(f"{cid} failed: {(w / 'stderr.log').read_text()[-500:]}")

                    by_tier = {t: {"base_exact": 0, "base_tot": 0, "arms_exact": 0, "arms_tot": 0, "sub_err": 0, "climb_add_err": 0} for t in ("A", "B", "C")}
                    base_exact = arms_exact = base_sub = base_ca = 0
                    slopes_d, slopes_q = [], []
                    probs = []
                    for entry in panel:
                        cfg = entry["config"]
                        pid, tier = cfg["id"], cfg["tier"]
                        dE = float(10 * cfg["m"])
                        arm_res = {}
                        for an in ("base", "plus_d", "plus_Q"):
                            r = json.loads((out_raw / f"{pid}__{an}/result.json").read_text())
                            ps = parse_physics_full(r["content"])
                            tr = entry["arms"][an]["truth"]
                            ex = (ps["avail"] is not None and abs(ps["avail"] - tr["avail"]) < 1e-3
                                  and ps["req"] is not None and abs(ps["req"] - tr["req"]) < 1e-3
                                  and ps["verdict"] == tr["verdict"] and bool(r["ended"]))
                            su = (ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3)
                            ca = (ps["avail"] is not None and tr["req"] > 0 and abs(ps["avail"] - (tr["avail"] + tr["req"])) < 1e-3)
                            arm_res[an] = {
                                **ps, "truth_avail": tr["avail"], "truth_req": tr["req"], "truth_verdict": tr["verdict"],
                                "exact": ex, "sub_err": su, "climb_add_err": ca, "ended": bool(r["ended"]),
                                "tail_240": r["content"][-240:] if an == "base" else "",
                            }
                            arms_exact += int(ex)
                            by_tier[tier]["arms_exact"] += int(ex); by_tier[tier]["arms_tot"] += 1
                            if an == "base":
                                base_exact += int(ex); base_sub += int(su); base_ca += int(ca)
                                by_tier[tier]["base_exact"] += int(ex); by_tier[tier]["base_tot"] += 1
                                by_tier[tier]["sub_err"] += int(su); by_tier[tier]["climb_add_err"] += int(ca)
                        ab, ad, aq = arm_res["base"]["avail"], arm_res["plus_d"]["avail"], arm_res["plus_Q"]["avail"]
                        sd = round((ad - ab) / dE, 4) if (ab is not None and ad is not None) else None
                        sq = round((aq - ab) / dE, 4) if (ab is not None and aq is not None) else None
                        if sd is not None: slopes_d.append(sd)
                        if sq is not None: slopes_q.append(sq)
                        probs.append({"id": pid, "tier": tier, "arms": arm_res, "slope_d": sd, "slope_Q": sq})
                    shutil.rmtree(w, ignore_errors=True)
                    p2_out[cid] = {
                        "elapsed_s": round(time.monotonic() - t0, 1),
                        "reverted_tensors": n_rev,
                        "base_exact": base_exact,
                        "arms_exact_of_48": arms_exact,
                        "base_sub_err": base_sub,
                        "base_climb_add_err": base_ca,
                        "mean_slope_d": round(float(np.mean(slopes_d)), 4) if slopes_d else None,
                        "mean_slope_Q": round(float(np.mean(slopes_q)), 4) if slopes_q else None,
                        "by_tier": by_tier,
                        "problems": probs,
                    }
                    (OUT_DIR / "stage1c_part3_p2.json").write_text(json.dumps(p2_out, indent=2) + "\n")
                    print(
                        f"  [{cid}] ({p2_out[cid]['elapsed_s']}s) base={base_exact}/16 (arms={arms_exact}/48) | "
                        f"A={by_tier['A']['base_exact']}/8 B={by_tier['B']['base_exact']}/4 C={by_tier['C']['base_exact']}/4 | "
                        f"SubErr={base_sub} ClimbAdd={base_ca} | slope_d={p2_out[cid]['mean_slope_d']} slope_Q={p2_out[cid]['mean_slope_Q']}",
                        flush=True,
                    )
                finally:
                    os.close(rfd)
            finally:
                os.close(fd)

    shutil.rmtree(work_root, ignore_errors=True)

    cols = ["stock_archived", "hv2_pre_neck_0_12", "hv2_thru_neck_0_14", "hv2_neck_post_13_34", "hv2_post_neck_15_34", "hv2_no_ple_full"]
    pids = [p["id"] for p in p2_out["stock_archived"]["problems"]]
    print("\n=== STAGE 1C CROSSOVER MATRIX ACROSS THE `L13/L14` SHARED-KV NECK ===")
    print(f"{'Problem':<29} | " + " | ".join(f"{c[:16]:>16}" for c in cols))
    print("-" * 146)
    for i, pid in enumerate(pids):
        cells = []
        for c in cols:
            b = p2_out[c]["problems"][i]["arms"]["base"]
            tag = "EXACT" if b["exact"] else ("SUB(-d)" if b["sub_err"] else ("CLIMB(+H)" if b["climb_add_err"] else f"{b['avail']}/{b['req']}"))
            cells.append(f"{tag:>16}")
        print(f"{pid:<29} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
