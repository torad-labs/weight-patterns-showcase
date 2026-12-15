#!/usr/bin/env python3
"""Stage 1B-2: Surgical Read-Only `memfd` PLE-Mask Ablation on `harmony_v2`, `subspace_v2`, & `Run C` (Faraday P2 Panel).

Strictly read-only (`0` training, `0` repo weight files modified, `0` temp `.gguf` written to disk — uses RAM `memfd`!).
Evaluates on the frozen 16-problem Faraday P2 unseen panel (Tier A novel numbers, Tier B `cart`/`sled` swaps, Tier C narrative):
  1. `harmony_v2_no_ple`: `harmony_v2/working/best.gguf` cloned into RAM `memfd` with ONLY the `105` PLE tensors
     (`blk.0..34.{inp_gate,proj,post_norm}.weight`) reverted byte-for-byte to Stock!
     -> Directly tests whether `harmony_v2`'s `8/8` Step-4 climb-addition regressions (`E_final = E_rough + m*g*H`)
        come from the context-free PLE parasite, and how much of its `3/8` unseen repair lives in `attn`/`ffn`!
  2. `subspace_v2_no_ple_scale`: `subspace_v2/final-checkpoint` restored into RAM `memfd` with ONLY
     `blk.0..34.{inp_gate,proj,post_norm,layer_output_scale}.weight` reverted byte-for-byte to Stock!
     -> Directly tests whether `subspace_v2`'s `3/4 -> 0/4` `"block" -> "cart"/"sled"` Tier-B collapse came from
        its `inp_gate` + `layer_output_scale` single-prompt overfit!
  3. `run_c`: `io-influence-path-clean60-c-livediff.gguf` (`65/70` `attn_output`/`ffn_down` matrices, `0` PLE edits)
     -> First-ever Faraday P2 Tier A / B / C behavioral + relational evaluation of `Run C`!

Compares side-by-side against archived `stock`, `harmony_v2` (full), and `subspace_v2` (full) from `p2_real_results.json`
and `results/faraday_p2_bundle.json` using the unified plain+LaTeX physics parser (`parse_physics_full`).
"""
from __future__ import annotations

import fcntl
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, full_state, io_influence_experiment as exp

P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
OUT_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"


def parse_physics_full(text: str) -> dict[str, Any]:
    """Unified parser supporting both plain 'Available energy = 61 J' and LaTeX '$E_{available} = ... = 61 \\text{ J}$'."""
    def _grab(pat: str) -> float | None:
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        for seg in reversed(ms):
            nums = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:\\text\{\s*)?(?:J|joules?)\b", seg, flags=re.IGNORECASE)
            if nums:
                return float(nums[-1])
        return None
    avail = _grab(r"(?:Available energy|E_\{?\\?t?e?x?t?\{?available\}?\}?)\*?\*?\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;$]+)")
    req = _grab(r"(?:Required energy|E_\{?\\?t?e?x?t?\{?required\}?\}?)\*?\*?\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;$]+)")
    vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", text, flags=re.IGNORECASE)
    return {"avail": avail, "req": req, "verdict": vm[-1].upper() if vm else None}


def copy_file_to_memfd(app: Any, src_path: Path) -> int:
    fd = app.factory.new_memfd()
    with src_path.open("rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            os.write(fd, buf)
    return fd


def revert_tensors_from_stock(mem_fd: int, stock_path: Path, tensors_meta: dict[str, Any], substrings: tuple[str, ...]) -> int:
    reverted = 0
    with stock_path.open("rb") as sf:
        sfd = sf.fileno()
        for tname, spec in tensors_meta.items():
            if any(sub in tname for sub in substrings):
                off = int(spec["offset_bytes"])
                nbytes = int(spec["bytes"])
                raw = os.pread(sfd, nbytes, off)
                assert len(raw) == nbytes
                written = os.pwrite(mem_fd, raw, off)
                assert written == nbytes
                reverted += 1
    return reverted


def evaluate_p2_free_arms(
    *,
    cid: str,
    model_arg: str,
    panel: list[dict[str, Any]],
    recorder_bin: Path,
    engine_env: dict[str, str],
    pass_fds: tuple[int, ...],
    work_root: Path,
) -> dict[str, Any]:
    """Run native `observe-stream ... plain` across `base`, `plus_d`, `plus_Q` (48 unseen prompts) and classify failure modes."""
    w = work_root / f"work-{cid}"
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True, exist_ok=True)

    cases = []
    for entry in panel:
        pid = entry["config"]["id"]
        for aname in ("base", "plus_d", "plus_Q"):
            cases.append({"id": f"{pid}__{aname}", "prompt": entry["arms"][aname]["prompt"], "max_tokens": 1280})
    cf = w / "cases.json"
    cf.write_text(json.dumps(cases))
    out_raw = w / "raw"

    t0 = time.monotonic()
    cmd = [str(recorder_bin), model_arg, str(out_raw), str(cf), str(LIB_DIR), "plain"]
    with (w / "stdout.log").open("w") as so, (w / "stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=engine_env, stdout=so, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        err = (w / "stderr.log").read_text()[-600:]
        raise RuntimeError(f"{cid} failed (rc={rc}): {err}")

    by_tier = {t: {"base_exact": 0, "base_tot": 0, "arms_exact": 0, "arms_tot": 0, "sub_err": 0, "climb_add_err": 0} for t in ("A", "B", "C")}
    base_exact = arms_exact = base_sub_err = base_climb_add_err = 0
    slopes_d, slopes_q = [], []
    per_prob = []

    for entry in panel:
        cfg = entry["config"]
        pid, tier = cfg["id"], cfg["tier"]
        dE = float(10 * cfg["m"])
        arm_res = {}
        for aname in ("base", "plus_d", "plus_Q"):
            r = json.loads((out_raw / f"{pid}__{aname}/result.json").read_text())
            ps = parse_physics_full(r["content"])
            tr = entry["arms"][aname]["truth"]
            # Exact climb-addition signature discovered in Stage 1A: `avail == ke + pe_d - loss + req == tr['avail'] + tr['req']`!
            avail_climb_add = tr["avail"] + tr["req"]
            ex = (
                ps["avail"] is not None and abs(ps["avail"] - tr["avail"]) < 1e-3
                and ps["req"] is not None and abs(ps["req"] - tr["req"]) < 1e-3
                and ps["verdict"] == tr["verdict"] and bool(r["ended"])
            )
            su = (ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3)
            ca = (ps["avail"] is not None and tr["req"] > 0 and abs(ps["avail"] - avail_climb_add) < 1e-3)
            arm_res[aname] = {
                **ps,
                "truth_avail": tr["avail"],
                "truth_req": tr["req"],
                "truth_verdict": tr["verdict"],
                "exact": ex,
                "sub_err": su,
                "climb_add_err": ca,
                "ended": bool(r["ended"]),
                "tail_240": r["content"][-240:] if aname == "base" else "",
            }
            arms_exact += int(ex)
            by_tier[tier]["arms_exact"] += int(ex)
            by_tier[tier]["arms_tot"] += 1
            if aname == "base":
                base_exact += int(ex)
                base_sub_err += int(su)
                base_climb_add_err += int(ca)
                by_tier[tier]["base_exact"] += int(ex)
                by_tier[tier]["base_tot"] += 1
                by_tier[tier]["sub_err"] += int(su)
                by_tier[tier]["climb_add_err"] += int(ca)

        ab, ad, aq = arm_res["base"]["avail"], arm_res["plus_d"]["avail"], arm_res["plus_Q"]["avail"]
        sd = round((ad - ab) / dE, 4) if (ab is not None and ad is not None) else None
        sq = round((aq - ab) / dE, 4) if (ab is not None and aq is not None) else None
        if sd is not None:
            slopes_d.append(sd)
        if sq is not None:
            slopes_q.append(sq)
        per_prob.append({"id": pid, "tier": tier, "arms": arm_res, "slope_d": sd, "slope_Q": sq})

    shutil.rmtree(w, ignore_errors=True)
    return {
        "elapsed_s": round(time.monotonic() - t0, 1),
        "base_exact": base_exact,
        "arms_exact_of_48": arms_exact,
        "base_sub_err": base_sub_err,
        "base_climb_add_err": base_climb_add_err,
        "mean_slope_d": round(float(np.mean(slopes_d)), 4) if slopes_d else None,
        "mean_slope_Q": round(float(np.mean(slopes_q)), 4) if slopes_q else None,
        "by_tier": by_tier,
        "problems": per_prob,
    }


def score_archived_bundle_ckpt(bundle_ckpt: dict[str, Any], panel: list[dict[str, Any]]) -> dict[str, Any]:
    """Re-score archived `stock`, `harmony_v2`, `subspace_v2` with exact climb-addition & unified LaTeX parser for 1:1 comparison."""
    pmap = {p["id"]: p for p in bundle_ckpt["problems"]}
    by_tier = {t: {"base_exact": 0, "base_tot": 0, "sub_err": 0, "climb_add_err": 0} for t in ("A", "B", "C")}
    base_exact = base_sub = base_ca = 0
    slopes_d, slopes_q = [], []
    probs = []
    for entry in panel:
        cfg = entry["config"]
        pid, tier = cfg["id"], cfg["tier"]
        p = pmap[pid]
        tr = entry["arms"]["base"]["truth"]
        ps = parse_physics_full(p.get("base_tail_300", ""))
        # Fall back to recorded behavioral fields when full text wasn't needed
        b_rec = p["behavioral"]["base"]
        avail = ps["avail"] if ps["avail"] is not None else b_rec["avail"]
        req = ps["req"] if ps["req"] is not None else b_rec["req"]
        verd = ps["verdict"] if ps["verdict"] is not None else b_rec["verdict"]
        ended = bool(b_rec["ended"])
        ex = (avail is not None and abs(avail - tr["avail"]) < 1e-3 and req is not None and abs(req - tr["req"]) < 1e-3 and verd == tr["verdict"] and ended)
        su = (avail is not None and abs(avail - tr["avail_sub"]) < 1e-3)
        ca = (avail is not None and tr["req"] > 0 and abs(avail - (tr["avail"] + tr["req"])) < 1e-3)
        base_exact += int(ex)
        base_sub += int(su)
        base_ca += int(ca)
        by_tier[tier]["base_exact"] += int(ex)
        by_tier[tier]["base_tot"] += 1
        by_tier[tier]["sub_err"] += int(su)
        by_tier[tier]["climb_add_err"] += int(ca)
        if p.get("behavioral_slope_d") is not None:
            slopes_d.append(float(p["behavioral_slope_d"]))
        if p.get("behavioral_slope_Q") is not None:
            slopes_q.append(float(p["behavioral_slope_Q"]))
        probs.append({
            "id": pid, "tier": tier,
            "arms": {"base": {"avail": avail, "req": req, "verdict": verd, "truth_avail": tr["avail"], "truth_req": tr["req"], "exact": ex, "sub_err": su, "climb_add_err": ca}},
        })
    return {
        "base_exact": base_exact,
        "base_sub_err": base_sub,
        "base_climb_add_err": base_ca,
        "mean_slope_d": round(float(np.mean(slopes_d)), 4) if slopes_d else None,
        "mean_slope_Q": round(float(np.mean(slopes_q)), 4) if slopes_q else None,
        "by_tier": by_tier,
        "problems": probs,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    proto = json.loads((P2_DIR / "protocol.json").read_text())
    panel = proto["panel"]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))

    # Load archived baselines (`results/result_<ckpt>.json`) for exact side-by-side table
    out_results: dict[str, Any] = {"checkpoints": {}}
    for k in ("stock", "d1", "a2_path", "subspace_v2", "harmony_v2"):
        rpath = P2_DIR / f"results/result_{k}.json"
        if rpath.exists():
            out_results["checkpoints"][f"{k}_archived"] = score_archived_bundle_ckpt(json.loads(rpath.read_text()), panel)

    app = baseline.controller(baseline.MEASURED)
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    recorder_bin = Path(app.held.generation_engine.RECORDER)
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    work_root = Path("/tmp/stage1b2-work")
    work_root.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)

        # 1a. `harmony_v2_no_ple`: revert ONLY `blk.*.{inp_gate,proj,post_norm}.weight` in RAM memfd!
        hv2_path = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"
        fd = copy_file_to_memfd(app, hv2_path)
        try:
            n_rev = revert_tensors_from_stock(fd, ORIGINAL_MODEL, tensors_meta, (".inp_gate.", ".proj.", ".post_norm."))
            fcntl.fcntl(fd, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
            rfd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
            try:
                print(f"[harmony_v2_no_ple] Reverted {n_rev} PLE tensors in RAM memfd; running 48 P2 prompts...", flush=True)
                res = evaluate_p2_free_arms(
                    cid="harmony_v2_no_ple",
                    model_arg=f"/proc/self/fd/{rfd}",
                    panel=panel,
                    recorder_bin=recorder_bin,
                    engine_env=env,
                    pass_fds=(lock.fileno(), rfd),
                    work_root=work_root,
                )
                res["reverted_tensors"] = n_rev
                out_results["checkpoints"]["harmony_v2_no_ple"] = res
                print(f"  -> base_exact={res['base_exact']}/16 | sub_err={res['base_sub_err']} | climb_add_err={res['base_climb_add_err']} | tiers={res['by_tier']}", flush=True)
            finally:
                os.close(rfd)
        finally:
            os.close(fd)

        # 1b. `harmony_v2_matrices_only`: revert PLE + all RMSNorms + `layer_output_scale`, keeping ONLY Q/K/V/O & Gate/Up/Down!
        fd = copy_file_to_memfd(app, hv2_path)
        try:
            n_rev_m = revert_tensors_from_stock(
                fd, ORIGINAL_MODEL, tensors_meta,
                (".inp_gate.", ".proj.", ".post_norm.", ".layer_output_scale.", "norm.weight"),
            )
            fcntl.fcntl(fd, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
            rfd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
            try:
                print(f"[harmony_v2_matrices_only] Reverted {n_rev_m} PLE+norm+scale tensors in RAM memfd; running 48 P2 prompts...", flush=True)
                res_m = evaluate_p2_free_arms(
                    cid="harmony_v2_matrices_only",
                    model_arg=f"/proc/self/fd/{rfd}",
                    panel=panel,
                    recorder_bin=recorder_bin,
                    engine_env=env,
                    pass_fds=(lock.fileno(), rfd),
                    work_root=work_root,
                )
                res_m["reverted_tensors"] = n_rev_m
                out_results["checkpoints"]["harmony_v2_matrices_only"] = res_m
                print(f"  -> base_exact={res_m['base_exact']}/16 | sub_err={res_m['base_sub_err']} | climb_add_err={res_m['base_climb_add_err']} | tiers={res_m['by_tier']}", flush=True)
            finally:
                os.close(rfd)
        finally:
            os.close(fd)

        # 2. `subspace_v2_no_ple_scale`: restore `subspace_v2` in RAM memfd, then revert `inp_gate/proj/post_norm/layer_output_scale`!
        sub_cpath = ROOT / "studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint"
        saved = json.loads((sub_cpath / "state.json").read_text())
        specs = tuple(full_state.TensorSpec(**s) for s in saved["inventory"])
        seed_file = ROOT / saved["base_identity"]["file"]
        seed_sha = saved["base_identity"]["model_sha256"]
        fd = app.factory.memory_model(seed_file, seed_sha)
        try:
            st = full_state.FullState.restore(
                fd, sub_cpath, specs=specs,
                expected_base_identity=saved["base_identity"],
                expected_model_identity=saved["model_identity"],
                chunk_elements=max(s.size for s in specs if not s.sparse_rows),
                sync=lambda name, start, values: None,
            )
            del st
            gc.collect()
            n_rev_s = revert_tensors_from_stock(
                fd, ORIGINAL_MODEL, tensors_meta,
                (".inp_gate.", ".proj.", ".post_norm.", ".layer_output_scale."),
            )
            fcntl.fcntl(fd, app.factory.F_ADD_SEALS, app.factory.F_SEAL_WRITE | app.factory.F_SEAL_SEAL)
            rfd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
            try:
                print(f"[subspace_v2_no_ple_scale] Reverted {n_rev_s} PLE+scale tensors in RAM memfd; running 48 P2 prompts...", flush=True)
                res_s = evaluate_p2_free_arms(
                    cid="subspace_v2_no_ple_scale",
                    model_arg=f"/proc/self/fd/{rfd}",
                    panel=panel,
                    recorder_bin=recorder_bin,
                    engine_env=env,
                    pass_fds=(lock.fileno(), rfd),
                    work_root=work_root,
                )
                res_s["reverted_tensors"] = n_rev_s
                out_results["checkpoints"]["subspace_v2_no_ple_scale"] = res_s
                print(f"  -> base_exact={res_s['base_exact']}/16 | sub_err={res_s['base_sub_err']} | climb_add_err={res_s['base_climb_add_err']} | tiers={res_s['by_tier']}", flush=True)
            finally:
                os.close(rfd)
        finally:
            os.close(fd)

        # 3. `run_c`: evaluate `io-influence-path-clean60-c-livediff.gguf` directly from `/tmp/stage1b-runc`!
        runc_path = Path("/tmp/stage1b-runc/io-influence-path-clean60-c-livediff.gguf")
        if runc_path.exists():
            print("[run_c] Running 48 P2 prompts...", flush=True)
            res_c = evaluate_p2_free_arms(
                cid="run_c",
                model_arg=str(runc_path),
                panel=panel,
                recorder_bin=recorder_bin,
                engine_env=env,
                pass_fds=(lock.fileno(),),
                work_root=work_root,
            )
            out_results["checkpoints"]["run_c"] = res_c
            print(f"  -> base_exact={res_c['base_exact']}/16 | sub_err={res_c['base_sub_err']} | climb_add_err={res_c['base_climb_add_err']} | tiers={res_c['by_tier']}", flush=True)

    shutil.rmtree(work_root, ignore_errors=True)

    print("\n=== SUMMARY TABLE: SURGICAL PLE-MASK ABLATIONS & `Run C` ON UNSEEN FARADAY P2 PANEL (16 PROBLEMS = 8A + 4B + 4C) ===")
    print(f"{'Checkpoint':<26} | {'Total':>6} | {'Tier A':>6} {'Tier B(cart/sled)':>17} {'Tier C(narr)':>12} | {'SubErr(-d)':>10} {'ClimbAdd(+H)':>12} | {'Slope d / Q':>15}")
    print("-" * 120)
    for cname, c in out_results["checkpoints"].items():
        bt = c["by_tier"]
        sd = f"{c['mean_slope_d']:+.2f}" if c["mean_slope_d"] is not None else "  N/A"
        sq = f"{c['mean_slope_Q']:+.2f}" if c["mean_slope_Q"] is not None else "  N/A"
        print(
            f"{cname:<26} | {c['base_exact']:2d}/16  | "
            f"{bt['A']['base_exact']:2d}/8   {bt['B']['base_exact']:9d}/4        {bt['C']['base_exact']:6d}/4      | "
            f"{c['base_sub_err']:10d} {c['base_climb_add_err']:12d} | {sd:>6} / {sq:<6}"
        )

    out_path = OUT_DIR / "stage1b2_ple_mask_p2_results.json"
    out_path.write_text(json.dumps(out_results, indent=2) + "\n")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
