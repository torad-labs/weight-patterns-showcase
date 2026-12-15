#!/usr/bin/env python3
"""Faraday P3: Binary Causal Falsification & Mechanism Probe on Idle Local RTX 5080 (GPU 0).

Zero retraining, zero weight edits. Runs three preregistered tests (~6 min total):
  - Part 0: Apples-to-apples re-score of `stock_hint` 48 free arms with LaTeX `$E_{available}$` parser.
  - Part 1 (P3-1 Sufficiency & P3-2 Necessity on Frozen Stock):
      Uses frozen Stock unembedding `v_sign = unit(W_tok[' +'] - W_tok[' -'])` (zero unseen data read)
      via native `observe-stream` additive residual `"patch"` at the decode token right after the
      numeral-free scaffold `"Available energy = KE_i"`, testing:
        1. unpatched (baseline logit(' +') - logit(' -') + full free completion)
        2. steer_pos_0.10 / steer_pos_0.25 on pe_in-29..33 (Sufficiency)
        3. ablate_proj0 (exact orthogonal removal of v_sign) & steer_neg_0.25 on pe_in-29..33 (Necessity)
        4. sham_rand_0.25 (matched-norm random vector orthogonal to v_sign on pe_in-29..33)
        5. ctrl_L20_0.25 (+0.25 v_sign on mid-stream pe_in-20)
      Reports per-problem flips (both immediate '+' vs '-' logit/token AND end-to-end physics exactness).
  - Part 2 (P3-3 `d1` Out-of-Domain Selectivity):
      Compares `d1` vs `stock` `Resp/State (ΔR/Δz_0)` on descent (+Δd), climb (+ΔH), and 8 ordinary
      non-physics paired perturbations to test whether `d1`'s 83.5x selectivity is capability-specific.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
RES_DIR = P2_DIR / "results"
OUT_DIR = P2_DIR / "p3_causal"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
STOCK_GGUF = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"
D1_GGUF = Path("/tmp/r2-d1/gguf-bf16-physics-background-edit-2026-11-07/attention-output-16.gguf")
RESIDUAL_STREAM_LABELS = "((attn_out|pe_in|pe_out|l_out)-[0-9]+|inp_scaled)"

import sys
sys.path.insert(0, str(P2_DIR))
from run_p2_remote import StreamRows


def parse_physics_full(text: str) -> dict[str, Any]:
    """Parse both plain 'Available energy = ... 61 J' and LaTeX '$E_{available} = ... = 61 \\text{ J}$'."""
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


def _env() -> dict[str, str]:
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = f"{LIB_DIR}:{e.get('LD_LIBRARY_PATH', '')}"
    e["CUDA_VISIBLE_DEVICES"] = "0"
    e["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    return e


def run_part0_hint_reparse(bundle: dict[str, Any], work_root: Path) -> dict[str, Any]:
    print("\n=== PART 0: APPLES-TO-APPLES RE-SCORE OF stock_hint 48 FREE ARMS ===", flush=True)
    w = work_root / "part0_hint"
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)
    cases = []
    for e in bundle["panel"]:
        pid = e["config"]["id"]
        for aname in ("base", "plus_d", "plus_Q"):
            cases.append({"id": f"{pid}__{aname}", "prompt": e["arms"]["hint"][aname]["prompt"], "max_tokens": 1280})
    cf = w / "cases.json"
    cf.write_text(json.dumps(cases))
    out_raw = w / "raw"
    t0 = time.monotonic()
    rc = subprocess.run([str(RECORDER), str(STOCK_GGUF), str(out_raw), str(cf), str(LIB_DIR), "plain"],
                        env=_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if rc.returncode != 0:
        raise RuntimeError(f"Part 0 failed: {rc.stderr.decode()[-600:]}")
    by_tier = {t: {"base_exact": 0, "base_tot": 0, "arms_exact": 0, "arms_tot": 0, "sub_err": 0} for t in ("A", "B", "C")}
    arms_exact = arms_sub = arms_end = base_exact = 0
    slopes_d, slopes_q = [], []
    per_prob = []
    for e in bundle["panel"]:
        pid, tier = e["config"]["id"], e["config"]["tier"]
        dE = float(10 * e["config"]["m"])
        arm_res = {}
        for aname in ("base", "plus_d", "plus_Q"):
            r = json.loads((out_raw / f"{pid}__{aname}/result.json").read_text())
            ps = parse_physics_full(r["content"])
            tr = e["arms"]["hint"][aname]["truth"]
            ex = (ps["avail"] is not None and abs(ps["avail"] - tr["avail"]) < 1e-3 and
                  ps["req"] is not None and abs(ps["req"] - tr["req"]) < 1e-3 and
                  ps["verdict"] == tr["verdict"] and bool(r["ended"]))
            su = (ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3)
            arm_res[aname] = {**ps, "truth_avail": tr["avail"], "exact": ex, "sub_err": su, "ended": bool(r["ended"])}
            arms_exact += int(ex); arms_sub += int(su); arms_end += int(bool(r["ended"]))
            by_tier[tier]["arms_exact"] += int(ex); by_tier[tier]["arms_tot"] += 1; by_tier[tier]["sub_err"] += int(su)
            if aname == "base":
                base_exact += int(ex); by_tier[tier]["base_exact"] += int(ex); by_tier[tier]["base_tot"] += 1
        ab, ad, aq = arm_res["base"]["avail"], arm_res["plus_d"]["avail"], arm_res["plus_Q"]["avail"]
        sd = round((ad - ab) / dE, 4) if (ab is not None and ad is not None) else None
        sq = round((aq - ab) / dE, 4) if (ab is not None and aq is not None) else None
        if sd is not None: slopes_d.append(sd)
        if sq is not None: slopes_q.append(sq)
        per_prob.append({"id": pid, "tier": tier, "arms": arm_res, "slope_d": sd, "slope_Q": sq})
    shutil.rmtree(w, ignore_errors=True)
    res = {
        "elapsed_s": round(time.monotonic() - t0, 1),
        "base_exact": f"{base_exact}/16",
        "free_arms_exact": f"{arms_exact}/48",
        "free_arms_sub_err": f"{arms_sub}/48",
        "free_arms_ended": f"{arms_end}/48",
        "by_tier": by_tier,
        "frac_slope_d_pos1": round(sum(1 for x in slopes_d if abs(x - 1.0) < 0.05) / max(len(slopes_d), 1), 4),
        "frac_slope_Q_neg1": round(sum(1 for x in slopes_q if abs(x + 1.0) < 0.05) / max(len(slopes_q), 1), 4),
        "per_problem": per_prob,
    }
    print(f"  [Part 0 done in {res['elapsed_s']}s] stock_hint CLEAN: base={res['base_exact']}, free_arms={res['free_arms_exact']} (sub={res['free_arms_sub_err']}, end={res['free_arms_ended']}), frac(slope_d=+1)={res['frac_slope_d_pos1']}, frac(slope_Q=-1)={res['frac_slope_Q_neg1']}", flush=True)
    print(f"  by_tier={by_tier}", flush=True)
    return res


def run_part1_p3_causal(bundle: dict[str, Any], v_sign: np.ndarray, work_root: Path) -> dict[str, Any]:
    print("\n=== PART 1: P3-1 SUFFICIENCY & P3-2 NECESSITY (FROZEN v_sign = W_tok['+'] - W_tok['-']) ===", flush=True)
    w = work_root / "part1_p3"
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)

    # Load Stock's exact saved z0_sc (pe_in-l at scaffold_pos) for all 16 problems!
    z_stk = np.load(RES_DIR / "tensors_stock.npz")
    plus_id = int(bundle["plus_token_id"])
    minus_id = int(bundle["minus_token_id"])
    scaffold_tokens = [int(t) for t in bundle["scaffold_tokens"]]

    # Deterministic matched-norm random sham direction strictly orthogonal to v_sign!
    rng = np.random.default_rng(20261202)
    u_raw = rng.standard_normal(v_sign.shape[0]).astype(np.float64)
    u_raw -= float(np.dot(u_raw, v_sign)) * v_sign
    u_sham = u_raw / np.linalg.norm(u_raw)
    assert abs(float(np.dot(u_sham, v_sign))) < 1e-12

    # Conditions to test across all 16 unseen problems
    # NOTE: observe-stream `patch` ADDS the row vector directly to the recorded residual label at patch.position!
    cond_names = [
        "unpatched",
        "steer_pos_0.10",
        "steer_pos_0.25",
        "ablate_proj0",
        "steer_neg_0.25",
        "sham_rand_0.25",
        "ctrl_L20_0.25",
    ]
    vec_rows: list[np.ndarray] = []
    cases: list[dict[str, Any]] = []
    meta: dict[str, dict[str, Any]] = {}

    for e in bundle["panel"]:
        pid = e["config"]["id"]
        tier = e["config"]["tier"]
        p_toks = [int(t) for t in e["arms"]["no_hint"]["base"]["chat_tokens"]]
        patch_pos = len(p_toks) + len(scaffold_tokens) - 1
        z_arr = z_stk[f"z0_sc__{pid}"].astype(np.float64)  # (35, 1536)

        for cname in cond_names:
            cid = f"{pid}__{cname}"
            case_obj: dict[str, Any] = {
                "id": cid,
                "tokens": p_toks,
                "teacher_prefix_tokens": scaffold_tokens,
                "max_tokens": 900,
                "watched_tokens": [plus_id, minus_id],
                "stream_labels": "^$",
            }
            if cname != "unpatched":
                targets = []
                layers = [20] if cname == "ctrl_L20_0.25" else [29, 30, 31, 32, 33]
                for l in layers:
                    zl = z_arr[l]
                    nz = float(np.linalg.norm(zl))
                    if cname == "steer_pos_0.10":
                        delta = (0.10 * nz) * v_sign
                    elif cname == "steer_pos_0.25":
                        delta = (0.25 * nz) * v_sign
                    elif cname == "ablate_proj0":
                        delta = -float(np.dot(zl, v_sign)) * v_sign
                    elif cname == "steer_neg_0.25":
                        delta = (-0.25 * nz) * v_sign
                    elif cname == "sham_rand_0.25":
                        delta = (0.25 * nz) * u_sham
                    elif cname == "ctrl_L20_0.25":
                        delta = (0.25 * nz) * v_sign
                    else:
                        raise ValueError(cname)
                    row_idx = len(vec_rows)
                    vec_rows.append(delta.astype(np.float32))
                    targets.append({"label": f"pe_in-{l}", "row": row_idx})
                case_obj["patch"] = {
                    "position": patch_pos,
                    "vectors": str(w / "patch_vectors.f32"),
                    "targets": targets,
                }
            cases.append(case_obj)
            meta[cid] = {"pid": pid, "tier": tier, "cond": cname, "truth": e["arms"]["no_hint"]["base"]["truth"]}

    np.stack(vec_rows, axis=0).astype("<f4").tofile(w / "patch_vectors.f32")
    cf = w / "cases.json"
    cf.write_text(json.dumps(cases))
    out_raw = w / "raw"

    t0 = time.monotonic()
    rc = subprocess.run([str(RECORDER), str(STOCK_GGUF), str(out_raw), str(cf), str(LIB_DIR), "capture", "residual", "stream"],
                        env=_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if rc.returncode != 0:
        raise RuntimeError(f"Part 1 P3 failed (rc={rc.returncode}):\n{rc.stderr.decode()[-1000:]}")
    elapsed = round(time.monotonic() - t0, 1)
    print(f"  [Part 1 done in {elapsed}s] Completed {len(cases)} patched/unpatched Stock generations!", flush=True)

    # Parse every problem x condition!
    by_cond: dict[str, dict[str, Any]] = {c: {} for c in cond_names}
    for cid, m in meta.items():
        r = json.loads((out_raw / cid / "result.json").read_text())
        steps = r.get("steps", [])
        # First unforced step is at index len(scaffold_tokens)
        s_idx = len(scaffold_tokens)
        first_tok = steps[s_idx]["piece"] if s_idx < len(steps) else None
        first_id = int(steps[s_idx]["selected"]) if s_idx < len(steps) else None
        wl = steps[s_idx].get("watched_logits", [None, None]) if s_idx < len(steps) else [None, None]
        logit_gap = round(float(wl[0] - wl[1]), 4) if (wl[0] is not None and wl[1] is not None) else None
        full_text = r["content"]
        ps = parse_physics_full(full_text)
        tr = m["truth"]
        ex = (ps["avail"] is not None and abs(ps["avail"] - tr["avail"]) < 1e-3 and
              ps["req"] is not None and abs(ps["req"] - tr["req"]) < 1e-3 and
              ps["verdict"] == tr["verdict"] and bool(r["ended"]))
        su = (ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3)
        by_cond[m["cond"]][m["pid"]] = {
            "tier": m["tier"],
            "first_tok": first_tok,
            "first_id": first_id,
            "logit_plus_minus_gap": logit_gap,
            "avail": ps["avail"],
            "req": ps["req"],
            "verdict": ps["verdict"],
            "exact": ex,
            "sub_err": su,
            "ended": bool(r["ended"]),
            "tail_200": full_text[-200:],
        }

    shutil.rmtree(w, ignore_errors=True)

    # Compute per-problem flip summary vs unpatched baseline!
    pids = [e["config"]["id"] for e in bundle["panel"]]
    base_exact_ids = [pid for pid in pids if by_cond["unpatched"][pid]["exact"]]
    base_wrong_ids = [pid for pid in pids if not by_cond["unpatched"][pid]["exact"]]

    summary = {}
    print(f"\n  Unpatched scaffold baseline: {len(base_exact_ids)}/16 exact ({len(base_wrong_ids)} wrong)")
    print(f"  {'Condition':<16} {'Exact':>6} {'Wrong->Fix':>11} {'Exact->Brk':>11} {'PlusTok':>8} {'MeanLogitGap':>13} {'SubErr':>7}")
    for cname in cond_names:
        cdict = by_cond[cname]
        tot_ex = sum(1 for pid in pids if cdict[pid]["exact"])
        w_to_f = [pid for pid in base_wrong_ids if cdict[pid]["exact"]]
        e_to_b = [pid for pid in base_exact_ids if not cdict[pid]["exact"]]
        plus_toks = sum(1 for pid in pids if cdict[pid]["first_id"] == plus_id)
        gaps = [cdict[pid]["logit_plus_minus_gap"] for pid in pids if cdict[pid]["logit_plus_minus_gap"] is not None]
        subs = sum(1 for pid in pids if cdict[pid]["sub_err"])
        summary[cname] = {
            "exact": tot_ex,
            "wrong_to_fixed_count": len(w_to_f),
            "wrong_to_fixed_ids": w_to_f,
            "exact_to_broken_count": len(e_to_b),
            "exact_to_broken_ids": e_to_b,
            "first_token_is_plus": plus_toks,
            "mean_logit_gap_plus_minus": round(float(np.mean(gaps)), 4) if gaps else None,
            "sub_err": subs,
        }
        print(
            f"  {cname:<16} {tot_ex:>2}/16 {len(w_to_f):>4}/{len(base_wrong_ids):<5} "
            f"{len(e_to_b):>4}/{len(base_exact_ids):<5} {plus_toks:>4}/16 "
            f"{str(summary[cname]['mean_logit_gap_plus_minus']):>13} {subs:>7}"
        )
    return {
        "elapsed_s": elapsed,
        "unpatched_exact_ids": base_exact_ids,
        "unpatched_wrong_ids": base_wrong_ids,
        "summary": summary,
        "per_condition": by_cond,
    }


def run_part2_d1_ood_selectivity(bundle: dict[str, Any], work_root: Path) -> dict[str, Any]:
    print("\n=== PART 2: P3-3 d1 OUT-OF-DOMAIN SELECTIVITY (DESCENT vs CLIMB +ΔH vs ORDINARY NON-PHYSICS) ===", flush=True)
    w = work_root / "part2_d1_ood"
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)

    # 8 matched-length ordinary non-physics paired prompts + 16 physics (+ΔH climb height) pairs!
    ood_pairs = [
        ("ood-01-arith", "Compute the sum: 12 + 7 =", "Compute the sum: 12 + 9 ="),
        ("ood-02-arith", "Compute the difference: 45 - 12 =", "Compute the difference: 45 - 18 ="),
        ("ood-03-animal", "The brown cat sat quietly on the warm rug near the door.", "The brown dog sat quietly on the warm rug near the door."),
        ("ood-04-dir", "The wide river flows steadily north across the green valley.", "The wide river flows steadily south across the green valley."),
        ("ood-05-color", "She painted the wooden fence bright red before noon.", "She painted the wooden fence bright blue before noon."),
        ("ood-06-cap", "The capital city of France is well known for its museums.", "The capital city of Spain is well known for its museums."),
        ("ood-07-time", "The morning train leaves the station at 7 AM sharp.", "The morning train leaves the station at 9 AM sharp."),
        ("ood-08-temp", "Water freezes into solid ice when cooled below 0 degrees.", "Water boils into hot steam when heated above 100 degrees."),
    ]
    cases = []
    # 8 OOD pairs (16 prompts)
    for oid, pa, pb in ood_pairs:
        cases.append({"id": f"{oid}__a", "prompt": pa, "max_tokens": 1, "stream_labels": RESIDUAL_STREAM_LABELS})
        cases.append({"id": f"{oid}__b", "prompt": pb, "max_tokens": 1, "stream_labels": RESIDUAL_STREAM_LABELS})
    # 16 climb-height (+ΔH) pairs on scaffold (32 prompts)
    scaffold_tokens = [int(t) for t in bundle["scaffold_tokens"]]
    for e in bundle["panel"]:
        pid = e["config"]["id"]
        for aname in ("base", "plus_H"):
            p_toks = [int(t) for t in e["arms"]["no_hint"][aname]["chat_tokens"]]
            cases.append({"id": f"{pid}__{aname}", "tokens": p_toks + scaffold_tokens, "max_tokens": 1, "stream_labels": RESIDUAL_STREAM_LABELS})

    cf = w / "cases.json"
    cf.write_text(json.dumps(cases))

    def _capture_model(tag: str, mpath: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        out_raw = w / f"raw_{tag}"
        rc = subprocess.run([str(RECORDER), str(mpath), str(out_raw), str(cf), str(LIB_DIR), "capture", "residual", "stream"],
                            env=_env(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if rc.returncode != 0:
            raise RuntimeError(f"Part 2 capture {tag} failed: {rc.stderr.decode()[-600:]}")
        turns, resids = {}, {}
        for c in cases:
            cid = c["id"]
            r = json.loads((out_raw / cid / "result.json").read_text())
            pos = int(r["prompt_tokens"]) - 1
            sr = StreamRows(out_raw / cid, {pos})
            try:
                ft = np.zeros((35, 1536), dtype=np.float64)
                rr = np.zeros((35, 1536), dtype=np.float64)
                for l in range(35):
                    a = sr.read_matrix(f"attn_out-{l}", [pos])[0].astype(np.float64)
                    p = sr.read_matrix(f"pe_in-{l}", [pos])[0].astype(np.float64)
                    ft[l] = (p / max(np.linalg.norm(p), 1e-12)) - (a / max(np.linalg.norm(a), 1e-12))
                    rr[l] = p
                turns[cid] = ft
                resids[cid] = rr
            finally:
                sr.close()
        shutil.rmtree(out_raw, ignore_errors=True)
        return turns, resids

    t0 = time.monotonic()
    t_stk, z_stk = _capture_model("stock", STOCK_GGUF)
    t_d1, z_d1 = _capture_model("d1", D1_GGUF)
    shutil.rmtree(w, ignore_errors=True)

    def _sel(pairs_ids: list[tuple[str, str]], layer: int) -> dict[str, float]:
        z_shifts, r_shifts = [], []
        for ka, kb in pairs_ids:
            zs = z_stk[ka][layer]; zd = z_d1[ka][layer]
            rs = t_stk[kb][layer] - t_stk[ka][layer]
            rd = t_d1[kb][layer] - t_d1[ka][layer]
            z_shifts.append(float(np.linalg.norm(zd - zs) / max(np.linalg.norm(zs), 1e-12)))
            r_shifts.append(float(np.linalg.norm(rd - rs) / max(np.linalg.norm(rs), 1e-12)))
        mz, mr = float(np.mean(z_shifts)), float(np.mean(r_shifts))
        return {"z0_shift": round(mz, 5), "R_shift": round(mr, 5), "Resp_over_State": round(mr / max(mz, 1e-12), 2)}

    ood_keys = [(f"{oid}__a", f"{oid}__b") for oid, _, _ in ood_pairs]
    climb_keys = [(f"{e['config']['id']}__base", f"{e['config']['id']}__plus_H") for e in bundle["panel"]]

    # Also pull descent (+Δd) from already-saved tensors for exact side-by-side at L16, L20, L32!
    tz_stk = np.load(RES_DIR / "tensors_stock.npz")
    tz_d1 = np.load(RES_DIR / "tensors_d1.npz")
    pids = [e["config"]["id"] for e in bundle["panel"]]
    out_layers = {}
    for l in (16, 17, 20, 25, 32):
        z_d = float(np.mean([np.linalg.norm(tz_d1[f"z0_sc__{pid}"][l] - tz_stk[f"z0_sc__{pid}"][l]) / max(np.linalg.norm(tz_stk[f"z0_sc__{pid}"][l]), 1e-12) for pid in pids]))
        r_d = float(np.mean([np.linalg.norm(tz_d1[f"rd_sc__{pid}"][l] - tz_stk[f"rd_sc__{pid}"][l]) / max(np.linalg.norm(tz_stk[f"rd_sc__{pid}"][l]), 1e-12) for pid in pids]))
        r_q = float(np.mean([np.linalg.norm(tz_d1[f"rq_sc__{pid}"][l] - tz_stk[f"rq_sc__{pid}"][l]) / max(np.linalg.norm(tz_stk[f"rq_sc__{pid}"][l]), 1e-12) for pid in pids]))
        out_layers[f"L{l}"] = {
            "descent_d": {"z0_shift": round(z_d, 5), "R_shift": round(r_d, 5), "Resp_over_State": round(r_d / max(z_d, 1e-12), 2)},
            "friction_Q": {"z0_shift": round(z_d, 5), "R_shift": round(r_q, 5), "Resp_over_State": round(r_q / max(z_d, 1e-12), 2)},
            "climb_H": _sel(climb_keys, l),
            "ordinary_OOD": _sel(ood_keys, l),
        }
        ol = out_layers[f"L{l}"]
        print(
            f"  L{l:02d} | Descent(+d): {ol['descent_d']['Resp_over_State']:6.1f}x (dR={ol['descent_d']['R_shift']:.3f}, dz={ol['descent_d']['z0_shift']:.4f}) "
            f"| Friction(+Q): {ol['friction_Q']['Resp_over_State']:6.1f}x "
            f"| Climb(+H): {ol['climb_H']['Resp_over_State']:6.1f}x "
            f"| OOD ordinary: {ol['ordinary_OOD']['Resp_over_State']:6.1f}x (dR={ol['ordinary_OOD']['R_shift']:.3f}, dz={ol['ordinary_OOD']['z0_shift']:.4f})",
            flush=True,
        )
    return {"elapsed_s": round(time.monotonic() - t0, 1), "by_layer": out_layers}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work_root = Path("/tmp/p3-causal-work")
    bundle = json.loads((P2_DIR / "p2_remote_bundle.json").read_text())
    v_sign = np.load(P2_DIR / "v_sign_unit.npy").astype(np.float64)
    v_sign = v_sign / np.linalg.norm(v_sign)

    p0 = run_part0_hint_reparse(bundle, work_root)
    p1 = run_part1_p3_causal(bundle, v_sign, work_root)
    p2 = run_part2_d1_ood_selectivity(bundle, work_root)
    shutil.rmtree(work_root, ignore_errors=True)

    full = {
        "format": "faraday-p3-causal-results/1",
        "part0_stock_hint_clean_48": p0,
        "part1_p3_readout_steering_and_necessity": p1,
        "part2_d1_ood_selectivity": p2,
    }
    (OUT_DIR / "p3_results.json").write_text(json.dumps(full, indent=2) + "\n")
    print(f"\n=== ALL P3 TESTS DONE! Saved {OUT_DIR / 'p3_results.json'} ===", flush=True)


if __name__ == "__main__":
    main()
