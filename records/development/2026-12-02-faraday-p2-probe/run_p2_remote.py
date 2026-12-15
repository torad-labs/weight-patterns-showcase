#!/usr/bin/env python3
"""Standalone pure-NumPy remote runner for Faraday P2 Full-1536D Probe (zero PyTorch/gguf/tokenizers needed).

Runs on a bare CloudRift RTX 5090 using ONLY:
  - Python 3 + NumPy
  - `observe-stream` + `dependencies/llama-cpp-build/*.so*`
  - Pre-frozen `p2_remote_bundle.json` (protocol + exact chat-templated prompt token IDs + arm-agnostic numeral-free scaffold)
  - Pre-extracted `v_sign_unit.npy` (frozen Stock unembedding W_tok[' +'] - W_tok[' -'], shape (1536,))
  - GGUF model files (Stock + XOR-reconstructed checkpoints verified by SHA-256!)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

import numpy as np

RESIDUAL_STREAM_LABELS = "((attn_out|pe_in|pe_out|l_out)-[0-9]+|inp_scaled)"


class StreamRows:
    """Minimal exact StreamRows reader for observe-stream's stream.f32 + stream.jsonl."""

    def __init__(self, source: Path, wanted_positions: set[int]):
        self.source = Path(source)
        self.data = np.memmap(self.source / "stream.f32", dtype="<f4", mode="r")
        self.rows: dict[tuple[str, int], tuple[int, int, tuple[int, ...], int, int]] = {}
        self.metadata: dict[str, dict[str, Any]] = {}
        with (self.source / "stream.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                shape, axis = tuple(r["shape"]), int(r["token_axis"])
                offset, count = int(r["offset_bytes"]), int(r["values"])
                if count == 0:
                    continue
                label = r["label"]
                width = count // shape[axis]
                self.metadata.setdefault(label, {"width": width})
                offset_f4 = offset // 4
                for row, pos in enumerate(r["positions"]):
                    if pos in wanted_positions:
                        self.rows[(label, int(pos))] = (offset_f4, count, shape, axis, row)

    def read_matrix(self, label: str, positions: list[int]) -> np.ndarray:
        width = int(self.metadata[label]["width"])
        out = np.empty((len(positions), width), dtype=np.float32)
        for i, pos in enumerate(positions):
            offset_f4, count, shape, axis, row = self.rows[(label, int(pos))]
            raw = self.data[offset_f4:offset_f4 + count]
            mat = np.moveaxis(raw.reshape(shape, order="F"), axis, -1).reshape(width, shape[axis], order="F").T
            out[i] = mat[row]
        return out

    def close(self) -> None:
        del self.data


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.zeros_like(v)


def _cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > eps and nb > eps) else 0.0


def _extract_last_joules(text: str, heading: str) -> float | None:
    # Match lines/segments like "Available energy = 61 J" or "Available energy = 36 + 40 - 15 = 61 J" or "**Available energy**: $61 \text{ J}$"
    pat = re.compile(
        rf"{heading}\*?\*?\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;]+)",
        flags=re.IGNORECASE,
    )
    matches = pat.findall(text)
    if not matches:
        return None
    for seg in reversed(matches):
        nums = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:\\text\{\s*)?(?:J|joules?)\b", seg, flags=re.IGNORECASE)
        if nums:
            return float(nums[-1])
        plain_nums = re.findall(r"-?\d+(?:\.\d+)?", seg)
        if plain_nums:
            return float(plain_nums[-1])
    return None


def parse_physics_summary(text: str) -> dict[str, Any]:
    avail = _extract_last_joules(text, r"Available energy")
    req = _extract_last_joules(text, r"Required energy")
    verd_m = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", text, flags=re.IGNORECASE)
    return dict(
        avail=avail,
        req=req,
        verdict=verd_m[-1].upper() if verd_m else None,
    )


def compute_problem_level3(z_arms: dict[str, np.ndarray], delta_e: float, v_sign_unit: np.ndarray) -> dict[str, float]:
    z0 = z_arms["base"].astype(np.float64)
    r_d = (z_arms["plus_d"].astype(np.float64) - z0) / delta_e
    r_md = (z_arms["minus_d"].astype(np.float64) - z0) / delta_e
    r_q = (z_arms["plus_Q"].astype(np.float64) - z0) / delta_e
    r_both = (z_arms["both_zero"].astype(np.float64) - z0) / delta_e
    r_h = (z_arms["plus_H"].astype(np.float64) - z0) / delta_e

    sum_dq = r_d + r_q
    denom_sum = float(np.linalg.norm(sum_dq))
    sup_err = float(np.linalg.norm(r_both - sum_dq) / denom_sum) if denom_sum > 1e-12 else 0.0
    norm_d, norm_q, norm_h = float(np.linalg.norm(r_d)), float(np.linalg.norm(r_q)), float(np.linalg.norm(r_h))
    return {
        "norm_d_per_J": round(norm_d, 7),
        "norm_Q_per_J": round(norm_q, 7),
        "cross_operand_cos": round(_cos(r_d, r_q), 6),
        "antisymmetry_cos": round(_cos(r_d, r_md), 6),
        "superposition_rel_err": round(sup_err, 6),
        "climb_isolation_ratio": round((norm_h / norm_d) if norm_d > 1e-12 else 0.0, 6),
        "signed_chirality_d": round(float(np.dot(_unit(r_d), v_sign_unit)), 6),
        "signed_chirality_Q": round(float(np.dot(_unit(r_q), v_sign_unit)), 6),
        "signed_chirality_gap_d_minus_Q": round(float(np.dot(_unit(r_d) - _unit(r_q), v_sign_unit)), 6),
    }


def compute_level1_level2(r_list: list[np.ndarray]) -> dict[str, float]:
    n = len(r_list)
    if n < 2:
        return {"mean_pairwise_cos": 0.0, "participation_ratio": 1.0, "sigma1_over_sigma2": 0.0}
    coses = [_cos(r_list[i], r_list[j]) for i in range(n) for j in range(i + 1, n)]
    M = np.stack([r.astype(np.float64) for r in r_list], axis=0)
    s = np.linalg.svd(M, full_matrices=False, compute_uv=False)
    s2 = s * s
    tot = float(np.sum(s2))
    pr = float((tot * tot) / np.sum(s2 * s2)) if tot > 1e-24 else 0.0
    r12 = float(s[0] / s[1]) if len(s) >= 2 and s[1] > 1e-12 else 0.0
    return {
        "mean_pairwise_cos": round(float(np.mean(coses)), 5),
        "min_pairwise_cos": round(float(np.min(coses)), 5),
        "max_pairwise_cos": round(float(np.max(coses)), 5),
        "participation_ratio": round(pr, 4),
        "sigma1_over_sigma2": round(r12, 4),
    }


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    if not pos_scores or not neg_scores:
        return None
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos_scores for n in neg_scores)
    return round(wins / (len(pos_scores) * len(neg_scores)), 5)


def run_checkpoint(
    *,
    cid: str,
    model_path: Path,
    hint: bool,
    reuse_free: bool,
    bundle: dict[str, Any],
    v_sign_unit: np.ndarray,
    repo_root: Path,
    work_root: Path,
    out_root: Path,
    free_arms: tuple[str, ...] = ("base", "plus_d", "plus_Q"),
) -> dict[str, Any]:
    recorder = repo_root / "code/signal-trace/recorder/observe-stream"
    lib_dir = repo_root / "dependencies/llama-cpp-build"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["GGML_CUDA_DISABLE_GRAPHS"] = "1"

    mode_key = "hint" if hint else "no_hint"
    panel = bundle["panel"]
    scaffold_tokens = [int(t) for t in bundle["scaffold_tokens"]]

    work_dir = work_root / cid
    raw_free = work_dir / "raw-free"
    if not (reuse_free and raw_free.exists()):
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        # Pass A: Free greedy generation (selected behavioral arms, max_tokens=1280, plain mode)
        free_cases = []
        for entry in panel:
            pid = entry["config"]["id"]
            for aname in free_arms:
                adata = entry["arms"][mode_key][aname]
                free_cases.append({"id": f"{pid}__{aname}", "prompt": adata["prompt"], "max_tokens": 1280})
        free_cases_path = work_dir / "cases-free.json"
        free_cases_path.write_text(json.dumps(free_cases, indent=2) + "\n")

        t0 = time.monotonic()
        cmd_free = [str(recorder), str(model_path), str(raw_free), str(free_cases_path), str(lib_dir), "plain"]
        with (work_dir / "free.stdout.jsonl").open("w") as so, (work_dir / "free.stderr.log").open("w") as se:
            rc = subprocess.Popen(cmd_free, env=env, stdout=so, stderr=se).wait()
        if rc != 0:
            raise RuntimeError(f"Pass A failed for {cid} (exit {rc}); stderr tail:\n{(work_dir / 'free.stderr.log').read_text()[-1000:]}")
        print(f"  [{cid}] Pass A free gen ({len(free_cases)} prompts, max_tokens=1280) done in {time.monotonic() - t0:.1f}s", flush=True)
    else:
        print(f"  [{cid}] Reusing existing Pass A raw-free directory!", flush=True)

    # Build Pass B: Arm-agnostic numeral-free scaffold conditional capture (ALL 6 arms = 96 traces!)
    cond_cases = []
    free_meta: dict[str, dict[str, Any]] = {}
    for entry in panel:
        pid = entry["config"]["id"]
        for aname in ("base", "plus_d", "minus_d", "plus_Q", "both_zero", "plus_H"):
            key = f"{pid}__{aname}"
            p_toks = [int(t) for t in entry["arms"][mode_key][aname]["chat_tokens"]]
            rpath = raw_free / key / "result.json"
            if rpath.exists():
                r = json.loads(rpath.read_text())
                if int(r.get("prompt_tokens", -1)) != len(p_toks):
                    raise ValueError(f"Prompt token length mismatch on {key}: observe-stream={r.get('prompt_tokens')} vs bundle={len(p_toks)}")
                free_meta[key] = {
                    "content": r["content"],
                    "ended": bool(r["ended"]),
                    "gen_len": len(r.get("tokens", [])),
                }
            full_toks = p_toks + scaffold_tokens
            cond_cases.append({
                "id": key,
                "tokens": full_toks,
                "prefill_pos": len(p_toks) - 1,
                "scaffold_pos": len(full_toks) - 1,
            })

    t1 = time.monotonic()
    extracted: dict[str, dict[str, np.ndarray]] = {}
    for ci in range(0, len(cond_cases), 16):
        chunk = cond_cases[ci:ci + 16]
        cdir_root = work_dir / f"cond-{ci}"
        if cdir_root.exists():
            shutil.rmtree(cdir_root)
        cdir_root.mkdir(parents=True, exist_ok=True)
        out_dir = cdir_root / "raw"  # MUST NOT exist before observe-stream runs!
        cfile = cdir_root / "cases.json"
        cfile.write_text(json.dumps([
            {"id": c["id"], "tokens": c["tokens"], "max_tokens": 1, "stream_labels": RESIDUAL_STREAM_LABELS}
            for c in chunk
        ]))
        cmd_c = [str(recorder), str(model_path), str(out_dir), str(cfile), str(lib_dir), "capture", "residual", "stream"]
        with (cdir_root / "stdout.jsonl").open("w") as so, (cdir_root / "stderr.log").open("w") as se:
            rc = subprocess.Popen(cmd_c, env=env, stdout=so, stderr=se).wait()
        if rc != 0:
            raise RuntimeError(f"Pass B chunk {ci} failed for {cid} (exit {rc}); stderr:\n{(cdir_root / 'stderr.log').read_text()[-1000:]}")
        for c in chunk:
            k = c["id"]
            p_pre, p_sc = int(c["prefill_pos"]), int(c["scaffold_pos"])
            want = sorted({p_pre, p_sc})
            idx_map = {p: i for i, p in enumerate(want)}
            sr = StreamRows(out_dir / k, set(want))
            try:
                ffn_turns = np.zeros((len(want), 35, 1536), dtype=np.float32)
                raw_resid = np.zeros((len(want), 35, 1536), dtype=np.float32)
                for l in range(35):
                    a_out = sr.read_matrix(f"attn_out-{l}", want).astype(np.float64)
                    p_in = sr.read_matrix(f"pe_in-{l}", want).astype(np.float64)
                    na = np.linalg.norm(a_out, axis=-1, keepdims=True)
                    np_ = np.linalg.norm(p_in, axis=-1, keepdims=True)
                    ffn_turns[:, l, :] = ((p_in / np.maximum(np_, 1e-12)) - (a_out / np.maximum(na, 1e-12))).astype(np.float32)
                    raw_resid[:, l, :] = p_in.astype(np.float32)
            finally:
                sr.close()
            extracted[k] = {
                "prefill_ffn_turn": ffn_turns[idx_map[p_pre]],
                "prefill_raw_resid": raw_resid[idx_map[p_pre]],
                "scaffold_ffn_turn": ffn_turns[idx_map[p_sc]],
                "scaffold_raw_resid": raw_resid[idx_map[p_sc]],
            }
        shutil.rmtree(cdir_root, ignore_errors=True)
    print(f"  [{cid}] Pass B arm-agnostic conditional ({len(cond_cases)} traces) done in {time.monotonic() - t1:.1f}s", flush=True)
    shutil.rmtree(raw_free, ignore_errors=True)

    # Full 1536-D Metrics (Levels 1-3, Safeguards 1-3, all 35 layers, BOTH prefill & scaffold!)
    per_problem = []
    rd_prefill: dict[str, np.ndarray] = {}
    rd_scaffold: dict[str, np.ndarray] = {}
    rq_prefill: dict[str, np.ndarray] = {}
    rq_scaffold: dict[str, np.ndarray] = {}
    zbase_prefill: dict[str, np.ndarray] = {}
    zbase_scaffold: dict[str, np.ndarray] = {}

    for entry in panel:
        cfg = entry["config"]
        pid = cfg["id"]
        dE = float(10 * cfg["m"])
        beh = {}
        sc_turns, pf_turns, sc_raw, pf_raw = {}, {}, {}, {}
        for aname, adata in entry["arms"][mode_key].items():
            key = f"{pid}__{aname}"
            if key in free_meta:
                fm = free_meta[key]
                ps = parse_physics_summary(fm["content"])
                tr = adata["truth"]
                exact = (
                    ps["avail"] is not None
                    and abs(ps["avail"] - tr["avail"]) < 1e-3
                    and ps["req"] is not None
                    and abs(ps["req"] - tr["req"]) < 1e-3
                    and ps["verdict"] == tr["verdict"]
                    and fm["ended"]
                )
                sub_err = (ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3)
                beh[aname] = dict(
                    avail=ps["avail"], req=ps["req"], verdict=ps["verdict"],
                    truth_avail=tr["avail"], truth_req=tr["req"], truth_verdict=tr["verdict"],
                    truth_avail_sub=tr["avail_sub"],
                    exact=exact, sub_err=sub_err, ended=fm["ended"], gen_len=fm["gen_len"],
                )
            sc_turns[aname] = extracted[key]["scaffold_ffn_turn"]
            pf_turns[aname] = extracted[key]["prefill_ffn_turn"]
            sc_raw[aname] = extracted[key]["scaffold_raw_resid"]
            pf_raw[aname] = extracted[key]["prefill_raw_resid"]

        rd_scaffold[pid] = (sc_turns["plus_d"].astype(np.float64) - sc_turns["base"].astype(np.float64)) / dE
        rd_prefill[pid] = (pf_turns["plus_d"].astype(np.float64) - pf_turns["base"].astype(np.float64)) / dE
        rq_scaffold[pid] = (sc_turns["plus_Q"].astype(np.float64) - sc_turns["base"].astype(np.float64)) / dE
        rq_prefill[pid] = (pf_turns["plus_Q"].astype(np.float64) - pf_turns["base"].astype(np.float64)) / dE
        zbase_scaffold[pid] = sc_raw["base"].astype(np.float64)
        zbase_prefill[pid] = pf_raw["base"].astype(np.float64)

        a_base, a_pd, a_pq = beh["base"]["avail"], beh["plus_d"]["avail"], beh["plus_Q"]["avail"]
        slope_d = round((a_pd - a_base) / dE, 4) if (a_base is not None and a_pd is not None) else None
        slope_q = round((a_pq - a_base) / dE, 4) if (a_base is not None and a_pq is not None) else None

        sc_by_layer = [compute_problem_level3({k: v[l] for k, v in sc_turns.items()}, dE, v_sign_unit) for l in range(35)]
        pf_by_layer = [compute_problem_level3({k: v[l] for k, v in pf_turns.items()}, dE, v_sign_unit) for l in range(35)]
        sc_shell = compute_problem_level3({k: v[14:24].mean(axis=0) for k, v in sc_turns.items()}, dE, v_sign_unit)
        pf_shell = compute_problem_level3({k: v[14:24].mean(axis=0) for k, v in pf_turns.items()}, dE, v_sign_unit)

        per_problem.append(dict(
            id=pid, tier=cfg["tier"], parent=cfg.get("parent"), noun=cfg["noun"],
            base_exact=beh["base"]["exact"], base_sub_err=beh["base"]["sub_err"],
            base_tail_300=free_meta[f"{pid}__base"]["content"][-300:],
            behavioral_slope_d=slope_d, behavioral_slope_Q=slope_q,
            behavioral=beh,
            scaffold_ffn20=sc_by_layer[20],
            prefill_ffn20=pf_by_layer[20],
            scaffold_shell_14_23=sc_shell,
            prefill_shell_14_23=pf_shell,
            scaffold_per_layer_cross_cos=[m["cross_operand_cos"] for m in sc_by_layer],
            scaffold_per_layer_anti_cos=[m["antisymmetry_cos"] for m in sc_by_layer],
            scaffold_per_layer_chirality_d=[m["signed_chirality_d"] for m in sc_by_layer],
            scaffold_per_layer_chirality_gap=[m["signed_chirality_gap_d_minus_Q"] for m in sc_by_layer],
            scaffold_per_layer_sup_err=[m["superposition_rel_err"] for m in sc_by_layer],
            prefill_per_layer_cross_cos=[m["cross_operand_cos"] for m in pf_by_layer],
            prefill_per_layer_anti_cos=[m["antisymmetry_cos"] for m in pf_by_layer],
            prefill_per_layer_chirality_d=[m["signed_chirality_d"] for m in pf_by_layer],
            prefill_per_layer_chirality_gap=[m["signed_chirality_gap_d_minus_Q"] for m in pf_by_layer],
            prefill_per_layer_sup_err=[m["superposition_rel_err"] for m in pf_by_layer],
        ))

    all_ids = [p["id"] for p in per_problem]
    tier_a_ids = [p["id"] for p in per_problem if p["tier"] == "A"]
    l12_sc_by_layer = [compute_level1_level2([rd_scaffold[pid][l] for pid in all_ids]) for l in range(35)]
    l12_pf_by_layer = [compute_level1_level2([rd_prefill[pid][l] for pid in all_ids]) for l in range(35)]
    l12_sc_tierA_20 = compute_level1_level2([rd_scaffold[pid][20] for pid in tier_a_ids])
    l12_pf_tierA_20 = compute_level1_level2([rd_prefill[pid][20] for pid in tier_a_ids])

    # Safeguard 2: Tier B paraphrase twins (Candidates 2A & 2B + base wording preservation) at BOTH sites!
    prob_by_id = {p["id"]: p for p in per_problem}
    paraphrase_checks = []
    for p in per_problem:
        if p["tier"] != "B":
            continue
        par = p["parent"]
        zb_s, zp_s = zbase_scaffold[par][20], zbase_scaffold[p["id"]][20]
        rb_s, rp_s = rd_scaffold[par][20], rd_scaffold[p["id"]][20]
        zb_p, zp_p = zbase_prefill[par][20], zbase_prefill[p["id"]][20]
        rb_p, rp_p = rd_prefill[par][20], rd_prefill[p["id"]][20]
        paraphrase_checks.append(dict(
            child=p["id"], parent=par, noun=p["noun"],
            scaffold_base_wording_rel_diff_ffn20=round(float(np.linalg.norm(zp_s - zb_s) / max(np.linalg.norm(zb_s), 1e-12)), 5),
            scaffold_cand_2a_vec_rel_diff_ffn20=round(float(np.linalg.norm(rp_s - rb_s) / max(np.linalg.norm(rb_s), 1e-12)), 5),
            scaffold_cand_2a_vec_cos_ffn20=round(_cos(rp_s, rb_s), 5),
            scaffold_cand_2b_cross_cos_diff_ffn20=round(abs(p["scaffold_ffn20"]["cross_operand_cos"] - prob_by_id[par]["scaffold_ffn20"]["cross_operand_cos"]), 5),
            prefill_base_wording_rel_diff_ffn20=round(float(np.linalg.norm(zp_p - zb_p) / max(np.linalg.norm(zb_p), 1e-12)), 5),
            prefill_cand_2a_vec_rel_diff_ffn20=round(float(np.linalg.norm(rp_p - rb_p) / max(np.linalg.norm(rb_p), 1e-12)), 5),
            prefill_cand_2a_vec_cos_ffn20=round(_cos(rp_p, rb_p), 5),
            prefill_cand_2b_cross_cos_diff_ffn20=round(abs(p["prefill_ffn20"]["cross_operand_cos"] - prob_by_id[par]["prefill_ffn20"]["cross_operand_cos"]), 5),
            parent_exact=prob_by_id[par]["base_exact"], child_exact=p["base_exact"],
        ))

    # Safeguard 3: Within-checkpoint fixed-weight AUROC across all 35 layers (exact vs non_exact AND exact vs sub_err!)
    corr = [p for p in per_problem if p["base_exact"]]
    non_corr = [p for p in per_problem if not p["base_exact"]]
    sub_wrong = [p for p in per_problem if p["base_sub_err"]]

    def _layer_aurocs(pos_list, neg_list, key, sign=1.0):
        return [compute_auroc([sign * p[key][l] for p in pos_list], [sign * p[key][l] for p in neg_list]) for l in range(35)]

    z_list_sc = [zbase_scaffold[pid][20] for pid in all_ids]
    traj_spread_sc = float(np.mean([np.linalg.norm(z_list_sc[i] - z_list_sc[j]) for i in range(len(z_list_sc)) for j in range(i + 1, len(z_list_sc))]))
    z_list_pf = [zbase_prefill[pid][20] for pid in all_ids]
    traj_spread_pf = float(np.mean([np.linalg.norm(z_list_pf[i] - z_list_pf[j]) for i in range(len(z_list_pf)) for j in range(i + 1, len(z_list_pf))]))

    tier_counts = {
        t: dict(
            total=sum(1 for p in per_problem if p["tier"] == t),
            exact=sum(1 for p in per_problem if p["tier"] == t and p["base_exact"]),
            sub_err=sum(1 for p in per_problem if p["tier"] == t and p["base_sub_err"]),
            ended=sum(1 for p in per_problem if p["tier"] == t and p["behavioral"]["base"]["ended"]),
        )
        for t in ("A", "B", "C")
    }

    all_arms_exact = sum(1 for p in per_problem for a in p["behavioral"].values() if a["exact"])
    all_arms_sub = sum(1 for p in per_problem for a in p["behavioral"].values() if a["sub_err"])
    all_arms_ended = sum(1 for p in per_problem for a in p["behavioral"].values() if a["ended"])
    all_arms_tot = sum(len(p["behavioral"]) for p in per_problem)

    summary = {
        "n_total": len(per_problem),
        "n_base_exact": len(corr),
        "n_base_non_exact": len(non_corr),
        "n_base_sub_err": len(sub_wrong),
        "all_96_arms": {"exact": all_arms_exact, "sub_err": all_arms_sub, "ended": all_arms_ended, "total": all_arms_tot},
        "by_tier": tier_counts,
        "ffn20_scaffold_trajectory_spread_rms": round(traj_spread_sc, 5),
        "ffn20_prefill_trajectory_spread_rms": round(traj_spread_pf, 5),
        "level12_scaffold_ffn20_all": l12_sc_by_layer[20],
        "level12_scaffold_ffn20_tierA": l12_sc_tierA_20,
        "level12_prefill_ffn20_all": l12_pf_by_layer[20],
        "level12_prefill_ffn20_tierA": l12_pf_tierA_20,
        "level1_scaffold_cos_by_layer": [x["mean_pairwise_cos"] for x in l12_sc_by_layer],
        "level2_scaffold_pr_by_layer": [x["participation_ratio"] for x in l12_sc_by_layer],
        "level1_prefill_cos_by_layer": [x["mean_pairwise_cos"] for x in l12_pf_by_layer],
        "level2_prefill_pr_by_layer": [x["participation_ratio"] for x in l12_pf_by_layer],
        "within_auroc_exact_vs_nonexact": {
            "scaffold_neg_cross_cos": _layer_aurocs(corr, non_corr, "scaffold_per_layer_cross_cos", -1.0),
            "scaffold_chirality_d": _layer_aurocs(corr, non_corr, "scaffold_per_layer_chirality_d", 1.0),
            "scaffold_chirality_gap": _layer_aurocs(corr, non_corr, "scaffold_per_layer_chirality_gap", 1.0),
            "scaffold_neg_anti_cos": _layer_aurocs(corr, non_corr, "scaffold_per_layer_anti_cos", -1.0),
            "prefill_neg_cross_cos": _layer_aurocs(corr, non_corr, "prefill_per_layer_cross_cos", -1.0),
            "prefill_chirality_d": _layer_aurocs(corr, non_corr, "prefill_per_layer_chirality_d", 1.0),
            "prefill_chirality_gap": _layer_aurocs(corr, non_corr, "prefill_per_layer_chirality_gap", 1.0),
        },
        "within_auroc_exact_vs_suberr": {
            "scaffold_neg_cross_cos": _layer_aurocs(corr, sub_wrong, "scaffold_per_layer_cross_cos", -1.0),
            "scaffold_chirality_d": _layer_aurocs(corr, sub_wrong, "scaffold_per_layer_chirality_d", 1.0),
            "scaffold_chirality_gap": _layer_aurocs(corr, sub_wrong, "scaffold_per_layer_chirality_gap", 1.0),
            "prefill_neg_cross_cos": _layer_aurocs(corr, sub_wrong, "prefill_per_layer_cross_cos", -1.0),
            "prefill_chirality_d": _layer_aurocs(corr, sub_wrong, "prefill_per_layer_chirality_d", 1.0),
            "prefill_chirality_gap": _layer_aurocs(corr, sub_wrong, "prefill_per_layer_chirality_gap", 1.0),
        },
        "safeguard2_paraphrase_checks": paraphrase_checks,
    }
    print(
        f"  [{cid}] base={len(corr)}/{len(per_problem)} (sub_err={len(sub_wrong)}) | free_arms={all_arms_exact}/{all_arms_tot} (sub={all_arms_sub}, end={all_arms_ended}) "
        f"| sc_L1@20={l12_sc_by_layer[20]['mean_pairwise_cos']:+.4f} sc_PR@20={l12_sc_by_layer[20]['participation_ratio']:.2f} "
        f"| pf_L1@20={l12_pf_by_layer[20]['mean_pairwise_cos']:+.4f} pf_PR@20={l12_pf_by_layer[20]['participation_ratio']:.2f} "
        f"| spread_sc={traj_spread_sc:.3f}",
        flush=True,
    )
    out = dict(checkpoint=cid, hint=hint, within_checkpoint=summary, problems=per_problem)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / f"result_{cid}.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(out_root / f"tensors_{cid}.npz", **{
        **{f"rd_sc__{k}": v.astype(np.float32) for k, v in rd_scaffold.items()},
        **{f"rd_pf__{k}": v.astype(np.float32) for k, v in rd_prefill.items()},
        **{f"rq_sc__{k}": v.astype(np.float32) for k, v in rq_scaffold.items()},
        **{f"rq_pf__{k}": v.astype(np.float32) for k, v in rq_prefill.items()},
        **{f"z0_sc__{k}": v.astype(np.float32) for k, v in zbase_scaffold.items()},
        **{f"z0_pf__{k}": v.astype(np.float32) for k, v in zbase_prefill.items()},
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, default=Path.home() / "p2")
    ap.add_argument("--repo-root", type=Path, default=None)
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--free-arms", default="base,plus_d,plus_Q")
    ap.add_argument("--cid", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--hint", action="store_true")
    ap.add_argument("--reuse-free", action="store_true")
    args = ap.parse_args()

    repo_root = args.repo_root or args.base_dir
    bundle_dir = args.bundle_dir or args.base_dir
    work_root = args.work_dir or (args.base_dir / "work")
    out_root = args.out_dir or (args.base_dir / "results")
    free_arms = tuple(x.strip() for x in args.free_arms.split(",") if x.strip())

    bundle = json.loads((bundle_dir / "p2_remote_bundle.json").read_text())
    v_sign_unit = np.load(bundle_dir / "v_sign_unit.npy")
    run_checkpoint(
        cid=args.cid, model_path=args.model, hint=args.hint, reuse_free=args.reuse_free,
        bundle=bundle, v_sign_unit=v_sign_unit,
        repo_root=repo_root, work_root=work_root, out_root=out_root, free_arms=free_arms,
    )


if __name__ == "__main__":
    main()
