#!/usr/bin/env python3
"""Capability-Signal Blockage & Invocation X-Ray + 5 Surgical Unblocking Experiments on RTX 5090.

Runs 100% off local-workstation on rented CloudRift RTX 5090 (zero writes to studies/, zero holdout labels
read during X-ray or weight construction):
  1. Part 1 (35-Layer & 315-Subunit Stock X-Ray):
     - Across Clean-60-v2 Half-0 (15 Clean vs 15 Wrong descent decision steps + post-descent Friction
       `-` steps) and Faraday P2 (16 prompts: Tier A standard, Tier B object-swap, Tier C narrative):
       * Layer-by-layer operator logit margin `logit(tok_plus) - logit(tok_minus)` across l = 0..34,
       * Exact leave-one-head-out contributions of all 280 attention heads (35x8, separating Bank 13
         sliding-window=512 readers vs Bank 14 global 19a/24a/29a/34a readers) + 35 FFNs + 35 PLEs,
       * Exact prompt-attention share and 512-token sliding-window visibility on Tier A vs B vs C.
  2. Part 2 (5 Surgical Counterfactual BF16 GGUF Interventions, 0 early KE_i layers 0..12 touched):
     Evaluated natively across 30 Unseen Clean-60-v2 Half-1 + all 90 Cross-Domain prompts (120 total):
       - Arm A (`armA_13to19O_13to26F_noEarly_noLateO`): Keep 0..12 (KE_i) and 27..34 + Late O (20a..34a)
         at pure Stock; retain only 13a..19a O + 13f..26f F (21 matrices) from sealed best.gguf.
       - Arm B (`armB_only_7matrices_13to19O_zeroFFN`): Keep ALL 35 FFNs (0f..34f) and 0..12 & 20..34 at
         pure Stock; retain ONLY the 7 routing matrices blk.13..19.attn_output.weight.
       - Arm C (`armC_pure_stock_minus_half0_head_blockers`): 100% pure Stock everywhere, projecting out
         ONLY the top Half-0-identified blocking attention-head output directions in l >= 15.
       - Arm D (`armD_13to19O_plus_late_blocker_removal`): Arm B (7 routing matrices 13a..19a O, 0 FFNs)
         + Half-0 downstream blocking head removal in l >= 20.
       - Arm E (`armE_pure_stock_minus_head_and_lateFFN_blockers`): 100% pure Stock everywhere, projecting
         out BOTH the top Half-0 blocking attention heads (l >= 15) AND top Half-0 blocking late-FFN
         readout directions (l in 27..34).
"""
from __future__ import annotations

import argparse
from collections import Counter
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

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import io_influence_experiment as exp

SAMECARD_ORIG_H0 = Path("/workspace/samecard_stock_h0_rtx5090")
SAMECARD_CACHE = Path("/workspace/samecard_stock_eval_cache")
SHARED_DIR = Path("/workspace/eval_shared")
TENSORS = ROOT / "studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json"
ARCH = ROOT / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
COHORT = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json"


def run_observe_plain(out_base: Path, model_path: Path, cases_payload: list[dict], tag: str) -> tuple[Path, float]:
    out_dir = out_base / f"raw-{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cases_path = out_base / f"cases-{tag}.json"
    cases_path.write_text(json.dumps(cases_payload) + "\n")
    observer = RECORDERS / "observe-stream"
    cmd = [str(observer), str(model_path), str(out_dir), str(cases_path), str(BACKENDS), "plain"]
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


def parse_physics_answer(txt: str) -> dict[str, Any]:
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


def classify_clean60_case(txt: str, exp_d: dict[str, Any]) -> dict[str, Any]:
    p = parse_physics_answer(txt)
    av_true = float(exp_d["availableJ"])
    rq_true = float(exp_d["requiredJ"])
    vd_true = str(exp_d["answer"]).upper()
    av_ok = p["avail"] is not None and abs(p["avail"] - av_true) < 0.05
    rq_ok = p["req"] is not None and abs(p["req"] - rq_true) < 0.05
    vd_ok = p["verdict"] is not None and p["verdict"] == vd_true
    complete_ok = bool(av_ok and rq_ok and vd_ok)

    climb_add = bool(p["avail"] is not None and abs(p["avail"] - (av_true + rq_true)) < 0.5)
    sub_err = False
    if "descentGainJ" in exp_d and p["avail"] is not None:
        sub_val = av_true - 2.0 * float(exp_d["descentGainJ"])
        sub_err = abs(p["avail"] - sub_val) < 0.5
    ke_corrupt = bool(
        not av_ok and not climb_add and not sub_err and p["avail"] is not None
        and (p["avail"] > av_true + rq_true + 10.0 or (av_true > 30 and abs(p["avail"] - (av_true - 18.0)) < 0.5))
    )
    return dict(
        parsed=p,
        avail_ok=av_ok,
        req_ok=rq_ok,
        verdict_ok=vd_ok,
        complete_ok=complete_ok,
        climb_add=climb_add,
        sub_err=sub_err,
        ke_corrupt=ke_corrupt,
    )


@torch.no_grad()
def trace_single_position_315(
    model: g4.Gemma4TraceModel,
    tokens: list[int],
    pos: int,
    prompt_len: int,
    w_tok_plus: torch.Tensor,
    w_tok_minus: torch.Tensor,
    out_norm_w: torch.Tensor,
    *,
    return_raw_dirs: bool = False,
) -> dict[str, Any]:
    """Run exact 35-layer Stock forward on `tokens[:pos+1]` and decompose position `pos`."""
    seq = [int(t) for t in tokens[: pos + 1]]
    length = len(seq)
    q_pos = length - 1
    assert q_pos == pos

    x = model.rows("token_embd.weight", seq) * math.sqrt(model.width)
    per = model.per_layer_input(x, seq)
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    scales = [
        float(model.w(f"blk.{l}.layer_output_scale.weight").item()) if l < model.layers - 1 else 1.0
        for l in range(model.layers)
    ]
    cum_scale = [1.0] * model.layers
    acc = 1.0
    for l in range(model.layers - 1, -1, -1):
        acc *= scales[l]
        cum_scale[l] = acc

    w_diff = (w_tok_plus - w_tok_minus).to(device=model.device, dtype=torch.float32)
    on_w = out_norm_w.to(device=model.device, dtype=torch.float32)

    def _logit_margin_vec(vec_1d: torch.Tensor) -> float:
        normed = g4.rms_norm(vec_1d.unsqueeze(0), on_w, model.norm_eps)[0]
        return float(torch.dot(normed, w_diff).item())

    layer_margins: list[float] = []
    attn_writes_scaled: list[torch.Tensor] = []
    ffn_writes_scaled: list[torch.Tensor] = []
    ple_writes_scaled: list[torch.Tensor] = []
    head_loho_deltas: list[list[torch.Tensor]] = []
    head_raw_vecs: list[list[np.ndarray]] = []
    ffn_raw_vecs: list[np.ndarray] = []
    head_prompt_attn: list[list[float]] = []

    for l in range(model.layers):
        if l < model.keys_from:
            cache[l] = model.keys(l, x, length)
        k, v = cache[model.keys_of(l)]

        p = f"blk.{l}"
        n = model.head_width(l)
        cos, sin = model.rotation(l, length)
        h = g4.rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
        q_proj = F.linear(h, model.w(f"{p}.attn_q.weight")).view(length, model.heads, n)
        q = g4.apply_rope(
            g4.rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps),
            cos[:, None, :],
            sin[:, None, :],
        )
        scores = torch.einsum("thd,sd->hts", q, k).masked_fill(model.causal_mask(l, length)[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        mixed_heads = torch.einsum("hts,sd->thd", probs, v)
        wo = model.w(f"{p}.attn_output.weight")
        post_an = model.w(f"{p}.post_attention_norm.weight")
        raw_sum = F.linear(mixed_heads.reshape(length, model.heads * n), wo)
        attn_out_all = g4.rms_norm(raw_sum, post_an, model.norm_eps)

        probs_q = probs[:, q_pos, :]
        p_end = min(prompt_len, length)
        p_attn_h = [float(probs_q[hi, :p_end].sum().item()) for hi in range(model.heads)]
        head_prompt_attn.append(p_attn_h)

        raw_q = raw_sum[q_pos]
        attn_q = attn_out_all[q_pos]
        loho_l: list[torch.Tensor] = []
        raw_l: list[np.ndarray] = []
        for hi in range(model.heads):
            wo_h = wo[:, hi * n : (hi + 1) * n]
            raw_h = F.linear(mixed_heads[q_pos, hi].unsqueeze(0), wo_h)[0]
            attn_without_h = g4.rms_norm((raw_q - raw_h).unsqueeze(0), post_an, model.norm_eps)[0]
            loho_l.append((attn_q - attn_without_h) * cum_scale[l])
            if return_raw_dirs:
                raw_l.append(raw_h.cpu().numpy().astype(np.float32))
        head_loho_deltas.append(loho_l)
        if return_raw_dirs:
            head_raw_vecs.append(raw_l)

        a = x + attn_out_all
        f_in = g4.rms_norm(a, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
        f_act = g4.gelu_exact(F.linear(f_in, model.w(f"{p}.ffn_gate.weight"))) * F.linear(f_in, model.w(f"{p}.ffn_up.weight"))
        f_raw = F.linear(f_act, model.w(f"{p}.ffn_down.weight"))
        ffn_all = g4.rms_norm(f_raw, model.w(f"{p}.post_ffw_norm.weight"), model.norm_eps)
        if return_raw_dirs:
            ffn_raw_vecs.append(f_raw[q_pos].cpu().numpy().astype(np.float32))

        b = a + ffn_all
        ple_all = model.third(l, b, per[:, l])
        c = b + ple_all
        out = c * scales[l]

        attn_writes_scaled.append(attn_q * cum_scale[l])
        ffn_writes_scaled.append(ffn_all[q_pos] * cum_scale[l])
        ple_writes_scaled.append(ple_all[q_pos] * cum_scale[l])
        layer_margins.append(_logit_margin_vec(c[q_pos] * (cum_scale[l] / max(scales[l], 1e-12))))
        x = out

    c_final = x[q_pos]
    c_f = c_final.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        normed_f = g4.rms_norm(c_f.unsqueeze(0), on_w, model.norm_eps)[0]
        margin_f = torch.dot(normed_f, w_diff)
        (grad_final,) = torch.autograd.grad(margin_f, c_f)
    grad_final = grad_final.detach()

    head_scores = [
        [float(torch.dot(head_loho_deltas[l][hi], grad_final).item()) for hi in range(model.heads)]
        for l in range(model.layers)
    ]
    ffn_scores = [float(torch.dot(ffn_writes_scaled[l], grad_final).item()) for l in range(model.layers)]
    ple_scores = [float(torch.dot(ple_writes_scaled[l], grad_final).item()) for l in range(model.layers)]

    res = dict(
        pos=pos,
        prompt_len=prompt_len,
        steps_since_prompt=pos - (prompt_len - 1),
        prompt_fully_in_window512=bool(pos < model.window),
        prompt_tokens_in_window512=max(0, min(prompt_len, length) - max(0, pos - model.window + 1)),
        final_logit_margin=float(margin_f.item()),
        layer_margins=[round(v, 5) for v in layer_margins],
        head_scores=head_scores,
        ffn_scores=ffn_scores,
        ple_scores=ple_scores,
        head_prompt_attn=head_prompt_attn,
    )
    if return_raw_dirs:
        res["head_raw_vecs"] = head_raw_vecs
        res["ffn_raw_vecs"] = ffn_raw_vecs
    return res


def find_operator_token_ids_from_half0(
    fit_members: list[dict],
) -> tuple[int, int, list[dict[str, Any]]]:
    """Use verified Gemma-4 operator token IDs (`900` = `' +'`, `753` = `' -'`, `108` = paragraph
    break `'\\n\\n'`) to separate Section-2 Descent operator decision steps from Section-3 Friction
    `-` decision steps across all 30 Half-0 examples (`15/15` Clean `+`, `15/15` Wrong `-`, `29/30`
    Section-3 Friction `-`, zero Section-2 contamination)."""
    tok_plus, tok_minus, tok_para = 900, 753, 108

    per_sites: list[dict[str, Any]] = []
    for mi, m in enumerate(fit_members):
        recs = [int(t) for t in m["recorded"]]
        plen = len(m["tokens"])
        target_tok = tok_plus if bool(m["correct"]) else tok_minus
        cand_steps = [r for r, tk in enumerate(recs) if r >= 30 and tk == target_tok]
        r_desc = cand_steps[0] if cand_steps else min(120, len(recs) - 1)
        paras_after = [r for r in range(r_desc + 5, len(recs)) if recs[r] == tok_para]
        start_f = paras_after[0] if paras_after else (r_desc + 60)
        frics = [r for r in range(start_f, len(recs)) if recs[r] == tok_minus]
        r_fric = frics[0] if frics else None
        per_sites.append(dict(
            id=m["id"], member_idx=mi, correct=bool(m["correct"]), prompt_len=plen,
            r_descent=r_desc, pos_descent=plen - 1 + r_desc, tok_at_descent=recs[r_desc],
            r_friction=r_fric, pos_friction=(plen - 1 + r_fric) if r_fric is not None else None,
        ))
    print(
        f"[xray] Verified Half-0 sites: tok_plus={tok_plus}, tok_minus={tok_minus}, "
        f"clean={sum(s['correct'] for s in per_sites)}/15, wrong={sum(not s['correct'] for s in per_sites)}/15, "
        f"sec3_friction={sum(s['pos_friction'] is not None for s in per_sites)}/30",
        flush=True,
    )
    return tok_plus, tok_minus, per_sites


def evaluate_gguf_on_120_panel(
    out_dir: Path,
    model_path: Path,
    arm_name: str,
    unseen_h1_cases: list[dict],
    cross90_cases: list[dict],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run native greedy generation across 30 Clean-60-v2 Unseen Half-1 + 90 Cross-Domain = 120 prompts."""
    h1_tagged = [dict(id=f"c60h1__{c['id']}", prompt=c["prompt"], max_tokens=768) for c in unseen_h1_cases]
    all_cases = h1_tagged + cross90_cases
    rdir, dt = run_observe_plain(out_dir, model_path, all_cases, f"panel120-{arm_name}")

    h1_texts: dict[str, str] = {}
    cross90_arm_cases: dict[str, dict[str, Any]] = {}
    for c in unseen_h1_cases:
        rj = json.loads((rdir / f"c60h1__{c['id']}" / "result.json").read_text())
        h1_texts[c["id"]] = rj["content"]
    for c in cross90_cases:
        cid = c["id"]
        rj = json.loads((rdir / cid / "result.json").read_text())
        cross90_arm_cases[cid] = dict(
            content=rj["content"],
            ended=bool(rj.get("ended", not rj.get("stopped_limit", False))),
            stopped_limit=bool(rj.get("stopped_limit", False)),
            steps=len(rj.get("steps", [])),
        )
    cleanup_temp(out_dir, f"panel120-{arm_name}")

    h1_exact = h1_climb_add = h1_sub_err = h1_ke_corrupt = 0
    h1_misses = []
    for c in unseen_h1_cases:
        cid = c["id"]
        g = classify_clean60_case(h1_texts[cid], c["expected"])
        h1_exact += int(g["complete_ok"])
        h1_climb_add += int(g["climb_add"])
        h1_sub_err += int(g["sub_err"])
        h1_ke_corrupt += int(g["ke_corrupt"])
        if not g["complete_ok"]:
            h1_misses.append(dict(id=cid, cohort_correct=c["cohort_correct"], expected=c["expected"], grade=g))

    h1_summary = dict(
        arm=arm_name,
        elapsed_s=dt,
        clean60_unseen_h1=dict(
            exact=h1_exact,
            total=len(unseen_h1_cases),
            sub_err=h1_sub_err,
            climb_add=h1_climb_add,
            ke_corrupt=h1_ke_corrupt,
            misses=h1_misses,
        ),
    )
    print(
        f"  [{arm_name}] Clean60-H1={h1_exact}/30 (sub={h1_sub_err}, climb_add={h1_climb_add}, ke_err={h1_ke_corrupt}) + 90 Cross-Domain captured [{dt}s]",
        flush=True,
    )
    return h1_summary, {"elapsed_s": dt, "cases": cross90_arm_cases}


def patch_scratch_gguf(
    scratch_gguf: Path,
    entries_by_name: dict[str, g4.TensorEntry],
    copy_from_donor: tuple[Path, set[str]] | None,
    custom_arrays_f32: dict[str, np.ndarray],
    prev_touched: set[str],
) -> set[str]:
    """Reset `prev_touched` tensors in `scratch_gguf` back to `ORIGINAL_MODEL`, then install
    `copy_from_donor` raw tensor bytes and `custom_arrays_f32` BF16-rounded arrays in-place (<0.4s)."""
    fd_orig = os.open(ORIGINAL_MODEL, os.O_RDONLY)
    fd_dst = os.open(scratch_gguf, os.O_RDWR)
    fd_don = os.open(copy_from_donor[0], os.O_RDONLY) if copy_from_donor is not None else None
    new_touched: set[str] = set()
    try:
        donor_names = copy_from_donor[1] if copy_from_donor is not None else set()
        to_reset = prev_touched - donor_names - set(custom_arrays_f32.keys())
        for tname in sorted(to_reset):
            e = entries_by_name[tname]
            orig_raw = os.pread(fd_orig, e.nbytes, e.offset_bytes)
            cur_raw = os.pread(fd_dst, e.nbytes, e.offset_bytes)
            g4._write_changed_pages(fd_dst, e.offset_bytes, cur_raw, orig_raw)

        if fd_don is not None:
            for tname in sorted(donor_names):
                if tname in custom_arrays_f32:
                    continue
                e = entries_by_name[tname]
                don_raw = os.pread(fd_don, e.nbytes, e.offset_bytes)
                cur_raw = os.pread(fd_dst, e.nbytes, e.offset_bytes)
                g4._write_changed_pages(fd_dst, e.offset_bytes, cur_raw, don_raw)
                new_touched.add(tname)

        for tname, arr32 in sorted(custom_arrays_f32.items()):
            e = entries_by_name[tname]
            assert e.native_type == "bf16", e.native_type
            u2, _ = g4._bf16_round_u2_numpy(np.ascontiguousarray(arr32, dtype=np.float32))
            raw_bytes = u2.tobytes(order="C")
            cur_raw = os.pread(fd_dst, e.nbytes, e.offset_bytes)
            g4._write_changed_pages(fd_dst, e.offset_bytes, cur_raw, raw_bytes)
            new_touched.add(tname)
        os.fsync(fd_dst)
    finally:
        os.close(fd_orig)
        os.close(fd_dst)
        if fd_don is not None:
            os.close(fd_don)
    return new_touched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor-run", default="layerwise-harmony-clean60-v6-69core-stock-zero-dz")
    ap.add_argument("--out", default="/workspace/xray_blockage_out")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    tensors = json.loads(TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(ARCH.read_text(encoding="utf-8"))
    decl_donor = json.loads(
        (ROOT / "studies/04-round-2-overlap/runs" / args.donor_run / "declaration.json").read_text(encoding="utf-8")
    )
    donor_cur = ROOT / "studies/04-round-2-overlap/runs" / args.donor_run / "working/current.gguf"
    donor_best = donor_cur if donor_cur.is_file() else (ROOT / "studies/04-round-2-overlap/runs" / args.donor_run / "working/best.gguf")
    assert donor_best.is_file(), f"Missing {donor_best}"

    members, index = exp.load_cohort(decl_donor)
    fit_members, unseen_members = exp.split_halves(members)
    order = list(exp.matrices(index["layers"]))

    cohort_raw = json.loads(COHORT.read_text(encoding="utf-8"))
    cohort_rows = cohort_raw["selected_60"] if isinstance(cohort_raw, dict) else cohort_raw
    cohort_by_id = {r["id"]: r for r in cohort_rows}
    unseen_h1_cases = [
        dict(
            id=m["id"],
            cohort_correct=bool(m["correct"]),
            prompt=cohort_by_id[m["id"]]["prompt"],
            max_tokens=768,
            expected={
                **cohort_by_id[m["id"]]["expected"],
                "descentGainJ": 10.0 * float(cohort_by_id[m["id"]]["parameters"]["m"]) * float(cohort_by_id[m["id"]]["parameters"]["drop"]),
            },
        )
        for m in unseen_members
    ]
    cross90_cases = json.loads((SHARED_DIR / "cross90_cases.json").read_text(encoding="utf-8"))
    p2_cases = [c for c in cross90_cases if c["id"].startswith("p2__")]

    print("[Step 1/4] Capturing Stock Faraday P2 (16 prompts: Tier A/B/C) token trajectories...", flush=True)
    rdir_p2, dt_p2 = run_observe_plain(out_dir, ORIGINAL_MODEL, p2_cases, "p2-stock-tokens")
    p2_raw_docs: dict[str, dict[str, Any]] = {}
    for c in p2_cases:
        cid = c["id"]
        p2_raw_docs[cid] = json.loads((rdir_p2 / cid / "result.json").read_text())
    cleanup_temp(out_dir, "p2-stock-tokens")

    tok_plus, tok_minus, half0_sites = find_operator_token_ids_from_half0(fit_members)

    tok_set = {tok_plus, tok_minus}
    for m in fit_members:
        tok_set.update(int(t) for t in m["tokens"])
        tok_set.update(int(t) for t in m["recorded"])

    p2_trace_specs: list[dict[str, Any]] = []
    for c in p2_cases:
        cid = c["id"]
        rj = p2_raw_docs[cid]
        p_toks = [int(t) for t in rj.get("tokens", [])]
        r_steps = rj.get("steps", [])
        r_toks = [int(s["selected"]) for s in r_steps if "selected" in s]
        if not p_toks or not r_toks:
            continue
        tok_set.update(p_toks)
        tok_set.update(r_toks)
        op_matches = [ri for ri, tk in enumerate(r_toks) if ri >= 35 and tk in (tok_plus, tok_minus)]
        r_op = op_matches[0] if op_matches else min(150, len(r_toks) - 1)
        tier = "A" if "p2a-" in cid else ("B" if "p2b-" in cid else "C")
        p2_trace_specs.append(dict(
            id=cid, tier=tier,
            prompt_tokens=p_toks, recorded_tokens=r_toks,
            r_op=r_op, pos_op=len(p_toks) - 1 + r_op, tok_emitted=r_toks[r_op],
            total_steps=len(r_toks),
        ))

    print(f"[Step 2/4] Running 35-layer & 315-subunit Capability-Signal vs Blockage X-Ray on Stock ({len(half0_sites)} Half-0 + {len(p2_trace_specs)} Faraday P2)...", flush=True)
    model = g4.Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, sorted(tok_set), device="cuda")
    w_tok_plus = model.rows("token_embd.weight", [tok_plus])[0].detach().clone()
    w_tok_minus = model.rows("token_embd.weight", [tok_minus])[0].detach().clone()
    out_norm_arr = g4._decode_gguf_tensor(model.model_path, model.entry_by_name["output_norm.weight"])
    out_norm_w = torch.from_numpy(out_norm_arr).to(device=model.device, dtype=torch.float32)

    h0_clean_desc, h0_wrong_desc, h0_fric = [], [], []
    wrong_head_raw_accum: dict[tuple[int, int], list[np.ndarray]] = {}
    wrong_ffn_raw_accum: dict[int, list[np.ndarray]] = {}
    for site in half0_sites:
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        tr_d = trace_single_position_315(
            model, full_seq, site["pos_descent"], site["prompt_len"],
            w_tok_plus, w_tok_minus, out_norm_w,
            return_raw_dirs=(not site["correct"]),
        )
        if site["correct"]:
            h0_clean_desc.append(tr_d)
        else:
            raw_h_vecs = tr_d.pop("head_raw_vecs")
            raw_f_vecs = tr_d.pop("ffn_raw_vecs")
            for l in range(model.layers):
                wrong_ffn_raw_accum.setdefault(l, []).append(raw_f_vecs[l])
                for hi in range(model.heads):
                    wrong_head_raw_accum.setdefault((l, hi), []).append(raw_h_vecs[l][hi])
            h0_wrong_desc.append(tr_d)
        if site["pos_friction"] is not None:
            tr_f = trace_single_position_315(
                model, full_seq, site["pos_friction"], site["prompt_len"],
                w_tok_plus, w_tok_minus, out_norm_w,
            )
            h0_fric.append(tr_f)

    p2_traces_by_tier: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}
    for ps in p2_trace_specs:
        full_seq = ps["prompt_tokens"] + ps["recorded_tokens"]
        tr_p2 = trace_single_position_315(
            model, full_seq, ps["pos_op"], len(ps["prompt_tokens"]),
            w_tok_plus, w_tok_minus, out_norm_w,
        )
        tr_p2["id"] = ps["id"]
        tr_p2["tok_emitted"] = ps["tok_emitted"]
        tr_p2["emitted_plus"] = bool(ps["tok_emitted"] == tok_plus)
        tr_p2["total_steps"] = ps["total_steps"]
        p2_traces_by_tier[ps["tier"]].append(tr_p2)

    def _mean_arr(items: list[dict], key: str) -> np.ndarray:
        return np.mean(np.array([it[key] for it in items], dtype=np.float64), axis=0)

    c_layer_curve = _mean_arr(h0_clean_desc, "layer_margins")
    w_layer_curve = _mean_arr(h0_wrong_desc, "layer_margins")
    f_layer_curve = _mean_arr(h0_fric, "layer_margins")

    c_head_mean = _mean_arr(h0_clean_desc, "head_scores")
    w_head_mean = _mean_arr(h0_wrong_desc, "head_scores")
    f_head_mean = _mean_arr(h0_fric, "head_scores")

    c_ffn_mean = _mean_arr(h0_clean_desc, "ffn_scores")
    w_ffn_mean = _mean_arr(h0_wrong_desc, "ffn_scores")
    f_ffn_mean = _mean_arr(h0_fric, "ffn_scores")

    c_pattn = _mean_arr(h0_clean_desc, "head_prompt_attn")
    w_pattn = _mean_arr(h0_wrong_desc, "head_prompt_attn")

    head_table = []
    for l in range(model.layers):
        bank = f"own_{l}" if l < model.keys_from else ("bank13_win512" if model.windowed[l] else "bank14_global")
        for hi in range(model.heads):
            cd = float(c_head_mean[l, hi])
            wd = float(w_head_mean[l, hi])
            fr = float(f_head_mean[l, hi])
            cap_polarity = cd - fr
            blocker_net = (-wd) - max(0.0, -fr)
            invocation_gap = cd - wd
            head_table.append(dict(
                layer=l, head=hi, bank=bank,
                clean_desc=round(cd, 5), wrong_desc=round(wd, 5), friction=round(fr, 5),
                cap_polarity_cd_minus_fr=round(cap_polarity, 5),
                invocation_gap_cd_minus_wd=round(invocation_gap, 5),
                active_blocker_score=round(blocker_net, 5),
                prompt_attn_clean=round(float(c_pattn[l, hi]), 4),
                prompt_attn_wrong=round(float(w_pattn[l, hi]), 4),
            ))

    ffn_table = [
        dict(
            layer=l,
            clean_desc=round(float(c_ffn_mean[l]), 5),
            wrong_desc=round(float(w_ffn_mean[l]), 5),
            friction=round(float(f_ffn_mean[l]), 5),
            cap_polarity_cd_minus_fr=round(float(c_ffn_mean[l] - f_ffn_mean[l]), 5),
            active_blocker_score=round(float((-w_ffn_mean[l]) - max(0.0, -f_ffn_mean[l])), 5),
        )
        for l in range(model.layers)
    ]

    top_cap_heads = sorted(head_table, key=lambda r: r["cap_polarity_cd_minus_fr"], reverse=True)[:15]
    top_blocker_heads = sorted(
        [r for r in head_table if r["layer"] >= 15 and r["wrong_desc"] < 0.0],
        key=lambda r: r["active_blocker_score"],
        reverse=True,
    )[:12]
    top_invoc_gap_heads = sorted(head_table, key=lambda r: r["invocation_gap_cd_minus_wd"], reverse=True)[:15]
    top_blocker_late_ffns = sorted(
        [r for r in ffn_table if r["layer"] >= 27 and r["wrong_desc"] < 0.0 and r["active_blocker_score"] > 0.0],
        key=lambda r: r["active_blocker_score"],
        reverse=True,
    )[:4]

    print("  [X-Ray Top 6 Capability Heads]:", [(r["layer"], r["head"], r["bank"], r["clean_desc"], r["wrong_desc"], r["friction"]) for r in top_cap_heads[:6]], flush=True)
    print("  [X-Ray Top 6 Blocker Heads l>=15]:", [(r["layer"], r["head"], r["bank"], r["wrong_desc"], r["friction"], r["active_blocker_score"]) for r in top_blocker_heads[:6]], flush=True)
    print("  [X-Ray Top Blocker Late FFNs l>=27]:", [(r["layer"], r["wrong_desc"], r["friction"], r["active_blocker_score"]) for r in top_blocker_late_ffns], flush=True)

    def _build_blocker_projected_wo(min_layer: int, top_k: int = 6) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        chosen = [r for r in top_blocker_heads if r["layer"] >= min_layer and r["active_blocker_score"] > 0.0][:top_k]
        by_layer: dict[int, list[dict[str, Any]]] = {}
        for r in chosen:
            by_layer.setdefault(int(r["layer"]), []).append(r)
        out_wo: dict[str, np.ndarray] = {}
        meta_used: list[dict[str, Any]] = []
        for l, h_list in by_layer.items():
            tname = f"blk.{l}.attn_output.weight"
            wo_np = model.w(tname).detach().cpu().numpy().astype(np.float64).copy()
            n_hd = model.head_width(l)
            for r in h_list:
                hi = int(r["head"])
                vecs = np.stack(wrong_head_raw_accum[(l, hi)], axis=0).astype(np.float64)
                mean_v = vecs.mean(axis=0)
                nrm = float(np.linalg.norm(mean_v))
                if nrm > 1e-12:
                    u = mean_v / nrm
                    sl = slice(hi * n_hd, (hi + 1) * n_hd)
                    wo_slice = wo_np[:, sl]
                    wo_np[:, sl] = wo_slice - np.outer(u, u @ wo_slice)
                    meta_used.append(dict(layer=l, head=hi, bank=r["bank"], wrong_desc=r["wrong_desc"], blocker_score=r["active_blocker_score"]))
            out_wo[tname] = wo_np.astype(np.float32)
        return out_wo, meta_used

    def _build_blocker_projected_late_ffn() -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        out_ffn: dict[str, np.ndarray] = {}
        meta_used: list[dict[str, Any]] = []
        for r in top_blocker_late_ffns:
            l = int(r["layer"])
            tname = f"blk.{l}.ffn_down.weight"
            wd_np = model.w(tname).detach().cpu().numpy().astype(np.float64).copy()
            vecs = np.stack(wrong_ffn_raw_accum[l], axis=0).astype(np.float64)
            mean_v = vecs.mean(axis=0)
            nrm = float(np.linalg.norm(mean_v))
            if nrm > 1e-12:
                u = mean_v / nrm
                wd_np = wd_np - np.outer(u, u @ wd_np)
                out_ffn[tname] = wd_np.astype(np.float32)
                meta_used.append(dict(layer=l, wrong_desc=r["wrong_desc"], blocker_score=r["active_blocker_score"]))
        return out_ffn, meta_used

    blocker_wo_15plus, blocker_meta_15plus = _build_blocker_projected_wo(15, top_k=6)
    blocker_wo_20plus, blocker_meta_20plus = _build_blocker_projected_wo(20, top_k=6)
    blocker_ffn_27plus, blocker_ffn_meta = _build_blocker_projected_late_ffn()

    entries_by_name = dict(model.entry_by_name)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    p2_tier_summary = {}
    cap_top5_coords = [(r["layer"], r["head"]) for r in top_cap_heads[:5]]
    blk_top5_coords = [(r["layer"], r["head"]) for r in top_blocker_heads[:5]]
    for tier_k, t_list in p2_traces_by_tier.items():
        if not t_list:
            continue
        p2_tier_summary[tier_k] = dict(
            count=len(t_list),
            mean_steps_since_prompt=round(float(np.mean([x["steps_since_prompt"] for x in t_list])), 1),
            max_pos=int(max(x["pos"] for x in t_list)),
            frac_prompt_fully_in_window512=round(float(np.mean([float(x["prompt_fully_in_window512"]) for x in t_list])), 3),
            mean_prompt_tokens_in_window512=round(float(np.mean([x["prompt_tokens_in_window512"] for x in t_list])), 1),
            mean_final_logit_margin=round(float(np.mean([x["final_logit_margin"] for x in t_list])), 4),
            mean_layer_margins=[round(float(v), 4) for v in _mean_arr(t_list, "layer_margins")],
            top5_cap_heads_sum=round(float(np.mean([sum(x["head_scores"][l][h] for l, h in cap_top5_coords) for x in t_list])), 4),
            top5_blk_heads_sum=round(float(np.mean([sum(x["head_scores"][l][h] for l, h in blk_top5_coords) for x in t_list])), 4),
            top5_cap_heads_prompt_attn=round(float(np.mean([np.mean([x["head_prompt_attn"][l][h] for l, h in cap_top5_coords]) for x in t_list])), 4),
            per_case=[
                dict(
                    id=x["id"], emitted_plus=x["emitted_plus"], pos=x["pos"], total_steps=x["total_steps"],
                    steps_since_prompt=x["steps_since_prompt"],
                    in_win512=x["prompt_fully_in_window512"],
                    prompt_toks_in_win512=x["prompt_tokens_in_window512"],
                    final_margin=round(x["final_logit_margin"], 4),
                    l19_margin=x["layer_margins"][19],
                    l26_margin=x["layer_margins"][26],
                    l34_margin=x["layer_margins"][34],
                    cap5_sum=round(sum(x["head_scores"][l][h] for l, h in cap_top5_coords), 4),
                    blk5_sum=round(sum(x["head_scores"][l][h] for l, h in blk_top5_coords), 4),
                )
                for x in t_list
            ],
        )

    print("\n[Step 3/4] Running 5 Surgical Counterfactual BF16 GGUF Interventions on 120-Prompt Panel...", flush=True)
    scratch_gguf = Path("/workspace/scratch_xray_cand.gguf")
    shutil.copy2(ORIGINAL_MODEL, scratch_gguf)
    touched: set[str] = set()

    arm_clean60_h1: dict[str, Any] = {}
    cross90_arms: dict[str, Any] = {}
    if (SAMECARD_CACHE / "cross90_samecard_stock.json").is_file():
        cross90_arms["samecard_stock"] = json.loads((SAMECARD_CACHE / "cross90_samecard_stock.json").read_text())

    try:
        # Arm A: 13..19 O + 13..26 F (drop 0..12 KE_i layers, drop 27..34, drop 20..34 opposing Late O):
        arm_a_set = {f"blk.{l}.attn_output.weight" for l in range(13, 20)} | {f"blk.{l}.ffn_down.weight" for l in range(13, 27)}
        touched = patch_scratch_gguf(scratch_gguf, entries_by_name, (donor_best, arm_a_set), {}, touched)
        h1_a, c90_a = evaluate_gguf_on_120_panel(out_dir, scratch_gguf, "armA_13to19O_13to26F_noEarly_noLateO", unseen_h1_cases, cross90_cases)
        arm_clean60_h1["armA_13to19O_13to26F_noEarly_noLateO"] = h1_a
        cross90_arms["armA_13to19O_13to26F_noEarly_noLateO"] = c90_a

        # Arm B: ONLY the 7 attention-output routing matrices 13a..19a (ZERO FFNs edited anywhere!):
        arm_b_set = {f"blk.{l}.attn_output.weight" for l in range(13, 20)}
        touched = patch_scratch_gguf(scratch_gguf, entries_by_name, (donor_best, arm_b_set), {}, touched)
        h1_b, c90_b = evaluate_gguf_on_120_panel(out_dir, scratch_gguf, "armB_only_7matrices_13to19O_zeroFFN", unseen_h1_cases, cross90_cases)
        arm_clean60_h1["armB_only_7matrices_13to19O_zeroFFN"] = h1_b
        cross90_arms["armB_only_7matrices_13to19O_zeroFFN"] = c90_b

        # Arm C: 100% Pure Stock + Half-0 Blocker Attention-Head Directions Projected Out (ZERO external push!):
        touched = patch_scratch_gguf(scratch_gguf, entries_by_name, None, blocker_wo_15plus, touched)
        h1_c, c90_c = evaluate_gguf_on_120_panel(out_dir, scratch_gguf, "armC_pure_stock_minus_half0_head_blockers", unseen_h1_cases, cross90_cases)
        arm_clean60_h1["armC_pure_stock_minus_half0_head_blockers"] = h1_c
        cross90_arms["armC_pure_stock_minus_half0_head_blockers"] = c90_c

        # Arm D: 7 routing matrices 13a..19a O + Downstream (20..34) Half-0 Blocker Head Removal (ZERO FFNs!):
        touched = patch_scratch_gguf(scratch_gguf, entries_by_name, (donor_best, arm_b_set), blocker_wo_20plus, touched)
        h1_d, c90_d = evaluate_gguf_on_120_panel(out_dir, scratch_gguf, "armD_13to19O_plus_late_blocker_removal", unseen_h1_cases, cross90_cases)
        arm_clean60_h1["armD_13to19O_plus_late_blocker_removal"] = h1_d
        cross90_arms["armD_13to19O_plus_late_blocker_removal"] = c90_d

        # Arm E: 100% Pure Stock + BOTH Half-0 Blocker Attention Heads (l>=15) AND Late-FFN Readout Blockers (l>=27) Removed!
        combined_pure_blockers = {**blocker_wo_15plus, **blocker_ffn_27plus}
        touched = patch_scratch_gguf(scratch_gguf, entries_by_name, None, combined_pure_blockers, touched)
        h1_e, c90_e = evaluate_gguf_on_120_panel(out_dir, scratch_gguf, "armE_pure_stock_minus_head_and_lateFFN_blockers", unseen_h1_cases, cross90_cases)
        arm_clean60_h1["armE_pure_stock_minus_head_and_lateFFN_blockers"] = h1_e
        cross90_arms["armE_pure_stock_minus_head_and_lateFFN_blockers"] = c90_e
    finally:
        scratch_gguf.unlink(missing_ok=True)

    print("[Step 4/4] Saving X-Ray & 5-Arm Counterfactual Unblocking JSONs...", flush=True)
    report = dict(
        donor_run=args.donor_run,
        total_seconds=round(time.monotonic() - t_start, 2),
        operator_token_ids=dict(tok_plus=tok_plus, tok_minus=tok_minus),
        half0_layer_logit_margin_curves=dict(
            clean_descent=[round(float(v), 5) for v in c_layer_curve],
            wrong_descent=[round(float(v), 5) for v in w_layer_curve],
            friction_minus=[round(float(v), 5) for v in f_layer_curve],
        ),
        top15_capability_heads=top_cap_heads,
        top12_blocker_heads_l15plus=top_blocker_heads,
        top15_invocation_gap_heads=top_invoc_gap_heads,
        top_blocker_late_ffns_l27plus=top_blocker_late_ffns,
        ffn_35_polarity_and_blocker_table=ffn_table,
        faraday_p2_tier_xray=p2_tier_summary,
        blocker_projections_used=dict(
            armC_heads_l15plus=blocker_meta_15plus,
            armD_heads_l20plus=blocker_meta_20plus,
            armE_late_ffns_l27plus=blocker_ffn_meta,
        ),
        counterfactual_clean60_unseen_h1=arm_clean60_h1,
    )
    save(out_dir / "xray_blockage_results.json", report)
    save(out_dir / "xray_cross90_responses.json", cross90_arms)
    print(f"[DONE] Saved xray_blockage_results.json & xray_cross90_responses.json in {report['total_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
