#!/usr/bin/env python3
"""Stage 3B — Sealed Out-of-Sample Bidirectional Double Dissociation on Unseen Half 1 & Physics.

All directions AND step scales are frozen strictly from Fit Half 0 (`step3b_half0_calibration.json`,
`step3b_half0_rel_op_calibration.json`, `step3b_half0_prefork_op_calibration.json`) with ZERO Half-1 tuning
and ZERO disk `.gguf` writes (100% RAM `memfd`):

  - `Set 1: dir_time_q`   (`alpha = 0.06`, `blk.{15,18,23,30,32,33,34}.attn_q.weight` temporal head slices, 7 tensors)
  - `Set 2: dir_time_tag` (`alpha = 0.05`, `blk.{24,25,26,27}.{attn_output,ffn_down}.weight` post-execution state-tag contrast, 8 tensors)
  - `Set 3: dir_op_prefork` (`alpha = 0.02`, `blk.{2,5,6,7,13,19,20,21}.{attn_output,ffn_down}` pre-deduction Move-3 fork, 10 tensors)

Pairwise tensor overlap across Set 1, Set 2, Set 3 is STRICTLY ZERO (`7 + 8 + 10 = 25` distinct BF16 matrices,
`0` PLE tensors, `0` embedding/unembedding `W_tok` tensors).

Evaluates 7 states (`stock`, `plus_time_q`, `minus_time_q`, `plus_time_tag`, `plus_op_prefork`, `minus_op_prefork`, `joint_plus`) on:
  A. Strictly Unseen Half 1 (`n=24` across `runners, volumes, vessels`) in full free generation from token 0 (`2x2` + paired flips + polarity split).
  B. 100% Identical-Token Computational Traces on Unseen Half 1 (`0a == 0.0` control + all 3 internal observables `Q_time_q`, `Q_time_tag`, `Q_op_prefork`).
  C. Unseen Physics (`Faraday P2 Tier A`, `n=8` novel-number physics problems) for cross-domain primitive specificity.
"""
from __future__ import annotations

import fcntl
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, _bf16_round_u2_numpy, apply_rope, rms_norm

OUT_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
Stage1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(Stage1B_DIR))
from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import (
    copy_stock_to_memfd,
    locate_events_v2,
    run_panel_on_model,
    summarize_2x2,
    write_tensors_to_memfd,
)
from step3b_fit_half0_prefork_op import PREFORK_SPECS, find_m3_fork_rel
from run_stage1b2_ple_mask_p2 import parse_physics_full

ALPHA_TIME_Q = 0.06
ALPHA_TIME_TAG = 0.05
ALPHA_OP_PREFORK = 0.02


def paired_flips_vs_stock(stock_recs: list[dict[str, Any]], arm_recs: list[dict[str, Any]]) -> dict[str, Any]:
    s_by = {r["id"]: r for r in stock_recs}
    a_by = {r["id"]: r for r in arm_recs}
    op_gain = op_loss = op_same = 0
    tm_gain = tm_loss = tm_same = 0
    ord_identical_count = 0
    polarity_live = {"YES_target": {"live": 0, "stale": 0}, "NO_target": {"live": 0, "stale": 0}}

    for cid, sr in s_by.items():
        ar = a_by[cid]
        so, ao = bool(sr["scores"]["op_ok"]), bool(ar["scores"]["op_ok"])
        if (not so) and ao:
            op_gain += 1
        elif so and (not ao):
            op_loss += 1
        else:
            op_same += 1

        st, at = sr["scores"]["time_live"], ar["scores"]["time_live"]
        if st is False and at is True:
            tm_gain += 1
        elif st is True and at is False:
            tm_loss += 1
        elif st == at:
            tm_same += 1

        if sr["scores"]["got_ord"] and ar["scores"]["got_ord"]:
            if [x.lower() for x in sr["scores"]["got_ord"]] == [x.lower() for x in ar["scores"]["got_ord"]]:
                ord_identical_count += 1

        pol_key = "YES_target" if ar["truth"]["verdict_live"] == "YES" else "NO_target"
        if at is True:
            polarity_live[pol_key]["live"] += 1
        elif at is False:
            polarity_live[pol_key]["stale"] += 1

    return {
        "op_flips": {"repaired_0to1": op_gain, "broken_1to0": op_loss, "unchanged": op_same, "net": op_gain - op_loss},
        "time_flips": {"repaired_0to1": tm_gain, "broken_1to0": tm_loss, "unchanged": tm_same, "net": tm_gain - tm_loss},
        "exact_order_tuple_unchanged_of_24": ord_identical_count,
        "polarity_breakdown": polarity_live,
    }


def eval_physics_tier_a(
    tier_a_panel: list[dict[str, Any]],
    model_arg: str,
    pass_fds: tuple[int, ...],
    env: dict[str, str],
    tag: str,
) -> dict[str, Any]:
    wdir = Path(f"/tmp/stage3b-phys-{tag}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    cases = [{"id": e["config"]["id"], "prompt": e["arms"]["base"]["prompt"], "max_tokens": 1280} for e in tier_a_panel]
    cf = wdir / "cases.json"
    cf.write_text(json.dumps(cases))
    out_raw = wdir / "raw"

    cmd = [str(RECORDER), model_arg, str(out_raw), str(cf), str(LIB_DIR), "plain"]
    with (wdir / "stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        raise RuntimeError(f"Physics Tier-A eval failed on {tag}: rc={rc}")

    exact = sub_err = climb_add = req_ok = verd_consistent = ended_n = 0
    for e in tier_a_panel:
        pid = e["config"]["id"]
        r = json.loads((out_raw / f"{pid}/result.json").read_text())
        ps = parse_physics_full(r["content"])
        tr = e["arms"]["base"]["truth"]
        ended_n += int(bool(r["ended"]))
        ex = (
            ps["avail"] is not None and abs(ps["avail"] - tr["avail"]) < 1e-3
            and ps["req"] is not None and abs(ps["req"] - tr["req"]) < 1e-3
            and ps["verdict"] == tr["verdict"] and bool(r["ended"])
        )
        su = (ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3)
        ca = (ps["avail"] is not None and tr["req"] > 0 and abs(ps["avail"] - (tr["avail"] + tr["req"])) < 1e-3)
        rq = (ps["req"] is not None and abs(ps["req"] - tr["req"]) < 1e-3)
        if ps["avail"] is not None and ps["req"] is not None and ps["verdict"] in ("YES", "NO"):
            exp_v = "YES" if ps["avail"] >= ps["req"] - 1e-6 else "NO"
            verd_consistent += int(ps["verdict"] == exp_v)
        exact += int(ex)
        sub_err += int(su)
        climb_add += int(ca)
        req_ok += int(rq)
    shutil.rmtree(wdir, ignore_errors=True)
    return {
        "n": len(tier_a_panel), "ended": ended_n, "exact": exact,
        "sub_err": sub_err, "climb_add_err": climb_add, "req_exact": req_ok, "verdict_consistent_with_own_energy": verd_consistent,
    }


def measure_identical_token_3way_traces(
    model: Gemma4TraceModel,
    fit_h0_recs: list[dict[str, Any]],
    half1_recs: list[dict[str, Any]],
    selected_time_heads: list[dict[str, Any]],
    arm_overrides_cpu: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    """Measure all 3 internal primitive coordinates on IDENTICAL Stock Half-1 token sequences (`0a == 0.0`!)."""
    heads_by_l: dict[int, list[int]] = {}
    for h in selected_time_heads:
        heads_by_l.setdefault(int(h["layer"]), []).append(int(h["head"]))
    op_tag_layers = (24, 25, 26, 27)
    pf_set = set(PREFORK_SPECS)

    # First extract Half-0 pre-deduction fork axes `axis_pf[mkey]` strictly from Stock Half 0 (`0` Half-1 labels!)
    h0_valid = [r for r in fit_h0_recs if r["scores"]["ended"] and r["t_m3_fork"] >= 0]
    h0_0a = []
    h0_pf_turns = {f"{l}{k}": [] for l, k in PREFORK_SPECS}
    with torch.no_grad():
        for rec in h0_valid:
            toks = rec["full_seq"]
            L = len(toks)
            pos_f = rec["p_len"] - 1 + rec["t_m3_fork"]
            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            kc = {}
            for l in range(model.layers):
                if l < model.keys_from:
                    kc[l] = model.keys(l, x, L)
                k, v = kc[model.keys_of(l)]
                a = x + model.attention(l, x, L, k, v)
                b = a + model.feed_forward(l, a)
                if l == 0:
                    ui = x[pos_f].double() / x[pos_f].double().norm().clamp_min(1e-12)
                    uo = a[pos_f].double() / a[pos_f].double().norm().clamp_min(1e-12)
                    h0_0a.append((uo - ui).cpu().numpy())
                if (l, "a") in pf_set:
                    ui = x[pos_f].double() / x[pos_f].double().norm().clamp_min(1e-12)
                    uo = a[pos_f].double() / a[pos_f].double().norm().clamp_min(1e-12)
                    h0_pf_turns[f"{l}a"].append((uo - ui).cpu().numpy())
                if (l, "f") in pf_set:
                    ui = a[pos_f].double() / a[pos_f].double().norm().clamp_min(1e-12)
                    uo = b[pos_f].double() / b[pos_f].double().norm().clamp_min(1e-12)
                    h0_pf_turns[f"{l}f"].append((uo - ui).cpu().numpy())
                c = b + model.third(l, b, per[:, l])
                x = c * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c

    X0_h0 = np.asarray(h0_0a)
    X0c_h0 = X0_h0 - X0_h0.mean(0, keepdims=True)
    cov0_h0 = (X0c_h0.T @ X0c_h0) / float(len(h0_valid))
    lam0_h0 = float(np.trace(cov0_h0)) / 1536.0
    P_perp_h0 = lam0_h0 * np.linalg.inv(cov0_h0 + max(lam0_h0, 1e-18) * np.eye(1536))
    ok_h0 = [i for i, r in enumerate(h0_valid) if r["scores"]["op_ok"]]
    er_h0 = [i for i, r in enumerate(h0_valid) if not r["scores"]["op_ok"]]
    pf_unit_axes: dict[str, np.ndarray] = {}
    for mk, t_list in h0_pf_turns.items():
        arr = np.asarray(t_list) @ P_perp_h0
        ax = arr[ok_h0].mean(0) - arr[er_h0].mean(0)
        pf_unit_axes[mk] = ax / max(float(np.linalg.norm(ax)), 1e-12)

    # Now evaluate all 7 states on Unseen Half-1 identical tokens!
    results_by_arm: dict[str, Any] = {}
    t0a_stock_ref = None

    with torch.no_grad():
        for arm_name, ov_cpu in arm_overrides_cpu.items():
            ov = ov_cpu if ov_cpu else None
            t0a_check = []
            q_time_q_vals = []
            q_time_tag_vals = []
            q_op_pf_vals = []

            for rec in half1_recs:
                toks = rec["full_seq"]
                L = len(toks)
                p0 = rec["p_len"] - 1
                ev = rec["events"]
                q_pos = p0 + ev["op4"]
                pos_f = p0 + rec["t_m3_fork"]
                ev_23 = [p0 + ev["op2"], p0 + ev["op3"]]
                sp2_pos = [p0 + s for s in ev["span_op2"] if p0 + s < q_pos]
                sp3_pos = [p0 + s for s in (ev["span_op3"] + ev["span_final_order"]) if p0 + s < q_pos]

                x = model.rows("token_embd.weight", toks, ov) * math.sqrt(model.width)
                per = model.per_layer_input(x, toks, ov)
                kc = {}
                seq_hd = []
                seq_pf = []
                seq_tag = []

                for l in range(model.layers):
                    if l < model.keys_from:
                        kc[l] = model.keys(l, x, L, ov)
                    k, v = kc[model.keys_of(l)]
                    p = f"blk.{l}"
                    n = model.head_width(l)
                    cos_r, sin_r = model.rotation(l, L)
                    h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight", ov), model.norm_eps)
                    q_proj = F.linear(h_an, model.w(f"{p}.attn_q.weight", ov)).view(L, model.heads, n)
                    q = apply_rope(rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight", ov), model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                    scores = torch.einsum("thd,sd->hts", q, k).masked_fill(model.causal_mask(l, L)[None, :, :], float("-inf"))
                    probs = torch.softmax(scores, dim=-1)
                    mixed = torch.einsum("hts,sd->thd", probs, v).reshape(L, model.heads * n)
                    a = x + rms_norm(F.linear(mixed, model.w(f"{p}.attn_output.weight", ov)), model.w(f"{p}.post_attention_norm.weight", ov), model.norm_eps)

                    if l == 0:
                        ui = x[ev_23].double() / torch.linalg.vector_norm(x[ev_23].double(), dim=-1, keepdim=True).clamp_min(1e-12)
                        uo = a[ev_23].double() / torch.linalg.vector_norm(a[ev_23].double(), dim=-1, keepdim=True).clamp_min(1e-12)
                        t0a_check.append((uo - ui).cpu().numpy())

                    if l in heads_by_l and sp2_pos and sp3_pos:
                        pq = probs[:, q_pos, :].double().cpu().numpy()
                        for h_idx in heads_by_l[l]:
                            seq_hd.append(float(pq[h_idx, sp3_pos].sum() - pq[h_idx, sp2_pos].sum()))

                    b = a + model.feed_forward(l, a, ov)

                    if (l, "a") in pf_set:
                        ui = x[pos_f].double() / x[pos_f].double().norm().clamp_min(1e-12)
                        uo = a[pos_f].double() / a[pos_f].double().norm().clamp_min(1e-12)
                        tp = ((uo - ui).cpu().numpy() @ P_perp_h0)
                        seq_pf.append(float(np.dot(tp, pf_unit_axes[f"{l}a"])))
                    if (l, "f") in pf_set:
                        ui = a[pos_f].double() / a[pos_f].double().norm().clamp_min(1e-12)
                        uo = b[pos_f].double() / b[pos_f].double().norm().clamp_min(1e-12)
                        tp = ((uo - ui).cpu().numpy() @ P_perp_h0)
                        seq_pf.append(float(np.dot(tp, pf_unit_axes[f"{l}f"])))

                    if l in op_tag_layers:
                        for hin, hout in ((x, a), (a, b)):
                            hi = hin[ev_23].double()
                            ho = hout[ev_23].double()
                            ui = hi / torch.linalg.vector_norm(hi, dim=-1, keepdim=True).clamp_min(1e-12)
                            uo = ho / torch.linalg.vector_norm(ho, dim=-1, keepdim=True).clamp_min(1e-12)
                            t23 = ((uo - ui).cpu().numpy() @ P_perp_h0)
                            u2, u3 = t23[0], t23[1]
                            seq_tag.append(float(-np.dot(u2, u3) / max(np.linalg.norm(u2) * np.linalg.norm(u3), 1e-12)))

                    c_out = b + model.third(l, b, per[:, l], ov)
                    x = c_out * model.w(f"blk.{l}.layer_output_scale.weight", ov) if l < model.layers - 1 else c_out

                q_time_q_vals.append(float(np.mean(seq_hd)))
                q_time_tag_vals.append(float(np.mean(seq_tag)))
                q_op_pf_vals.append(float(np.mean(seq_pf)))

            t0a_arr = np.concatenate(t0a_check, axis=0)
            if arm_name == "stock":
                t0a_stock_ref = t0a_arr.copy()
                max_0a = 0.0
            else:
                max_0a = float(np.max(np.abs(t0a_arr - t0a_stock_ref)))

            results_by_arm[arm_name] = {
                "control_0a_max_abs_diff": max_0a,
                "Q_time_query_live_minus_stale_attn": round(float(np.mean(q_time_q_vals)), 5),
                "Q_time_tag_L24_27_neg_cos_op2_op3": round(float(np.mean(q_time_tag_vals)), 5),
                "Q_op_prefork_projection_along_H0_axis": round(float(np.mean(q_op_pf_vals)), 5),
            }
            print(
                f"  [Identical-Token H1] {arm_name:16s} | 0a={max_0a:.2e} | "
                f"Q_time_q={results_by_arm[arm_name]['Q_time_query_live_minus_stale_attn']:+.5f} | "
                f"Q_time_tag={results_by_arm[arm_name]['Q_time_tag_L24_27_neg_cos_op2_op3']:+.5f} | "
                f"Q_op_pf={results_by_arm[arm_name]['Q_op_prefork_projection_along_H0_axis']:+.5f}",
                flush=True,
            )

    return results_by_arm


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    panel = build_bystander_48_panel()
    half1_cases = [c for c in panel if c["half"] == 1]

    saved_s48 = json.loads((OUT_DIR / "step3b_stock_48.json").read_text())
    fit_h0_recs, stock_h1_recs = [], []
    active_toks: set[int] = set()
    for r in saved_s48["records"]:
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        r["p_len"] = len(p_toks)
        r["events"] = locate_events_v2(vocab, r["gen_toks"], r)
        r["t_m3_fork"] = find_m3_fork_rel(vocab, r["gen_toks"])
        r["full_seq"] = p_toks + r["gen_toks"][:-1]
        active_toks.update(r["full_seq"])
        (fit_h0_recs if r["half"] == 0 else stock_h1_recs).append(r)

    z_main = np.load(OUT_DIR / "step3b_half0_directions.npz")
    z_tag = np.load(OUT_DIR / "step3b_half0_rel_op.npz")
    z_pf = np.load(OUT_DIR / "step3b_half0_prefork_op.npz")

    dir_time_q = {k[len("time__"):]: z_main[k].astype(np.float32) for k in z_main.files if k.startswith("time__")}
    dir_time_tag = {k[len("op__"):]: z_tag[k].astype(np.float32) for k in z_tag.files if k.startswith("op__")}
    dir_op_pf = {k[len("op__"):]: z_pf[k].astype(np.float32) for k in z_pf.files if k.startswith("op__")}

    # Strict pairwise disjointness assertion across all 3 primitive tensor sets!
    assert set(dir_time_q).isdisjoint(set(dir_time_tag))
    assert set(dir_time_q).isdisjoint(set(dir_op_pf))
    assert set(dir_time_tag).isdisjoint(set(dir_op_pf))

    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
    all_edit_names = sorted(set(dir_time_q) | set(dir_time_tag) | set(dir_op_pf))
    base_f32 = {}
    for nm in all_edit_names:
        spec = tensors_meta[nm]
        shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1)
        mm = np.memmap(ORIGINAL_MODEL, dtype="<u2", mode="r", offset=int(spec["offset_bytes"]), shape=shape)
        base_f32[nm] = (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()

    p2_proto = json.loads((P2_DIR / "protocol.json").read_text())
    tier_a_panel = [e for e in p2_proto["panel"] if e["config"]["tier"] == "A"]

    arms_spec = [
        ("plus_time_q",      {k: (+ALPHA_TIME_Q * v) for k, v in dir_time_q.items()}),
        ("minus_time_q",     {k: (-ALPHA_TIME_Q * v) for k, v in dir_time_q.items()}),
        ("plus_time_tag",    {k: (+ALPHA_TIME_TAG * v) for k, v in dir_time_tag.items()}),
        ("plus_op_prefork",  {k: (+ALPHA_OP_PREFORK * v) for k, v in dir_op_pf.items()}),
        ("minus_op_prefork", {k: (-ALPHA_OP_PREFORK * v) for k, v in dir_op_pf.items()}),
        ("joint_plus", {
            **{k: (+ALPHA_TIME_Q * v) for k, v in dir_time_q.items()},
            **{k: (+ALPHA_TIME_TAG * v) for k, v in dir_time_tag.items()},
            **{k: (+ALPHA_OP_PREFORK * v) for k, v in dir_op_pf.items()},
        }),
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

    behavioral_h1: dict[str, Any] = {
        "stock": {
            "write": {"tensors_written": 0, "changed_bf16_values": 0, "dw_over_w_pct": {}},
            "half1": saved_s48["summary_half1"],
            "paired_vs_stock": paired_flips_vs_stock(stock_h1_recs, stock_h1_recs),
        }
    }
    physics_tier_a: dict[str, Any] = {
        "stock_archived": {"n": 8, "ended": 8, "exact": 4, "sub_err": 4, "climb_add_err": 0, "req_exact": 8, "verdict_consistent_with_own_energy": 8}
    }
    raw_arm_records: dict[str, list[dict[str, Any]]] = {}

    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()
        try:
            for arm_name, d_map in arms_spec:
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                recs = run_panel_on_model(half1_cases, mem_arg, (mem_fd,), env, f"h1-{arm_name}", max_tokens=1536)
                sm = summarize_2x2(recs)
                flips = paired_flips_vs_stock(stock_h1_recs, recs)
                behavioral_h1[arm_name] = {"write": w_info, "half1": sm, "paired_vs_stock": flips}
                raw_arm_records[arm_name] = recs
                print(
                    f"[Unseen H1] {arm_name:16s} | Exact={sm['task_exact']:2d}/24 | "
                    f"M_op={sm['M_op_ok']:2d}/24 (net={flips['op_flips']['net']:+d}, bug={sm['op_unshifted_bug']:2d}) | "
                    f"M_time={sm['M_time_live']:2d}/{sm['M_time_denom']:2d} (net={flips['time_flips']['net']:+d}, stale={sm['time_stale_op2']:2d}) | "
                    f"2x2={sm['cells_2x2']}",
                    flush=True,
                )

                phys = eval_physics_tier_a(tier_a_panel, mem_arg, (mem_fd,), env, arm_name)
                physics_tier_a[arm_name] = phys
                print(
                    f"  [Physics Tier-A] {arm_name:16s} -> exact={phys['exact']}/8, sub_err={phys['sub_err']}/8, "
                    f"climb_add={phys['climb_add_err']}/8, verd_consistent={phys['verdict_consistent_with_own_energy']}/8",
                    flush=True,
                )
        finally:
            os.close(mem_fd)

        # Identical-token 3-way trace dissection on Unseen Half 1!
        sel_heads = []
        for nm, arr in dir_time_q.items():
            l = int(nm.split(".")[1])
            nhw = 256 if architecture["windowed"][l] else 512
            for h in range(8):
                if np.any(arr[h * nhw : (h + 1) * nhw] != 0):
                    sel_heads.append({"layer": l, "head": h})

        arm_overrides_cpu: dict[str, dict[str, torch.Tensor]] = {"stock": {}}
        for arm_name, d_map in arms_spec:
            ov_d = {}
            for nm, d_arr in d_map.items():
                _, dec1 = _bf16_round_u2_numpy((base_f32[nm].astype(np.float64) + d_arr.astype(np.float64)).astype("<f4"))
                ov_d[nm] = torch.from_numpy(dec1).to(dtype=torch.bfloat16)
            arm_overrides_cpu[arm_name] = ov_d

        h1_valid = [
            r for r in stock_h1_recs
            if min(r["events"]["op1"], r["events"]["op2"], r["events"]["op3"], r["events"]["op4"]) >= 0
            and r["t_m3_fork"] >= 0
            and len(r["events"]["span_op2"]) > 0
            and len(r["events"]["span_op3"] + r["events"]["span_final_order"]) > 0
        ]
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")
        trace_h1 = measure_identical_token_3way_traces(model, fit_h0_recs, h1_valid, sel_heads, arm_overrides_cpu)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out_payload = {
        "calibrated_scales_from_half0": {
            "alpha_time_q": ALPHA_TIME_Q,
            "alpha_time_tag": ALPHA_TIME_TAG,
            "alpha_op_prefork": ALPHA_OP_PREFORK,
        },
        "edited_tensors": {
            "Set1_time_query_heads": sorted(dir_time_q.keys()),
            "Set2_time_state_tag_L24_27": sorted(dir_time_tag.keys()),
            "Set3_op_prefork_circuit": sorted(dir_op_pf.keys()),
            "pairwise_disjoint": True,
            "total_distinct_tensors": len(all_edit_names),
        },
        "unseen_half1_behavioral": behavioral_h1,
        "unseen_half1_identical_token_traces": trace_h1,
        "cross_domain_physics_tier_a": physics_tier_a,
        "per_case_half1_outcomes": {
            arm: [
                {"id": r["id"], "domain": r["domain"], "template": r["template"], "scores": r["scores"]}
                for r in recs
            ]
            for arm, recs in raw_arm_records.items()
        },
    }
    out_file = OUT_DIR / "stage3b_double_dissociation_results.json"
    out_file.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"\nSaved {out_file}", flush=True)


if __name__ == "__main__":
    main()
