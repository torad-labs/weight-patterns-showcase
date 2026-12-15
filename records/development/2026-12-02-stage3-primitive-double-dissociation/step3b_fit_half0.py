#!/usr/bin/env python3
"""Stage 3B — Part 1: Purely Computational Half-0 Primitive Solver & Calibration in RAM `memfd`.

Strictly adheres to all research & anti-drift rules:
  - ZERO `W_tok`, ZERO token cross-entropy, ZERO vocabulary vectors.
  - ZERO Half-1 leakage: Unseen Half 1 (`half == 1`, `n=24`) is NEVER read during circuit selection,
    direction solving, or step-scale calibration (`alpha_time*`, `alpha_op*` are chosen strictly on Fit Half 0).
  - ZERO disk `.gguf` writes: all weight edits are installed in a single RAM `memfd` (`app.factory.new_memfd()`)
    via bit-exact `ggml` BF16 (`_bf16_round_u2_numpy`).
  - Strict architectural disjointness between the two primitives:
      1. `Omega_time` (Temporal State Selection): ONLY Stage-II temporal-routing head row-slices of
         `blk.l.attn_q.weight` for `l in {15, 18, 23, 30, 33, 34}` (`AUROC_H0(live_vs_stale) >= 0.85`),
         optimizing the polarity-invariant relational log-attention-mass contrast
         `log sum_{s in S_live} exp(q.k_s) - log sum_{s in S_stale} exp(q.k_s)` at `t_Op4`
         preconditioned by the Clean-Fisher prior-step input covariance `Sigma_prior^{-1}` (`t < t_Op4`).
      2. `Omega_op` (Operation Differentiation): ONLY Mid-Stage-II `L24-27` (`blk.{24,25,26,27}.{attn_q, attn_output, ffn_down}.weight`),
         combining:
           (a) `MergeIO` Clean-Fisher Gauss-Newton on the `0a`-orthogonalized intra-trajectory difference-of-differences
               `Delta_op = P_{perp 0a}(E_{C_op}[T(Op3) - T(Op2)] - E_{W_op}[T(Op3) - T(Op2)])` + context-matched `C_op`
               Move-3 donor turns across Move-3 decision steps, anchored on `Prompt + Move 1 + Move 2 + t_Op4`, and
           (b) `L24-27` Move-3 query routing toward Move 3's moved subject `x3` over Move 2's stale neighbor `D` at Move-3 tuple emission.
"""
from __future__ import annotations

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
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, _bf16_round_u2_numpy, _write_exact, apply_rope, rms_norm
from pipeline.weight_edit.io_influence_path import MergeIO

OUT_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(OUT_DIR))
from step3a_v3_bystander_panel import auroc, build_bystander_48_panel


def score_primitive_case_v2(c: dict[str, Any], content: str, ended: bool) -> dict[str, Any]:
    """Deterministic primitive scorer with unique-initial expansion (e.g. `N, P, R, O` -> `Nautilus, Pearl, Raven, Orion`)."""
    om = re.findall(r"Final Order\*?\*?\s*[:=]\s*([^\n]+)", content, flags=re.IGNORECASE)
    raw_ord = [w.strip(" *.,`<>[]()") for w in om[-1].split(",")] if om else None
    got_ord = None
    if raw_ord and len(raw_ord) == 4:
        init_map = {nm[0].lower(): nm for nm in c["names"]}
        if len(init_map) == 4:
            got_ord = [init_map[x.lower()] if (len(x) == 1 and x.lower() in init_map) else x for x in raw_ord]
        else:
            got_ord = raw_ord

    vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", content, flags=re.IGNORECASE)
    got_verd = vm[-1].upper() if vm else None

    tr = c["truth"]
    ask_p, pask = c["ask_p"], int(c["pos_ask"])

    op_ok = (ended and got_ord is not None and [x.lower() for x in got_ord] == [x.lower() for x in tr["st3_true"]])
    op_unshifted_bug = (ended and got_ord is not None and [x.lower() for x in got_ord] == [x.lower() for x in tr["st3_bug"]])

    time_live = None
    time_stale_op2 = False
    if ended and got_ord is not None and len(got_ord) == 4 and got_verd in ("YES", "NO"):
        low_ord = [x.lower() for x in got_ord]
        if ask_p.lower() in low_ord:
            consistent_verd = "YES" if (low_ord.index(ask_p.lower()) + 1 == pask) else "NO"
            time_live = (got_verd == consistent_verd)
            if (not time_live) and (got_verd == tr["verdict_stale"]):
                time_stale_op2 = True

    return {
        "ended": ended,
        "got_ord": got_ord,
        "got_verd": got_verd,
        "op_ok": op_ok,
        "op_unshifted_bug": op_unshifted_bug,
        "time_live": time_live,
        "time_stale_op2": time_stale_op2,
        "task_exact": bool(op_ok and time_live is True),
    }


def locate_events_v2(vocab: list[str], gen_toks: list[int], c: dict[str, Any]) -> dict[str, Any]:
    pcs = [(vocab[t] if 0 <= t < len(vocab) else "").replace("\u2581", " ") for t in gen_toks]
    cum = []
    cur = 0
    for pc in pcs:
        cum.append((cur, cur + len(pc)))
        cur += len(pc)
    full = "".join(pcs)

    def c2t(ch: int) -> int:
        return next((k for k, (a, b) in enumerate(cum) if b > ch), len(gen_toks) - 1) if ch >= 0 else -1

    m1 = re.search(r"(?i)(adjustment\s*1|move\s*1|maneuver\s*1|step\s*1|\b1\.\s*(?:first|exchange|swap|\*\*))", full)
    c1 = m1.start() if m1 else 5
    m2 = re.search(r"(?i)(adjustment\s*2|move\s*2|maneuver\s*2|step\s*2|\b2\.\s*(?:second|pull|move|\*\*))", full[c1 + 10:])
    c2 = (c1 + 10 + m2.start()) if m2 else -1
    m3 = re.search(r"(?i)(adjustment\s*3|move\s*3|maneuver\s*3|step\s*3|\b3\.\s*(?:third|pull|move|\*\*))", full[(c2 + 15 if c2 >= 0 else 40):])
    c3 = ((c2 + 15 if c2 >= 0 else 40) + m3.start()) if m3 else -1
    m_fin = re.search(r"(?i)(final\s*order\*?\*?\s*[:=])", full)
    c_fin = m_fin.start() if m_fin else len(full)

    def find_colon_and_span(seg_start: int, seg_end: int) -> tuple[int, list[int]]:
        if seg_start < 0 or seg_end <= seg_start:
            return -1, []
        seg = full[seg_start:seg_end]
        mo = list(re.finditer(r"(?i)(?:order|line|shelf|arrangement|channel|formation|becomes|is)[^:\n]{0,35}:\s*", seg))
        if mo:
            ch_colon = seg_start + mo[-1].end() - 1
            t_col = max(0, c2t(ch_colon))
            t_end = min(len(gen_toks) - 1, c2t(min(seg_end - 1, ch_colon + 45)))
            span = list(range(t_col + 1, max(t_col + 2, t_end + 1)))
            return t_col, span
        t_mid = max(0, c2t((seg_start + seg_end) // 2))
        return t_mid, list(range(t_mid + 1, min(len(gen_toks), t_mid + 10)))

    t_op1, sp1 = find_colon_and_span(c1, c2 if c2 > c1 else c_fin)
    t_op2, sp2 = find_colon_and_span(c2, c3 if c2 >= 0 and c3 > c2 else c_fin) if c2 >= 0 else (-1, [])
    t_op3, sp3 = find_colon_and_span(c3, c_fin) if c3 >= 0 else (-1, [])
    t_m3_start = c2t(c3) if c3 >= 0 else -1

    mv = list(re.finditer(r"(?i)verdict\*?\*?\s*[:=]\s*", full))
    t_op4 = max(0, c2t(mv[-1].end() - 1)) if mv else -1
    t_fin_eq = max(0, c2t(m_fin.end() - 1)) if m_fin else -1
    sp_fin = list(range(t_fin_eq + 1, t_op4)) if (t_fin_eq >= 0 and t_op4 > t_fin_eq) else []

    # Move-3 active computational span (from Move-3 start through `t_op3` + 6 tuple tokens, strictly < `t_fin_eq` / `t_op4`)
    m3_hi = min(t_fin_eq if t_fin_eq > 0 else t_op4, (t_op3 + 6) if t_op3 > 0 else -1)
    sp_m3_reasoning = list(range(t_m3_start, m3_hi)) if (t_m3_start >= 0 and m3_hi > t_m3_start) else []

    return {
        "op1": t_op1, "op2": t_op2, "op3": t_op3, "op4": t_op4, "fin_eq": t_fin_eq, "m3_start": t_m3_start,
        "span_op2": sp2, "span_op3": sp3, "span_final_order": sp_fin, "span_m3_reasoning": sp_m3_reasoning,
    }


def copy_stock_to_memfd(app: Any, stock_path: Path) -> int:
    fd = app.factory.new_memfd()
    with stock_path.open("rb") as f:
        while True:
            buf = f.read(32 * 1024 * 1024)
            if not buf:
                break
            os.write(fd, buf)
    return fd


def write_tensors_to_memfd(
    mem_fd: int,
    stock_path: Path,
    tensors_meta: dict[str, Any],
    base_f32: dict[str, np.ndarray],
    delta_f32: dict[str, np.ndarray],
    touched_history: set[str],
) -> dict[str, Any]:
    """Reset any previously touched tensors in `mem_fd` to exact Stock bytes, then write `base + delta` in exact BF16."""
    with stock_path.open("rb") as sf:
        sfd = sf.fileno()
        for tname in sorted(touched_history - set(delta_f32)):
            spec = tensors_meta[tname]
            off, nbytes = int(spec["offset_bytes"]), int(spec["bytes"])
            pos = 0
            while pos < nbytes:
                chunk = min(64 * 1024 * 1024, nbytes - pos)
                raw = os.pread(sfd, chunk, off + pos)
                _write_exact(mem_fd, off + pos, memoryview(raw))
                pos += chunk

    changed_vals = 0
    dw_norms = {}
    for tname, d_arr in sorted(delta_f32.items()):
        spec = tensors_meta[tname]
        assert spec["native_type"] == "bf16", f"Expected bf16 tensor, got {tname}: {spec['native_type']}"
        w0 = base_f32[tname]
        u0, dec0 = _bf16_round_u2_numpy(w0)
        u1, dec1 = _bf16_round_u2_numpy((w0.astype(np.float64) + d_arr.astype(np.float64)).astype("<f4"))
        n_chg = int(np.count_nonzero(u1 != u0))
        changed_vals += n_chg
        _write_exact(mem_fd, int(spec["offset_bytes"]), memoryview(u1.tobytes(order="C")))
        touched_history.add(tname)
        dw = dec1.astype(np.float64) - dec0.astype(np.float64)
        w_n = float(np.linalg.norm(dec0.astype(np.float64).ravel()))
        dw_norms[tname] = round(float(np.linalg.norm(dw.ravel()) / max(w_n, 1e-12)) * 100.0, 4)

    return {"tensors_written": len(delta_f32), "changed_bf16_values": changed_vals, "dw_over_w_pct": dw_norms}


def run_panel_on_model(
    cases: list[dict[str, Any]],
    model_arg: str,
    pass_fds: tuple[int, ...],
    env: dict[str, str],
    tag: str,
    max_tokens: int = 1536,
) -> list[dict[str, Any]]:
    wdir = Path(f"/tmp/stage3b-{tag}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    cf = wdir / "cases.json"
    cf.write_text(json.dumps([{"id": c["id"], "prompt": c["prompt"], "max_tokens": max_tokens} for c in cases]))
    out_raw = wdir / "raw"

    cmd = [str(RECORDER), model_arg, str(out_raw), str(cf), str(LIB_DIR), "plain"]
    with (wdir / "stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        err_tail = (wdir / "stderr.log").read_text(errors="replace")[-600:]
        raise RuntimeError(f"observe-stream failed on {tag} with rc={rc}: {err_tail}")

    out = []
    for c in cases:
        r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
        sc = score_primitive_case_v2(c, r["content"], bool(r["ended"]))
        out.append({**c, "gen_toks": [int(t) for t in r.get("tokens", [])], "scores": sc, "content": r["content"]})
    shutil.rmtree(wdir, ignore_errors=True)
    return out


def summarize_2x2(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    ended = sum(1 for r in records if r["scores"]["ended"])
    op_ok = sum(1 for r in records if r["scores"]["op_ok"])
    op_bug = sum(1 for r in records if r["scores"]["op_unshifted_bug"])
    tm_valid = [r for r in records if r["scores"]["time_live"] is not None]
    tm_live = sum(1 for r in tm_valid if r["scores"]["time_live"] is True)
    tm_stale = sum(1 for r in records if r["scores"]["time_stale_op2"] is True)
    exact = sum(1 for r in records if r["scores"]["task_exact"])
    c11 = sum(1 for r in records if r["scores"]["op_ok"] and r["scores"]["time_live"] is True)
    c10 = sum(1 for r in records if r["scores"]["op_ok"] and r["scores"]["time_live"] is False)
    c01 = sum(1 for r in records if (not r["scores"]["op_ok"]) and r["scores"]["time_live"] is True)
    c00 = sum(1 for r in records if (not r["scores"]["op_ok"]) and r["scores"]["time_live"] is False)
    return {
        "n": n, "ended": ended, "task_exact": exact,
        "M_op_ok": op_ok, "M_op_rate": round(op_ok / max(1, n), 4), "op_unshifted_bug": op_bug,
        "M_time_live": tm_live, "M_time_denom": len(tm_valid),
        "M_time_rate_valid": round(tm_live / max(1, len(tm_valid)), 4),
        "M_time_rate_all": round(tm_live / max(1, n), 4),
        "time_stale_op2": tm_stale,
        "cells_2x2": {"OpOK_TimeLive": c11, "OpOK_TimeStale": c10, "OpERR_TimeLive": c01, "OpERR_TimeStale": c00},
    }


def solve_half0_primitive_directions(
    model: Gemma4TraceModel,
    fit_records: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Derive unit-normalized `dir_time` (`Omega_time`) and `dir_op` (`Omega_op`) strictly from Fit Half 0 (`n=24`).

    Zero `W_tok`, zero token cross-entropy, zero Half-1 data!
    """
    dev = model.device
    valid = [
        r for r in fit_records
        if r["scores"]["ended"]
        and min(r["events"]["op1"], r["events"]["op2"], r["events"]["op3"], r["events"]["op4"]) >= 0
        and len(r["events"]["span_op2"]) > 0
        and len(r["events"]["span_op3"] + r["events"]["span_final_order"]) > 0
    ]
    n_val = len(valid)
    print(f"[Solver H0] Valid Fit Half-0 trajectories with all 4 events: {n_val}/{len(fit_records)}", flush=True)

    # 1. Forward pass on Half 0 to capture:
    #    - `0a` turns across all tokens (for `P_{perp 0a}` deconfounding!)
    #    - Stage-I shared keys `k_cache[13]`, `k_cache[14]`
    #    - Attention inputs `h_attn` at `Omega_time_candidates = {15, 18, 22, 23, 29, 30, 32, 33, 34}`
    #    - MergeIO inputs `(x_in, h_pre, g_post)` at `Omega_op = {24, 25, 26, 27} x {attn_output, ffn_down}`
    omega_time_layers = (15, 18, 22, 23, 29, 30, 32, 33, 34)
    omega_op_layers = (24, 25, 26, 27)

    # First pass: collect `0a` turns across Half-0 response steps to fit `P_{perp 0a}` + per-head temporal AUROC
    t0a_all = []
    head_routing = np.zeros((n_val, len(omega_time_layers), 8), dtype=np.float64)
    seq_caches: list[dict[str, Any]] = []

    with torch.no_grad():
        for ri, rec in enumerate(valid):
            toks = rec["full_seq"]
            L = len(toks)
            p0 = rec["p_len"] - 1
            ev = rec["events"]
            q_pos = p0 + ev["op4"]
            sp2_pos = [p0 + s for s in ev["span_op2"] if p0 + s < q_pos]
            sp3_pos = [p0 + s for s in (ev["span_op3"] + ev["span_final_order"]) if p0 + s < q_pos]

            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            k_cache = {}
            saved_seq: dict[str, Any] = {
                "p0": p0, "L": L, "ev": ev, "q_pos": q_pos, "sp2_pos": sp2_pos, "sp3_pos": sp3_pos,
                "scores": rec["scores"], "h_attn_time": {}, "k_for_time": {}, "op_io": {},
            }

            for l in range(model.layers):
                if l < model.keys_from:
                    k_cache[l] = model.keys(l, x, L)
                k, v = k_cache[model.keys_of(l)]
                p = f"blk.{l}"
                n = model.head_width(l)
                cos_r, sin_r = model.rotation(l, L)
                h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                q_proj = F.linear(h_an, model.w(f"{p}.attn_q.weight")).view(L, model.heads, n)
                q = apply_rope(rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps), cos_r[:, None, :], sin_r[:, None, :])
                mask = model.causal_mask(l, L)
                scores = torch.einsum("thd,sd->hts", q, k).masked_fill(mask[None, :, :], float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                mixed = torch.einsum("hts,sd->thd", probs, v).reshape(L, model.heads * n)
                attn_out = rms_norm(F.linear(mixed, model.w(f"{p}.attn_output.weight")), model.w(f"{p}.post_attention_norm.weight"), model.norm_eps)
                a = x + attn_out

                if l == 0:
                    u_in = x[p0:].double() / torch.linalg.vector_norm(x[p0:].double(), dim=-1, keepdim=True).clamp_min(1e-12)
                    u_out = a[p0:].double() / torch.linalg.vector_norm(a[p0:].double(), dim=-1, keepdim=True).clamp_min(1e-12)
                    t0a = (u_out - u_in).cpu().numpy()
                    t0a_all.append(t0a)
                    saved_seq["t0a_resp"] = t0a

                if l in omega_time_layers:
                    li = omega_time_layers.index(l)
                    p_q = probs[:, q_pos, :].double().cpu().numpy()
                    head_routing[ri, li, :] = p_q[:, sp3_pos].sum(axis=1) - p_q[:, sp2_pos].sum(axis=1)
                    saved_seq["h_attn_time"][l] = h_an.detach().cpu()
                    saved_seq["k_for_time"][l] = k.detach().cpu()

                # Feed-forward with exact intermediate `hidden` for `MergeIO`!
                h_fn = rms_norm(a, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
                from pipeline.weight_edit.gemma4_trace_graph import gelu_exact
                hidden = gelu_exact(F.linear(h_fn, model.w(f"{p}.ffn_gate.weight"))) * F.linear(h_fn, model.w(f"{p}.ffn_up.weight"))
                ffn_out = rms_norm(F.linear(hidden, model.w(f"{p}.ffn_down.weight")), model.w(f"{p}.post_ffw_norm.weight"), model.norm_eps)
                b = a + ffn_out

                if l in omega_op_layers:
                    saved_seq["op_io"][f"{l}a"] = {
                        "x_in": mixed[p0:].detach().cpu(),
                        "h_pre": x[p0:].detach().cpu(),
                    }
                    saved_seq["op_io"][f"{l}f"] = {
                        "x_in": hidden[p0:].detach().cpu(),
                        "h_pre": a[p0:].detach().cpu(),
                    }

                c_out = b + model.third(l, b, per[:, l])
                x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out

            seq_caches.append(saved_seq)

    # Fit unlabeled `0a` ridge projector `P_{perp 0a}` strictly on Half 0!
    X0 = np.concatenate(t0a_all, axis=0)
    mu0 = X0.mean(axis=0, keepdims=True)
    X0c = X0 - mu0
    D = X0.shape[1]
    gram0 = (X0c.T @ X0c) / float(X0.shape[0])
    lam0 = float(np.trace(gram0)) / float(D)
    pinv0 = np.linalg.solve(gram0 + max(lam0, 1e-18) * np.eye(D), X0c.T) / float(X0.shape[0])  # (D, N_tot)

    # ==================== SOLVE 1: `dir_time` ON `Omega_time` (`blk.l.attn_q.weight` HEAD SLICES) ====================
    tm_ok_i = [i for i, s in enumerate(seq_caches) if s["scores"]["time_live"] is True]
    tm_st_i = [i for i, s in enumerate(seq_caches) if s["scores"]["time_live"] is False]

    selected_time_heads = []
    for li, l in enumerate(omega_time_layers):
        for h in range(8):
            lv = [head_routing[i, li, h] for i in tm_ok_i]
            sv = [head_routing[i, li, h] for i in tm_st_i]
            auc_h = auroc(lv, sv)
            gap = float(np.mean(lv) - np.mean(sv)) if (lv and sv) else 0.0
            if auc_h >= 0.85 and gap > 0.03:
                selected_time_heads.append({"layer": l, "head": h, "auroc_h0": round(auc_h, 4), "gap_h0": round(gap, 5)})

    selected_time_heads.sort(key=lambda x: (x["auroc_h0"], x["gap_h0"]), reverse=True)
    print(f"[Solver H0] Selected {len(selected_time_heads)} Stage-II temporal-routing heads (strictly outside L24-27):", flush=True)
    for sh in selected_time_heads:
        print(f"  L{sh['layer']:02d}.H{sh['head']} | AUROC_H0={sh['auroc_h0']:.4f} | gap={sh['gap_h0']:+.5f}", flush=True)

    dir_time: dict[str, np.ndarray] = {}
    heads_by_layer: dict[int, list[int]] = {}
    for sh in selected_time_heads:
        heads_by_layer.setdefault(sh["layer"], []).append(sh["head"])

    for l, h_list in sorted(heads_by_layer.items()):
        tname = f"blk.{l}.attn_q.weight"
        n_hw = model.head_width(l)
        w_q_full = model.w(tname).detach().clone()  # (heads*n_hw, 1536)
        w_qn = model.w(f"blk.{l}.attn_q_norm.weight").detach()

        # Build Clean-Fisher Prior-Step Input Covariance `Sigma_prior` across `0 .. q_pos-1` (`Prompt + Move 1..3 + Final Order`)
        prior_chunks = [s["h_attn_time"][l][: s["q_pos"]].to(dev, dtype=torch.float32) for s in seq_caches]
        H_prior = torch.cat(prior_chunks, dim=0)
        sig_prior = (H_prior.T @ H_prior) / float(H_prior.shape[0])
        lam_q = 0.05 * float(torch.trace(sig_prior)) / float(model.width)
        sig_prior.diagonal().add_(lam_q)
        del H_prior, prior_chunks

        dw_full = np.zeros_like(w_q_full.cpu().numpy(), dtype=np.float32)
        for h in h_list:
            r0, r1 = h * n_hw, (h + 1) * n_hw
            w_sub = w_q_full[r0:r1].detach().clone().requires_grad_(True)
            obj = torch.zeros((), device=dev, dtype=torch.float32)
            w_tot = 0.0
            for ri, s in enumerate(seq_caches):
                L_seq = s["L"]
                q_pos = s["q_pos"]
                cos_r, sin_r = model.rotation(l, L_seq)
                h_q = s["h_attn_time"][l][q_pos : q_pos + 1].to(dev, dtype=torch.float32)
                k_seq = s["k_for_time"][l].to(dev, dtype=torch.float32)
                q_raw = F.linear(h_q, w_sub)  # (1, n_hw)
                q_rot = apply_rope(rms_norm(q_raw, w_qn, model.norm_eps), cos_r[q_pos : q_pos + 1], sin_r[q_pos : q_pos + 1])
                logits = (q_rot @ k_seq.T).squeeze(0)  # (L_seq,)
                l_live = torch.logsumexp(logits[s["sp3_pos"]], dim=0)
                l_stale = torch.logsumexp(logits[s["sp2_pos"]], dim=0)
                wt = 2.0 if (ri in tm_st_i) else 0.5
                obj = obj + wt * (l_live - l_stale)
                w_tot += wt

            obj = obj / max(w_tot, 1e-12)
            (g_sub,) = torch.autograd.grad(obj, w_sub)
            # Precondition by `Sigma_prior^{-1}` via fast FP32 GPU linear solve so `Prompt + Move 1..3 + Final Order` stay anchored!
            step_sub = torch.linalg.solve(sig_prior, g_sub.T).T.detach().cpu().numpy()
            # Normalize per head slice relative to `||W_sub||_F` so `alpha_time` directly sets `||dW_sub||_F / ||W_sub||_F`!
            w_sub_norm = float(np.linalg.norm(w_q_full[r0:r1].cpu().numpy().ravel()))
            s_norm = float(np.linalg.norm(step_sub.ravel()))
            if s_norm > 1e-12:
                dw_full[r0:r1] = step_sub * (w_sub_norm / s_norm)

        dir_time[tname] = dw_full

    # ==================== SOLVE 2: `dir_op` ON `Omega_op` (`blk.{24,25,26,27}.{attn_output, ffn_down}.weight`) ====================
    op_ok_i = [i for i, s in enumerate(seq_caches) if s["scores"]["op_ok"]]
    op_err_i = [i for i, s in enumerate(seq_caches) if not s["scores"]["op_ok"]]

    dir_op: dict[str, np.ndarray] = {}
    op_solve_stats: dict[str, Any] = {}

    for l in omega_op_layers:
        for k_sub, part, norm_part in (("a", "attn_output", "post_attention_norm"), ("f", "ffn_down", "post_ffw_norm")):
            mkey = f"{l}{k_sub}"
            tname = f"blk.{l}.{part}.weight"
            W_mat = model.w(tname).detach()  # (1536, d_in) in PyTorch `F.linear` layout! Note `MergeIO` uses `y = x @ W_mat.T`!
            g_vec = model.w(f"blk.{l}.{norm_part}.weight").detach()  # (1536,)

            # Collect all Half-0 response rows to compute `0a`-orthogonalized turns & Clean-Fisher stay covariance
            x_all_list, h_all_list, meta_rows = [], [], []
            for ri, s in enumerate(seq_caches):
                x_r = s["op_io"][mkey]["x_in"]
                h_r = s["op_io"][mkey]["h_pre"]
                x_all_list.append(x_r)
                h_all_list.append(h_r)
                ev = s["ev"]
                m3_set = set(ev["span_m3_reasoning"]) | {ev["op3"]}
                for t_rel in range(x_r.shape[0]):
                    role = "stay"
                    if t_rel == ev["op2"]:
                        role = "op2_ev"
                    elif t_rel == ev["op3"]:
                        role = "op3_ev"
                    elif (ri in op_err_i) and (t_rel in m3_set):
                        role = "m3_err"
                    elif (ri in op_ok_i) and (t_rel in m3_set):
                        role = "m3_ok"
                    meta_rows.append((ri, t_rel, role))

            X_in = torch.cat(x_all_list, dim=0).to(dev, dtype=torch.float32)   # (N_tot, d_in)
            H_pre = torch.cat(h_all_list, dim=0).to(dev, dtype=torch.float32)  # (N_tot, 1536)
            Y_lin = F.linear(X_in, W_mat)                                      # (N_tot, 1536)
            mio = MergeIO(Y_lin, H_pre, g_vec)
            h_unit = H_pre / H_pre.norm(dim=1, keepdim=True).clamp_min(1e-12)
            T_cur = (mio.to - h_unit).detach().cpu().numpy()                   # (N_tot, 1536)

            # `0a`-orthogonalize `T_cur` using Half-0 `pinv0`!
            muk = T_cur.mean(axis=0, keepdims=True)
            bk = pinv0 @ (T_cur - muk)  # wait: `pinv0` is `(D, N_tot)` so `(X0c @ (pinv0 @ (T_cur - muk)))`!
            T_perp = (T_cur - muk) - (X0c @ bk)

            # Build per-sequence row offset table
            offsets = []
            c_off = 0
            for s in seq_caches:
                n_r = s["op_io"][mkey]["x_in"].shape[0]
                offsets.append((c_off, c_off + n_r))
                c_off += n_r

            # Exact Intra-Trajectory Difference-of-Differences `Delta_op`:
            #   `E_{i in C_op}[T_perp(Op3) - T_perp(Op2)] - E_{j in W_op}[T_perp(Op3) - T_perp(Op2)]`
            diff_ok = [
                T_perp[offsets[i][0] + seq_caches[i]["ev"]["op3"]] - T_perp[offsets[i][0] + seq_caches[i]["ev"]["op2"]]
                for i in op_ok_i
            ]
            diff_err = [
                T_perp[offsets[j][0] + seq_caches[j]["ev"]["op3"]] - T_perp[offsets[j][0] + seq_caches[j]["ev"]["op2"]]
                for j in op_err_i
            ]
            delta_dod = np.mean(diff_ok, axis=0) - np.mean(diff_err, axis=0)  # (1536,)

            # Also match each Move-3 step in `W_op` to its nearest 2-step `0a`-orthogonalized Move-3 step in `C_op`!
            ok_m3_rows = [
                idx for idx, (ri, t_rel, role) in enumerate(meta_rows)
                if (ri in op_ok_i) and (t_rel in (set(seq_caches[ri]["ev"]["span_m3_reasoning"]) | {seq_caches[ri]["ev"]["op3"]}))
            ]
            err_m3_rows = [
                idx for idx, (ri, t_rel, role) in enumerate(meta_rows)
                if (ri in op_err_i) and (t_rel in (set(seq_caches[ri]["ev"]["span_m3_reasoning"]) | {seq_caches[ri]["ev"]["op3"]}))
            ]

            # Vectorized exact causal 2-step context match (`0.004s` vs Python row loop!)
            v_perp = np.zeros_like(T_cur, dtype=np.float32)
            T_ok_bank = T_perp[ok_m3_rows]
            ok_prev = T_perp[[max(offsets[meta_rows[rk][0]][0], rk - 1) for rk in ok_m3_rows]]
            err_now = T_perp[err_m3_rows]
            err_prev = T_perp[[max(offsets[meta_rows[re][0]][0], re - 1) for re in err_m3_rows]]
            d2_now = (err_now ** 2).sum(axis=1, keepdims=True) + (T_ok_bank ** 2).sum(axis=1, keepdims=True).T - 2.0 * (err_now @ T_ok_bank.T)
            d2_prv = (err_prev ** 2).sum(axis=1, keepdims=True) + (ok_prev ** 2).sum(axis=1, keepdims=True).T - 2.0 * (err_prev @ ok_prev.T)
            best_pos = np.argmin(0.5 * (d2_now + d2_prv), axis=1)
            donor_pulls = T_ok_bank[best_pos] - err_now
            w_evs = np.array([2.5 if (meta_rows[re][1] == seq_caches[meta_rows[re][0]]["ev"]["op3"]) else 1.0 for re in err_m3_rows], dtype=np.float32)[:, None]
            v_perp[err_m3_rows] = w_evs * (0.5 * donor_pulls + 0.5 * delta_dod[None, :]).astype(np.float32)

            # Map desired `delta_d = v_perp` back to `dy`-space via `MergeIO.adjoint_both`, then precondition input `X_in`
            # by Clean-Fisher stay covariance on `Move 1 + Move 2 + t_Op4 + C_op`!
            v_perp_t = torch.from_numpy(v_perp).to(dev, dtype=torch.float32)
            v_para_t = torch.zeros(X_in.shape[0], device=dev, dtype=torch.float32)
            grad_dy = mio.adjoint_both(v_perp_t, v_para_t)  # (N_tot, 1536): gradient wrt `Y_lin = X_in @ W_mat.T`
            # In PyTorch layout `W_mat` is `(1536, d_in)`, so `dL/dW_mat = grad_dy.T @ X_in`!
            G_w = (grad_dy.T @ X_in) / float(max(1, len(err_m3_rows)))  # (1536, d_in)

            stay_mask = [
                idx for idx, (ri, t_rel, _) in enumerate(meta_rows)
                if (ri in op_ok_i)
                or (t_rel < seq_caches[ri]["ev"]["m3_start"])
                or (t_rel >= seq_caches[ri]["ev"]["op4"])
            ]
            X_stay = X_in[stay_mask]
            a2_stay = (mio.ratio[stay_mask, 0] ** 2)
            a2_stay = a2_stay / a2_stay.mean().clamp_min(1e-12)
            X_w = X_stay * torch.sqrt(a2_stay)[:, None]
            sig_stay = (X_w.T @ X_w) / float(X_stay.shape[0])
            lam_op = 0.08 * float(torch.trace(sig_stay)) / float(X_in.shape[1])
            sig_stay.diagonal().add_(lam_op)

            step_w = torch.linalg.solve(sig_stay, G_w.T).T.detach().cpu().numpy()
            w_norm = float(np.linalg.norm(W_mat.cpu().numpy().ravel()))
            s_norm = float(np.linalg.norm(step_w.ravel()))
            if s_norm > 1e-12:
                dir_op[tname] = (step_w * (w_norm / s_norm)).astype(np.float32)
            op_solve_stats[mkey] = {
                "err_m3_rows": len(err_m3_rows),
                "ok_m3_rows": len(ok_m3_rows),
                "stay_rows": len(stay_mask),
                "dod_norm": round(float(np.linalg.norm(delta_dod)), 5),
            }
            del X_in, H_pre, Y_lin, mio, X_stay, X_w, sig_stay

    return dir_time, dir_op, {"selected_time_heads": selected_time_heads, "op_solve_stats": op_solve_stats}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    panel = build_bystander_48_panel()
    half0_cases = [c for c in panel if c["half"] == 0]

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        # 1. Load already-saved `step3b_stock_48.json` if present, else build it once!
        stock_json = OUT_DIR / "step3b_stock_48.json"
        if stock_json.exists():
            saved_s48 = json.loads(stock_json.read_text())
            stock_48 = []
            active_toks: set[int] = set()
            for r in saved_s48["records"]:
                body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
                p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
                r["p_len"] = len(p_toks)
                r["events"] = locate_events_v2(vocab, r["gen_toks"], r)
                r["full_seq"] = p_toks + r["gen_toks"][:-1]
                if r["half"] == 0:
                    active_toks.update(r["full_seq"])
                stock_48.append(r)
            s_h0 = saved_s48["summary_half0"]
            s_h1 = saved_s48["summary_half1"]
            print(f"[Step 3B] Loaded cached Stock 48 baseline (`step3b_stock_48.json`):", flush=True)
            print(f"  Fit Half 0    : {s_h0}", flush=True)
            print(f"  Unseen Half 1 : {s_h1}", flush=True)
        else:
            t0 = time.monotonic()
            prev_v3 = json.loads((OUT_DIR / "step3a_v3_bystander_baseline.json").read_text())["records"]
            prev_by_id = {r["id"]: r for r in prev_v3}
            need_rerun = [c for c in panel if not prev_by_id[c["id"]]["scores"]["ended"]]
            rerun_out = {r["id"]: r for r in run_panel_on_model(need_rerun, str(ORIGINAL_MODEL), (), env, "stock-rerun9", max_tokens=1536)} if need_rerun else {}

            stock_48 = []
            active_toks = set()
            for c in panel:
                if c["id"] in rerun_out:
                    r = rerun_out[c["id"]]
                else:
                    pr = prev_by_id[c["id"]]
                    r = {**c, "gen_toks": pr["gen_toks"], "scores": score_primitive_case_v2(c, pr["content"], True), "content": pr["content"]}
                body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
                p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
                r["p_len"] = len(p_toks)
                r["events"] = locate_events_v2(vocab, r["gen_toks"], r)
                r["full_seq"] = p_toks + r["gen_toks"][:-1]
                if r["half"] == 0:
                    active_toks.update(r["full_seq"])
                stock_48.append(r)

            s_h0 = summarize_2x2([r for r in stock_48 if r["half"] == 0])
            s_h1 = summarize_2x2([r for r in stock_48 if r["half"] == 1])
            print(f"[Step 3B] Stock 48-problem baseline (`max_tokens=1536`) completed in {time.monotonic()-t0:.1f}s:", flush=True)
            print(f"  Fit Half 0    : {s_h0}", flush=True)
            print(f"  Unseen Half 1 : {s_h1}", flush=True)
            stock_json.write_text(
                json.dumps(
                    {
                        "summary_half0": s_h0,
                        "summary_half1": s_h1,
                        "records": [{k: v for k, v in r.items() if k != "full_seq"} for r in stock_48],
                    },
                    indent=2,
                ) + "\n"
            )

        # 2. Load cached `step3b_half0_directions.npz` if already solved, else solve on Fit Half 0!
        npz_path = OUT_DIR / "step3b_half0_directions.npz"
        meta_path = OUT_DIR / "step3b_solver_meta.json"
        if npz_path.exists():
            z = np.load(npz_path)
            dir_time = {k[len("time__"):]: z[k].astype(np.float32) for k in z.files if k.startswith("time__")}
            dir_op = {k[len("op__"):]: z[k].astype(np.float32) for k in z.files if k.startswith("op__")}
            solver_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"cached_from_npz": True}
            all_edit_names = sorted(set(dir_time) | set(dir_op))
            base_f32 = {}
            for nm in all_edit_names:
                spec = tensors_meta[nm]
                shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1)
                mm = np.memmap(ORIGINAL_MODEL, dtype="<u2", mode="r", offset=int(spec["offset_bytes"]), shape=shape)
                base_f32[nm] = (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()
            print(f"[Solver H0] Loaded cached {len(dir_time)} time tensors & {len(dir_op)} op tensors in 0.2s!", flush=True)
        else:
            t_sol = time.monotonic()
            fit_h0 = [r for r in stock_48 if r["half"] == 0]
            model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")
            dir_time, dir_op, solver_meta = solve_half0_primitive_directions(model, fit_h0)
            print(f"[Solver H0] Solved {len(dir_time)} time tensors & {len(dir_op)} op tensors in {time.monotonic()-t_sol:.1f}s!", flush=True)
            all_edit_names = sorted(set(dir_time) | set(dir_op))
            base_f32 = {nm: model.w(nm).detach().cpu().numpy().copy() for nm in all_edit_names}
            del model
            gc.collect()
            torch.cuda.empty_cache()
            assert set(dir_time).isdisjoint(set(dir_op)), f"Overlap between Omega_time and Omega_op: {set(dir_time) & set(dir_op)}"
            np.savez_compressed(
                npz_path,
                **{f"time__{k}": v for k, v in dir_time.items()},
                **{f"op__{k}": v for k, v in dir_op.items()},
            )
            meta_path.write_text(json.dumps(solver_meta, indent=2) + "\n")

        assert set(dir_time).isdisjoint(set(dir_op)), f"Overlap between Omega_time and Omega_op: {set(dir_time) & set(dir_op)}"

        # 3. Calibrate step scales `(alpha_time, alpha_op)` STRICTLY on Fit Half 0 (`n=24`) in RAM `memfd`!
        app = baseline.controller(baseline.MEASURED)
        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()
        calib_results = {"time_grid_half0": [], "op_grid_half0": []}

        try:
            for a_t in (0.06, 0.12):
                for sign_lbl, sgn in (("plus", +1.0), ("minus", -1.0)):
                    d_map = {k: (sgn * a_t * v) for k, v in dir_time.items()}
                    w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                    res_h0 = run_panel_on_model(half0_cases, mem_arg, (mem_fd,), env, f"cal-time-{sign_lbl}-{a_t}", max_tokens=1536)
                    sm = summarize_2x2(res_h0)
                    rec_item = {"alpha_time": a_t, "sign": sign_lbl, "write": w_info, "half0": sm}
                    calib_results["time_grid_half0"].append(rec_item)
                    print(f"  [Calib H0 Time] {sign_lbl:5s} alpha={a_t:.2f} -> M_op={sm['M_op_ok']}/24, M_time={sm['M_time_live']}/{sm['M_time_denom']} (stale={sm['time_stale_op2']}), ended={sm['ended']}/24", flush=True)

            for a_o in (0.025, 0.05):
                for sign_lbl, sgn in (("plus", +1.0), ("minus", -1.0)):
                    d_map = {k: (sgn * a_o * v) for k, v in dir_op.items()}
                    w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                    res_h0 = run_panel_on_model(half0_cases, mem_arg, (mem_fd,), env, f"cal-op-{sign_lbl}-{a_o}", max_tokens=1536)
                    sm = summarize_2x2(res_h0)
                    rec_item = {"alpha_op": a_o, "sign": sign_lbl, "write": w_info, "half0": sm}
                    calib_results["op_grid_half0"].append(rec_item)
                    print(f"  [Calib H0 Op  ] {sign_lbl:5s} alpha={a_o:.3f} -> M_op={sm['M_op_ok']}/24 (bug={sm['op_unshifted_bug']}), M_time={sm['M_time_live']}/{sm['M_time_denom']} (stale={sm['time_stale_op2']}), ended={sm['ended']}/24", flush=True)
        finally:
            os.close(mem_fd)

    (OUT_DIR / "step3b_half0_calibration.json").write_text(
        json.dumps({"solver_meta": solver_meta, "calibration": calib_results}, indent=2) + "\n"
    )
    print(f"\nSaved {OUT_DIR / 'step3b_half0_calibration.json'}", flush=True)


if __name__ == "__main__":
    main()
