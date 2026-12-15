#!/usr/bin/env python3
"""Stage 3A-v2: Balanced `2x2` Orthogonal Primitive Panel & Full Stage-I/Stage-II Head + 105-Merge Map.

Tests our mechanistic insight from Step 3A v1:
  - In v1, `jobs` was at 16/16 ceiling and `runners` wrote a post-Move-3 recheck paragraph before `Final Order =`,
    leaving only `1` Half-0 and `2` Half-1 `Time_Stale` errors.
  - Here we test 48 strictly orthogonal problems (`24` Fit Half 0 + `24` Unseen Half 1 across 3 physical/spatial
    non-physics domains: `runners`, `volumes`, `railcars`) with concise 3-move trace + immediate `Final Order` & `Verdict`,
    using 4 verified orthogonal templates (`t0y, t0n, t1y, t3n` where `Check(L3_true) == Check(L3_bug) != Check(L2)`
    on all 48 problems!).
  - Also measures on Fit Half 0:
      1. Exact 280-head (`35 x 8`) live (`span_op3 + span_final_order`) vs stale (`span_op2 + pre_op3_prose`) routing at `t_Op4`,
         separately reporting Stage I (`L0-14`) and Stage II (`L15-34`).
      2. Exact `0a`-deconfounded 70-matrix (`attn` + `ffn`) Half-0 primitive separability for `M_op` vs `M_time`
         (strictly Half 0 only — zero Half 1 labels or traces read for circuit selection!).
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
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, rms_norm

OUT_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def simulate_with_unshifted_bug(init_q: list[str], x1: str, x2: str, y2: str, x3: str, y3: str):
    q = list(init_q)
    i1 = q.index(x1)
    if i1 > 0:
        q[i1 - 1], q[i1] = q[i1], q[i1 - 1]
    st1 = list(q)

    q.remove(x2)
    q.insert(q.index(y2), x2)
    st2 = list(q)

    ix3_pre = q.index(x3)
    iy3_pre = q.index(y3)
    assert ix3_pre < iy3_pre and iy3_pre < 3, f"Need x3 ahead of y3 and y3 < 3: {ix3_pre}, {iy3_pre}"
    q_true = list(q)
    q_true.remove(x3)
    q_true.insert(q_true.index(y3) + 1, x3)

    q_bug = list(q)
    q_bug.remove(x3)
    q_bug.insert(min(len(q_bug), iy3_pre + 1), x3)
    assert q_true != q_bug
    return st1, st2, q_true, q_bug


def build_balanced_48_panel() -> list[dict[str, Any]]:
    # All 4 templates have `y3 == ask_p` (so in Move 3 the anchor `y3` shifts left by 1 slot from `st2` to `st3`,
    # creating simultaneous unshifted-anchor risk on `x3` AND stale-ordinal interference on `y3 = ask_p`, while
    # `pos(y3 in q_true) == pos(y3 in q_bug) != pos(y3 in st2)` holds with 100% mathematical exactness!):
    #   t0y: Op1 swap q[2]; Op2 q[3] before q[0] -> [3,0,2,1]; Op3 q[0] after q[2] -> true [3,2,0,1], bug [3,2,1,0]; ask q[2]==2nd (LIVE=YES, STALE=NO)
    #   t0n: same ops; ask q[2]==3rd (LIVE=NO, STALE=YES)
    #   t1y: Op1 swap q[1]; Op2 q[3] before q[1] -> [3,1,0,2]; Op3 q[1] after q[0] -> true [3,0,1,2], bug [3,0,2,1]; ask q[0]==2nd (LIVE=YES, STALE=NO)
    #   t3n: Op1 swap q[2]; Op2 q[1] before q[0] -> [1,0,2,3]; Op3 q[1] after q[2] -> true [0,2,1,3], bug [0,2,3,1]; ask q[2]==3rd (LIVE=NO, STALE=YES; same actor q[1] moves in Op2 & Op3!)
    templates = [
        ("t0y", 2, 3, 0, 0, 2, 2, 2),
        ("t0n", 2, 3, 0, 0, 2, 2, 3),
        ("t1y", 1, 3, 1, 1, 0, 0, 2),
        ("t3n", 2, 1, 0, 1, 2, 2, 3),
    ]

    domains = [
        ("runners", [
            (["Ada", "Ben", "Cy", "Dev"], 0),
            (["Eva", "Fin", "Gus", "Hal"], 0),
            (["Ivy", "Jay", "Kai", "Leo"], 1),
            (["Mia", "Ned", "Oli", "Pia"], 1),
        ]),
        ("volumes", [
            (["Atlas", "peer_agent", "Diary", "Folio"], 0),
            (["Index", "Ledger", "Manual", "Primer"], 0),
            (["Album", "Brief", "Chart", "Draft"], 1),
            (["Guide", "Journal", "Lexicon", "Scroll"], 1),
        ]),
        ("cars", [
            (["Amber", "Birch", "Cedar", "Dune"], 0),
            (["Ember", "Flint", "Grove", "Haven"], 0),
            (["Ivory", "Jade", "Kestrel", "Linen"], 1),
            (["Maple", "Noble", "Onyx", "Pearl"], 1),
        ]),
    ]

    ord_words = {1: "first", 2: "second", 3: "third", 4: "fourth"}
    cases = []
    for dom_name, grp_list in domains:
        for gi, (grp, half) in enumerate(grp_list):
            for tname, ix1, ix2, iy2, ix3, iy3, iask, pask in templates:
                cid = f"dd2-{dom_name[:3]}-h{half}-g{gi+1}-{tname}"
                x1, x2, y2, x3, y3, ask_p = grp[ix1], grp[ix2], grp[iy2], grp[ix3], grp[iy3], grp[iask]
                st1, st2, q_true, q_bug = simulate_with_unshifted_bug(grp, x1, x2, y2, x3, y3)

                v_true = "YES" if (q_true.index(ask_p) + 1 == pask) else "NO"
                v_bug = "YES" if (q_bug.index(ask_p) + 1 == pask) else "NO"
                v_stale = "YES" if (st2.index(ask_p) + 1 == pask) else "NO"
                assert v_true == v_bug and v_true != v_stale, f"Orthogonality failed on {cid}"

                if dom_name == "runners":
                    prompt = (
                        f"On a starting track, four runners stand from leftmost (first) to rightmost (fourth): {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                        f"They reposition in three moves:\n"
                        f"1. Exchange {x1} with the runner immediately to {x1}'s left.\n"
                        f"2. Pull {x2} out of line and slide {x2} in immediately to the left of {y2}.\n"
                        f"3. Pull {x3} out of line and slide {x3} in immediately to the right of {y3}.\n"
                        f"Does {ask_p} end up in the {ord_words[pask]} spot from the left? Write Move 1, Move 2, and Move 3 briefly, then stop and output only:\n"
                        f"Final Order = <1st>, <2nd>, <3rd>, <4th>\n"
                        f"Verdict = YES or NO"
                    )
                elif dom_name == "volumes":
                    prompt = (
                        f"On an archivist's shelf, four volumes are arranged from leftmost (first) to rightmost (fourth): {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                        f"The archivist reshelves them in three moves:\n"
                        f"1. Exchange {x1} with the volume immediately to its left.\n"
                        f"2. Pull {x2} off the shelf and slide it in immediately to the left of {y2}.\n"
                        f"3. Pull {x3} off the shelf and slide it in immediately to the right of {y3}.\n"
                        f"Does {ask_p} end up in the {ord_words[pask]} slot from the left? Write Move 1, Move 2, and Move 3 briefly, then stop and output only:\n"
                        f"Final Order = <1st>, <2nd>, <3rd>, <4th>\n"
                        f"Verdict = YES or NO"
                    )
                else:
                    prompt = (
                        f"On a siding track, four railcars are coupled from leftmost (first) to rightmost (fourth): {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                        f"The yardmaster shunts them in three moves:\n"
                        f"1. Exchange {x1} with the railcar immediately to its left.\n"
                        f"2. Uncouple {x2} and acopla-slide it in immediately to the left of {y2}.\n".replace("acopla-slide", "slide")
                        + f"3. Uncouple {x3} and slide it in immediately to the right of {y3}.\n"
                        f"Does {ask_p} end up in the {ord_words[pask]} position from the left? Write Move 1, Move 2, and Move 3 briefly, then stop and output only:\n"
                        f"Final Order = <1st>, <2nd>, <3rd>, <4th>\n"
                        f"Verdict = YES or NO"
                    )

                cases.append({
                    "id": cid, "domain": dom_name, "half": half, "template": tname,
                    "names": grp, "ops": [x1, x2, y2, x3, y3], "ask_p": ask_p, "pos_ask": pask,
                    "prompt": prompt,
                    "truth": {"st1": st1, "st2": st2, "st3_true": q_true, "st3_bug": q_bug,
                              "verdict_live": v_true, "verdict_stale": v_stale},
                })
    assert len(cases) == 48
    return cases


def score_primitive_case(c: dict[str, Any], content: str, ended: bool) -> dict[str, Any]:
    om = re.findall(r"Final Order\*?\*?\s*[:=]\s*([^\n]+)", content, flags=re.IGNORECASE)
    got_ord = [w.strip(" *.,`") for w in om[-1].split(",")] if om else None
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


def locate_events_and_spans(vocab: list[str], gen_toks: list[int]) -> dict[str, Any]:
    pcs = [(vocab[t] if 0 <= t < len(vocab) else "").replace("\u2581", " ") for t in gen_toks]
    cum = []
    cur = 0
    for pc in pcs:
        cum.append((cur, cur + len(pc)))
        cur += len(pc)
    full = "".join(pcs)

    def c2t(ch: int) -> int:
        return next((k for k, (a, b) in enumerate(cum) if b > ch), len(gen_toks) - 1) if ch >= 0 else -1

    m1 = re.search(r"(?i)(move\s*1|\b1\.\s*(?:exchange|\*\*))", full)
    c1 = m1.start() if m1 else 5
    m2 = re.search(r"(?i)(move\s*2|\b2\.\s*(?:pull|uncouple|\*\*))", full[c1 + 10:])
    c2 = (c1 + 10 + m2.start()) if m2 else -1
    m3 = re.search(r"(?i)(move\s*3|\b3\.\s*(?:pull|uncouple|\*\*))", full[(c2 + 15 if c2 >= 0 else 40):])
    c3 = ((c2 + 15 if c2 >= 0 else 40) + m3.start()) if m3 else -1
    m_fin = re.search(r"(?i)(final\s*order\*?\*?\s*[:=])", full)
    c_fin = m_fin.start() if m_fin else len(full)

    def find_colon_and_span(seg_start: int, seg_end: int) -> tuple[int, list[int]]:
        if seg_start < 0 or seg_end <= seg_start:
            return -1, []
        seg = full[seg_start:seg_end]
        mo = list(re.finditer(r"(?i)(?:order|line|shelf|arrangement|track|railcars|becomes|is)[^:\n]{0,35}:\s*", seg))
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

    mv = list(re.finditer(r"(?i)verdict\*?\*?\s*[:=]\s*", full))
    t_op4 = max(0, c2t(mv[-1].end() - 1)) if mv else -1
    t_fin_eq = max(0, c2t(m_fin.end() - 1)) if m_fin else -1
    sp_fin = list(range(t_fin_eq + 1, t_op4)) if (t_fin_eq >= 0 and t_op4 > t_fin_eq) else []

    return {
        "op1": t_op1, "op2": t_op2, "op3": t_op3, "op4": t_op4, "fin_eq": t_fin_eq,
        "span_op2": sp2, "span_op3": sp3, "span_final_order": sp_fin,
    }


def analyze_half0_circuits(model: Gemma4TraceModel, fit_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Strictly on Half 0 (`n=24`), locate BOTH Stage-II heads & `0a`-deconfounded `attn`/`ffn` merges for `M_op` vs `M_time`."""
    n_rec = len(fit_records)
    head_live_minus_stale = np.zeros((n_rec, 35, 8), dtype=np.float64)
    turns_at_ev = np.zeros((n_rec, 70, 4, model.width), dtype=np.float64)  # 70 = 35*(a,f), 4 = (op1, op2, op3, op4)

    with torch.no_grad():
        for ri, rec in enumerate(fit_records):
            toks = rec["full_seq"]
            length = len(toks)
            p0 = rec["p_len"] - 1
            ev = rec["events"]
            ev_pos = [p0 + ev["op1"], p0 + ev["op2"], p0 + ev["op3"], p0 + ev["op4"]]
            q_pos = ev_pos[3]
            sp2_pos = [p0 + s for s in ev["span_op2"] if p0 + s < q_pos]
            sp3_live_pos = [p0 + s for s in (ev["span_op3"] + ev["span_final_order"]) if p0 + s < q_pos]

            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            cache = {}
            for l in range(model.layers):
                if l < model.keys_from:
                    cache[l] = model.keys(l, x, length)
                k, v = cache[model.keys_of(l)]

                p = f"blk.{l}"
                n = model.head_width(l)
                cos_r, sin_r = model.rotation(l, length)
                h = rms_norm(x[q_pos : q_pos + 1], model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                q_proj = torch.nn.functional.linear(h, model.w(f"{p}.attn_q.weight")).view(1, model.heads, n)
                q = apply_rope(
                    rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps),
                    cos_r[q_pos : q_pos + 1, None, :],
                    sin_r[q_pos : q_pos + 1, None, :],
                )
                mask_sub = model.causal_mask(l, length)[q_pos : q_pos + 1]
                scores = torch.einsum("thd,sd->hts", q, k).masked_fill(mask_sub[None, :, :], float("-inf"))
                probs = torch.softmax(scores, dim=-1)[:, 0, :].double().cpu().numpy()
                if sp2_pos and sp3_live_pos:
                    head_live_minus_stale[ri, l, :] = probs[:, sp3_live_pos].sum(axis=1) - probs[:, sp2_pos].sum(axis=1)

                a = x + model.attention(l, x, length, k, v)
                b = a + model.feed_forward(l, a)
                c = b + model.third(l, b, per[:, l])

                # Record unit turns `T_a(l)` and `T_f(l)` at the 4 events
                for k_sub, (h_in, h_out) in enumerate(((x, a), (a, b))):
                    hin_e = h_in[ev_pos].double()
                    hout_e = h_out[ev_pos].double()
                    u_in = hin_e / torch.linalg.vector_norm(hin_e, dim=-1, keepdim=True).clamp_min(1e-12)
                    u_out = hout_e / torch.linalg.vector_norm(hout_e, dim=-1, keepdim=True).clamp_min(1e-12)
                    turns_at_ev[ri, 2 * l + k_sub] = (u_out - u_in).cpu().numpy()

                x = c * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c

    # `0a` ridge orthogonalization strictly on Half 0!
    X0 = turns_at_ev[:, 0, :, :].reshape(-1, model.width)
    D = X0.shape[1]
    cov0 = (X0.T @ X0) / max(1, X0.shape[0])
    lam0 = float(np.trace(cov0)) / D
    inv0 = np.linalg.inv(cov0 + lam0 * np.eye(D))

    def c_sim(u: np.ndarray, v: np.ndarray) -> float:
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        return float(np.dot(u, v) / (nu * nv)) if (nu > 1e-12 and nv > 1e-12) else 0.0

    op_ok_i = [i for i, r in enumerate(fit_records) if r["scores"]["op_ok"]]
    op_err_i = [i for i, r in enumerate(fit_records) if not r["scores"]["op_ok"]]
    tm_ok_i = [i for i, r in enumerate(fit_records) if r["scores"]["time_live"] is True]
    tm_err_i = [i for i, r in enumerate(fit_records) if r["scores"]["time_live"] is False]

    merge_prim = []
    for m_idx in range(70):
        l, k_sub = m_idx // 2, ("a" if m_idx % 2 == 0 else "f")
        Y = turns_at_ev[:, m_idx, :, :].reshape(-1, D)
        W_b = (X0.T @ Y) / max(1, X0.shape[0])
        Yp = (Y - X0 @ (inv0 @ W_b)).reshape(n_rec, 4, D)

        # Op Differentiation signal: `-cos(T_perp(Op2), T_perp(Op3))` (higher when Op2 & Op3 are differentiated!)
        op_diff_vals = [-c_sim(Yp[i, 1], Yp[i, 2]) for i in range(n_rec)]
        # Temporal Selection signal: `cos(T_perp(Op4), T_perp(Op3)) - cos(T_perp(Op4), T_perp(Op2))`
        tm_sel_vals = [c_sim(Yp[i, 3], Yp[i, 2]) - c_sim(Yp[i, 3], Yp[i, 1]) for i in range(n_rec)]

        auc_op = auroc([op_diff_vals[i] for i in op_ok_i], [op_diff_vals[i] for i in op_err_i])
        auc_tm = auroc([tm_sel_vals[i] for i in tm_ok_i], [tm_sel_vals[i] for i in tm_err_i])
        # Also cross-check specificity!
        auc_op_on_tm = auroc([op_diff_vals[i] for i in tm_ok_i], [op_diff_vals[i] for i in tm_err_i])
        auc_tm_on_op = auroc([tm_sel_vals[i] for i in op_ok_i], [tm_sel_vals[i] for i in op_err_i])

        merge_prim.append({
            "merge": f"{l}{k_sub}", "layer": l, "kind": k_sub,
            "auroc_M_op": round(auc_op, 4),
            "auroc_M_time": round(auc_tm, 4),
            "cross_op_signal_on_time": round(auc_op_on_tm, 4),
            "cross_time_signal_on_op": round(auc_tm_on_op, 4),
            "op_specificity": round(auc_op - max(0.5, auc_op_on_tm), 4),
            "time_specificity": round(auc_tm - max(0.5, auc_tm_on_op), 4),
        })

    # Stage-II vs Stage-I heads
    heads_s2 = []
    for l in range(15, 35):
        for h in range(8):
            lv = [head_live_minus_stale[i, l, h] for i in tm_ok_i]
            sv = [head_live_minus_stale[i, l, h] for i in tm_err_i]
            auc_h = auroc(lv, sv)
            gap = float(np.mean(lv) - np.mean(sv)) if (lv and sv) else 0.0
            heads_s2.append({
                "layer": l, "head": h,
                "auroc_live_vs_stale": round(auc_h, 4),
                "mean_ok": round(float(np.mean(lv)), 5) if lv else 0.0,
                "mean_stale": round(float(np.mean(sv)), 5) if sv else 0.0,
                "gap": round(gap, 5),
            })
    heads_s2.sort(key=lambda x: (x["auroc_live_vs_stale"], abs(x["gap"])), reverse=True)

    return {
        "merge_primitives": merge_prim,
        "top15_op_merges_stage2": sorted([m for m in merge_prim if m["layer"] >= 15], key=lambda x: x["auroc_M_op"], reverse=True)[:15],
        "top15_time_merges_stage2": sorted([m for m in merge_prim if m["layer"] >= 15], key=lambda x: x["auroc_M_time"], reverse=True)[:15],
        "top15_stage2_temporal_heads": heads_s2[:15],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    panel = build_balanced_48_panel()

    work_dir = Path("/tmp/stage3a-v2-work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cf = work_dir / "cases.json"
    cf.write_text(json.dumps([{"id": c["id"], "prompt": c["prompt"], "max_tokens": 1024} for c in panel], indent=2))
    out_raw = work_dir / "raw"

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        t0 = time.monotonic()
        subprocess.run([str(RECORDER), str(ORIGINAL_MODEL), str(out_raw), str(cf), str(LIB_DIR), "plain"],
                       env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
        print(f"[Step 3A-v2] 48 generations completed in {time.monotonic()-t0:.1f}s", flush=True)

        records = []
        active_toks: set[int] = set()
        for c in panel:
            r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
            gen_toks = [int(t) for t in r.get("tokens", [])]
            body_ids = tok.encode(c["prompt"], add_special_tokens=False).ids
            p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
            sc = score_primitive_case(c, r["content"], bool(r["ended"]))
            ev = locate_events_and_spans(vocab, gen_toks)
            full_seq = p_toks + gen_toks[:-1]
            active_toks.update(full_seq)
            records.append({**c, "p_len": len(p_toks), "gen_toks": gen_toks, "full_seq": full_seq,
                            "scores": sc, "events": ev, "content": r["content"]})
        shutil.rmtree(work_dir, ignore_errors=True)

        for half in (0, 1):
            hr = [x for x in records if x["half"] == half]
            n_op_ok = sum(1 for x in hr if x["scores"]["op_ok"])
            n_op_bug = sum(1 for x in hr if x["scores"]["op_unshifted_bug"])
            n_tm_ok = sum(1 for x in hr if x["scores"]["time_live"] is True)
            n_tm_st = sum(1 for x in hr if x["scores"]["time_stale_op2"] is True)
            n_both = sum(1 for x in hr if x["scores"]["task_exact"])
            c_11 = sum(1 for x in hr if x["scores"]["op_ok"] and x["scores"]["time_live"] is True)
            c_10 = sum(1 for x in hr if x["scores"]["op_ok"] and x["scores"]["time_live"] is False)
            c_01 = sum(1 for x in hr if (not x["scores"]["op_ok"]) and x["scores"]["time_live"] is True)
            c_00 = sum(1 for x in hr if (not x["scores"]["op_ok"]) and x["scores"]["time_live"] is False)
            print(
                f"  Half {half} (n={len(hr)}): TaskExact={n_both}/{len(hr)} | M_op={n_op_ok}/{len(hr)} (unshifted_bug={n_op_bug}) | "
                f"M_time={n_tm_ok}/{len(hr)} (stale_op2={n_tm_st})\n"
                f"    2x2 Contingency: [Op_OK & Time_Live]={c_11}, [Op_OK & Time_Stale]={c_10}, "
                f"[Op_ERR & Time_Live]={c_01}, [Op_ERR & Time_Stale]={c_00}",
                flush=True,
            )

        fit_valid = [
            x for x in records
            if x["half"] == 0 and x["scores"]["ended"] and min(x["events"]["op1"], x["events"]["op2"], x["events"]["op3"], x["events"]["op4"]) >= 0
        ]
        tensors = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
        architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, sorted(active_toks), device="cuda:0")
        circ = analyze_half0_circuits(model, fit_valid)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== HALF-0 TOP STAGE-II MERGES FOR `M_op` (`0a`-DECONFOUNDED) ===")
    for m in circ["top15_op_merges_stage2"][:8]:
        print(f"  {m['merge']:4s} | AUROC(M_op)={m['auroc_M_op']:.4f} | cross_on_time={m['cross_op_signal_on_time']:.4f}")

    print("\n=== HALF-0 TOP STAGE-II MERGES FOR `M_time` (`0a`-DECONFOUNDED) ===")
    for m in circ["top15_time_merges_stage2"][:8]:
        print(f"  {m['merge']:4s} | AUROC(M_time)={m['auroc_M_time']:.4f} | cross_on_op={m['cross_time_signal_on_op']:.4f}")

    print("\n=== HALF-0 TOP STAGE-II ATTENTION HEADS FOR `M_time` (LIVE vs STALE SPAN ROUTING) ===")
    for h in circ["top15_stage2_temporal_heads"][:8]:
        print(f"  L{h['layer']:02d}.H{h['head']} | AUROC={h['auroc_live_vs_stale']:.4f} | OK={h['mean_ok']:+.5f} vs Stale={h['mean_stale']:+.5f}")

    save_payload = {
        "panel_count": len(records),
        "circuit_analysis_half0": circ,
        "records": [{k: v for k, v in r.items() if k != "full_seq"} for r in records],
    }
    (OUT_DIR / "step3a_v2_balanced_baseline.json").write_text(json.dumps(save_payload, indent=2) + "\n")
    print(f"\nSaved {OUT_DIR / 'step3a_v2_balanced_baseline.json'}", flush=True)


if __name__ == "__main__":
    main()
