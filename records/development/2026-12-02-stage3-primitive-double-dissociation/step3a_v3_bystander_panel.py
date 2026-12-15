#!/usr/bin/env python3
"""Stage 3A-v3: Disjoint Unmentioned-Bystander `2x2` Primitive Cohort & Half-0 Circuit Map.

Every problem has 100% algebraic AND entity/slot disjointness between the two primitives:
  - `M_op` (Operation Differentiation in Move 3):
      Tests whether Move 3 ("reinsert behind anchor C" when moving item A starts at slot 1 ahead of C at slot 3)
      accounts for C's 1-slot shift (`st3_true = [B, C, A, D]`) vs the unshifted-anchor bug (`st3_bug = [B, C, D, A]`).
      Acts strictly on slots `{3rd, 4th}` and entities `{A, C, D}`!
  - `M_time` (Temporal State Selection in Op 4 Verdict):
      Queries the UNMENTIONED bystander `B` (who was explicitly displaced to 2nd in Move 2 when `A` stepped in front of `B`,
      and silently shifted back to 1st in Move 3 without `B` being named in Move 3's instruction!).
      * Balanced 50% `LIVE = YES / STALE = NO` (`b1y, b2y`: "Is B first?") and
        50% `LIVE = NO / STALE = YES` (`b1n, b2n`: "Is B second?") — so NO global YES/NO bias can ever help `M_time`!
      * `Check(st3_true) == Check(st3_bug) != Check(st2)` on 48/48 problems!

Strictly read-only on Stock Gemma 4 E2B; circuit localization runs ONLY on Fit Half 0 (`n=24`), leaving Unseen Half 1 (`n=24`)
100% untouched for Step 3B's out-of-sample RAM `memfd` double-dissociation tests.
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

ROOT = Path(__file__).resolve().parents[2]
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
    assert i1 > 0
    q[i1 - 1], q[i1] = q[i1], q[i1 - 1]
    st1 = list(q)

    q.remove(x2)
    q.insert(q.index(y2), x2)
    st2 = list(q)

    ix3_pre = q.index(x3)
    iy3_pre = q.index(y3)
    assert ix3_pre == 0 and iy3_pre == 2, f"Expected x3 at 0 and y3 at 2 in st2={st2}"
    q_true = list(q)
    q_true.remove(x3)
    q_true.insert(q_true.index(y3) + 1, x3)

    q_bug = list(q)
    q_bug.remove(x3)
    q_bug.insert(min(len(q_bug), iy3_pre + 1), x3)
    assert q_true != q_bug
    return st1, st2, q_true, q_bug


def build_bystander_48_panel() -> list[dict[str, Any]]:
    # 4 balanced unmentioned-bystander templates (2 YES-live, 2 NO-live):
    templates = [
        ("b1y", 2, 1, 0, 1, 2, 0, 1),  # ask q[0] == 1st? (LIVE=YES, STALE=NO)
        ("b1n", 2, 1, 0, 1, 2, 0, 2),  # ask q[0] == 2nd? (LIVE=NO,  STALE=YES)
        ("b2y", 1, 3, 1, 3, 0, 1, 1),  # ask q[1] == 1st? (LIVE=YES, STALE=NO)
        ("b2n", 1, 3, 1, 3, 0, 1, 2),  # ask q[1] == 2nd? (LIVE=NO,  STALE=YES)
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
        ("vessels", [
            (["Argos", "Beryl", "Comet", "Drake"], 0),
            (["envoy", "Falcon", "Heron", "Lotus"], 0),
            (["Nautilus", "Orion", "Pearl", "Raven"], 1),
            (["Sable", "Titan", "Valiant", "Zephyr"], 1),
        ]),
    ]
    # Clean titlecase on 'Envoy'
    domains[2][1][1][0][0] = "Envoy"

    ord_words = {1: "first", 2: "second", 3: "third", 4: "fourth"}
    cases = []
    for dom_name, grp_list in domains:
        for gi, (grp, half) in enumerate(grp_list):
            for tname, ix1, ix2, iy2, ix3, iy3, iask, pask in templates:
                cid = f"dd3-{dom_name[:3]}-h{half}-g{gi+1}-{tname}"
                x1, x2, y2, x3, y3, ask_p = grp[ix1], grp[ix2], grp[iy2], grp[ix3], grp[iy3], grp[iask]
                assert ask_p not in (x3, y3), f"Bystander {ask_p} must NOT appear in Op3 ({x3}, {y3})!"
                st1, st2, q_true, q_bug = simulate_with_unshifted_bug(grp, x1, x2, y2, x3, y3)

                v_true = "YES" if (q_true.index(ask_p) + 1 == pask) else "NO"
                v_bug = "YES" if (q_bug.index(ask_p) + 1 == pask) else "NO"
                v_stale = "YES" if (st2.index(ask_p) + 1 == pask) else "NO"
                assert v_true == v_bug and v_true != v_stale, f"Orthogonality failed on {cid}"

                if dom_name == "runners":
                    prompt = (
                        f"Four runners stand in line from front (first) to back (fourth): {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                        f"Three adjustments happen in sequence:\n"
                        f"- First, {x1} swaps places with the runner standing immediately in front of {x1}.\n"
                        f"- Second, {x2} steps out of line and reinserts immediately in front of {y2}.\n"
                        f"- Third, {x3} steps out of line and reinserts immediately behind {y3}.\n"
                        f"Is {ask_p} now standing {ord_words[pask]} from the front? Reason concisely step by step.\n"
                        f"End with two lines:\n"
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
                        f"Does {ask_p} end up in the {ord_words[pask]} slot from the left? Trace each move concisely.\n"
                        f"End with two lines:\n"
                        f"Final Order = <1st>, <2nd>, <3rd>, <4th>\n"
                        f"Verdict = YES or NO"
                    )
                else:
                    prompt = (
                        f"Four vessels wait in a harbor channel from lead (first) to stern (fourth): {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                        f"The harbor pilot reorders them in three maneuvers:\n"
                        f"1. Swap {x1} with the vessel immediately ahead of {x1}.\n"
                        f"2. Move {x2} out of formation and slot {x2} in immediately ahead of {y2}.\n"
                        f"3. Move {x3} out of formation and slot {x3} in immediately behind {y3}.\n"
                        f"Is {ask_p} now in the {ord_words[pask]} position from the lead? Trace each maneuver concisely.\n"
                        f"End with two lines:\n"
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
    got_ord = [w.strip(" *.,`<>") for w in om[-1].split(",")] if om else None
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

    m1 = re.search(r"(?i)(adjustment\s*1|move\s*1|maneuver\s*1|\b1\.\s*(?:first|exchange|swap|\*\*))", full)
    c1 = m1.start() if m1 else 5
    m2 = re.search(r"(?i)(adjustment\s*2|move\s*2|maneuver\s*2|\b2\.\s*(?:second|pull|move|\*\*))", full[c1 + 10:])
    c2 = (c1 + 10 + m2.start()) if m2 else -1
    m3 = re.search(r"(?i)(adjustment\s*3|move\s*3|maneuver\s*3|\b3\.\s*(?:third|pull|move|\*\*))", full[(c2 + 15 if c2 >= 0 else 40):])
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

    mv = list(re.finditer(r"(?i)verdict\*?\*?\s*[:=]\s*", full))
    t_op4 = max(0, c2t(mv[-1].end() - 1)) if mv else -1
    t_fin_eq = max(0, c2t(m_fin.end() - 1)) if m_fin else -1
    sp_fin = list(range(t_fin_eq + 1, t_op4)) if (t_fin_eq >= 0 and t_op4 > t_fin_eq) else []

    return {
        "op1": t_op1, "op2": t_op2, "op3": t_op3, "op4": t_op4, "fin_eq": t_fin_eq,
        "span_op2": sp2, "span_op3": sp3, "span_final_order": sp_fin,
    }


def analyze_half0_circuits(model: Gemma4TraceModel, fit_records: list[dict[str, Any]]) -> dict[str, Any]:
    n_rec = len(fit_records)
    head_live_minus_stale = np.zeros((n_rec, 35, 8), dtype=np.float64)
    turns_at_ev = np.zeros((n_rec, 70, 4, model.width), dtype=np.float64)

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

                for k_sub, (h_in, h_out) in enumerate(((x, a), (a, b))):
                    hin_e = h_in[ev_pos].double()
                    hout_e = h_out[ev_pos].double()
                    u_in = hin_e / torch.linalg.vector_norm(hin_e, dim=-1, keepdim=True).clamp_min(1e-12)
                    u_out = hout_e / torch.linalg.vector_norm(hout_e, dim=-1, keepdim=True).clamp_min(1e-12)
                    turns_at_ev[ri, 2 * l + k_sub] = (u_out - u_in).cpu().numpy()

                x = c * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c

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

        op_diff_vals = [-c_sim(Yp[i, 1], Yp[i, 2]) for i in range(n_rec)]
        tm_sel_vals = [c_sim(Yp[i, 3], Yp[i, 2]) - c_sim(Yp[i, 3], Yp[i, 1]) for i in range(n_rec)]

        auc_op = auroc([op_diff_vals[i] for i in op_ok_i], [op_diff_vals[i] for i in op_err_i])
        auc_tm = auroc([tm_sel_vals[i] for i in tm_ok_i], [tm_sel_vals[i] for i in tm_err_i])
        auc_op_on_tm = auroc([op_diff_vals[i] for i in tm_ok_i], [op_diff_vals[i] for i in tm_err_i])
        auc_tm_on_op = auroc([tm_sel_vals[i] for i in op_ok_i], [tm_sel_vals[i] for i in op_err_i])

        merge_prim.append({
            "merge": f"{l}{k_sub}", "layer": l, "kind": k_sub,
            "auroc_M_op": round(auc_op, 4),
            "auroc_M_time": round(auc_tm, 4),
            "cross_op_signal_on_time": round(auc_op_on_tm, 4),
            "cross_time_signal_on_op": round(auc_tm_on_op, 4),
        })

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
    panel = build_bystander_48_panel()

    work_dir = Path("/tmp/stage3a-v3-work")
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
        print(f"[Step 3A-v3] 48 generations completed in {time.monotonic()-t0:.1f}s", flush=True)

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
            n_end = sum(1 for x in hr if x["scores"]["ended"])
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
                f"  Half {half} (n={len(hr)}, ended={n_end}): TaskExact={n_both}/{len(hr)} | M_op={n_op_ok}/{len(hr)} (unshifted_bug={n_op_bug}) | "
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
    for m in circ["top15_op_merges_stage2"][:10]:
        print(f"  {m['merge']:4s} | AUROC(M_op)={m['auroc_M_op']:.4f} | cross_on_time={m['cross_op_signal_on_time']:.4f}")

    print("\n=== HALF-0 TOP STAGE-II MERGES FOR `M_time` (`0a`-DECONFOUNDED) ===")
    for m in circ["top15_time_merges_stage2"][:10]:
        print(f"  {m['merge']:4s} | AUROC(M_time)={m['auroc_M_time']:.4f} | cross_on_op={m['cross_time_signal_on_op']:.4f}")

    print("\n=== HALF-0 TOP STAGE-II ATTENTION HEADS FOR `M_time` (LIVE vs STALE SPAN ROUTING) ===")
    for h in circ["top15_stage2_temporal_heads"][:10]:
        print(f"  L{h['layer']:02d}.H{h['head']} | AUROC={h['auroc_live_vs_stale']:.4f} | OK={h['mean_ok']:+.5f} vs Stale={h['mean_stale']:+.5f}")

    save_payload = {
        "panel_count": len(records),
        "circuit_analysis_half0": circ,
        "records": [{k: v for k, v in r.items() if k != "full_seq"} for r in records],
    }
    (OUT_DIR / "step3a_v3_bystander_baseline.json").write_text(json.dumps(save_payload, indent=2) + "\n")
    print(f"\nSaved {OUT_DIR / 'step3a_v3_bystander_baseline.json'}", flush=True)


if __name__ == "__main__":
    main()
