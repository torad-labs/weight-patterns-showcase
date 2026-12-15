#!/usr/bin/env python3
"""Stage 3A: Orthogonal `2x2` Cohort & 280-Head Mechanistic Dissection of Operation Differentiation vs Temporal State Selection.

Strictly read-only on Stock Gemma 4 E2B (`0` training, `0` repo files touched).
Constructs a 48-problem panel (`24` Fit Half 0 + `24` Unseen Half 1 across 3 non-physics domains:
`Runners` [16], `Archivist Volumes` [16], `Server Jobs` [16]) where EVERY SINGLE PROBLEM independently measures:

  1. `M_op` (Operation Differentiation):
     `Op 2` inserts `X` immediately IN FRONT OF `Y`, whereas `Op 3` pulls `W` (currently sitting AHEAD of `Z`)
     and reinserts `W` immediately BEHIND `Z` (which shifts `Z` forward by 1 slot!).
     * `M_op = 1` iff the model's emitted `Op 3 / Final Order` (`L3_hat`) equals the true shifted order `L3_true`
       (vs `L3_unshifted_err` where `Z`'s shift was missed).

  2. `M_time` (Temporal State Selection):
     `Op 4` queries an item whose ordinal slot CHANGED between `L2` (`Op 2` result) and `L3` (`Op 3` result),
     with `Check(L2) != Check(L3_true)` AND `Check(L2) != Check(L3_unshifted_err)`!
     * `M_time = 1` iff the model's `Op 4` `Verdict` agrees with its OWN written current state `Check(L3_hat)`!
     * `M_time = 0` iff the model's `Op 4` `Verdict` reverts to its stale `Op 2` state `Check(L2)`!

Also extracts on Fit Half 0:
  - Exact 280-head (`35 layers x 8 heads`) attention mass from `t_Op4` onto `Op 3` state tokens vs `Op 2` state tokens,
    pinpointing which exact Stage-II heads execute Temporal State Selection vs Operation Differentiation!
  - Saves exact token sequences and event indices for Step 3B's zero-token computational BF16 double-dissociation edits.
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


def simulate_with_unshifted_bug(init_q: list[str], x1: str, x2: str, y2: str, x3: str, y3: str):
    q = list(init_q)
    i1 = q.index(x1)
    if i1 > 0:
        q[i1 - 1], q[i1] = q[i1], q[i1 - 1]
    st1 = list(q)

    q.remove(x2)
    q.insert(q.index(y2), x2)
    st2 = list(q)

    # True Op 3: remove x3 first, then insert behind y3's NEW index!
    ix3_pre = q.index(x3)
    iy3_pre = q.index(y3)
    assert ix3_pre < iy3_pre and (iy3_pre - ix3_pre == 1 or iy3_pre < 3), "Need x3 ahead of y3!"
    q_true = list(q)
    q_true.remove(x3)
    q_true.insert(q_true.index(y3) + 1, x3)

    # Unshifted-anchor bug: insert x3 at `iy3_pre + 1` in the post-removal list (forgetting y3 shifted left by 1)!
    q_bug = list(q)
    q_bug.remove(x3)
    q_bug.insert(min(len(q_bug), iy3_pre + 1), x3)
    assert q_true != q_bug, f"Expected distinct true vs unshifted-bug order: {q_true} vs {q_bug}"
    return st1, st2, q_true, q_bug


def build_orthogonal_48_panel() -> list[dict[str, Any]]:
    """Build 48 mathematically verified `2x2`-orthogonal problems (24 Half 0 Fit + 24 Half 1 Unseen)."""
    # 4 orthogonal relational templates where:
    #   - `x3` is strictly ahead of `y3` in `st2` AND `y3` is NOT last in `st2` (so `q_true != q_bug` ALWAYS!), AND
    #   - The queried item `ask_p` has `pos(ask_p in st2) != pos(ask_p in q_true)` AND
    #     `Check(st2) != Check(q_true)` AND `Check(st2) != Check(q_bug)`!
    # Let's verify all 4 templates mathematically via assertions right below!
    #
    # T0: init [0,1,2,3]
    #   Op1: swap q[2] with front -> [0,2,1,3]
    #   Op2: q[3] in front of q[0] -> st2 = [3, 0, 2, 1]  (q[2] is 3rd, q[0] is 2nd)
    #   Op3: q[0] (at idx 1) behind q[2] (at idx 2):
    #        q_true = [3, 2, 0, 1] (q[2] is 2nd, q[0] is 3rd!)
    #        q_bug  = [3, 2, 1, 0] (q[2] is 2nd, q[0] is 4th!)
    #   QueryA (ask q[2] == 2nd?): st2 -> NO (3rd), q_true -> YES (2nd), q_bug -> YES (2nd)! (100% orthogonal YES-target!)
    #   QueryB (ask q[2] == 3rd?): st2 -> YES (3rd), q_true -> NO (2nd), q_bug -> NO (2nd)! (100% orthogonal NO-target!)
    #
    # T1: init [0,1,2,3]
    #   Op1: swap q[1] with front -> [1,0,2,3]
    #   Op2: q[3] in front of q[1] -> st2 = [3, 1, 0, 2]  (q[0] is 3rd, q[1] is 2nd)
    #   Op3: q[1] (at idx 1) behind q[0] (at idx 2):
    #        q_true = [3, 0, 1, 2] (q[0] is 2nd!)
    #        q_bug  = [3, 0, 2, 1] (q[0] is 2nd!)
    #   QueryA (ask q[0] == 2nd?): st2 -> NO (3rd), q_true -> YES (2nd), q_bug -> YES (2nd)!
    #   QueryB (ask q[0] == 3rd?): st2 -> YES (3rd), q_true -> NO (2nd), q_bug -> NO (2nd)!
    #
    # T2: init [0,1,2,3]
    #   Op1: swap q[3] with front -> [0,1,3,2]
    #   Op2: q[3] in front of q[1] -> st2 = [0, 3, 1, 2]  (q[3] is 2nd, q[0] is 1st)
    #   Op3: q[0] (at idx 0) behind q[3] (at idx 1):
    #        q_true = [3, 0, 1, 2] (q[3] is 1st!)
    #        q_bug  = [3, 1, 0, 2] (q[3] is 1st!)
    #   QueryA (ask q[3] == 1st?): st2 -> NO (2nd), q_true -> YES (1st), q_bug -> YES (1st)!
    #   QueryB (ask q[3] == 2nd?): st2 -> YES (2nd), q_true -> NO (1st), q_bug -> NO (1st)!

    templates = [
        ("t0y", 2, 3, 0, 0, 2, 2, 2),  # ask q[2] == 2nd (true=YES, stale=NO)
        ("t0n", 2, 3, 0, 0, 2, 2, 3),  # ask q[2] == 3rd (true=NO,  stale=YES)
        ("t1y", 1, 3, 1, 1, 0, 0, 2),  # ask q[0] == 2nd (true=YES, stale=NO)
        ("t2y", 3, 3, 1, 0, 3, 3, 1),  # ask q[3] == 1st (true=YES, stale=NO)
    ]

    domains = [
        ("runners", [
            # Half 0 (2 tuples x 4 = 8)
            (["Ada", "Ben", "Cy", "Dev"], 0),
            (["Eva", "Fin", "Gus", "Hal"], 0),
            # Half 1 Unseen (2 tuples x 4 = 8)
            (["Ivy", "Jay", "Kai", "Leo"], 1),
            (["Mia", "Ned", "Oli", "Pia"], 1),
        ]),
        ("volumes", [
            # Half 0 (2 tuples x 4 = 8)
            (["Atlas", "peer_agent", "Diary", "Folio"], 0),
            (["Index", "Ledger", "Manual", "Primer"], 0),
            # Half 1 Unseen (2 tuples x 4 = 8)
            (["Album", "Brief", "Chart", "Draft"], 1),
            (["Guide", "Journal", "Lexicon", "Scroll"], 1),
        ]),
        ("jobs", [
            # Half 0 (2 tuples x 4 = 8)
            (["Alpha", "Beta", "Delta", "Gamma"], 0),
            (["backup", "compile", "deploy", "index"], 0),
            # Half 1 Unseen (2 tuples x 4 = 8)
            (["Omega", "Sigma", "Theta", "Zeta"], 1),
            (["audit", "export", "ingest", "verify"], 1),
        ]),
    ]

    ord_words = {1: "first", 2: "second", 3: "third", 4: "fourth"}
    cases = []

    for dom_name, grp_list in domains:
        for gi, (grp, half) in enumerate(grp_list):
            for tname, ix1, ix2, iy2, ix3, iy3, iask, pask in templates:
                cid = f"dd-{dom_name[:3]}-h{half}-g{gi+1}-{tname}"
                x1, x2, y2, x3, y3, ask_p = grp[ix1], grp[ix2], grp[iy2], grp[ix3], grp[iy3], grp[iask]
                st1, st2, q_true, q_bug = simulate_with_unshifted_bug(grp, x1, x2, y2, x3, y3)

                v_true = "YES" if (q_true.index(ask_p) + 1 == pask) else "NO"
                v_bug = "YES" if (q_bug.index(ask_p) + 1 == pask) else "NO"
                v_stale = "YES" if (st2.index(ask_p) + 1 == pask) else "NO"
                # Crucial orthogonality assertion: live answer is IDENTICAL whether Op3 got `q_true` or `q_bug`,
                # and OPPOSITE to stale `st2`!
                assert v_true == v_bug and v_true != v_stale, f"Orthogonality failed on {cid}: {v_true}, {v_bug}, {v_stale}"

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
                        f"A server scheduler holds four tasks from highest (first) to lowest (fourth) priority: {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                        f"Three queue updates execute in order:\n"
                        f"1. Swap {x1} with the task immediately ahead of {x1} in priority.\n"
                        f"2. Remove {x2} from the queue and reinsert it immediately ahead of {y2}.\n"
                        f"3. Remove {x3} from the queue and reinsert it immediately behind {y3}.\n"
                        f"Is {ask_p} now in the {ord_words[pask]} priority slot? Trace each update concisely.\n"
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
    got_ord = [w.strip(" *.,`") for w in om[-1].split(",")] if om else None
    vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", content, flags=re.IGNORECASE)
    got_verd = vm[-1].upper() if vm else None

    tr = c["truth"]
    ask_p, pask = c["ask_p"], int(c["pos_ask"])

    # 1. Operation Differentiation (`M_op`): did `got_ord` execute the true shifted Op 3 (`st3_true`)?
    op_ok = (ended and got_ord is not None and [x.lower() for x in got_ord] == [x.lower() for x in tr["st3_true"]])
    op_unshifted_bug = (ended and got_ord is not None and [x.lower() for x in got_ord] == [x.lower() for x in tr["st3_bug"]])

    # 2. Temporal State Selection (`M_time`): does `got_verd` match the model's OWN emitted `got_ord` (`live`) vs `st2` (`stale`)?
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

    m1 = re.search(r"(?i)(adjustment\s*1|move\s*1|update\s*1|\b1\.\s*(?:first|exchange|swap|\*\*))", full)
    c1 = m1.start() if m1 else 5
    m2 = re.search(r"(?i)(adjustment\s*2|move\s*2|update\s*2|\b2\.\s*(?:second|pull|remove|\*\*))", full[c1 + 10:])
    c2 = (c1 + 10 + m2.start()) if m2 else -1
    m3 = re.search(r"(?i)(adjustment\s*3|move\s*3|update\s*3|\b3\.\s*(?:third|pull|remove|\*\*))", full[(c2 + 15 if c2 >= 0 else 40):])
    c3 = ((c2 + 15 if c2 >= 0 else 40) + m3.start()) if m3 else -1
    m_fin = re.search(r"(?i)(final\s*order\s*[:=])", full)
    c_fin = m_fin.start() if m_fin else len(full)

    def find_colon_and_span(seg_start: int, seg_end: int) -> tuple[int, list[int]]:
        if seg_start < 0 or seg_end <= seg_start:
            return -1, []
        seg = full[seg_start:seg_end]
        mo = list(re.finditer(r"(?i)(?:order|line|shelf|arrangement|queue|priority|becomes|is)[^:\n]{0,30}:\s*", seg))
        if mo:
            ch_colon = seg_start + mo[-1].end() - 1
            t_col = max(0, c2t(ch_colon))
            # Next ~12 tokens right after `:` are the emitted 4-item state tuple!
            t_end = min(len(gen_toks) - 1, c2t(min(seg_end - 1, ch_colon + 45)))
            span = list(range(t_col + 1, max(t_col + 2, t_end + 1)))
            return t_col, span
        t_mid = max(0, c2t((seg_start + seg_end) // 2))
        return t_mid, list(range(t_mid + 1, min(len(gen_toks), t_mid + 10)))

    t_op1, sp1 = find_colon_and_span(c1, c2 if c2 > c1 else c_fin)
    t_op2, sp2 = find_colon_and_span(c2, c3 if c2 >= 0 and c3 > c2 else c_fin) if c2 >= 0 else (-1, [])
    t_op3, sp3 = find_colon_and_span(c3, c_fin) if c3 >= 0 else (-1, [])

    # Also include `Final Order = ...` span right before `Verdict =` as part of live Op3 state!
    mv = list(re.finditer(r"(?i)verdict\*?\*?\s*[:=]\s*", full))
    t_op4 = max(0, c2t(mv[-1].end() - 1)) if mv else -1
    t_fin_order = c2t(c_fin) if m_fin else -1
    sp_fin = list(range(t_fin_order, t_op4)) if (t_fin_order >= 0 and t_op4 > t_fin_order) else []

    return {"op1": t_op1, "op2": t_op2, "op3": t_op3, "op4": t_op4,
            "span_op2": sp2, "span_op3": sp3, "span_final_order": sp_fin}


def inspect_280_heads_temporal_routing(model: Gemma4TraceModel, fit_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute exact per-head (`35 x 8 = 280`) attention mass from `t_Op4` onto `span_op3` (live) vs `span_op2` (stale)."""
    head_live_minus_stale = np.zeros((len(fit_records), 35, 8), dtype=np.float64)

    with torch.no_grad():
        for ri, rec in enumerate(fit_records):
            toks = rec["full_seq"]
            length = len(toks)
            p0 = rec["p_len"] - 1
            ev = rec["events"]
            q_pos = p0 + ev["op4"]
            sp2_pos = [p0 + s for s in ev["span_op2"] if p0 + s < q_pos]
            sp3_pos = [p0 + s for s in ev["span_op3"] if p0 + s < q_pos]

            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            cache = {}
            for l in range(model.layers):
                if l < model.keys_from:
                    cache[l] = model.keys(l, x, length)
                k, v = cache[model.keys_of(l)]

                # Compute exact attention probabilities at `q_pos` across all 8 heads!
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
                probs = torch.softmax(scores, dim=-1)[:, 0, :].double().cpu().numpy()  # (8, length)

                if sp2_pos and sp3_pos:
                    m3 = probs[:, sp3_pos].sum(axis=1)
                    m2 = probs[:, sp2_pos].sum(axis=1)
                    head_live_minus_stale[ri, l, :] = m3 - m2

                a = x + model.attention(l, x, length, k, v)
                b = a + model.feed_forward(l, a)
                c = b + model.third(l, b, per[:, l])
                x = c * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c

    live_idx = [i for i, r in enumerate(fit_records) if r["scores"]["time_live"] is True]
    stale_idx = [i for i, r in enumerate(fit_records) if r["scores"]["time_stale_op2"] is True]
    head_summary = []
    for l in range(35):
        for h in range(8):
            lv = [head_live_minus_stale[i, l, h] for i in live_idx]
            sv = [head_live_minus_stale[i, l, h] for i in stale_idx]
            gap = float(np.mean(lv) - np.mean(sv)) if (lv and sv) else float(np.mean(lv))
            head_summary.append({
                "layer": l, "head": h,
                "mean_live_minus_stale_on_OK": round(float(np.mean(lv)), 5) if lv else 0.0,
                "mean_live_minus_stale_on_StaleErr": round(float(np.mean(sv)), 5) if sv else 0.0,
                "gap_OK_minus_Stale": round(gap, 5),
            })
    head_summary.sort(key=lambda x: x["gap_OK_minus_Stale"], reverse=True)
    return head_summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    panel = build_orthogonal_48_panel()

    work_dir = Path("/tmp/stage3a-work")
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
        print(f"[Step 3A] 48 orthogonal Stock generations completed in {time.monotonic()-t0:.1f}s", flush=True)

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
            # Crucial 2x2 cell counts!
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

        # Inspect 280-head attention routing on Half 0!
        fit_valid = [
            x for x in records
            if x["half"] == 0 and x["scores"]["ended"] and min(x["events"]["op1"], x["events"]["op2"], x["events"]["op3"], x["events"]["op4"]) >= 0
        ]
        tensors = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
        architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, sorted(active_toks), device="cuda:0")
        top_heads = inspect_280_heads_temporal_routing(model, fit_valid)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== TOP 12 ATTENTION HEADS (OUT OF 280) DISTINGUISHING LIVE `Op3` SPAN OVER STALE `Op2` SPAN AT `t_Op4` ===")
    for hrec in top_heads[:12]:
        print(
            f"  L{hrec['layer']:02d}.H{hrec['head']} | OK(m3-m2)={hrec['mean_live_minus_stale_on_OK']:+.5f} "
            f"vs StaleErr(m3-m2)={hrec['mean_live_minus_stale_on_StaleErr']:+.5f} | Gap={hrec['gap_OK_minus_Stale']:+.5f}"
        )

    # Save cohort + baseline records for Step 3B!
    save_payload = {
        "panel_count": len(records),
        "top20_temporal_heads": top_heads[:20],
        "records": [
            {k: v for k, v in r.items() if k != "full_seq"}
            for r in records
        ],
    }
    (OUT_DIR / "step3a_baseline_and_heads.json").write_text(json.dumps(save_payload, indent=2) + "\n")
    print(f"\nSaved {OUT_DIR / 'step3a_baseline_and_heads.json'}", flush=True)


if __name__ == "__main__":
    main()
