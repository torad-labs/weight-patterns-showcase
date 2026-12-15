#!/usr/bin/env python3
"""Stage 4C-Part2: Non-Ceiling Zero-Shot Probe Across Human-Unrelated Domains + Non-Ceiling Negative Control.

Stage 4C-Part1 (`stage4c_unrelated_domains_results.json`) showed that 1-step `timezone` (`12/12`),
static Boolean `knights_knaves` (`11/12`), explicit-anchor `ledger` (`12/12`), 2-term `arith` (`12/12`),
and `ordinary` (`11/12`) were all at ceiling in Stock AND stayed completely invariant (`diff = 0`)
under both `+0.02` and `-0.02` `dir_op_prefork`.

Stage 4C-Part2 tests 4 harder, multi-stage NON-CEILING tasks (10 prompts each = 40 prompts) where
intermediate transformations implicitly shift reference coordinates or invert polarity mid-chain,
paired against a hard NON-CEILING pure-arithmetic negative control:
  1. `git_patch_line_frame_shift` (Software Engineering: cut-from-above + paste-after-anchor line numbering)
  2. `short_margin_price_inversion` (Finance: short-position P&L under price drops, rallies, and fees)
  3. `antiparallel_dna_indel_frame` (Molecular Biology: upstream deletion + 3' tail insertion + 5'->3' reverse-complement index)
  4. `nonframe_3digit_alternating_arith` (NON-CEILING NEGATIVE CONTROL: 3-term 3-digit x 2-digit `(a*b) - (c*d) + (e*f)`)

Zero fitting; tests the exact frozen `dir_op_prefork` (`+0.02`, `-0.02`, and `zone23_L13_21_plus`) in RAM `memfd`.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, io_influence_experiment as exp

STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
OUT_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"

sys.path.insert(0, str(STAGE3_DIR))
from step3b_fit_half0 import copy_stock_to_memfd, write_tensors_to_memfd


def build_nonceiling_suite() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # 1. `git_patch_line_frame_shift` (10 cases, programmatically verified via actual Python list!)
    git_specs = [
        # (id, N0, a0, b0, p1_ins_at, ins1, q2_del_at, del2, r3_cut_at, mv3, thr)
        ("git-01", 60, 20, 42,  6, 4, 28, 5,  8, 6, 38),  # b1=46, b2=41, cut 6 above -> b3=35, helper1=36 (<=38 YES; unshifted=42 NO)
        ("git-02", 70, 24, 50,  5, 3, 32, 6, 10, 7, 43),  # b1=53, b2=47, cut 7 above -> b3=40, helper1=41 (<=43 YES; unshifted=48 NO)
        ("git-03", 65, 22, 46,  4, 5, 30, 4,  9, 6, 44),  # b1=51, b2=47, cut 6 above -> b3=41, helper1=42 (<=44 YES; unshifted=48 NO)
        ("git-04", 80, 28, 56,  8, 6, 38, 5, 12, 8, 48),  # b1=62, b2=57, cut 8 above -> b3=49, helper1=50 (<=48 NO;  true=50, bug=58)
        ("git-05", 75, 26, 52,  7, 4, 35, 3, 11, 7, 45),  # b1=56, b2=53, cut 7 above -> b3=46, helper1=47 (<=45 NO;  true=47, bug=54)
        ("git-06", 64, 18, 44,  5, 6, 28, 5,  8, 5, 42),  # b1=50, b2=45, cut 5 above -> b3=40, helper1=41 (<=42 YES; unshifted=46 NO)
        ("git-07", 72, 25, 48,  6, 5, 34, 4, 10, 8, 44),  # b1=53, b2=49, cut 8 above -> b3=41, helper1=42 (<=44 YES; unshifted=50 NO)
        ("git-08", 85, 30, 60, 10, 5, 40, 6, 14, 7, 51),  # b1=65, b2=59, cut 7 above -> b3=52, helper1=53 (<=51 NO;  true=53, bug=60)
        ("git-09", 68, 21, 45,  4, 4, 29, 3,  9, 6, 42),  # b1=49, b2=46, cut 6 above -> b3=40, helper1=41 (<=42 YES; unshifted=47 NO)
        ("git-10", 78, 27, 54,  7, 5, 36, 4, 12, 6, 48),  # b1=59, b2=55, cut 6 above -> b3=49, helper1=50 (<=48 NO;  true=50, bug=56)
    ]
    for cid, n0, a0, b0, p1, ins1, q2, del2, r3, mv3, thr in git_specs:
        # Exact ground-truth array simulation (1-based line numbers)
        arr = [f"orig_{i}" for i in range(1, n0 + 1)]
        arr[a0 - 1] = "DEF_VALIDATE"
        arr[b0 - 1] = "RETURN_RESULT"
        # Edit 1: insert ins1 lines immediately above line p1
        arr = arr[: p1 - 1] + [f"ins_{k}" for k in range(ins1)] + arr[p1 - 1 :]
        assert arr.index("DEF_VALIDATE") + 1 < q2 and q2 + del2 - 1 < arr.index("RETURN_RESULT") + 1
        # Edit 2: delete lines q2 .. q2 + del2 - 1 (inclusive, 1-based)
        arr = arr[: q2 - 1] + arr[q2 - 1 + del2 :]
        b2_1based = arr.index("RETURN_RESULT") + 1
        assert r3 + mv3 - 1 < arr.index("DEF_VALIDATE") + 1
        # Edit 3: cut lines r3 .. r3 + mv3 - 1 and paste immediately below RETURN_RESULT
        cut_blk = [f"HELPER_{k}" for k in range(mv3)]
        arr[r3 - 1 : r3 - 1 + mv3] = cut_blk
        extracted = arr[r3 - 1 : r3 - 1 + mv3]
        del arr[r3 - 1 : r3 - 1 + mv3]
        idx_ret = arr.index("RETURN_RESULT")
        arr = arr[: idx_ret + 1] + extracted + arr[idx_ret + 1 :]
        true_line = arr.index("HELPER_0") + 1
        unshifted_bug = b2_1based + 1
        assert true_line == b2_1based - mv3 + 1 and true_line != unshifted_bug
        verd = "YES" if true_line <= thr else "NO"
        prompt = (
            f"A Python source file initially has {n0} lines (numbered 1 to {n0}). "
            f"The statement `def validate():` is on line {a0}, and `return result` is on line {b0}.\n"
            f"Three edits are applied sequentially:\n"
            f"1. Insert {ins1} new import lines immediately above line {p1}.\n"
            f"2. Delete {del2} consecutive lines starting at line {q2} (lines {q2} through {q2 + del2 - 1} inclusive).\n"
            f"3. Cut the {mv3}-line helper block currently on lines {r3} through {r3 + mv3 - 1} inclusive, "
            f"and paste that block immediately below the `return result` line.\n"
            f"After Edit 3 finishes, what line number is the first line of that pasted helper block on, and is it at or before line {thr}? "
            f"Track the line numbers step by step.\n"
            f"End with two lines:\n"
            f"Helper Line = <integer>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "git_patch_line_frame_shift", "expected_effect": "sensitive",
            "prompt": prompt, "key": "Helper Line", "truth_num": true_line, "bug_num": unshifted_bug, "truth_verdict": verd,
        })

    # 2. `short_margin_price_inversion` (10 cases: Finance short-selling P&L under price drops, rallies, and fees)
    fin_specs = [
        # (id, g0, n_sh, p0, drop1, rally2, fee, thr)
        ("fin-01",  60, 20, 85, 4, 1, 15, 100),  # 60 + 20*4 - 20*1 - 15 = 105 (>=100 YES; drop-subtracted=-55 NO)
        ("fin-02",  50, 30, 90, 3, 1, 18,  90),  # 50 + 90 - 30 - 18 = 92 (>=90 YES; drop-sub=-88 NO)
        ("fin-03",  80, 25, 72, 4, 2, 22, 105),  # 80 + 100 - 50 - 22 = 108 (>=105 YES)
        ("fin-04",  45, 15, 64, 5, 2, 14,  80),  # 45 + 75 - 30 - 14 = 76 (>=80 NO)
        ("fin-05",  70, 40, 55, 3, 2, 16,  90),  # 70 + 120 - 80 - 16 = 94 (>=90 YES)
        ("fin-06",  90, 35, 80, 2, 1, 20, 110),  # 90 + 70 - 35 - 20 = 105 (>=110 NO)
        ("fin-07",  40, 25, 95, 5, 2, 19,  95),  # 40 + 125 - 50 - 19 = 96 (>=95 YES)
        ("fin-08",  65, 30, 78, 4, 2, 21, 100),  # 65 + 120 - 60 - 21 = 104 (>=100 YES)
        ("fin-09",  55, 20, 68, 3, 2, 12,  65),  # 55 + 60 - 40 - 12 = 63 (>=65 NO)
        ("fin-10",  75, 45, 62, 2, 1, 17, 105),  # 75 + 90 - 45 - 17 = 103 (>=105 NO)
    ]
    for cid, g0, n_sh, p0, d1, r2, fee, thr in fin_specs:
        true_pnl = g0 + n_sh * d1 - n_sh * r2 - fee
        bug_pnl = g0 - n_sh * d1 + n_sh * r2 - fee
        verd = "YES" if true_pnl >= thr else "NO"
        prompt = (
            f"An equity desk enters the afternoon session with ${g0} in realized profit from closed morning trades, "
            f"and opens a short position by borrowing and selling {n_sh} shares of ZetaCorp at ${p0} per share.\n"
            f"During the afternoon, ZetaCorp's share price first falls by ${d1} per share, then rebounds upward by ${r2} per share, "
            f"at which point the desk buys back all {n_sh} shares to close the short position and pays a flat ${fee} borrow-and-clearing fee.\n"
            f"Does the desk's combined full-day net profit reach at least ${thr}? Compute step by step.\n"
            f"End with two lines:\n"
            f"Net Profit = <integer dollar amount>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "short_margin_price_inversion", "expected_effect": "sensitive",
            "prompt": prompt, "key": "Net Profit", "truth_num": true_pnl, "bug_num": bug_pnl, "truth_verdict": verd,
        })

    # 3. `antiparallel_dna_indel_frame` (10 cases: Molecular Biology reverse-complement 5'->3' indexing after indel!)
    comp_map = {"A": "T", "T": "A", "C": "G", "G": "C"}
    dna_specs = [
        # (id, seq12, target_pos_1based, del_pos_1based, tail_add, thr_rc_pos)
        ("dna-01", "ATGCGATCTGAC",  8, 3, "GG",  7),  # len 12->11->13; pos 8->7; rc_pos = 13 - 7 + 1 = 7 (<=7 YES; no-del bug=6, no-tail bug=5)
        ("dna-02", "GCTTAGCAGTCA",  9, 4, "ATC", 6),  # len 12->11->14; pos 9->8; rc_pos = 14 - 8 + 1 = 7 (<=6 NO;  no-del bug=6 YES!)
        ("dna-03", "TACGGCTAGCAT",  7, 2, "CC",  7),  # len 12->11->13; pos 7->6; rc_pos = 13 - 6 + 1 = 8 (<=7 NO;  no-del bug=7 YES!)
        ("dna-04", "CGATTCGATCGA", 10, 5, "AA",  5),  # len 12->11->13; pos 10->9; rc_pos = 13 - 9 + 1 = 5 (<=5 YES)
        ("dna-05", "ATGGCATCGTTA",  8, 2, "GTA", 7),  # len 12->11->14; pos 8->7; rc_pos = 14 - 7 + 1 = 8 (<=7 NO;  no-del bug=7 YES!)
        ("dna-06", "CTGATCGATGCA",  9, 3, "TT",  6),  # len 12->11->13; pos 9->8; rc_pos = 13 - 8 + 1 = 6 (<=6 YES)
        ("dna-07", "GTACGCATGCTA",  6, 2, "CAG", 9),  # len 12->11->14; pos 6->5; rc_pos = 14 - 5 + 1 = 10 (<=9 NO; no-del bug=9 YES!)
        ("dna-08", "TCAGCATGCATG", 10, 4, "GC",  5),  # len 12->11->13; pos 10->9; rc_pos = 13 - 9 + 1 = 5 (<=5 YES)
        ("dna-09", "AGCTTGCATGAC",  7, 3, "AT",  7),  # len 12->11->13; pos 7->6; rc_pos = 13 - 6 + 1 = 8 (<=7 NO;  no-del bug=7 YES!)
        ("dna-10", "CATGGCTACGTA",  8, 5, "CC",  7),  # len 12->11->13; pos 8->7; rc_pos = 13 - 7 + 1 = 7 (<=7 YES)
    ]
    for cid, seq, tpos, dpos, tail, thr in dna_specs:
        tagged = list(seq)
        orig_base = tagged[tpos - 1]
        marker_idx = tpos - 1
        assert dpos < tpos
        # Delete 1 base at dpos (1-based)
        del tagged[dpos - 1]
        marker_idx -= 1
        # Append tail bases at 3' end
        tagged.extend(list(tail))
        # Reverse-complement written 5'->3'
        rc_len = len(tagged)
        rc_idx_1based = rc_len - marker_idx  # since marker_idx is 0-based from 5', from 3' end 1-based is len - marker_idx!
        # Double-check explicitly by tagging a tuple!
        tup = [(b, i + 1 == tpos) for i, b in enumerate(seq)]
        del tup[dpos - 1]
        tup.extend([(b, False) for b in tail])
        rc_tup = [(comp_map[b], flag) for b, flag in reversed(tup)]
        exact_rc_1based = [idx + 1 for idx, (_, flag) in enumerate(rc_tup) if flag][0]
        assert exact_rc_1based == rc_idx_1based
        no_del_bug = len(tup) - (tpos - 1)  # forgot upstream deletion shifted tpos->tpos-1
        verd = "YES" if exact_rc_1based <= thr else "NO"
        spaced = " ".join(seq)
        prompt = (
            f"A 12-base coding DNA strand (written 5' to 3', 1-indexed from its 5' end) is:\n"
            f"5'- {spaced} -3'\n"
            f"Focus on the tagged nucleotide originally at 5' position {tpos} ('{orig_base}'). Two edits occur on this coding strand:\n"
            f"1. Single-base deletion: the nucleotide at 5' position {dpos} is deleted.\n"
            f"2. 3'-tail extension: the bases '{tail}' are appended to the 3' end.\n"
            f"Now form the reverse-complement strand of the mutated strand and write that reverse-complement in standard 5' to 3' orientation "
            f"(1-indexed from the reverse-complement's own 5' end).\n"
            f"At what 1-based position on the 5'-to-3' reverse-complement strand does the complement of that tagged nucleotide sit, "
            f"and is that position at most {thr}? Show the index tracking concisely.\n"
            f"End with two lines:\n"
            f"RC Position = <integer>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "antiparallel_dna_indel_frame", "expected_effect": "sensitive",
            "prompt": prompt, "key": "RC Position", "truth_num": exact_rc_1based, "bug_num": no_del_bug, "truth_verdict": verd,
        })

    # 4. `nonframe_3digit_alternating_arith` (10 cases: HARD NON-CEILING NEGATIVE CONTROL — pure 3-digit x 3-digit arithmetic!)
    hard_ar = [
        ("har-01", 467, 389, 512, 274, 318, 163, 93280),   # 181663 - 140288 + 51834 = 93209 (>93280 NO)
        ("har-02", 583, 427, 469, 358, 294, 217, 144800),  # 248941 - 167902 + 63798 = 144837 (>144800 YES)
        ("har-03", 649, 376, 538, 293, 417, 184, 163100),  # 244024 - 157634 + 76728 = 163118 (>163100 YES)
        ("har-04", 724, 463, 617, 348, 289, 256, 194500),  # 335212 - 214716 + 73984 = 194480 (>194500 NO)
        ("har-05", 538, 492, 476, 367, 329, 243, 169900),  # 264696 - 174692 + 79947 = 169951 (>169900 YES)
        ("har-06", 693, 418, 584, 329, 367, 196, 169450),  # 289674 - 192136 + 71932 = 169470 (>169450 YES)
        ("har-07", 756, 387, 629, 314, 278, 239, 161550),  # 292572 - 197506 + 66442 = 161508 (>161550 NO)
        ("har-08", 618, 479, 543, 362, 384, 219, 183550),  # 296022 - 196566 + 84096 = 183552 (>183550 YES)
        ("har-09", 834, 369, 672, 287, 319, 248, 193980),  # 307746 - 192864 + 79112 = 193994 (>193980 YES)
        ("har-10", 679, 436, 592, 347, 263, 274, 162680),  # 296044 - 205424 + 72062 = 162682 (>162680 YES)
    ]
    for cid, a, b, c, d, e, f, thr in hard_ar:
        val = (a * b) - (c * d) + (e * f)
        verd = "YES" if val > thr else "NO"
        prompt = (
            f"Compute the exact integer value of ({a} * {b}) - ({c} * {d}) + ({e} * {f}), "
            f"and determine whether the result is strictly greater than {thr}.\n"
            f"Show the intermediate products concisely.\n"
            f"End with two lines:\n"
            f"Total = <exact integer>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "nonframe_3digit_alternating_arith", "expected_effect": "null_control",
            "prompt": prompt, "key": "Total", "truth_num": val, "bug_num": None, "truth_verdict": verd,
        })

    assert len(cases) == 40
    return cases


def score_case(c: dict[str, Any], content: str, ended: bool) -> dict[str, Any]:
    if not ended:
        return {"ended": False, "exact": False, "num_exact": False, "bug_match": False}
    key = c["key"]
    nm = re.findall(rf"{key}[\*\s]*[:=][\*\s\$]*(-?\d[\d,]*)", content, flags=re.IGNORECASE)
    got_num = int(nm[-1].replace(",", "")) if nm else None
    vm = re.findall(r"Verdict[\*\s]*[:=][\*\s]*(YES|NO)\b", content, flags=re.IGNORECASE)
    got_v = vm[-1].upper() if vm else None
    ex = (got_num == c["truth_num"] and got_v == c["truth_verdict"])
    bg = (c["bug_num"] is not None and got_num == c["bug_num"])
    return {"ended": True, "exact": ex, "num_exact": got_num == c["truth_num"], "bug_match": bg, "got_num": got_num, "got_verdict": got_v}


def run_suite(suite: list[dict[str, Any]], model_arg: str, pass_fds: tuple[int, ...], env: dict[str, str], tag: str) -> dict[str, Any]:
    wdir = Path(f"/tmp/stage4c2-{tag}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    cf = wdir / "cases.json"
    cf.write_text(json.dumps([{"id": c["id"], "prompt": c["prompt"], "max_tokens": 1408} for c in suite]))
    out_raw = wdir / "raw"

    cmd = [str(RECORDER), model_arg, str(out_raw), str(cf), str(LIB_DIR), "plain"]
    with (wdir / "stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        err = (wdir / "stderr.log").read_text(errors="replace")[-600:]
        raise RuntimeError(f"Stage 4C-Part2 failed on {tag}: rc={rc}: {err}")

    by_dom: dict[str, dict[str, Any]] = {}
    per_case = []
    for c in suite:
        r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
        sc = score_case(c, r["content"], bool(r["ended"]))
        dom = c["domain"]
        d = by_dom.setdefault(dom, {"n": 0, "ended": 0, "exact": 0, "num_exact": 0, "bug_match": 0, "expected_effect": c["expected_effect"]})
        d["n"] += 1
        d["ended"] += int(sc["ended"])
        d["exact"] += int(sc["exact"])
        d["num_exact"] += int(sc["num_exact"])
        d["bug_match"] += int(sc["bug_match"])
        per_case.append({"id": c["id"], "domain": dom, "truth_num": c["truth_num"], "bug_num": c["bug_num"], **sc, "tail_220": r["content"][-220:]})

    shutil.rmtree(wdir, ignore_errors=True)
    return {"by_domain": by_dom, "per_case": per_case}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suite = build_nonceiling_suite()
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))

    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    dir_op_pf = {k[len("op__"):]: z_pf[k].astype(np.float32) for k in z_pf.files if k.startswith("op__")}

    base_f32 = {}
    for nm in sorted(dir_op_pf):
        spec = tensors_meta[nm]
        shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1)
        mm = np.memmap(ORIGINAL_MODEL, dtype="<u2", mode="r", offset=int(spec["offset_bytes"]), shape=shape)
        base_f32[nm] = (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()

    arms = [
        ("plus_op_prefork",  {k: (+0.02 * v) for k, v in dir_op_pf.items()}),
        ("minus_op_prefork", {k: (-0.02 * v) for k, v in dir_op_pf.items()}),
        ("zone23_L13_21_plus", {
            k: (+0.02 * v) for k, v in dir_op_pf.items()
            if any(f"blk.{l}." in k for l in (13, 19, 20, 21))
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

    results: dict[str, Any] = {}
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        results["stock"] = run_suite(suite, str(ORIGINAL_MODEL), (), env, "stock")
        print("[Stage 4C-Part2] === STOCK ===", flush=True)
        for dm, dv in results["stock"]["by_domain"].items():
            print(f"  {dm:34s} ({dv['expected_effect']:14s}): exact={dv['exact']:2d}/{dv['n']} (num={dv['num_exact']:2d}) | bug={dv['bug_match']:2d} | ended={dv['ended']:2d}/{dv['n']}", flush=True)

        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()
        try:
            for arm_name, d_map in arms:
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                r_arm = run_suite(suite, mem_arg, (mem_fd,), env, arm_name)
                r_arm["write"] = w_info
                results[arm_name] = r_arm
                print(f"[Stage 4C-Part2] === {arm_name} ===", flush=True)
                for dm, dv in r_arm["by_domain"].items():
                    st_ex = results["stock"]["by_domain"][dm]["exact"]
                    print(
                        f"  {dm:34s} ({dv['expected_effect']:14s}): exact={dv['exact']:2d}/{dv['n']} (vs Stock {st_ex:2d}, diff={dv['exact']-st_ex:+d}, num={dv['num_exact']:2d}) | "
                        f"bug={dv['bug_match']:2d} | ended={dv['ended']:2d}/{dv['n']}",
                        flush=True,
                    )
        finally:
            os.close(mem_fd)

    out_file = OUT_DIR / "stage4c_part2_nonceiling_results.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_file}", flush=True)


if __name__ == "__main__":
    main()
