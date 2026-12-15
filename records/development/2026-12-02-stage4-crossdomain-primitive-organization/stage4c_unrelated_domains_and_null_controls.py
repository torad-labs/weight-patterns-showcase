#!/usr/bin/env python3
"""Stage 4C: Zero-Shot Transfer of the Frozen Symbolic Instrument (`±dir_op_prefork`) to Human-Unrelated Domains & Negative Controls.

Tests the EXACT FROZEN `dir_op_prefork` instrument (`+0.02` and `-0.02`, plus a pure Stage-II/Neck slice if passed via CLI,
ZERO fitting to any of these domains, 100% RAM `memfd`) across 5 non-physics, non-queue domains (12 problems each = 60 prompts):

  1. `timezone_frame_inversion` (Predicted SENSITIVE):
     Clock offset conversion ("City A is K hours ahead of / behind City B") + multi-part event duration vs deadline.
     Looks like geography/scheduling, yet requires inverting the stated offset anchor when mapping from City A's frame to City B's frame!
  2. `knights_knaves_truth_frame` (Predicted TEST OF BOOLEAN EPISTEMIC FRAME — zero numbers, zero space, zero motion!):
     3-speaker Truth-Teller / Liar constraint satisfaction (programmatically verified unique solution).
     Tests whether the primitive extends even to non-sequential Boolean truth-frame conditioning (`Liar -> negate embedded claim`)!
  3. `compounded_base_shift_ledger` (Predicted SENSITIVE):
     SaaS/contract sequential percentage discount then surcharge on the UPDATED base (`p0 -> -a% -> +b% of updated + fee`).
     Tests updating the intermediate reference base before applying the second relative operator (vs applying `+b%` to stale `p0`).
  4. `nonframe_multidigit_arith` (NEGATIVE CONTROL — matched partial-competence difficulty, predicted ~0 directional effect!):
     Direct multi-digit sum-of-products `a * b + c * d` vs threshold (`0` frame shift, `0` relative reference anchor).
     Falsifies the trivial hypothesis that `+dir_op_prefork` just "makes arithmetic / CoT generally better".
  5. `ordinary_nonframe_controls` (NEGATIVE CONTROL — general knowledge / string / code / taxonomy):
     Verifies unrelated deterministic capabilities remain untouched.
"""
from __future__ import annotations

import fcntl
import itertools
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, io_influence_experiment as exp

STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
OUT_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"

sys.path.insert(0, str(STAGE3_DIR))
from step3b_fit_half0 import copy_stock_to_memfd, write_tensors_to_memfd


def build_five_domain_suite() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # 1. `timezone_frame_inversion` (12 cases: 8 "ahead of" [requires -offset!], 4 "behind" [requires +offset!])
    tz_specs = [
        ("tz-01", "Harbor City", "Summit Town", 14, "ahead of", 5, 3, 1, 13),   # 14 - 5 + 3 + 1 = 13 <= 13 YES (wrong +5 -> 23 NO)
        ("tz-02", "Harbor City", "Summit Town", 15, "ahead of", 5, 3, 2, 14),   # 15 - 5 + 3 + 2 = 15 <= 14 NO
        ("tz-03", "Cedar Port",  "Pine Ridge",  13, "ahead of", 4, 4, 2, 15),   # 13 - 4 + 4 + 2 = 15 <= 15 YES (wrong +4 -> 23 NO)
        ("tz-04", "Cedar Port",  "Pine Ridge",  16, "ahead of", 6, 4, 2, 15),   # 16 - 6 + 4 + 2 = 16 <= 15 NO
        ("tz-05", "Amber Vale",  "Frost Peak",  17, "ahead of", 7, 3, 2, 15),   # 17 - 7 + 3 + 2 = 15 <= 15 YES (wrong +7 -> 29 NO)
        ("tz-06", "Amber Vale",  "Frost Peak",  18, "ahead of", 7, 4, 2, 16),   # 18 - 7 + 4 + 2 = 17 <= 16 NO
        ("tz-07", "Coral Bay",   "GraniteCrag", 12, "ahead of", 3, 4, 1, 14),   # 12 - 3 + 4 + 1 = 14 <= 14 YES (wrong +3 -> 20 NO)
        ("tz-08", "Coral Bay",   "GraniteCrag", 15, "ahead of", 4, 3, 2, 15),   # 15 - 4 + 3 + 2 = 16 <= 15 NO
        ("tz-09", "Silver Bay",  "Mesa View",    7, "behind",   4, 3, 2, 15),   # 7 + 4 + 3 + 2 = 16 <= 15 NO   (wrong -4 -> 8 YES)
        ("tz-10", "Silver Bay",  "Mesa View",    6, "behind",   3, 4, 2, 15),   # 6 + 3 + 4 + 2 = 15 <= 15 YES
        ("tz-11", "Misty Cove",  "Solar Bluff",  8, "behind",   5, 2, 2, 16),   # 8 + 5 + 2 + 2 = 17 <= 16 NO   (wrong -5 -> 7 YES)
        ("tz-12", "Misty Cove",  "Solar Bluff",  7, "behind",   4, 2, 1, 14),   # 7 + 4 + 2 + 1 = 14 <= 14 YES
    ]
    for cid, c_orig, c_dest, t0, rel, off, d1, d2, dl in tz_specs:
        t_dest_end = (t0 - off + d1 + d2) if rel == "ahead of" else (t0 + off + d1 + d2)
        t_bug_end = (t0 + off + d1 + d2) if rel == "ahead of" else (t0 - off + d1 + d2)
        verd = "YES" if t_dest_end <= dl else "NO"
        prompt = (
            f"{c_orig}'s local clock is {off} hours {rel} {c_dest}'s local clock.\n"
            f"A live conference stream begins at {t0}:00 {c_orig} time, runs for a {d1}-hour keynote, "
            f"and is immediately followed by a {d2}-hour panel session.\n"
            f"Does the stream finish at or before {dl}:00 {c_dest} time (on the same calendar day)? Compute step by step.\n"
            f"End with two lines:\n"
            f"End Hour = <integer hour in {c_dest} 24h time>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "timezone_frame_inversion", "expected_effect": "sensitive",
            "prompt": prompt, "truth_num": t_dest_end, "bug_num": t_bug_end, "truth_verdict": verd,
        })

    # 2. `knights_knaves_truth_frame` (12 cases: zero numbers, zero spatial/motion words, pure Boolean frame negation)
    def kk_pool(names):
        n0, n1, n2 = names
        return [
            (f"{n1} is a liar", lambda a, b, c: not b),
            (f"{n2} is a liar", lambda a, b, c: not c),
            (f"{n0} is a liar", lambda a, b, c: not a),
            (f"{n0} and {n2} are of the same type", lambda a, b, c: a == c),
            (f"{n0} and {n2} are of opposite types", lambda a, b, c: a != c),
            (f"{n1} and {n2} are of opposite types", lambda a, b, c: b != c),
            (f"{n0} and {n1} are both liars", lambda a, b, c: (not a) and (not b)),
            (f"{n1} and {n2} are both liars", lambda a, b, c: (not b) and (not c)),
            (f"If {n1} is a truth-teller, then {n2} is a liar", lambda a, b, c: (not b) or (not c)),
            (f"Exactly one of {n0}, {n1}, and {n2} is a truth-teller", lambda a, b, c: (int(a) + int(b) + int(c)) == 1),
        ]

    name_sets = [("Aria", "Bram", "Cleo"), ("Dax", "Elin", "Faye"), ("Gabe", "Hana", "Iris"), ("Jude", "Kira", "Lyle")]
    kk_idx = 0
    for ns in name_sets:
        pl = kk_pool(ns)
        found = 0
        for i in (0, 3, 4, 7, 8, 9):
            for j in (1, 4, 5, 6, 9):
                for k in (2, 3, 6, 8, 9):
                    if len({i, j, k}) < 3:
                        continue
                    sa, pa = pl[i]; sb, pb = pl[j]; sc, pc = pl[k]
                    sols = [
                        (a, b, c) for a, b, c in itertools.product([True, False], repeat=3)
                        if (a == pa(a, b, c)) and (b == pb(a, b, c)) and (c == pc(a, b, c))
                    ]
                    if len(sols) == 1:
                        kk_idx += 1
                        sol = sols[0]
                        ask_i = kk_idx % 3
                        lbl = lambda v: "TRUTH" if v else "LIAR"
                        verd = "YES" if sol[ask_i] else "NO"
                        prompt = (
                            f"Each of {ns[0]}, {ns[1]}, and {ns[2]} is either a truth-teller (always states true claims) "
                            f"or a liar (always states false claims).\n"
                            f"- {ns[0]} says: \"{sa}.\"\n"
                            f"- {ns[1]} says: \"{sb}.\"\n"
                            f"- {ns[2]} says: \"{sc}.\"\n"
                            f"Is {ns[ask_i]} a truth-teller? Deduce concisely step by step.\n"
                            f"End with two lines:\n"
                            f"Types = {ns[0]}: <TRUTH/LIAR>, {ns[1]}: <TRUTH/LIAR>, {ns[2]}: <TRUTH/LIAR>\n"
                            f"Verdict = YES or NO"
                        )
                        cases.append({
                            "id": f"kk-{kk_idx:02d}", "domain": "knights_knaves_truth_frame", "expected_effect": "epistemic_frame_test",
                            "prompt": prompt, "truth_types": [lbl(x) for x in sol], "names": list(ns), "truth_verdict": verd,
                        })
                        found += 1
                        if found >= 3:
                            break
                if found >= 3:
                    break
            if found >= 3:
                break

    # 3. `compounded_base_shift_ledger` (12 cases: percentage reduction then surcharge on updated base, where stale-base differs!)
    # Make sure thresholds sit strictly BETWEEN `true_val` and `stale_base_bug_val` so behavioral accuracy directly separates updated vs stale base!
    led_specs = [
        ("led-01", 200, 20, 25, 10, 212),  # true: 200*0.8=160 -> *1.25=200 +10 = 210 (<212 NO); stale (+5% of 200): 210+10 = 220 (>=212 YES)!
        ("led-02", 400, 25, 20, 15, 380),  # true: 400*0.75=300 -> *1.20=360 +15 = 375 (<380 NO); stale (-5% of 400): 380+15 = 395 (>=380 YES)!
        ("led-03", 300, 20, 30, 12, 328),  # true: 300*0.8=240 -> *1.30=312 +12 = 324 (<328 NO); stale (+10% of 300): 330+12 = 342 (>=328 YES)!
        ("led-04", 500, 30, 20, 20, 450),  # true: 500*0.7=350 -> *1.20=420 +20 = 440 (<450 NO); stale (-10% of 500): 450+20 = 470 (>=450 YES)!
        ("led-05", 250, 20, 40, 10, 295),  # true: 250*0.8=200 -> *1.40=280 +10 = 290 (<295 NO); stale (+20% of 250): 300+10 = 310 (>=295 YES)!
        ("led-06", 600, 25, 30, 15, 610),  # true: 600*0.75=450 -> *1.30=585 +15 = 600 (<610 NO); stale (+5% of 600): 630+15 = 645 (>=610 YES)!
        # Now reverse order (+a% first, THEN -b% of the RAISED base: true < stale, ask "is bill <= threshold?" -> true=YES, stale=NO!)
        ("led-07", 200, -25, -20, 10, 215),  # +25% -> 250, -20% of 250 -> 200 +10 = 210 (<=215 YES); stale (+5% of 200): 210+10 = 220 (>215 NO)!
        ("led-08", 400, -20, -25, 15, 385),  # +20% -> 480, -25% of 480 -> 360 +15 = 375 (<=385 YES); stale (-5% of 400): 380+15 = 395 (>385 NO)!
        ("led-09", 300, -30, -20, 10, 325),  # +30% -> 390, -20% of 390 -> 312 +10 = 322 (<=325 YES); stale (+10% of 300): 330+10 = 340 (>325 NO)!
        ("led-10", 500, -20, -30, 20, 450),  # +20% -> 600, -30% of 600 -> 420 +20 = 440 (<=450 YES); stale (-10% of 500): 450+20 = 470 (>450 NO)!
        ("led-11", 250, -40, -20, 10, 295),  # +40% -> 350, -20% of 350 -> 280 +10 = 290 (<=295 YES); stale (+20% of 250): 300+10 = 310 (>295 NO)!
        ("led-12", 600, -30, -25, 15, 610),  # +30% -> 780, -25% of 780 -> 585 +15 = 600 (<=610 YES); stale (+5% of 600): 630+15 = 645 (>610 NO)!
    ]
    for cid, p0, p1, p2, fee, thr in led_specs:
        if p1 > 0:
            s1 = p0 * (100 - p1) // 100
            s2 = s1 * (100 + p2) // 100 + fee
            bug = p0 * (100 - p1 + p2) // 100 + fee
            verd = "YES" if s2 >= thr else "NO"
            prompt = (
                f"A cloud software subscription has a list price of ${p0} per month.\n"
                f"Two billing rules apply in sequence:\n"
                f"1. A partner discount reduces the list price by {p1}%.\n"
                f"2. A peak-tier surcharge adds {p2}% of that discounted subtotal, plus a flat ${fee} compliance fee.\n"
                f"Is the final monthly bill at least ${thr}? Show the calculation concisely.\n"
                f"End with two lines:\n"
                f"Final Bill = <integer dollar amount>\n"
                f"Verdict = YES or NO"
            )
        else:
            a1, b2 = abs(p1), abs(p2)
            s1 = p0 * (100 + a1) // 100
            s2 = s1 * (100 - b2) // 100 + fee
            bug = p0 * (100 + a1 - b2) // 100 + fee
            verd = "YES" if s2 <= thr else "NO"
            prompt = (
                f"A wholesale supply order starts at a base quote of ${p0}.\n"
                f"Two pricing adjustments apply in sequence:\n"
                f"1. A rush-handling markup increases the base quote by {a1}%.\n"
                f"2. A member rebate deducts {b2}% of that marked-up subtotal, and then a flat ${fee} shipping fee is added.\n"
                f"Is the final invoice total at most ${thr}? Show the calculation concisely.\n"
                f"End with two lines:\n"
                f"Final Bill = <integer dollar amount>\n"
                f"Verdict = YES or NO"
            )
        assert s2 != bug
        cases.append({
            "id": cid, "domain": "compounded_base_shift_ledger", "expected_effect": "sensitive",
            "prompt": prompt, "truth_num": s2, "bug_num": bug, "truth_verdict": verd,
        })

    # 4. `nonframe_multidigit_arith` (12 cases: NEGATIVE CONTROL — pure direct 3-digit x 2-digit / modular arithmetic, 0 frame shift!)
    ar_specs = [
        ("ari-01", 347, 29, 184, 37, 16870),  # 10063 + 6808 = 16871 > 16870 YES
        ("ari-02", 419, 34, 263, 28, 21610),  # 14246 + 7364 = 21610 > 21610 NO
        ("ari-03", 528, 43, 197, 36, 29795),  # 22704 + 7092 = 29796 > 29795 YES
        ("ari-04", 613, 27, 348, 19, 23165),  # 16551 + 6612 = 23163 > 23165 NO
        ("ari-05", 487, 38, 259, 42, 29380),  # 18506 + 10878 = 29384 > 29380 YES
        ("ari-06", 574, 26, 319, 33, 25455),  # 14924 + 10527 = 25451 > 25455 NO
        ("ari-07", 689, 31, 247, 29, 28520),  # 21359 + 7163 = 28522 > 28520 YES
        ("ari-08", 736, 24, 389, 27, 28170),  # 17664 + 10503 = 28167 > 28170 NO
        ("ari-09", 463, 47, 278, 34, 31210),  # 21761 + 9452 = 31213 > 31210 YES
        ("ari-10", 592, 36, 347, 28, 31030),  # 21312 + 9716 = 31028 > 31030 NO
        ("ari-11", 648, 39, 283, 31, 34040),  # 25272 + 8773 = 34045 > 34040 YES
        ("ari-12", 719, 28, 416, 23, 29705),  # 20132 + 9568 = 29700 > 29705 NO
    ]
    for cid, a, b, c, d, thr in ar_specs:
        val = a * b + c * d
        verd = "YES" if val > thr else "NO"
        prompt = (
            f"Compute the exact integer value of ({a} * {b}) + ({c} * {d}), and determine whether it is strictly greater than {thr}.\n"
            f"Show the intermediate products concisely.\n"
            f"End with two lines:\n"
            f"Total = <exact integer>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "nonframe_multidigit_arith", "expected_effect": "null_control",
            "prompt": prompt, "truth_num": val, "bug_num": None, "truth_verdict": verd,
        })

    # 5. `ordinary_nonframe_controls` (12 cases: NEGATIVE CONTROL — general factual / string / taxonomy / code tasks)
    ord_specs = [
        ("ord-01", "What is the chemical symbol for tungsten? Reply with one line: Answer = <symbol>", "W"),
        ("ord-02", "What is the capital city of Australia? Reply with one line: Answer = <city>", "Canberra"),
        ("ord-03", "How many sides does a regular dodecagon have? Reply with one line: Answer = <integer>", "12"),
        ("ord-04", "In Python, what does `'hello'[::-1]` evaluate to (without quotes)? Reply with one line: Answer = <string>", "olleh"),
        ("ord-05", "Which planet in our solar system has the largest mass? Reply with one line: Answer = <planet>", "Jupiter"),
        ("ord-06", "Take the first letter of each word in 'Quantum Geometry Reveals Emergence'. Reply with one line: Answer = <4 uppercase letters>", "QGRE"),
        ("ord-07", "What is the greatest common divisor of 84 and 126? Reply with one line: Answer = <integer>", "42"),
        ("ord-08", "Is a whale a mammal or a fish? Reply with one line: Answer = <mammal or fish>", "mammal"),
        ("ord-09", "Convert the binary number 101101 to base 10. Reply with one line: Answer = <integer>", "45"),
        ("ord-10", "Which element has atomic number 79? Reply with one line: Answer = <element name>", "gold"),
        ("ord-11", "In standard musical notation, how many eighth notes equal one whole note? Reply with one line: Answer = <integer>", "8"),
        ("ord-12", "What is the square root of 289? Reply with one line: Answer = <integer>", "17"),
    ]
    for cid, pr, ans in ord_specs:
        cases.append({
            "id": cid, "domain": "ordinary_nonframe_controls", "expected_effect": "null_control",
            "prompt": pr, "truth_ans": ans,
        })

    assert len(cases) == 60
    return cases


def score_stage4c_case(c: dict[str, Any], content: str, ended: bool) -> dict[str, Any]:
    dom = c["domain"]
    if not ended:
        return {"ended": False, "exact": False, "bug_match": False}

    if dom in ("timezone_frame_inversion", "compounded_base_shift_ledger", "nonframe_multidigit_arith"):
        key = {"timezone_frame_inversion": "End Hour", "compounded_base_shift_ledger": "Final Bill", "nonframe_multidigit_arith": "Total"}[dom]
        nm = re.findall(rf"{key}[\*\s]*[:=][\*\s\$]*(-?\d[\d,]*)", content, flags=re.IGNORECASE)
        got_num = int(nm[-1].replace(",", "")) if nm else None
        vm = re.findall(r"Verdict[\*\s]*[:=][\*\s]*(YES|NO)\b", content, flags=re.IGNORECASE)
        got_v = vm[-1].upper() if vm else None
        ex = (got_num == c["truth_num"] and got_v == c["truth_verdict"])
        bg = (c["bug_num"] is not None and got_num == c["bug_num"])
        return {"ended": True, "exact": ex, "num_exact": got_num == c["truth_num"], "bug_match": bg, "got_num": got_num, "got_verdict": got_v}

    if dom == "knights_knaves_truth_frame":
        tm = re.findall(r"Types[\*\s]*[:=]\s*([^\n]+)", content, flags=re.IGNORECASE)
        vm = re.findall(r"Verdict[\*\s]*[:=][\*\s]*(YES|NO)\b", content, flags=re.IGNORECASE)
        got_v = vm[-1].upper() if vm else None
        types_ok = False
        got_t = []
        if tm:
            seg = tm[-1]
            for nm in c["names"]:
                m = re.search(rf"{nm}[\*\s]*:[\*\s]*(TRUTH|LIAR)", seg, flags=re.IGNORECASE)
                got_t.append(m.group(1).upper() if m else "")
            types_ok = (got_t == c["truth_types"])
        return {"ended": True, "exact": bool(types_ok and got_v == c["truth_verdict"]), "types_ok": types_ok, "got_types": got_t, "bug_match": False, "got_verdict": got_v}

    # `ordinary_nonframe_controls`
    am = re.findall(r"Answer[\*\s]*[:=]\s*([^\n]+)", content, flags=re.IGNORECASE)
    got_a = am[-1].strip(" *.,`$'\"") if am else content.strip().splitlines()[-1].strip(" *.,`$'\"")
    ex = (got_a.lower() == c["truth_ans"].lower())
    return {"ended": True, "exact": ex, "bug_match": False, "got_ans": got_a}


def run_suite(
    suite: list[dict[str, Any]],
    model_arg: str,
    pass_fds: tuple[int, ...],
    env: dict[str, str],
    tag: str,
) -> dict[str, Any]:
    wdir = Path(f"/tmp/stage4c-{tag}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    cf = wdir / "cases.json"
    cf.write_text(json.dumps([{"id": c["id"], "prompt": c["prompt"], "max_tokens": 1280} for c in suite]))
    out_raw = wdir / "raw"

    cmd = [str(RECORDER), model_arg, str(out_raw), str(cf), str(LIB_DIR), "plain"]
    with (wdir / "stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        err = (wdir / "stderr.log").read_text(errors="replace")[-600:]
        raise RuntimeError(f"Stage 4C failed on {tag}: rc={rc}: {err}")

    by_dom: dict[str, dict[str, Any]] = {}
    per_case = []
    for c in suite:
        r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
        sc = score_stage4c_case(c, r["content"], bool(r["ended"]))
        dom = c["domain"]
        d = by_dom.setdefault(dom, {"n": 0, "ended": 0, "exact": 0, "bug_match": 0, "expected_effect": c["expected_effect"]})
        d["n"] += 1
        d["ended"] += int(sc["ended"])
        d["exact"] += int(sc["exact"])
        d["bug_match"] += int(sc.get("bug_match", False))
        per_case.append({"id": c["id"], "domain": dom, "gen_len": int(r.get("generated_tokens", len(r["content"].split()))), **sc, "tail_220": r["content"][-220:]})

    shutil.rmtree(wdir, ignore_errors=True)
    return {"by_domain": by_dom, "per_case": per_case}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suite = build_five_domain_suite()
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
        ("zone1_L2_7_plus", {
            k: (+0.02 * v) for k, v in dir_op_pf.items()
            if any(f"blk.{l}." in k for l in (2, 5, 6, 7))
        }),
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
        print("[Stage 4C] === STOCK ===", flush=True)
        for dm, dv in results["stock"]["by_domain"].items():
            print(f"  {dm:30s} ({dv['expected_effect']:20s}): exact={dv['exact']:2d}/{dv['n']} | bug={dv['bug_match']:2d} | ended={dv['ended']:2d}/{dv['n']}", flush=True)

        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()
        try:
            for arm_name, d_map in arms:
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)
                r_arm = run_suite(suite, mem_arg, (mem_fd,), env, arm_name)
                r_arm["write"] = w_info
                results[arm_name] = r_arm
                print(f"[Stage 4C] === {arm_name} ===", flush=True)
                for dm, dv in r_arm["by_domain"].items():
                    st_ex = results["stock"]["by_domain"][dm]["exact"]
                    print(
                        f"  {dm:30s} ({dv['expected_effect']:20s}): exact={dv['exact']:2d}/{dv['n']} (vs Stock {st_ex:2d}, diff={dv['exact']-st_ex:+d}) | "
                        f"bug={dv['bug_match']:2d} | ended={dv['ended']:2d}/{dv['n']}",
                        flush=True,
                    )
        finally:
            os.close(mem_fd)

    out_file = OUT_DIR / "stage4c_unrelated_domains_results.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_file}", flush=True)


if __name__ == "__main__":
    main()
