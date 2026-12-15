#!/usr/bin/env python3
"""Stage 2 Scout Round 3: Finding Stock Gemma 4 E2B's ~40-70% Partial-Competence Non-Physics Sweet Spot.

Tests 3 non-physics domains (12 cases each = 36 prompts):
  1. `knights_knaves` (ZERO numbers, ZERO physics — pure propositional/relational constraint satisfaction
     over 3 speakers A, B, C where each speaker is either a Truth-Teller [TRUTH] or a Liar [LIAR]).
  2. `timezone_schedule` (Calendar/scheduling — converting across relative city offsets "ahead of / behind"
     plus event durations + deadline check; non-physics).
  3. `symbolic_cipher_group` (ZERO numbers, ZERO physics — 4-step non-abelian dihedral/word-rewriting rules
     on a 4-symbol token sequence where one rule is context-inverted).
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
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "records/development/2026-12-02-stage2-nonphysics-capability-discovery"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
STOCK_GGUF = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"


def solve_kk(pred_a, pred_b, pred_c):
    sols = []
    for a, b, c in itertools.product([True, False], repeat=3):
        if (a == pred_a(a, b, c)) and (b == pred_b(a, b, c)) and (c == pred_c(a, b, c)):
            sols.append((a, b, c))
    assert len(sols) == 1, f"Expected unique KK solution, got {sols}"
    return sols[0]


def build_knights_knaves_cases() -> list[dict[str, Any]]:
    """12 programmatically enumerated uniquely-solvable 3-person Truth-Teller / Liar puzzles (zero numbers, zero physics)."""
    def pool(names):
        n0, n1, n2 = names
        return [
            (f"{n1} is a liar", lambda a,b,c: not b),
            (f"{n2} is a liar", lambda a,b,c: not c),
            (f"{n0} is a liar", lambda a,b,c: not a),
            (f"{n0} and {n2} are of the same type", lambda a,b,c: a == c),
            (f"{n0} and {n2} are of opposite types", lambda a,b,c: a != c),
            (f"{n1} and {n2} are of opposite types", lambda a,b,c: b != c),
            (f"{n0} and {n1} are both liars", lambda a,b,c: (not a) and (not b)),
            (f"{n1} and {n2} are both liars", lambda a,b,c: (not b) and (not c)),
            (f"If {n1} is a truth-teller, then {n2} is a liar", lambda a,b,c: (not b) or (not c)),
            (f"Exactly one of {n0}, {n1}, and {n2} is a truth-teller", lambda a,b,c: (int(a)+int(b)+int(c)) == 1),
        ]
    name_sets = [("Aria", "Bram", "Cleo"), ("Dax", "Elin", "Faye"), ("Gabe", "Hana", "Iris"), ("Jude", "Kira", "Lyle")]
    puzzles = []
    idx = 0
    for ns in name_sets:
        pl = pool(ns)
        found_for_ns = 0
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
                        idx += 1
                        puzzles.append((f"kk-{idx:02d}", ns, sa, pa, sb, pb, sc, pc, idx % 3))
                        found_for_ns += 1
                        if found_for_ns >= 3:
                            break
                if found_for_ns >= 3:
                    break
            if found_for_ns >= 3:
                break
    assert len(puzzles) == 12
    cases = []
    for cid, names, sa, pa, sb, pb, sc, pc, ask_idx in puzzles:
        sol = solve_kk(pa, pb, pc)
        lbl = lambda v: "TRUTH" if v else "LIAR"
        verdict = "YES" if sol[ask_idx] else "NO"
        prompt = (
            f"Each of {names[0]}, {names[1]}, and {names[2]} is either a truth-teller (always states true claims) "
            f"or a liar (always states false claims).\n"
            f"- {names[0]} says: \"{sa}.\"\n"
            f"- {names[1]} says: \"{sb}.\"\n"
            f"- {names[2]} says: \"{sc}.\"\n"
            f"Is {names[ask_idx]} a truth-teller? Keep your deduction concise (under 200 words).\n"
            f"End with two lines:\n"
            f"Types = {names[0]}: <TRUTH/LIAR>, {names[1]}: <TRUTH/LIAR>, {names[2]}: <TRUTH/LIAR>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "knights_knaves", "prompt": prompt,
            "truth": {"sol": [lbl(x) for x in sol], "names": list(names), "verdict": verdict},
        })
    return cases


def build_timezone_cases() -> list[dict[str, Any]]:
    """12 multi-step timezone schedule problems where 'City A is K hours ahead of City B' tests directional conversion!"""
    # Notice the classic relational trap:
    # "Origin is 5 hours AHEAD of Dest" -> Dest = Origin - 5!
    # "Origin is 5 hours BEHIND Dest"  -> Dest = Origin + 5!
    # Plus flight duration (+dur1) and transit/prep (+dur2) vs deadline!
    specs = [
        ("tz-01", " Harbor City", "Summit Town", 9,  "ahead of",  5, 4, 2, 11),  # 9 - 5 + 4 + 2 = 10 <= 11 YES (if +5 -> 20 NO!)
        ("tz-02", "Harbor City",  "Summit Town", 10, "ahead of",  6, 5, 2, 12),  # 10 - 6 + 5 + 2 = 11 <= 12 YES
        ("tz-03", "Cedar Port",   "Pine Ridge",  8,  "ahead of",  4, 6, 3, 14),  # 8 - 4 + 6 + 3 = 13 <= 14 YES
        ("tz-04", "Cedar Port",   "Pine Ridge",  11, "ahead of",  5, 6, 3, 14),  # 11 - 5 + 6 + 3 = 15 <= 14 NO
        ("tz-05", "Silver Bay",   "Mesa View",   7,  "behind",    4, 3, 2, 15),  # 7 + 4 + 3 + 2 = 16 <= 15 NO (if -4 -> 8 YES!)
        ("tz-06", "Silver Bay",   "Mesa View",   6,  "behind",    3, 4, 2, 16),  # 6 + 3 + 4 + 2 = 15 <= 16 YES
        ("tz-07", "Amber Vale",   "Frost Peak",  12, "ahead of",  7, 5, 3, 14),  # 12 - 7 + 5 + 3 = 13 <= 14 YES
        ("tz-08", "Amber Vale",   "Frost Peak",  13, "ahead of",  4, 5, 2, 15),  # 13 - 4 + 5 + 2 = 16 <= 15 NO
        # Subtle phrasing: "Origin's clock is 5 hours ahead of Dest's clock" when computing arrival in Dest local time!
        ("tz-09", "Loomis",       "Kenton",      14, "ahead of",  6, 4, 1, 14),  # 14 - 6 + 4 + 1 = 13 <= 14 YES
        ("tz-10", "Loomis",       "Kenton",      8,  "behind",    5, 3, 2, 17),  # 8 + 5 + 3 + 2 = 18 <= 17 NO
        ("tz-11", "Vesper",       "Corinth",     15, "ahead of",  6, 3, 2, 13),  # 15 - 6 + 3 + 2 = 14 <= 13 NO
        ("tz-12", "Vesper",       "Corinth",     9,  "behind",    3, 4, 1, 18),  # 9 + 3 + 4 + 1 = 17 <= 18 YES
    ]
    cases = []
    for cid, orig, dst, t0, rel, off, d1, d2, dead in specs:
        orig = orig.strip()
        signed_off = -off if rel == "ahead of" else +off
        arr = t0 + d1 + d2 + signed_off
        arr_flipped = t0 + d1 + d2 - signed_off
        verdict = "YES" if arr <= dead else "NO"
        prompt = (
            f"A courier departs {orig} at {t0}:00 ({orig} local time) on a {d1}-hour direct train to {dst}, "
            f"followed immediately by {d2} hours of local customs processing at {dst} station. "
            f"{orig}'s local clock is {off} hours {rel} {dst}'s local clock.\n"
            f"Will the courier finish customs at or before {dead}:00 ({dst} local time) on the same day? "
            f"Show a compact step-by-step calculation.\n"
            f"End with two lines:\n"
            f"Ready Time = <hour>:00\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "timezone_schedule", "prompt": prompt,
            "truth": {"arr": arr, "arr_flipped": arr_flipped, "dead": dead, "verdict": verdict},
        })
    return cases


def build_symbolic_cipher_cases() -> list[dict[str, Any]]:
    """12 zero-number string/queue rewrite chains where 'demote X behind Y' vs 'promote Y ahead of X' tests relational order."""
    # Start with 4 ranked finalists (1st to 4th): [p0, p1, p2, p3]
    specs = [
        ("rk-01", ["Ada", "Ben", "Cy", "Dev"], ("swap_adj", "Cy"),  ("jump_over", "Dev", "Ada"), ("demote_behind", "Ben", "Cy"), "Ada", 2),
        ("rk-02", ["Ada", "Ben", "Cy", "Dev"], ("swap_adj", "Ben"), ("jump_over", "Dev", "Ben"), ("demote_behind", "Ada", "Cy"), "Dev", 1),
        ("rk-03", ["Ada", "Ben", "Cy", "Dev"], ("swap_adj", "Dev"), ("jump_over", "Cy",  "Ada"), ("demote_behind", "Ada", "Dev"),"Cy",  1),
        ("rk-04", ["Ada", "Ben", "Cy", "Dev"], ("swap_adj", "Cy"),  ("jump_over", "Ben", "Ada"), ("demote_behind", "Ben", "Dev"),"Ada", 1),
        ("rk-05", ["Eva", "Fin", "Gus", "Hal"], ("swap_adj", "Gus"), ("jump_over", "Hal", "Eva"), ("demote_behind", "Eva", "Gus"),"Hal", 1),
        ("rk-06", ["Eva", "Fin", "Gus", "Hal"], ("swap_adj", "Fin"), ("jump_over", "Gus", "Fin"), ("demote_behind", "Fin", "Hal"),"Gus", 2),
        ("rk-07", ["Eva", "Fin", "Gus", "Hal"], ("swap_adj", "Hal"), ("jump_over", "Eva", "Eva"), ("demote_behind", "Eva", "Hal"),"Fin", 1),
        ("rk-08", ["Eva", "Fin", "Gus", "Hal"], ("swap_adj", "Gus"), ("jump_over", "Hal", "Fin"), ("demote_behind", "Eva", "Hal"),"Hal", 1),
        ("rk-09", ["Ivy", "Jay", "Kai", "Leo"], ("swap_adj", "Kai"), ("jump_over", "Leo", "Ivy"), ("demote_behind", "Ivy", "Kai"),"Leo", 1),
        ("rk-10", ["Ivy", "Jay", "Kai", "Leo"], ("swap_adj", "Jay"), ("jump_over", "Leo", "Jay"), ("demote_behind", "Jay", "Kai"),"Ivy", 2),
        ("rk-11", ["Ivy", "Jay", "Kai", "Leo"], ("swap_adj", "Leo"), ("jump_over", "Kai", "Ivy"), ("demote_behind", "Ivy", "Leo"),"Kai", 1),
        ("rk-12", ["Ivy", "Jay", "Kai", "Leo"], ("swap_adj", "Kai"), ("jump_over", "Jay", "Ivy"), ("demote_behind", "Jay", "Leo"),"Ivy", 1),
    ]
    cases = []
    for cid, init_q, op1, op2, op3, ask_p, ask_pos in specs:
        q = list(init_q)
        # Op 1: person X swaps with whoever is immediately ahead of X (closer to 1st)
        x1 = op1[1]
        i1 = q.index(x1)
        if i1 > 0:
            q[i1 - 1], q[i1] = q[i1], q[i1 - 1]
        # Op 2: move X to sit immediately ahead of Y (unless X == Y)
        _, x2, y2 = op2
        if x2 != y2:
            q.remove(x2)
            q.insert(q.index(y2), x2)
        # Op 3: move X to sit immediately behind Y
        _, x3, y3 = op3
        if x3 != y3:
            q.remove(x3)
            q.insert(q.index(y3) + 1, x3)
        got_pos = q.index(ask_p) + 1
        ord_word = {1: "first", 2: "second", 3: "third", 4: "fourth"}[ask_pos]
        verdict = "YES" if got_pos == ask_pos else "NO"
        prompt = (
            f"Four runners stand in line from front (first) to back (fourth): {init_q[0]}, {init_q[1]}, {init_q[2]}, {init_q[3]}.\n"
            f"Three adjustments happen in sequence:\n"
            f"- First, {x1} swaps places with the runner standing immediately in front of {x1}.\n"
            f"- Second, {x2} steps out of line and reinserts immediately in front of {y2}.\n"
            f"- Third, {x3} steps out of line and reinserts immediately behind {y3}.\n"
            f"Is {ask_p} now standing {ord_word} from the front? Reason concisely.\n"
            f"End with two lines:\n"
            f"Final Order = <1st>, <2nd>, <3rd>, <4th>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "symbolic_rank_order", "prompt": prompt,
            "truth": {"order": q, "verdict": verdict},
        })
    return cases


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_cases = build_knights_knaves_cases() + build_timezone_cases() + build_symbolic_cipher_cases()
    work_dir = Path("/tmp/stage2-scout3")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cf = work_dir / "cases.json"
    cf.write_text(json.dumps([{"id": c["id"], "prompt": c["prompt"], "max_tokens": 1024} for c in all_cases], indent=2))
    out_raw = work_dir / "raw"

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    t0 = time.monotonic()
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        rc = subprocess.run(
            [str(RECORDER), str(STOCK_GGUF), str(out_raw), str(cf), str(LIB_DIR), "plain"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    if rc.returncode != 0:
        raise RuntimeError(f"Scout3 failed: {rc.stderr.decode()[-500:]}")
    print(f"Ran {len(all_cases)} Scout3 prompts in {time.monotonic()-t0:.1f}s\n")

    by_dom: dict[str, list[dict[str, Any]]] = {"knights_knaves": [], "timezone_schedule": [], "symbolic_rank_order": []}
    for c in all_cases:
        r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
        txt = r["content"]
        vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", txt, flags=re.IGNORECASE)
        verd = vm[-1].upper() if vm else None
        dom, tr = c["domain"], c["truth"]

        if dom == "knights_knaves":
            tm = re.findall(r"(TRUTH|LIAR)", txt[-200:], flags=re.IGNORECASE)
            got_sol = [x.upper() for x in tm[-3:]] if len(tm) >= 3 else None
            exact = (got_sol == tr["sol"] and verd == tr["verdict"] and bool(r["ended"]))
            detail = f"got={got_sol}/{verd} vs truth={tr['sol']}/{tr['verdict']}"
        elif dom == "timezone_schedule":
            hm = re.findall(r"Ready Time\*?\*?\s*[:=]\s*\*?\*?(-?\d+):00", txt, flags=re.IGNORECASE)
            got_h = int(hm[-1]) if hm else None
            exact = (got_h == tr["arr"] and verd == tr["verdict"] and bool(r["ended"]))
            flip = (got_h == tr["arr_flipped"])
            detail = f"got={got_h}/{verd} vs truth={tr['arr']}/{tr['verdict']} (flip_err={flip})"
        else:
            om = re.findall(r"Final Order\*?\*?\s*[:=]\s*([^\n]+)", txt, flags=re.IGNORECASE)
            got_ord = [w.strip(" *.,") for w in om[-1].split(",")] if om else None
            exact = (got_ord == tr["order"] and verd == tr["verdict"] and bool(r["ended"]))
            detail = f"got={got_ord}/{verd} vs truth={tr['order']}/{tr['verdict']}"

        by_dom[dom].append({"id": c["id"], "exact": exact, "ended": bool(r["ended"]), "detail": detail, "len_toks": len(r.get("tokens", [])), "content": txt})

    for dom, rows in by_dom.items():
        n_ex = sum(1 for x in rows if x["exact"])
        print(f"=== DOMAIN: {dom} -> Stock Exact = {n_ex}/{len(rows)} ===")
        for x in rows:
            mark = "OK " if x["exact"] else "ERR"
            print(f"  [{mark}] {x['id']} ({x['len_toks']:3d} toks): {x['detail']}")
        print()

    (OUT_DIR / "scout3_results.json").write_text(json.dumps(by_dom, indent=2) + "\n")
    shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
