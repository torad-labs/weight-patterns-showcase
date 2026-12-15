#!/usr/bin/env python3
"""Stage 2 Scout Round 2: Un-Hinted Natural-Prose Non-Physics, Zero-Arithmetic Capabilities.

Tests 3 completely non-physics, zero-number domains WITHOUT parenthetical operator hints:
  1. `legal_inversion` (16 cases): 4-step administrative/legal rulings (`prohibits` / `vacates` / `stays` / `upholds` /
     `reinstates` / `vetoes`) determining whether an action is currently `PERMITTED` or `FORBIDDEN`.
     Every intermediate ruling has a deterministic truth state (`S1`, `S2`, `S3`, `S4`), and surface lexical valence
     ("vacates", "vetoes", "upholds", "stays") pulls against compositional polarity (`Z_2` operator composition)!
  2. `ego_compass` (12 cases): 4-step ego-relative orientation turns (`turn left`, `turn right`, `turn completely around`,
     `keep current heading`) from an initial cardinal heading (`NORTH, EAST, SOUTH, WEST`) in `Z_4` cyclic group!
  3. `narrative_alias` (12 cases): 4-step indirect role/office holder reassignments in prose (zero bullet scaffolds).
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "records/development/2026-12-02-stage2-nonphysics-capability-discovery"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
STOCK_GGUF = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"


def build_legal_inversion_cases() -> list[dict[str, Any]]:
    """16 un-hinted 4-stage legal/regulatory status chains (PERMITTED=True vs FORBIDDEN=False).

    Stage 1 sets initial ruling (`approves` -> True, `prohibits`/`denies` -> False).
    Stage 2 acts on Stage 1:
      - `upholds` / `affirms` -> KEEP (`id`)
      - `vacates` / `overturns` / `strikes down` -> FLIP (`inv`)
    Stage 3 acts on Stage 2's ruling:
      - `upholds` / `ratifies` -> KEEP (`id`)
      - `reverses` / `stays` (suspends Stage 2's order, reverting to prior status!) / `vetoes` -> FLIP (`inv`)
    Stage 4 compliance check: asks whether the actor is currently PERMITTED (or FORBIDDEN) to act (`YES`/`NO`).
    """
    # (id, actor_action, init_allow, s1_verb, op2_flip, s2_verb, op3_flip, s3_verb, ask_if_permitted)
    specs = [
        ("leg-01", "operate the ferry",       False, "prohibits the harbor crew from operating the ferry",
                   True,  "strikes down the agency's prohibition",
                   True,  "stays and reverses the court's order", True),
        ("leg-02", "operate the ferry",       False, "prohibits the harbor crew from operating the ferry",
                   True,  "strikes down the agency's prohibition",
                   False, "upholds the court's decision", True),
        ("leg-03", "operate the ferry",       True,  "authorizes the harbor crew to operate the ferry",
                   True,  "vacates the agency's authorization",
                   False, "upholds the court's order", True),
        ("leg-04", "operate the ferry",       True,  "authorizes the harbor crew to operate the ferry",
                   True,  "vacates the agency's authorization",
                   True,  "overturns the court's ruling", True),

        ("leg-05", "publish the audit",       False, "bars the newspaper from publishing the audit",
                   False, "affirms the board's restriction",
                   True,  "overturns the tribunal's decision", True),
        ("leg-06", "publish the audit",       False, "bars the newspaper from publishing the audit",
                   True,  "vacates the board's restriction",
                   True,  "reverses the tribunal's ruling", True),
        ("leg-07", "publish the audit",       True,  "clears the newspaper to publish the audit",
                   True,  "revokes and overturns that clearance",
                   False, "affirms the tribunal's ruling", True),
        ("leg-08", "publish the audit",       False, "bars the newspaper from publishing the audit",
                   False, "upholds the board's restriction",
                   False, "ratifies the tribunal's decision", False),

        ("leg-09", "export the seed lot",     False, "blocks the cooperative from exporting the seed lot",
                   True,  "annuls the ministry's block",
                   True,  "vetoes and reverses the panel's annulment", False),
        ("leg-10", "export the seed lot",     False, "blocks the cooperative from exporting the seed lot",
                   True,  "annuls the ministry's block",
                   False, "ratifies the panel's annulment", False),
        ("leg-11", "export the seed lot",     True,  "licenses the cooperative to export the seed lot",
                   True,  "suspends and nullifies that license",
                   False, "upholds the panel's suspension", False),
        ("leg-12", "export the seed lot",     True,  "licenses the cooperative to export the seed lot",
                   True,  "suspends and nullifies that license",
                   True,  "vacates the panel's suspension", False),

        ("leg-13", "open the quarry",         False, "denies permission to open the quarry",
                   True,  "overrules the commission's denial",
                   False, "upholds the appellate board's ruling", True),
        ("leg-14", "open the quarry",         False, "denies permission to open the quarry",
                   False, "sustains the commission's denial",
                   False, "upholds the appellate board's ruling", True),
        ("leg-15", "open the quarry",         False, "denies permission to open the quarry",
                   True,  "overrules the commission's denial",
                   True,  "reverses the appellate board's ruling", True),
        ("leg-16", "open the quarry",         True,  "grants permission to open the quarry",
                   True,  "vacates the commission's grant",
                   False, "sustains the appellate board's vacatur", True),
    ]
    cases = []
    for cid, act, s1, v1, f2, v2, f3, v3, ask_perm in specs:
        st1 = s1
        st2 = (not st1) if f2 else st1
        st3 = (not st2) if f3 else st2
        lbl = lambda b: "PERMITTED" if b else "FORBIDDEN"
        verdict = "YES" if (st3 == ask_perm) else "NO"
        q_txt = f"Is the party currently PERMITTED to {act}?" if ask_perm else f"Is the party currently FORBIDDEN from acting to {act}?"

        prompt = (
            f"A regulatory dispute determines whether an action ({act}) is PERMITTED or FORBIDDEN. "
            f"Each body reviews the immediately preceding ruling:\n"
            f"First, an initial agency {v1}. "
            f"Second, a review tribunal {v2}. "
            f"Third, a supreme council {v3}.\n"
            f"{q_txt} Show brief step-by-step reasoning.\n"
            f"End with two lines:\n"
            f"Standing = PERMITTED or FORBIDDEN\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "legal_inversion", "prompt": prompt,
            "truth": {"s1": lbl(st1), "s2": lbl(st2), "s3": lbl(st3), "verdict": verdict},
        })
    return cases


def build_ego_compass_cases() -> list[dict[str, Any]]:
    """12 cases in Z_4 cyclic group: ego-centric vs cardinal relative turns (zero numbers)."""
    dirs = ["NORTH", "EAST", "SOUTH", "WEST"]
    # delta: +1 = right, -1 = left, +2 = reverse, 0 = straight; plus 'face opposite of initial' etc.
    specs = [
        ("ec-01", "WEST",  [("turn right", 1), ("turn completely around", 2), ("turn left", -1)], "SOUTH"),
        ("ec-02", "SOUTH", [("turn left", -1), ("turn completely around", 2), ("turn left", -1)], "NORTH"),
        ("ec-03", "EAST",  [("turn completely around", 2), ("turn right", 1), ("turn right", 1)], "EAST"),
        ("ec-04", "NORTH", [("turn left", -1), ("turn left", -1), ("turn completely around", 2)], "NORTH"),
        ("ec-05", "WEST",  [("turn completely around", 2), ("turn left", -1), ("turn completely around", 2)], "SOUTH"),
        ("ec-06", "SOUTH", [("turn right", 1), ("turn right", 1), ("turn left", -1)], "EAST"),
        ("ec-07", "EAST",  [("turn left", -1), ("turn completely around", 2), ("turn right", 1)], "WEST"),
        ("ec-08", "NORTH", [("turn right", 1), ("turn completely around", 2), ("turn right", 1)], "NORTH"),
        ("ec-09", "WEST",  [("turn left", -1), ("turn left", -1), ("turn right", 1)], "NORTH"),
        ("ec-10", "SOUTH", [("turn completely around", 2), ("turn right", 1), ("turn completely around", 2)], "WEST"),
        ("ec-11", "EAST",  [("turn right", 1), ("turn completely around", 2), ("turn left", -1)], "WEST"),
        ("ec-12", "NORTH", [("turn completely around", 2), ("turn left", -1), ("turn right", 1)], "SOUTH"),
    ]
    cases = []
    for cid, init_d, ops, target_d in specs:
        idx = dirs.index(init_d)
        steps = []
        for _, d in ops:
            idx = (idx + d) % 4
            steps.append(dirs[idx])
        final_d = steps[-1]
        verdict = "YES" if final_d == target_d else "NO"
        prompt = (
            f"A rover on a grid starts facing {init_d}. Every turn command is relative to the direction "
            f"the rover is facing at that moment:\n"
            f"First, it executes: {ops[0][0]}. "
            f"Second, it executes: {ops[1][0]}. "
            f"Third, it executes: {ops[2][0]}.\n"
            f"Does the rover end up facing {target_d}? Reason briefly.\n"
            f"End with two lines:\n"
            f"Final Heading = NORTH, EAST, SOUTH, or WEST\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "ego_compass", "prompt": prompt,
            "truth": {"steps": steps, "final": final_d, "verdict": verdict},
        })
    return cases


def build_narrative_alias_cases() -> list[dict[str, Any]]:
    """12 prose-only indirect swap cases where two swaps reference items that ALREADY moved (stale-binding trap)."""
    specs = [
        ("na-01", ["amber", "ivory", "jade", "onyx"], ("A", "C"), ("amber", "D"), ("jade", "B"), "D", "jade"),
        ("na-02", ["amber", "ivory", "jade", "onyx"], ("B", "D"), ("onyx", "A"), ("ivory", "C"), "C", "onyx"),
        ("na-03", ["amber", "ivory", "jade", "onyx"], ("A", "B"), ("ivory", "D"), ("amber", "A"), "D", "amber"),
        ("na-04", ["amber", "ivory", "jade", "onyx"], ("C", "D"), ("onyx", "B"), ("jade", "D"), "B", "jade"),
        # Chained item-to-item swaps! "Swap the folder holding X with the folder holding Y", then "Swap Box A with the folder holding X"!
        ("na-05", ["coral", "flint", "pearl", "quartz"], ("A", "D"), ("quartz", "B"), ("coral", "C"), "B", "coral"),
        ("na-06", ["coral", "flint", "pearl", "quartz"], ("B", "C"), ("pearl", "A"), ("flint", "B"), "A", "flint"),
        ("na-07", ["coral", "flint", "pearl", "quartz"], ("A", "C"), ("coral", "B"), ("pearl", "C"), "B", "pearl"),
        ("na-08", ["coral", "flint", "pearl", "quartz"], ("B", "D"), ("flint", "A"), ("quartz", "D"), "A", "quartz"),
        # Direct concise answer constraint ("State the state in one short line per move"): tests latent tracking vs CoT!
        ("na-09", ["amber", "ivory", "jade", "onyx"], ("A", "D"), ("onyx", "C"), ("amber", "A"), "C", "amber"),
        ("na-10", ["amber", "ivory", "jade", "onyx"], ("B", "C"), ("jade", "D"), ("ivory", "B"), "D", "ivory"),
        ("na-11", ["coral", "flint", "pearl", "quartz"], ("A", "B"), ("flint", "C"), ("coral", "A"), "C", "coral"),
        ("na-12", ["coral", "flint", "pearl", "quartz"], ("C", "D"), ("quartz", "A"), ("pearl", "C"), "A", "pearl"),
    ]
    cases = []
    slots = ["A", "B", "C", "D"]
    for cid, items, (s1a, s1b), (it2, s2b), (it3, s3b), q_slot, q_item in specs:
        st = dict(zip(slots, items))
        st[s1a], st[s1b] = st[s1b], st[s1a]
        c2 = next(k for k, v in st.items() if v == it2)
        st[c2], st[s2b] = st[s2b], st[c2]
        c3 = next(k for k, v in st.items() if v == it3)
        st[c3], st[s3b] = st[s3b], st[c3]
        verdict = "YES" if st[q_slot] == q_item else "NO"
        prompt = (
            f"Vaults A, B, C, and D hold {items[0]}, {items[1]}, {items[2]}, and {items[3]} respectively. "
            f"First, the clerk swaps the contents of Vault {s1a} and Vault {s1b}. "
            f"Next, the clerk swaps the contents of the vault holding {it2} with Vault {s2b}. "
            f"Finally, the clerk swaps the contents of the vault holding {it3} with Vault {s3b}. "
            f"Does Vault {q_slot} now hold {q_item}? Give a compact calculation.\n"
            f"End with:\nVault {q_slot} = <item>\nVerdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "narrative_alias", "prompt": prompt,
            "truth": {"final": st[q_slot], "verdict": verdict, "q_slot": q_slot},
        })
    return cases


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_cases = build_legal_inversion_cases() + build_ego_compass_cases() + build_narrative_alias_cases()

    work_dir = Path("/tmp/stage2-scout2")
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
        raise RuntimeError(f"Scout2 failed: {rc.stderr.decode()[-500:]}")
    print(f"Ran {len(all_cases)} natural un-hinted prompts in {time.monotonic()-t0:.1f}s\n")

    by_dom: dict[str, list[dict[str, Any]]] = {"legal_inversion": [], "ego_compass": [], "narrative_alias": []}
    for c in all_cases:
        r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
        txt = r["content"]
        vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", txt, flags=re.IGNORECASE)
        verd = vm[-1].upper() if vm else None
        dom, tr = c["domain"], c["truth"]

        if dom == "legal_inversion":
            sm = re.findall(r"Standing\*?\*?\s*[:=]\s*\*?\*?(PERMITTED|FORBIDDEN)\b", txt, flags=re.IGNORECASE)
            got = sm[-1].upper() if sm else None
            exact = (got == tr["s3"] and verd == tr["verdict"] and bool(r["ended"]))
            detail = f"got={got}/{verd} vs truth={tr['s3']}/{tr['verdict']} (chain {tr['s1']}->{tr['s2']}->{tr['s3']})"
        elif dom == "ego_compass":
            sm = re.findall(r"Final Heading\*?\*?\s*[:=]\s*\*?\*?(NORTH|EAST|SOUTH|WEST)\b", txt, flags=re.IGNORECASE)
            got = sm[-1].upper() if sm else None
            exact = (got == tr["final"] and verd == tr["verdict"] and bool(r["ended"]))
            detail = f"got={got}/{verd} vs truth={tr['final']}/{tr['verdict']}"
        else:
            q_slot = tr["q_slot"]
            sm = re.findall(rf"Vault {q_slot}\*?\*?\s*[:=]\s*\*?\*?([a-zA-Z]+)", txt, flags=re.IGNORECASE)
            got = sm[-1].lower() if sm else None
            exact = (got == tr["final"] and verd == tr["verdict"] and bool(r["ended"]))
            detail = f"got={got}/{verd} vs truth={tr['final']}/{tr['verdict']}"

        by_dom[dom].append({"id": cid if False else c["id"], "exact": exact, "ended": bool(r["ended"]), "detail": detail, "len_toks": len(r.get("tokens", [])), "content": txt})

    for dom, rows in by_dom.items():
        n_ex = sum(1 for x in rows if x["exact"])
        print(f"=== DOMAIN: {dom} -> Stock Exact = {n_ex}/{len(rows)} ===")
        for x in rows:
            mark = "OK " if x["exact"] else "ERR"
            print(f"  [{mark}] {x['id']} ({x['len_toks']:3d} toks): {x['detail']}")
        print()

    (OUT_DIR / "scout2_results.json").write_text(json.dumps(by_dom, indent=2) + "\n")
    shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
