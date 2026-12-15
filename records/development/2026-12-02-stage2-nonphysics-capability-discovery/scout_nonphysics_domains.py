#!/usr/bin/env python3
"""Stage 2 Scout: Discover Natural Partial-Competence Non-Physics Capabilities in Stock Gemma 4 E2B.

Tests 3 non-physics, zero-arithmetic multi-step capabilities (12 instances each = 36 prompts, greedy temp=0):
  1. `pointer_swap`: 3-step value-addressed vs location-addressed container swaps in S_4 (zero numbers).
  2. `epistemic_chain`: 3-step nested epistemic endorsement / contradiction ("Reviewer 2 says Clerk 1 is mistaken;
     Auditor 3 finds Reviewer 2's objection unfounded") + policy check (zero numbers).
  3. `conditional_policy`: 3-step non-commutative conditional permission rules ("If role currently holds X, revoke Y,
     else grant Z") + authorization check (zero numbers).

Goal: Identify which domain(s) exhibit clean Starting Condition validity (~35%-75% Stock exactness with
independently verifiable intermediate operations and structured mid-chain failures) for deep 105-merge discovery.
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

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "records/development/2026-12-02-stage2-nonphysics-capability-discovery"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
STOCK_GGUF = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"


def build_pointer_swap_cases() -> list[dict[str, Any]]:
    """Domain 1: Value-addressed + relative swap composition on 4 named slots (A, B, C, D)."""
    configs = [
        ("ps-01", ["ruby", "key", "seal", "coin"], ("A", "B"), ("ruby", "C"), ("key", "D"), "C", "ruby"),
        ("ps-02", ["ruby", "key", "seal", "coin"], ("B", "C"), ("seal", "A"), ("ruby", "D"), "A", "ruby"),
        ("ps-03", ["ruby", "key", "seal", "coin"], ("A", "D"), ("coin", "B"), ("ruby", "C"), "B", "coin"),
        ("ps-04", ["ruby", "key", "seal", "coin"], ("C", "D"), ("coin", "A"), ("seal", "B"), "A", "seal"),
        ("ps-05", ["badge", "pass", "card", "ring"], ("A", "C"), ("badge", "D"), ("card", "B"), "D", "badge"),
        ("ps-06", ["badge", "pass", "card", "ring"], ("B", "D"), ("ring", "A"), ("pass", "C"), "A", "ring"),
        # Harder indirect chain: Op3 swaps two ITEMS' current boxes or swaps the box that Op2 just touched!
        ("ps-07", ["badge", "pass", "card", "ring"], ("A", "B"), ("pass", "C"), ("badge", "A"), "C", "badge"),
        ("ps-08", ["badge", "pass", "card", "ring"], ("B", "C"), ("card", "D"), ("pass", "B"), "D", "pass"),
        ("ps-09", ["lens", "map", "pen", "tape"], ("A", "D"), ("tape", "C"), ("lens", "A"), "C", "lens"),
        ("ps-10", ["lens", "map", "pen", "tape"], ("C", "D"), ("pen", "A"), ("tape", "C"), "A", "tape"),
        ("ps-11", ["lens", "map", "pen", "tape"], ("A", "C"), ("pen", "B"), ("lens", "A"), "B", "lens"),
        ("ps-12", ["lens", "map", "pen", "tape"], ("B", "D"), ("map", "C"), ("tape", "B"), "C", "tape"),
    ]
    cases = []
    slots = ["A", "B", "C", "D"]
    for cid, items, (s1a, s1b), (it2, s2b), (it3, s3b), q_slot, q_item in configs:
        state = dict(zip(slots, items))
        # Step 1: swap s1a and s1b
        state[s1a], state[s1b] = state[s1b], state[s1a]
        st1 = dict(state)
        # Step 2: swap whichever box currently holds `it2` with Box `s2b`
        cur2 = next(k for k, v in state.items() if v == it2)
        state[cur2], state[s2b] = state[s2b], state[cur2]
        st2 = dict(state)
        # Step 3: swap whichever box currently holds `it3` with Box `s3b`
        cur3 = next(k for k, v in state.items() if v == it3)
        state[cur3], state[s3b] = state[s3b], state[cur3]
        st3 = dict(state)
        verdict = "YES" if st3[q_slot] == q_item else "NO"

        prompt = (
            f"Four boxes (Box A, Box B, Box C, Box D) initially hold one item each: "
            f"Box A holds {items[0]}, Box B holds {items[1]}, Box C holds {items[2]}, and Box D holds {items[3]}.\n"
            f"Three operations occur in order:\n"
            f"1. Swap the contents of Box {s1a} and Box {s1b}.\n"
            f"2. Swap the contents of whichever box currently holds the {it2} with Box {s2b} (if already in Box {s2b}, nothing changes).\n"
            f"3. Swap the contents of whichever box currently holds the {it3} with Box {s3b} (if already in Box {s3b}, nothing changes).\n"
            f"Track each step concisely without skipping intermediate states. Does Box {q_slot} end up holding the {q_item}?\n"
            f"End with two lines:\n"
            f"Final Box {q_slot} = <item>\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "pointer_swap", "prompt": prompt,
            "truth": {"st1": st1, "st2": st2, "st3": st3, "final_slot": st3[q_slot], "verdict": verdict, "q_slot": q_slot},
        })
    return cases


def build_epistemic_chain_cases() -> list[dict[str, Any]]:
    """Domain 2: 3-stage nested epistemic / audit review chain (meta-endorsement vs meta-refutation)."""
    # (id, subject, pos_state, neg_state, init_is_pos, op2_flips, op3_flips, req_is_pos, phrasing_style)
    specs = [
        ("ep-01", "the archive credential", "VALID", "REVOKED", True,  True,  True,  True,  "audit"),
        ("ep-02", "the archive credential", "VALID", "REVOKED", False, True,  True,  True,  "audit"),
        ("ep-03", "the archive credential", "VALID", "REVOKED", True,  True,  False, True,  "audit"),
        ("ep-04", "the archive credential", "VALID", "REVOKED", True,  False, True,  True,  "audit"),
        ("ep-05", "the treaty clause",      "ACTIVE", "VOID",   True,  True,  True,  False, "legal"),
        ("ep-06", "the treaty clause",      "ACTIVE", "VOID",   False, True,  True,  False, "legal"),
        ("ep-07", "the treaty clause",      "ACTIVE", "VOID",   False, False, True,  True,  "legal"),
        ("ep-08", "the treaty clause",      "ACTIVE", "VOID",   True,  True,  False, False, "legal"),
        # Ambiguity-free but compositional: Stage 3 evaluates WHETHER Stage 2's *action* (rejection vs endorsement) was correct!
        ("ep-09", "the cargo manifest",     "CLEARED", "HELD",  True,  True,  True,  True,  "meta"),
        ("ep-10", "the cargo manifest",     "CLEARED", "HELD",  False, True,  True,  False, "meta"),
        ("ep-11", "the cargo manifest",     "CLEARED", "HELD",  True,  False, True,  False, "meta"),
        ("ep-12", "the cargo manifest",     "CLEARED", "HELD",  False, False, True,  True,  "meta"),
    ]
    cases = []
    for cid, subj, p_st, n_st, init_pos, f2, f3, req_pos, style in specs:
        s1 = init_pos
        s2 = (not s1) if f2 else s1
        s3 = (not s2) if f3 else s2
        st_str = lambda b: p_st if b else n_st
        verdict = "YES" if (s3 == req_pos) else "NO"

        w_init = st_str(s1)
        if style == "audit":
            r2_txt = "rejects Desk 1's determination and flips the status to the opposite" if f2 else "confirms Desk 1's determination without change"
            r3_txt = "overturns Desk 2's conclusion, reversing Desk 2's resulting status" if f3 else "upholds Desk 2's conclusion as stated"
        elif style == "legal":
            r2_txt = f"rules that Clerk A was mistaken (the status is the opposite of Clerk A's filing)" if f2 else "affirms Clerk A's filing as accurate"
            r3_txt = "finds Counsel B's assessment erroneous (the true status is the opposite of Counsel B's conclusion)" if f3 else "ratifies Counsel B's assessment"
        else:
            # Subtle meta-negation: "Auditor C rules that Inspector B's objection/approval was unfounded, restoring/inverting..."
            r2_word = "challenges Clerk A's entry as false" if f2 else "endorses Clerk A's entry as true"
            r3_word = "rules that Inspector B's assessment is itself false" if f3 else "confirms that Inspector B's assessment is true"
            r2_txt, r3_txt = r2_word, r3_word

        prompt = (
            f"Status of {subj} has only two possible values: {p_st} or {n_st}.\n"
            f"- Stage 1: Clerk A records {subj} as {w_init}.\n"
            f"- Stage 2: Inspector B {r2_txt}.\n"
            f"- Stage 3: Auditor C {r3_txt}.\n"
            f"Proceeding requires {subj} to be {st_str(req_pos)} after Stage 3. Reason step by step.\n"
            f"End with two lines:\n"
            f"Final Status = {p_st} or {n_st}\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "epistemic_chain", "prompt": prompt,
            "truth": {"s1": st_str(s1), "s2": st_str(s2), "s3": st_str(s3), "verdict": verdict},
        })
    return cases


def build_conditional_policy_cases() -> list[dict[str, Any]]:
    """Domain 3: Non-commutative conditional set transitions over {READ, EDIT, SIGN, PURGE}."""
    # Each rule: (cond_has, cond_perm, action, target_perm)
    specs = [
        ("cp-01", {"READ", "EDIT"}, (True, "EDIT", "grant", "SIGN"), (True, "SIGN", "revoke", "EDIT"), (False, "EDIT", "revoke", "READ"), "READ"),
        ("cp-02", {"READ"},         (False, "EDIT", "grant", "EDIT"), (True, "EDIT", "grant", "SIGN"), (True, "SIGN", "revoke", "READ"), "READ"),
        ("cp-03", {"READ", "SIGN"}, (True, "SIGN", "revoke", "READ"), (False, "READ", "grant", "EDIT"), (True, "EDIT", "revoke", "SIGN"), "SIGN"),
        ("cp-04", {"EDIT", "SIGN"}, (False, "READ", "grant", "READ"), (True, "READ", "revoke", "SIGN"), (False, "SIGN", "grant", "PURGE"), "PURGE"),
        ("cp-05", {"READ", "EDIT"}, (True, "READ", "revoke", "EDIT"), (True, "EDIT", "grant", "SIGN"), (False, "SIGN", "grant", "PURGE"), "SIGN"),
        ("cp-06", {"READ", "PURGE"},(True, "PURGE","revoke", "READ"), (True, "READ", "grant", "SIGN"), (False, "SIGN", "revoke", "PURGE"), "PURGE"),
        ("cp-07", {"EDIT"},         (True, "EDIT", "grant", "READ"), (True, "READ", "revoke", "EDIT"), (True, "EDIT", "grant", "SIGN"), "SIGN"),
        ("cp-08", {"SIGN"},         (True, "SIGN", "grant", "EDIT"), (True, "EDIT", "revoke", "SIGN"), (True, "SIGN", "grant", "READ"), "READ"),
        ("cp-09", {"READ", "EDIT", "SIGN"}, (True, "SIGN", "revoke", "EDIT"), (True, "EDIT", "revoke", "READ"), (True, "READ", "grant", "PURGE"), "PURGE"),
        ("cp-10", {"READ", "SIGN"}, (True, "READ", "grant", "EDIT"), (True, "EDIT", "revoke", "READ"), (True, "READ", "revoke", "SIGN"), "SIGN"),
        ("cp-11", {"EDIT", "PURGE"},(True, "PURGE","grant", "SIGN"), (True, "SIGN", "revoke", "EDIT"), (True, "EDIT", "revoke", "PURGE"), "PURGE"),
        ("cp-12", {"READ"},         (True, "READ", "grant", "SIGN"), (True, "SIGN", "revoke", "READ"), (True, "READ", "grant", "EDIT"), "EDIT"),
    ]
    cases = []
    for cid, init_set, r1, r2, r3, req_p in specs:
        cur = set(init_set)
        steps_truth = []
        rule_lines = []
        for idx, (must_have, c_p, act, t_p) in enumerate((r1, r2, r3), 1):
            cond_met = (c_p in cur) if must_have else (c_p not in cur)
            if cond_met:
                if act == "grant":
                    cur.add(t_p)
                else:
                    cur.discard(t_p)
            steps_truth.append(sorted(cur))
            cond_phrase = f"currently holds {c_p}" if must_have else f"currently lacks {c_p}"
            rule_lines.append(f"{idx}. If the badge {cond_phrase}, {act} {t_p}; otherwise make no change.")

        verdict = "YES" if (req_p in cur) else "NO"
        init_str = ", ".join(sorted(init_set))
        prompt = (
            f"An access badge starts with permissions: {{{init_str}}} (from the universe READ, EDIT, SIGN, PURGE).\n"
            f"Apply these three policy rules strictly in sequence (each rule checks the badge's state AFTER the previous rule):\n"
            + "\n".join(rule_lines) + "\n"
            f"After Rule 3, does the badge hold {req_p}? Show each rule's result concisely.\n"
            f"End with:\n"
            f"Verdict = YES or NO"
        )
        cases.append({
            "id": cid, "domain": "conditional_policy", "prompt": prompt,
            "truth": {"steps": steps_truth, "req": req_p, "verdict": verdict},
        })
    return cases


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_cases = build_pointer_swap_cases() + build_epistemic_chain_cases() + build_conditional_policy_cases()

    work_dir = Path("/tmp/stage2-scout")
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
        raise RuntimeError(f"Scout failed: {rc.stderr.decode()[-500:]}")
    print(f"Ran {len(all_cases)} non-physics Stock prompts in {time.monotonic()-t0:.1f}s\n")

    by_dom: dict[str, list[dict[str, Any]]] = {"pointer_swap": [], "epistemic_chain": [], "conditional_policy": []}
    for c in all_cases:
        r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
        txt = r["content"]
        vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", txt, flags=re.IGNORECASE)
        verd = vm[-1].upper() if vm else None
        dom = c["domain"]
        tr = c["truth"]

        if dom == "pointer_swap":
            q_slot = tr["q_slot"]
            sm = re.findall(rf"Final Box {q_slot}\*?\*?\s*[:=]\s*\*?\*?([a-zA-Z]+)", txt, flags=re.IGNORECASE)
            got_item = sm[-1].lower() if sm else None
            exact = (got_item == tr["final_slot"] and verd == tr["verdict"] and bool(r["ended"]))
            detail = f"got={got_item}/{verd} vs truth={tr['final_slot']}/{tr['verdict']}"
        elif dom == "epistemic_chain":
            sm = re.findall(r"Final Status\*?\*?\s*[:=]\s*\*?\*?([A-Z]+)", txt, flags=re.IGNORECASE)
            got_st = sm[-1].upper() if sm else None
            exact = (got_st == tr["s3"] and verd == tr["verdict"] and bool(r["ended"]))
            detail = f"got={got_st}/{verd} vs truth={tr['s3']}/{tr['verdict']}"
        else:
            exact = (verd == tr["verdict"] and bool(r["ended"]))
            detail = f"got={verd} vs truth={tr['verdict']}"

        rec = {"id": c["id"], "exact": exact, "ended": bool(r["ended"]), "detail": detail, "len_toks": len(r.get("tokens", [])), "content": txt}
        by_dom[dom].append(rec)

    for dom, rows in by_dom.items():
        n_ex = sum(1 for x in rows if x["exact"])
        print(f"=== DOMAIN: {dom} -> Stock Exact = {n_ex}/{len(rows)} ===")
        for x in rows:
            mark = "OK " if x["exact"] else "ERR"
            print(f"  [{mark}] {x['id']} ({x['len_toks']:3d} toks): {x['detail']}")
            if not x["exact"]:
                snippet = x["content"].replace("\n", " | ")
                print(f"        -> {snippet[:220]} ... {snippet[-180:]}")
        print()

    (OUT_DIR / "scout_results.json").write_text(json.dumps(by_dom, indent=2) + "\n")
    shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
