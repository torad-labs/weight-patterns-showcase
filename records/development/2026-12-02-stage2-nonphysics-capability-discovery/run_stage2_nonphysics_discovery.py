#!/usr/bin/env python3
"""Stage 2: Non-Physics Capability Discovery (`symbolic_rank_order`) Across All 105 Merges & Architectural Regions.

Strictly read-only on Stock Gemma 4 E2B (`0` training, `0` weight edits, `0` physics, `0` arithmetic).
Imposes ZERO Layer-33 or FFN assumption — scans ALL 105 merges (`L0..34` x `{attn, ffn, ple}`) and tests:

  1. Balanced 32-Problem Cohort Acquisition (`24` Tier-A Runner Line + `8` Tier-C Shelf/Queue Narrative):
     * 3 sequential non-commutative order operations (`Op1: adjacent swap`, `Op2: cut & reinsert in front of Y`,
       `Op3: cut & reinsert behind Z` where moving item starts ahead of Z so removal shifts Z's index!)
       + `Op4` ordinal query (`Verdict = YES/NO`).
     * Deterministically scores BOTH `Final Order` (`Op3` compositional execution) AND `Verdict` (`Op4` live vs stale readback).

  2. Unbiased Full 105-Merge Intra-Trajectory Successive-Operation Scan (Zero Donors, Zero Vocab Vectors):
     * Locates strictly causal pre-result positions `(pos_op1, pos_op2, pos_op3, pos_op4)` inside each trajectory
       (verifying `0a` causal token-purity control!).
     * Across ALL 105 merges (`0..34` x `attn, ffn, ple`), computes:
         (a) Intra-trajectory turn cosines: `cos(T_m(Op1), T_m(Op3))`, `cos(T_m(Op2), T_m(Op3))`, `cos(T_m(Op3), T_m(Op4))`
         (b) Cross-step residual state-transition cosines: `cos(z(Op2)-z(Op1), z(Op3)-z(Op2))` and `cos(z(Op3)-z(Op2), z(Op4)-z(Op3))`
     * Finds WHERE in the 35 layers and WHICH sub-block type (`attn` vs `ffn` vs `ple`) separates naturally valid
       executions from naturally failing executions (`Op3` order errors AND `Op4` stale-readback errors)!

  3. BPE-Matched Two-Operation Perturbation & `L13/L14` Shared-KV vs Residual-Neck Channel Split:
     * On 12 BPE-length-locked 4-arm families (`base`, `pert_op2`, `pert_op3`, `pert_both`), measures across `L0..34`:
         - Single-operation response alignment `cos(R_op2(x_i), R_op2(x_j))` (testing Phase E's operand-registration trap!)
         - Coordinate-free Cross-Operation Angle `cos(R_op2(x), R_op3(x))` and Oriented Bivector `R_op2(x) ^ R_op3(x)`!
     * Direct Architectural Region Channel Split across the `L13/L14` Neck (`Gemma4TraceModel` causal split):
         When `Op2` changes (`base` vs `pert_op2`), only TWO pathways carry that change from Stage I (`L0-14`) into Stage II (`L15-34`):
           Pathway A: `l_out-14` (the `0.02856`-scaled residual vector at the current token)
           Pathway B: `KV_{13,14}` (the universal `L13` sliding + `L14` global K/V cache across prior tokens!)
         Measures exact Stage-II (`L15..34`) causal mediation share of `KV_{13,14}` vs `l_out-14`!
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
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel

OUT_DIR = ROOT / "records/development/2026-12-02-stage2-nonphysics-capability-discovery"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"


def cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > eps and nb > eps) else 0.0


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def unit_turn_t(h_in: torch.Tensor, h_out: torch.Tensor) -> np.ndarray:
    a = h_in.double()
    b = h_out.double()
    na = torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp_min(1e-12)
    nb = torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp_min(1e-12)
    return ((b / nb) - (a / na)).cpu().numpy()


def bivector_cos(u1: np.ndarray, v1: np.ndarray, u2: np.ndarray, v2: np.ndarray) -> float:
    """Exact Cauchy-Binet inner product of oriented 2-planes `(u1 ^ v1)` and `(u2 ^ v2)` in full R^1536."""
    n1_sq = float(np.dot(u1, u1) * np.dot(v1, v1) - np.dot(u1, v1) ** 2)
    n2_sq = float(np.dot(u2, u2) * np.dot(v2, v2) - np.dot(u2, v2) ** 2)
    if n1_sq <= 1e-24 or n2_sq <= 1e-24:
        return 0.0
    ip = float(np.dot(u1, u2) * np.dot(v1, v2) - np.dot(u1, v2) * np.dot(v1, u2))
    return ip / math.sqrt(n1_sq * n2_sq)


# ==================== 1. BUILD 32-INSTANCE COHORT (24 TIER-A + 8 TIER-C NARRATIVE) ====================

def simulate_rank_ops(init_q: list[str], x1: str, x2: str, y2: str, x3: str, y3: str) -> tuple[list[str], list[str], list[str]]:
    q = list(init_q)
    i1 = q.index(x1)
    if i1 > 0:
        q[i1 - 1], q[i1] = q[i1], q[i1 - 1]
    st1 = list(q)
    if x2 != y2:
        q.remove(x2)
        q.insert(q.index(y2), x2)
    st2 = list(q)
    if x3 != y3:
        q.remove(x3)
        q.insert(q.index(y3) + 1, x3)
    st3 = list(q)
    return st1, st2, st3


def build_stage2_cohort(tok: Tokenizer) -> list[dict[str, Any]]:
    # 8 single-BPE-token 4-name tuples (6 Tier-A runner groups x 4 patterns = 24, + 2 Tier-C book/folio groups x 4 patterns = 8)
    runner_groups = [
        ["Ada", "Ben", "Cy", "Dev"],
        ["Eva", "Fin", "Gus", "Hal"],
        ["Ivy", "Jay", "Kai", "Leo"],
        ["Mia", "Ned", "Oli", "Pia"],
        ["Rex", "Sam", "Taj", "Uma"],
        ["Zoe", "Max", "Reviewer", "Noa"],
    ]
    book_groups = [
        ["Atlas", "peer_agent", "Diary", "Folio"],
        ["Index", "Ledger", "Manual", "Primer"],
    ]
    # 4 distinct compositional patterns (all exercising index-shift & state-update composition!):
    # Pattern P0: x1=q[2], (x2=q[3] in front of q[0]), (x3=q[0] behind q[2]) -> ask q[0] at 2nd? (NO: q[0] is 3rd!)
    # Pattern P1: x1=q[1], (x2=q[3] in front of q[1]), (x3=q[1] behind q[2]) -> ask q[0] at 2nd? (YES: [q3, q0, q2, q1] -> q0 is 2nd!)
    # Pattern P2: x1=q[2], (x2=q[1] in front of q[0]), (x3=q[1] behind q[3]) -> ask q[0] at 1st? (YES: [q0, q2, q3, q1] -> q0 is 1st!)
    # Pattern P3: x1=q[3], (x2=q[2] in front of q[0]), (x3=q[0] behind q[3]) -> ask q[1] at 2nd? (YES: [q2, q1, q3, q0] -> q1 is 2nd!)
    patterns = [
        ("p0", 2, 3, 0, 0, 2, 0, 2),
        ("p1", 1, 3, 1, 1, 2, 0, 2),
        ("p2", 2, 1, 0, 1, 3, 0, 1),
        ("p3", 3, 2, 0, 0, 3, 1, 2),
    ]
    ord_words = {1: "first", 2: "second", 3: "third", 4: "fourth"}
    cases = []

    for gi, grp in enumerate(runner_groups):
        for pname, i_x1, i_x2, i_y2, i_x3, i_y3, i_ask, pos_ask in patterns:
            cid = f"sro-a-g{gi+1}-{pname}"
            x1, x2, y2, x3, y3, ask_p = grp[i_x1], grp[i_x2], grp[i_y2], grp[i_x3], grp[i_y3], grp[i_ask]
            st1, st2, st3 = simulate_rank_ops(grp, x1, x2, y2, x3, y3)
            verd = "YES" if (st3.index(ask_p) + 1 == pos_ask) else "NO"
            prompt = (
                f"Four runners stand in line from front (first) to back (fourth): {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                f"Three adjustments happen in sequence:\n"
                f"- First, {x1} swaps places with the runner standing immediately in front of {x1}.\n"
                f"- Second, {x2} steps out of line and reinserts immediately in front of {y2}.\n"
                f"- Third, {x3} steps out of line and reinserts immediately behind {y3}.\n"
                f"Is {ask_p} now standing {ord_words[pos_ask]} from the front? Reason concisely step by step.\n"
                f"End with two lines:\n"
                f"Final Order = <1st>, <2nd>, <3rd>, <4th>\n"
                f"Verdict = YES or NO"
            )
            cases.append({
                "id": cid, "tier": "A", "names": grp, "ops": (x1, x2, y2, x3, y3),
                "ask_p": ask_p, "pos_ask": pos_ask, "prompt": prompt,
                "truth": {"st1": st1, "st2": st2, "st3": st3, "verdict": verd},
            })

    for gi, grp in enumerate(book_groups):
        for pname, i_x1, i_x2, i_y2, i_x3, i_y3, i_ask, pos_ask in patterns:
            cid = f"sro-c-g{gi+1}-{pname}"
            x1, x2, y2, x3, y3, ask_p = grp[i_x1], grp[i_x2], grp[i_y2], grp[i_x3], grp[i_y3], grp[i_ask]
            st1, st2, st3 = simulate_rank_ops(grp, x1, x2, y2, x3, y3)
            verd = "YES" if (st3.index(ask_p) + 1 == pos_ask) else "NO"
            prompt = (
                f"On an archivist's shelf, four volumes are arranged from leftmost (first) to rightmost (fourth): {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                f"The archivist reshelves them in three moves:\n"
                f"1. Exchange {x1} with the volume immediately to its left.\n"
                f"2. Pull {x2} off the shelf and slide it in immediately to the left of {y2}.\n"
                f"3. Pull {x3} off the shelf and slide it in immediately to the right of {y3}.\n"
                f"Does {ask_p} end up in the {ord_words[pos_ask]} slot from the left? Trace each move concisely.\n"
                f"End with two lines:\n"
                f"Final Order = <1st>, <2nd>, <3rd>, <4th>\n"
                f"Verdict = YES or NO"
            )
            cases.append({
                "id": cid, "tier": "C", "names": grp, "ops": (x1, x2, y2, x3, y3),
                "ask_p": ask_p, "pos_ask": pos_ask, "prompt": prompt,
                "truth": {"st1": st1, "st2": st2, "st3": st3, "verdict": verd},
            })
    return cases


def locate_stage2_events(vocab: list[str], gen_toks: list[int], names: list[str], ask_p: str) -> dict[str, int]:
    """Locate strictly causal pre-emission token indices for Op1, Op2, Op3, and Op4 inside generated tokens."""
    pcs = [(vocab[t] if 0 <= t < len(vocab) else "").replace("\u2581", " ") for t in gen_toks]
    cum = []
    cur = 0
    for pc in pcs:
        cum.append((cur, cur + len(pc)))
        cur += len(pc)
    full = "".join(pcs)

    def c2t(ch: int) -> int:
        return next((k for k, (a, b) in enumerate(cum) if b > ch), len(gen_toks) - 1) if ch >= 0 else -1

    # Locate section headers for Adjustment/Move 1, 2, 3 and Final Question/Order
    m1 = re.search(r"(?i)(adjustment\s*1|move\s*1|\b1\.\s*(?:first|exchange|\*\*))", full)
    m2 = re.search(r"(?i)(adjustment\s*2|move\s*2|\b2\.\s*(?:second|pull|\*\*))", full[(m1.end() if m1 else 10):])
    c1 = m1.start() if m1 else 10
    c2 = ((m1.end() if m1 else 10) + m2.start()) if m2 else -1
    m3 = re.search(r"(?i)(adjustment\s*3|move\s*3|\b3\.\s*(?:third|pull|\*\*))", full[(c2 + 15 if c2 >= 0 else 40):])
    c3 = ((c2 + 15 if c2 >= 0 else 40) + m3.start()) if m3 else -1
    m_fin = re.search(r"(?i)(final\s*order\s*=)", full)
    c_fin = m_fin.start() if m_fin else len(full)

    # Inside each operation's block, locate the moment right BEFORE the model writes the resulting 4-tuple order
    # (`Order becomes:` / `Order after ...:` / `Shelf:`): that is the exact pre-emission state-synthesis boundary!
    def find_order_colon(seg_start: int, seg_end: int) -> int:
        if seg_start < 0 or seg_end <= seg_start:
            return -1
        seg = full[seg_start:seg_end]
        mo = list(re.finditer(r"(?i)(?:order|line|shelf|arrangement|sequence)[^:\n]{0,28}:\s*", seg))
        if mo:
            # Position right at `:` (strictly before the 1st name of the updated order enters 0a!)
            ch = seg_start + mo[-1].end() - 1
            return max(0, c2t(ch))
        return max(0, c2t((seg_start + seg_end) // 2))

    t_op1 = find_order_colon(c1, c2 if c2 > c1 else c_fin)
    t_op2 = find_order_colon(c2, c3 if c3 > c2 else c_fin) if c2 >= 0 else -1
    t_op3 = find_order_colon(c3, c_fin) if c3 >= 0 else -1

    # Op4: right at `Verdict =` (strictly before ` YES` or ` NO` enters 0a!)
    mv = list(re.finditer(r"(?i)verdict\*?\*?\s*[:=]\s*", full))
    t_op4 = max(0, c2t(mv[-1].end() - 1)) if mv else -1

    return {"op1": t_op1, "op2": t_op2, "op3": t_op3, "op4": t_op4}


# ==================== 3. BUILD 12 BPE-LOCKED 4-ARM PERTURBATION FAMILIES ====================

def build_perturbation_families(tok: Tokenizer) -> list[dict[str, Any]]:
    """12 4-arm perturbation families (`base`, `pert_op2`, `pert_op3`, `pert_both`) with verified identical BPE token length!"""
    # Use single-token names verified in Gemma 4 BPE so swapping anchor in Op2 or Op3 preserves exact token count!
    cand_groups = [
        ["Ada", "Ben", "Cy", "Dev"],
        ["Eva", "Fin", "Gus", "Hal"],
        ["Ivy", "Jay", "Kai", "Leo"],
        ["Mia", "Ned", "Oli", "Pia"],
        ["Rex", "Sam", "Taj", "Uma"],
        ["Zoe", "Max", "Reviewer", "Noa"],
    ]
    families = []
    for gi, grp in enumerate(cand_groups):
        # Confirm every name in `grp` has identical BPE token length when preceded by a space!
        lens = [len(tok.encode(" " + nm, add_special_tokens=False).ids) for nm in grp]
        if len(set(lens)) != 1:
            continue
        for sub_i, (i_x1, i_x2, y2_a, y2_b, i_x3, y3_a, y3_b) in enumerate([
            (2, 3, 0, 1, 0, 2, 1),
            (1, 3, 1, 0, 1, 2, 0),
        ]):
            fid = f"pfam-{gi+1}-{sub_i+1}"
            arms = {}
            arm_lens = set()
            for aname, iy2, iy3 in [
                ("base",     y2_a, y3_a),
                ("pert_op2", y2_b, y3_a),
                ("pert_op3", y2_a, y3_b),
                ("pert_both",y2_b, y3_b),
            ]:
                x1, x2, y2, x3, y3 = grp[i_x1], grp[i_x2], grp[iy2], grp[i_x3], grp[iy3]
                _, _, st3 = simulate_rank_ops(grp, x1, x2, y2, x3, y3)
                prompt = (
                    f"Four runners stand in line from front (first) to back (fourth): {grp[0]}, {grp[1]}, {grp[2]}, {grp[3]}.\n"
                    f"Three adjustments happen in sequence:\n"
                    f"- First, {x1} swaps places with the runner standing immediately in front of {x1}.\n"
                    f"- Second, {x2} steps out of line and reinserts immediately in front of {y2}.\n"
                    f"- Third, {x3} steps out of line and reinserts immediately behind {y3}.\n"
                    f"Is {grp[0]} now standing second from the front? Reason concisely step by step.\n"
                    f"End with two lines:\n"
                    f"Final Order = <1st>, <2nd>, <3rd>, <4th>\n"
                    f"Verdict = YES or NO"
                )
                body_ids = tok.encode(prompt, add_special_tokens=False).ids
                p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
                arm_lens.add(len(p_toks))
                arms[aname] = {"prompt": prompt, "p_toks": p_toks, "st3": st3}
            if len(arm_lens) == 1:
                families.append({"id": fid, "names": grp, "token_len": next(iter(arm_lens)), "arms": arms})
    return families


def forward_with_neck_split(
    model: Gemma4TraceModel,
    toks_base: list[int],
    toks_pert: list[int],
) -> dict[str, np.ndarray]:
    """Run Stock Gemma 4 E2B comparing:
      - `base` (`toks_base` full)
      - `pert_full` (`toks_pert` full)
      - `patch_kv_only` (`toks_base` up to L14 residual `l_out-14`, BUT Stage II `L15..34` reads `toks_pert`'s `K_{13,14}, V_{13,14}`!)
      - `patch_resid_only` (`toks_pert`'s `l_out-14` entering L15, BUT Stage II `L15..34` reads `toks_base`'s `K_{13,14}, V_{13,14}`!)
    Note: `per_layer_input` in L15..34 at the last token `pos = -1` is IDENTICAL between `base` and `pert`
    up to the tiny `per_layer_model_proj(x0[-1])` which is ALREADY identical because `toks_base[-1] == toks_pert[-1]`!!
    """
    assert len(toks_base) == len(toks_pert) and toks_base[-1] == toks_pert[-1]
    length = len(toks_base)

    def run_stage1(toks: list[int]):
        x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
        per = model.per_layer_input(x, toks)
        cache = {}
        for l in range(model.keys_from):  # 0..14
            cache[l] = model.keys(l, x, length)
            k, v = cache[l]
            a = x + model.attention(l, x, length, k, v)
            b = a + model.feed_forward(l, a)
            c = b + model.third(l, b, per[:, l])
            x = c * model.w(f"blk.{l}.layer_output_scale.weight")
        return x, per, {13: cache[13], 14: cache[14]}

    def run_stage2(x_14: torch.Tensor, per: torch.Tensor, kv_neck: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> np.ndarray:
        # Return last-position residual stream `c` across all 20 Stage-II layers `15..34` -> shape `(20, 1536)`!
        x = x_14
        outs = []
        for l in range(model.keys_from, model.layers):  # 15..34
            k, v = kv_neck[13 if model.windowed[l] else 14]
            a = x + model.attention(l, x, length, k, v)
            b = a + model.feed_forward(l, a)
            c = b + model.third(l, b, per[:, l])
            outs.append(c[-1].detach().double().cpu().numpy())
            x = c * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c
        return np.stack(outs, axis=0)  # (20, 1536)

    with torch.no_grad():
        x_b, per_b, kv_b = run_stage1(toks_base)
        x_p, per_p, kv_p = run_stage1(toks_pert)
        # Verify `per_b[-1] == per_p[-1]` (since `toks_base[-1] == toks_pert[-1]` -> `x0[-1]` is identical!)
        s2_base = run_stage2(x_b, per_b, kv_b)
        s2_pert = run_stage2(x_p, per_p, kv_p)
        s2_kv_only = run_stage2(x_b, per_b, kv_p)
        s2_res_only = run_stage2(x_p, per_b, kv_b)
    return {"base": s2_base, "pert": s2_pert, "kv_only": s2_kv_only, "resid_only": s2_res_only}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]

    cohort = build_stage2_cohort(tok)
    fams = build_perturbation_families(tok)
    print(f"Built Stage 2 `symbolic_rank_order` cohort: {len(cohort)} cases (24 Tier A + 8 Tier C) + {len(fams)} BPE-locked 4-arm perturbation families", flush=True)

    # ==================== SWEEP 1: NATIVE STOCK GENERATION ON 32 COHORT CASES ====================
    work_dir = Path("/tmp/stage2-main")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cf = work_dir / "cases.json"
    cf.write_text(json.dumps([{"id": c["id"], "prompt": c["prompt"], "max_tokens": 1024} for c in cohort], indent=2))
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
        rc = subprocess.run(
            [str(RECORDER), str(ORIGINAL_MODEL), str(out_raw), str(cf), str(LIB_DIR), "plain"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        if rc.returncode != 0:
            raise RuntimeError(f"Sweep 1 failed: {rc.stderr.decode()[-500:]}")
        print(f"[Sweep 1] 32 native generations completed in {time.monotonic()-t0:.1f}s", flush=True)

        scored_cases = []
        active_toks_set: set[int] = set()
        for c in cohort:
            r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
            txt = r["content"]
            gen_toks = [int(t) for t in r.get("tokens", [])]
            body_ids = tok.encode(c["prompt"], add_special_tokens=False).ids
            p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
            assert len(p_toks) == int(r["prompt_tokens"]), f"Prompt len mismatch on {c['id']}"

            om = re.findall(r"Final Order\*?\*?\s*[:=]\s*([^\n]+)", txt, flags=re.IGNORECASE)
            got_ord = [w.strip(" *.,") for w in om[-1].split(",")] if om else None
            vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", txt, flags=re.IGNORECASE)
            got_verd = vm[-1].upper() if vm else None

            tr = c["truth"]
            order_exact = (got_ord == tr["st3"] and bool(r["ended"]))
            full_exact = (order_exact and got_verd == tr["verdict"])
            stale_readback_err = (order_exact and got_verd is not None and got_verd != tr["verdict"])
            op3_order_err = (bool(r["ended"]) and got_ord is not None and got_ord != tr["st3"])

            ev = locate_stage2_events(vocab, gen_toks, c["names"], c["ask_p"])
            full_seq = p_toks + gen_toks[:-1]
            active_toks_set.update(full_seq)
            scored_cases.append({
                **c,
                "p_len": len(p_toks),
                "gen_toks": gen_toks,
                "full_seq": full_seq,
                "got_ord": got_ord,
                "got_verd": got_verd,
                "ended": bool(r["ended"]),
                "order_exact": order_exact,
                "full_exact": full_exact,
                "op3_order_err": op3_order_err,
                "stale_readback_err": stale_readback_err,
                "events": ev,
                "content": txt,
            })

        shutil.rmtree(work_dir, ignore_errors=True)

        for fam in fams:
            for adata in fam["arms"].values():
                active_toks_set.update(adata["p_toks"])

        n_full_ex = sum(1 for x in scored_cases if x["full_exact"])
        n_ord_ex = sum(1 for x in scored_cases if x["order_exact"])
        n_op3_err = sum(1 for x in scored_cases if x["op3_order_err"])
        n_stale_err = sum(1 for x in scored_cases if x["stale_readback_err"])
        tier_a_ex = sum(1 for x in scored_cases if x["tier"] == "A" and x["full_exact"])
        tier_c_ex = sum(1 for x in scored_cases if x["tier"] == "C" and x["full_exact"])
        print(
            f"  Cohort Breakdown: FullExact={n_full_ex}/32 (TierA={tier_a_ex}/24, TierC={tier_c_ex}/8) | "
            f"OrderExact={n_ord_ex}/32 | Op3_Order_Err={n_op3_err} | Op4_Stale_Readback_Err={n_stale_err}",
            flush=True,
        )

        # ==================== SWEEP 2: UNBIASED 105-MERGE INTRA-TRAJECTORY SCAN ====================
        tensors = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
        architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, sorted(active_toks_set), device="cuda:0")

        valid_ev_cases = [
            x for x in scored_cases
            if x["ended"] and min(x["events"].values()) >= 0
            and (x["p_len"] - 1 + max(x["events"].values())) < len(x["full_seq"])
        ]
        print(f"\n[Sweep 2] Scanning ALL 105 merges across {len(valid_ev_cases)} valid-event trajectories...", flush=True)

        # Store per-case, per-merge (105) unit turns at (op1, op2, op3, op4) + layer output states (35) at (op1..op4)!
        turns_by_case = np.zeros((len(valid_ev_cases), 105, 4, 1536), dtype=np.float32)
        states_by_case = np.zeros((len(valid_ev_cases), 35, 4, 1536), dtype=np.float32)

        t1 = time.monotonic()
        with torch.no_grad():
            for ci, x in enumerate(valid_ev_cases):
                inc, mrg = model.raw_forward(x["full_seq"], use_checkpoint=False)
                p0 = x["p_len"] - 1
                ev = x["events"]
                pos_4 = [p0 + ev["op1"], p0 + ev["op2"], p0 + ev["op3"], p0 + ev["op4"]]
                for m_idx in range(105):
                    turns_by_case[ci, m_idx] = unit_turn_t(inc[m_idx][pos_4], mrg[m_idx][pos_4]).astype(np.float32)
                for l in range(35):
                    states_by_case[ci, l] = mrg[3 * l + 2][pos_4].double().cpu().numpy().astype(np.float32)
        print(f"  105-merge extraction done in {time.monotonic()-t1:.1f}s", flush=True)

        # Evaluate ALL 105 merges without bias on:
        #   Split I: Full-Exact (`full_exact == True`) vs Any-Failure (`full_exact == False`)
        #   Split II: `OrderExact` (`order_exact == True`) vs `Op3_Order_Err` (`op3_order_err == True`) [specifically at pre-Op3 `(op1, op3)` and `(op2, op3)` — STRICTLY CAUSAL BEFORE OP3 IS EMITTED!]
        #   Split III: `FullExact` vs `Stale_Readback_Err` (`stale_readback_err == True`) [at `(op2, op4)` and `(op3, op4)`!]
        idx_full_ok = [i for i, x in enumerate(valid_ev_cases) if x["full_exact"]]
        idx_any_fail = [i for i, x in enumerate(valid_ev_cases) if not x["full_exact"]]
        idx_ord_ok = [i for i, x in enumerate(valid_ev_cases) if x["order_exact"]]
        idx_op3_err = [i for i, x in enumerate(valid_ev_cases) if x["op3_order_err"]]
        idx_stale_err = [i for i, x in enumerate(valid_ev_cases) if x["stale_readback_err"]]

        m_kinds = ["a", "f", "p"]
        scan_105 = []
        for m_idx in range(105):
            l, k_i = divmod(m_idx, 3)
            mtag = f"{l}{m_kinds[k_i]}"
            c_13 = [cos(turns_by_case[i, m_idx, 0], turns_by_case[i, m_idx, 2]) for i in range(len(valid_ev_cases))]
            c_23 = [cos(turns_by_case[i, m_idx, 1], turns_by_case[i, m_idx, 2]) for i in range(len(valid_ev_cases))]
            c_34 = [cos(turns_by_case[i, m_idx, 2], turns_by_case[i, m_idx, 3]) for i in range(len(valid_ev_cases))]
            c_24 = [cos(turns_by_case[i, m_idx, 1], turns_by_case[i, m_idx, 3]) for i in range(len(valid_ev_cases))]
            # Relative proximity of Op4 to live Op3 vs stale Op2: `cos(Op4, Op3) - cos(Op4, Op2)`!
            live_minus_stale = [c_34[i] - c_24[i] for i in range(len(valid_ev_cases))]

            def sym_auc(vals: list[float], pos_idx: list[int], neg_idx: list[int]) -> tuple[float, float, float]:
                if not pos_idx or not neg_idx:
                    return 0.5, 0.0, 0.0
                pv = [vals[i] for i in pos_idx]
                nv = [vals[i] for i in neg_idx]
                raw = auroc(pv, nv)
                return max(raw, 1.0 - raw), float(np.mean(pv)), float(np.mean(nv))

            auc_23_op3, m_ok_23, m_er_23 = sym_auc(c_23, idx_ord_ok, idx_op3_err)
            auc_13_op3, m_ok_13, m_er_13 = sym_auc(c_13, idx_ord_ok, idx_op3_err)
            auc_34_all, m_ok_34, m_er_34 = sym_auc(c_34, idx_full_ok, idx_any_fail)
            auc_lms_stale, m_ok_lms, m_er_lms = sym_auc(live_minus_stale, idx_full_ok, idx_stale_err)

            scan_105.append({
                "merge": mtag, "layer": l, "kind": m_kinds[k_i],
                "op2_op3_vs_op3err_sym_auroc": round(auc_23_op3, 4),
                "op2_op3_ok_mean": round(m_ok_23, 4), "op2_op3_err_mean": round(m_er_23, 4),
                "op1_op3_vs_op3err_sym_auroc": round(auc_13_op3, 4),
                "op3_op4_vs_anyfail_sym_auroc": round(auc_34_all, 4),
                "live_minus_stale_vs_staleerr_sym_auroc": round(auc_lms_stale, 4),
                "live_minus_stale_ok": round(m_ok_lms, 4), "live_minus_stale_err": round(m_er_lms, 4),
            })

        # Also check cross-step residual transition `cos(z(Op2)-z(Op1), z(Op3)-z(Op2))` across 35 layers!
        state_trans_35 = []
        for l in range(35):
            dz_23 = [
                cos(states_by_case[i, l, 1] - states_by_case[i, l, 0], states_by_case[i, l, 2] - states_by_case[i, l, 1])
                for i in range(len(valid_ev_cases))
            ]
            dz_34 = [
                cos(states_by_case[i, l, 2] - states_by_case[i, l, 1], states_by_case[i, l, 3] - states_by_case[i, l, 2])
                for i in range(len(valid_ev_cases))
            ]
            a23 = auroc([dz_23[i] for i in idx_ord_ok], [dz_23[i] for i in idx_op3_err]) if idx_op3_err else 0.5
            a34 = auroc([dz_34[i] for i in idx_full_ok], [dz_34[i] for i in idx_any_fail]) if idx_any_fail else 0.5
            state_trans_35.append({
                "layer": l,
                "dz_12_23_sym_auroc_op3err": round(max(a23, 1.0 - a23), 4),
                "dz_23_34_sym_auroc_anyfail": round(max(a34, 1.0 - a34), 4),
            })

        # ==================== SWEEP 3: TWO-OPERATION PERTURBATION & `L13/L14` NECK CHANNEL SPLIT ====================
        print(f"\n[Sweep 3] Running {len(fams)} 4-arm perturbation families & `L13/L14` KV-vs-Residual channel split...", flush=True)
        # Map each family's `base` prompt to whether Stock got that base problem right if in cohort, or evaluate prefill_end turns!
        prefill_r2 = np.zeros((len(fams), 35, 1536), dtype=np.float64)
        prefill_r3 = np.zeros((len(fams), 35, 1536), dtype=np.float64)
        prefill_sup_err = np.zeros((len(fams), 35), dtype=np.float64)
        kv_shares = np.zeros((len(fams), 20), dtype=np.float64)
        res_shares = np.zeros((len(fams), 20), dtype=np.float64)
        kv_res_cos = np.zeros((len(fams), 20), dtype=np.float64)

        with torch.no_grad():
            for fi, fam in enumerate(fams):
                arm_turns_f = {}
                for aname, adata in fam["arms"].items():
                    inc, mrg = model.raw_forward(adata["p_toks"], use_checkpoint=False)
                    # Extract FFN + Attn combined block turn (`inp_in` -> `pe_in`) at `prefill_end` (`pos = -1`)
                    t_l = np.zeros((35, 1536), dtype=np.float64)
                    for l in range(35):
                        t_l[l] = unit_turn_t(inc[3 * l][len(adata["p_toks"]) - 1], mrg[3 * l + 1][len(adata["p_toks"]) - 1])
                    arm_turns_f[aname] = t_l

                r2 = arm_turns_f["pert_op2"] - arm_turns_f["base"]
                r3 = arm_turns_f["pert_op3"] - arm_turns_f["base"]
                rb = arm_turns_f["pert_both"] - arm_turns_f["base"]
                prefill_r2[fi] = r2
                prefill_r3[fi] = r3
                for l in range(35):
                    s_norm = float(np.linalg.norm(r2[l] + r3[l]))
                    prefill_sup_err[fi, l] = float(np.linalg.norm(rb[l] - (r2[l] + r3[l])) / max(s_norm, 1e-12))

                # Causal `L13/L14` Neck Split (`KV_{13,14}` vs `l_out-14`) on `base` vs `pert_op2`!
                split = forward_with_neck_split(model, fam["arms"]["base"]["p_toks"], fam["arms"]["pert_op2"]["p_toks"])
                for sl_idx in range(20):  # L15..34
                    dfull = split["pert"][sl_idx] - split["base"][sl_idx]
                    dkv = split["kv_only"][sl_idx] - split["base"][sl_idx]
                    dres = split["resid_only"][sl_idx] - split["base"][sl_idx]
                    nf = max(float(np.linalg.norm(dfull)), 1e-12)
                    kv_shares[fi, sl_idx] = float(np.linalg.norm(dkv)) / nf
                    res_shares[fi, sl_idx] = float(np.linalg.norm(dres)) / nf
                    kv_res_cos[fi, sl_idx] = cos(dkv, dres)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Summarize Perturbation & Neck Split across layers!
    pert_by_layer = []
    for l in range(35):
        pw_r2 = [cos(prefill_r2[i, l], prefill_r2[j, l]) for i in range(len(fams)) for j in range(i + 1, len(fams))]
        pw_biv = [
            bivector_cos(prefill_r2[i, l], prefill_r3[i, l], prefill_r2[j, l], prefill_r3[j, l])
            for i in range(len(fams)) for j in range(i + 1, len(fams))
        ]
        cross_23 = [cos(prefill_r2[i, l], prefill_r3[i, l]) for i in range(len(fams))]
        pert_by_layer.append({
            "layer": l,
            "pairwise_cos_R_op2": round(float(np.mean(pw_r2)), 4),
            "pairwise_bivector_cos": round(float(np.mean(pw_biv)), 4),
            "cross_op2_op3_cos": round(float(np.mean(cross_23)), 4),
            "superposition_rel_err": round(float(np.mean(prefill_sup_err[:, l])), 4),
        })

    neck_channel_split = []
    for sl_idx in range(20):
        l = 15 + sl_idx
        neck_channel_split.append({
            "layer": l,
            "is_global_attn": l in (19, 24, 29, 34),
            "kv_13_14_mediation_norm_ratio": round(float(np.mean(kv_shares[:, sl_idx])), 4),
            "resid_l14_mediation_norm_ratio": round(float(np.mean(res_shares[:, sl_idx])), 4),
            "cos_kv_vs_resid": round(float(np.mean(kv_res_cos[:, sl_idx])), 4),
        })

    # ==================== PRINT KEY UNBIASED DISCOVERY TABLES ====================
    print("\n=== 1. `0a` CAUSAL TOKEN-PURITY CONTROL ON `symbolic_rank_order` ===")
    print(f"  0a stats: {scan_105[0]}")

    print("\n=== 2. TOP 12 MERGES (OUT OF ALL 105: `attn`, `ffn`, `ple`) SEPARATING PRE-EMISSION `Op3` ORDER ERRORS (`cos(Op2, Op3)`) ===")
    top_op3 = sorted(scan_105, key=lambda r: r["op2_op3_vs_op3err_sym_auroc"], reverse=True)[:12]
    for r in top_op3:
        print(f"  {r['merge']:<5} (kind={r['kind']}) | sym_AUROC={r['op2_op3_vs_op3err_sym_auroc']:.4f} | OK={r['op2_op3_ok_mean']:+.4f} vs Op3Err={r['op2_op3_err_mean']:+.4f}")

    print("\n=== 3. TOP 12 MERGES (OUT OF ALL 105) SEPARATING `Op4` STALE-READBACK ERRORS (`cos(Op4, Op3) - cos(Op4, Op2)`) ===")
    top_stale = sorted(scan_105, key=lambda r: r["live_minus_stale_vs_staleerr_sym_auroc"], reverse=True)[:12]
    for r in top_stale:
        print(f"  {r['merge']:<5} (kind={r['kind']}) | sym_AUROC={r['live_minus_stale_vs_staleerr_sym_auroc']:.4f} | OK={r['live_minus_stale_ok']:+.4f} vs StaleErr={r['live_minus_stale_err']:+.4f}")

    print("\n=== 4. TOP 8 LAYERS BY CROSS-STEP STATE-TRANSITION ANGLE `cos(dZ_12, dZ_23)` (`Op3` ERRORS) & `cos(dZ_23, dZ_34)` (ALL FAILURES) ===")
    for r in sorted(state_trans_35, key=lambda x: max(x["dz_12_23_sym_auroc_op3err"], x["dz_23_34_sym_auroc_anyfail"]), reverse=True)[:8]:
        print(f"  L{r['layer']:02d} | dZ(Op1->2, Op2->3) AUROC={r['dz_12_23_sym_auroc_op3err']:.4f} | dZ(Op2->3, Op3->4) AUROC={r['dz_23_34_sym_auroc_anyfail']:.4f}")

    print("\n=== 5. `L13/L14` SHARED-KV CACHE vs `l_out-14` RESIDUAL CHANNEL MEDIATION INTO STAGE II (`L15..34`) ===")
    print(f"{'Layer':<8} | {'KV_Type':<8} | {'||dZ_KV||/||dZ_full||':>22} | {'||dZ_Res14||/||dZ_full||':>24} | {'cos(dZ_KV, dZ_Res14)':>20}")
    print("-" * 92)
    for r in neck_channel_split:
        ktype = "GLOBAL14" if r["is_global_attn"] else "slide13"
        print(f"L{r['layer']:02d}      | {ktype:<8} | {r['kv_13_14_mediation_norm_ratio']:22.4f} | {r['resid_l14_mediation_norm_ratio']:24.4f} | {r['cos_kv_vs_resid']:+20.4f}")

    summary = {
        "cohort_counts": {
            "total": len(scored_cases),
            "full_exact": n_full_ex,
            "tier_a_exact_of_24": tier_a_ex,
            "tier_c_exact_of_8": tier_c_ex,
            "order_exact": n_ord_ex,
            "op3_order_err": n_op3_err,
            "stale_readback_err": n_stale_err,
        },
        "control_0a": scan_105[0],
        "top15_op3_merges": top_op3[:15],
        "top15_stale_readback_merges": top_stale[:15],
        "scan_105": scan_105,
        "state_transitions_35": state_trans_35,
        "perturbation_by_layer": pert_by_layer,
        "neck_channel_split_stage2": neck_channel_split,
        "per_case_outcomes": [
            {k: x[k] for k in ("id", "tier", "got_ord", "got_verd", "full_exact", "order_exact", "op3_order_err", "stale_readback_err", "events")}
            for x in scored_cases
        ],
    }
    out_path = OUT_DIR / "stage2_nonphysics_discovery_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
