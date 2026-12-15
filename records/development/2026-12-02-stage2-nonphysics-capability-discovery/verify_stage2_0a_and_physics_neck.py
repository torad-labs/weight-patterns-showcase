#!/usr/bin/env python3
"""Stage 2 Rigor & Cross-Domain Comparison Check (~50s on GPU 0, strictly read-only):
  1. Re-verify `symbolic_rank_order` 105-merge `Op3Err` & `StaleErr` separation restricted to
     EXACT-SAME-TOKEN (`cos_0a > 0.9999` => `0a AUROC == 0.5000`!) AND `0a`-orthogonalized turns (`T_m - proj_{T_0a}(T_m)`).
  2. Run the exact same `forward_with_neck_split` (`KV_{13,14}` vs `l_out-14`) on the 8 Faraday P2 Tier-A Physics
     problems (`base` vs `plus_d`) so Physics and Non-Physics (`symbolic_rank_order`) can be compared 1:1
     across the `L13/L14` Shared-KV Neck!
"""
from __future__ import annotations

import fcntl
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel
from run_stage2_nonphysics_discovery import (
    LIB_DIR,
    OUT_DIR,
    RECORDER,
    TOK_PATH,
    auroc,
    build_stage2_cohort,
    cos,
    forward_with_neck_split,
    locate_stage2_events,
    unit_turn_t,
)

P2_PROTO = ROOT / "records/development/2026-12-02-faraday-p2-probe/protocol.json"


def orth_0a(t_m: np.ndarray, t_0: np.ndarray) -> np.ndarray:
    """Project out `t_0` (`0a` embedding turn) from `t_m` at the same position."""
    n0_sq = float(np.dot(t_0, t_0))
    if n0_sq <= 1e-18:
        return t_m
    return t_m - (float(np.dot(t_m, t_0)) / n0_sq) * t_0


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    cohort = build_stage2_cohort(tok)
    p2_panel = [e for e in json.loads(P2_PROTO.read_text())["panel"] if e["config"]["tier"] == "A"]

    work_dir = Path("/tmp/stage2-verify")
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
        subprocess.run([str(RECORDER), str(ORIGINAL_MODEL), str(out_raw), str(cf), str(LIB_DIR), "plain"],
                       env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)

        cases = []
        active_toks: set[int] = set()
        for c in cohort:
            r = json.loads((out_raw / f"{c['id']}/result.json").read_text())
            txt = r["content"]
            gen_toks = [int(t) for t in r.get("tokens", [])]
            body_ids = tok.encode(c["prompt"], add_special_tokens=False).ids
            p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
            om = re.findall(r"Final Order\*?\*?\s*[:=]\s*([^\n]+)", txt, flags=re.IGNORECASE)
            got_ord = [w.strip(" *.,") for w in om[-1].split(",")] if om else None
            vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", txt, flags=re.IGNORECASE)
            got_verd = vm[-1].upper() if vm else None
            tr = c["truth"]
            order_exact = (got_ord == tr["st3"] and bool(r["ended"]))
            full_exact = (order_exact and got_verd == tr["verdict"])
            stale_err = (order_exact and got_verd is not None and got_verd != tr["verdict"])
            op3_err = (bool(r["ended"]) and got_ord is not None and got_ord != tr["st3"])
            ev = locate_stage2_events(vocab, gen_toks, c["names"], c["ask_p"])
            full_seq = p_toks + gen_toks[:-1]
            active_toks.update(full_seq)
            if bool(r["ended"]) and min(ev.values()) >= 0 and (len(p_toks) - 1 + max(ev.values())) < len(full_seq):
                cases.append({**c, "p_len": len(p_toks), "full_seq": full_seq, "events": ev,
                              "full_exact": full_exact, "order_exact": order_exact, "op3_err": op3_err, "stale_err": stale_err})
        shutil.rmtree(work_dir, ignore_errors=True)

        # Add Physics Tier-A tokens to `active_toks`
        phys_pairs = []
        for e in p2_panel:
            b_ids = [2, 105, 2364, 107] + list(tok.encode(e["arms"]["base"]["prompt"], add_special_tokens=False).ids) + [106, 107, 105, 4368, 107]
            d_ids = [2, 105, 2364, 107] + list(tok.encode(e["arms"]["plus_d"]["prompt"], add_special_tokens=False).ids) + [106, 107, 105, 4368, 107]
            active_toks.update(b_ids); active_toks.update(d_ids)
            phys_pairs.append((b_ids, d_ids))

        tensors = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
        architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, sorted(active_toks), device="cuda:0")

        turns = np.zeros((len(cases), 105, 4, 1536), dtype=np.float64)
        tok_at_pos = []
        with torch.no_grad():
            for ci, x in enumerate(cases):
                inc, mrg = model.raw_forward(x["full_seq"], use_checkpoint=False)
                p0 = x["p_len"] - 1
                pos_4 = [p0 + x["events"][k] for k in ("op1", "op2", "op3", "op4")]
                tok_at_pos.append([x["full_seq"][p] for p in pos_4])
                for m_idx in range(105):
                    turns[ci, m_idx] = unit_turn_t(inc[m_idx][pos_4], mrg[m_idx][pos_4])

            # Physics `L13/L14` Neck Channel Split on 8 Tier-A pairs (`base` vs `plus_d`)!
            phys_kv = np.zeros((len(phys_pairs), 20), dtype=np.float64)
            phys_res = np.zeros((len(phys_pairs), 20), dtype=np.float64)
            phys_cos = np.zeros((len(phys_pairs), 20), dtype=np.float64)
            for pi, (b_ids, d_ids) in enumerate(phys_pairs):
                sp = forward_with_neck_split(model, b_ids, d_ids)
                for sl in range(20):
                    df = sp["pert"][sl] - sp["base"][sl]
                    dk = sp["kv_only"][sl] - sp["base"][sl]
                    dr = sp["resid_only"][sl] - sp["base"][sl]
                    nf = max(float(np.linalg.norm(df)), 1e-12)
                    phys_kv[pi, sl] = float(np.linalg.norm(dk)) / nf
                    phys_res[pi, sl] = float(np.linalg.norm(dr)) / nf
                    phys_cos[pi, sl] = cos(dk, dr)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 1. Exact-same-token subset (`tok[op2] == tok[op3]`, so `cos_0a(Op2, Op3) == 1.000000` -> `0a AUROC == 0.5000`!)
    same_tok_23 = [i for i in range(len(cases)) if tok_at_pos[i][1] == tok_at_pos[i][2]]
    ok_st = [i for i in same_tok_23 if cases[i]["order_exact"]]
    er_st = [i for i in same_tok_23 if cases[i]["op3_err"]]
    print(f"=== A1. STRICT IDENTICAL-TOKEN SUBSET (`tok[Op2] == tok[Op3]`, n_ok={len(ok_st)}, n_err={len(er_st)}) ===")
    m_kinds = ["a", "f", "p"]
    st_rows = []
    for m_idx in range(105):
        l, ki = divmod(m_idx, 3)
        mtag = f"{l}{m_kinds[ki]}"
        vals = [cos(turns[i, m_idx, 1], turns[i, m_idx, 2]) for i in range(len(cases))]
        raw_a = auroc([vals[i] for i in ok_st], [vals[i] for i in er_st])
        st_rows.append((max(raw_a, 1.0 - raw_a), mtag, m_kinds[ki], float(np.mean([vals[i] for i in ok_st])), float(np.mean([vals[i] for i in er_st]))))
    print(f"  0a control on identical-token subset: sym_AUROC={st_rows[0][0]:.4f} (OK={st_rows[0][3]:+.6f}, Err={st_rows[0][4]:+.6f})")
    for sa, mtag, kd, mo, me in sorted(st_rows, reverse=True)[:12]:
        print(f"  {mtag:<5} (kind={kd}) | sym_AUROC={sa:.4f} | OK={mo:+.4f} vs Op3Err={me:+.4f}")

    # 2. `0a`-Orthogonalized `Live - Stale` (`Stale_Readback_Err`) across ALL cases!
    ok_full = [i for i, x in enumerate(cases) if x["full_exact"]]
    er_stale = [i for i, x in enumerate(cases) if x["stale_err"]]
    print(f"\n=== A2. `0a`-ORTHOGONALIZED LIVE-MINUS-STALE (`cos(T_perp(Op4), T_perp(Op3)) - cos(T_perp(Op4), T_perp(Op2))`, n_ok={len(ok_full)}, n_stale={len(er_stale)}) ===")
    orth_rows = []
    for m_idx in range(1, 105):
        l, ki = divmod(m_idx, 3)
        mtag = f"{l}{m_kinds[ki]}"
        lms = []
        for i in range(len(cases)):
            t2 = orth_0a(turns[i, m_idx, 1], turns[i, 0, 1])
            t3 = orth_0a(turns[i, m_idx, 2], turns[i, 0, 2])
            t4 = orth_0a(turns[i, m_idx, 3], turns[i, 0, 3])
            lms.append(cos(t4, t3) - cos(t4, t2))
        raw_a = auroc([lms[i] for i in ok_full], [lms[i] for i in er_stale])
        orth_rows.append((max(raw_a, 1.0 - raw_a), mtag, m_kinds[ki], float(np.mean([lms[i] for i in ok_full])), float(np.mean([lms[i] for i in er_stale]))))
    for sa, mtag, kd, mo, me in sorted(orth_rows, reverse=True)[:12]:
        print(f"  {mtag:<5} (kind={kd}) | sym_AUROC={sa:.4f} | OK={mo:+.4f} vs StaleErr={me:+.4f}")

    # 3. Physics vs Non-Physics `L13/L14` Neck Channel Split!
    s2_json = json.loads((OUT_DIR / "stage2_nonphysics_discovery_results.json").read_text())
    sro_neck = s2_json["neck_channel_split_stage2"]
    print("\n=== B. CROSS-CAPABILITY `L13/L14` NECK CHANNEL MEDIATION: PHYSICS (`+Δd`) vs NON-PHYSICS (`pert_op2`) ===")
    print(f"{'Layer':<6} | {'Type':<7} | {'Phys KV / Res14':>18} | {'Order KV / Res14':>18}")
    print("-" * 60)
    phys_neck_out = []
    for sl in range(20):
        l = 15 + sl
        pk, pr, pc = float(np.mean(phys_kv[:, sl])), float(np.mean(phys_res[:, sl])), float(np.mean(phys_cos[:, sl]))
        phys_neck_out.append({"layer": l, "kv_ratio": round(pk, 4), "res14_ratio": round(pr, 4), "cos": round(pc, 4)})
        if l in (15, 16, 17, 19, 20, 22, 24, 26, 29, 32, 33, 34):
            sk, sr = sro_neck[sl]["kv_13_14_mediation_norm_ratio"], sro_neck[sl]["resid_l14_mediation_norm_ratio"]
            tp = "GLOB14" if l in (19, 24, 29, 34) else "slid13"
            print(f"L{l:02d}    | {tp:<7} | {pk:7.3f} / {pr:7.3f}  | {sk:7.3f} / {sr:7.3f}")

    (OUT_DIR / "stage2_deconfounded_and_crossdomain.json").write_text(json.dumps({
        "identical_token_subset_op3": {"n_ok": len(ok_st), "n_err": len(er_st), "0a_sym_auroc": round(st_rows[0][0], 4), "top12": [
            {"merge": mtag, "kind": kd, "sym_auroc": round(sa, 4), "ok": round(mo, 4), "err": round(me, 4)}
            for sa, mtag, kd, mo, me in sorted(st_rows, reverse=True)[:12]
        ]},
        "orth_0a_live_minus_stale": [
            {"merge": mtag, "kind": kd, "sym_auroc": round(sa, 4), "ok": round(mo, 4), "err": round(me, 4)}
            for sa, mtag, kd, mo, me in sorted(orth_rows, reverse=True)[:12]
        ],
        "physics_neck_channel_split": phys_neck_out,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
