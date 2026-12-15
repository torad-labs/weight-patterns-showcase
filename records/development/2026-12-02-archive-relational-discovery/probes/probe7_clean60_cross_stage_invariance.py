#!/usr/bin/env python3
"""Stage 1A Probe 7: Self-Referential Intra-Trajectory Relations (`Clean-60-v2`) & `harmony_v2` PLE vs `Run C` Weight Comparison.

Strictly read-only (`OMP_NUM_THREADS=2`). Tests:
  1. On Stock `Clean-60-v2` Half 0 (`15 C_clean + 15 W_clean`, `io-influence-path-clean60-multipass/baseline/`):
     Within EACH SINGLE EXECUTION (zero cross-problem donors, zero vocabulary unembedding vectors!),
     compare pre-sign `S2_pre` (predicting descent operator, strictly before `+`/`-` enters `0a`)
     against pre-sign `S3_pre` (predicting rough-patch friction `-` operator, strictly before `-` enters `0a`)
     and `S4_pre` (Climb `m g H` setup).
     Does the self-referential intra-trajectory relation `cos(T(S2_pre), T(S3_pre))` separate valid `ADD vs SUB`
     (`C_clean`) from collapsed `SUB vs SUB` (`W_clean`) inside a single problem's own coordinate frame?
  2. On `harmony_v2` (`layerwise-harmony-clean60-v2/working/cur-{clean,wrong}-merges/`):
     Read the exact 105-merge trajectories (`attn`, `ffn`, AND `ple`!) via memmap at `S2_pre`, `S3_pre`, and `S4` (Climb)
     to see how `harmony_v2` altered `S2 vs S3` and `S2 vs S4` — especially at the `PLE` merge (`pe_outs - pe_ins`)
     in Layers 25-33 where `harmony_v2` broke `8/8` Stock-exact problems by adding Climb `m g H`!
  3. On `Run C` (`io-influence-path-clean60-c-livediff/edit.json`):
     Extract exact 70-matrix `dW/W`, `dw_stable_rank`, and Stage-I (`L0-14`) vs Stage-II (`L15-34`) energy profile
     to compare clean `attn_output`/`ffn_down`-only repairs against PLE-unfrozen `harmony_v1/v2` and `subspace_v2`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from tokenizers import Tokenizer
from pipeline.weight_edit import io_influence_experiment as exp
from prototype_v8 import locate_audit_events

MP_RUN = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass"
BASE_DIR = MP_RUN / "baseline"
HV2_WORK = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working"
RUNC_EDIT = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-c-livediff/edit.json"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"


def cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > eps and nb > eps) else 0.0


def unit_turn(h_in: np.ndarray, h_out: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    ni = float(np.linalg.norm(h_in))
    no = float(np.linalg.norm(h_out))
    if ni <= eps or no <= eps:
        return np.zeros_like(h_in, dtype=np.float64)
    return (h_out.astype(np.float64) / no) - (h_in.astype(np.float64) / ni)


def auroc(pos: list[float], neg: list[float]) -> float:
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / max(len(pos) * len(neg), 1)


def find_hv2_file(base_dir: Path, mid: str) -> Path | None:
    matches = list(base_dir.glob(f"c*/{mid}.f32"))
    return matches[0] if matches else None


def main() -> None:
    decl = json.loads((MP_RUN / "declaration.json").read_text())
    members, _ = exp.load_cohort(decl)
    fit_m, hold_m = exp.split_halves(members)
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]

    counts = [int(m["steps"]) for m in fit_m]
    steps_total = sum(counts)
    offsets = []
    cur = 0
    for s in counts:
        offsets.append((cur, cur + s))
        cur += s

    evs = [locate_audit_events(vocab, m["recorded"], bool(m["correct"])) for m in fit_m]
    c_idx = [i for i, m in enumerate(fit_m) if m["correct"] and evs[i]["sign"] >= 0 and evs[i]["s3_min"] >= 0]
    w_idx = [i for i, m in enumerate(fit_m) if (not m["correct"]) and evs[i]["sign"] >= 0 and evs[i]["s3_min"] >= 0]
    print(f"Loaded Clean-60-v2 Half 0: steps_total={steps_total}, valid S2_pre+S3_pre: {len(c_idx)}/15 C_clean, {len(w_idx)}/15 W_clean")

    # Verify exact 0a token-purity at `offsets[i][0] + ev['sign']` vs `+1`!
    t0a = np.memmap(BASE_DIR / "turn-attention-0.f32", dtype="<f4", mode="r").reshape(-1, 1536)[:steps_total]
    print("\n=== 0. `0a` CAUSAL TOKEN-PURITY CONTROL AT `ev['sign']` vs `ev['sign']+1` ===")
    for off, label in [(-1, "sign-1"), (0, "sign (PRE-OPERATOR: ZERO +/- IN 0a!)"), (+1, "sign+1 (POST-OPERATOR: +/- IN 0a!)")]:
        c_0a = [cos(t0a[offsets[i][0] + evs[i]["sign"] + off], t0a[offsets[i][0] + evs[i]["s3_min"] + off]) for i in c_idx]
        w_0a = [cos(t0a[offsets[i][0] + evs[i]["sign"] + off], t0a[offsets[i][0] + evs[i]["s3_min"] + off]) for i in w_idx]
        auc0 = auroc([-x for x in c_0a], [-x for x in w_0a])
        print(f"  0a `{label}`: C_clean={np.mean(c_0a):+.4f} vs W_clean={np.mean(w_0a):+.4f} (diff={np.mean(w_0a)-np.mean(c_0a):+.4f}, AUROC={auc0:.4f})")

    # ==================== 1. SELF-REFERENTIAL INTRA-TRAJECTORY RELATION ====================
    print("\n=== 1. SELF-REFERENTIAL INTRA-TRAJECTORY RELATION ON STOCK (`cos(T(S2_pre), T(S3_pre))` INSIDE ONE SINGLE ANSWER) ===")
    print("(Zero cross-problem donors! Zero vocabulary vectors! Strictly pre-operator `offset=0`!)")
    print(f"{'Merge':<8} | {'C_clean(ADD,SUB)':>16} {'W_clean(SUB,SUB)':>16} {'Gap(W-C)':>10} | {'AUROC (C < W)':>14} | {'Window[-2..0] AUROC':>20}")
    print("-" * 96)
    probe_merges = [
        ("attention", 0), ("feedforward", 4), ("feedforward", 8), ("attention", 10),
        ("attention", 13), ("feedforward", 13), ("attention", 14), ("feedforward", 14),
        ("attention", 15), ("attention", 16), ("feedforward", 16), ("feedforward", 17),
        ("attention", 19), ("attention", 20), ("feedforward", 20), ("attention", 21),
        ("attention", 22), ("feedforward", 22), ("feedforward", 24),
        ("attention", 29), ("feedforward", 29), ("feedforward", 30),
        ("attention", 32), ("feedforward", 32), ("feedforward", 33), ("feedforward", 34),
    ]
    stock_intra = {}
    for kind, l in probe_merges:
        tm = np.memmap(BASE_DIR / f"turn-{kind}-{l}.f32", dtype="<f4", mode="r").reshape(-1, 1536)[:steps_total]
        c_pt, w_pt, c_win, w_win = [], [], [], []
        for i in c_idx + w_idx:
            s0 = offsets[i][0]
            sg, s3m = evs[i]["sign"], evs[i]["s3_min"]
            v2 = tm[s0 + sg].astype(np.float64)
            v3 = tm[s0 + s3m].astype(np.float64)
            w2 = tm[s0 + max(0, sg - 2) : s0 + sg + 1].astype(np.float64).mean(axis=0)
            w3 = tm[s0 + max(0, s3m - 2) : s0 + s3m + 1].astype(np.float64).mean(axis=0)
            if fit_m[i]["correct"]:
                c_pt.append(cos(v2, v3))
                c_win.append(cos(w2, w3))
            else:
                w_pt.append(cos(v2, v3))
                w_win.append(cos(w2, w3))
        # Strictly causal PRE-BRANCH intra-trajectory check: `S1_mid` (Step 1 KE_i window [5..ev['s2']-2], strictly BEFORE Step 2!) vs `S2_pre`!
        c_s12, w_s12 = [], []
        for i in c_idx + w_idx:
            s0 = offsets[i][0]
            sg, s2_start = evs[i]["sign"], max(6, evs[i]["s2"])
            v1 = tm[s0 + 2 : s0 + s2_start - 1].astype(np.float64).mean(axis=0)
            v2 = tm[s0 + sg].astype(np.float64)
            (c_s12 if fit_m[i]["correct"] else w_s12).append(cos(v1, v2))
        auc_pt = auroc([-x for x in c_pt], [-x for x in w_pt])
        auc_win = auroc([-x for x in c_win], [-x for x in w_win])
        auc_s12 = auroc(c_s12, w_s12)
        auc_s12_sym = max(auc_s12, 1.0 - auc_s12)
        mtag = f"{l}{'a' if kind=='attention' else 'f'}"
        stock_intra[mtag] = dict(
            c_mean=round(float(np.mean(c_pt)), 4),
            w_mean=round(float(np.mean(w_pt)), 4),
            gap_w_minus_c=round(float(np.mean(w_pt) - np.mean(c_pt)), 4),
            auroc_pt=round(auc_pt, 4),
            auroc_win3=round(auc_win, 4),
            s1_s2_c=round(float(np.mean(c_s12)), 4),
            s1_s2_w=round(float(np.mean(w_s12)), 4),
            auroc_s1_s2=round(auc_s12, 4),
        )
        print(f"{mtag:<8} | {np.mean(c_pt):+16.4f} {np.mean(w_pt):+16.4f} {np.mean(w_pt)-np.mean(c_pt):+10.4f} | {auc_pt:14.4f} | S1<->S2_pre C={np.mean(c_s12):+.3f}/W={np.mean(w_s12):+.3f} (AUC={auc_s12:.3f})")

    # ==================== 2. HARMONY_V2 105-MERGE (`ATTN` vs `FFN` vs `PLE`) AUTOPSY ====================
    print("\n=== 2. `harmony_v2` 105-MERGE (`attn`, `ffn`, AND `ple`!) INTRA-TRAJECTORY & PLE INJECTION AUTOPSY ===")
    # In `cur-{clean,wrong}-merges/c*/{id}.f32`, shape is `(140, seq_len, 1536)` where `seq_len = len(tokens) + len(recorded) - 1`.
    # Step `s` of `recorded` (predicting `recorded[s]`) sits at `pos = len(m['tokens']) - 1 + s`!
    # Verify `0a` exact match (`max_abs_diff == 0.0`) between Stock `baseline/turn-attention-0.f32` and `harmony_v2` `cur-clean-merges`!
    max_0a_diff = 0.0
    hv2_layers = [0, 14, 16, 20, 25, 29, 31, 32, 33]
    hv2_stats = {l: {"c_attn_23": [], "w_attn_23": [], "c_ffn_23": [], "w_ffn_23": [], "c_ple_23": [], "w_ple_23": [],
                     "c_ple_ratio": [], "w_ple_ratio": [], "c_ffn_24": [], "c_ple_24": []} for l in hv2_layers}

    for i in c_idx + w_idx:
        m = fit_m[i]
        mid = str(m["id"])
        is_c = bool(m["correct"])
        fpath = find_hv2_file(HV2_WORK / ("cur-clean-merges" if is_c else "cur-wrong-merges"), mid)
        if fpath is None:
            continue
        seq_len = len(m["tokens"]) + len(m["recorded"]) - 1
        arr = np.memmap(fpath, dtype="<f4", mode="r", shape=(140, seq_len, 1536))
        p0 = len(m["tokens"]) - 1
        sg, s3m, s4 = evs[i]["sign"], evs[i]["s3_min"], evs[i]["s4"]
        pos_s2 = p0 + sg
        pos_s3 = p0 + s3m
        pos_s4_slice = slice(p0 + s4, min(p0 + s4 + 35, seq_len))

        # Check 0a control against Stock baseline!
        t0_hv2 = unit_turn(arr[0, pos_s2], arr[35, pos_s2])
        t0_stk = t0a[offsets[i][0] + sg].astype(np.float64)
        max_0a_diff = max(max_0a_diff, float(np.max(np.abs(t0_hv2 - t0_stk))))

        for l in hv2_layers:
            idx_in_a = 0 if l == 0 else (1 + l - 1)
            idx_out_a = 35 + l
            idx_out_f = 70 + l
            idx_out_p = 105 + l

            ta_2 = unit_turn(arr[idx_in_a, pos_s2], arr[idx_out_a, pos_s2])
            ta_3 = unit_turn(arr[idx_in_a, pos_s3], arr[idx_out_a, pos_s3])
            tf_2 = unit_turn(arr[idx_out_a, pos_s2], arr[idx_out_f, pos_s2])
            tf_3 = unit_turn(arr[idx_out_a, pos_s3], arr[idx_out_f, pos_s3])
            tp_2 = unit_turn(arr[idx_out_f, pos_s2], arr[idx_out_p, pos_s2])
            tp_3 = unit_turn(arr[idx_out_f, pos_s3], arr[idx_out_p, pos_s3])

            ple_norm_2 = float(np.linalg.norm(tp_2))
            ffn_norm_2 = float(np.linalg.norm(tf_2))

            if is_c:
                hv2_stats[l]["c_attn_23"].append(cos(ta_2, ta_3))
                hv2_stats[l]["c_ffn_23"].append(cos(tf_2, tf_3))
                hv2_stats[l]["c_ple_23"].append(cos(tp_2, tp_3))
                hv2_stats[l]["c_ple_ratio"].append(ple_norm_2 / max(ffn_norm_2, 1e-12))
                if pos_s4_slice.stop > pos_s4_slice.start:
                    tf_4 = np.mean([unit_turn(arr[idx_out_a, p], arr[idx_out_f, p]) for p in range(pos_s4_slice.start, pos_s4_slice.stop)], axis=0)
                    tp_4 = np.mean([unit_turn(arr[idx_out_f, p], arr[idx_out_p, p]) for p in range(pos_s4_slice.start, pos_s4_slice.stop)], axis=0)
                    hv2_stats[l]["c_ffn_24"].append(cos(tf_2, tf_4))
                    hv2_stats[l]["c_ple_24"].append(cos(tp_2, tp_4))
            else:
                hv2_stats[l]["w_attn_23"].append(cos(ta_2, ta_3))
                hv2_stats[l]["w_ffn_23"].append(cos(tf_2, tf_3))
                hv2_stats[l]["w_ple_23"].append(cos(tp_2, tp_3))
                hv2_stats[l]["w_ple_ratio"].append(ple_norm_2 / max(ffn_norm_2, 1e-12))

    print(f"  Verified Control C1: max |0a_harmony_v2 - 0a_stock_baseline| at S2_pre = {max_0a_diff:.3e}")
    print(f"{'Layer':<6} | {'hv2 Attn C/W (AUC)':>24} | {'hv2 FFN C/W (AUC)':>24} | {'hv2 PLE C/W (AUC)':>24} | {'||T_ple||/||T_ffn|| (C)':>23}")
    print("-" * 112)
    for l in hv2_layers:
        st = hv2_stats[l]
        auc_a = auroc([-x for x in st["c_attn_23"]], [-x for x in st["w_attn_23"]])
        auc_f = auroc([-x for x in st["c_ffn_23"]], [-x for x in st["w_ffn_23"]])
        auc_p = auroc([-x for x in st["c_ple_23"]], [-x for x in st["w_ple_23"]])
        print(
            f"L{l:<5d} | {np.mean(st['c_attn_23']):+.3f}/{np.mean(st['w_attn_23']):+.3f} ({auc_a:.3f}) "
            f"| {np.mean(st['c_ffn_23']):+.3f}/{np.mean(st['w_ffn_23']):+.3f} ({auc_f:.3f}) "
            f"| {np.mean(st['c_ple_23']):+.3f}/{np.mean(st['w_ple_23']):+.3f} ({auc_p:.3f}) "
            f"| {np.mean(st['c_ple_ratio']):23.3f}x"
        )

    # ==================== 3. RUN C (`io-influence-path-clean60-c-livediff`) WEIGHT PROFILE ====================
    print("\n=== 3. `Run C` (`io-influence-path-clean60-c-livediff`) WEIGHT EDIT PROFILE ACROSS STAGE I (`L0-14`) vs STAGE II (`L15-34`) ===")
    rc = json.loads(RUNC_EDIT.read_text())
    mats = rc.get("matrices", rc.get("positions", []))
    if mats:
        print(f"  Run C matrix records count = {len(mats)}, keys = {list(mats[0].keys())[:12]}")
        s1_dw, s2_dw, neck_dw = [], [], []
        top_rc = []
        for mr in mats:
            l = int(mr.get("layer", -1))
            kind = str(mr.get("kind", mr.get("matrix", "")))
            rel = float(mr.get("dw_over_w_pct", 0.0))
            sr = float(mr.get("dw_stable_rank", 0.0))
            hcos = float(mr.get("halves_agree_cos", 0.0))
            mtag = mr.get("matrix", f"{l}{kind[:1]}")
            top_rc.append((rel, mtag, l, sr, hcos))
            if l <= 12:
                s1_dw.append(rel)
            elif l in (13, 14):
                neck_dw.append(rel)
            else:
                s2_dw.append(rel)
        top_rc.sort(reverse=True)
        print(f"  Mean dW/W: Stage I (L0-12)={np.mean(s1_dw):.3f}%, Neck (L13-14)={np.mean(neck_dw):.3f}%, Stage II (L15-34)={np.mean(s2_dw):.3f}%")
        print("  Top 15 Run C matrices by dW/W:")
        for rel, mtag, l, sr, hcos in top_rc[:15]:
            print(f"    {mtag:<6} | dW/W={rel:6.3f}% | stable_rank={sr:5.2f} | fold_cos={hcos:+.3f}")

    out_summary = Path("/workspace/.gemini/antigravity-cli/brain/session-checkpoint/scratch/probe7_summary.json")
    out_summary.write_text(json.dumps({"stock_intra": stock_intra, "max_0a_diff": max_0a_diff}, indent=2))
    print(f"\nSaved summary to {out_summary}")


if __name__ == "__main__":
    main()
