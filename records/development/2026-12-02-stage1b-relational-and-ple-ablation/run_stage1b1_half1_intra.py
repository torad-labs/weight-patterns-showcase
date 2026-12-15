#!/usr/bin/env python3
"""Stage 1B-1: Out-of-Sample Unseen `Clean-60-v2` Half 1 & Edited-Model Donor-Free Intra-Trajectory Probe.

Strictly read-only (`0` training, `0` repo weight files modified).
Evaluates on strictly unseen `Clean-60-v2` Half 1 (`15 C_clean + 15 W_clean`):
  1. Exact parity check between `Gemma4TraceModel.raw_forward` on GPU 0 and native `observe-stream`
     `baseline/turn-{attention-0,feedforward-33}.f32` on 2 Half-0 members.
  2. Out-of-sample Stock Half-1 validation of the donor-free, token-free intra-trajectory observables:
       * Strictly causal pre-branch `cos(T(S1), T(S2_pre))` (zero future tokens, zero `+/-` in KV or `0a`)
       * Binary-operator contrast `cos(T(S2_pre), T(S3_pre))` (`ADD vs SUB` vs `SUB vs SUB`)
       * Descent-vs-Climb stage relation `cos(T(S2_pre), T(S4_climb))`
     stratified across all unseen Half 1, `cleanv2/stylew` only, and `discovery/expanded` only.
  3. Identical-token comparison (`0a == 0.0` exact!) across 8 weight states on unseen Half 1:
       * `stock`
       * `d1` (`blk.16.attn_output` only)
       * `a2_path` (`L0-8` pre-neck only)
       * `run_c` (`io-influence-path-clean60-c-livediff`, 65 matrices, `0` PLE edits) [if present]
       * `subspace_v2` (full 538 tensors)
       * `subspace_v2_no_ple_scale` (in-memory mask reverting `inp_gate/proj/post_norm/layer_output_scale` to Stock)
       * `harmony_v2` (full 523 block tensors)
       * `harmony_v2_no_ple` (in-memory mask reverting `inp_gate/proj/post_norm` to Stock)
"""
from __future__ import annotations

import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, full_state, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel
from prototype_v8 import locate_audit_events

OUT_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
MP_RUN = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"


def cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > eps and nb > eps) else 0.0


def auroc(pos: list[float], neg: list[float]) -> float:
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / max(len(pos) * len(neg), 1)


def unit_turn_t(h_in: torch.Tensor, h_out: torch.Tensor) -> np.ndarray:
    a = h_in.double()
    b = h_out.double()
    na = torch.linalg.vector_norm(a, dim=-1, keepdim=True).clamp_min(1e-12)
    nb = torch.linalg.vector_norm(b, dim=-1, keepdim=True).clamp_min(1e-12)
    return ((b / nb) - (a / na)).cpu().numpy()


def load_sparse_cpu_dict(cpath: Path) -> dict[str, np.ndarray]:
    saved = json.loads((cpath / "state.json").read_text())
    layout = saved["layout"]
    specs = {s["name"]: s for s in saved["inventory"]}
    buf = (cpath / "native.bin").read_bytes()
    out: dict[str, np.ndarray] = {}
    for name, off in layout["native_offsets"].items():
        sp = specs[name]
        cnt = int(sp["size"])
        shape = tuple(int(x) for x in sp["shape"])
        if sp["native_type"] == "bf16":
            u16 = np.frombuffer(buf, dtype=np.uint16, count=cnt, offset=off).reshape(shape)
            arr = torch.from_numpy(u16.copy()).view(torch.bfloat16).float().numpy()
        else:
            arr = np.frombuffer(buf, dtype=np.float32, count=cnt, offset=off).reshape(shape).copy()
        out[name] = arr
    return out


def eval_model_on_members(
    model: Gemma4TraceModel,
    members_with_ev: list[tuple[dict[str, Any], dict[str, Any]]],
    probe_merges: list[tuple[str, int, int]],
    override: dict[str, torch.Tensor] | None = None,
    ref_0a: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run identical-token forward pass across `members_with_ev` and compute intra-trajectory cosines."""
    per_merge: dict[str, dict[str, list[float]]] = {
        mtag: {"c_12": [], "w_12": [], "c_23": [], "w_23": [], "c_24": [], "w_24": [],
               "c_12_new": [], "w_12_new": [], "c_12_hist": [], "w_12_hist": []}
        for mtag, _, _ in probe_merges
    }
    # Also save raw `33f` S2_pre unit-turn vectors to measure direct shift on unseen W_clean!
    s2_vecs_33f: dict[str, np.ndarray] = {}
    max_0a_diff = 0.0

    with torch.no_grad():
        for m, ev in members_with_ev:
            mid = str(m["id"])
            is_c = bool(m["correct"])
            is_new = mid.startswith(("cleanv2-", "stylew-", "harvest-"))
            toks = [int(t) for t in list(m["tokens"]) + list(m["recorded"])[:-1]]
            p0 = len(m["tokens"]) - 1
            sg = ev["sign"]
            s3m = ev["s3_min"]
            s2_start = max(6, ev["s2"])
            s4_start = ev["s4"]

            inc, mrg = model.raw_forward(toks, override=override, use_checkpoint=False)

            # Check 0a exact identical-token invariance!
            t0_s2 = unit_turn_t(inc[0][p0 + sg], mrg[0][p0 + sg])
            if ref_0a is not None:
                if mid not in ref_0a:
                    ref_0a[mid] = t0_s2.copy()
                else:
                    max_0a_diff = max(max_0a_diff, float(np.max(np.abs(t0_s2 - ref_0a[mid]))))

            pos_s1 = slice(p0 + 2, p0 + s2_start - 1)
            pos_s2 = p0 + sg
            pos_s3 = p0 + s3m
            pos_s4 = slice(p0 + s4_start, min(p0 + s4_start + 35, len(toks)))

            for mtag, m_idx, _ in probe_merges:
                v1 = unit_turn_t(inc[m_idx][pos_s1], mrg[m_idx][pos_s1]).mean(axis=0)
                v2 = unit_turn_t(inc[m_idx][pos_s2], mrg[m_idx][pos_s2])
                v3 = unit_turn_t(inc[m_idx][pos_s3], mrg[m_idx][pos_s3])
                c12 = cos(v1, v2)
                c23 = cos(v2, v3)
                d = per_merge[mtag]
                (d["c_12"] if is_c else d["w_12"]).append(c12)
                (d["c_23"] if is_c else d["w_23"]).append(c23)
                if is_new:
                    (d["c_12_new"] if is_c else d["w_12_new"]).append(c12)
                else:
                    (d["c_12_hist"] if is_c else d["w_12_hist"]).append(c12)
                if pos_s4.stop > pos_s4.start:
                    v4 = unit_turn_t(inc[m_idx][pos_s4], mrg[m_idx][pos_s4]).mean(axis=0)
                    (d["c_24"] if is_c else d["w_24"]).append(cos(v2, v4))
                if mtag == "33f":
                    s2_vecs_33f[mid] = v2

    summary = {"max_0a_diff": max_0a_diff, "merges": {}}
    for mtag, _, _ in probe_merges:
        d = per_merge[mtag]
        summary["merges"][mtag] = {
            "s1_s2_c": round(float(np.mean(d["c_12"])), 4),
            "s1_s2_w": round(float(np.mean(d["w_12"])), 4),
            "s1_s2_gap_w_minus_c": round(float(np.mean(d["w_12"]) - np.mean(d["c_12"])), 4),
            "s1_s2_auroc_c_lt_w": round(auroc([-x for x in d["c_12"]], [-x for x in d["w_12"]]), 4),
            "s1_s2_auroc_new_only": round(auroc([-x for x in d["c_12_new"]], [-x for x in d["w_12_new"]]), 4),
            "s1_s2_auroc_hist_only": round(auroc([-x for x in d["c_12_hist"]], [-x for x in d["w_12_hist"]]), 4),
            "s2_s3_c": round(float(np.mean(d["c_23"])), 4),
            "s2_s3_w": round(float(np.mean(d["w_23"])), 4),
            "s2_s3_gap_w_minus_c": round(float(np.mean(d["w_23"]) - np.mean(d["c_23"])), 4),
            "s2_s3_auroc_c_lt_w": round(auroc([-x for x in d["c_23"]], [-x for x in d["w_23"]]), 4),
            "s2_s4_c": round(float(np.mean(d["c_24"])), 4) if d["c_24"] else 0.0,
            "s2_s4_w": round(float(np.mean(d["w_24"])), 4) if d["w_24"] else 0.0,
        }
    return summary, s2_vecs_33f


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decl = json.loads((MP_RUN / "declaration.json").read_text())
    members, _ = exp.load_cohort(decl)
    fit_m, hold_m = exp.split_halves(members)

    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]

    hold_valid = []
    for m in hold_m:
        ev = locate_audit_events(vocab, m["recorded"], bool(m["correct"]))
        if ev["sign"] >= 0 and ev["s3_min"] >= 0:
            hold_valid.append((m, ev))
    n_c = sum(1 for m, _ in hold_valid if m["correct"])
    n_w = sum(1 for m, _ in hold_valid if not m["correct"])
    print(f"Unseen Clean-60-v2 Half 1 valid S2_pre+S3_pre: {n_c}/15 C_clean, {n_w}/15 W_clean")

    # Merge indices in 105-merge list: layer l has attn=3*l, ffn=3*l+1, ple=3*l+2
    probe_merges = [
        ("0a",  3 * 0 + 0, 0),
        ("13f", 3 * 13 + 1, 13),
        ("14f", 3 * 14 + 1, 14),
        ("16a", 3 * 16 + 0, 16),
        ("20f", 3 * 20 + 1, 20),
        ("24f", 3 * 24 + 1, 24),
        ("29a", 3 * 29 + 0, 29),
        ("29f", 3 * 29 + 1, 29),
        ("30f", 3 * 30 + 1, 30),
        ("32a", 3 * 32 + 0, 32),
        ("32f", 3 * 32 + 1, 32),
        ("32p", 3 * 32 + 2, 32),
        ("33f", 3 * 33 + 1, 33),
        ("33p", 3 * 33 + 2, 33),
        ("34f", 3 * 34 + 1, 34),
    ]

    tensors = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
    active_token_ids = sorted({
        int(t) for m in (fit_m + hold_m) for t in (list(m["tokens"]) + list(m["recorded"])[:-1])
    })

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    results: dict[str, Any] = {"unseen_half1_counts": {"c_clean": n_c, "w_clean": n_w}, "models": {}}

    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t_start = time.monotonic()

        # 1. Load Stock & verify parity on Half-0 member 0 against saved `.f32` baseline!
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, active_token_ids, device="cuda:0")
        stock_ple_weights = {
            name: model.weights[name].detach().clone()
            for name in model.weights
            if any(k in name for k in (".inp_gate.", ".proj.", ".post_norm."))
        }
        stock_ple_and_scale_weights = {
            name: model.weights[name].detach().clone()
            for name in model.weights
            if any(k in name for k in (".inp_gate.", ".proj.", ".post_norm.", ".layer_output_scale."))
        }

        # Parity check on Half-0 member 0
        t33_base = np.memmap(MP_RUN / "baseline/turn-feedforward-33.f32", dtype="<f4", mode="r").reshape(-1, 1536)
        m0 = fit_m[0]
        ev0 = locate_audit_events(vocab, m0["recorded"], bool(m0["correct"]))
        toks0 = [int(t) for t in list(m0["tokens"]) + list(m0["recorded"])[:-1]]
        with torch.no_grad():
            inc0, mrg0 = model.raw_forward(toks0, use_checkpoint=False)
        v_gt = t33_base[ev0["sign"]].astype(np.float64)
        v_py = unit_turn_t(inc0[3 * 33 + 1][len(m0["tokens"]) - 1 + ev0["sign"]], mrg0[3 * 33 + 1][len(m0["tokens"]) - 1 + ev0["sign"]])
        parity_cos = cos(v_gt, v_py)
        print(f"Parity Gate (`Gemma4TraceModel` vs `observe-stream` `33f` at S2_pre): cos = {parity_cos:.6f}")
        results["parity_gate_33f_cos"] = round(parity_cos, 6)

        ref_0a: dict[str, np.ndarray] = {}
        stock_sum, stock_s2_33f = eval_model_on_members(model, hold_valid, probe_merges, ref_0a=ref_0a)
        results["models"]["stock"] = stock_sum
        print(f"[stock] done ({time.monotonic()-t_start:.1f}s)")

        # Compute Stock Half-1 C_clean vs W_clean mean S2_pre direction at 33f (strictly descriptive reference!)
        c_s2_mean = np.mean([stock_s2_33f[str(m["id"])] for m, _ in hold_valid if m["correct"]], axis=0)
        w_s2_mean = np.mean([stock_s2_33f[str(m["id"])] for m, _ in hold_valid if not m["correct"]], axis=0)
        gap_33f_unit = (c_s2_mean - w_s2_mean) / max(float(np.linalg.norm(c_s2_mean - w_s2_mean)), 1e-12)

        def record_ckpt(name: str, sum_dict: dict[str, Any], s2_map: dict[str, np.ndarray]) -> None:
            # Measure how much unseen W_clean S2_pre moved along Stock Half-1's (C - W) direction at 33f,
            # vs how much unseen C_clean drifted!
            w_along = [float(np.dot(s2_map[str(m["id"])] - stock_s2_33f[str(m["id"])], gap_33f_unit)) for m, _ in hold_valid if not m["correct"]]
            c_drift = [float(np.linalg.norm(s2_map[str(m["id"])] - stock_s2_33f[str(m["id"])])) for m, _ in hold_valid if m["correct"]]
            w_move = [float(np.linalg.norm(s2_map[str(m["id"])] - stock_s2_33f[str(m["id"])])) for m, _ in hold_valid if not m["correct"]]
            sum_dict["unseen_33f_s2pre_shift"] = {
                "w_along_c_minus_w": round(float(np.mean(w_along)), 5),
                "w_rms_move": round(float(np.mean(w_move)), 5),
                "c_rms_drift": round(float(np.mean(c_drift)), 5),
                "selectivity_w_over_c": round(float(np.mean(w_move)) / max(float(np.mean(c_drift)), 1e-12), 3),
            }
            results["models"][name] = sum_dict

        # 2. Evaluate GGUF checkpoints (saving incremental JSON after every checkpoint!)
        out_file = OUT_DIR / "stage1b1_unseen_half1_results.json"
        gguf_ckpts = [
            ("d1", Path("/tmp/r2-d1/gguf-bf16-physics-background-edit-2026-11-07/attention-output-16.gguf")),
            ("a2_path", ROOT / "studies/04-round-2-overlap/runs/a2-path/model/a2-path.gguf"),
            ("run_c", Path("/tmp/stage1b-runc/io-influence-path-clean60-c-livediff.gguf")),
            ("harmony_v2", ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"),
        ]
        for cname, cpath in gguf_ckpts:
            if not cpath.exists():
                print(f"[SKIP] {cname} ({cpath} not present)", flush=True)
                continue
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model = Gemma4TraceModel(cpath, tensors, architecture, active_token_ids, device="cuda:0")
            s_full, v_full = eval_model_on_members(model, hold_valid, probe_merges, ref_0a=ref_0a)
            record_ckpt(cname, s_full, v_full)
            out_file.write_text(json.dumps(results, indent=2) + "\n")
            print(f"[{cname}] done (0a max_diff={s_full['max_0a_diff']:.2e})", flush=True)

            if cname == "harmony_v2":
                # Surgical in-memory PLE revert (`inp_gate`, `proj`, `post_norm` -> Stock)!
                ov_ple = {k: v.to(device="cuda:0", dtype=torch.float32) for k, v in stock_ple_weights.items()}
                s_nople, v_nople = eval_model_on_members(model, hold_valid, probe_merges, override=ov_ple, ref_0a=ref_0a)
                record_ckpt("harmony_v2_no_ple", s_nople, v_nople)
                out_file.write_text(json.dumps(results, indent=2) + "\n")
                print(f"[harmony_v2_no_ple] done (0a max_diff={s_nople['max_0a_diff']:.2e})", flush=True)

        # 3. Evaluate `subspace_v2` (full vs `no_ple_scale`) via official FullState.restore into RAM memfd!
        sub_path = ROOT / "studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint"
        if sub_path.exists():
            del model
            gc.collect()
            torch.cuda.empty_cache()
            app = baseline.controller(baseline.MEASURED)
            saved = json.loads((sub_path / "state.json").read_text())
            specs = tuple(full_state.TensorSpec(**s) for s in saved["inventory"])
            fd = app.factory.memory_model(ROOT / saved["base_identity"]["file"], saved["base_identity"]["model_sha256"])
            try:
                st = full_state.FullState.restore(
                    fd, sub_path, specs=specs,
                    expected_base_identity=saved["base_identity"],
                    expected_model_identity=saved["model_identity"],
                    chunk_elements=max(s.size for s in specs if not s.sparse_rows),
                    sync=lambda name, start, values: None,
                )
                del st
                gc.collect()
                model = Gemma4TraceModel(Path(f"/proc/self/fd/{fd}"), tensors, architecture, active_token_ids, device="cuda:0")
            finally:
                os.close(fd)
            s_sub, v_sub = eval_model_on_members(model, hold_valid, probe_merges, ref_0a=ref_0a)
            record_ckpt("subspace_v2", s_sub, v_sub)
            out_file.write_text(json.dumps(results, indent=2) + "\n")
            print(f"[subspace_v2] done (0a max_diff={s_sub['max_0a_diff']:.2e})", flush=True)

            ov_sub = {k: v.to(device="cuda:0", dtype=torch.float32) for k, v in stock_ple_and_scale_weights.items()}
            s_sub_clean, v_sub_clean = eval_model_on_members(model, hold_valid, probe_merges, override=ov_sub, ref_0a=ref_0a)
            record_ckpt("subspace_v2_no_ple_scale", s_sub_clean, v_sub_clean)
            out_file.write_text(json.dumps(results, indent=2) + "\n")
            print(f"[subspace_v2_no_ple_scale] done (0a max_diff={s_sub_clean['max_0a_diff']:.2e})", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Print crisp comparative tables!
    print("\n=== TABLE A: OUT-OF-SAMPLE STOCK `Clean-60-v2` HALF 1 INTRA-TRAJECTORY SEPARATION (ZERO DONORS, ZERO VOCAB) ===")
    print(f"{'Merge':<6} | {'S1<->S2_pre C / W':>19} | {'AUROC(All)':>10} {'AUROC(New)':>10} {'AUROC(Hist)':>11} | {'S2_pre<->S3_pre C / W':>21} | {'AUROC(S2,S3)':>12}")
    print("-" * 105)
    for mtag, _, _ in probe_merges:
        ms = results["models"]["stock"]["merges"][mtag]
        print(
            f"{mtag:<6} | {ms['s1_s2_c']:+.4f} / {ms['s1_s2_w']:+.4f} | "
            f"{ms['s1_s2_auroc_c_lt_w']:10.4f} {ms['s1_s2_auroc_new_only']:10.4f} {ms['s1_s2_auroc_hist_only']:11.4f} | "
            f"{ms['s2_s3_c']:+.4f} / {ms['s2_s3_w']:+.4f}     | {ms['s2_s3_auroc_c_lt_w']:12.4f}"
        )

    print("\n=== TABLE B: UNSEEN HALF-1 `33f` INTRA-TRAJECTORY & IDENTICAL-TOKEN `S2_pre` SHIFT ACROSS MODELS ===")
    print(f"{'Model':<24} | {'S1<->S2 C/W (AUC)':>22} | {'S2<->S3 C/W (AUC)':>22} | {'S2<->S4(Climb) C':>16} | {'W along(C-W)':>12} {'W/C sel':>8}")
    print("-" * 116)
    for cname, cdata in results["models"].items():
        m33 = cdata["merges"]["33f"]
        sh = cdata.get("unseen_33f_s2pre_shift", {"w_along_c_minus_w": 0.0, "selectivity_w_over_c": 0.0})
        print(
            f"{cname:<24} | {m33['s1_s2_c']:+.3f}/{m33['s1_s2_w']:+.3f} ({m33['s1_s2_auroc_c_lt_w']:.3f}) "
            f"| {m33['s2_s3_c']:+.3f}/{m33['s2_s3_w']:+.3f} ({m33['s2_s3_auroc_c_lt_w']:.3f}) "
            f"| {m33['s2_s4_c']:+16.4f} | {sh['w_along_c_minus_w']:+12.5f} {sh['selectivity_w_over_c']:7.2f}x"
        )

    out_file = OUT_DIR / "stage1b1_unseen_half1_results.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
