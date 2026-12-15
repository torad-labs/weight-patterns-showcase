#!/usr/bin/env python3
"""Stage 5B: Zero-Target-Fit Cross-Domain `U x V` Chimera Recombinations & Selectivity Swaps in RAM `memfd`.

Tests whether the operational output component (`U`) and the invocation selectivity component (`V`) of a
weight modification `Delta W_k = alpha * ||W_{0,k}||_F * u_k v_k^T` can be separated and recombined across
completely distinct source domains (`Symbolic Queue Ordering` vs `Physics Harmony v1` vs `Physics iter3`)
with ZERO fitting on any target domain and ZERO persistent disk `.gguf` writes (`memfd` only).

All 8 surgical arms operate on the domain-general `Zone II + Zone III` core (`{13a, 13f, 19a, 20a, 21a}`,
5 matrices) at strictly matched Frobenius norm `alpha = 0.02 * ||W_{0,k}||_F`:
  0. `symU_x_symV`       : Rank-1 `U_sym x V_sym_whitened` (Symbolic Clean-Fisher control; 99.5% of Zone 2+3).
  1. `symU_x_rawV`       : Exact same `U_sym`, replacing Clean-Fisher `V_sym` with unwhitened `V_sym_raw`
                           (`x_bar_sym_h0 / ||x_bar_sym_h0||`, collapsing fork selectivity 14-24x -> 1.3-2.0x).
  2. `hv1U_x_hv1V`       : Physics `harmony_v1`'s own `Zone II+III` rank-1 `U_hv1 x V_hv1` isolated in pristine
                           Stock (stripping away all 518 other edited tensors & PLE gates, keeping its own `V_hv1`).
  3. `hv1U_x_symV`       : **CROSS-DOMAIN CHIMERA 1** — Physics "failed" `harmony_v1` output `U_hv1` (oriented
                           100% on Physics Half-0) invoked by Symbolic Ordering's selective gate `V_sym`!
  4. `symU_x_hv1V`       : **REVERSE CHIMERA 1** — Symbolic output `U_sym` invoked by `harmony_v1`'s unselective
                           Physics input key `V_hv1` (`protection_rows = 0`).
  5. `symU_x_iter3V`     : **ALIEN-REPRESENTATION INVOCATION CHIMERA 2** — Non-numeric Symbolic output `U_sym`
                           invoked by Physics `iter3`'s selective input key `V_iter3`!
  6. `iter3U_x_symV`     : **CROSS-DOMAIN CHIMERA 2** — Physics `iter3` output `U_iter3` (whole-response mean,
                           opposite 20a phase to localized `harmony_v1`) invoked by Symbolic `V_sym`.
  7. `randGpostU_x_symV` : **OUTPUT-DIRECTION NULL CONTROL** — Random `g_post`-profile-matched output `U_rand`
                           (orthogonalized to `U_sym`) invoked by the exact `14x-24x` selective gate `V_sym`!

Evaluated in a single unified 60-prompt `observe-stream` batch per arm:
  - Unseen Symbolic Queue Ordering Half 1 (`n = 24`, `max_tokens = 1536`),
  - Unseen Faraday P2 Physics (`n = 16 = 8A + 4B + 4C`, `max_tokens = 1792`),
  - Molecular Biology `antiparallel_dna_indel_frame` (`n = 10`, `max_tokens = 1408`) +
    Non-Ceiling Negative Control `nonframe_3digit_alternating_arith` (`n = 10`, `max_tokens = 1408`).
"""
from __future__ import annotations

import fcntl
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import final_experiment as baseline, harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, gelu_exact, rms_norm
from prototype_v8 import locate_audit_events

STAGE1B_DIR = ROOT / "records/development/2026-12-02-stage1b-relational-and-ple-ablation"
STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
STAGE4_DIR = ROOT / "records/development/2026-12-02-stage4-crossdomain-primitive-organization"
P2_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe"
OUT_DIR = ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"
RECORDER = ROOT / "code/signal-trace/recorder/observe-stream"
LIB_DIR = ROOT / "dependencies/llama-cpp-build"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(STAGE1B_DIR))
sys.path.insert(0, str(STAGE3_DIR))
sys.path.insert(0, str(STAGE4_DIR))

from run_stage1b2_ple_mask_p2 import parse_physics_full
from step3a_v3_bystander_panel import build_bystander_48_panel
from step3b_fit_half0 import (
    copy_stock_to_memfd,
    locate_events_v2,
    score_primitive_case_v2,
    summarize_2x2,
    write_tensors_to_memfd,
)
from step3b_fit_half0_prefork_op import find_m3_fork_rel
from stage4c_part2_nonceiling_probe import build_nonceiling_suite, score_case

ALPHA = 0.02
Z23_SPECS: tuple[tuple[int, str], ...] = ((13, "a"), (13, "f"), (19, "a"), (20, "a"), (21, "a"))


def read_gguf_tensor_f32(gguf_path: Path, spec: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1) or (1,)
    off = int(spec["offset_bytes"])
    if spec["native_type"] == "bf16":
        mm = np.memmap(gguf_path, dtype="<u2", mode="r", offset=off, shape=shape)
        return (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()
    mm = np.memmap(gguf_path, dtype="<f4", mode="r", offset=off, shape=shape)
    return np.asarray(mm, dtype="<f4").copy()


def eval_unified_60_batch(
    sym_h1_cases: list[dict[str, Any]],
    p2_panel: list[dict[str, Any]],
    dna_arith_cases: list[dict[str, Any]],
    model_arg: str,
    pass_fds: tuple[int, ...],
    env: dict[str, str],
    tag: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    wdir = Path(f"/tmp/stage5b-unified-{tag}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)

    batch_cases = []
    for c in sym_h1_cases:
        batch_cases.append({"id": f"sym__{c['id']}", "prompt": c["prompt"], "max_tokens": 1536})
    for e in p2_panel:
        batch_cases.append({"id": f"p2__{e['config']['id']}", "prompt": e["arms"]["base"]["prompt"], "max_tokens": 1792})
    for c in dna_arith_cases:
        batch_cases.append({"id": f"da__{c['id']}", "prompt": c["prompt"], "max_tokens": 1408})

    cf = wdir / "cases.json"
    cf.write_text(json.dumps(batch_cases))
    out_raw = wdir / "raw"

    cmd = [str(RECORDER), model_arg, str(out_raw), str(cf), str(LIB_DIR), "plain"]
    with (wdir / "stderr.log").open("w") as se:
        rc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=se, pass_fds=pass_fds).wait()
    if rc != 0:
        err = (wdir / "stderr.log").read_text(errors="replace")[-600:]
        raise RuntimeError(f"Unified 60-prompt eval failed on {tag}: rc={rc}: {err}")

    # 1. Score Symbolic Half 1 (24)
    sym_recs = []
    for c in sym_h1_cases:
        r = json.loads((out_raw / f"sym__{c['id']}/result.json").read_text())
        sc = score_primitive_case_v2(c, r["content"], bool(r["ended"]))
        sym_recs.append({**c, "scores": sc})
    sym_sum = summarize_2x2(sym_recs)

    # 2. Score Physics Faraday P2 (16)
    by_tier = {t: {"exact": 0, "tot": 0, "sub_err": 0, "req_err": 0, "climb_add": 0, "cutoff": 0} for t in ("A", "B", "C")}
    tot_ex = tot_sub = tot_req_err = tot_ca = tot_cut = 0
    per_prob = []
    for e in p2_panel:
        pid = e["config"]["id"]
        tier = e["config"]["tier"]
        r = json.loads((out_raw / f"p2__{pid}/result.json").read_text())
        ps = parse_physics_full(r["content"])
        tr = e["arms"]["base"]["truth"]
        ended = bool(r["ended"])
        ex = (
            ps["avail"] is not None
            and abs(ps["avail"] - tr["avail"]) < 1e-3
            and ps["req"] is not None
            and abs(ps["req"] - tr["req"]) < 1e-3
            and ps["verdict"] == tr["verdict"]
            and ended
        )
        su = ps["avail"] is not None and abs(ps["avail"] - tr["avail_sub"]) < 1e-3
        rq_err = ended and (ps["req"] is None or abs(ps["req"] - tr["req"]) >= 1e-3)
        ca = ps["avail"] is not None and tr["req"] > 0 and abs(ps["avail"] - (tr["avail"] + tr["req"])) < 1e-3
        cut = not ended

        by_tier[tier]["tot"] += 1
        by_tier[tier]["exact"] += int(ex)
        by_tier[tier]["sub_err"] += int(su)
        by_tier[tier]["req_err"] += int(rq_err)
        by_tier[tier]["climb_add"] += int(ca)
        by_tier[tier]["cutoff"] += int(cut)
        tot_ex += int(ex)
        tot_sub += int(su)
        tot_req_err += int(rq_err)
        tot_ca += int(ca)
        tot_cut += int(cut)
        per_prob.append({
            "id": pid,
            "tier": tier,
            "ended": ended,
            "gen_len": len(r.get("tokens", [])),
            "avail": ps["avail"],
            "req": ps["req"],
            "verdict": ps["verdict"],
            "truth_avail": tr["avail"],
            "truth_req": tr["req"],
            "truth_verdict": tr["verdict"],
            "exact": ex,
            "sub_err": su,
            "req_err": rq_err,
            "climb_add": ca,
            "tail_200": r["content"][-200:],
        })
    p2_res = {
        "exact_of_16": tot_ex,
        "sub_err": tot_sub,
        "req_err": tot_req_err,
        "climb_add": tot_ca,
        "cutoff": tot_cut,
        "by_tier": by_tier,
        "problems": per_prob,
    }

    # 3. Score DNA Indel & 3-Digit Alternating Arithmetic (20)
    by_dom: dict[str, dict[str, Any]] = {}
    per_case = []
    for c in dna_arith_cases:
        r = json.loads((out_raw / f"da__{c['id']}/result.json").read_text())
        ended = bool(r["ended"])
        sc = score_case(c, r["content"], ended)
        dom = c["domain"]
        st = by_dom.setdefault(dom, {"n": 0, "ended": 0, "exact": 0, "num_exact": 0, "bug_match": 0})
        st["n"] += 1
        st["ended"] += int(ended)
        st["exact"] += int(sc["exact"])
        st["num_exact"] += int(sc["num_exact"])
        st["bug_match"] += int(sc["bug_match"])
        per_case.append({
            "id": c["id"],
            "domain": dom,
            "gen_len": len(r.get("tokens", [])),
            "truth_num": c["truth_num"],
            "bug_num": c["bug_num"],
            **sc,
            "tail_180": r["content"][-180:],
        })
    da_res = {"by_domain": by_dom, "per_case": per_case}

    shutil.rmtree(wdir, ignore_errors=True)
    return sym_sum, p2_res, da_res


def get_or_compute_source_means(
    tok: Tokenizer,
    vocab: list[str],
    tensors_meta: dict[str, Any],
    architecture: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    cache_p = OUT_DIR / "stage5b_source_means.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        mks = [f"{l}{s}" for l, s in Z23_SPECS]
        return (
            {k: z[f"se__{k}"] for k in mks},
            {k: z[f"sa__{k}"] for k in mks},
            {k: z[f"pw__{k}"] for k in mks},
        )

    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_h0 = []
    active_toks: set[int] = set()
    for r in s48:
        if int(r["half"]) != 0 or not r["scores"]["ended"]:
            continue
        tf = find_m3_fork_rel(vocab, r["gen_toks"])
        ev = locate_events_v2(vocab, r["gen_toks"], r)
        if tf < 0 or ev["op4"] <= tf:
            continue
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        n_gen = len(r["gen_toks"]) - 1
        act_idx = [t for t in range(max(0, tf - 2), min(ev["op4"] - 5, tf + 7)) if t < n_gen]
        if not act_idx:
            continue
        full_seq = p_toks + r["gen_toks"][:-1]
        active_toks.update(full_seq)
        sym_h0.append({"p_len": len(p_toks), "full_seq": full_seq, "act_idx": act_idx, "op_ok": bool(r["scores"]["op_ok"])})

    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, _ = exp.load_cohort(decl_mp)
    fit_c60, _ = exp.split_halves(members_c60)
    phys_h0_w = []
    for m in fit_c60:
        if bool(m["correct"]):
            continue
        p_toks_m = [int(t) for t in m["tokens"]]
        gen_toks = [int(t) for t in m["recorded"]]
        ev = locate_audit_events(vocab, gen_toks, False)
        if not ev or ev["sign"] < 0:
            continue
        sg_rel = int(ev["sign"])
        n_gen = len(gen_toks) - 1
        act_idx = [t for t in range(max(0, sg_rel - 4), min(n_gen, sg_rel + 2))]
        if not act_idx:
            continue
        full_seq = p_toks_m + gen_toks[:-1]
        active_toks.update(full_seq)
        phys_h0_w.append({"p_len": len(p_toks_m), "full_seq": full_seq, "act_idx": act_idx})

    model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")
    sym_err_acc = {f"{l}{s}": [] for l, s in Z23_SPECS}
    sym_all_acc = {f"{l}{s}": [] for l, s in Z23_SPECS}
    phys_w_acc = {f"{l}{s}": [] for l, s in Z23_SPECS}

    def run_group(group: list[dict[str, Any]], is_sym: bool) -> None:
        with torch.no_grad():
            for rec in group:
                toks = rec["full_seq"]
                L = len(toks)
                p0 = rec["p_len"] - 1
                x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
                per = model.per_layer_input(x, toks)
                kc = {}
                for l in range(22):
                    if l < model.keys_from:
                        kc[l] = model.keys(l, x, L)
                    k, v = kc[model.keys_of(l)]
                    p = f"blk.{l}"
                    n = model.head_width(l)
                    cos_r, sin_r = model.rotation(l, L)
                    h_an = rms_norm(x, model.w(f"{p}.attn_norm.weight"), model.norm_eps)
                    q_proj = F.linear(h_an, model.w(f"{p}.attn_q.weight")).view(L, model.heads, n)
                    q = apply_rope(
                        rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight"), model.norm_eps),
                        cos_r[:, None, :],
                        sin_r[:, None, :],
                    )
                    scores = torch.einsum("thd,sd->hts", q, k).masked_fill(
                        model.causal_mask(l, L)[None, :, :], float("-inf")
                    )
                    probs = torch.softmax(scores, dim=-1)
                    mixed = torch.einsum("hts,sd->thd", probs, v).reshape(L, model.heads * n)
                    a = x + rms_norm(
                        F.linear(mixed, model.w(f"{p}.attn_output.weight")),
                        model.w(f"{p}.post_attention_norm.weight"),
                        model.norm_eps,
                    )
                    h_fn = rms_norm(a, model.w(f"{p}.ffn_norm.weight"), model.norm_eps)
                    hidden = gelu_exact(F.linear(h_fn, model.w(f"{p}.ffn_gate.weight"))) * F.linear(
                        h_fn, model.w(f"{p}.ffn_up.weight")
                    )
                    b = a + rms_norm(
                        F.linear(hidden, model.w(f"{p}.ffn_down.weight")),
                        model.w(f"{p}.post_ffw_norm.weight"),
                        model.norm_eps,
                    )
                    if l in (13, 19, 20, 21):
                        xa = mixed[p0:][rec["act_idx"]].float().cpu().numpy()
                        if is_sym:
                            sym_all_acc[f"{l}a"].append(xa)
                            if not rec["op_ok"]:
                                sym_err_acc[f"{l}a"].append(xa)
                        else:
                            phys_w_acc[f"{l}a"].append(xa)
                        if l == 13:
                            xf = hidden[p0:][rec["act_idx"]].float().cpu().numpy()
                            if is_sym:
                                sym_all_acc["13f"].append(xf)
                                if not rec["op_ok"]:
                                    sym_err_acc["13f"].append(xf)
                            else:
                                phys_w_acc["13f"].append(xf)
                    c_out = b + model.third(l, b, per[:, l])
                    x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out

    run_group(sym_h0, is_sym=True)
    run_group(phys_h0_w, is_sym=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    se = {k: np.concatenate(v, axis=0).astype(np.float64).mean(0) for k, v in sym_err_acc.items()}
    sa = {k: np.concatenate(v, axis=0).astype(np.float64).mean(0) for k, v in sym_all_acc.items()}
    pw = {k: np.concatenate(v, axis=0).astype(np.float64).mean(0) for k, v in phys_w_acc.items()}
    np.savez_compressed(cache_p, **{f"se__{k}": v for k, v in se.items()}, **{f"sa__{k}": v for k, v in sa.items()}, **{f"pw__{k}": v for k, v in pw.items()})
    return se, sa, pw


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    sym_panel = build_bystander_48_panel()
    sym_h1_cases = [c for c in sym_panel if c["half"] == 1]
    p2_panel = json.loads((P2_DIR / "protocol.json").read_text())["panel"]
    part2_all = build_nonceiling_suite()
    dna_arith_cases = [c for c in part2_all if c["domain"] in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")]
    assert len(sym_h1_cases) == 24 and len(p2_panel) == 16 and len(dna_arith_cases) == 20

    s48_records = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    stock_sym_h1 = summarize_2x2([r for r in s48_records if r["half"] == 1])
    s4b_stock_p2 = json.loads((STAGE4_DIR / "stage4b_zone_isolation_results.json").read_text())["stock"]["physics_p2_1792"]
    s4c2_stock = json.loads((STAGE4_DIR / "stage4c_part2_nonceiling_results.json").read_text())["stock"]["by_domain"]

    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        LD_LIBRARY_PATH=f"{LIB_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        GGML_CUDA_DISABLE_GRAPHS="1",
    )

    out_path = OUT_DIR / "stage5b_uv_chimera_results.json"
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        print("1. Loading/computing intrinsic source-domain orientation vectors (zero cross-domain fitting)...", flush=True)
        sym_err_mean, sym_all_mean, phys_w_mean = get_or_compute_source_means(tok, vocab, tensors_meta, architecture)

        z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
        hv1_gguf = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf"
        it3_gguf = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter3/model/io-influence-path-iter3.gguf"

        base_f32: dict[str, np.ndarray] = {}
        w0_norms: dict[str, float] = {}
        U_sym, V_sym = {}, {}
        V_raw = {}
        U_hv1, V_hv1 = {}, {}
        U_it3, V_it3 = {}, {}
        U_rand = {}
        component_geometry: dict[str, Any] = {}

        for l, ks in Z23_SPECS:
            mk = f"{l}{ks}"
            part = "attn_output" if ks == "a" else "ffn_down"
            norm_part = "post_attention_norm" if ks == "a" else "post_ffw_norm"
            tname = f"blk.{l}.{part}.weight"

            W0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname])
            base_f32[tname] = W0
            w0_norms[tname] = float(np.linalg.norm(W0.astype(np.float64).ravel()))
            g_post = np.abs(read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{norm_part}.weight"]).astype(np.float64))

            def top1_svd_oriented(dW: np.ndarray, x_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
                t_dw = torch.from_numpy(dW).to("cuda:0", dtype=torch.float64)
                u, s, vh = torch.linalg.svd(t_dw, full_matrices=False)
                u1 = u[:, 0].cpu().numpy()
                v1 = vh[0, :].cpu().numpy()
                e1 = float((s[0] ** 2 / torch.sum(s**2)).item())
                if float(np.dot(v1, x_ref)) < 0.0:
                    u1 = -u1
                    v1 = -v1
                return u1, v1, e1

            dW_s = z_pf[f"op__{tname}"].astype(np.float64)
            u_s, v_s, e_s = top1_svd_oriented(dW_s, sym_err_mean[mk])
            U_sym[tname], V_sym[tname] = u_s, v_s

            vr = sym_all_mean[mk].copy()
            vr /= max(float(np.linalg.norm(vr)), 1e-12)
            if float(np.dot(vr, sym_err_mean[mk])) < 0.0:
                vr = -vr
            V_raw[tname] = vr

            dW_hv1 = read_gguf_tensor_f32(hv1_gguf, tensors_meta[tname]).astype(np.float64) - W0.astype(np.float64)
            u_h, v_h, e_h = top1_svd_oriented(dW_hv1, phys_w_mean[mk])
            U_hv1[tname], V_hv1[tname] = u_h, v_h

            dW_it3 = read_gguf_tensor_f32(it3_gguf, tensors_meta[tname]).astype(np.float64) - W0.astype(np.float64)
            u_i, v_i, e_i = top1_svd_oriented(dW_it3, phys_w_mean[mk])
            U_it3[tname], V_it3[tname] = u_i, v_i

            rng = np.random.default_rng(20261212 + l * 10 + (0 if ks == "a" else 1))
            ur = g_post * rng.standard_normal(W0.shape[0])
            ur = ur - float(np.dot(ur, u_s)) * u_s
            ur /= max(float(np.linalg.norm(ur)), 1e-12)
            U_rand[tname] = ur

            component_geometry[mk] = {
                "tensor": tname,
                "sym_top1_energy": round(e_s, 5),
                "hv1_top1_energy": round(e_h, 4),
                "iter3_top1_energy": round(e_i, 4),
                "signed_cos_Usym_Uhv1": round(float(np.dot(u_s, u_h)), 4),
                "signed_cos_Usym_Uiter3": round(float(np.dot(u_s, u_i)), 4),
                "cos_Vsym_Vraw": round(float(np.dot(v_s, vr)), 4),
                "cos_Vsym_Vhv1": round(float(np.dot(v_s, v_h)), 4),
                "cos_Vsym_Viter3": round(float(np.dot(v_s, v_i)), 4),
            }

        torch.cuda.empty_cache()

        def build_outer_delta(U_map: dict[str, np.ndarray], V_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            return {
                nm: (np.outer(U_map[nm], V_map[nm]) * (ALPHA * w0_norms[nm])).astype(np.float32)
                for nm in base_f32
            }

        arms_spec = [
            ("symU_x_symV", "Zone 2+3 Rank-1 Symbolic U x Symbolic Clean-Fisher V (Control)", U_sym, V_sym),
            ("symU_x_rawV", "Symbolic U x Unwhitened Raw Symbolic V (No Clean-Fisher Selectivity)", U_sym, V_raw),
            ("hv1U_x_hv1V", "Physics Harmony-v1 U x Physics Harmony-v1 Unselective V (Isolated in Stock)", U_hv1, V_hv1),
            ("hv1U_x_symV", "CHIMERA: Physics Harmony-v1 Output U x Symbolic Selective Input V", U_hv1, V_sym),
            ("symU_x_hv1V", "REVERSE CHIMERA: Symbolic Output U x Physics Harmony-v1 Unselective Input V", U_sym, V_hv1),
            ("symU_x_iter3V", "ALIEN-KEY CHIMERA: Symbolic Output U x Physics iter3 Selective Input V", U_sym, V_it3),
            ("iter3U_x_symV", "CHIMERA: Physics iter3 Output U x Symbolic Selective Input V", U_it3, V_sym),
            ("randGpostU_x_symV", "NULL OUTPUT: Random g_post-Matched Orthogonal U x Symbolic Selective V", U_rand, V_sym),
        ]

        app = baseline.controller(baseline.MEASURED)
        mem_fd = copy_stock_to_memfd(app, ORIGINAL_MODEL)
        mem_arg = f"/proc/{os.getpid()}/fd/{mem_fd}"
        touched: set[str] = set()

        results_arms: dict[str, Any] = {
            "stock_reference": {
                "description": "Pristine Stock Gemma 4 E2B (saved baseline reference)",
                "symbolic_unseen_half1": stock_sym_h1,
                "physics_p2_1792_summary": {
                    "exact_of_16": s4b_stock_p2["exact_of_16"],
                    "by_tier": s4b_stock_p2["by_tier"],
                    "sub_err": s4b_stock_p2["sub_err"],
                    "req_err": s4b_stock_p2["req_err"],
                },
                "dna_and_arith_summary": {
                    k: s4c2_stock[k] for k in ("antiparallel_dna_indel_frame", "nonframe_3digit_alternating_arith")
                },
            }
        }

        print(
            f"  [{'stock_reference':18s}] (  0.0s) | "
            f"SymH1: M_op={stock_sym_h1['M_op_ok']:2d}/24 (bug={stock_sym_h1['op_unshifted_bug']:2d}), "
            f"M_time={stock_sym_h1['M_time_live']:2d}/{stock_sym_h1['M_time_denom']:2d} (stale={stock_sym_h1['time_stale_op2']}) | "
            f"PhysP2={s4b_stock_p2['exact_of_16']:2d}/16 (A=4/8 B=3/4 C=1/4 sub={s4b_stock_p2['sub_err']} req={s4b_stock_p2['req_err']}) | "
            f"DNA=4/10 (bug=1) | Arith3D=6/10",
            flush=True,
        )

        try:
            for arm_id, desc, u_src, v_src in arms_spec:
                t_a = time.monotonic()
                d_map = build_outer_delta(u_src, v_src)
                w_info = write_tensors_to_memfd(mem_fd, ORIGINAL_MODEL, tensors_meta, base_f32, d_map, touched)

                sym_sum, p2_res, da_res = eval_unified_60_batch(
                    sym_h1_cases, p2_panel, dna_arith_cases, mem_arg, (mem_fd,), env, arm_id
                )

                dt = time.monotonic() - t_a
                dna_s = da_res["by_domain"]["antiparallel_dna_indel_frame"]
                ari_s = da_res["by_domain"]["nonframe_3digit_alternating_arith"]
                tA = p2_res["by_tier"]["A"]["exact"]
                tB = p2_res["by_tier"]["B"]["exact"]
                tC = p2_res["by_tier"]["C"]["exact"]

                print(
                    f"  [{arm_id:18s}] ({dt:5.1f}s) | "
                    f"SymH1: M_op={sym_sum['M_op_ok']:2d}/24 (bug={sym_sum['op_unshifted_bug']:2d}), "
                    f"M_time={sym_sum['M_time_live']:2d}/{sym_sum['M_time_denom']:2d} (stale={sym_sum['time_stale_op2']}) | "
                    f"PhysP2={p2_res['exact_of_16']:2d}/16 (A={tA}/8 B={tB}/4 C={tC}/4 sub={p2_res['sub_err']} req={p2_res['req_err']}) | "
                    f"DNA={dna_s['exact']}/10 (bug={dna_s['bug_match']}) | Arith3D={ari_s['exact']}/10",
                    flush=True,
                )

                results_arms[arm_id] = {
                    "description": desc,
                    "elapsed_s": round(dt, 2),
                    "write": w_info,
                    "symbolic_unseen_half1": sym_sum,
                    "physics_p2_1792": p2_res,
                    "dna_and_arith": da_res,
                }
                # Incremental checkpoint after every arm
                out_path.write_text(
                    json.dumps(
                        {
                            "alpha": ALPHA,
                            "zone_matrices": [f"{l}{s}" for l, s in Z23_SPECS],
                            "component_geometry": component_geometry,
                            "arms": results_arms,
                        },
                        indent=2,
                    )
                    + "\n"
                )
        finally:
            os.close(mem_fd)

    print(f"\nCompleted Stage 5B -> {out_path} in {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
