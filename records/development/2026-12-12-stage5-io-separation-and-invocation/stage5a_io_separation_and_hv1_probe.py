#!/usr/bin/env python3
"""Stage 5A: Exploratory Input/Output Separation, Live Invocation Selectivity & Receiving-Circuit Probe.

Read-only exploratory probe (0 persistent edits, ~40s on GPU 0) testing:
  1. Intrinsic forward-firing orientation (zero cross-domain fitting!) & SIGNED alignment between:
     - Symbolic `dir_op_prefork` (`10` matrices derived 100% on Symbolic Half 0) and
     - Historical Physics interventions (`harmony_v1`, `harmony_v2`, `iter3`, `iter1`, `a2_path`).
     Compares top-1 SVD `(u_1, v_1)` signed by each intervention's OWN source-domain active inputs,
     PLUS full-rank actual emitted residual writes `Delta h = post_norm(W1 x) - post_norm(W0 x)`.
  2. The Weight-Space vs Activation-Space Invocation Paradox & `harmony_v1` Autopsy:
     - Why `cos(v_sym, v_phys)` is near zero in ambient `R^{D_in}`, yet `v_sym^T x(t)` selectively invokes
       the operation on unseen Physics and Symbolic trajectories!
     - Quantifies Invocation Selectivity `|mean(s_act)| / rms(s_intact)` across `V_sym` (Clean-Fisher),
       `V_sym_unwhitened` (raw mean input), `V_hv1` (`protection_rows=0`), `V_hv2` (Clean-Fisher), and `V_iter3`.
  3. Receiving-Transformation Coupling in Stock Gemma 4 E2B:
     - Tracks where the post-RMSNorm residual vector `u_eff` emitted by `{13a, 13f, 19a, 20a, 21a}` is read
       downstream (`L14` global KV writer `attn_q/k/v`, `L19-25` GeGLU `ffn_gate/ffn_up`, `L20-33` `attn_q`,
       vs direct unembedding highway), normalized against a 256-draw `g_norm`-matched random null.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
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
from pipeline.weight_edit import harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, gelu_exact, rms_norm
from prototype_v8 import locate_audit_events

STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
OUT_DIR = ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

sys.path.insert(0, str(STAGE3_DIR))
from step3b_fit_half0 import locate_events_v2
from step3b_fit_half0_prefork_op import PREFORK_SPECS, find_m3_fork_rel


def read_gguf_tensor_f32(gguf_path: Path, spec: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1) or (1,)
    off = int(spec["offset_bytes"])
    if spec["native_type"] == "bf16":
        mm = np.memmap(gguf_path, dtype="<u2", mode="r", offset=off, shape=shape)
        return (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()
    mm = np.memmap(gguf_path, dtype="<f4", mode="r", offset=off, shape=shape)
    return np.asarray(mm, dtype="<f4").copy()


def cos_vec(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def capture_matrix_inputs(
    model: Gemma4TraceModel,
    seqs: list[dict[str, Any]],
    spec_set: set[tuple[int, str]],
) -> list[dict[str, Any]]:
    out = []
    with torch.no_grad():
        for rec in seqs:
            toks = rec["full_seq"]
            L = len(toks)
            p0 = rec["p_len"] - 1
            x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
            per = model.per_layer_input(x, toks)
            kc = {}
            io_map: dict[str, dict[str, np.ndarray]] = {}
            for l in range(22):  # PREFORK_SPECS max layer is 21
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
                if (l, "a") in spec_set:
                    io_map[f"{l}a"] = {
                        "x_act": mixed[p0:][rec["act_idx"]].float().cpu().numpy(),
                        "x_bg": mixed[p0:][rec["bg_idx"]].float().cpu().numpy(),
                    }
                if (l, "f") in spec_set:
                    io_map[f"{l}f"] = {
                        "x_act": hidden[p0:][rec["act_idx"]].float().cpu().numpy(),
                        "x_bg": hidden[p0:][rec["bg_idx"]].float().cpu().numpy(),
                    }
                c_out = b + model.third(l, b, per[:, l])
                x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out
            out.append({"id": rec["id"], "label_ok": rec["label_ok"], "half": rec["half"], "io": io_map})
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))
    spec_set = set(PREFORK_SPECS)

    # 1. Load Symbolic 48 trajectories (`half=0` for orienting V_sym; `half=1` for strictly unseen evaluation)
    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_seqs = []
    active_toks: set[int] = set()
    for r in s48:
        if not r["scores"]["ended"]:
            continue
        tf = find_m3_fork_rel(vocab, r["gen_toks"])
        ev = locate_events_v2(vocab, r["gen_toks"], r)
        if tf < 0 or ev["op4"] <= tf:
            continue
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        n_gen = len(r["gen_toks"]) - 1
        act_idx = [t for t in range(max(0, tf - 2), min(ev["op4"] - 5, tf + 7)) if t < n_gen]
        bg_idx = [t for t in range(0, n_gen, 3) if (t < max(0, tf - 5) or t >= ev["op4"] - 2)]
        if not act_idx or not bg_idx:
            continue
        full_seq = p_toks + r["gen_toks"][:-1]
        active_toks.update(full_seq)
        sym_seqs.append({
            "id": r["id"],
            "half": int(r["half"]),
            "label_ok": bool(r["scores"]["op_ok"]),
            "p_len": len(p_toks),
            "full_seq": full_seq,
            "act_idx": act_idx,
            "bg_idx": bg_idx,
        })

    # 2. Load Physics Clean-60-v2 trajectories (`half=0` for orienting V_phys; `half=1` for unseen evaluation)
    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, _ = exp.load_cohort(decl_mp)
    fit_c60, hold_c60 = exp.split_halves(members_c60)
    phys_seqs = []
    for half_idx, group in ((0, fit_c60), (1, hold_c60)):
        for m in group:
            p_toks_m = [int(t) for t in m["tokens"]]
            gen_toks = [int(t) for t in m["recorded"]]
            p_len = len(p_toks_m)
            ev = locate_audit_events(vocab, gen_toks, bool(m["correct"]))
            if not ev or ev["sign"] < 0:
                continue
            sg_rel = int(ev["sign"])
            n_gen = len(gen_toks) - 1
            if sg_rel < 2 or sg_rel >= n_gen:
                continue
            act_idx = [t for t in range(max(0, sg_rel - 4), min(n_gen, sg_rel + 2))]
            bg_idx = [t for t in range(0, max(1, sg_rel - 12), 4)]
            if not act_idx or not bg_idx:
                continue
            full_seq = p_toks_m + gen_toks[:-1]
            active_toks.update(full_seq)
            phys_seqs.append({
                "id": str(m["id"]),
                "half": half_idx,
                "label_ok": bool(m["correct"]),
                "p_len": p_len,
                "full_seq": full_seq,
                "act_idx": act_idx,
                "bg_idx": bg_idx,
            })

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")
        print(f"Capturing matrix inputs on {len(sym_seqs)} Symbolic + {len(phys_seqs)} Physics traces...", flush=True)
        sym_caps = capture_matrix_inputs(model, sym_seqs, spec_set)
        phys_caps = capture_matrix_inputs(model, phys_seqs, spec_set)

        # Also load downstream receiving weights from Stock while model is in memory
        recv_weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # L14 global KV writers
        g14_an = model.w("blk.14.attn_norm.weight").detach().float().cpu().numpy()
        for sub in ("attn_q", "attn_k", "attn_v"):
            recv_weights[f"L14.{sub}"] = (model.w(f"blk.14.{sub}.weight").detach().float().cpu().numpy(), g14_an)
        # L19-24 FFN gate/up and L20-33 attn_q
        for l in range(19, 25):
            g_fn = model.w(f"blk.{l}.ffn_norm.weight").detach().float().cpu().numpy()
            recv_weights[f"L{l}.ffn_gate"] = (model.w(f"blk.{l}.ffn_gate.weight").detach().float().cpu().numpy(), g_fn)
            recv_weights[f"L{l}.ffn_up"] = (model.w(f"blk.{l}.ffn_up.weight").detach().float().cpu().numpy(), g_fn)
        for l in (20, 21, 22, 23, 24, 26, 29, 32, 33):
            g_an = model.w(f"blk.{l}.attn_norm.weight").detach().float().cpu().numpy()
            recv_weights[f"L{l}.attn_q"] = (model.w(f"blk.{l}.attn_q.weight").detach().float().cpu().numpy(), g_an)
        del model
        torch.cuda.empty_cache()

    print(f"Captured inputs in {time.monotonic() - t0:.1f}s. Analyzing SVD, firing selectivity & receivers...", flush=True)

    # Load interventions
    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    dir_op_pf = {k[len("op__") :]: z_pf[k].astype(np.float64) for k in z_pf.files if k.startswith("op__")}

    phys_ckpts = {
        "harmony_v1": ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/working/best.gguf",
        "harmony_v2": ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf",
        "iter3": ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter3/model/io-influence-path-iter3.gguf",
        "iter1": ROOT / "studies/04-round-2-overlap/runs/io-influence-path-iter1/model/io-influence-path-iter1.gguf",
        "a2_path": ROOT / "studies/04-round-2-overlap/runs/a2-path/model/a2-path.gguf",
    }

    per_matrix_report: dict[str, Any] = {}
    chimera_orientation_check: dict[str, Any] = {}
    receiver_coupling: dict[str, Any] = {}

    for l, k_sub in PREFORK_SPECS:
        mkey = f"{l}{k_sub}"
        part = "attn_output" if k_sub == "a" else "ffn_down"
        norm_part = "post_attention_norm" if k_sub == "a" else "post_ffw_norm"
        tname = f"blk.{l}.{part}.weight"

        W0 = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[tname]).astype(np.float64)
        g_post = read_gguf_tensor_f32(ORIGINAL_MODEL, tensors_meta[f"blk.{l}.{norm_part}.weight"]).astype(np.float64)

        # Stack active vs bg inputs by half & domain
        sym_h0_err_act = np.concatenate([c["io"][mkey]["x_act"] for c in sym_caps if c["half"] == 0 and not c["label_ok"]], axis=0).astype(np.float64)
        sym_h0_all_act = np.concatenate([c["io"][mkey]["x_act"] for c in sym_caps if c["half"] == 0], axis=0).astype(np.float64)
        sym_h0_bg = np.concatenate([c["io"][mkey]["x_bg"] for c in sym_caps if c["half"] == 0], axis=0).astype(np.float64)

        sym_h1_act = np.concatenate([c["io"][mkey]["x_act"] for c in sym_caps if c["half"] == 1], axis=0).astype(np.float64)
        sym_h1_bg = np.concatenate([c["io"][mkey]["x_bg"] for c in sym_caps if c["half"] == 1], axis=0).astype(np.float64)

        phys_h0_w_act = np.concatenate([c["io"][mkey]["x_act"] for c in phys_caps if c["half"] == 0 and not c["label_ok"]], axis=0).astype(np.float64)
        phys_h0_bg = np.concatenate([c["io"][mkey]["x_bg"] for c in phys_caps if c["half"] == 0], axis=0).astype(np.float64)

        phys_h1_w_act = np.concatenate([c["io"][mkey]["x_act"] for c in phys_caps if c["half"] == 1 and not c["label_ok"]], axis=0).astype(np.float64)
        phys_h1_c_act = np.concatenate([c["io"][mkey]["x_act"] for c in phys_caps if c["half"] == 1 and c["label_ok"]], axis=0).astype(np.float64)
        phys_h1_bg = np.concatenate([c["io"][mkey]["x_bg"] for c in phys_caps if c["half"] == 1], axis=0).astype(np.float64)

        # Symbolic SVD oriented STRICTLY on Symbolic Half-0 active fork mean (`v_sym . x_bar_sym_h0 > 0`)
        dW_sym = dir_op_pf[tname]
        u_s, s_s, vt_s = np.linalg.svd(dW_sym, full_matrices=False)
        u1_sym, v1_sym = u_s[:, 0].copy(), vt_s[0, :].copy()
        if float(np.dot(v1_sym, sym_h0_err_act.mean(0))) < 0.0:
            u1_sym = -u1_sym
            v1_sym = -v1_sym

        # Unwhitened raw symbolic key `v_sym_raw` (`x_bar_sym_h0 / ||x_bar_sym_h0||`)
        v_sym_raw = sym_h0_all_act.mean(0)
        v_sym_raw /= max(float(np.linalg.norm(v_sym_raw)), 1e-12)

        def firing_metrics(v_key: np.ndarray) -> dict[str, float]:
            s_sym_act = sym_h1_act @ v_key
            s_sym_bg = sym_h1_bg @ v_key
            s_phy_w = phys_h1_w_act @ v_key
            s_phy_c = phys_h1_c_act @ v_key
            s_phy_bg = phys_h1_bg @ v_key
            rms_sym_bg = float(np.sqrt(np.mean(s_sym_bg**2))) + 1e-12
            rms_phy_bg = float(np.sqrt(np.mean(s_phy_bg**2))) + 1e-12
            return {
                "sym_h1_act_mean": round(float(np.mean(s_sym_act)), 4),
                "sym_h1_bg_rms": round(rms_sym_bg, 4),
                "sym_h1_selectivity": round(abs(float(np.mean(s_sym_act))) / rms_sym_bg, 3),
                "phys_h1_w_act_mean": round(float(np.mean(s_phy_w)), 4),
                "phys_h1_c_act_mean": round(float(np.mean(s_phy_c)), 4),
                "phys_h1_bg_rms": round(rms_phy_bg, 4),
                "phys_h1_selectivity": round(abs(float(np.mean(s_phy_w))) / rms_phy_bg, 3),
                "phys_h1_w_minus_c_over_bg": round(abs(float(np.mean(s_phy_w) - np.mean(s_phy_c))) / rms_phy_bg, 3),
            }

        dy_sym_on_sym = dW_sym @ sym_h0_err_act.mean(0)
        dy_sym_on_phys = dW_sym @ phys_h1_w_act.mean(0)

        m_entry: dict[str, Any] = {
            "sym_rank1_energy": round(float(s_s[0] ** 2 / np.sum(s_s**2)), 5),
            "v_sym_whitened_firing": firing_metrics(v1_sym),
            "v_sym_unwhitened_firing": firing_metrics(v_sym_raw),
            "sym_emitted_self_consistency_sym_vs_phys_cos": round(cos_vec(dy_sym_on_sym, dy_sym_on_phys), 4),
            "physics_interventions": {},
        }

        for cname, cpath in phys_ckpts.items():
            W1 = read_gguf_tensor_f32(cpath, tensors_meta[tname]).astype(np.float64)
            dW_p = W1 - W0
            fnorm = float(np.linalg.norm(dW_p.ravel()))
            if fnorm < 1e-9:
                continue
            u_p, s_p, vt_p = np.linalg.svd(dW_p, full_matrices=False)
            u1_p, v1_p = u_p[:, 0].copy(), vt_p[0, :].copy()
            # Orient STRICTLY on Physics Half-0 wrong active inputs (`v1_p . x_bar_phys_h0_w > 0`)!
            if float(np.dot(v1_p, phys_h0_w_act.mean(0))) < 0.0:
                u1_p = -u1_p
                v1_p = -v1_p

            # Full-rank emitted output vectors (zero SVD truncation, zero sign ambiguity!)
            dy_p_on_phys_h0 = dW_p @ phys_h0_w_act.mean(0)
            dy_p_on_phys_h1 = dW_p @ phys_h1_w_act.mean(0)
            dy_p_on_sym_h1 = dW_p @ sym_h1_act.mean(0)

            # Post-norm weighted cosine (`g_post * dy`)
            dh_sym = g_post * dy_sym_on_sym
            dh_p = g_post * dy_p_on_phys_h0

            # Live token-by-token activation firing correlation on unseen Half 1 (Symbolic + Physics combined)
            x_eval_all = np.concatenate([sym_h1_act, sym_h1_bg, phys_h1_w_act, phys_h1_bg], axis=0)
            s_live_sym = x_eval_all @ v1_sym
            s_live_phy = x_eval_all @ v1_p
            live_corr = float(np.corrcoef(s_live_sym, s_live_phy)[0, 1])

            m_entry["physics_interventions"][cname] = {
                "dW_over_W_pct": round(100.0 * fnorm / float(np.linalg.norm(W0.ravel())), 4),
                "top1_energy_share": round(float(s_p[0] ** 2 / np.sum(s_p**2)), 4),
                "signed_u1_cos_intrinsic": round(cos_vec(u1_sym, u1_p), 4),
                "signed_fullrank_emitted_dy_cos": round(cos_vec(dy_sym_on_sym, dy_p_on_phys_h0), 4),
                "signed_postnorm_emitted_dh_cos": round(cos_vec(dh_sym, dh_p), 4),
                "weight_space_v1_cos": round(cos_vec(v1_sym, v1_p), 4),
                "live_activation_v1_corr": round(live_corr, 4),
                "v1_phys_firing": firing_metrics(v1_p),
            }

        per_matrix_report[mkey] = m_entry

        # 3. Receiving-transformation coupling for Zone II & III (`{13a, 13f, 19a, 20a, 21a}`)
        if mkey in ("13a", "13f", "19a", "20a", "21a"):
            u_eff = g_post * u1_sym
            u_eff /= max(float(np.linalg.norm(u_eff)), 1e-12)
            rng = np.random.default_rng(700 + l)
            # Null matching `g_post` coordinate profile!
            Z_null = (g_post[:, None] * rng.standard_normal((1536, 256)))
            Z_null /= np.maximum(np.linalg.norm(Z_null, axis=0, keepdims=True), 1e-12)

            rc_map: dict[str, float] = {}
            for rname, (W_r, g_in_r) in recv_weights.items():
                # Only causal downstream receivers (`layer_recv > l`, or `ffn` at same layer if `k_sub == 'a'`)
                r_layer = int(rname.split(".")[0][1:])
                r_is_ffn = "ffn_" in rname
                if r_layer < l or (r_layer == l and not (k_sub == "a" and r_is_ffn)):
                    continue
                # Response energy `||W_r (g_in_r * u)||^2 / ||W_r||_F^2 * 1536` vs `g_post` null!
                gu = g_in_r.astype(np.float64) * u_eff
                resp2 = float(np.sum((W_r.astype(np.float64) @ gu) ** 2))
                gZ = g_in_r.astype(np.float64)[:, None] * Z_null
                null2 = float(np.mean(np.sum((W_r.astype(np.float64) @ gZ) ** 2, axis=0)))
                rc_map[rname] = round(resp2 / max(null2, 1e-18), 3)
            receiver_coupling[mkey] = rc_map

    # Print crisp summary tables
    print("\n=== 1. INVOCATION SELECTIVITY: `V_sym` (WHITENED vs RAW) vs `V_harmony_v1` vs `V_harmony_v2` vs `V_iter3` ===")
    for mk in [f"{l}{s}" for l, s in PREFORK_SPECS]:
        me = per_matrix_report[mk]
        vw = me["v_sym_whitened_firing"]
        vr = me["v_sym_unwhitened_firing"]
        p_hv1 = me["physics_interventions"].get("harmony_v1", {})
        p_hv2 = me["physics_interventions"].get("harmony_v2", {})
        p_it3 = me["physics_interventions"].get("iter3", {})
        print(
            f"  {mk:3s} | Sym_emitted(Sym<->Phys) cos={me['sym_emitted_self_consistency_sym_vs_phys_cos']:+.3f} | "
            f"Sel(SymH1/PhysH1): V_sym_whitened={vw['sym_h1_selectivity']:4.2f}x/{vw['phys_h1_selectivity']:4.2f}x "
            f"(W-C={vw['phys_h1_w_minus_c_over_bg']:.2f}x) vs V_sym_RAW={vr['sym_h1_selectivity']:4.2f}x/{vr['phys_h1_selectivity']:4.2f}x | "
            f"V_hv1={p_hv1.get('v1_phys_firing',{}).get('phys_h1_selectivity',0):4.2f}x "
            f"(W-C={p_hv1.get('v1_phys_firing',{}).get('phys_h1_w_minus_c_over_bg',0):.2f}x) | "
            f"V_hv2={p_hv2.get('v1_phys_firing',{}).get('phys_h1_selectivity',0):4.2f}x "
            f"(W-C={p_hv2.get('v1_phys_firing',{}).get('phys_h1_w_minus_c_over_bg',0):.2f}x) | "
            f"V_it3={p_it3.get('v1_phys_firing',{}).get('phys_h1_selectivity',0):4.2f}x "
            f"(W-C={p_it3.get('v1_phys_firing',{}).get('phys_h1_w_minus_c_over_bg',0):.2f}x)"
        )

    print("\n=== 2. SIGNED INTRINSIC OUTPUT ALIGNMENT (`u1_cos` & FULL-RANK `dy_cos`) vs WEIGHT/LIVE INPUT ALIGNMENT ===")
    for cname in ("harmony_v1", "harmony_v2", "iter3", "a2_path"):
        print(f"  --- {cname} ---")
        for mk in [f"{l}{s}" for l, s in PREFORK_SPECS]:
            pi = per_matrix_report[mk]["physics_interventions"].get(cname)
            if not pi:
                continue
            print(
                f"    {mk:3s} (top1={pi['top1_energy_share']:.2f}): signed_u1_cos={pi['signed_u1_cos_intrinsic']:+.4f} | "
                f"full_dy_cos={pi['signed_fullrank_emitted_dy_cos']:+.4f} | postnorm_dh_cos={pi['signed_postnorm_emitted_dh_cos']:+.4f} || "
                f"weight_v1_cos={pi['weight_space_v1_cos']:+.4f} vs live_v1_corr={pi['live_activation_v1_corr']:+.4f}"
            )

    print("\n=== 3. TOP DOWNSTREAM RECEIVING TRANSFORMATIONS IN STOCK FOR `Zone II+III` `u_eff` (ENRICHMENT OVER `g_post` NULL) ===")
    for mk, rc in receiver_coupling.items():
        top_rc = sorted(rc.items(), key=lambda kv: kv[1], reverse=True)[:8]
        print(f"  {mk:3s} -> " + ", ".join(f"{k}={v:.2f}x" for k, v in top_rc))

    out_json = OUT_DIR / "stage5a_io_separation_and_hv1_probe.json"
    out_json.write_text(
        json.dumps(
            {
                "per_matrix": per_matrix_report,
                "receiver_coupling_beyond_gpost": receiver_coupling,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved {out_json} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
