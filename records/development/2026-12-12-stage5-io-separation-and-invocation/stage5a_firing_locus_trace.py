#!/usr/bin/env python3
"""Stage 5A Supplement: Token-by-Token Trajectory Firing-Locus Scan for `V_sym` Across Domains.

Read-only diagnostic (~25s on GPU 0, 0 persistent edits) measuring exact per-token input projections
`s_k(t) = (v_{sym, k}^T x_k(t)) / rms_t(v_{sym, k}^T x_k(t))` across `Zone II+III` (`{13a, 13f, 19a, 20a, 21a}`)
on:
  1. Unseen Symbolic Queue Ordering Half 1 (`half == 1`, non-numeric entities `Mia/Ned/Oli/Pia`, etc.), and
  2. Unseen Clean-60-v2 Physics Half 1 (`hold_c60`, wrong-descent trajectories).

Resolves how a Clean-Fisher input key `V_sym` derived 100% on non-numeric Symbolic Queue Ordering
(`weight_cos(V_sym, V_phys) ~ 0.00` in ambient weight space) selectively invokes the shared `Zone II+III`
operational transformation on Physics without firing on raw numeric arithmetic tokens.
"""
from __future__ import annotations

import fcntl
import gc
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
sys.path.insert(0, str(ROOT / "records/development/2026-11-28-token-dependence-audit"))

from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel, apply_rope, gelu_exact, rms_norm

STAGE3_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"
OUT_DIR = ROOT / "records/development/2026-12-12-stage5-io-separation-and-invocation"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

Z23_SPECS: tuple[tuple[int, str], ...] = ((13, "a"), (13, "f"), (19, "a"), (20, "a"), (21, "a"))


def read_gguf_tensor_f32(gguf_path: Path, spec: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(n) for n in reversed(spec["shape"]) if int(n) > 1) or (1,)
    off = int(spec["offset_bytes"])
    if spec["native_type"] == "bf16":
        mm = np.memmap(gguf_path, dtype="<u2", mode="r", offset=off, shape=shape)
        return (np.asarray(mm, dtype="<u2").astype("<u4") << 16).view("<f4").copy()
    mm = np.memmap(gguf_path, dtype="<f4", mode="r", offset=off, shape=shape)
    return np.asarray(mm, dtype="<f4").copy()


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text(encoding="utf-8"))

    z_pf = np.load(STAGE3_DIR / "step3b_half0_prefork_op.npz")
    z_sm = np.load(OUT_DIR / "stage5b_source_means.npz")

    v_sym: dict[str, np.ndarray] = {}
    for l, ks in Z23_SPECS:
        mk = f"{l}{ks}"
        part = "attn_output" if ks == "a" else "ffn_down"
        tname = f"blk.{l}.{part}.weight"
        dW = z_pf[f"op__{tname}"].astype(np.float64)
        _, _, vt = np.linalg.svd(dW, full_matrices=False)
        v1 = vt[0, :].copy()
        if float(np.dot(v1, z_sm[f"se__{mk}"])) < 0.0:
            v1 = -v1
        v_sym[mk] = v1

    # Select 4 representative unseen Symbolic Half-1 cases + 6 unseen Clean-60 Half-1 wrong Physics cases
    s48 = json.loads((STAGE3_DIR / "step3b_stock_48.json").read_text())["records"]
    sym_h1 = [r for r in s48 if int(r["half"]) == 1 and r["scores"]["ended"] and not r["scores"]["op_ok"]][:4]

    decl_mp = json.loads((ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/declaration.json").read_text())
    members_c60, _ = exp.load_cohort(decl_mp)
    _, hold_c60 = exp.split_halves(members_c60)
    phys_h1_w = [m for m in hold_c60 if not bool(m["correct"])][:6]

    traces_to_run: list[dict[str, Any]] = []
    active_toks: set[int] = set()
    for r in sym_h1:
        body_ids = tok.encode(r["prompt"], add_special_tokens=False).ids
        p_toks = [2, 105, 2364, 107] + list(body_ids) + [106, 107, 105, 4368, 107]
        gen_toks = [int(t) for t in r["gen_toks"]]
        full_seq = p_toks + gen_toks[:-1]
        active_toks.update(full_seq)
        traces_to_run.append({
            "domain": "symbolic_unseen_half1",
            "id": r["id"],
            "p_len": len(p_toks),
            "gen_toks": gen_toks[:-1],
            "full_seq": full_seq,
        })

    for m in phys_h1_w:
        p_toks = [int(t) for t in m["tokens"]]
        gen_toks = [int(t) for t in m["recorded"]]
        full_seq = p_toks + gen_toks[:-1]
        active_toks.update(full_seq)
        traces_to_run.append({
            "domain": "physics_clean60_unseen_half1_wrong",
            "id": str(m["id"]),
            "p_len": len(p_toks),
            "gen_toks": gen_toks[:-1],
            "full_seq": full_seq,
        })

    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    results: list[dict[str, Any]] = []
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        model = Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(active_toks), device="cuda:0")
        with torch.no_grad():
            for rec in traces_to_run:
                toks = rec["full_seq"]
                L = len(toks)
                p0 = rec["p_len"] - 1
                x = model.rows("token_embd.weight", toks) * math.sqrt(model.width)
                per = model.per_layer_input(x, toks)
                kc = {}
                per_mat_z: dict[str, np.ndarray] = {}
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
                        xa = mixed[p0:].float().cpu().numpy().astype(np.float64)
                        sa = xa @ v_sym[f"{l}a"]
                        per_mat_z[f"{l}a"] = sa / (float(np.sqrt(np.mean(sa**2))) + 1e-12)
                        if l == 13:
                            xf = hidden[p0:].float().cpu().numpy().astype(np.float64)
                            sf = xf @ v_sym["13f"]
                            per_mat_z["13f"] = sf / (float(np.sqrt(np.mean(sf**2))) + 1e-12)
                    c_out = b + model.third(l, b, per[:, l])
                    x = c_out * model.w(f"blk.{l}.layer_output_scale.weight") if l < model.layers - 1 else c_out

                pcs = [(vocab[t] if 0 <= t < len(vocab) else "").replace("\u2581", " ") for t in rec["gen_toks"]]
                z_mean = np.mean(np.stack([per_mat_z[mk] for mk in ("13a", "13f", "19a", "20a", "21a")], axis=0), axis=0)
                top_pos = [int(i) for i in np.argsort(-z_mean)[:8]]
                peaks = []
                for idx in top_pos:
                    lo = max(0, idx - 6)
                    hi = min(len(pcs), idx + 3)
                    ctx = "".join(pcs[lo:hi]).replace("\n", "\\n")
                    peaks.append({
                        "gen_step": idx,
                        "mean_z_over_rms": round(float(z_mean[idx]), 3),
                        "per_matrix_z": {mk: round(float(per_mat_z[mk][idx]), 3) for mk in ("13a", "13f", "19a", "20a", "21a")},
                        "token": pcs[idx].replace("\n", "\\n"),
                        "context_window": ctx,
                    })
                results.append({
                    "domain": rec["domain"],
                    "id": rec["id"],
                    "gen_steps": len(pcs),
                    "top_positive_firing_loci": peaks,
                })
        del model
        gc.collect()
        torch.cuda.empty_cache()

    for r in results:
        print(f"\n[{r['domain']}] {r['id']} (len={r['gen_steps']}):")
        for pk in r["top_positive_firing_loci"][:4]:
            pm = ", ".join(f"{k}:{v:+.2f}x" for k, v in pk["per_matrix_z"].items())
            print(f"  step={pk['gen_step']:3d} | mean={pk['mean_z_over_rms']:+.2f}x ({pm}) | ctx='{pk['context_window']}'")

    out_p = OUT_DIR / "stage5a_firing_locus_trace.json"
    out_p.write_text(json.dumps({"traces": results}, indent=2) + "\n")
    print(f"\nSaved {out_p} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
