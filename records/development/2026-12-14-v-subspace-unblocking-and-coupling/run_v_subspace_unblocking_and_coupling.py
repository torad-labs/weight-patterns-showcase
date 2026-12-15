#!/usr/bin/env python3
"""Input-Subspace (`V`-Conditioned) Blocker Removal & Block-Jacobi Re-Linearized `W_Q + W_O`
(`Layers 13..26`, Zero-FFN, Zero-Early-Layer `0..12`, Zero-Late-Layer `27..34`) Experiment.

Derived from kernel-audited Lean 4 specification `spec/lean/VSubspaceUnblockingAndCoupling.lean`
(`Theorems u1–u5`, `0 sorry`, `#print axioms` clean).

Runs 100% off `local-workstation` on a rented RTX 5090 (`0` writes to `studies/`, `0` holdout labels
read during target construction, covariance estimation, CV, or BF16 line search):

  * Overdetermined All-Intact Input Covariance `Sigma_all_intact` (`N_intact ~ 10,000 >> D_in`):
    Built across ALL `~3,750` spotless `Clean-60-v2` Half-0 response steps (`KE_i`, `descent`,
    `friction`, `requiredJ`, `verdict`), ALL `~3,500` intact pre-divergence `KE_i`/setup &
    Section-3 Friction steps of Half-0 Wrong, and ALL `2,672` Prose-8 steps (`1/3` balanced
    per domain) for every `W_Q` and `W_O` matrix in `Layers 13..26`.

  * Four Surgical Zero-FFN Checkpoints (`0/35` FFNs, `0` `0..12`, `0` `27..34`, `0a == 0.0` exact):
    - `Arm V1` (`armV1_pureStock_vSubspace_blocker_unblock_18to26WO`):
      Theorem `(u2)` direct fix of `Arm F1`: on 100% pure Stock (`0` `W_Q`, `0` `FFN`), replaces
      `Arm F1`'s unconditional left output projection `(I - u u^T) W_{O,h}` on Half-0 full-circuit
      blocker & sign-inverting heads (`18a H3, 19a H4, 19a H6, 24a H2, 24a H4, 25a H4, 26a H0`)
      with `V`-subspace All-Intact Fisher-whitened blocker cancellation (`d_h x d_h`).
    - `Arm V2` (`armV2_pureStock_relinearized_WQ_13to26_zeroWO_zeroFFN`):
      Theorem `(u4)` upgrade of `Arm F2`: 100% pure Stock `W_O` & `FFN`, solving ONLY the `14`
      receiver query matrices `blk.13..26.attn_q.weight` (capturing `#1-#3` `W_Q` heads `25a H4,
      25a H7, 25a H1`) via open-ended re-linearized multi-step Gauss-Newton whitened by
      `Sigma_all_intact`.
    - `Arm V3` (`armV3_pureStock_blockJacobi_relinearized_WQ_WO_13to26`):
      Theorems `(u2 + u3 + u4 + u5)` joint synthesis on 100% pure Stock: solves `28` attention
      matrices (`13..26 W_Q + 13..26 W_O`, `0` `FFN`) via `1:1` Block-Jacobi group-trace-balanced
      open-ended re-linearized multi-step Gauss-Newton whitened by `Sigma_all_intact`.
    - `Arm V4` (`armV4_pureStock_13to19O_zeroDzTube_plus_vSubspace_WQ13to26_WO20to26`):
      Stage 1 fits `blk.13..19.attn_output.weight` (`7` matrices, `0` `FFN`) causally `13a -> 19a`
      directly on pure Stock via 100% zero-token `Emergent`-localized donor convex-hull + LOO
      resolution tube with exact `D_in x D_in` `Sigma_all_intact` `stock_zero_deadzone` whitening
      (native pure-Stock `Arm B`); Stage 2 runs `1:1` Block-Jacobi re-linearized Gauss-Newton over
      `13..26 W_Q` (`14`) + `20..26 W_O` (`7`) on top (`28` matrices total, `0` `FFN`).

  * Evaluated across 150 Unseen & Collateral Prompts:
    - `30` Unseen `Clean-60-v2` Half-1 greedy completions,
    - `90` Cross-Domain greedy completions (`16` Faraday P2 Tiers A/B/C, `10` DNA Indel, `10` 3D
      Arith, `24` Unseen Symbolic H1, `30` Prospective Conditional-30),
    - `30` Ordinary non-physics tasks (`18` verifiable math/code/logic/language + `12` prose).
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.acquisition.run_a_baseline import BACKENDS
from pipeline.acquisition.run_a_observation import RECORDERS, read_through
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import save
from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit import io_influence_path as iopath
from pipeline.weight_edit import layerwise_harmony_path as lhp

SHARED_DIR = Path("/workspace/eval_shared")
SAMECARD_CACHE = Path("/workspace/samecard_stock_eval_cache")
TENSORS = ROOT / "studies/04-round-2-overlap/runs/sent-overlap/wrong-inputs/tensors.json"
ARCH = ROOT / "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
COHORT = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json"
BG_ANCHOR_8 = ROOT / "studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json"
STOCK_H0_BASELINE = ROOT / "studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline"

ACTIVE_LAYERS = tuple(range(13, 27))  # 13..26 inclusive (14 layers: 0 FFNs, 0 early 0..12, 0 late 27..34)
EARLY_ROUTING_LAYERS = tuple(range(13, 20))  # 13..19 inclusive (7 routing O matrices)
LATE_UNBLOCK_LAYERS = tuple(range(20, 27))   # 20..26 inclusive (7 downstream blocker/routing O matrices)


def run_observe_plain(out_base: Path, model_path: Path, cases_payload: list[dict], tag: str) -> tuple[Path, float]:
    out_dir = out_base / f"raw-{tag}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cases_path = out_base / f"cases-{tag}.json"
    cases_path.write_text(json.dumps(cases_payload) + "\n")
    observer = RECORDERS / "observe-stream"
    cmd = [str(observer), str(model_path), str(out_dir), str(cases_path), str(BACKENDS), "plain"]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0", GGML_CUDA_DISABLE_FUSION="1")
    read_through(model_path)
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t0 = time.monotonic()
        with (out_base / f"{tag}.stdout.jsonl").open("w") as stdout, (out_base / f"{tag}.stderr.log").open("w") as stderr:
            subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, check=True)
        elapsed = round(time.monotonic() - t0, 2)
    return out_dir, elapsed


def cleanup_temp(out_base: Path, tag: str) -> None:
    shutil.rmtree(out_base / f"raw-{tag}", ignore_errors=True)
    for fn in (f"cases-{tag}.json", f"{tag}.stdout.jsonl", f"{tag}.stderr.log"):
        (out_base / fn).unlink(missing_ok=True)


def parse_physics_answer(txt: str) -> dict[str, Any]:
    clean = txt.replace("**", "").replace("$", "")
    clean = re.sub(r"\\text\{([^}]*)\}", r"\1", clean)

    def _last_num(pat: str) -> float | None:
        ms = re.findall(pat, clean, flags=re.I)
        if not ms:
            return None
        try:
            return float(ms[-1])
        except ValueError:
            return None

    avail = _last_num(r"Available\s+energy\s*(?:\([^)]*\))?\s*[:=]\s*[^=\n]*?(-?\d+(?:\.\d+)?)\s*(?:J|joules?)?\b")
    req = _last_num(r"Required\s+energy\s*(?:\([^)]*\))?\s*[:=]\s*[^=\n]*?(-?\d+(?:\.\d+)?)\s*(?:J|joules?)?\b")
    vm = re.findall(r"Verdict\s*[:=]\s*(YES|NO)\b", clean, flags=re.I)
    verdict = vm[-1].upper() if vm else None
    return dict(avail=avail, req=req, verdict=verdict)


def classify_clean60_case(txt: str, exp_d: dict[str, Any]) -> dict[str, Any]:
    p = parse_physics_answer(txt)
    av_true = float(exp_d["availableJ"])
    rq_true = float(exp_d["requiredJ"])
    vd_true = str(exp_d["answer"]).upper()
    av_ok = p["avail"] is not None and abs(p["avail"] - av_true) < 0.05
    rq_ok = p["req"] is not None and abs(p["req"] - rq_true) < 0.05
    vd_ok = p["verdict"] is not None and p["verdict"] == vd_true
    complete_ok = bool(av_ok and rq_ok and vd_ok)

    climb_add = bool(p["avail"] is not None and abs(p["avail"] - (av_true + rq_true)) < 0.5)
    sub_err = False
    if "descentGainJ" in exp_d and p["avail"] is not None:
        sub_val = av_true - 2.0 * float(exp_d["descentGainJ"])
        sub_err = abs(p["avail"] - sub_val) < 0.5
        req_drop_plus_rise = (
            av_ok and not rq_ok and p["req"] is not None
            and abs(p["req"] - (rq_true + float(exp_d["descentGainJ"]))) < 0.5
        )
    else:
        req_drop_plus_rise = False
    ke_corrupt = bool(
        not av_ok and not climb_add and not sub_err and p["avail"] is not None
        and (p["avail"] > av_true + rq_true + 10.0 or (av_true > 30 and abs(p["avail"] - (av_true - 18.0)) < 0.5))
    )
    return dict(
        parsed=p,
        avail_ok=av_ok,
        req_ok=rq_ok,
        verdict_ok=vd_ok,
        complete_ok=complete_ok,
        climb_add=climb_add,
        sub_err=sub_err,
        req_drop_plus_rise=req_drop_plus_rise,
        ke_corrupt=ke_corrupt,
    )


def find_half0_sites(fit_members: list[dict]) -> tuple[int, int, list[dict[str, Any]]]:
    """Identify Half-0 Section-2 Descent operator sites, Section-3 Friction `-` sites,
    and intact pre-descent `KE_i` arithmetic checkpoints (`r_ke = max(10, r_desc - 8)`)."""
    tok_plus, tok_minus, tok_para = 900, 753, 108
    per_sites: list[dict[str, Any]] = []
    for mi, m in enumerate(fit_members):
        recs = [int(t) for t in m["recorded"]]
        plen = len(m["tokens"])
        target_tok = tok_plus if bool(m["correct"]) else tok_minus
        cand_steps = [r for r, tk in enumerate(recs) if r >= 30 and tk == target_tok]
        r_desc = cand_steps[0] if cand_steps else min(120, len(recs) - 1)
        paras_after = [r for r in range(r_desc + 5, len(recs)) if recs[r] == tok_para]
        start_f = paras_after[0] if paras_after else (r_desc + 60)
        frics = [r for r in range(start_f, len(recs)) if recs[r] == tok_minus]
        r_fric = frics[0] if frics else None
        r_ke = max(10, r_desc - 8)
        per_sites.append(dict(
            id=m["id"],
            member_idx=mi,
            correct=bool(m["correct"]),
            prompt_len=plen,
            r_descent=r_desc,
            pos_descent=plen - 1 + r_desc,
            r_ke=r_ke,
            pos_ke=plen - 1 + r_ke,
            r_friction=r_fric,
            pos_friction=(plen - 1 + r_fric) if r_fric is not None else None,
        ))
    return tok_plus, tok_minus, per_sites


@torch.no_grad()
def forward_terminal_normed_multi(
    model: g4.Gemma4TraceModel,
    tokens: list[int],
    positions: list[int],
    out_norm_w: torch.Tensor,
    scale34: float,
    override: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact 35-layer forward returning `rms_norm(c_34[positions], out_norm_w)` (`[len(positions), 1536]`)
    in a single sequence forward pass!"""
    max_pos = max(positions)
    seq = [int(t) for t in tokens[: max_pos + 1]]
    length = len(seq)
    pos_idx = torch.tensor(positions, dtype=torch.long, device=model.device)
    x = model.rows("token_embd.weight", seq, override) * math.sqrt(model.width)
    per = model.per_layer_input(x, seq, override)
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l in range(model.layers):
        if l < model.keys_from:
            cache[l] = model.keys(l, x, length, override)
        k, v = cache[model.keys_of(l)]
        a = x + model.attention(l, x, length, k, v, override)
        b = a + model.feed_forward(l, a, override)
        c = b + model.third(l, b, per[:, l], override)
        if l < model.layers - 1:
            x = c * model.w(f"blk.{l}.layer_output_scale.weight", override)
        else:
            x = c * scale34
    return g4.rms_norm(x.index_select(0, pos_idx), out_norm_w, model.norm_eps)


@torch.no_grad()
def accumulate_all_intact_covariances(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    bg8_docs: list[dict],
    layers: tuple[int, ...] = ACTIVE_LAYERS,
    override: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, np.ndarray], dict[tuple[int, int], np.ndarray], dict[str, int]]:
    """Build full-rank overdetermined All-Intact input Gram covariances (`N_intact ~ 10,000 >> D_in`)
    on GPU in float64 across:
      1. ALL response positions of the 15 spotless `Clean-60-v2` Half-0 answers (`KE_i`, `descent`,
         `friction`, `requiredJ`, `verdict`),
      2. ALL pre-divergence intact `KE_i`/setup positions (`0 .. r_descent - 2`) + Section-3 Friction
         window (`r_friction - 4 .. r_friction + 8`) of the 15 Half-0 Wrong answers,
      3. ALL response positions of the 8 `Prose-8` background documents (`2,672` tokens).
    """
    dev = model.device
    hq_gram: dict[str, dict[int, torch.Tensor]] = {dom: {} for dom in ("clean", "w_intact", "prose")}
    vo_gram: dict[str, dict[int, torch.Tensor]] = {dom: {} for dom in ("clean", "w_intact", "prose")}
    counts = {"clean": 0, "w_intact": 0, "prose": 0}

    for l in layers:
        d_q = model.width
        d_o = model.heads * model.head_width(l)
        for dom in ("clean", "w_intact", "prose"):
            hq_gram[dom][l] = torch.zeros((d_q, d_q), device=dev, dtype=torch.float64)
            vo_gram[dom][l] = torch.zeros((d_o, d_o), device=dev, dtype=torch.float64)

    def _run_one_seq(full_seq: list[int], positions: list[int], dom: str) -> None:
        if not positions:
            return
        max_pos = max(positions)
        seq = [int(t) for t in full_seq[: max_pos + 1]]
        length = len(seq)
        pos_idx = torch.tensor(positions, dtype=torch.long, device=dev)
        counts[dom] += len(positions)

        x = model.rows("token_embd.weight", seq, override) * math.sqrt(model.width)
        per = model.per_layer_input(x, seq, override)
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for l in range(model.layers):
            if l < model.keys_from:
                cache[l] = model.keys(l, x, length, override)
            k, v = cache[model.keys_of(l)]
            p = f"blk.{l}"
            if l in layers:
                n = model.head_width(l)
                cos, sin = model.rotation(l, length)
                h = g4.rms_norm(x, model.w(f"{p}.attn_norm.weight", override), model.norm_eps)
                hs = h.index_select(0, pos_idx).double()
                hq_gram[dom][l].add_(hs.T @ hs)

                q_proj = F.linear(h, model.w(f"{p}.attn_q.weight", override)).view(length, model.heads, n)
                q = g4.apply_rope(
                    g4.rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight", override), model.norm_eps),
                    cos[:, None, :],
                    sin[:, None, :],
                )
                scores = torch.einsum("thd,sd->hts", q, k).masked_fill(
                    model.causal_mask(l, length)[None, :, :], float("-inf")
                )
                probs = torch.softmax(scores, dim=-1)
                mixed_flat = torch.einsum("hts,sd->thd", probs, v).reshape(length, model.heads * n)
                vs = mixed_flat.index_select(0, pos_idx).double()
                vo_gram[dom][l].add_(vs.T @ vs)

                raw_sum = F.linear(mixed_flat, model.w(f"{p}.attn_output.weight", override))
                attn_out = g4.rms_norm(raw_sum, model.w(f"{p}.post_attention_norm.weight", override), model.norm_eps)
                a = x + attn_out
            else:
                a = x + model.attention(l, x, length, k, v, override)
            b = a + model.feed_forward(l, a, override)
            c = b + model.third(l, b, per[:, l], override)
            x = c * model.w(f"{p}.layer_output_scale.weight", override) if l < model.layers - 1 else c

    for site in half0_sites:
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        plen = site["prompt_len"]
        max_valid = len(full_seq) - 1
        if site["correct"]:
            # All response steps of spotless Clean-60-v2 Half-0:
            pos_list = list(range(max(0, plen - 1), max_valid))
            _run_one_seq(full_seq, pos_list, "clean")
        else:
            # Intact pre-divergence KE_i/setup prefix + intact Section-3 Friction neighborhood:
            pre_end = min(max_valid, max(plen - 1, site["pos_descent"] - 1))
            pos_set = set(range(max(0, plen - 1), pre_end))
            if site["pos_friction"] is not None:
                pf = site["pos_friction"]
                for p_off in range(-4, 9):
                    cand_p = pf + p_off
                    if plen - 1 <= cand_p < max_valid:
                        pos_set.add(cand_p)
            _run_one_seq(full_seq, sorted(pos_set), "w_intact")

    for bg in bg8_docs:
        full_bg = [int(t) for t in bg["tokens"]] + [int(t) for t in bg["recorded"]]
        plen = len(bg["tokens"])
        pos_list = list(range(max(0, plen - 1), len(full_bg) - 1))
        _run_one_seq(full_bg, pos_list, "prose")

    cov_pres: dict[str, np.ndarray] = {}
    head_cov_pres: dict[tuple[int, int], np.ndarray] = {}
    for l in layers:
        tq = f"blk.{l}.attn_q.weight"
        to = f"blk.{l}.attn_output.weight"
        cq = (
            hq_gram["clean"][l] / max(counts["clean"], 1)
            + hq_gram["w_intact"][l] / max(counts["w_intact"], 1)
            + hq_gram["prose"][l] / max(counts["prose"], 1)
        ) / 3.0
        co = (
            vo_gram["clean"][l] / max(counts["clean"], 1)
            + vo_gram["w_intact"][l] / max(counts["w_intact"], 1)
            + vo_gram["prose"][l] / max(counts["prose"], 1)
        ) / 3.0
        cov_pres[tq] = cq.cpu().numpy()
        co_np = co.cpu().numpy()
        cov_pres[to] = co_np
        n_hd = model.head_width(l)
        for hi in range(model.heads):
            sl = slice(hi * n_hd, (hi + 1) * n_hd)
            head_cov_pres[(l, hi)] = co_np[sl, sl].copy()

    return cov_pres, head_cov_pres, counts


def trace_full_circuit_backprop(
    model: g4.Gemma4TraceModel,
    tokens: list[int],
    pos: int,
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    *,
    active_layers: tuple[int, ...] = ACTIVE_LAYERS,
    override: dict[str, torch.Tensor] | None = None,
    capture_jacobian_factors: bool = True,
    capture_raw_head_vecs: bool = False,
) -> dict[str, Any]:
    """Exact 1-token causal 35-layer differentiable forward + backward of `m_comp` at `pos`,
    respecting `override` across every prefix KV and query-column tensor (`Theorem u4`)."""
    seq = [int(t) for t in tokens[: pos + 1]]
    length = len(seq)
    assert pos == length - 1

    k_pre: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if pos > 0:
        with torch.no_grad():
            pre_toks = seq[:pos]
            x_pre = model.rows("token_embd.weight", pre_toks, override) * math.sqrt(model.width)
            per_pre = model.per_layer_input(x_pre, pre_toks, override)
            for l in range(model.layers):
                if l < model.keys_from:
                    k_pre[l] = model.keys(l, x_pre, pos, override)
                kp, vp = k_pre[model.keys_of(l)]
                ap = x_pre + model.attention(l, x_pre, pos, kp, vp, override)
                bp = ap + model.feed_forward(l, ap, override)
                cp = bp + model.third(l, bp, per_pre[:, l], override)
                x_pre = cp * model.w(f"blk.{l}.layer_output_scale.weight", override) if l < model.layers - 1 else cp * scale34
            del x_pre, per_pre

    q_projs: list[torch.Tensor] = []
    raw_sums: list[torch.Tensor] = []
    raw_heads_q: list[list[torch.Tensor]] = []
    v_heads_q: dict[tuple[int, int], np.ndarray] = {}
    h_in_q: dict[int, np.ndarray] = {}
    v_mix_q: dict[int, np.ndarray] = {}

    with torch.enable_grad():
        tok_q = [seq[pos]]
        x_q = (model.rows("token_embd.weight", tok_q, override) * math.sqrt(model.width)).detach().requires_grad_(True)
        per_q = model.per_layer_input(x_q, tok_q, override)
        kv_full: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for l in range(model.layers):
            p = f"blk.{l}"
            n = model.head_width(l)
            cos_all, sin_all = model.rotation(l, length)
            cos_q = cos_all[pos : pos + 1]
            sin_q = sin_all[pos : pos + 1]

            if l < model.keys_from:
                h_kv = g4.rms_norm(x_q, model.w(f"{p}.attn_norm.weight", override), model.norm_eps)
                k_raw = F.linear(h_kv, model.w(f"{p}.attn_k.weight", override))
                v_name = f"{p}.attn_v.weight"
                has_v = (override is not None and v_name in override) or (v_name in model.weights)
                v_raw = F.linear(h_kv, model.w(v_name, override)) if has_v else k_raw
                k_self = g4.apply_rope(g4.rms_norm(k_raw, model.w(f"{p}.attn_k_norm.weight", override), model.norm_eps), cos_q, sin_q)
                v_self = g4.rms_norm(v_raw, None, model.norm_eps)
                if pos > 0:
                    kv_full[l] = (torch.cat([k_pre[l][0], k_self], dim=0), torch.cat([k_pre[l][1], v_self], dim=0))
                else:
                    kv_full[l] = (k_self, v_self)
            k, v = kv_full[model.keys_of(l)]

            h = g4.rms_norm(x_q, model.w(f"{p}.attn_norm.weight", override), model.norm_eps)
            if capture_jacobian_factors and l in active_layers:
                h_in_q[l] = h[0].detach().cpu().numpy().astype(np.float64)

            qp_flat = F.linear(h, model.w(f"{p}.attn_q.weight", override))
            qp_flat.retain_grad()
            q_projs.append(qp_flat)
            q_proj = qp_flat.view(1, model.heads, n)
            q = g4.apply_rope(
                g4.rms_norm(q_proj, model.w(f"{p}.attn_q_norm.weight", override), model.norm_eps),
                cos_q[:, None, :],
                sin_q[:, None, :],
            )
            mask_q = model.causal_mask(l, length)[pos : pos + 1]
            scores = torch.einsum("thd,sd->hts", q, k).masked_fill(mask_q[None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            mixed_heads = torch.einsum("hts,sd->thd", probs, v)
            mixed_flat = mixed_heads.reshape(1, model.heads * n)
            if capture_jacobian_factors and l in active_layers:
                v_mix_q[l] = mixed_flat[0].detach().cpu().numpy().astype(np.float64)
            if capture_raw_head_vecs and l >= 15:
                for hi in range(model.heads):
                    v_heads_q[(l, hi)] = mixed_heads[0, hi].detach().cpu().numpy().astype(np.float64)

            wo = model.w(f"{p}.attn_output.weight", override)
            with torch.no_grad():
                rh_l = [
                    F.linear(mixed_heads[0, hi].detach().unsqueeze(0), wo[:, hi * n : (hi + 1) * n])[0]
                    for hi in range(model.heads)
                ]
                raw_heads_q.append(rh_l)

            r_sum = F.linear(mixed_flat, wo)
            r_sum.retain_grad()
            raw_sums.append(r_sum)
            attn_out = g4.rms_norm(r_sum, model.w(f"{p}.post_attention_norm.weight", override), model.norm_eps)

            a = x_q + attn_out
            f_in = g4.rms_norm(a, model.w(f"{p}.ffn_norm.weight", override), model.norm_eps)
            f_act = g4.gelu_exact(F.linear(f_in, model.w(f"{p}.ffn_gate.weight", override))) * F.linear(
                f_in, model.w(f"{p}.ffn_up.weight", override)
            )
            f_raw = F.linear(f_act, model.w(f"{p}.ffn_down.weight", override))
            ffn_out = g4.rms_norm(f_raw, model.w(f"{p}.post_ffw_norm.weight", override), model.norm_eps)

            b = a + ffn_out
            c = b + model.third(l, b, per_q[:, l], override)
            x_q = c * model.w(f"{p}.layer_output_scale.weight", override) if l < model.layers - 1 else c * scale34

        normed_f = g4.rms_norm(x_q, out_norm_w, model.norm_eps)[0]
        m_comp = torch.dot(normed_f, u_cap)
        m_comp.backward()

    with torch.no_grad():
        full_head_scores: list[list[float]] = []
        for l in range(model.layers):
            g_rs = raw_sums[l].grad[0]
            full_head_scores.append([
                float(torch.dot(raw_heads_q[l][hi], g_rs).item()) for hi in range(model.heads)
            ])
        out: dict[str, Any] = dict(
            pos=pos,
            m_comp=float(m_comp.detach().item()),
            full_head_scores=full_head_scores,
        )
        if capture_jacobian_factors:
            out["g_q"] = {l: q_projs[l].grad[0].detach().cpu().numpy().astype(np.float64) for l in active_layers}
            out["h_in"] = h_in_q
            out["g_o"] = {l: raw_sums[l].grad[0].detach().cpu().numpy().astype(np.float64) for l in active_layers}
            out["v_mix"] = v_mix_q
        if capture_raw_head_vecs:
            out["raw_head_vecs"] = {
                (l, hi): raw_heads_q[l][hi].cpu().numpy().astype(np.float64)
                for l in range(15, model.layers)
                for hi in range(model.heads)
            }
            out["g_rs_by_l"] = {
                l: raw_sums[l].grad[0].detach().cpu().numpy().astype(np.float64)
                for l in range(15, model.layers)
            }
            out["v_heads"] = v_heads_q
    del q_projs, raw_sums, raw_heads_q, k_pre, kv_full
    return out


def solve_block_jacobi_woodbury_step(
    wrong_factors: list[dict[str, Any]],
    deficits: np.ndarray,
    cov_pres: dict[str, np.ndarray],
    active_specs: list[tuple[str, str, int]],
    ridge_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Theorem `(u3)` Block-Jacobi Group-Trace-Balanced `15 x 15` All-Intact-Whitened Woodbury Solver.

    Separates `wq` and `wo` kernel matrices `(K_wq, K_wo)` and normalizes each active group by its
    own per-site trace unit `tau_group = tr(K_group) / N_W` (`1:1` group parity!), preventing `W_O`
    from starving `W_Q` `326:1`.
    """
    n_w = len(wrong_factors)
    fold0 = np.arange(0, n_w, 2, dtype=np.int64)
    fold1 = np.arange(1, n_w, 2, dtype=np.int64)

    g_by_t: dict[str, np.ndarray] = {}
    x_by_t: dict[str, np.ndarray] = {}
    for tname, kind, l in active_specs:
        if kind == "wq":
            g_by_t[tname] = np.stack([wf["g_q"][l] for wf in wrong_factors], axis=0)
            x_by_t[tname] = np.stack([wf["h_in"][l] for wf in wrong_factors], axis=0)
        else:
            g_by_t[tname] = np.stack([wf["g_o"][l] for wf in wrong_factors], axis=0)
            x_by_t[tname] = np.stack([wf["v_mix"][l] for wf in wrong_factors], axis=0)

    has_wq = any(kind == "wq" for _, kind, _ in active_specs)
    has_wo = any(kind == "wo" for _, kind, _ in active_specs)
    n_groups = int(has_wq) + int(has_wo)

    cv_records: list[dict[str, Any]] = []
    best_lam = ridge_grid[-1]
    best_cv_loss = float("inf")

    def _build_balanced_kernel(lam: float) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
        x_tilde_by_t: dict[str, np.ndarray] = {}
        k_by_kind = {
            "wq": np.zeros((n_w, n_w), dtype=np.float64),
            "wo": np.zeros((n_w, n_w), dtype=np.float64),
        }
        for tname, kind, _ in active_specs:
            sig = cov_pres[tname]
            d_in = sig.shape[0]
            scale_in = max(float(np.trace(sig)) / float(d_in), 1e-12)
            # Scale-free trace-balanced domain weight beta_pres = 1.0 + ridge lam:
            m_lam = sig + (lam * scale_in) * np.eye(d_in, dtype=np.float64)
            x_w = x_by_t[tname]
            x_tilde = np.linalg.solve(m_lam, x_w.T).T
            x_tilde_by_t[tname] = x_tilde
            g_w = g_by_t[tname]
            k_by_kind[kind] += (g_w @ g_w.T) * (x_w @ x_tilde.T)

        tau: dict[str, float] = {}
        k_bal = np.zeros((n_w, n_w), dtype=np.float64)
        for kind in ("wq", "wo"):
            tr_raw = float(np.trace(k_by_kind[kind])) / float(n_w)
            if tr_raw > 1e-18:
                tau[kind] = tr_raw
                k_bal += k_by_kind[kind] / tr_raw
            else:
                tau[kind] = 1.0
        return k_bal, x_tilde_by_t, tau

    for lam in ridge_grid:
        k_bal, _, tau = _build_balanced_kernel(lam)
        tr_bal = max(float(np.trace(k_bal)) / float(n_w), 1e-18)  # equals float(n_groups)
        beta_lam = lam * tr_bal
        cv_err_sq = 0.0
        for tr_idx, va_idx in ((fold0, fold1), (fold1, fold0)):
            n_tr = len(tr_idx)
            k_tr = k_bal[np.ix_(tr_idx, tr_idx)]
            r_tr = deficits[tr_idx]
            alpha_tr = np.linalg.solve((k_tr / float(n_tr)) + beta_lam * np.eye(n_tr), r_tr / float(n_tr))
            pred_va = k_bal[np.ix_(va_idx, tr_idx)] @ alpha_tr
            cv_err_sq += float(np.sum((pred_va - deficits[va_idx]) ** 2))
        cv_mse = cv_err_sq / float(n_w)
        cv_records.append(dict(
            lam=lam,
            raw_tau_wq=round(tau["wq"], 4),
            raw_tau_wo=round(tau["wo"], 4),
            wo_over_wq_ratio=round(tau["wo"] / max(tau["wq"], 1e-12), 2) if (has_wq and has_wo) else 1.0,
            cv_mse=round(cv_mse, 6),
        ))
        if cv_mse < best_cv_loss:
            best_cv_loss = cv_mse
            best_lam = lam

    k_best, x_tilde_best, tau_best = _build_balanced_kernel(best_lam)
    tr_best = max(float(np.trace(k_best)) / float(n_w), 1e-18)
    alpha_full = np.linalg.solve((k_best / float(n_w)) + (best_lam * tr_best) * np.eye(n_w), deficits / float(n_w))

    deltas_unit: dict[str, np.ndarray] = {}
    for tname, kind, _ in active_specs:
        g_w = g_by_t[tname]
        x_tilde = x_tilde_best[tname]
        # Scale by 1 / tau_best[kind] so J(Delta W) == K_bal @ alpha_full (exact Theorem u3 parity!):
        dw = ((g_w * (alpha_full[:, None] / tau_best[kind])).T) @ x_tilde
        deltas_unit[tname] = dw

    meta = dict(
        best_lam=best_lam,
        best_cv_mse=round(best_cv_loss, 6),
        n_groups=n_groups,
        raw_tau_wq=round(tau_best["wq"], 4),
        raw_tau_wo=round(tau_best["wo"], 4),
        cv_grid=cv_records,
        linear_fit_pred_fraction=round(float(np.mean((k_best @ alpha_full) / np.maximum(deficits, 1e-9))), 4),
    )
    return deltas_unit, meta


@torch.no_grad()
def evaluate_half0_nonlinear_objective(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    mu_clean_stock: float,
    clean_stock_vals: list[float],
    fric_stock_vals: list[float],
    ke_stock_vecs: list[torch.Tensor],
    override_gpu: dict[str, torch.Tensor] | None,
) -> dict[str, float]:
    """Evaluate exact 35-layer post-BF16 Half-0 nonlinear objective:
      `wrong_deficit_sq + clean_drift_sq + fric_drift_sq + ke_prefix_drift_sq`
    in 30 fast batched sequence forwards (3 positions `[pos_ke, pos_descent, pos_friction]` per sequence)."""
    w_vals, c_vals, f_vals = [], [], []
    ke_drifts_sq = []
    for idx_s, site in enumerate(half0_sites):
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        pos_list = [site["pos_ke"], site["pos_descent"]]
        if site["pos_friction"] is not None:
            pos_list.append(site["pos_friction"])
        z_multi = forward_terminal_normed_multi(model, full_seq, pos_list, out_norm_w, scale34, override_gpu)
        ke_diff = z_multi[0] - ke_stock_vecs[idx_s]
        # Normalized mean-square per coordinate * 1536 scale match:
        ke_drifts_sq.append(float(torch.mean(ke_diff * ke_diff).item()) * 16.0)
        val_d = float(torch.dot(z_multi[1], u_cap).item())
        if site["correct"]:
            c_vals.append(val_d)
        else:
            w_vals.append(val_d)
        if site["pos_friction"] is not None:
            f_vals.append(float(torch.dot(z_multi[2], u_cap).item()))

    w_def_sq = float(np.mean([max(0.0, mu_clean_stock - v) ** 2 for v in w_vals]))
    c_drift_sq = float(np.mean([(v - v0) ** 2 for v, v0 in zip(c_vals, clean_stock_vals)]))
    f_drift_sq = float(np.mean([(v - v0) ** 2 for v, v0 in zip(f_vals, fric_stock_vals)]))
    ke_drift_sq = float(np.mean(ke_drifts_sq))
    joint_obj = w_def_sq + c_drift_sq + f_drift_sq + ke_drift_sq
    return dict(
        wrong_deficit_sq=w_def_sq,
        clean_drift_sq=c_drift_sq,
        fric_drift_sq=f_drift_sq,
        ke_drift_sq=ke_drift_sq,
        joint_obj=joint_obj,
        wrong_mean_m_comp=float(np.mean(w_vals)),
        clean_mean_m_comp=float(np.mean(c_vals)),
        fric_mean_m_comp=float(np.mean(f_vals)),
        wrong_vals=w_vals,
    )


def run_relinearized_gauss_newton(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    bg8_docs: list[dict],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    active_specs: list[tuple[str, str, int]],
    cov_pres_init: dict[str, np.ndarray],
    *,
    init_arrays_f32: dict[str, np.ndarray] | None = None,
    scales: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
    arm_tag: str = "gn",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Open-ended Re-Linearized Multi-Step Gauss-Newton (`Theorems u3 & u4`, zero `max_passes` cap!):

    Iterates causal re-linearization (`Step 1, 2, ...`), recomputing 1-token causal 35-layer
    backpropagation at the current BF16-rounded weights and stopping naturally as soon as:
      - Every Half-0 Wrong site has closed inside Clean natural spread (`wrong_deficit_sq < clean_var`), OR
      - Post-BF16 nonlinear `joint_obj` fails to improve by at least `1%` of Stock deficit (`BF16 fixed point / plateau`).
    """
    # Stock immutable reference measurements on Half-0:
    clean_stock_vals, wrong_stock_vals, fric_stock_vals = [], [], []
    ke_stock_vecs: list[torch.Tensor] = []
    with torch.no_grad():
        for site in half0_sites:
            m = fit_members[site["member_idx"]]
            full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            pos_list = [site["pos_ke"], site["pos_descent"]]
            if site["pos_friction"] is not None:
                pos_list.append(site["pos_friction"])
            z_m = forward_terminal_normed_multi(model, full_seq, pos_list, out_norm_w, scale34, None)
            ke_stock_vecs.append(z_m[0].detach().clone())
            vd = float(torch.dot(z_m[1], u_cap).item())
            if site["correct"]:
                clean_stock_vals.append(vd)
            else:
                wrong_stock_vals.append(vd)
            if site["pos_friction"] is not None:
                fric_stock_vals.append(float(torch.dot(z_m[2], u_cap).item()))

    mu_clean_stock = float(np.mean(clean_stock_vals))
    clean_natural_var = float(np.var(clean_stock_vals))
    stock_wrong_def_sq = float(np.mean([max(0.0, mu_clean_stock - v) ** 2 for v in wrong_stock_vals]))

    cur_arrays: dict[str, np.ndarray] = {}
    if init_arrays_f32:
        for k, v in init_arrays_f32.items():
            _, dec = g4._bf16_round_u2_numpy(np.asarray(v, dtype=np.float32))
            cur_arrays[k] = dec
    for tname, _, _ in active_specs:
        if tname not in cur_arrays:
            cur_arrays[tname] = model.w(tname).detach().cpu().numpy().astype(np.float32).copy()

    def _to_gpu_override(arrs: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        return {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in arrs.items()}

    cur_eval = evaluate_half0_nonlinear_objective(
        model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
        mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs,
        _to_gpu_override(cur_arrays),
    )
    cur_obj = cur_eval["joint_obj"]
    step_logs: list[dict[str, Any]] = []
    active_layer_tuple = tuple(sorted({l for _, _, l in active_specs}))
    cov_pres = cov_pres_init

    step_idx = 0
    stop_reason = ""
    while True:
        step_idx += 1
        ovr = _to_gpu_override(cur_arrays)
        if step_idx > 1:
            # Refresh All-Intact covariance under updated upstream routing/queries:
            cov_pres, _, _ = accumulate_all_intact_covariances(
                model, fit_members, half0_sites, bg8_docs, layers=active_layer_tuple, override=ovr
            )

        wrong_traces = []
        for site in half0_sites:
            if site["correct"]:
                continue
            m = fit_members[site["member_idx"]]
            full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            tr_w = trace_full_circuit_backprop(
                model, full_seq, site["pos_descent"], u_cap, out_norm_w, scale34,
                active_layers=active_layer_tuple, override=ovr, capture_jacobian_factors=True,
            )
            wrong_traces.append(tr_w)

        deficits = np.array([max(0.0, mu_clean_stock - t["m_comp"]) for t in wrong_traces], dtype=np.float64)
        if float(np.mean(deficits ** 2)) <= clean_natural_var:
            stop_reason = "wrong_deficit_inside_clean_natural_spread"
            break

        deltas_unit, cv_meta = solve_block_jacobi_woodbury_step(wrong_traces, deficits, cov_pres, active_specs)

        best_step_obj = cur_obj
        best_sc = 0.0
        best_cand = cur_arrays
        best_trial_eval = cur_eval
        trials = []
        stock_np = {tname: model.w(tname).detach().cpu().numpy().astype(np.float64) for tname, _, _ in active_specs}

        for sc in scales:
            cand = dict(cur_arrays)
            rel_norms = []
            for tname, dw in deltas_unit.items():
                w_f32 = (cur_arrays[tname].astype(np.float64) + sc * dw).astype(np.float32)
                _, dec = g4._bf16_round_u2_numpy(w_f32)
                cand[tname] = dec
                rel_norms.append(float(np.linalg.norm(dec - stock_np[tname]) / max(np.linalg.norm(stock_np[tname]), 1e-12)))
            ev = evaluate_half0_nonlinear_objective(
                model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
                mu_clean_stock, clean_stock_vals, fric_stock_vals, ke_stock_vecs,
                _to_gpu_override(cand),
            )
            w_flipped = sum(1 for v in ev["wrong_vals"] if v > 0.5 * (mu_clean_stock + float(np.mean(wrong_stock_vals))))
            trials.append(dict(
                scale=sc,
                cum_median_rel_dw_pct=round(100.0 * float(np.median(rel_norms)), 4),
                wrong_deficit_sq=round(ev["wrong_deficit_sq"], 5),
                clean_drift_sq=round(ev["clean_drift_sq"], 5),
                fric_drift_sq=round(ev["fric_drift_sq"], 5),
                ke_drift_sq=round(ev["ke_drift_sq"], 5),
                joint_obj=round(ev["joint_obj"], 5),
                wrong_mean_m_comp=round(ev["wrong_mean_m_comp"], 4),
                wrong_past_midpoint_of_15=w_flipped,
            ))
            if ev["joint_obj"] < best_step_obj:
                best_step_obj = ev["joint_obj"]
                best_sc = sc
                best_cand = cand
                best_trial_eval = ev

        improv = cur_obj - best_step_obj
        step_logs.append(dict(
            gn_step=step_idx,
            cv=cv_meta,
            selected_scale=best_sc,
            prev_joint_obj=round(cur_obj, 5),
            new_joint_obj=round(best_step_obj, 5),
            wrong_deficit_sq=round(best_trial_eval["wrong_deficit_sq"], 5),
            clean_drift_sq=round(best_trial_eval["clean_drift_sq"], 5),
            fric_drift_sq=round(best_trial_eval["fric_drift_sq"], 5),
            ke_drift_sq=round(best_trial_eval["ke_drift_sq"], 5),
            wrong_mean_m_comp=round(best_trial_eval["wrong_mean_m_comp"], 4),
            trials=trials,
        ))
        print(
            f"  [{arm_tag} GN Step {step_idx}] lam={cv_meta['best_lam']} scale={best_sc} "
            f"joint_obj: {cur_obj:.3f} -> {best_step_obj:.3f} "
            f"(w_def={best_trial_eval['wrong_deficit_sq']:.3f}, c_dr={best_trial_eval['clean_drift_sq']:.4f}, "
            f"f_dr={best_trial_eval['fric_drift_sq']:.4f}, ke_dr={best_trial_eval['ke_drift_sq']:.4f}, "
            f"w_mean={best_trial_eval['wrong_mean_m_comp']:+.3f} vs clean={mu_clean_stock:+.3f})",
            flush=True,
        )

        if best_sc == 0.0 or improv < 0.005 * max(stock_wrong_def_sq, 1e-6):
            if best_sc > 0.0:
                cur_arrays = best_cand
                cur_obj = best_step_obj
                cur_eval = best_trial_eval
            stop_reason = "bf16_nonlinear_objective_converged"
            break

        cur_arrays = best_cand
        cur_obj = best_step_obj
        cur_eval = best_trial_eval
        if cur_eval["wrong_deficit_sq"] <= clean_natural_var:
            stop_reason = "wrong_deficit_inside_clean_natural_spread"
            break

    return cur_arrays, dict(
        stock_wrong_deficit_sq=round(stock_wrong_def_sq, 5),
        clean_stock_mean_m_comp=round(mu_clean_stock, 5),
        clean_natural_var=round(clean_natural_var, 5),
        final_joint_obj=round(cur_obj, 5),
        final_wrong_deficit_sq=round(cur_eval["wrong_deficit_sq"], 5),
        final_clean_drift_sq=round(cur_eval["clean_drift_sq"], 5),
        final_fric_drift_sq=round(cur_eval["fric_drift_sq"], 5),
        final_ke_drift_sq=round(cur_eval["ke_drift_sq"], 5),
        gn_steps_executed=len(step_logs),
        stop_reason=stop_reason,
        steps=step_logs,
    )


def solve_arm_v1_zero_and_retain_blocker_unblock(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    half0_sites: list[dict[str, Any]],
    head_cov_pres: dict[tuple[int, int], np.ndarray],
    u_cap: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    *,
    layers_scope: tuple[int, ...] = tuple(range(18, 27)),
    override: dict[str, torch.Tensor] | None = None,
    tag_prefix: str = "ArmV1",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Theorem `(u2)` + Peer `Retain = P + L(Y - JP)` vs `Zero = L Y` Comparison on Real Gemma 4 E2B:

    For top Half-0 full-circuit blocker & sign-inverting heads in `layers_scope`:
      * Constructs rank-1 output blocker removal `P_h = - u_{blk,h} (u_{blk,h}^T W_{O,h})` using
        simultaneous QR orthogonalization against `span(mu_clean_h, mu_fric_h)` (eliminating
        sequential two-projection leakage).
      * `Zero` extension (`Zero = L Y`, 0 outside Half-0 Wrong span `V_W`):
          `Delta W_{O,h}^{Zero} = (1/N_W (P_h V_W^T) V_W) (1/N_W V_W^T V_W + beta_h Sigma_intact + tau sigma_h I)^-1`
      * `Retain` extension (`Retain = P + L(Y - J P)`, retaining `P_h` on unobserved non-intact
        directions such as Narrative Tier C conservation tables & noun swaps while cancelling `P_h`
        across all ~10,000 intact `KE_i` / Clean / Friction / `requiredJ` / Prose-8 tokens!):
          `Delta W_{O,h}^{Retain} = (1/N_W (P_h V_W^T) V_W + tau sigma_h P_h) (1/N_W V_W^T V_W + beta_h Sigma_intact + tau sigma_h I)^-1`
    """
    clean_traces, wrong_traces, fric_traces = [], [], []
    ke_stock_vecs: list[torch.Tensor] = []
    for site in half0_sites:
        m = fit_members[site["member_idx"]]
        full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
        with torch.no_grad():
            z_ke = forward_terminal_normed_multi(model, full_seq, [site["pos_ke"]], out_norm_w, scale34, override)[0]
            ke_stock_vecs.append(z_ke.detach().clone())
        tr_d = trace_full_circuit_backprop(
            model, full_seq, site["pos_descent"], u_cap, out_norm_w, scale34,
            override=override, capture_jacobian_factors=False, capture_raw_head_vecs=True,
        )
        if site["correct"]:
            clean_traces.append(tr_d)
        else:
            wrong_traces.append(tr_d)
        if site["pos_friction"] is not None:
            tr_f = trace_full_circuit_backprop(
                model, full_seq, site["pos_friction"], u_cap, out_norm_w, scale34,
                override=override, capture_jacobian_factors=False, capture_raw_head_vecs=True,
            )
            fric_traces.append(tr_f)

    c_h = np.mean([t["full_head_scores"] for t in clean_traces], axis=0)
    w_h = np.mean([t["full_head_scores"] for t in wrong_traces], axis=0)
    f_h = np.mean([t["full_head_scores"] for t in fric_traces], axis=0)

    cand_heads = []
    for l in layers_scope:
        for hi in range(model.heads):
            wd, cd, fr = float(w_h[l, hi]), float(c_h[l, hi]), float(f_h[l, hi])
            b_score = (-wd) - max(0.0, -fr)
            if wd < -0.75 and b_score > 0.75:
                cand_heads.append(dict(
                    layer=l, head=hi, clean_full=round(cd, 4), wrong_full=round(wd, 4),
                    fric_full=round(fr, 4), blocker_score=round(b_score, 4),
                ))
    cand_heads.sort(key=lambda r: r["blocker_score"], reverse=True)
    chosen_heads = cand_heads[:7]
    print(f"  [{tag_prefix} Selected Half-0 Blocker Heads {min(layers_scope)}..{max(layers_scope)}]:", [(r["layer"], r["head"], r["wrong_full"], r["fric_full"]) for r in chosen_heads], flush=True)

    clean_base_vals = [t["m_comp"] for t in clean_traces]
    fric_base_vals = [t["m_comp"] for t in fric_traces]
    mu_clean_base = float(np.mean(clean_base_vals))

    by_l: dict[int, list[dict[str, Any]]] = {}
    for r in chosen_heads:
        by_l.setdefault(int(r["layer"]), []).append(r)

    # Precompute rank-1 simultaneous-QR orthogonalized proposal P_h for each chosen head:
    p_proposal_by_lh: dict[tuple[int, int], np.ndarray] = {}
    for l, h_list in by_l.items():
        tname = f"blk.{l}.attn_output.weight"
        wo_base = model.w(tname, override).detach().cpu().numpy().astype(np.float64)
        n_hd = model.head_width(l)
        for r in h_list:
            hi = int(r["head"])
            sl = slice(hi * n_hd, (hi + 1) * n_hd)
            mu_w_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in wrong_traces], axis=0)
            mu_c_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in clean_traces], axis=0)
            mu_f_v = np.mean([t["raw_head_vecs"][(l, hi)] for t in fric_traces], axis=0)
            d_raw = mu_w_v - mu_c_v
            # Simultaneous QR basis of span(mu_c_v, mu_f_v):
            ref_cols = [v for v in (mu_c_v, mu_f_v) if float(np.linalg.norm(v)) > 1e-12]
            if ref_cols:
                q_orth, _ = np.linalg.qr(np.column_stack(ref_cols))
                d_orth = d_raw - q_orth @ (q_orth.T @ d_raw)
            else:
                d_orth = d_raw
            dn = float(np.linalg.norm(d_orth))
            if dn > 1e-12:
                u_blk = d_orth / dn
                wo_sl = wo_base[:, sl]
                p_proposal_by_lh[(l, hi)] = -np.outer(u_blk, u_blk @ wo_sl)
            else:
                p_proposal_by_lh[(l, hi)] = np.zeros((model.width, n_hd), dtype=np.float64)

    def _select_extension(mode: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        best_obj = float("inf")
        best_cfg: dict[str, Any] = {}
        best_arrays: dict[str, np.ndarray] = {}
        base_dict = (
            {k: v.detach().cpu().numpy().astype(np.float32).copy() for k, v in override.items()}
            if override is not None else {}
        )

        for tau in (0.02, 0.05, 0.1, 0.25, 0.5):
            deltas_by_l: dict[int, np.ndarray] = {}
            retain_residual_norms = []
            for l, h_list in by_l.items():
                tname = f"blk.{l}.attn_output.weight"
                wo_base = model.w(tname, override).detach().cpu().numpy().astype(np.float64)
                dw_full = np.zeros_like(wo_base)
                n_hd = model.head_width(l)
                for r in h_list:
                    hi = int(r["head"])
                    sl = slice(hi * n_hd, (hi + 1) * n_hd)
                    p_h = p_proposal_by_lh[(l, hi)]
                    v_w = np.stack([t["v_heads"][(l, hi)] for t in wrong_traces], axis=0)  # (15, d_h)
                    sig_int = head_cov_pres[(l, hi)]
                    cov_w = (v_w.T @ v_w) / float(len(v_w))
                    tr_w = max(float(np.trace(cov_w)) / float(n_hd), 1e-12)
                    tr_int = max(float(np.trace(sig_int)) / float(n_hd), 1e-12)
                    beta_h = tr_w / tr_int
                    m_h = cov_w + beta_h * sig_int + (tau * tr_w) * np.eye(n_hd, dtype=np.float64)

                    if mode == "zero":
                        rhs = p_h @ cov_w
                    else:
                        # Retain = (P_h * cov_w + tau * tr_w * P_h) @ m_h^-1:
                        rhs = p_h @ (cov_w + (tau * tr_w) * np.eye(n_hd, dtype=np.float64))
                    dw_sl = np.linalg.solve(m_h.T, rhs.T).T
                    dw_full[:, sl] = dw_sl
                    if mode == "retain":
                        # Measure ||(I - L J) P_h||_F / ||P_h||_F diagnostic:
                        dw_zero = np.linalg.solve(m_h.T, (p_h @ cov_w).T).T
                        retain_residual_norms.append(
                            float(np.linalg.norm(dw_sl - dw_zero) / max(np.linalg.norm(p_h), 1e-12))
                        )
                deltas_by_l[l] = dw_full

            sc_grid = (0.75, 1.0, 1.25, 1.5) if mode == "retain" else (0.5, 1.0, 1.5, 2.0)
            for sc in sc_grid:
                cand_f32 = dict(base_dict)
                ovr_gpu = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in cand_f32.items()}
                for l, dw_l in deltas_by_l.items():
                    tname = f"blk.{l}.attn_output.weight"
                    w0 = model.w(tname, override).detach().cpu().numpy().astype(np.float64)
                    _, dec = g4._bf16_round_u2_numpy((w0 + sc * dw_l).astype(np.float32))
                    cand_f32[tname] = dec
                    ovr_gpu[tname] = torch.from_numpy(dec).to(device=model.device, dtype=torch.float32)

                ev = evaluate_half0_nonlinear_objective(
                    model, fit_members, half0_sites, u_cap, out_norm_w, scale34,
                    mu_clean_base, clean_base_vals, fric_base_vals, ke_stock_vecs, ovr_gpu,
                )
                if ev["joint_obj"] < best_obj:
                    best_obj = ev["joint_obj"]
                    best_arrays = cand_f32
                    best_cfg = dict(
                        mode=mode,
                        tau=tau,
                        scale=sc,
                        joint_obj=round(ev["joint_obj"], 5),
                        wrong_deficit_sq=round(ev["wrong_deficit_sq"], 5),
                        clean_drift_sq=round(ev["clean_drift_sq"], 5),
                        fric_drift_sq=round(ev["fric_drift_sq"], 5),
                        ke_drift_sq=round(ev["ke_drift_sq"], 5),
                        wrong_mean_m_comp=round(ev["wrong_mean_m_comp"], 4),
                        median_unobserved_retain_share=(
                            round(float(np.median(retain_residual_norms)), 4) if retain_residual_norms else 0.0
                        ),
                    )
        print(f"  [{tag_prefix} {mode.upper()}] {best_cfg}", flush=True)
        return best_arrays, best_cfg

    zero_arrays, zero_cfg = _select_extension("zero")
    retain_arrays, retain_cfg = _select_extension("retain")
    return zero_arrays, retain_arrays, dict(chosen_heads=chosen_heads, zero=zero_cfg, retain=retain_cfg)


@torch.no_grad()
def solve_pure_stock_13to19_zero_dz_tube(
    model: g4.Gemma4TraceModel,
    fit_members: list[dict],
    cov_pres: dict[str, np.ndarray],
    ridge_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """100% Zero-Token Causal `13a -> 19a` `attn_output.weight` Convex-Hull + LOO Tube Solver
    directly on pure Stock (`0` FFNs, `0` `0..12`), using exact `D_in x D_in` All-Intact
    `stock_zero_deadzone` whitening!"""
    # Load frozen Stock Half-0 70-merge turns/gains & run 100% zero-token Emergent localization:
    idx_doc = json.loads((STOCK_H0_BASELINE / "index.json").read_text())
    member_by_id = {m["id"]: m for m in fit_members}
    ordered_members = [member_by_id[mid] for mid in idx_doc["members"]]

    step_counts = [len(m["recorded"]) for m in ordered_members]
    correct_mask = np.array([bool(m["correct"]) for m in ordered_members], dtype=bool)
    n_merges = len(idx_doc["matrices"])
    total_rows = int(idx_doc["matrices"][0]["rows"])

    # Extract response-only rows `[q : q + steps]` for each member across all 70 merges:
    resp_slices: list[tuple[int, int]] = []
    off = 0
    for m in ordered_members:
        q = len(m["tokens"]) - 1
        st = len(m["recorded"])
        resp_slices.append((off + q, off + q + st))
        off += q + st
    assert off == total_rows, f"Row mismatch {off} != {total_rows}"

    n_resp = sum(step_counts)
    turns_70 = np.empty((n_resp, n_merges, model.width), dtype=np.float32)
    gains_early: dict[int, np.ndarray] = {}
    for k_idx, m_info in enumerate(idx_doc["matrices"]):
        kind_s = m_info["kind"]
        l_idx = int(m_info["layer"])
        tf = np.fromfile(STOCK_H0_BASELINE / f"turn-{kind_s}-{l_idx}.f32", dtype=np.float32).reshape(total_rows, model.width)
        cur = 0
        for s0, s1 in resp_slices:
            turns_70[cur : cur + (s1 - s0), k_idx, :] = tf[s0:s1]
            cur += (s1 - s0)
        if kind_s == "attention" and l_idx in EARLY_ROUTING_LAYERS:
            gf = np.fromfile(STOCK_H0_BASELINE / f"gain-{kind_s}-{l_idx}.f32", dtype=np.float32)
            g_resp = np.empty(n_resp, dtype=np.float32)
            cur = 0
            for s0, s1 in resp_slices:
                g_resp[cur : cur + (s1 - s0)] = gf[s0:s1]
                cur += (s1 - s0)
            gains_early[l_idx] = g_resp

    loc = iopath.localize_cohort_steps(turns_70, step_counts, correct_mask, device=model.device)
    gamma = loc["gamma"]
    donors = loc["donor_global_rows"]
    offsets = loc["offsets"]
    w_m = loc["w_m"]
    c_m = loc["c_m"]

    # Map active steps (`gamma > 0`, 266 steps across 15 Wrong traces):
    active_rows = np.where(gamma > 0.0)[0]
    row_to_wfold = np.zeros(len(active_rows), dtype=np.int64)
    for ai, r_glob in enumerate(active_rows):
        for w_ord, wi in enumerate(w_m):
            if offsets[wi][0] <= r_glob < offsets[wi][1]:
                row_to_wfold[ai] = w_ord % 2
                break

    ovr_gpu: dict[str, torch.Tensor] = {}
    out_arrays: dict[str, np.ndarray] = {}
    layer_meta: list[dict[str, Any]] = []
    sqrt_d = math.sqrt(float(model.width))

    for l in EARLY_ROUTING_LAYERS:
        k_pos = 2 * l  # attention merge index in 70-merge sequence
        tname = f"blk.{l}.attn_output.weight"
        wo_stock = model.w(tname).detach().cpu().numpy().astype(np.float64)
        post_w = model.w(f"blk.{l}.post_attention_norm.weight").detach()
        d_in = wo_stock.shape[1]

        # Stock Clean post-attention (T_k, L_k) manifold observable `[N_resp, 1537]`:
        c_turns_l = torch.as_tensor(turns_70[:, k_pos, :], device=model.device, dtype=torch.float32)
        c_gains_l = torch.as_tensor(gains_early[l], device=model.device, dtype=torch.float32)[:, None]
        c_tl_all = torch.cat([c_turns_l, c_gains_l], dim=-1)

        # Compute live Wrong entering `x_l`, `v_mix`, `raw_sum`, and post-attention `a_live` at active steps
        # under current causal `13..l-1` edits:
        v_act_list = []
        delta_raw_list = []
        w_weights = []

        for w_ord, wi in enumerate(w_m):
            sw, ew = offsets[wi]
            rel_act = [r - sw for r in range(sw, ew) if gamma[r] > 0.0]
            if not rel_act:
                continue
            glob_act = [sw + r for r in rel_act]
            m = ordered_members[wi]
            q_off = len(m["tokens"]) - 1
            seq_positions = [q_off + r for r in rel_act]
            max_p = max(seq_positions)
            full_seq = ([int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]])[: max_p + 1]
            length = len(full_seq)
            pos_t = torch.tensor(seq_positions, dtype=torch.long, device=model.device)

            x = model.rows("token_embd.weight", full_seq, ovr_gpu) * sqrt_d
            per = model.per_layer_input(x, full_seq, ovr_gpu)
            cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for ll in range(l + 1):
                if ll < model.keys_from:
                    cache[ll] = model.keys(ll, x, length, ovr_gpu)
                kk, vv = cache[model.keys_of(ll)]
                if ll < l:
                    aa = x + model.attention(ll, x, length, kk, vv, ovr_gpu)
                    bb = aa + model.feed_forward(ll, aa, ovr_gpu)
                    cc = bb + model.third(ll, bb, per[:, ll], ovr_gpu)
                    x = cc * model.w(f"blk.{ll}.layer_output_scale.weight", ovr_gpu)
                else:
                    p = f"blk.{ll}"
                    n_hd = model.head_width(ll)
                    cos, sin = model.rotation(ll, length)
                    h = g4.rms_norm(x, model.w(f"{p}.attn_norm.weight", ovr_gpu), model.norm_eps)
                    qp = F.linear(h, model.w(f"{p}.attn_q.weight", ovr_gpu)).view(length, model.heads, n_hd)
                    qq = g4.apply_rope(
                        g4.rms_norm(qp, model.w(f"{p}.attn_q_norm.weight", ovr_gpu), model.norm_eps),
                        cos[:, None, :], sin[:, None, :],
                    )
                    sc_m = torch.einsum("thd,sd->hts", qq, kk).masked_fill(
                        model.causal_mask(ll, length)[None, :, :], float("-inf")
                    )
                    pr = torch.softmax(sc_m, dim=-1)
                    vm = torch.einsum("hts,sd->thd", pr, vv).reshape(length, model.heads * n_hd)
                    vm_sel = vm.index_select(0, pos_t)
                    x_sel = x.index_select(0, pos_t)
                    rs_sel = F.linear(vm_sel, model.w(tname, ovr_gpu))
                    a_sel = x_sel + g4.rms_norm(rs_sel, post_w, model.norm_eps)

                    # Exact live (T_sel, L_sel) observable projected onto Clean donor (T, L) convex hull + LOO ball:
                    x_norm = torch.linalg.vector_norm(x_sel, dim=-1, keepdim=True).clamp_min(1e-12)
                    a_norm = torch.linalg.vector_norm(a_sel, dim=-1, keepdim=True).clamp_min(1e-12)
                    x_hat = x_sel / x_norm
                    a_hat = a_sel / a_norm
                    z_sel = torch.cat([a_hat - x_hat, torch.log(a_norm) - torch.log(x_norm)], dim=-1)

                    d_rows = torch.as_tensor(donors[glob_act], device=model.device, dtype=torch.long)  # [B, 15]
                    don_tl = c_tl_all[d_rows]  # [B, 15, 1537]
                    b_sz, n_don, _ = don_tl.shape
                    w_hull = torch.full((b_sz, n_don), 1.0 / float(n_don), device=model.device, dtype=torch.float32)
                    proj_tl = torch.einsum("bn,bnd->bd", w_hull, don_tl)
                    for _ in range(25):
                        diff = proj_tl[:, None, :] - z_sel[:, None, :]
                        grad_w = (diff * don_tl).sum(-1)
                        best_j = torch.argmin(grad_w, dim=1)
                        e_j = F.one_hot(best_j, num_classes=n_don).float()
                        d_vec = don_tl[torch.arange(b_sz, device=model.device), best_j] - proj_tl
                        num = ((proj_tl - z_sel) * (-d_vec)).sum(-1)
                        den = (d_vec * d_vec).sum(-1).clamp_min(1e-12)
                        step_fw = (num / den).clamp(0.0, 1.0)[:, None]
                        w_hull = (1.0 - step_fw) * w_hull + step_fw * e_j
                        proj_tl = torch.einsum("bn,bnd->bd", w_hull, don_tl)

                    dmat = torch.cdist(don_tl, don_tl) + torch.eye(n_don, device=model.device)[None, :, :] * 1e9
                    r_loo = dmat.min(dim=-1).values.median(dim=-1).values  # [B]
                    gap_tl = proj_tl - z_sel
                    gap_norm = torch.linalg.vector_norm(gap_tl, dim=-1).clamp_min(1e-12)
                    shrink_tube = ((gap_norm - r_loo).clamp_min(0.0) / gap_norm)[:, None]
                    dz_target = shrink_tube * gap_tl  # zero inside LOO tube!
                    dt_target = dz_target[:, : model.width]
                    dl_target = dz_target[:, model.width :]

                    # Exact tangent pullback (dT, dL) -> da_target and Moore-Penrose J_rms_norm^+ pseudoinverse:
                    dt_perp = dt_target - (dt_target * a_hat).sum(-1, keepdim=True) * a_hat
                    da_target = a_norm * (dt_perp + dl_target * a_hat)
                    rms_rs = torch.sqrt(rs_sel.pow(2).mean(-1, keepdim=True) + model.norm_eps)
                    y_unit = rs_sel / rms_rs
                    pw_scale = post_w[None, :].abs().clamp_min(0.1) * torch.sign(post_w[None, :] + 1e-12)
                    dy_raw = da_target / pw_scale
                    dy_perp = dy_raw - ((y_unit * dy_raw).sum(-1, keepdim=True) / float(model.width)) * y_unit
                    drs_target = rms_rs * dy_perp

                    v_act_list.append(vm_sel.cpu().numpy().astype(np.float64))
                    delta_raw_list.append(drs_target.cpu().numpy().astype(np.float64))
                    w_weights.append(gamma[glob_act])

        v_all = np.concatenate(v_act_list, axis=0)      # (266, D_in)
        dr_all = np.concatenate(delta_raw_list, axis=0) # (266, 1536)
        gw_all = np.concatenate(w_weights, axis=0)      # (266,)

        sig_int = cov_pres[tname]
        tr_w = max(float(np.trace((v_all.T * gw_all) @ v_all / max(np.sum(gw_all), 1e-9))) / float(d_in), 1e-12)
        tr_int = max(float(np.trace(sig_int)) / float(d_in), 1e-12)
        beta_int = tr_w / tr_int

        f0 = row_to_wfold == 0
        f1 = ~f0
        best_lam = ridge_grid[-1]
        best_cv = float("inf")
        for lam in ridge_grid:
            cv_err = 0.0
            for tr_m, va_m in ((f0, f1), (f1, f0)):
                vt = v_all[tr_m]
                dt = dr_all[tr_m]
                wt = gw_all[tr_m]
                ws = max(float(np.sum(wt)), 1e-9)
                g_tr = ((vt.T * wt) @ vt) / ws + beta_int * sig_int + (lam * tr_w) * np.eye(d_in)
                rhs_tr = ((dt.T * wt) @ vt) / ws
                dw_tr = np.linalg.solve(g_tr.T, rhs_tr.T).T
                pred_va = v_all[va_m] @ dw_tr.T
                wv = gw_all[va_m]
                cv_err += float(np.sum(wv[:, None] * ((pred_va - dr_all[va_m]) ** 2))) / max(float(np.sum(wv)), 1e-9)
            if cv_err < best_cv:
                best_cv = cv_err
                best_lam = lam

        ws_full = max(float(np.sum(gw_all)), 1e-9)
        g_full = ((v_all.T * gw_all) @ v_all) / ws_full + beta_int * sig_int + (best_lam * tr_w) * np.eye(d_in)
        rhs_full = ((dr_all.T * gw_all) @ v_all) / ws_full
        dw_best = np.linalg.solve(g_full.T, rhs_full.T).T

        _, dec = g4._bf16_round_u2_numpy((wo_stock + dw_best).astype(np.float32))
        rel_pct = 100.0 * float(np.linalg.norm(dec - wo_stock) / max(np.linalg.norm(wo_stock), 1e-12))
        out_arrays[tname] = dec
        ovr_gpu[tname] = torch.from_numpy(dec).to(device=model.device, dtype=torch.float32)
        layer_meta.append(dict(layer=l, tensor=tname, best_lam=best_lam, cv_err=round(best_cv, 5), rel_dw_pct=round(rel_pct, 4)))
        print(f"  [Arm V4 Stage-1 13..19 Zero-DZ Tube] {tname}: lam={best_lam} rel_dW={rel_pct:.4f}%", flush=True)

    return out_arrays, layer_meta


def patch_scratch_gguf(
    scratch_gguf: Path,
    entries_by_name: dict[str, g4.TensorEntry],
    custom_arrays_f32: dict[str, np.ndarray],
    prev_touched: set[str],
) -> set[str]:
    """Reset `prev_touched` tensors in `scratch_gguf` back to `ORIGINAL_MODEL`, then install
    `custom_arrays_f32` BF16-rounded arrays in-place (<0.3s)."""
    fd_orig = os.open(ORIGINAL_MODEL, os.O_RDONLY)
    fd_dst = os.open(scratch_gguf, os.O_RDWR)
    new_touched: set[str] = set()
    try:
        to_reset = prev_touched - set(custom_arrays_f32.keys())
        for tname in sorted(to_reset):
            e = entries_by_name[tname]
            orig_raw = os.pread(fd_orig, e.nbytes, e.offset_bytes)
            cur_raw = os.pread(fd_dst, e.nbytes, e.offset_bytes)
            g4._write_changed_pages(fd_dst, e.offset_bytes, cur_raw, orig_raw)

        for tname, arr32 in sorted(custom_arrays_f32.items()):
            e = entries_by_name[tname]
            assert e.native_type == "bf16", e.native_type
            u2, _ = g4._bf16_round_u2_numpy(np.ascontiguousarray(arr32, dtype=np.float32))
            raw_bytes = u2.tobytes(order="C")
            cur_raw = os.pread(fd_dst, e.nbytes, e.offset_bytes)
            g4._write_changed_pages(fd_dst, e.offset_bytes, cur_raw, raw_bytes)
            new_touched.add(tname)
        os.fsync(fd_dst)
    finally:
        os.close(fd_orig)
        os.close(fd_dst)
    return new_touched


def evaluate_gguf_on_150_panel(
    out_dir: Path,
    model_path: Path,
    arm_name: str,
    unseen_h1_cases: list[dict],
    cross90_cases: list[dict],
    ord30_cases: list[dict],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run native greedy generation across 30 Unseen Clean-60-v2 H1 + 90 Cross-Domain + 30 Ordinary = 150 prompts."""
    h1_tagged = [dict(id=f"c60h1__{c['id']}", prompt=c["prompt"], max_tokens=768) for c in unseen_h1_cases]
    ord_tagged = [dict(id=f"ord30__{c['id']}", prompt=c["prompt"], max_tokens=int(c.get("max_tokens", 384))) for c in ord30_cases]
    all_cases = h1_tagged + cross90_cases + ord_tagged
    rdir, dt = run_observe_plain(out_dir, model_path, all_cases, f"panel150-{arm_name}")

    h1_texts: dict[str, str] = {}
    cross90_arm_cases: dict[str, dict[str, Any]] = {}
    ord30_arm_cases: dict[str, dict[str, Any]] = {}

    for c in unseen_h1_cases:
        rj = json.loads((rdir / f"c60h1__{c['id']}" / "result.json").read_text())
        h1_texts[c["id"]] = rj["content"]
    for c in cross90_cases:
        cid = c["id"]
        rj = json.loads((rdir / cid / "result.json").read_text())
        cross90_arm_cases[cid] = dict(
            content=rj["content"],
            ended=bool(rj.get("ended", not rj.get("stopped_limit", False))),
            stopped_limit=bool(rj.get("stopped_limit", False)),
            steps=len(rj.get("steps", [])),
        )
    for c in ord30_cases:
        cid = c["id"]
        rj = json.loads((rdir / f"ord30__{cid}" / "result.json").read_text())
        ord30_arm_cases[cid] = dict(
            content=rj["content"],
            ended=bool(rj.get("ended", not rj.get("stopped_limit", False))),
            stopped_limit=bool(rj.get("stopped_limit", False)),
            steps=len(rj.get("steps", [])),
        )
    cleanup_temp(out_dir, f"panel150-{arm_name}")

    h1_exact = h1_avail_ok = h1_req_ok = h1_vd_ok = 0
    h1_climb_add = h1_sub_err = h1_req_dpr = h1_ke_corrupt = 0
    h1_misses = []
    for c in unseen_h1_cases:
        cid = c["id"]
        g = classify_clean60_case(h1_texts[cid], c["expected"])
        h1_exact += int(g["complete_ok"])
        h1_avail_ok += int(g["avail_ok"])
        h1_req_ok += int(g["req_ok"])
        h1_vd_ok += int(g["verdict_ok"])
        h1_climb_add += int(g["climb_add"])
        h1_sub_err += int(g["sub_err"])
        h1_req_dpr += int(g["req_drop_plus_rise"])
        h1_ke_corrupt += int(g["ke_corrupt"])
        if not g["complete_ok"]:
            h1_misses.append(dict(id=cid, cohort_correct=c["cohort_correct"], expected=c["expected"], grade=g))

    h1_summary = dict(
        arm=arm_name,
        elapsed_s=dt,
        clean60_unseen_h1=dict(
            exact=h1_exact,
            avail_ok=h1_avail_ok,
            req_ok=h1_req_ok,
            verdict_ok=h1_vd_ok,
            total=len(unseen_h1_cases),
            sub_err=h1_sub_err,
            req_drop_plus_rise=h1_req_dpr,
            climb_add=h1_climb_add,
            ke_corrupt=h1_ke_corrupt,
            misses=h1_misses,
        ),
    )
    print(
        f"  [{arm_name}] Clean60-H1={h1_exact}/30 (avail={h1_avail_ok}/30, req={h1_req_ok}/30, "
        f"sub={h1_sub_err}, req_dpr={h1_req_dpr}, clb={h1_climb_add}, ke={h1_ke_corrupt}) + 90 Cross + 30 Ord [{dt}s]",
        flush=True,
    )
    return h1_summary, {"elapsed_s": dt, "cases": cross90_arm_cases}, {"elapsed_s": dt, "cases": ord30_arm_cases}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/v_subspace_out")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    tensors = json.loads(TENSORS.read_text(encoding="utf-8"))
    architecture = json.loads(ARCH.read_text(encoding="utf-8"))
    decl_ref = json.loads(
        (ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz/declaration.json").read_text(encoding="utf-8")
    )
    members, _ = exp.load_cohort(decl_ref)
    fit_members, unseen_members = exp.split_halves(members)

    cohort_raw = json.loads(COHORT.read_text(encoding="utf-8"))
    cohort_rows = cohort_raw["selected_60"] if isinstance(cohort_raw, dict) else cohort_raw
    cohort_by_id = {r["id"]: r for r in cohort_rows}
    unseen_h1_cases = [
        dict(
            id=m["id"],
            cohort_correct=bool(m["correct"]),
            prompt=cohort_by_id[m["id"]]["prompt"],
            max_tokens=768,
            expected={
                **cohort_by_id[m["id"]]["expected"],
                "descentGainJ": 10.0 * float(cohort_by_id[m["id"]]["parameters"]["m"]) * float(cohort_by_id[m["id"]]["parameters"]["drop"]),
            },
        )
        for m in unseen_members
    ]
    cross90_cases = json.loads((SHARED_DIR / "cross90_cases.json").read_text(encoding="utf-8"))
    ord30_cases = json.loads((SHARED_DIR / "ord30_cases.json").read_text(encoding="utf-8"))
    bg8_docs = json.loads(BG_ANCHOR_8.read_text(encoding="utf-8"))

    tok_plus, tok_minus, half0_sites = find_half0_sites(fit_members)
    tok_set = {tok_plus, tok_minus}
    for m in fit_members:
        tok_set.update(int(t) for t in m["tokens"])
        tok_set.update(int(t) for t in m["recorded"])
    for bg in bg8_docs:
        tok_set.update(int(t) for t in bg["tokens"])
        tok_set.update(int(t) for t in bg["recorded"])

    print("[Step 1/5] Loading Stock Gemma 4 E2B BF16 & accumulating ~10,000-step All-Intact V-Subspace Covariances (13..26)...", flush=True)
    model = g4.Gemma4TraceModel(ORIGINAL_MODEL, tensors, architecture, sorted(tok_set), device="cuda", resident_on_device=True)
    out_norm_arr = g4._decode_gguf_tensor(model.model_path, model.entry_by_name["output_norm.weight"])
    out_norm_w = torch.from_numpy(out_norm_arr).to(device=model.device, dtype=torch.float32)
    scale34_name = f"blk.{model.layers - 1}.layer_output_scale.weight"
    scale34 = (
        float(g4._decode_gguf_tensor(model.model_path, model.entry_by_name[scale34_name])[0])
        if scale34_name in model.entry_by_name
        else 1.0
    )
    w_logit_diff = (model.rows("token_embd.weight", [tok_plus])[0] - model.rows("token_embd.weight", [tok_minus])[0]).detach().clone()
    u_cap = (w_logit_diff / torch.linalg.vector_norm(w_logit_diff).clamp_min(1e-12)).detach()

    cov_pres_init, head_cov_pres, intact_counts = accumulate_all_intact_covariances(
        model, fit_members, half0_sites, bg8_docs, layers=ACTIVE_LAYERS, override=None
    )
    print(f"  [All-Intact V-Covariance] Token counts: {intact_counts} (total={sum(intact_counts.values())} >> D_in)", flush=True)

    print("\n[Step 2/5] Solving Arm V1a (Zero-Extension) & Arm V1b (Retain-Extension) Pure-Stock Blocker Removal (18..26 W_O, 0 W_Q, 0 FFN)...", flush=True)
    arm_v1a_zero_arrays, arm_v1b_retain_arrays, arm_v1_meta = solve_arm_v1_zero_and_retain_blocker_unblock(
        model, fit_members, half0_sites, head_cov_pres, u_cap, out_norm_w, scale34,
        layers_scope=tuple(range(18, 27)), override=None, tag_prefix="ArmV1",
    )

    print("\n[Step 3/5] Solving Arm V2 (Pure Stock + Re-Linearized Receiver W_Q-Only 13..26, 0 W_O, 0 FFN) & Arm V3 (Block-Jacobi 1:1 Joint W_Q + W_O 13..26, 0 FFN)...", flush=True)
    wq_13to26_specs = [(f"blk.{l}.attn_q.weight", "wq", l) for l in ACTIVE_LAYERS]
    joint_13to26_specs = wq_13to26_specs + [(f"blk.{l}.attn_output.weight", "wo", l) for l in ACTIVE_LAYERS]

    arm_v2_arrays, arm_v2_meta = run_relinearized_gauss_newton(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        wq_13to26_specs, cov_pres_init, arm_tag="ArmV2_WQ13to26",
    )
    arm_v3_arrays, arm_v3_meta = run_relinearized_gauss_newton(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        joint_13to26_specs, cov_pres_init, arm_tag="ArmV3_BlockJacobi_WQ_WO_13to26",
    )

    print("\n[Step 4/5] Solving Arm V4a (O-Only: Pure-Stock 13..19 O Zero-DZ Tube + Retain 20..26 W_O Unblock, 0 W_Q, 0 FFN) & Arm V4b (+ Residual Re-Linearized 13..26 W_Q, 0 FFN)...", flush=True)
    early_13to19_arrays, early_13to19_meta = solve_pure_stock_13to19_zero_dz_tube(
        model, fit_members, cov_pres_init
    )
    ovr_13to19 = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in early_13to19_arrays.items()}
    _, cov_20to26_after_13to19, _ = accumulate_all_intact_covariances(
        model, fit_members, half0_sites, bg8_docs, layers=LATE_UNBLOCK_LAYERS, override=ovr_13to19
    )
    _, arm_v4a_o_only_arrays, arm_v4a_unblock_meta = solve_arm_v1_zero_and_retain_blocker_unblock(
        model, fit_members, half0_sites, cov_20to26_after_13to19, u_cap, out_norm_w, scale34,
        layers_scope=LATE_UNBLOCK_LAYERS, override=ovr_13to19, tag_prefix="ArmV4a_Late20to26O",
    )
    ovr_v4a = {k: torch.from_numpy(v).to(device=model.device, dtype=torch.float32) for k, v in arm_v4a_o_only_arrays.items()}
    cov_wq_after_v4a, _, _ = accumulate_all_intact_covariances(
        model, fit_members, half0_sites, bg8_docs, layers=ACTIVE_LAYERS, override=ovr_v4a
    )
    arm_v4b_arrays, arm_v4b_wq_meta = run_relinearized_gauss_newton(
        model, fit_members, half0_sites, bg8_docs, u_cap, out_norm_w, scale34,
        wq_13to26_specs, cov_wq_after_v4a, init_arrays_f32=arm_v4a_o_only_arrays, arm_tag="ArmV4b_Residual_WQ13to26_over_V4a",
    )

    # Verify Theorem (u5) scope discipline across all 6 arms (`0` FFNs, `0` 0..12, `0` 27..34):
    for aname, adict in (
        ("V1a", arm_v1a_zero_arrays),
        ("V1b", arm_v1b_retain_arrays),
        ("V2", arm_v2_arrays),
        ("V3", arm_v3_arrays),
        ("V4a", arm_v4a_o_only_arrays),
        ("V4b", arm_v4b_arrays),
    ):
        for tn in adict:
            parts = tn.split(".")
            assert parts[0] == "blk" and 13 <= int(parts[1]) <= 26 and parts[2] in ("attn_q", "attn_output"), (
                f"Scope breach in {aname}: {tn}"
            )

    entries_by_name = dict(model.entry_by_name)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("\n[Step 5/5] Evaluating Same-Card Stock + 6 Zero-FFN Arms (V1a, V1b, V2, V3, V4a, V4b) on 150-Prompt Unseen & Collateral Battery...", flush=True)
    scratch_gguf = Path("/workspace/scratch_v_subspace.gguf")
    shutil.copy2(ORIGINAL_MODEL, scratch_gguf)
    touched: set[str] = set()

    arm_clean60_h1: dict[str, Any] = {}
    cross90_arms: dict[str, Any] = {}
    ord30_arms: dict[str, Any] = {}

    try:
        SAMECARD_CACHE.mkdir(parents=True, exist_ok=True)
        sc_cache_file = SAMECARD_CACHE / "samecard_stock_150.json"
        if sc_cache_file.is_file():
            sc_doc = json.loads(sc_cache_file.read_text())
            arm_clean60_h1["samecard_stock"] = sc_doc["clean60_h1"]
            cross90_arms["samecard_stock"] = sc_doc["cross90"]
            ord30_arms["samecard_stock"] = sc_doc["ord30"]
            print("  [samecard_stock] Loaded cached same-card Stock 150-prompt baseline.", flush=True)
        else:
            h1_s, c90_s, ord_s = evaluate_gguf_on_150_panel(
                out_dir, ORIGINAL_MODEL, "samecard_stock", unseen_h1_cases, cross90_cases, ord30_cases
            )
            arm_clean60_h1["samecard_stock"] = h1_s
            cross90_arms["samecard_stock"] = c90_s
            ord30_arms["samecard_stock"] = ord_s
            save(sc_cache_file, dict(clean60_h1=h1_s, cross90=c90_s, ord30=ord_s))

        for arm_name, arr_dict in (
            ("armV1a_pureStock_ZeroExt_blocker_unblock_18to26WO", arm_v1a_zero_arrays),
            ("armV1b_pureStock_RetainExt_blocker_unblock_18to26WO", arm_v1b_retain_arrays),
            ("armV2_pureStock_relinearized_WQ_13to26_zeroWO_zeroFFN", arm_v2_arrays),
            ("armV3_pureStock_blockJacobi_relinearized_WQ_WO_13to26", arm_v3_arrays),
            ("armV4a_O_Only_Tube13to19O_plus_Retain20to26O_zeroWQ_zeroFFN", arm_v4a_o_only_arrays),
            ("armV4b_Tube13to19O_Retain20to26O_plus_residual_WQ13to26_zeroFFN", arm_v4b_arrays),
        ):
            touched = patch_scratch_gguf(scratch_gguf, entries_by_name, arr_dict, touched)
            with ORIGINAL_MODEL.open("rb") as f0, scratch_gguf.open("rb") as f1:
                e0a = entries_by_name["blk.0.attn_output.weight"]
                f0.seek(e0a.offset_bytes)
                f1.seek(e0a.offset_bytes)
                assert f0.read(e0a.nbytes) == f1.read(e0a.nbytes), f"0a drift in {arm_name}!"
            h1_r, c90_r, ord_r = evaluate_gguf_on_150_panel(
                out_dir, scratch_gguf, arm_name, unseen_h1_cases, cross90_cases, ord30_cases
            )
            arm_clean60_h1[arm_name] = h1_r
            cross90_arms[arm_name] = c90_r
            ord30_arms[arm_name] = ord_r
    finally:
        scratch_gguf.unlink(missing_ok=True)

    for fn, adict in (
        ("armV1a_Zero_18to26WO.npz", arm_v1a_zero_arrays),
        ("armV1b_Retain_18to26WO.npz", arm_v1b_retain_arrays),
        ("armV2_13to26WQ.npz", arm_v2_arrays),
        ("armV3_13to26WQ_WO.npz", arm_v3_arrays),
        ("armV4a_O_Only_13to26WO.npz", arm_v4a_o_only_arrays),
        ("armV4b_O_plus_residual_WQ13to26.npz", arm_v4b_arrays),
    ):
        u2_dict = {k: g4._bf16_round_u2_numpy(v)[0] for k, v in adict.items()}
        np.savez_compressed(out_dir / fn, **u2_dict)

    summary = dict(
        total_seconds=round(time.monotonic() - t0, 2),
        all_intact_covariance_token_counts=intact_counts,
        armV1_zero_vs_retain_blocker_unblock=arm_v1_meta,
        armV2_relinearized_wq_13to26=arm_v2_meta,
        armV3_block_jacobi_relinearized_wq_wo_13to26=arm_v3_meta,
        armV4a_stage1a_13to19_zero_dz_tube=early_13to19_meta,
        armV4a_stage1b_late20to26_retain_unblock=arm_v4a_unblock_meta,
        armV4b_stage2_residual_relinearized_wq13to26=arm_v4b_wq_meta,
        clean60_unseen_h1=arm_clean60_h1,
    )
    save(out_dir / "v_subspace_results.json", summary)
    save(out_dir / "v_subspace_cross90_responses.json", cross90_arms)
    save(out_dir / "v_subspace_ord30_responses.json", ord30_arms)
    print(f"\n[ALL DONE] Saved V-Subspace Unblocking & Coupling 150-prompt results in {summary['total_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
