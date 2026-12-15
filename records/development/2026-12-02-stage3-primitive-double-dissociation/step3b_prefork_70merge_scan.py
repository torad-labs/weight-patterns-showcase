#!/usr/bin/env python3
"""Pre-deduction Move-3 fork (`t_m3_fork`) 70-merge LOO `0a`-deconfounded discovery scan on Fit Half 0.

Verbatim preservation of the inline Fit Half-0 discovery scan executed in transcript Step 614 (`task-615`,
December 2, 2026 09:20 AM CT) prior to `step3b_fit_half0_prefork_op.py`.
"""
import json
import math
import re
import sys
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/signal-trace"))
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit import harmony_experiment as hexp, io_influence_experiment as exp
from pipeline.weight_edit.gemma4_trace_graph import Gemma4TraceModel

OUT_DIR = ROOT / "records/development/2026-12-02-stage3-primitive-double-dissociation"


def main() -> None:
    tok = Tokenizer.from_file(str(ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"))
    vocab = [tok.id_to_token(i) or "" for i in range(tok.get_vocab_size())]
    s48 = json.loads((OUT_DIR / "step3b_stock_48.json").read_text())
    h0 = [r for r in s48["records"] if r["half"] == 0 and r["scores"]["ended"]]

    def find_m3_header_end(gen_toks: list[int]) -> tuple[int, str]:
        pcs = [(vocab[t] if 0 <= t < len(vocab) else "").replace("\u2581", " ") for t in gen_toks]
        cum, cur = [], 0
        for pc in pcs:
            cum.append((cur, cur + len(pc)))
            cur += len(pc)
        full = "".join(pcs)
        m3 = re.search(
            r"(?i)(?:\*\*|\b)(?:adjustment\s*3|move\s*3|maneuver\s*3|step\s*3|3\.\s*(?:third|pull|move))[^\n]*\n",
            full,
        )
        if not m3:
            return -1, ""
        ch = m3.end() - 1
        t_fork = next((k for k, (a, b) in enumerate(cum) if b > ch), -1)
        return t_fork, full[m3.start() : min(len(full), m3.end() + 90)]

    forks = []
    active = set()
    for r in h0:
        tf, snip = find_m3_header_end(r["gen_toks"])
        body = tok.encode(r["prompt"], add_special_tokens=False).ids
        pt = [2, 105, 2364, 107] + list(body) + [106, 107, 105, 4368, 107]
        fs = pt + r["gen_toks"][:-1]
        active.update(fs)
        forks.append((r, len(pt) - 1 + tf, tf, fs, snip))

    print(f"Found t_m3_fork on {sum(1 for x in forks if x[2] >= 0)}/{len(forks)} Half-0 traces:")
    for r, _, tf, _, snip in forks[:4]:
        print(f"  {r['id']} (op_ok={r['scores']['op_ok']}, bug={r['scores']['op_unshifted_bug']}) tf={tf}: {snip!r}")

    tensors = json.loads(exp.TENSORS.read_text())
    arch = json.loads(hexp.DEFAULT_ARCHITECTURE.read_text())
    model = Gemma4TraceModel(ORIGINAL_MODEL, tensors, arch, sorted(active), device="cuda:0")

    valid = [x for x in forks if x[2] >= 0]
    turns = np.zeros((len(valid), 70, 1536), dtype=np.float64)
    with torch.no_grad():
        for idx, (r, pos, tf, fs, _) in enumerate(valid):
            L = len(fs)
            x = model.rows("token_embd.weight", fs) * math.sqrt(model.width)
            per = model.per_layer_input(x, fs)
            kc = {}
            for l in range(35):
                if l < model.keys_from:
                    kc[l] = model.keys(l, x, L)
                k, v = kc[model.keys_of(l)]
                a = x + model.attention(l, x, L, k, v)
                b = a + model.feed_forward(l, a)
                for ks, (hi, ho) in enumerate(((x[pos], a[pos]), (a[pos], b[pos]))):
                    ui = hi.double() / hi.double().norm().clamp_min(1e-12)
                    uo = ho.double() / ho.double().norm().clamp_min(1e-12)
                    turns[idx, 2 * l + ks] = (uo - ui).cpu().numpy()
                c = b + model.third(l, b, per[:, l])
                x = c * model.w(f"blk.{l}.layer_output_scale.weight") if l < 34 else c

    ok_i = [i for i, x in enumerate(valid) if x[0]["scores"]["op_ok"]]
    err_i = [i for i, x in enumerate(valid) if not x[0]["scores"]["op_ok"]]

    X0 = turns[:, 0, :]
    X0c = X0 - X0.mean(0, keepdims=True)
    cov0 = (X0c.T @ X0c) / len(valid)
    P_perp = (np.trace(cov0) / 1536.0) * np.linalg.inv(cov0 + (np.trace(cov0) / 1536.0) * np.eye(1536))

    def auroc(pos: list[float], neg: list[float]) -> float:
        return sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg) / (len(pos) * len(neg))

    rows = []
    for m in range(70):
        Yp = (turns[:, m, :] - turns[:, m, :].mean(0, keepdims=True)) @ P_perp
        sc_ok, sc_er = [], []
        for i in range(len(valid)):
            ok_loo = [j for j in ok_i if j != i]
            er_loo = [j for j in err_i if j != i]
            axis = Yp[ok_loo].mean(0) - Yp[er_loo].mean(0)
            val = float(np.dot(Yp[i], axis))
            (sc_ok if i in ok_i else sc_er).append(val)
        rows.append((auroc(sc_ok, sc_er), f"{m // 2}{'a' if m % 2 == 0 else 'f'}"))

    print("0a LOO AUROC at pre-deduction t_m3_fork:", f"{rows[0][0]:.4f}")
    rows.sort(reverse=True)
    print("Top 12 merges predicting Op_OK vs Op_ERR BEFORE Move-3 deduction starts (LOO 0a-deconfounded):")
    for auc, nm in rows[:12]:
        print(f"  {nm:4s}: LOO_AUROC = {auc:.4f}")


if __name__ == "__main__":
    main()
