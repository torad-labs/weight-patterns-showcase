#!/usr/bin/env python3
"""Stage 1A Probe 1: 7-Checkpoint Full-1536D Relational Geometry, Deconfounded D1 Audit,
Paraphrase Twins, and Oriented Bivector (R_d ^ R_Q) Chirality Test.

Strictly read-only on `records/development/2026-12-02-faraday-p2-probe/results/`.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES_DIR = ROOT / "records/development/2026-12-02-faraday-p2-probe/results"
CIDS = ["stock", "stock_hint", "d1", "a2_path", "subspace_v2", "harmony_v2", "harmony_v1"]


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.zeros_like(v)


def cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > eps and nb > eps) else 0.0


def bivector_cos(u1: np.ndarray, v1: np.ndarray, u2: np.ndarray, v2: np.ndarray, eps: float = 1e-24) -> float:
    """Normalized Cauchy-Binet inner product <u1 ^ v1, u2 ^ v2> / (||u1 ^ v1|| ||u2 ^ v2||)."""
    n1_sq = float(np.dot(u1, u1) * np.dot(v1, v1) - np.dot(u1, v1) ** 2)
    n2_sq = float(np.dot(u2, u2) * np.dot(v2, v2) - np.dot(u2, v2) ** 2)
    if n1_sq <= eps or n2_sq <= eps:
        return 0.0
    ip = float(np.dot(u1, u2) * np.dot(v1, v2) - np.dot(u1, v2) * np.dot(v1, u2))
    return ip / np.sqrt(n1_sq * n2_sq)


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def reparse_exact(meta_dict: dict) -> dict[str, dict]:
    """Use the cleaned behavioral labels (including LaTeX E_{available} reparse)."""
    import sys
    sys.path.insert(0, str(ROOT / "records/development/2026-12-02-faraday-p2-probe"))
    from analyze_p2_results import _reparse_tail

    out = {}
    for p in meta_dict["problems"]:
        b = dict(p["behavioral"]["base"])
        if not b["exact"] and b["ended"] and p.get("base_tail_300"):
            av, rq, vd = _reparse_tail(p["base_tail_300"])
            if av is not None: b["avail"] = av
            if rq is not None: b["req"] = rq
            if vd is not None: b["verdict"] = vd
            b["exact"] = (
                b["avail"] is not None and abs(b["avail"] - b["truth_avail"]) < 1e-3
                and b["req"] is not None and abs(b["req"] - b["truth_req"]) < 1e-3
                and b["verdict"] == b["truth_verdict"] and b["ended"]
            )
            b["sub_err"] = (b["avail"] is not None and abs(b["avail"] - b["truth_avail_sub"]) < 1e-3)
        out[p["id"]] = {
            "tier": p["tier"],
            "exact": bool(b["exact"]),
            "sub_err": bool(b["sub_err"]),
            "avail": b["avail"],
            "truth_avail": b["truth_avail"],
            "truth_sub": b["truth_avail_sub"],
            "ended": bool(b["ended"]),
        }
    return out


def main() -> None:
    tensors = {c: np.load(RES_DIR / f"tensors_{c}.npz") for c in CIDS}
    metas = {c: json.loads((RES_DIR / f"result_{c}.json").read_text()) for c in CIDS}
    labels = {c: reparse_exact(metas[c]) for c in CIDS}
    pids = [p["id"] for p in metas["stock"]["problems"]]

    # 1. Exact per-problem outcome matrix across all 7 checkpoints!
    print("=== 1. PER-PROBLEM OUTCOME MATRIX ACROSS ALL 7 CHECKPOINTS (E=Exact, S=SubErr, D=Dropped/Other, C=Cap) ===")
    hdr = f"{'Problem ID':<28} {'Tier':<4} | " + " ".join(f"{c[:10]:>10}" for c in CIDS)
    print(hdr)
    print("-" * len(hdr))
    for pid in pids:
        row = []
        for c in CIDS:
            lb = labels[c][pid]
            if lb["exact"]:
                tag = "EXACT"
            elif lb["sub_err"]:
                tag = "SUB(-d)"
            elif not lb["ended"]:
                tag = "CAP"
            else:
                tag = f"OTH({lb['avail']})"
            row.append(f"{tag:>10}")
        print(f"{pid:<28} {labels['stock'][pid]['tier']:<4} | " + " ".join(row))

    # 2. Deconfounding D1's 83.5x Resp/State: test R_noun (block -> cart/sled in z0!) vs R_d vs R_Q vs z0_centered!
    twins = [
        ("p2a-01-m2-v6-d2-q15-h3", "p2b-01-cart-m2-v6-d2-q15-h3"),
        ("p2a-03-m3-v6-d2-q14-h3", "p2b-02-sled-m3-v6-d2-q14-h3"),
        ("p2a-06-m4-v8-d3-q24-h4", "p2b-03-cart-m4-v8-d3-q24-h4"),
        ("p2a-08-m5-v8-d3-q21-h4", "p2b-04-sled-m5-v8-d3-q21-h4"),
    ]
    print("\n=== 2. DECONFOUNDING Resp/State AT LAYER 16, 20, 30: z0_raw vs z0_centered vs R_noun(block->cart/sled) vs R_d vs R_Q ===")
    for site in ("pf", "sc"):
        print(f"\n--- Site: {site} ({'prefill_end' if site=='pf' else 'scaffold_op'}) ---")
        for l in (16, 20, 30):
            z_stk_mean = np.mean([tensors["stock"][f"z0_{site}__{p}"][l].astype(np.float64) for p in pids], axis=0)
            print(f"Layer {l:02d}:")
            for c in ["d1", "a2_path", "subspace_v2", "harmony_v2", "harmony_v1", "stock_hint"]:
                z_c_mean = np.mean([tensors[c][f"z0_{site}__{p}"][l].astype(np.float64) for p in pids], axis=0)
                # Raw state shift
                dz_raw = np.mean([
                    np.linalg.norm(tensors[c][f"z0_{site}__{p}"][l] - tensors["stock"][f"z0_{site}__{p}"][l])
                    / np.linalg.norm(tensors["stock"][f"z0_{site}__{p}"][l])
                    for p in pids
                ])
                # Mean-centered problem-variation shift: how much did (z(p) - mean_z) change relative to ||z_stk(p) - mean_z_stk||?
                dz_cent = np.mean([
                    np.linalg.norm((tensors[c][f"z0_{site}__{p}"][l] - z_c_mean) - (tensors["stock"][f"z0_{site}__{p}"][l] - z_stk_mean))
                    / np.linalg.norm(tensors["stock"][f"z0_{site}__{p}"][l] - z_stk_mean)
                    for p in pids
                ])
                # Exact 1-token NON-PHYSICS noun perturbation R_noun = z0(cart/sled) - z0(block) (BOTH in z0 space!)
                dr_noun = np.mean([
                    np.linalg.norm(
                        (tensors[c][f"z0_{site}__{pb}"][l] - tensors[c][f"z0_{site}__{pa}"][l])
                        - (tensors["stock"][f"z0_{site}__{pb}"][l] - tensors["stock"][f"z0_{site}__{pa}"][l])
                    )
                    / np.linalg.norm(tensors["stock"][f"z0_{site}__{pb}"][l] - tensors["stock"][f"z0_{site}__{pa}"][l])
                    for pa, pb in twins
                ])
                dr_d = np.mean([
                    np.linalg.norm(tensors[c][f"rd_{site}__{p}"][l] - tensors["stock"][f"rd_{site}__{p}"][l])
                    / np.linalg.norm(tensors["stock"][f"rd_{site}__{p}"][l])
                    for p in pids
                ])
                dr_q = np.mean([
                    np.linalg.norm(tensors[c][f"rq_{site}__{p}"][l] - tensors["stock"][f"rq_{site}__{p}"][l])
                    / np.linalg.norm(tensors["stock"][f"rq_{site}__{p}"][l])
                    for p in pids
                ])
                print(
                    f"  {c:<12} | dz_raw={dz_raw:.4f} | dz_cent={dz_cent:.4f} | dR_noun={dr_noun:.4f} "
                    f"| dR_d={dr_d:.4f} | dR_Q={dr_q:.4f} | dR_d/dR_noun={dr_d/max(dr_noun,1e-12):.2f}x | dR_d/dz_cent={dr_d/max(dz_cent,1e-12):.2f}x"
                )

    # 3. Oriented Bivector (R_d ^ R_Q) Test: ZERO W_tok unembedding!
    print("\n=== 3. ORIENTED BIVECTOR (R_d ^ R_Q) IN R^1536 (ZERO VOCAB UNEMBEDDING!) ===")
    for site in ("pf", "sc"):
        print(f"\n--- Bivector & Twin Invariance at site={site} ---")
        for l in [0, 5, 10, 14, 16, 18, 20, 24, 28, 30, 32, 34]:
            # Twin paraphrase invariance: vector cos(R_d(block), R_d(cart)) vs bivector cos(B(block), B(cart)) on Stock
            v_cos_tw = np.mean([
                cos(tensors["stock"][f"rd_{site}__{pa}"][l].astype(np.float64),
                    tensors["stock"][f"rd_{site}__{pb}"][l].astype(np.float64))
                for pa, pb in twins
            ])
            b_cos_tw = np.mean([
                bivector_cos(
                    tensors["stock"][f"rd_{site}__{pa}"][l].astype(np.float64),
                    tensors["stock"][f"rq_{site}__{pa}"][l].astype(np.float64),
                    tensors["stock"][f"rd_{site}__{pb}"][l].astype(np.float64),
                    tensors["stock"][f"rq_{site}__{pb}"][l].astype(np.float64),
                )
                for pa, pb in twins
            ])
            # Leave-one-out bivector alignment with Stock's EXACT problems vs Stock's WRONG problems (zero W_tok!)
            corr_ids = [p for p in pids if labels["stock"][p]["exact"]]
            wrong_ids = [p for p in pids if not labels["stock"][p]["exact"]]
            sub_ids = [p for p in pids if labels["stock"][p]["sub_err"]]
            biv_scores = {}
            vec_scores = {}
            for p in pids:
                ref_c = [q for q in corr_ids if q != p]
                u_p = tensors["stock"][f"rd_{site}__{p}"][l].astype(np.float64)
                v_p = tensors["stock"][f"rq_{site}__{p}"][l].astype(np.float64)
                biv_scores[p] = float(np.mean([
                    bivector_cos(u_p, v_p,
                                 tensors["stock"][f"rd_{site}__{q}"][l].astype(np.float64),
                                 tensors["stock"][f"rq_{site}__{q}"][l].astype(np.float64))
                    for q in ref_c
                ]))
                vec_scores[p] = float(np.mean([
                    cos(u_p, tensors["stock"][f"rd_{site}__{q}"][l].astype(np.float64))
                    for q in ref_c
                ]))
            auc_biv_all = auroc([biv_scores[p] for p in corr_ids], [biv_scores[p] for p in wrong_ids])
            auc_vec_all = auroc([vec_scores[p] for p in corr_ids], [vec_scores[p] for p in wrong_ids])
            auc_biv_sub = auroc([biv_scores[p] for p in corr_ids], [biv_scores[p] for p in sub_ids])
            print(
                f"L{l:02d} | TwinVecCos={v_cos_tw:+.4f} TwinBivCos={b_cos_tw:+.4f} "
                f"| Stock LOO-Exact AUROC: Vec={auc_vec_all:.3f}, Biv={auc_biv_all:.3f} (vs SubErr={auc_biv_sub:.3f})"
            )

    # 4. Cross-checkpoint deconfounded C_perp(x; +d) pairwise alignment across layers!
    print("\n=== 4. CROSS-CHECKPOINT DECONFOUNDED C_perp(+d) PAIRWISE COSINE MATRIX (MEAN OVER 16 PROBLEMS) ===")
    edit_cids = ["stock_hint", "d1", "a2_path", "subspace_v2", "harmony_v2", "harmony_v1"]
    for site in ("pf", "sc"):
        for l in (16, 20, 30):
            print(f"\n--- C_perp(+d) Pairwise Cosines at site={site}, Layer {l:02d} ---")
            c_perp = {}
            for c in edit_cids:
                vecs = {}
                for p in pids:
                    r0 = tensors["stock"][f"rd_{site}__{p}"][l].astype(np.float64)
                    rk = tensors[c][f"rd_{site}__{p}"][l].astype(np.float64)
                    dc = rk - r0
                    proj = (np.dot(dc, r0) / max(np.dot(r0, r0), 1e-24)) * r0
                    vecs[p] = dc - proj
                c_perp[c] = vecs
            print(f"{'':<12} " + " ".join(f"{c[:10]:>10}" for c in edit_cids))
            for ca in edit_cids:
                vals = []
                for cb in edit_cids:
                    mcos = float(np.mean([cos(c_perp[ca][p], c_perp[cb][p]) for p in pids]))
                    vals.append(f"{mcos:+10.4f}")
                print(f"{ca:<12} " + " ".join(vals))


if __name__ == "__main__":
    main()
