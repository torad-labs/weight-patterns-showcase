#!/usr/bin/env python3
"""Full 1,536-D Level 1-4 + Safeguards 1-3 analyzer for Faraday P2 CloudRift results.

Reads `results/result_*.json` and `results/tensors_*.npz` synced back from the RTX 5090,
computes all frozen preregistered metrics + Level 4 curved-valley / North Star cross-checkpoint
comparisons, and writes:
  - `results/p2_full_analysis.json`
  - `results/P2_REPORT.md`
"""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import re
from typing import Any

import numpy as np


def _reparse_tail(tail: str) -> tuple[float | None, float | None, str | None]:
    """Robustly parse both 'Available energy = ... 61 J' and LaTeX '$E_{available} = ... = 61 \\text{ J}$'."""
    def _grab(patterns: list[str]) -> float | None:
        for pat in patterns:
            ms = re.findall(pat, tail, flags=re.IGNORECASE)
            for seg in reversed(ms):
                nums = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:\\text\{\s*)?(?:J|joules?)\b", seg, flags=re.IGNORECASE)
                if nums:
                    return float(nums[-1])
        return None
    avail = _grab([
        r"(?:Available energy|E_\{?\\?t?e?x?t?\{?available\}?\}?)\*?\*?\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;$]+)",
    ])
    req = _grab([
        r"(?:Required energy|E_\{?\\?t?e?x?t?\{?required\}?\}?)\*?\*?\s*(?:\([^)]*\))?\s*[:=]\s*([^\n;$]+)",
    ])
    vm = re.findall(r"Verdict\*?\*?\s*[:=]\s*\*?\*?(YES|NO)\b", tail, flags=re.IGNORECASE)
    return avail, req, (vm[-1].upper() if vm else None)


def _cos(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if (na > eps and nb > eps) else 0.0


def _auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 5)


def _exact_perm_p(pos: list[float], neg: list[float]) -> float | None:
    """Exact two-sided permutation p-value on AUROC for small n (e.g. n <= 20)."""
    n1, n2 = len(pos), len(neg)
    if n1 == 0 or n2 == 0 or (n1 + n2) > 20:
        return None
    vals = pos + neg
    n = n1 + n2
    obs = _auroc(pos, neg)
    assert obs is not None
    obs_dev = abs(obs - 0.5)
    extreme = 0
    total = 0
    for idx in combinations(range(n), n1):
        s_idx = set(idx)
        p_s = [vals[i] for i in idx]
        n_s = [vals[i] for i in range(n) if i not in s_idx]
        a = _auroc(p_s, n_s)
        assert a is not None
        if abs(a - 0.5) >= obs_dev - 1e-12:
            extreme += 1
        total += 1
    return round(extreme / total, 5)


def _l1_score_per_problem(vecs: dict[str, np.ndarray], layer: int) -> dict[str, float]:
    """Leave-one-out cosine to mean response vector (Level 1: single fixed direction)."""
    ids = list(vecs.keys())
    out = {}
    for pid in ids:
        others = [vecs[j][layer].astype(np.float64) for j in ids if j != pid]
        mean_v = np.mean(others, axis=0)
        out[pid] = _cos(vecs[pid][layer].astype(np.float64), mean_v)
    return out


def _l2_score_per_problem(vecs: dict[str, np.ndarray], layer: int, rank: int = 3) -> dict[str, float]:
    """Leave-one-out fraction of squared norm captured by top-k SVD subspace (Level 2)."""
    ids = list(vecs.keys())
    out = {}
    for pid in ids:
        M = np.stack([vecs[j][layer].astype(np.float64) for j in ids if j != pid], axis=0)
        _, _, vt = np.linalg.svd(M, full_matrices=False)
        basis = vt[:min(rank, vt.shape[0])]
        v = vecs[pid][layer].astype(np.float64)
        proj = basis.T @ (basis @ v)
        denom = float(np.dot(v, v))
        out[pid] = float(np.dot(proj, proj) / denom) if denom > 1e-24 else 0.0
    return out


def main() -> None:
    root = Path(__file__).resolve().parent
    res_dir = root / "results"
    order = ["stock", "stock_hint", "subspace_v2", "a2_path", "d1", "harmony_v1", "harmony_v2"]
    present = [c for c in order if (res_dir / f"result_{c}.json").exists()]
    if not present:
        raise SystemExit(f"No result_*.json found in {res_dir}")

    results: dict[str, dict[str, Any]] = {}
    tensors: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for cid in present:
        raw_res = json.loads((res_dir / f"result_{cid}.json").read_text())
        # Re-parse base_tail_300 for LaTeX E_{available}/E_{required} so zero formatting bugs skew exactness!
        for p in raw_res["problems"]:
            b = p["behavioral"]["base"]
            if not b["exact"] and b["ended"] and p.get("base_tail_300"):
                av, rq, vd = _reparse_tail(p["base_tail_300"])
                if av is not None:
                    b["avail"] = av
                if rq is not None:
                    b["req"] = rq
                if vd is not None:
                    b["verdict"] = vd
                ex = (
                    b["avail"] is not None and abs(b["avail"] - b["truth_avail"]) < 1e-3
                    and b["req"] is not None and abs(b["req"] - b["truth_req"]) < 1e-3
                    and b["verdict"] == b["truth_verdict"] and b["ended"]
                )
                su = (b["avail"] is not None and abs(b["avail"] - b["truth_avail_sub"]) < 1e-3)
                b["exact"] = ex
                b["sub_err"] = su
                p["base_exact"] = ex
                p["base_sub_err"] = su
        # Recompute summary counts & within-checkpoint AUROCs from cleaned exact/sub_err labels
        probs_list = raw_res["problems"]
        corr = [p for p in probs_list if p["base_exact"]]
        non_corr = [p for p in probs_list if not p["base_exact"]]
        sub_wrong = [p for p in probs_list if p["base_sub_err"]]
        wc = raw_res["within_checkpoint"]
        wc["n_base_exact"] = len(corr)
        wc["n_base_non_exact"] = len(non_corr)
        wc["n_base_sub_err"] = len(sub_wrong)
        wc["by_tier"] = {
            t: dict(
                total=sum(1 for p in probs_list if p["tier"] == t),
                exact=sum(1 for p in probs_list if p["tier"] == t and p["base_exact"]),
                sub_err=sum(1 for p in probs_list if p["tier"] == t and p["base_sub_err"]),
                ended=sum(1 for p in probs_list if p["tier"] == t and p["behavioral"]["base"]["ended"]),
            )
            for t in ("A", "B", "C")
        }
        def _re_auroc(pos_l, neg_l, key, sign=1.0):
            return [_auroc([sign * p[key][l] for p in pos_l], [sign * p[key][l] for p in neg_l]) for l in range(35)]
        wc["within_auroc_exact_vs_nonexact"] = {
            "scaffold_neg_cross_cos": _re_auroc(corr, non_corr, "scaffold_per_layer_cross_cos", -1.0),
            "scaffold_chirality_d": _re_auroc(corr, non_corr, "scaffold_per_layer_chirality_d", 1.0),
            "scaffold_chirality_gap": _re_auroc(corr, non_corr, "scaffold_per_layer_chirality_gap", 1.0),
            "scaffold_neg_anti_cos": _re_auroc(corr, non_corr, "scaffold_per_layer_anti_cos", -1.0),
            "prefill_neg_cross_cos": _re_auroc(corr, non_corr, "prefill_per_layer_cross_cos", -1.0),
            "prefill_chirality_d": _re_auroc(corr, non_corr, "prefill_per_layer_chirality_d", 1.0),
            "prefill_chirality_gap": _re_auroc(corr, non_corr, "prefill_per_layer_chirality_gap", 1.0),
        }
        wc["within_auroc_exact_vs_suberr"] = {
            "scaffold_neg_cross_cos": _re_auroc(corr, sub_wrong, "scaffold_per_layer_cross_cos", -1.0),
            "scaffold_chirality_d": _re_auroc(corr, sub_wrong, "scaffold_per_layer_chirality_d", 1.0),
            "scaffold_chirality_gap": _re_auroc(corr, sub_wrong, "scaffold_per_layer_chirality_gap", 1.0),
            "prefill_neg_cross_cos": _re_auroc(corr, sub_wrong, "prefill_per_layer_cross_cos", -1.0),
            "prefill_chirality_d": _re_auroc(corr, sub_wrong, "prefill_per_layer_chirality_d", 1.0),
            "prefill_chirality_gap": _re_auroc(corr, sub_wrong, "prefill_per_layer_chirality_gap", 1.0),
        }
        results[cid] = raw_res
        z = np.load(res_dir / f"tensors_{cid}.npz")
        grouped: dict[str, dict[str, np.ndarray]] = {
            "rd_sc": {}, "rd_pf": {}, "rq_sc": {}, "rq_pf": {}, "z0_sc": {}, "z0_pf": {},
        }
        for k in z.files:
            prefix, pid = k.split("__", 1)
            grouped[prefix][pid] = z[k]
        tensors[cid] = grouped

    pids = [p["id"] for p in results[present[0]]["problems"]]
    tiers = {p["id"]: p["tier"] for p in results[present[0]]["problems"]}

    # 1. Per-checkpoint summary + Level 1 vs Level 2 vs Level 3 within-checkpoint AUROCs (both exact vs nonexact & exact vs sub_err)
    ckpt_analysis: dict[str, Any] = {}
    for cid in present:
        r = results[cid]
        wc = r["within_checkpoint"]
        probs = {p["id"]: p for p in r["problems"]}

        # Compute within-checkpoint AUROCs for Level 1 & Level 2 across all 35 layers to compare directly vs Level 3!
        corr_ids = [pid for pid in pids if probs[pid]["base_exact"]]
        non_ids = [pid for pid in pids if not probs[pid]["base_exact"]]
        sub_ids = [pid for pid in pids if probs[pid]["base_sub_err"]]

        l1_sc_auroc_non, l2_sc_auroc_non = [], []
        l1_pf_auroc_non, l2_pf_auroc_non = [], []
        l1_sc_auroc_sub, l2_sc_auroc_sub = [], []
        for l in range(35):
            s1_sc = _l1_score_per_problem(tensors[cid]["rd_sc"], l)
            s2_sc = _l2_score_per_problem(tensors[cid]["rd_sc"], l, rank=3)
            s1_pf = _l1_score_per_problem(tensors[cid]["rd_pf"], l)
            s2_pf = _l2_score_per_problem(tensors[cid]["rd_pf"], l, rank=3)
            l1_sc_auroc_non.append(_auroc([s1_sc[i] for i in corr_ids], [s1_sc[i] for i in non_ids]))
            l2_sc_auroc_non.append(_auroc([s2_sc[i] for i in corr_ids], [s2_sc[i] for i in non_ids]))
            l1_pf_auroc_non.append(_auroc([s1_pf[i] for i in corr_ids], [s1_pf[i] for i in non_ids]))
            l2_pf_auroc_non.append(_auroc([s2_pf[i] for i in corr_ids], [s2_pf[i] for i in non_ids]))
            l1_sc_auroc_sub.append(_auroc([s1_sc[i] for i in corr_ids], [s1_sc[i] for i in sub_ids]))
            l2_sc_auroc_sub.append(_auroc([s2_sc[i] for i in corr_ids], [s2_sc[i] for i in sub_ids]))

        # Layer-20 mean Level 3 metrics across all 16 problems and by tier
        def _mean_l3(site: str, pid_subset: list[str]) -> dict[str, float]:
            keys = [
                "cross_operand_cos", "antisymmetry_cos", "superposition_rel_err",
                "climb_isolation_ratio", "signed_chirality_d", "signed_chirality_Q",
                "signed_chirality_gap_d_minus_Q", "norm_d_per_J", "norm_Q_per_J",
            ]
            if not pid_subset:
                return {}
            return {
                k: round(float(np.mean([probs[i][f"{site}_ffn20"][k] for i in pid_subset])), 5)
                for k in keys
            }

        # Best layer for each within-checkpoint AUROC metric (scaffold & prefill) + exact two-sided p at peak & FFN20
        def _best_layer(arr: list[float | None], pos_fn=None, neg_fn=None) -> dict[str, Any]:
            vals = [(l, v) for l, v in enumerate(arr) if v is not None]
            if not vals:
                return {"layer": None, "auroc": None, "p_peak": None, "ffn20": None, "p_ffn20": None}
            best_l, best_v = max(vals, key=lambda kv: kv[1])
            p_pk = _exact_perm_p(pos_fn(best_l), neg_fn(best_l)) if (pos_fn and neg_fn) else None
            p_20 = _exact_perm_p(pos_fn(20), neg_fn(20)) if (pos_fn and neg_fn) else None
            return {"layer": best_l, "auroc": best_v, "p_peak": p_pk, "ffn20": arr[20], "p_ffn20": p_20}

        # Behavioral slope summary
        slopes_d = [probs[i]["behavioral_slope_d"] for i in pids if probs[i]["behavioral_slope_d"] is not None]
        slopes_q = [probs[i]["behavioral_slope_Q"] for i in pids if probs[i]["behavioral_slope_Q"] is not None]

        # Safeguard 2 means
        sg2 = wc["safeguard2_paraphrase_checks"]
        sg2_summary = {}
        if sg2:
            for k in (
                "scaffold_base_wording_rel_diff_ffn20",
                "scaffold_cand_2a_vec_rel_diff_ffn20",
                "scaffold_cand_2a_vec_cos_ffn20",
                "scaffold_cand_2b_cross_cos_diff_ffn20",
                "prefill_base_wording_rel_diff_ffn20",
                "prefill_cand_2a_vec_rel_diff_ffn20",
                "prefill_cand_2a_vec_cos_ffn20",
                "prefill_cand_2b_cross_cos_diff_ffn20",
            ):
                sg2_summary[k] = round(float(np.mean([x[k] for x in sg2])), 5)

        ckpt_analysis[cid] = {
            "base_exact": wc["n_base_exact"],
            "base_sub_err": wc["n_base_sub_err"],
            "base_non_exact": wc["n_base_non_exact"],
            "all_96_arms": wc["all_96_arms"],
            "by_tier": wc["by_tier"],
            "mean_behavioral_slope_d": round(float(np.mean(slopes_d)), 4) if slopes_d else None,
            "mean_behavioral_slope_Q": round(float(np.mean(slopes_q)), 4) if slopes_q else None,
            "frac_slope_d_pos1": round(sum(1 for x in slopes_d if abs(x - 1.0) < 0.05) / len(slopes_d), 4) if slopes_d else None,
            "frac_slope_d_neg1": round(sum(1 for x in slopes_d if abs(x + 1.0) < 0.05) / len(slopes_d), 4) if slopes_d else None,
            "spread_sc_ffn20": wc["ffn20_scaffold_trajectory_spread_rms"],
            "spread_pf_ffn20": wc["ffn20_prefill_trajectory_spread_rms"],
            "l12_sc_ffn20_all": wc["level12_scaffold_ffn20_all"],
            "l12_sc_ffn20_tierA": wc["level12_scaffold_ffn20_tierA"],
            "l12_pf_ffn20_all": wc["level12_prefill_ffn20_all"],
            "mean_l3_sc_ffn20_all": _mean_l3("scaffold", pids),
            "mean_l3_pf_ffn20_all": _mean_l3("prefill", pids),
            "mean_l3_sc_ffn20_by_tier": {t: _mean_l3("scaffold", [i for i in pids if tiers[i] == t]) for t in ("A", "B", "C")},
            "mean_l3_pf_ffn20_by_tier": {t: _mean_l3("prefill", [i for i in pids if tiers[i] == t]) for t in ("A", "B", "C")},
            "safeguard2_means": sg2_summary,
            "within_auroc_exact_vs_nonexact_peaks": {
                "L1_sc_fixed_dir": _best_layer(l1_sc_auroc_non, lambda l: [_l1_score_per_problem(tensors[cid]["rd_sc"], l)[i] for i in corr_ids], lambda l: [_l1_score_per_problem(tensors[cid]["rd_sc"], l)[i] for i in non_ids]),
                "L2_sc_subspace3": _best_layer(l2_sc_auroc_non, lambda l: [_l2_score_per_problem(tensors[cid]["rd_sc"], l, 3)[i] for i in corr_ids], lambda l: [_l2_score_per_problem(tensors[cid]["rd_sc"], l, 3)[i] for i in non_ids]),
                "L3_sc_neg_cross_cos": _best_layer(wc["within_auroc_exact_vs_nonexact"]["scaffold_neg_cross_cos"], lambda l: [-probs[i]["scaffold_per_layer_cross_cos"][l] for i in corr_ids], lambda l: [-probs[i]["scaffold_per_layer_cross_cos"][l] for i in non_ids]),
                "L3_sc_chirality_d": _best_layer(wc["within_auroc_exact_vs_nonexact"]["scaffold_chirality_d"], lambda l: [probs[i]["scaffold_per_layer_chirality_d"][l] for i in corr_ids], lambda l: [probs[i]["scaffold_per_layer_chirality_d"][l] for i in non_ids]),
                "L3_sc_chirality_gap": _best_layer(wc["within_auroc_exact_vs_nonexact"]["scaffold_chirality_gap"], lambda l: [probs[i]["scaffold_per_layer_chirality_gap"][l] for i in corr_ids], lambda l: [probs[i]["scaffold_per_layer_chirality_gap"][l] for i in non_ids]),
                "L3_sc_neg_anti_cos": _best_layer(wc["within_auroc_exact_vs_nonexact"]["scaffold_neg_anti_cos"], lambda l: [-probs[i]["scaffold_per_layer_anti_cos"][l] for i in corr_ids], lambda l: [-probs[i]["scaffold_per_layer_anti_cos"][l] for i in non_ids]),
                "L1_pf_fixed_dir": _best_layer(l1_pf_auroc_non, lambda l: [_l1_score_per_problem(tensors[cid]["rd_pf"], l)[i] for i in corr_ids], lambda l: [_l1_score_per_problem(tensors[cid]["rd_pf"], l)[i] for i in non_ids]),
                "L2_pf_subspace3": _best_layer(l2_pf_auroc_non, lambda l: [_l2_score_per_problem(tensors[cid]["rd_pf"], l, 3)[i] for i in corr_ids], lambda l: [_l2_score_per_problem(tensors[cid]["rd_pf"], l, 3)[i] for i in non_ids]),
                "L3_pf_neg_cross_cos": _best_layer(wc["within_auroc_exact_vs_nonexact"]["prefill_neg_cross_cos"], lambda l: [-probs[i]["prefill_per_layer_cross_cos"][l] for i in corr_ids], lambda l: [-probs[i]["prefill_per_layer_cross_cos"][l] for i in non_ids]),
                "L3_pf_chirality_d": _best_layer(wc["within_auroc_exact_vs_nonexact"]["prefill_chirality_d"], lambda l: [probs[i]["prefill_per_layer_chirality_d"][l] for i in corr_ids], lambda l: [probs[i]["prefill_per_layer_chirality_d"][l] for i in non_ids]),
                "L3_pf_chirality_gap": _best_layer(wc["within_auroc_exact_vs_nonexact"]["prefill_chirality_gap"], lambda l: [probs[i]["prefill_per_layer_chirality_gap"][l] for i in corr_ids], lambda l: [probs[i]["prefill_per_layer_chirality_gap"][l] for i in non_ids]),
            },
            "within_auroc_exact_vs_suberr_peaks": {
                "L1_sc_fixed_dir": _best_layer(l1_sc_auroc_sub),
                "L2_sc_subspace3": _best_layer(l2_sc_auroc_sub),
                "L3_sc_neg_cross_cos": _best_layer(wc["within_auroc_exact_vs_suberr"]["scaffold_neg_cross_cos"]),
                "L3_sc_chirality_d": _best_layer(wc["within_auroc_exact_vs_suberr"]["scaffold_chirality_d"]),
                "L3_sc_chirality_gap": _best_layer(wc["within_auroc_exact_vs_suberr"]["scaffold_chirality_gap"]),
                "L3_pf_neg_cross_cos": _best_layer(wc["within_auroc_exact_vs_suberr"]["prefill_neg_cross_cos"]),
                "L3_pf_chirality_d": _best_layer(wc["within_auroc_exact_vs_suberr"]["prefill_chirality_d"]),
                "L3_pf_chirality_gap": _best_layer(wc["within_auroc_exact_vs_suberr"]["prefill_chirality_gap"]),
            },
        }

    # 2. Level 4: Cross-Checkpoint North Star Alignment (C_hint vs ΔR_k) & Curved Valley Non-Collapse!
    level4: dict[str, Any] = {}
    if "stock" in present and "stock_hint" in present:
        for site in ("rd_sc", "rd_pf"):
            zkey = "z0_sc" if site == "rd_sc" else "z0_pf"
            c_hint = {pid: tensors["stock_hint"][site][pid].astype(np.float64) - tensors["stock"][site][pid].astype(np.float64) for pid in pids}
            site_l4: dict[str, Any] = {}
            for cid in present:
                if cid == "stock":
                    continue
                dR = {pid: tensors[cid][site][pid].astype(np.float64) - tensors["stock"][site][pid].astype(np.float64) for pid in pids}
                # Per-layer mean cosine between ΔR_k(x, l) and C_hint(x, l)
                cos_to_hint_by_layer = []
                # Per-layer cross-problem coherence of ΔR_k(x, l) itself (do weight edits share a common response-shift direction?)
                dr_coherence_by_layer = []
                # Per-layer RMS shift in base trajectory z0 vs shift in response R_d
                rel_z0_shift_by_layer = []
                rel_rd_shift_by_layer = []
                for l in range(35):
                    coses = [_cos(dR[pid][l], c_hint[pid][l]) for pid in pids]
                    cos_to_hint_by_layer.append(round(float(np.mean(coses)), 5))
                    pair_c = [_cos(dR[pids[i]][l], dR[pids[j]][l]) for i in range(len(pids)) for j in range(i + 1, len(pids))]
                    dr_coherence_by_layer.append(round(float(np.mean(pair_c)), 5))
                    z0_rel = [
                        float(np.linalg.norm(tensors[cid][zkey][pid][l] - tensors["stock"][zkey][pid][l]) /
                              max(np.linalg.norm(tensors["stock"][zkey][pid][l]), 1e-12))
                        for pid in pids
                    ]
                    rd_rel = [
                        float(np.linalg.norm(dR[pid][l]) / max(np.linalg.norm(tensors["stock"][site][pid][l]), 1e-12))
                        for pid in pids
                    ]
                    rel_z0_shift_by_layer.append(round(float(np.mean(z0_rel)), 5))
                    rel_rd_shift_by_layer.append(round(float(np.mean(rd_rel)), 5))

                # Also compute cross-checkpoint alignment between pairs of edited checkpoints!
                best_l = int(np.argmax(cos_to_hint_by_layer))
                site_l4[cid] = {
                    "cos_dR_to_Chint_ffn20": cos_to_hint_by_layer[20],
                    "cos_dR_to_Chint_shell14_23": round(float(np.mean(cos_to_hint_by_layer[14:24])), 5),
                    "cos_dR_to_Chint_peak": {"layer": best_l, "cos": cos_to_hint_by_layer[best_l]},
                    "cos_dR_to_Chint_by_layer": cos_to_hint_by_layer,
                    "dR_cross_problem_coherence_ffn20": dr_coherence_by_layer[20],
                    "dR_cross_problem_coherence_by_layer": dr_coherence_by_layer,
                    "rel_z0_shift_ffn20": rel_z0_shift_by_layer[20],
                    "rel_rd_shift_ffn20": rel_rd_shift_by_layer[20],
                    "response_to_state_selectivity_ffn20": round(rel_rd_shift_by_layer[20] / max(rel_z0_shift_by_layer[20], 1e-12), 4),
                    "spread_ratio_vs_stock_ffn20": round(
                        (results[cid]["within_checkpoint"]["ffn20_scaffold_trajectory_spread_rms"] if site == "rd_sc"
                         else results[cid]["within_checkpoint"]["ffn20_prefill_trajectory_spread_rms"]) /
                        max(results["stock"]["within_checkpoint"]["ffn20_scaffold_trajectory_spread_rms"] if site == "rd_sc"
                            else results["stock"]["within_checkpoint"]["ffn20_prefill_trajectory_spread_rms"], 1e-12),
                        4,
                    ),
                }

            # Pairwise checkpoint ΔR alignment matrix at FFN20 and layers 14-23!
            edited = [c for c in present if c != "stock"]
            pair_mat_20: dict[str, dict[str, float]] = {a: {} for a in edited}
            pair_mat_shell: dict[str, dict[str, float]] = {a: {} for a in edited}
            for a in edited:
                dRa = {pid: tensors[a][site][pid].astype(np.float64) - tensors["stock"][site][pid].astype(np.float64) for pid in pids}
                for b in edited:
                    dRb = {pid: tensors[b][site][pid].astype(np.float64) - tensors["stock"][site][pid].astype(np.float64) for pid in pids}
                    pair_mat_20[a][b] = round(float(np.mean([_cos(dRa[pid][20], dRb[pid][20]) for pid in pids])), 5)
                    pair_mat_shell[a][b] = round(float(np.mean([_cos(dRa[pid][l], dRb[pid][l]) for pid in pids for l in range(14, 24)])), 5)
            level4[site] = {
                "vs_stock_and_hint": site_l4,
                "pairwise_dR_cos_ffn20": pair_mat_20,
                "pairwise_dR_cos_shell14_23": pair_mat_shell,
            }

    # 3. Cross-checkpoint Pooled Within-Tier AUROC (check if Level 3 separates exact vs wrong across checkpoints too)
    pooled: dict[str, Any] = {}
    for site in ("scaffold", "prefill"):
        pos_c, neg_c = [], []
        for cid in present:
            for p in results[cid]["problems"]:
                if p["base_exact"]:
                    pos_c.append(p)
                else:
                    neg_c.append(p)
        pooled[site] = {
            "n_exact": len(pos_c),
            "n_nonexact": len(neg_c),
            "auroc_ffn20_neg_cross_cos": _auroc([-p[f"{site}_ffn20"]["cross_operand_cos"] for p in pos_c], [-p[f"{site}_ffn20"]["cross_operand_cos"] for p in neg_c]),
            "auroc_ffn20_chirality_d": _auroc([p[f"{site}_ffn20"]["signed_chirality_d"] for p in pos_c], [p[f"{site}_ffn20"]["signed_chirality_d"] for p in neg_c]),
            "auroc_ffn20_chirality_gap": _auroc([p[f"{site}_ffn20"]["signed_chirality_gap_d_minus_Q"] for p in pos_c], [p[f"{site}_ffn20"]["signed_chirality_gap_d_minus_Q"] for p in neg_c]),
            "auroc_ffn20_neg_sup_err": _auroc([-p[f"{site}_ffn20"]["superposition_rel_err"] for p in pos_c], [-p[f"{site}_ffn20"]["superposition_rel_err"] for p in neg_c]),
            "auroc_by_layer_chirality_d": [
                _auroc([p[f"{site}_per_layer_chirality_d"][l] for p in pos_c], [p[f"{site}_per_layer_chirality_d"][l] for p in neg_c])
                for l in range(35)
            ],
            "auroc_by_layer_neg_cross_cos": [
                _auroc([-p[f"{site}_per_layer_cross_cos"][l] for p in pos_c], [-p[f"{site}_per_layer_cross_cos"][l] for p in neg_c])
                for l in range(35)
            ],
        }

    full = {
        "checkpoints": present,
        "per_checkpoint": ckpt_analysis,
        "level4_cross_checkpoint": level4,
        "pooled_across_checkpoints": pooled,
    }
    (res_dir / "p2_full_analysis.json").write_text(json.dumps(full, indent=2) + "\n")

    # Pretty console report
    print("\n================ FARADAY P2 FULL 1,536-D REPORT ================")
    print(f"{'Checkpoint':<14} {'Base':>6} {'SubErr':>6} {'FreeArms':>9} {'Tier A':>7} {'Tier B':>7} {'Tier C':>7} {'Slope_d':>8} {'SpreadSc':>9}")
    for cid in present:
        c = ckpt_analysis[cid]
        bt = c["by_tier"]
        fa = c["all_96_arms"]
        print(
            f"{cid:<14} {c['base_exact']:>2}/16 {c['base_sub_err']:>6} "
            f"{fa['exact']:>4}/{fa['total']:<4} "
            f"{bt['A']['exact']}/{bt['A']['total']:>4} {bt['B']['exact']}/{bt['B']['total']:>4} {bt['C']['exact']}/{bt['C']['total']:>4} "
            f"{str(c['mean_behavioral_slope_d']):>8} {c['spread_sc_ffn20']:>9.3f}"
        )

    print("\n--- Level 1 vs Level 2 vs Level 3 @ FFN20 (Scaffold, Arm-Agnostic) ---")
    print(f"{'Checkpoint':<14} {'L1_cos':>8} {'L2_PR':>7} {'CrossCos':>9} {'AntiCos':>8} {'SupErr':>8} {'Chi_d':>8} {'ChiGap':>8}")
    for cid in present:
        c = ckpt_analysis[cid]
        l12 = c["l12_sc_ffn20_all"]
        l3 = c["mean_l3_sc_ffn20_all"]
        print(
            f"{cid:<14} {l12['mean_pairwise_cos']:>+8.4f} {l12['participation_ratio']:>7.2f} "
            f"{l3['cross_operand_cos']:>+9.4f} {l3['antisymmetry_cos']:>+8.4f} {l3['superposition_rel_err']:>8.4f} "
            f"{l3['signed_chirality_d']:>+8.4f} {l3['signed_chirality_gap_d_minus_Q']:>+8.4f}"
        )

    print("\n--- Safeguard 2: Tier B Paraphrase Twins ('block' vs 'cart'/'sled') @ FFN20 (Scaffold) ---")
    print(f"{'Checkpoint':<14} {'BaseWordDiff':>13} {'2A_VecDiff':>11} {'2A_VecCos':>10} {'2B_RelCosDiff':>14}")
    for cid in present:
        s = ckpt_analysis[cid]["safeguard2_means"]
        print(
            f"{cid:<14} {s['scaffold_base_wording_rel_diff_ffn20']:>13.4f} "
            f"{s['scaffold_cand_2a_vec_rel_diff_ffn20']:>11.4f} "
            f"{s['scaffold_cand_2a_vec_cos_ffn20']:>+10.4f} "
            f"{s['scaffold_cand_2b_cross_cos_diff_ffn20']:>14.4f}"
        )

    print("\n--- Safeguard 3: Within-Checkpoint Fixed-Weight AUROC (Peak Layer across 0..34, exact perm p) ---")
    for cid in present:
        pk = ckpt_analysis[cid]["within_auroc_exact_vs_nonexact_peaks"]
        c = ckpt_analysis[cid]
        if c["base_exact"] == 0 or c["base_non_exact"] == 0:
            print(f"  {cid:<14}: single-class ({c['base_exact']}/16 exact) -> within-ckpt AUROC N/A")
            continue
        def _fmt(d):
            return f"{d['auroc']:.3f}(p={d['p_peak']:.3f})@L{d['layer']}" if d["auroc"] is not None else "N/A"
        print(
            f"  {cid:<14} ({c['base_exact']}E vs {c['base_non_exact']}W) | "
            f"L1={_fmt(pk['L1_sc_fixed_dir'])} | "
            f"L2={_fmt(pk['L2_sc_subspace3'])} | "
            f"L3_cos={_fmt(pk['L3_sc_neg_cross_cos'])} | "
            f"L3_chiD={_fmt(pk['L3_sc_chirality_d'])} | "
            f"L3_chiGap={_fmt(pk['L3_sc_chirality_gap'])}"
        )

    if "rd_sc" in level4:
        print("\n--- Level 4: North Star Alignment (ΔR_k vs C_hint) & Curved Valley Spread (Scaffold) ---")
        print(f"{'Checkpoint':<14} {'cos@20':>8} {'cos14-23':>9} {'PeakCos':>11} {'dR_Coh@20':>10} {'z0Shift':>8} {'RShift':>8} {'Resp/State':>10} {'Spread/Stk':>10}")
        for cid, v in level4["rd_sc"]["vs_stock_and_hint"].items():
            pk = v["cos_dR_to_Chint_peak"]
            print(
                f"{cid:<14} {v['cos_dR_to_Chint_ffn20']:>+8.4f} {v['cos_dR_to_Chint_shell14_23']:>+9.4f} "
                f"{pk['cos']:>+6.3f}@L{pk['layer']:<2} {v['dR_cross_problem_coherence_ffn20']:>+10.4f} "
                f"{v['rel_z0_shift_ffn20']:>8.4f} {v['rel_rd_shift_ffn20']:>8.4f} "
                f"{v['response_to_state_selectivity_ffn20']:>10.2f}x {v['spread_ratio_vs_stock_ffn20']:>9.3f}x"
            )
    print(f"\nSaved full JSON: {res_dir / 'p2_full_analysis.json'}")


if __name__ == "__main__":
    main()
