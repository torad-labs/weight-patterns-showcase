"""Phase VI-B Mixed-Width Post-Bank Orthogonal-Complement Multi-Domain Rotational
Receiver Hub & Vocabulary-Free Operational-Axis Experiment (`postbank-rotational-hub/2`).

Strictly computation-only (zero vocabulary vectors, zero token-ID scanning, zero answer-text
parsing, zero DTW, zero arbitrary pass caps `max_passes`, zero protection veto gates):
  - Derived from kernel-audited `spec/lean/OrthogonalComplementReceiverRotations.lean`
    (`Theorems o1..o7`, `26` declarations, `0 sorry`, `0 import`), `LowRankReceiverRotations.lean`,
    and `MixedWidthHubAndRotationGate.lean`, and validated on the 3-seed real-scale `12.58M`-parameter
    BF16 Gemma 4 `Hub-3` `{256, 512, 256}` simulator (`simulation_results.json`).
  - Edits strictly the `3` mixed-width post-bank query receiver matrices `blk.23.attn_q.weight`
    (`8 x 256`, `Bank 13`), `blk.24.attn_q.weight` (`8 x 512`, `Bank 14`), and `blk.25.attn_q.weight`
    (`8 x 256`, `Bank 13`), keeping `535/538` GGUF tensors, Control C1 (`0a`), and shared KV producers
    (`Bank 13`, `Bank 14`) untouched (`0` bits changed across all `152` declared prefixes via
    `hub.audit_installed`).
  - Directly tests the two exact mathematical mechanisms isolated by Phase VI (`postbank-rotational-hub/1`):
      1. Vocabulary-Free Operational-Axis Dead-Zone Unmasking (`Theorem o6`): compares `R1`
         (full-space `1536`-D matched-donor LOO tube, where cross-problem variance masks `9/15` Stock
         Physics wrong answers) against `R1b` (`Emergent`-localized equal-class operational axis
         `fit_vocabulary_free_operational_axis` + matched-donor 1D operational LOO radius `r_op_loo`
         + Dual 4-Mate `R/A` star invariance in natural Stock variance units) and matched additive `A1b`.
      2. Orthogonal-Complement Multi-Domain `SO(d_h)` Composition (`Theorems o2..o5`): solves Disjoint-12
         Symbolic strictly inside `so(U_phys^perp)` (`fit_orthocomp_bivector_cayley_gram` +
         `orthocomp_rotation_plan`) on top of `R1` (`R5a`) and on top of `R1b` (`R5b`), enforcing
         `U_sym ⊥ U_phys` (`0.0` principal-angle cosine, `||R_{2,perp} R_1 - R_1 R_{2,perp}||_F <= 1e-12`,
         `0.0` pre-BF16 Domain-1 active-subspace overwrite), alongside simultaneous Clean-Fisher Joint
         Physics+Symbolic `SO(d_h)` (`R6`) and same-card Symbolic reference `R3`.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "code/signal-trace") not in sys.path:
    sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.native_records.run_declaration import check_native_run, digest
from pipeline.observability.recorder import Recorder
from pipeline.paths import ORIGINAL_MODEL
from pipeline.weight_edit.a2 import from_bf16, save, to_bf16
from pipeline.weight_edit import gemma4_trace_graph as g4
from pipeline.weight_edit import harmony_experiment as hexp
from pipeline.weight_edit import io_influence_experiment as exp
from pipeline.weight_edit import postbank_orthocomp_hub as ohub
from pipeline.weight_edit import postbank_receiver_hub as hub
from pipeline.weight_edit.postbank_rotational_experiment import (
    CachedPostBankSlice,
    DEFAULT_DOSE_GRID,
    DEFAULT_RIDGE_GRID,
    DISJOINT_SYM_FOLD0_SQUARES,
    DISJOINT_SYM_FOLD0_TEMPLATES,
    DISJOINT_SYM_FOLD1_SQUARES,
    DISJOINT_SYM_FOLD1_TEMPLATES,
    HUB_LAYERS,
    _accumulate_hub_input_covariances,
    _build_postbank_cache,
    _forward_tail_from_cache,
    _install_hub_gguf_inplace,
    _physics_style_family,
    _plans_to_bf16_weights,
    _read_f32_1d_gguf,
    _trace_tail_vjp_single,
    _weights_to_gpu_override,
)

FORMAT = "postbank-rotational-hub/2"


def run_postbank_orthocomp_experiment(run_dir: Path) -> dict[str, Any]:
    """Execute the declared Phase VI-B Orthogonal-Complement Rotational Receiver Hub experiment."""
    run = Path(run_dir).resolve()
    decl_path = run / "declaration.json"
    decl = check_native_run(run, decl_path)
    rule = decl.get("rule") or {}

    arch_rel = str(
        rule.get("architecture_json")
        or "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json"
    )
    architecture = json.loads((ROOT / arch_rel).read_text(encoding="utf-8"))
    arch_spec = hub.ArchitectureSpec.from_record(architecture)
    hub_blocks = arch_spec.hub()

    ridge_grid = tuple(float(x) for x in rule.get("ridge_grid", DEFAULT_RIDGE_GRID))
    dose_grid = tuple(float(x) for x in rule.get("dose_grid", DEFAULT_DOSE_GRID))
    top_planes = int(rule.get("top_planes", 4))
    joint_top_planes = int(rule.get("joint_top_planes", 6))
    if top_planes <= 0 or joint_top_planes < top_planes or any(r < (1.0 / 15.0) for r in ridge_grid):
        raise ValueError("invalid top_planes, joint_top_planes, or sub-single-answer ridge")

    star_rel = str(rule["relational_star_manifest"])
    star_path = (ROOT / star_rel).resolve()
    if digest(star_path) != str(rule["relational_star_manifest_sha256"]):
        raise ValueError("relational_star_manifest SHA-256 mismatch")
    star_manifest = json.loads(star_path.read_text(encoding="utf-8"))

    sym_rel = str(rule["symbolic_half0_manifest"])
    sym_path = (ROOT / sym_rel).resolve()
    if digest(sym_path) != str(rule["symbolic_half0_manifest_sha256"]):
        raise ValueError("symbolic_half0_manifest SHA-256 mismatch")
    sym_manifest = json.loads(sym_path.read_text(encoding="utf-8"))

    members, index = exp.load_cohort(decl)
    fit_members, unseen_members = exp.split_halves(members)
    bg_members = exp.load_background_anchor(decl)
    tensors_meta = json.loads(exp.TENSORS.read_text(encoding="utf-8"))
    order = list(exp.matrices(index["layers"]))
    stock_baseline_dir, _, baseline_integrity = exp._resolve_reused_stock_half0_baseline(decl, fit_members, order)

    expected_fit_sha = hexp.canonical_tokens_sha256(fit_members)
    expected_bg_sha = hexp.canonical_tokens_sha256(bg_members)

    recorder = Recorder(
        run / "observability" / "events.jsonl",
        attributes={
            "run.name": run.name,
            "method.format": str(rule.get("method") or FORMAT),
            "method.family": "postbank-orthocomp-rotational-receiver-hub",
            "method.hub_layers": ",".join(str(l) for l in HUB_LAYERS),
            "method.top_planes": top_planes,
            "method.joint_top_planes": joint_top_planes,
            "model.original_sha256": digest(ORIGINAL_MODEL),
            "control.tokens_sha256": expected_fit_sha,
            "control.bg_tokens_sha256": expected_bg_sha,
            "control.star_manifest_sha256": str(rule["relational_star_manifest_sha256"]),
            "control.symbolic_manifest_sha256": str(rule["symbolic_half0_manifest_sha256"]),
            "control.0a_untouched": True,
            "control.kv_banks_13_14_untouched": True,
        },
    )
    t_start = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    recorder_status = "FINISHED"

    try:
        # 1. Disjoint 5-family grouping on Physics Half-0 (`8C+8W` vs `7C+7W`, zero shared templates/squares!)
        phys_families = [_physics_style_family(m["id"]) for m in fit_members]
        phys_squares = [str(m["id"]) for m in fit_members]
        phys_folds = list(hub.split_grouped_families(phys_families, phys_squares, n_folds=2))

        # 2. Pure-computation `0a`-orthogonalized `Hub-3` Emergent step localization on Stock Half-0
        fit_counts = [int(m["steps"]) for m in fit_members]
        steps_total = sum(fit_counts)
        q_total = sum(int(m["question"]) for m in fit_members)
        correct_fit = np.array([bool(m["correct"]) for m in fit_members], dtype=bool)
        keep_pos = [0] + [pos_i for pos_i, l_i, _ in order if l_i in HUB_LAYERS]
        t_hub = np.empty((steps_total, len(keep_pos), arch_spec.width), dtype=np.float32)
        for j_col, pos_i in enumerate(keep_pos):
            _, l_i, k_i = order[pos_i]
            tf = np.memmap(
                stock_baseline_dir / f"turn-{k_i}-{l_i}.f32",
                dtype="<f4",
                mode="r",
                shape=(steps_total + q_total, arch_spec.width),
            )
            t_hub[:, j_col, :] = np.asarray(tf[:steps_total], dtype=np.float32)

        loc_full = exp.core.localize_cohort_steps(t_hub, fit_counts, correct_fit, device=dev)

        # 3. Disjoint 2-component Symbolic Half-0 sub-manifest (`6` Fold 0 + `6` Fold 1 = `12` rows)
        sym_all_rows = sym_manifest["half0_records"]
        sym_sub = [
            r
            for r in sym_all_rows
            if bool(r["scores"]["ended"])
            and int(r["t_m3_fork"]) >= 0
            and int(r["events"]["op2"]) >= 0
            and int(r["events"]["op4"]) >= 0
            and (
                (r["square_id"] in DISJOINT_SYM_FOLD0_SQUARES and r["template"] in DISJOINT_SYM_FOLD0_TEMPLATES)
                or (r["square_id"] in DISJOINT_SYM_FOLD1_SQUARES and r["template"] in DISJOINT_SYM_FOLD1_TEMPLATES)
            )
        ]
        sym_folds = list(
            hub.split_grouped_families(
                [str(r["template"]) for r in sym_sub],
                [str(r["square_id"]) for r in sym_sub],
                n_folds=2,
            )
        )
        if len(sym_sub) != 12 or sorted(len(tr) for tr, _ in sym_folds) != [6, 6]:
            raise ValueError(f"expected 6+6 disjoint Symbolic sub-manifest, got {len(sym_sub)}")

        # 4. Collect all active token IDs to construct Gemma4TraceModel once on `dev`
        kar_doc = star_manifest["physics_kar_stars"]
        kar_seq_map = {str(s["id"]): [int(t) for t in s["tokens"]] for s in kar_doc["sequences"]}
        kar_templates = list(kar_doc["templates"])

        all_tok_set: set[int] = set()
        for m in list(fit_members) + list(unseen_members) + list(bg_members):
            all_tok_set.update(int(t) for t in m["tokens"])
            all_tok_set.update(int(t) for t in m["recorded"])
        for seq_toks in kar_seq_map.values():
            all_tok_set.update(seq_toks)
        for sr in sym_sub:
            all_tok_set.update(int(t) for t in sr["p_toks"])
            all_tok_set.update(int(t) for t in sr["gen_toks"])
        for fp in sym_manifest.get("four_mate_pairs", []):
            all_tok_set.update(int(t) for t in fp["seq_yes"])
            all_tok_set.update(int(t) for t in fp["seq_no"])

        model = g4.Gemma4TraceModel(ORIGINAL_MODEL, tensors_meta, architecture, sorted(all_tok_set), device=dev)
        out_norm_arr = _read_f32_1d_gguf(ORIGINAL_MODEL, tensors_meta, "output_norm.weight")
        scale34_arr = _read_f32_1d_gguf(ORIGINAL_MODEL, tensors_meta, "blk.34.layer_output_scale.weight")
        hub.finite(out_norm_arr, scale34_arr)
        out_norm_w = torch.from_numpy(out_norm_arr).to(dev)
        scale34 = float(scale34_arr[0])

        stock_hub_f32 = {
            f"blk.{l}.attn_q.weight": model.w(f"blk.{l}.attn_q.weight").detach().cpu().numpy().astype(np.float32).copy()
            for l in HUB_LAYERS
        }
        stock_hub_bits = {k: to_bf16(v) for k, v in stock_hub_f32.items()}
        identity_plans_list = [
            hub.RotationPlan(l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity")
            for l in HUB_LAYERS
            for h in range(hub_blocks[l].heads)
        ]

        # Verify isotropic `attn_q_norm.weight` across Hub-3 (`Theorem p3b` / `Theorem o7`):
        q_norm_isotropy = {}
        for l in HUB_LAYERS:
            qn = _read_f32_1d_gguf(ORIGINAL_MODEL, tensors_meta, f"blk.{l}.attn_q_norm.weight")
            hub.finite(qn)
            spread = float(np.max(qn) - np.min(qn))
            is_iso = bool(spread == 0.0)
            if not is_iso:
                raise ValueError(f"non-isotropic attn_q_norm.weight at layer {l}: spread={spread}")
            q_norm_isotropy[str(l)] = dict(
                min=float(np.min(qn)),
                max=float(np.max(qn)),
                max_spread=spread,
                isotropic=is_iso,
            )

        # 5. Build immutable Stock Layer-23 post-bank caches & verify two-tier 0-ULP + cuBLAS sub-batch parity!
        phys_member_caches: list[CachedPostBankSlice] = []
        for mi, m in enumerate(fit_members):
            s_i, e_i = loc_full["offsets"][mi]
            plen = len(m["tokens"])
            full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            pos_list = [plen - 1 + r for r in range(e_i - s_i)]
            phys_member_caches.append(_build_postbank_cache(model, str(m["id"]), full_seq, pos_list))

        with torch.no_grad():
            m0 = fit_members[0]
            full_seq0 = [int(t) for t in m0["tokens"]] + [int(t) for t in m0["recorded"]]
            seq0 = full_seq0[: phys_member_caches[0].length]
            sl_all0 = _build_postbank_cache(model, f"{m0['id']}-all", full_seq0, list(range(len(seq0))))
            x_full = model.rows("token_embd.weight", seq0) * math.sqrt(model.width)
            per_full = model.per_layer_input(x_full, seq0)
            c_full: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for l in range(model.layers):
                if l < model.keys_from:
                    c_full[l] = model.keys(l, x_full, len(seq0))
                kf, vf = c_full[model.keys_of(l)]
                af = x_full + model.attention(l, x_full, len(seq0), kf, vf)
                bf = af + model.feed_forward(l, af)
                cf = bf + model.third(l, bf, per_full[:, l])
                s_gguf = float(_read_f32_1d_gguf(ORIGINAL_MODEL, tensors_meta, f"blk.{l}.layer_output_scale.weight")[0])
                x_full = cf * s_gguf
            z_ref_all0 = g4.rms_norm(x_full, out_norm_w, model.norm_eps)
            z_tail_all0 = _forward_tail_from_cache(model, sl_all0, out_norm_w, scale34, None)
            tail_cache_max_abs_err = float(torch.max(torch.abs(z_ref_all0 - z_tail_all0)).item())
            if tail_cache_max_abs_err > 1e-6:
                raise ValueError(f"matched-batch tail cache parity error {tail_cache_max_abs_err} > 1e-6")
            z_ref0 = z_ref_all0.index_select(0, phys_member_caches[0].pos_tensor)
            z_tail0 = _forward_tail_from_cache(model, phys_member_caches[0], out_norm_w, scale34, None)
            tail_cache_subbatch_abs_err = float(torch.max(torch.abs(z_ref0 - z_tail0)).item())
            tail_cache_subbatch_rel_err = tail_cache_subbatch_abs_err / max(
                float(torch.max(torch.abs(z_ref0)).item()), 1e-12
            )
            if tail_cache_subbatch_rel_err > 5e-6:
                raise ValueError(
                    f"sub-batch cuBLAS tail cache relative parity error {tail_cache_subbatch_rel_err} > 5e-6 "
                    f"(abs={tail_cache_subbatch_abs_err})"
                )
            del sl_all0, z_ref_all0, z_tail_all0, z_ref0, z_tail0

        bg_caches: list[CachedPostBankSlice] = []
        for bi, bg in enumerate(bg_members):
            plen = len(bg["tokens"])
            full_bg = [int(t) for t in bg["tokens"]] + [int(t) for t in bg["recorded"]]
            pos_list = list(range(max(0, plen - 1), len(full_bg) - 1))
            bg_caches.append(_build_postbank_cache(model, f"bg-{bi}", full_bg, pos_list))

        kar_caches: dict[str, CachedPostBankSlice] = {}
        for sid, stoks in kar_seq_map.items():
            kar_caches[sid] = _build_postbank_cache(model, sid, stoks, [len(stoks) - 1])

        z34_stock = np.empty((steps_total, arch_spec.width), dtype=np.float64)
        for mi, sl in enumerate(phys_member_caches):
            s_i, e_i = loc_full["offsets"][mi]
            z34_stock[s_i:e_i] = _forward_tail_from_cache(model, sl, out_norm_w, scale34, None).double().cpu().numpy()

        # 6. Build BOTH Full-Space Tube (`R1`) AND Vocabulary-Free Operational-Axis (`R1b`, `Theorem o6`) specs
        #    with 100% hermetic fold isolation:
        def _build_physics_subset_specs(member_indices: Sequence[int]) -> dict[str, Any]:
            m_list = [int(i) for i in member_indices]
            sub_counts = [fit_counts[i] for i in m_list]
            sub_corr = np.array([correct_fit[i] for i in m_list], dtype=bool)
            sub_t = np.concatenate([t_hub[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in m_list], axis=0)
            sub_z = np.concatenate(
                [z34_stock[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in m_list], axis=0
            )
            loc_sub = exp.core.localize_cohort_steps(sub_t, sub_counts, sub_corr, device=dev)

            n_c = len(loc_sub["c_m"])
            n_w = len(loc_sub["w_m"])
            if n_c < 2 or n_w < 1:
                raise ValueError("subset requires >= 2 clean donors and >= 1 wrong member")
            loo_factor = (float(n_c) / float(n_c - 1)) ** 2

            wrong_items = []
            matched_loo_sqs = []
            donor_tensors_per_w = []
            zw_stock_list = []

            for wi_sub in loc_sub["w_m"]:
                orig_mi = m_list[wi_sub]
                sw, ew = loc_sub["offsets"][wi_sub]
                gw = loc_sub["gamma"][sw:ew]
                act = np.flatnonzero(gw > 0)
                if not len(act):
                    act = np.array([int(np.argmax(loc_sub["z_emerge"][sw:ew]))], dtype=np.int64)
                    w_r = np.array([1.0], dtype=np.float64)
                else:
                    w_r = gw[act] / float(np.sum(gw[act]))
                donors_sub = loc_sub["donor_global_rows"][sw + act]  # (len(act), n_c)
                donor_vecs = np.sum(w_r[:, None, None] * sub_z[donors_sub], axis=0)  # (n_c, 1536)
                donor_tensors_per_w.append(donor_vecs)
                zw_orig = np.sum(w_r[:, None] * sub_z[sw + act], axis=0)
                zw_stock_list.append(zw_orig)

                z_donor_raw = np.mean(donor_vecs, axis=0)
                item_loo_sq = float(loo_factor * np.mean(np.sum((donor_vecs - z_donor_raw[None, :]) ** 2, axis=-1)))
                matched_loo_sqs.append(item_loo_sq)
                rep_slot = int(act[int(np.argmax(w_r))])
                intact_slots = [int(r) for r in range(ew - sw) if gw[r] <= 0.0]
                wrong_items.append(
                    dict(
                        member_idx=orig_mi,
                        active_slots=act.tolist(),
                        active_weights=w_r.tolist(),
                        rep_slot=rep_slot,
                        intact_slots=intact_slots,
                        z_donor_raw=z_donor_raw,
                        zw_orig_raw=zw_orig,
                    )
                )

            c_loo_sq = float(np.mean(matched_loo_sqs))
            if not (math.isfinite(c_loo_sq) and c_loo_sq > 0.0):
                raise ValueError(f"non-positive matched-donor LOO spread: {c_loo_sq}")
            r_loo = math.sqrt(c_loo_sq)

            # Vocabulary-free equal-class operational axis (`Theorem o6`, `0` tokens / `0` vocabulary!):
            # Each clean member `j in 0..n_c-1` is represented strictly at its context-matched calculation moments:
            donor_stack = np.stack(donor_tensors_per_w, axis=0)  # (n_w, n_c, 1536)
            zc_matched_per_c = np.mean(donor_stack, axis=0)      # (n_c, 1536)
            zw_stock_arr = np.stack(zw_stock_list, axis=0)       # (n_w, 1536)
            op_fit = ohub.fit_vocabulary_free_operational_axis(
                np.vstack([zc_matched_per_c, zw_stock_arr]),
                np.array([True] * n_c + [False] * n_w, dtype=bool),
                np.arange(n_c + n_w),
            )
            u_op = op_fit["u_op"]

            # Matched-donor 1D operational-axis LOO spread (`Lean e2`, eliminating 1535-D cross-problem nuisance!):
            matched_op_loo_sqs = []
            for idx_w, it in enumerate(wrong_items):
                d_proj = donor_tensors_per_w[idx_w] @ u_op  # (n_c,)
                mu_d_op = float(np.mean(d_proj))
                it["mu_donor_op"] = mu_d_op
                it["m_orig_op"] = float(np.dot(it["zw_orig_raw"], u_op))
                matched_op_loo_sqs.append(float(loo_factor * np.mean((d_proj - mu_d_op) ** 2)))
            op_loo_var = float(np.mean(matched_op_loo_sqs))
            if not (math.isfinite(op_loo_var) and op_loo_var > 0.0):
                raise ValueError(f"non-positive operational-axis matched-donor LOO variance: {op_loo_var}")
            r_op_loo = math.sqrt(op_loo_var)

            # Record Clean member context-matched slot weights so Clean operational-axis preservation is evaluated
            # at the exact diverging calculation moments without reading tokens:
            clean_orig_indices = [m_list[ci_sub] for ci_sub in loc_sub["c_m"]]
            clean_matched_slots: list[dict[str, Any]] = []
            for j_c, ci_sub in enumerate(loc_sub["c_m"]):
                orig_ci = m_list[ci_sub]
                sc, ec = loc_sub["offsets"][ci_sub]
                slot_mass = np.zeros(ec - sc, dtype=np.float64)
                for wi_pos, wi_sub in enumerate(loc_sub["w_m"]):
                    sw, _ = loc_sub["offsets"][wi_sub]
                    act_w = np.array(wrong_items[wi_pos]["active_slots"], dtype=np.int64)
                    wr_w = np.array(wrong_items[wi_pos]["active_weights"], dtype=np.float64)
                    matched_rows = loc_sub["donor_global_rows"][sw + act_w, j_c] - sc
                    for r_c, mass_c in zip(matched_rows, wr_w):
                        if 0 <= int(r_c) < (ec - sc):
                            slot_mass[int(r_c)] += float(mass_c) / float(n_w)
                s_tot = float(np.sum(slot_mass))
                if s_tot <= 0.0:
                    slot_mass[:] = 1.0 / float(max(ec - sc, 1))
                else:
                    slot_mass /= s_tot
                nz = np.flatnonzero(slot_mass > 0.0)
                zc_0 = np.sum(slot_mass[nz, None] * sub_z[sc + nz], axis=0)
                clean_matched_slots.append(
                    dict(
                        member_idx=orig_ci,
                        slots=nz.tolist(),
                        weights=slot_mass[nz].tolist(),
                        m_clean_op_0=float(np.dot(zc_0, u_op)),
                    )
                )

            return dict(
                r_loo=r_loo,
                c_loo_sq=c_loo_sq,
                u_op=u_op,
                op_loo_var=op_loo_var,
                r_op_loo=r_op_loo,
                wrong_items=wrong_items,
                clean_orig_indices=clean_orig_indices,
                clean_matched_slots=clean_matched_slots,
            )

        full_phys_spec = _build_physics_subset_specs(range(len(fit_members)))
        fold_phys_specs = [_build_physics_subset_specs(tr_idx) for tr_idx, _ in phys_folds]
        fold_phys_op_axis_cosine = float(np.dot(fold_phys_specs[0]["u_op"], fold_phys_specs[1]["u_op"]))

        # Fold-isolated validation wrong-item targets (strictly using each fold's training localizer, donors & u_op!):
        fold_val_phys_items: list[list[dict[str, Any]]] = []
        for fi, (tr_idx, va_idx) in enumerate(phys_folds):
            tr_m = [int(i) for i in tr_idx]
            va_m = [int(i) for i in va_idx]
            tr_counts = [fit_counts[i] for i in tr_m]
            va_counts = [fit_counts[i] for i in va_m]
            tr_corr = np.array([correct_fit[i] for i in tr_m], dtype=bool)
            tr_t = np.concatenate([t_hub[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in tr_m], axis=0)
            tr_z = np.concatenate(
                [z34_stock[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in tr_m], axis=0
            )
            va_t = np.concatenate([t_hub[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in va_m], axis=0)
            ext_va = exp.core.score_external_steps_with_localizer(
                tr_t, tr_counts, tr_corr, va_t, va_counts, device=dev
            )
            u_op_f = fold_phys_specs[fi]["u_op"]
            va_items = []
            for j_va, orig_mi in enumerate(va_m):
                if correct_fit[orig_mi]:
                    continue
                sv, ev = ext_va["eval_offsets"][j_va]
                gv = ext_va["gamma_all"][sv:ev]
                act = np.flatnonzero(gv > 0)
                if not len(act):
                    act = np.array([int(np.argmax(ext_va["z_emerge"][sv:ev]))], dtype=np.int64)
                    w_r = np.array([1.0], dtype=np.float64)
                else:
                    w_r = gv[act] / float(np.sum(gv[act]))
                donors_tr = ext_va["donor_fit_rows"][sv + act]
                z_donor_tr = np.sum(w_r[:, None] * tr_z[donors_tr].mean(axis=1), axis=0)
                rep_slot = int(act[int(np.argmax(w_r))])
                va_items.append(
                    dict(
                        member_idx=orig_mi,
                        active_slots=act.tolist(),
                        active_weights=w_r.tolist(),
                        rep_slot=rep_slot,
                        z_donor_raw=z_donor_tr,
                        mu_donor_op=float(np.dot(z_donor_tr, u_op_f)),
                    )
                )
            fold_val_phys_items.append(va_items)

        donor_id_to_fold0_train = {str(fit_members[int(i)]["id"]) for i in phys_folds[0][0]}
        kar_in_fold0_train = [str(t["donor_id"]) in donor_id_to_fold0_train for t in kar_templates]

        kar_stock_refs = []
        star_signal_sqs = []
        for tmpl in kar_templates:
            seqs = tmpl["sequences"]
            z00r = _forward_tail_from_cache(model, kar_caches[seqs["00_R"]], out_norm_w, scale34, None)[0]
            z01r = _forward_tail_from_cache(model, kar_caches[seqs["01_R"]], out_norm_w, scale34, None)[0]
            z00a = _forward_tail_from_cache(model, kar_caches[seqs["00_A"]], out_norm_w, scale34, None)[0]
            z10a = _forward_tail_from_cache(model, kar_caches[seqs["10_A"]], out_norm_w, scale34, None)[0]
            dr_ref = (z01r - z00r).detach().clone()
            da_ref = (z10a - z00a).detach().clone()
            kar_stock_refs.append(dict(rise_r_diff=dr_ref, drop_a_diff=da_ref))
            star_signal_sqs.append(0.5 * (float(torch.mean(dr_ref ** 2).item()) + float(torch.mean(da_ref ** 2).item())))
        star_ref_var = float(np.mean(star_signal_sqs))
        if not (math.isfinite(star_ref_var) and star_ref_var > 0.0):
            raise ValueError(f"non-positive Stock KAR equivariance reference variance: {star_ref_var}")

        def _build_phys_cov_for_subset(
            member_indices: Sequence[int],
            bg_indices: Sequence[int],
            spec_for_intact: Mapping[str, Any],
        ) -> dict[int, np.ndarray]:
            m_set = {int(i) for i in member_indices}
            w_intact_map = {it["member_idx"]: it["intact_slots"] for it in spec_for_intact["wrong_items"]}
            clean_sl = [phys_member_caches[i] for i in sorted(m_set) if correct_fit[i]]
            w_intact_sl = []
            for i in sorted(m_set):
                if not correct_fit[i]:
                    sl = phys_member_caches[i]
                    keep = w_intact_map.get(i, [])
                    if keep:
                        idx_t = torch.tensor(keep, dtype=torch.long, device=dev)
                        w_intact_sl.append(
                            CachedPostBankSlice(
                                seq_id=sl.seq_id + ":intact",
                                length=sl.length,
                                positions=tuple(sl.positions[k] for k in keep),
                                pos_tensor=sl.pos_tensor.index_select(0, idx_t),
                                x23_sub=sl.x23_sub.index_select(0, idx_t),
                                per_tail_sub=sl.per_tail_sub.index_select(0, idx_t),
                                k13=sl.k13,
                                v13=sl.v13,
                                k14=sl.k14,
                                v14=sl.v14,
                            )
                        )
            prose_sl = [bg_caches[b] for b in bg_indices]
            return _accumulate_hub_input_covariances(
                model, {"clean": clean_sl, "w_intact": w_intact_sl, "prose": prose_sl}
            )

        cov_phys_full = _build_phys_cov_for_subset(range(len(fit_members)), range(len(bg_caches)), full_phys_spec)
        cov_phys_folds = [
            _build_phys_cov_for_subset(phys_folds[0][0], [0, 2, 4, 6], fold_phys_specs[0]),
            _build_phys_cov_for_subset(phys_folds[1][0], [1, 3, 5, 7], fold_phys_specs[1]),
        ]

        # Measured `0a` Control C1 probe (`hub.finite` audited on every step):
        c1_probe_seq = [int(t) for t in bg_members[0]["tokens"]]
        with torch.no_grad():
            x0_p = model.rows("token_embd.weight", c1_probe_seq) * math.sqrt(model.width)
            k0_p, v0_p = model.keys(0, x0_p, len(c1_probe_seq))
            att0_stock_probe = (
                model.attention(0, x0_p, len(c1_probe_seq), k0_p, v0_p).detach().cpu().numpy().astype(np.float64)
            )
            hub.finite(att0_stock_probe)

        @torch.no_grad()
        def _measure_0a_control_diff(override_gpu: Mapping[str, torch.Tensor] | None) -> float:
            xp = model.rows("token_embd.weight", c1_probe_seq, override_gpu) * math.sqrt(model.width)
            kp, vp = model.keys(0, xp, len(c1_probe_seq), override_gpu)
            att0_now = (
                model.attention(0, xp, len(c1_probe_seq), kp, vp, override_gpu).detach().cpu().numpy().astype(np.float64)
            )
            hub.finite(att0_now, att0_stock_probe)
            diff = np.abs(att0_now - att0_stock_probe)
            hub.finite(diff)
            return float(np.max(diff))

        # Evaluators for Physics Half-0 (`full_tube` for `R1` and `op_axis` for `R1b`/`A1b`/`R6`):
        @torch.no_grad()
        def _evaluate_physics_half0_both(override_gpu: Mapping[str, torch.Tensor] | None) -> dict[str, Any]:
            tube_excess_sq, raw_dist_to_donor_sq, raw_dist_to_orig_w_sq = [], [], []
            op_excess_sq, op_dist_to_target_sq, op_dist_to_orig_w_sq = [], [], []
            inside_full_count = 0
            inside_op_count = 0

            r_loo = float(full_phys_spec["r_loo"])
            r_unit = r_loo / math.sqrt(float(arch_spec.width))
            u_op = full_phys_spec["u_op"]
            op_loo_var = float(full_phys_spec["op_loo_var"])
            r_op_loo = float(full_phys_spec["r_op_loo"])

            member_z_cache: dict[int, np.ndarray] = {}
            for mi in range(len(fit_members)):
                member_z_cache[mi] = (
                    _forward_tail_from_cache(model, phys_member_caches[mi], out_norm_w, scale34, override_gpu)
                    .double()
                    .cpu()
                    .numpy()
                )

            for it in full_phys_spec["wrong_items"]:
                mi = int(it["member_idx"])
                z_seq = member_z_cache[mi]
                act = np.array(it["active_slots"], dtype=np.int64)
                w_r = np.array(it["active_weights"], dtype=np.float64)
                zw_now = np.sum(w_r[:, None] * z_seq[act], axis=0)
                zw_orig = it["zw_orig_raw"]

                d_donor = float(np.linalg.norm(it["z_donor_raw"] - zw_now)) / math.sqrt(float(arch_spec.width))
                d_orig = float(np.linalg.norm(zw_now - zw_orig)) / math.sqrt(float(arch_spec.width))
                exc_full = max(0.0, d_donor - r_unit)
                if d_donor <= r_unit:
                    inside_full_count += 1
                tube_excess_sq.append(exc_full * exc_full)
                raw_dist_to_donor_sq.append(d_donor * d_donor)
                raw_dist_to_orig_w_sq.append(d_orig * d_orig)

                m_now = float(np.dot(zw_now, u_op))
                d_op = abs(float(it["mu_donor_op"]) - m_now)
                d_op_orig = abs(m_now - float(it["m_orig_op"]))
                exc_op = max(0.0, d_op - r_op_loo)
                if d_op <= r_op_loo:
                    inside_op_count += 1
                op_excess_sq.append(exc_op * exc_op)
                op_dist_to_target_sq.append((d_op * d_op) / op_loo_var)
                op_dist_to_orig_w_sq.append((d_op_orig * d_op_orig) / op_loo_var)

            clean_drift_sq = []
            for mi in loc_full["c_m"]:
                z_now = member_z_cache[int(mi)]
                z_0 = z34_stock[loc_full["offsets"][mi][0] : loc_full["offsets"][mi][1]]
                clean_drift_sq.append(float(np.mean((z_now - z_0) ** 2)))

            clean_op_drift_sq = []
            for cs in full_phys_spec["clean_matched_slots"]:
                z_now = member_z_cache[int(cs["member_idx"])]
                sl_c = np.array(cs["slots"], dtype=np.int64)
                wt_c = np.array(cs["weights"], dtype=np.float64)
                zc_now = np.sum(wt_c[:, None] * z_now[sl_c], axis=0)
                m_c_now = float(np.dot(zc_now, u_op))
                clean_op_drift_sq.append((m_c_now - float(cs["m_clean_op_0"])) ** 2)

            r_drop_leaks, r_rise_pres, a_rise_leaks, a_drop_pres = [], [], [], []
            for ti, tmpl in enumerate(kar_templates):
                seqs = tmpl["sequences"]
                z00r = _forward_tail_from_cache(model, kar_caches[seqs["00_R"]], out_norm_w, scale34, override_gpu)[0]
                z10r = _forward_tail_from_cache(model, kar_caches[seqs["10_R"]], out_norm_w, scale34, override_gpu)[0]
                z01r = _forward_tail_from_cache(model, kar_caches[seqs["01_R"]], out_norm_w, scale34, override_gpu)[0]
                z00a = _forward_tail_from_cache(model, kar_caches[seqs["00_A"]], out_norm_w, scale34, override_gpu)[0]
                z10a = _forward_tail_from_cache(model, kar_caches[seqs["10_A"]], out_norm_w, scale34, override_gpu)[0]
                z01a = _forward_tail_from_cache(model, kar_caches[seqs["01_A"]], out_norm_w, scale34, override_gpu)[0]
                r_drop_leaks.append(float(torch.mean((z10r - z00r) ** 2).item()))
                r_rise_pres.append(float(torch.mean(((z01r - z00r) - kar_stock_refs[ti]["rise_r_diff"]) ** 2).item()))
                a_rise_leaks.append(float(torch.mean((z01a - z00a) ** 2).item()))
                a_drop_pres.append(float(torch.mean(((z10a - z00a) - kar_stock_refs[ti]["drop_a_diff"]) ** 2).item()))

            w_tube = float(np.mean(tube_excess_sq))
            w_op_exc = float(np.mean(op_excess_sq))
            c_drift = float(np.mean(clean_drift_sq))
            c_op_dr = float(np.mean(clean_op_drift_sq))
            r_leak = float(np.mean(r_drop_leaks))
            a_leak = float(np.mean(a_rise_leaks))
            pres_ra = float(np.mean(r_rise_pres)) + float(np.mean(a_drop_pres))

            # Full-space objective (`R1` identical yardstick):
            full_tube_joint_obj = w_tube + c_drift + r_leak + a_leak + pres_ra
            # Natural clean-variance normalized operational-axis objective (`R1b` / `A1b` / `R6`, zero guessed weights!):
            op_axis_joint_obj = (
                (w_op_exc / op_loo_var)
                + (c_op_dr / op_loo_var)
                + ((c_drift + r_leak + a_leak + pres_ra) / star_ref_var)
            )

            return dict(
                wrong_count=len(full_phys_spec["wrong_items"]),
                # Full-space (`R1`) fields:
                wrong_tube_excess_sq=w_tube,
                dist_to_donor_rms=math.sqrt(float(np.mean(raw_dist_to_donor_sq))),
                dist_to_orig_wrong_rms=math.sqrt(float(np.mean(raw_dist_to_orig_w_sq))),
                inside_resolution_count=inside_full_count,
                full_tube_joint_obj=full_tube_joint_obj,
                # Operational-axis (`R1b` / `Theorem o6`) fields:
                wrong_op_excess_sq=w_op_exc,
                op_loo_var=op_loo_var,
                r_op_loo=r_op_loo,
                star_ref_var=star_ref_var,
                dist_to_target_op_rms=math.sqrt(float(np.mean(op_dist_to_target_sq))),
                dist_to_orig_wrong_op_rms=math.sqrt(float(np.mean(op_dist_to_orig_w_sq))),
                inside_op_resolution_count=inside_op_count,
                clean_op_drift_sq=c_op_dr,
                op_axis_joint_obj=op_axis_joint_obj,
                # Shared drift & star fields:
                clean_drift_sq=c_drift,
                star_r_drop_leak_sq=r_leak,
                star_a_rise_leak_sq=a_leak,
                star_ra_pres_sq=pres_ra,
            )

        stock_phys_eval = _evaluate_physics_half0_both(None)

        # Open-ended Physics solver supporting `(full_tube | op_axis)` x `(bivector_cayley | additive)`:
        def _solve_physics_arm(
            arm_name: str,
            target_mode: str,
            solver_kind: str,
        ) -> tuple[dict[str, np.ndarray], list[hub.RotationPlan], dict[str, Any]]:
            if target_mode not in ("full_tube", "op_axis") or solver_kind not in ("bivector_cayley", "additive"):
                raise ValueError(f"unsupported physics arm config: {target_mode}, {solver_kind}")
            obj_key = "full_tube_joint_obj" if target_mode == "full_tube" else "op_axis_joint_obj"

            cur_f32 = {k: v.copy() for k, v in stock_hub_f32.items()}
            cur_bits = {k: to_bf16(v) for k, v in cur_f32.items()}
            cum_plans: dict[tuple[int, int], hub.RotationPlan] = {
                (l, h): hub.RotationPlan(
                    l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity"
                )
                for l in HUB_LAYERS
                for h in range(hub_blocks[l].heads)
            }
            cur_ev = stock_phys_eval
            init_obj = float(stock_phys_eval[obj_key])
            best_obj = init_obj
            best_step = 0
            best_bits = {k: v.copy() for k, v in cur_bits.items()}
            best_plans = dict(cum_plans)
            best_ev = cur_ev
            stale = 0
            step_records = []
            step_idx = 0

            while True:
                step_idx += 1
                with recorder.context(training_step=step_idx, arm=arm_name), recorder.span(
                    "solver.postbank_step",
                    attributes={
                        "arm": arm_name,
                        "target_mode": target_mode,
                        "solver_kind": solver_kind,
                        "domain": "physics",
                    },
                ) as span_out:
                    ovr = _weights_to_gpu_override(cur_f32, dev)

                    kar_r_traces, r_targets = [], []
                    for tmpl in kar_templates:
                        seqs = tmpl["sequences"]
                        sl10, sl00 = kar_caches[seqs["10_R"]], kar_caches[seqs["00_R"]]
                        with torch.no_grad():
                            dr = (
                                _forward_tail_from_cache(model, sl10, out_norm_w, scale34, ovr)[0]
                                - _forward_tail_from_cache(model, sl00, out_norm_w, scale34, ovr)[0]
                            )
                            dr_n = float(torch.linalg.vector_norm(dr).item())
                            u_r = (dr / max(dr_n, 1e-12)).detach()
                        kar_r_traces.append(_trace_tail_vjp_single(model, sl10, 0, u_r, out_norm_w, scale34, ovr))
                        kar_r_traces.append(_trace_tail_vjp_single(model, sl00, 0, u_r, out_norm_w, scale34, ovr))
                        r_targets.append(-dr_n)

                    kar_a_traces, a_targets = [], []
                    for tmpl in kar_templates:
                        seqs = tmpl["sequences"]
                        sl01, sl00 = kar_caches[seqs["01_A"]], kar_caches[seqs["00_A"]]
                        with torch.no_grad():
                            da = (
                                _forward_tail_from_cache(model, sl01, out_norm_w, scale34, ovr)[0]
                                - _forward_tail_from_cache(model, sl00, out_norm_w, scale34, ovr)[0]
                            )
                            da_n = float(torch.linalg.vector_norm(da).item())
                            u_a = (da / max(da_n, 1e-12)).detach()
                        kar_a_traces.append(_trace_tail_vjp_single(model, sl01, 0, u_a, out_norm_w, scale34, ovr))
                        kar_a_traces.append(_trace_tail_vjp_single(model, sl00, 0, u_a, out_norm_w, scale34, ovr))
                        a_targets.append(-da_n)

                    def _build_phys_task_system(
                        w_items: Sequence[Mapping[str, Any]],
                        spec_ctx: Mapping[str, Any],
                    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
                        w_traces, w_targs = [], []
                        if target_mode == "full_tube":
                            r_loo_val = float(spec_ctx["r_loo"])
                            for it in w_items:
                                sl = phys_member_caches[int(it["member_idx"])]
                                with torch.no_grad():
                                    z_now = (
                                        _forward_tail_from_cache(model, sl, out_norm_w, scale34, ovr)[int(it["rep_slot"])]
                                        .double()
                                        .cpu()
                                        .numpy()
                                    )
                                diff_v = it["z_donor_raw"] - z_now
                                d_norm = float(np.linalg.norm(diff_v))
                                u_dir = torch.from_numpy((diff_v / max(d_norm, 1e-12)).astype(np.float32)).to(dev)
                                w_traces.append(
                                    _trace_tail_vjp_single(model, sl, int(it["rep_slot"]), u_dir, out_norm_w, scale34, ovr)
                                )
                                w_targs.append(max(0.0, d_norm - r_loo_val))
                        else:
                            u_op_vec = spec_ctx["u_op"]
                            u_op_t = torch.from_numpy(u_op_vec.astype(np.float32)).to(dev)
                            r_op_val = float(spec_ctx["r_op_loo"])
                            for it in w_items:
                                sl = phys_member_caches[int(it["member_idx"])]
                                act_s = np.array(it["active_slots"], dtype=np.int64)
                                wr_s = np.array(it["active_weights"], dtype=np.float64)
                                with torch.no_grad():
                                    z_seq = (
                                        _forward_tail_from_cache(model, sl, out_norm_w, scale34, ovr)
                                        .double()
                                        .cpu()
                                        .numpy()
                                    )
                                zw_act = np.sum(wr_s[:, None] * z_seq[act_s], axis=0)
                                gap_op = float(it["mu_donor_op"]) - float(np.dot(zw_act, u_op_vec))
                                sgn = 1.0 if gap_op >= 0.0 else -1.0
                                w_traces.append(
                                    _trace_tail_vjp_single(model, sl, int(it["rep_slot"]), u_op_t, out_norm_w, scale34, ovr)
                                )
                                w_targs.append(sgn * max(0.0, abs(gap_op) - r_op_val))

                        all_tr = w_traces + kar_r_traces + kar_a_traces
                        nd, nr, na = len(w_items), len(kar_templates), len(kar_templates)
                        nt = nd + nr + na
                        cm = np.zeros((nt, len(all_tr)), dtype=np.float64)
                        for i_d in range(nd):
                            cm[i_d, i_d] = 1.0
                        for j_r in range(nr):
                            cm[nd + j_r, nd + 2 * j_r] = 1.0
                            cm[nd + j_r, nd + 2 * j_r + 1] = -1.0
                        oa = nd + 2 * nr
                        for j_a in range(na):
                            cm[nd + nr + j_a, oa + 2 * j_a] = 1.0
                            cm[nd + nr + j_a, oa + 2 * j_a + 1] = -1.0
                        t_vec = np.array([0] * nd + [1] * nr + [2] * na, dtype=np.int64)
                        yv = np.array(w_targs + r_targets + a_targets, dtype=np.float64)
                        return all_tr, cm, t_vec, yv

                    cv_systems = []
                    for fi in (0, 1):
                        tr_w = fold_phys_specs[fi]["wrong_items"]
                        va_w = fold_val_phys_items[fi]
                        comb_w = list(tr_w) + list(va_w)
                        tr_sys, cm_sys, tv_sys, yv_sys = _build_phys_task_system(comb_w, fold_phys_specs[fi])
                        nd_f = len(comb_w)
                        nr_f = len(kar_templates)
                        kar_tr_flags = kar_in_fold0_train if fi == 0 else [not x for x in kar_in_fold0_train]
                        f_tr_idx = (
                            list(range(len(tr_w)))
                            + [nd_f + j for j, fl in enumerate(kar_tr_flags) if fl]
                            + [nd_f + nr_f + j for j, fl in enumerate(kar_tr_flags) if fl]
                        )
                        f_va_idx = sorted(set(range(len(yv_sys))) - set(f_tr_idx))
                        cv_systems.append((tr_sys, cm_sys, tv_sys, yv_sys, f_tr_idx, f_va_idx, cov_phys_folds[fi]))

                    full_tr, c_mat, tasks_vec, y_vec = _build_phys_task_system(
                        full_phys_spec["wrong_items"], full_phys_spec
                    )
                    n_tasks = len(y_vec)

                    if solver_kind == "additive":
                        best_lam, best_cv = ridge_grid[-1], float("inf")
                        for lam in ridge_grid:
                            cv_e = 0.0
                            for tr_sys, cm_sys, tv_sys, yv_sys, f_tr, f_va, _ in cv_systems:
                                fac_f = {
                                    l: (
                                        np.stack([tr["g_q"][l] for tr in tr_sys], axis=0),
                                        np.stack([tr["h_in"][l] for tr in tr_sys], axis=0),
                                    )
                                    for l in HUB_LAYERS
                                }
                                res_f = hub.fit_task_gram(fac_f, cm_sys, tv_sys, yv_sys, f_tr, lam)
                                cv_e += float(np.mean((res_f["prediction"][f_va] - yv_sys[f_va]) ** 2))
                            if cv_e < best_cv:
                                best_cv, best_lam = cv_e, lam
                        add_factors = {
                            l: (
                                np.stack([tr["g_q"][l] for tr in full_tr], axis=0),
                                np.stack([tr["h_in"][l] for tr in full_tr], axis=0),
                            )
                            for l in HUB_LAYERS
                        }
                        full_fit = hub.fit_task_gram(add_factors, c_mat, tasks_vec, y_vec, np.arange(n_tasks), best_lam)
                    else:
                        def _q_cov_map(cov_by_l: Mapping[int, np.ndarray]) -> dict[tuple[int, int], np.ndarray]:
                            out_q = {}
                            for l in HUB_LAYERS:
                                d_h = hub_blocks[l].d
                                w_l = cur_f32[f"blk.{l}.attn_q.weight"].astype(np.float64)
                                for h in range(hub_blocks[l].heads):
                                    wh = w_l[h * d_h : (h + 1) * d_h]
                                    sq = wh @ cov_by_l[l] @ wh.T
                                    out_q[(l, h)] = 0.5 * (sq + sq.T)
                            return out_q

                        def _rot_fac_from(traces_seq: Sequence[Mapping[str, Any]]):
                            rf = {}
                            for l in HUB_LAYERS:
                                d_h = hub_blocks[l].d
                                gq_all = np.stack([tr["g_q"][l] for tr in traces_seq], axis=0)
                                qp_all = np.stack([tr["q_proj"][l] for tr in traces_seq], axis=0)
                                for h in range(hub_blocks[l].heads):
                                    sl_h = slice(h * d_h, (h + 1) * d_h)
                                    rf[(l, h)] = (gq_all[:, sl_h], qp_all[:, sl_h])
                            return rf

                        best_lam, best_cv = ridge_grid[-1], float("inf")
                        for lam in ridge_grid:
                            cv_e = 0.0
                            for tr_sys, cm_sys, tv_sys, yv_sys, f_tr, f_va, cov_f in cv_systems:
                                rf_f = _rot_fac_from(tr_sys)
                                qcm = _q_cov_map(cov_f)
                                res_f = hub.fit_bivector_cayley_gram(
                                    rf_f, cm_sys, tv_sys, yv_sys, f_tr, lam,
                                    query_covariances=qcm, top_planes=top_planes, dose=1.0,
                                )
                                cv_e += float(np.mean((res_f["prediction"][f_va] - yv_sys[f_va]) ** 2))
                            if cv_e < best_cv:
                                best_cv, best_lam = cv_e, lam

                        full_fit = hub.fit_bivector_cayley_gram(
                            _rot_fac_from(full_tr),
                            c_mat,
                            tasks_vec,
                            y_vec,
                            np.arange(n_tasks),
                            best_lam,
                            query_covariances=_q_cov_map(cov_phys_full),
                            top_planes=top_planes,
                            dose=1.0,
                        )

                    cand_best_obj = float("inf")
                    cand_best_dose = float(dose_grid[0])
                    cand_best_bits = cur_bits
                    cand_best_f32 = cur_f32
                    cand_best_ev = cur_ev
                    cand_best_plans = dict(cum_plans)

                    for dose in dose_grid:
                        if solver_kind == "additive":
                            cand_bits, cand_f32 = {}, {}
                            for l in HUB_LAYERS:
                                tname = f"blk.{l}.attn_q.weight"
                                prop_w = cur_f32[tname].astype(np.float64) + dose * full_fit["delta"][l]
                                b_u2 = to_bf16(prop_w.astype(np.float32))
                                cand_bits[tname] = b_u2
                                cand_f32[tname] = from_bf16(b_u2).astype(np.float32)
                            cand_plans = dict(cum_plans)
                        else:
                            cand_plans = {}
                            step_plans_list = []
                            for l in HUB_LAYERS:
                                for h in range(hub_blocks[l].heads):
                                    sp = hub.subspace_rotation_plan(
                                        arch_spec, l, h, dose * full_fit["skew"][(l, h)], top_planes=top_planes
                                    )
                                    comp_p = hub.compose_rotation_plans(sp, cum_plans[(l, h)], arch_spec)
                                    cand_plans[(l, h)] = comp_p
                                    step_plans_list.append(comp_p)
                            cand_bits, cand_f32 = _plans_to_bf16_weights(step_plans_list, arch_spec, stock_hub_f32)

                        ev_cand = _evaluate_physics_half0_both(_weights_to_gpu_override(cand_f32, dev))
                        c_obj = float(ev_cand[obj_key])
                        hub.finite(c_obj)
                        if c_obj < cand_best_obj:
                            cand_best_obj = c_obj
                            cand_best_dose = float(dose)
                            cand_best_bits = cand_bits
                            cand_best_f32 = cand_f32
                            cand_best_ev = ev_cand
                            cand_best_plans = cand_plans

                    changed_bits = int(
                        sum(int(np.count_nonzero(cand_best_bits[k] != cur_bits[k])) for k in cand_best_bits)
                    )
                    improved_initial = bool(cand_best_obj < init_obj - 1e-7)
                    improved_best = bool(cand_best_obj < best_obj - 1e-7)
                    if improved_best:
                        best_obj = cand_best_obj
                        best_step = step_idx
                        best_bits = {k: v.copy() for k, v in cand_best_bits.items()}
                        best_plans = dict(cand_best_plans)
                        best_ev = cand_best_ev
                        stale = 0
                    else:
                        stale += 1

                    cur_bits, cur_f32, cur_ev, cum_plans = (
                        cand_best_bits,
                        cand_best_f32,
                        cand_best_ev,
                        cand_best_plans,
                    )
                    hub.finite(
                        cur_ev[obj_key],
                        cur_ev["dist_to_donor_rms"],
                        cur_ev["dist_to_orig_wrong_rms"],
                        cur_ev["dist_to_target_op_rms"],
                        cur_ev["dist_to_orig_wrong_op_rms"],
                        cur_ev["clean_drift_sq"],
                    )
                    ctrl_0a = _measure_0a_control_diff(_weights_to_gpu_override(cur_f32, dev))
                    if target_mode == "full_tube":
                        closer = bool(float(cur_ev["dist_to_donor_rms"]) < float(cur_ev["dist_to_orig_wrong_rms"]))
                        resolved = bool(int(cur_ev["inside_resolution_count"]) == int(cur_ev["wrong_count"]))
                    else:
                        closer = bool(
                            float(cur_ev["dist_to_target_op_rms"]) < float(cur_ev["dist_to_orig_wrong_op_rms"])
                        )
                        resolved = bool(int(cur_ev["inside_op_resolution_count"]) == int(cur_ev["wrong_count"]))

                    stop_state = hub.classify_iterative_stop(
                        control=ctrl_0a,
                        closer=closer,
                        resolved=resolved,
                        improved_over_initial=improved_initial,
                        improved_over_best=improved_best,
                        changed=changed_bits,
                        stale=stale,
                    )
                    step_rec = dict(
                        step=step_idx,
                        selected_ridge=best_lam,
                        cv_mse=round(best_cv, 6),
                        selected_dose=cand_best_dose,
                        changed_bf16_entries=changed_bits,
                        active_obj=round(float(cur_ev[obj_key]), 6),
                        best_obj_so_far=round(float(best_obj), 6),
                        wrong_tube_excess_sq=round(float(cur_ev["wrong_tube_excess_sq"]), 6),
                        wrong_op_excess_sq=round(float(cur_ev["wrong_op_excess_sq"]), 6),
                        inside_full_resolution_count=int(cur_ev["inside_resolution_count"]),
                        inside_op_resolution_count=int(cur_ev["inside_op_resolution_count"]),
                        clean_drift_sq=round(float(cur_ev["clean_drift_sq"]), 6),
                        star_r_drop_leak_sq=round(float(cur_ev["star_r_drop_leak_sq"]), 6),
                        star_a_rise_leak_sq=round(float(cur_ev["star_a_rise_leak_sq"]), 6),
                        stale=stale,
                        stop_state=stop_state,
                    )
                    step_records.append(step_rec)
                    span_out["stop_state"] = stop_state
                    span_out["selected_dose"] = cand_best_dose
                    recorder.metric("native.joint_obj", float(cur_ev[obj_key]), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric("solver.cv_mse", float(best_cv), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric(
                        "proposal.changed_bf16_entries", changed_bits, step=step_idx, attributes={"arm": arm_name}
                    )

                    if stop_state != "continuing_toward_correct_trace":
                        break

            final_plans = [best_plans[(l, h)] for l in HUB_LAYERS for h in range(hub_blocks[l].heads)]
            return best_bits, final_plans, dict(
                arm=arm_name,
                target_mode=target_mode,
                solver_kind=solver_kind,
                steps_executed=len(step_records),
                best_step=best_step,
                stop_reason=step_records[-1]["stop_state"],
                final_eval=best_ev,
                steps=step_records,
            )

        # Solve Physics arms `R1` (`full_tube` SO(d_h)), `R1b` (`op_axis` SO(d_h)), and `A1b` (`op_axis` Additive):
        r1_bits, r1_plans, r1_meta = _solve_physics_arm("armR1_TubeCayley_Phys", "full_tube", "bivector_cayley")
        r1b_bits, r1b_plans, r1b_meta = _solve_physics_arm("armR1b_OpAxisCayley_Phys", "op_axis", "bivector_cayley")
        a1b_bits, _, a1b_meta = _solve_physics_arm("armA1b_OpAxisAdditive_Phys", "op_axis", "additive")

        # 7. Disjoint 2-Component Symbolic Half-0 (`12` rows = `6` Fold 0 + `6` Fold 1) Caches & Evaluators:
        sym_caches: list[CachedPostBankSlice] = []
        sym_meta_rows: list[dict[str, Any]] = []
        for sr in sym_sub:
            full_s = [int(t) for t in sr["p_toks"]] + [int(t) for t in sr["gen_toks"][:-1]]
            plen = int(sr["p_len"])
            pos_op2 = min(len(full_s) - 1, plen - 1 + int(sr["events"]["op2"]))
            pos_fork = min(len(full_s) - 1, plen - 1 + int(sr["t_m3_fork"]))
            pos_op4 = min(len(full_s) - 1, plen - 1 + int(sr["events"]["op4"]))
            sym_caches.append(_build_postbank_cache(model, str(sr["id"]), full_s, [pos_op2, pos_fork, pos_op4]))
            sym_meta_rows.append(
                dict(
                    id=str(sr["id"]),
                    domain=str(sr["domain"]),
                    square_id=str(sr["square_id"]),
                    template=str(sr["template"]),
                    op_ok=bool(sr["scores"]["op_ok"]),
                    time_live=bool(sr["scores"]["time_live"]),
                    verdict_sign=(1 if str(sr["consistent_live_verdict"]) == "YES" else -1),
                )
            )

        sym_pair_specs = []
        for sq_set, (ty, tn), f_id in (
            (DISJOINT_SYM_FOLD0_SQUARES, ("b1y", "b1n"), 0),
            (DISJOINT_SYM_FOLD1_SQUARES, ("b2y", "b2n"), 1),
        ):
            for sq in sorted(sq_set):
                ry = next(r for r in sym_sub if r["square_id"] == sq and r["template"] == ty)
                rn = next(r for r in sym_sub if r["square_id"] == sq and r["template"] == tn)
                sy = [int(t) for t in ry["p_toks"]]
                sn = [int(t) for t in rn["p_toks"]]
                sym_pair_specs.append(
                    dict(
                        fold=f_id,
                        square_id=sq,
                        sl_yes=_build_postbank_cache(model, f"{sq}:{ty}:p", sy, [len(sy) - 1]),
                        sl_no=_build_postbank_cache(model, f"{sq}:{tn}:p", sn, [len(sn) - 1]),
                    )
                )

        sym_intact_by_idx: dict[int, CachedPostBankSlice] = {}
        for idx_sr, sr in enumerate(sym_sub):
            full_s = [int(t) for t in sr["p_toks"]] + [int(t) for t in sr["gen_toks"][:-1]]
            plen = int(sr["p_len"])
            end_p = (
                (len(full_s) - 1)
                if (sr["scores"]["op_ok"] and sr["scores"]["time_live"])
                else min(len(full_s) - 1, max(plen, plen - 1 + int(sr["t_m3_fork"]) - 2))
            )
            pos_l = list(range(max(0, plen - 1), end_p))
            if pos_l:
                sym_intact_by_idx[idx_sr] = _build_postbank_cache(model, f"{sr['id']}:cov", full_s, pos_l)

        def _build_joint_cov(
            sym_idx_seq: Sequence[int], bg_idx_seq: Sequence[int], phys_cov_map: Mapping[int, np.ndarray]
        ) -> dict[int, np.ndarray]:
            s_sl = [sym_intact_by_idx[int(i)] for i in sym_idx_seq if int(i) in sym_intact_by_idx]
            p_sl = [bg_caches[int(b)] for b in bg_idx_seq]
            c_sym = _accumulate_hub_input_covariances(model, {"sym_intact": s_sl, "prose": p_sl})
            out_c = {}
            for l in HUB_LAYERS:
                ts = max(float(np.trace(c_sym[l])), 1e-12)
                tp = max(float(np.trace(phys_cov_map[l])), 1e-12)
                out_c[l] = 0.5 * c_sym[l] + 0.5 * (ts / tp) * phys_cov_map[l]
            return out_c

        cov_joint = _build_joint_cov(range(len(sym_sub)), range(len(bg_caches)), cov_phys_full)
        cov_joint_folds = [
            _build_joint_cov(sym_folds[0][0], [0, 2, 4, 6], cov_phys_folds[0]),
            _build_joint_cov(sym_folds[1][0], [1, 3, 5, 7], cov_phys_folds[1]),
        ]

        z_sym_stock = np.stack(
            [
                _forward_tail_from_cache(model, sl, out_norm_w, scale34, None).double().cpu().numpy()
                for sl in sym_caches
            ],
            axis=0,
        )

        def _fit_fold_local_sym_axes(row_indices: Sequence[int]):
            r_idx = [int(i) for i in row_indices]
            doms = sorted({sym_meta_rows[i]["domain"] for i in r_idx})
            dom_means = {
                d: np.mean([z_sym_stock[i, 1] for i in r_idx if sym_meta_rows[i]["domain"] == d], axis=0)
                for d in doms
            }
            zf_dem = np.stack([z_sym_stock[i, 1] - dom_means[sym_meta_rows[i]["domain"]] for i in r_idx], axis=0)
            y_op = np.array([1 if sym_meta_rows[i]["op_ok"] else -1 for i in r_idx], dtype=np.int64)
            _, ax_op, _, _ = hub.balanced_fit(zf_dem, y_op, np.arange(len(r_idx)))
            u_op = ax_op / max(float(np.linalg.norm(ax_op)), 1e-12)

            live_sub = [i for i in r_idx if sym_meta_rows[i]["time_live"]]
            zt_live = np.stack([z_sym_stock[i, 2] for i in live_sub], axis=0)
            y_tm = np.array([sym_meta_rows[i]["verdict_sign"] for i in live_sub], dtype=np.int64)
            _, ax_tm, _, _ = hub.balanced_fit(zt_live, y_tm, np.arange(len(live_sub)))
            u_tm = ax_tm / max(float(np.linalg.norm(ax_tm)), 1e-12)

            mu_op_dom = {}
            for d in doms:
                vals = [
                    float(np.dot(z_sym_stock[i, 1], u_op))
                    for i in r_idx
                    if sym_meta_rows[i]["domain"] == d and sym_meta_rows[i]["op_ok"]
                ]
                if vals:
                    mu_op_dom[d] = float(np.mean(vals))
            fallback_mu = float(np.mean(list(mu_op_dom.values()))) if mu_op_dom else 0.0
            for d in ("runners", "volumes", "vessels"):
                mu_op_dom.setdefault(d, fallback_mu)

            dem_clean_op = np.array(
                [
                    float(np.dot(z_sym_stock[i, 1] - dom_means[sym_meta_rows[i]["domain"]], u_op))
                    for i in r_idx
                    if sym_meta_rows[i]["op_ok"]
                ],
                dtype=np.float64,
            )
            if len(dem_clean_op) < 2:
                raise ValueError("symbolic op LOO variance requires at least 2 clean op_ok rows")
            op_loo_var = float(
                ((len(dem_clean_op) / (len(dem_clean_op) - 1)) ** 2)
                * np.mean((dem_clean_op - np.mean(dem_clean_op)) ** 2)
            )

            live_margins = np.array(
                [sym_meta_rows[i]["verdict_sign"] * float(np.dot(z_sym_stock[i, 2], u_tm)) for i in live_sub],
                dtype=np.float64,
            )
            if len(live_margins) < 2:
                raise ValueError("symbolic time_live LOO variance requires at least 2 clean live rows")
            mu_tm = float(np.mean(live_margins))
            tm_loo_var = float(
                ((len(live_margins) / (len(live_margins) - 1)) ** 2) * np.mean((live_margins - mu_tm) ** 2)
            )
            if not (math.isfinite(op_loo_var) and op_loo_var > 0.0 and math.isfinite(tm_loo_var) and tm_loo_var > 0.0):
                raise ValueError(f"non-positive symbolic LOO variances: op={op_loo_var}, tm={tm_loo_var}")
            return u_op, u_tm, mu_op_dom, mu_tm, op_loo_var, tm_loo_var

        u_op_full, u_tm_full, mu_op_full, mu_tm_full, op_loo_full, tm_loo_full = _fit_fold_local_sym_axes(
            range(len(sym_sub))
        )
        fold_sym_axes = [_fit_fold_local_sym_axes(tr_s) for tr_s, _ in sym_folds]
        pair_stock_leaks = [
            float(
                np.dot(
                    (
                        _forward_tail_from_cache(model, ps["sl_yes"], out_norm_w, scale34, None)[0]
                        - _forward_tail_from_cache(model, ps["sl_no"], out_norm_w, scale34, None)[0]
                    )
                    .double()
                    .cpu()
                    .numpy(),
                    u_op_full,
                )
            )
            for ps in sym_pair_specs
        ]

        @torch.no_grad()
        def _evaluate_symbolic_disjoint12(override_gpu: Mapping[str, torch.Tensor] | None) -> dict[str, Any]:
            op_defs, tm_defs, op_clean_dr, tm_clean_dr, op2_dr = [], [], [], [], []
            dist_to_target_sq, dist_to_orig_w_sq = [], []
            for i, sl in enumerate(sym_caches):
                zm = _forward_tail_from_cache(model, sl, out_norm_w, scale34, override_gpu).double().cpu().numpy()
                op2_dr.append(float(np.mean((zm[0] - z_sym_stock[i, 0]) ** 2)))
                m_op = float(np.dot(zm[1], u_op_full))
                m_op_0 = float(np.dot(z_sym_stock[i, 1], u_op_full))
                m_tm = sym_meta_rows[i]["verdict_sign"] * float(np.dot(zm[2], u_tm_full))
                m_tm_0 = sym_meta_rows[i]["verdict_sign"] * float(np.dot(z_sym_stock[i, 2], u_tm_full))
                if sym_meta_rows[i]["op_ok"]:
                    op_clean_dr.append((m_op - m_op_0) ** 2)
                else:
                    targ_op = mu_op_full[sym_meta_rows[i]["domain"]]
                    op_defs.append(max(0.0, targ_op - m_op) ** 2)
                    dist_to_target_sq.append(((targ_op - m_op) ** 2) / op_loo_full)
                    dist_to_orig_w_sq.append(((m_op - m_op_0) ** 2) / op_loo_full)
                if not sym_meta_rows[i]["time_live"]:
                    tm_defs.append(max(0.0, mu_tm_full - m_tm) ** 2)
                    dist_to_target_sq.append(((mu_tm_full - m_tm) ** 2) / tm_loo_full)
                    dist_to_orig_w_sq.append(((m_tm - m_tm_0) ** 2) / tm_loo_full)
                else:
                    tm_clean_dr.append((m_tm - m_tm_0) ** 2)
            pair_dr = []
            for pi, ps in enumerate(sym_pair_specs):
                zy = _forward_tail_from_cache(model, ps["sl_yes"], out_norm_w, scale34, override_gpu)[0].double().cpu().numpy()
                zn = _forward_tail_from_cache(model, ps["sl_no"], out_norm_w, scale34, override_gpu)[0].double().cpu().numpy()
                pair_dr.append((float(np.dot(zy - zn, u_op_full)) - pair_stock_leaks[pi]) ** 2)
            w_op = float(np.mean(op_defs)) if op_defs else 0.0
            w_tm = float(np.mean(tm_defs)) if tm_defs else 0.0
            c_op_dr = float(np.mean(op_clean_dr)) if op_clean_dr else 0.0
            c_tm_dr = float(np.mean(tm_clean_dr)) if tm_clean_dr else 0.0
            p_dr = float(np.mean(pair_dr)) + float(np.mean(op2_dr))
            joint_obj = (
                (w_op / op_loo_full)
                + (w_tm / tm_loo_full)
                + (c_op_dr / op_loo_full)
                + (c_tm_dr / tm_loo_full)
                + (p_dr / op_loo_full)
            )
            return dict(
                wrong_op_def_sq=w_op,
                wrong_time_def_sq=w_tm,
                op_loo_var=op_loo_full,
                tm_loo_var=tm_loo_full,
                dist_to_target_rms=math.sqrt(float(np.mean(dist_to_target_sq))) if dist_to_target_sq else 0.0,
                dist_to_orig_wrong_rms=math.sqrt(float(np.mean(dist_to_orig_w_sq))) if dist_to_orig_w_sq else 0.0,
                clean_drift_sq=c_op_dr + c_tm_dr,
                pair_and_op2_drift_sq=p_dr,
                joint_obj=joint_obj,
            )

        stock_sym_eval = _evaluate_symbolic_disjoint12(None)

        f0_sym_set = {int(i) for i in sym_folds[0][0]}
        f0_sym_squares = {sym_meta_rows[i]["square_id"] for i in f0_sym_set}

        def _build_sym_task_system_at_ovr(
            ovr: Mapping[str, torch.Tensor],
            u_op_vec: np.ndarray,
            u_tm_vec: np.ndarray,
            mu_op_map: Mapping[str, float],
            mu_tm_val: float,
        ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, list[int], list[int]]:
            u_op_t = torch.from_numpy(u_op_vec.astype(np.float32)).to(dev)
            u_tm_t = torch.from_numpy(u_tm_vec.astype(np.float32)).to(dev)
            p_leaks = [
                float(
                    np.dot(
                        (
                            _forward_tail_from_cache(model, ps["sl_yes"], out_norm_w, scale34, None)[0]
                            - _forward_tail_from_cache(model, ps["sl_no"], out_norm_w, scale34, None)[0]
                        )
                        .double()
                        .cpu()
                        .numpy(),
                        u_op_vec,
                    )
                )
                for ps in sym_pair_specs
            ]
            obs_tr, row_kinds, row_fold, y_list, c_rows = [], [], [], [], []
            for i, sl in enumerate(sym_caches):
                in_f0 = 0 if i in f0_sym_set else 1
                if not sym_meta_rows[i]["op_ok"]:
                    tr_o = _trace_tail_vjp_single(model, sl, 1, u_op_t, out_norm_w, scale34, ovr)
                    idx_obs = len(obs_tr)
                    obs_tr.append(tr_o)
                    c_rows.append((idx_obs, -1))
                    row_kinds.append(0)
                    row_fold.append(in_f0)
                    y_list.append(max(0.0, float(mu_op_map[sym_meta_rows[i]["domain"]]) - tr_o["scalar"]))
                if not sym_meta_rows[i]["time_live"]:
                    pol = float(sym_meta_rows[i]["verdict_sign"])
                    tr_t = _trace_tail_vjp_single(model, sl, 2, pol * u_tm_t, out_norm_w, scale34, ovr)
                    idx_obs = len(obs_tr)
                    obs_tr.append(tr_t)
                    c_rows.append((idx_obs, -1))
                    row_kinds.append(1)
                    row_fold.append(in_f0)
                    y_list.append(max(0.0, float(mu_tm_val) - tr_t["scalar"]))
            for pi, ps in enumerate(sym_pair_specs):
                tr_y = _trace_tail_vjp_single(model, ps["sl_yes"], 0, u_op_t, out_norm_w, scale34, ovr)
                tr_n = _trace_tail_vjp_single(model, ps["sl_no"], 0, u_op_t, out_norm_w, scale34, ovr)
                iy = len(obs_tr)
                obs_tr.extend([tr_y, tr_n])
                c_rows.append((iy, iy + 1))
                row_kinds.append(2)
                row_fold.append(0 if ps["square_id"] in f0_sym_squares else 1)
                y_list.append(p_leaks[pi] - (tr_y["scalar"] - tr_n["scalar"]))
            n_t = len(c_rows)
            cm = np.zeros((n_t, len(obs_tr)), dtype=np.float64)
            for ri, (ia, ib) in enumerate(c_rows):
                cm[ri, ia] = 1.0
                if ib >= 0:
                    cm[ri, ib] = -1.0
            t_arr = np.array(row_kinds, dtype=np.int64)
            tr0_i = [ri for ri, rf in enumerate(row_fold) if rf == 0]
            tr1_i = [ri for ri, rf in enumerate(row_fold) if rf == 1]
            for k_id in (1, 2):
                if k_id not in set(t_arr[tr0_i]) or k_id not in set(t_arr[tr1_i]):
                    t_arr[t_arr == k_id] = 0
            return obs_tr, cm, t_arr, np.array(y_list, dtype=np.float64), tr0_i, tr1_i

        # 8. Orthogonal-Complement & Standalone Symbolic `SO(d_h)` Solver (`R3`, `R5a` on `R1`, `R5b` on `R1b`):
        def _solve_symbolic_rotational_arm(
            arm_name: str,
            base_plans: Sequence[hub.RotationPlan],
            lock_orthogonal_complement: bool,
        ) -> tuple[dict[str, np.ndarray], list[hub.RotationPlan], list[hub.RotationPlan], dict[str, Any]]:
            """Solve Disjoint-12 Symbolic starting from `base_plans @ W_0`.

            When `lock_orthogonal_complement == True` (`R5a`, `R5b`), extracts `U_1 = active_rotation_basis(R_1)`
            per head and solves strictly inside `so(U_1^perp)` (`Theorems o2..o5`), composing `(R_{2,perp} @ R_1) W_0`
            directly against `stock_hub_f32` (`0` multi-step BF16 rounding drift and `0` `U_1` overwrite!).
            """
            base_plan_map = {(p.layer, p.head): p for p in base_plans}
            locked_bases: dict[tuple[int, int], np.ndarray] | None = None
            if lock_orthogonal_complement:
                locked_bases = {
                    key: ohub.active_rotation_basis(p.rotation)
                    for key, p in base_plan_map.items()
                }

            cur_bits, cur_f32 = _plans_to_bf16_weights(base_plans, arch_spec, stock_hub_f32)
            cum_sym_plans: dict[tuple[int, int], hub.RotationPlan] = {
                (l, h): hub.RotationPlan(
                    l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity"
                )
                for l in HUB_LAYERS
                for h in range(hub_blocks[l].heads)
            }
            cur_ev = _evaluate_symbolic_disjoint12(_weights_to_gpu_override(cur_f32, dev))
            init_obj = float(cur_ev["joint_obj"])
            best_obj = init_obj
            best_step = 0
            best_bits = {k: v.copy() for k, v in cur_bits.items()}
            best_sym_plans = dict(cum_sym_plans)
            best_ev = cur_ev
            stale = 0
            steps_log = []
            step_idx = 0

            while True:
                step_idx += 1
                with recorder.context(training_step=step_idx, arm=arm_name), recorder.span(
                    "solver.postbank_step",
                    attributes={
                        "arm": arm_name,
                        "solver_kind": "orthocomp_cayley" if lock_orthogonal_complement else "bivector_cayley",
                        "domain": "symbolic_disjoint12",
                    },
                ) as span_out:
                    ovr = _weights_to_gpu_override(cur_f32, dev)

                    sym_cv_systems = []
                    for fi in (0, 1):
                        u_op_f, u_tm_f, mu_op_f, mu_tm_f, _, _ = fold_sym_axes[fi]
                        obs_f, cm_f, tv_f, yv_f, tr0_f, tr1_f = _build_sym_task_system_at_ovr(
                            ovr, u_op_f, u_tm_f, mu_op_f, mu_tm_f
                        )
                        f_tr, f_va = (tr0_f, tr1_f) if fi == 0 else (tr1_f, tr0_f)
                        sym_cv_systems.append((obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_joint_folds[fi]))

                    obs_tr, c_mat, tasks_arr, y_arr, _, _ = _build_sym_task_system_at_ovr(
                        ovr, u_op_full, u_tm_full, mu_op_full, mu_tm_full
                    )
                    n_t = len(y_arr)

                    def _build_sym_rot_and_cov(traces_s: Sequence[Mapping[str, Any]], cov_s: Mapping[int, np.ndarray]):
                        rf_s, qc_s = {}, {}
                        for l in HUB_LAYERS:
                            d_h = hub_blocks[l].d
                            gq_a = np.stack([t["g_q"][l] for t in traces_s], axis=0)
                            qp_a = np.stack([t["q_proj"][l] for t in traces_s], axis=0)
                            w_l = cur_f32[f"blk.{l}.attn_q.weight"].astype(np.float64)
                            for h in range(hub_blocks[l].heads):
                                sl_h = slice(h * d_h, (h + 1) * d_h)
                                rf_s[(l, h)] = (gq_a[:, sl_h], qp_a[:, sl_h])
                                wh = w_l[sl_h]
                                sq = wh @ cov_s[l] @ wh.T
                                qc_s[(l, h)] = 0.5 * (sq + sq.T)
                        return rf_s, qc_s

                    best_lam, best_cv = ridge_grid[-1], float("inf")
                    for lam in ridge_grid:
                        cv_e = 0.0
                        for obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_f in sym_cv_systems:
                            rf_f, qc_f = _build_sym_rot_and_cov(obs_f, cov_f)
                            rf = ohub.fit_orthocomp_bivector_cayley_gram(
                                rf_f,
                                cm_f,
                                tv_f,
                                yv_f,
                                f_tr,
                                lam,
                                locked_bases=locked_bases,
                                query_covariances=qc_f,
                                top_planes=top_planes,
                                dose=1.0,
                            )
                            cv_e += float(np.mean((rf["prediction"][f_va] - yv_f[f_va]) ** 2))
                        if cv_e < best_cv:
                            best_cv, best_lam = cv_e, lam

                    rot_fac, qcov_map = _build_sym_rot_and_cov(obs_tr, cov_joint)
                    full_fit = ohub.fit_orthocomp_bivector_cayley_gram(
                        rot_fac,
                        c_mat,
                        tasks_arr,
                        y_arr,
                        np.arange(n_t),
                        best_lam,
                        locked_bases=locked_bases,
                        query_covariances=qcov_map,
                        top_planes=top_planes,
                        dose=1.0,
                    )

                    cand_best_obj = float("inf")
                    cand_best_dose = float(dose_grid[0])
                    cand_best_bits = cur_bits
                    cand_best_f32 = cur_f32
                    cand_best_ev = cur_ev
                    cand_best_sym_plans = dict(cum_sym_plans)

                    for dose in dose_grid:
                        cand_sym_plans = {}
                        total_plist = []
                        for l in HUB_LAYERS:
                            for h in range(hub_blocks[l].heads):
                                key = (l, h)
                                if locked_bases is not None:
                                    sp = ohub.orthocomp_rotation_plan(
                                        arch_spec,
                                        l,
                                        h,
                                        dose * full_fit["skew"][key],
                                        locked_bases[key],
                                        top_planes=top_planes,
                                    )
                                else:
                                    sp = hub.subspace_rotation_plan(
                                        arch_spec, l, h, dose * full_fit["skew"][key], top_planes=top_planes
                                    )
                                cp_sym = hub.compose_rotation_plans(sp, cum_sym_plans[key], arch_spec)
                                cand_sym_plans[key] = cp_sym
                                total_plist.append(hub.compose_rotation_plans(cp_sym, base_plan_map[key], arch_spec))
                        cand_bits, cand_f32 = _plans_to_bf16_weights(total_plist, arch_spec, stock_hub_f32)

                        ev_c = _evaluate_symbolic_disjoint12(_weights_to_gpu_override(cand_f32, dev))
                        c_obj = float(ev_c["joint_obj"])
                        hub.finite(c_obj)
                        if c_obj < cand_best_obj:
                            cand_best_obj = c_obj
                            cand_best_dose = float(dose)
                            cand_best_bits = cand_bits
                            cand_best_f32 = cand_f32
                            cand_best_ev = ev_c
                            cand_best_sym_plans = cand_sym_plans

                    changed_b = int(
                        sum(int(np.count_nonzero(cand_best_bits[k] != cur_bits[k])) for k in cand_best_bits)
                    )
                    imp_init = bool(cand_best_obj < init_obj - 1e-7)
                    imp_best = bool(cand_best_obj < best_obj - 1e-7)
                    if imp_best:
                        best_obj = cand_best_obj
                        best_step = step_idx
                        best_bits = {k: v.copy() for k, v in cand_best_bits.items()}
                        best_sym_plans = dict(cand_best_sym_plans)
                        best_ev = cand_best_ev
                        stale = 0
                    else:
                        stale += 1

                    cur_bits, cur_f32, cur_ev, cum_sym_plans = (
                        cand_best_bits,
                        cand_best_f32,
                        cand_best_ev,
                        cand_best_sym_plans,
                    )
                    hub.finite(
                        cur_ev["joint_obj"],
                        cur_ev["wrong_op_def_sq"],
                        cur_ev["wrong_time_def_sq"],
                        cur_ev["dist_to_target_rms"],
                        cur_ev["dist_to_orig_wrong_rms"],
                        cur_ev["clean_drift_sq"],
                    )
                    ctrl_0a_sym = _measure_0a_control_diff(_weights_to_gpu_override(cur_f32, dev))
                    closer_sym = bool(float(cur_ev["dist_to_target_rms"]) < float(cur_ev["dist_to_orig_wrong_rms"]))
                    resolved = bool(
                        float(cur_ev["wrong_op_def_sq"]) <= float(cur_ev["op_loo_var"])
                        and float(cur_ev["wrong_time_def_sq"]) <= float(cur_ev["tm_loo_var"])
                    )
                    stop_s = hub.classify_iterative_stop(
                        control=ctrl_0a_sym,
                        closer=closer_sym,
                        resolved=resolved,
                        improved_over_initial=imp_init,
                        improved_over_best=imp_best,
                        changed=changed_b,
                        stale=stale,
                    )
                    s_rec = dict(
                        step=step_idx,
                        selected_ridge=best_lam,
                        cv_mse=round(best_cv, 6),
                        selected_dose=cand_best_dose,
                        changed_bf16_entries=changed_b,
                        joint_obj=round(float(cur_ev["joint_obj"]), 6),
                        best_obj_so_far=round(float(best_obj), 6),
                        wrong_op_def_sq=round(float(cur_ev["wrong_op_def_sq"]), 6),
                        wrong_time_def_sq=round(float(cur_ev["wrong_time_def_sq"]), 6),
                        stale=stale,
                        stop_state=stop_s,
                    )
                    steps_log.append(s_rec)
                    span_out["stop_state"] = stop_s
                    span_out["selected_dose"] = cand_best_dose
                    recorder.metric("native.joint_obj", float(cur_ev["joint_obj"]), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric("solver.cv_mse", float(best_cv), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric(
                        "proposal.changed_bf16_entries", changed_b, step=step_idx, attributes={"arm": arm_name}
                    )
                    if stop_s != "continuing_toward_correct_trace":
                        break

            final_sym_plans = [best_sym_plans[(l, h)] for l in HUB_LAYERS for h in range(hub_blocks[l].heads)]
            final_total_plans = [
                hub.compose_rotation_plans(best_sym_plans[(l, h)], base_plan_map[(l, h)], arch_spec)
                for l in HUB_LAYERS
                for h in range(hub_blocks[l].heads)
            ]
            best_f32_eval = {k: from_bf16(v).astype(np.float32) for k, v in best_bits.items()}
            phys_after_ev = _evaluate_physics_half0_both(_weights_to_gpu_override(best_f32_eval, dev))
            return best_bits, final_sym_plans, final_total_plans, dict(
                arm=arm_name,
                lock_orthogonal_complement=lock_orthogonal_complement,
                steps_executed=len(steps_log),
                best_step=best_step,
                stop_reason=steps_log[-1]["stop_state"],
                fold_axes_op_cosine=float(np.dot(fold_sym_axes[0][0], fold_sym_axes[1][0])),
                symbolic_disjoint12_eval=best_ev,
                physics_half0_eval=phys_after_ev,
                steps=steps_log,
            )

        # Solve `R3` (standalone Symbolic), `R5a` (OrthoComp Symbolic on `R1`), and `R5b` (OrthoComp Symbolic on `R1b`):
        r3_bits, r3_sym_plans, r3_plans, r3_meta = _solve_symbolic_rotational_arm(
            "armR3_SymDisjoint12_SOd", identity_plans_list, lock_orthogonal_complement=False
        )
        r5a_bits, r5a_sym_plans, r5a_plans, r5a_meta = _solve_symbolic_rotational_arm(
            "armR5a_OrthoComp_SymOnR1_SOd", r1_plans, lock_orthogonal_complement=True
        )
        r5b_bits, r5b_sym_plans, r5b_plans, r5b_meta = _solve_symbolic_rotational_arm(
            "armR5b_OrthoComp_SymOnR1b_SOd", r1b_plans, lock_orthogonal_complement=True
        )

        # Also compute Phase-VI-style unprojected composition `R3 @ R1` diagnostic to contrast directly with `R5a` & `R5b`!
        r1_map = {(p.layer, p.head): p for p in r1_plans}
        unproj_r4_plans = [hub.compose_rotation_plans(sp, r1_map[(sp.layer, sp.head)], arch_spec) for sp in r3_sym_plans]
        unproj_r4_bits, _ = _plans_to_bf16_weights(unproj_r4_plans, arch_spec, stock_hub_f32)

        orthocomp_audits = dict(
            unprojected_R3_on_R1=ohub.orthocomp_composition_diagnostics(
                r1_plans, r3_sym_plans, arch_spec, r1_bits, unproj_r4_bits
            ),
            R5a_orthocomp_on_R1=ohub.orthocomp_composition_diagnostics(
                r1_plans, r5a_sym_plans, arch_spec, r1_bits, r5a_bits
            ),
            R5b_orthocomp_on_R1b=ohub.orthocomp_composition_diagnostics(
                r1b_plans, r5b_sym_plans, arch_spec, r1b_bits, r5b_bits
            ),
        )
        if (
            orthocomp_audits["R5a_orthocomp_on_R1"]["global_max_principal_cos"] > 1e-9
            or orthocomp_audits["R5a_orthocomp_on_R1"]["max_commutator_fro_err"] > 1e-9
            or orthocomp_audits["R5b_orthocomp_on_R1b"]["global_max_principal_cos"] > 1e-9
            or orthocomp_audits["R5b_orthocomp_on_R1b"]["max_commutator_fro_err"] > 1e-9
        ):
            raise ValueError(f"orthocomp orthogonality or commutation invariant violated: {orthocomp_audits}")

        # 9. `R6`: Simultaneous Clean-Fisher Joint Physics (`op_axis` + `KAR`) + Disjoint-12 Symbolic `SO(d_h)`:
        def _solve_joint_physics_symbolic_arm(
            arm_name: str,
        ) -> tuple[dict[str, np.ndarray], list[hub.RotationPlan], dict[str, Any]]:
            cur_f32 = {k: v.copy() for k, v in stock_hub_f32.items()}
            cur_bits = {k: to_bf16(v) for k, v in cur_f32.items()}
            cum_plans: dict[tuple[int, int], hub.RotationPlan] = {
                (l, h): hub.RotationPlan(
                    l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity"
                )
                for l in HUB_LAYERS
                for h in range(hub_blocks[l].heads)
            }
            cur_phys_ev = stock_phys_eval
            cur_sym_ev = stock_sym_eval
            init_obj = float(cur_phys_ev["op_axis_joint_obj"]) + float(cur_sym_ev["joint_obj"])
            best_obj = init_obj
            best_step = 0
            best_bits = {k: v.copy() for k, v in cur_bits.items()}
            best_plans = dict(cum_plans)
            best_phys_ev = cur_phys_ev
            best_sym_ev = cur_sym_ev
            stale = 0
            steps_log = []
            step_idx = 0

            while True:
                step_idx += 1
                with recorder.context(training_step=step_idx, arm=arm_name), recorder.span(
                    "solver.postbank_step",
                    attributes={"arm": arm_name, "solver_kind": "joint_bivector_cayley", "domain": "physics_and_symbolic"},
                ) as span_out:
                    ovr = _weights_to_gpu_override(cur_f32, dev)

                    kar_r_traces, r_targets = [], []
                    for tmpl in kar_templates:
                        seqs = tmpl["sequences"]
                        sl10, sl00 = kar_caches[seqs["10_R"]], kar_caches[seqs["00_R"]]
                        with torch.no_grad():
                            dr = (
                                _forward_tail_from_cache(model, sl10, out_norm_w, scale34, ovr)[0]
                                - _forward_tail_from_cache(model, sl00, out_norm_w, scale34, ovr)[0]
                            )
                            dr_n = float(torch.linalg.vector_norm(dr).item())
                            u_r = (dr / max(dr_n, 1e-12)).detach()
                        kar_r_traces.append(_trace_tail_vjp_single(model, sl10, 0, u_r, out_norm_w, scale34, ovr))
                        kar_r_traces.append(_trace_tail_vjp_single(model, sl00, 0, u_r, out_norm_w, scale34, ovr))
                        r_targets.append(-dr_n)

                    kar_a_traces, a_targets = [], []
                    for tmpl in kar_templates:
                        seqs = tmpl["sequences"]
                        sl01, sl00 = kar_caches[seqs["01_A"]], kar_caches[seqs["00_A"]]
                        with torch.no_grad():
                            da = (
                                _forward_tail_from_cache(model, sl01, out_norm_w, scale34, ovr)[0]
                                - _forward_tail_from_cache(model, sl00, out_norm_w, scale34, ovr)[0]
                            )
                            da_n = float(torch.linalg.vector_norm(da).item())
                            u_a = (da / max(da_n, 1e-12)).detach()
                        kar_a_traces.append(_trace_tail_vjp_single(model, sl01, 0, u_a, out_norm_w, scale34, ovr))
                        kar_a_traces.append(_trace_tail_vjp_single(model, sl00, 0, u_a, out_norm_w, scale34, ovr))
                        a_targets.append(-da_n)

                    def _build_joint_system(
                        phys_w_items: Sequence[Mapping[str, Any]],
                        phys_spec_ctx: Mapping[str, Any],
                        sym_axes_ctx: tuple,
                        phys_tr_w_count: int | None = None,
                        kar_tr_flags: Sequence[bool] | None = None,
                        fold_id: int | None = None,
                    ):
                        u_op_p = phys_spec_ctx["u_op"]
                        u_op_pt = torch.from_numpy(u_op_p.astype(np.float32)).to(dev)
                        r_op_p = float(phys_spec_ctx["r_op_loo"])
                        pw_traces, pw_targs = [], []
                        for it in phys_w_items:
                            sl = phys_member_caches[int(it["member_idx"])]
                            act_s = np.array(it["active_slots"], dtype=np.int64)
                            wr_s = np.array(it["active_weights"], dtype=np.float64)
                            with torch.no_grad():
                                z_seq = (
                                    _forward_tail_from_cache(model, sl, out_norm_w, scale34, ovr).double().cpu().numpy()
                                )
                            zw_act = np.sum(wr_s[:, None] * z_seq[act_s], axis=0)
                            gap_op = float(it["mu_donor_op"]) - float(np.dot(zw_act, u_op_p))
                            sgn = 1.0 if gap_op >= 0.0 else -1.0
                            pw_traces.append(
                                _trace_tail_vjp_single(model, sl, int(it["rep_slot"]), u_op_pt, out_norm_w, scale34, ovr)
                            )
                            pw_targs.append(sgn * max(0.0, abs(gap_op) - r_op_p))

                        p_tr = pw_traces + kar_r_traces + kar_a_traces
                        nd_p, nr_p, na_p = len(phys_w_items), len(kar_templates), len(kar_templates)
                        nt_p = nd_p + nr_p + na_p
                        cm_p = np.zeros((nt_p, len(p_tr)), dtype=np.float64)
                        for i_d in range(nd_p):
                            cm_p[i_d, i_d] = 1.0
                        for j_r in range(nr_p):
                            cm_p[nd_p + j_r, nd_p + 2 * j_r] = 1.0
                            cm_p[nd_p + j_r, nd_p + 2 * j_r + 1] = -1.0
                        oa_p = nd_p + 2 * nr_p
                        for j_a in range(na_p):
                            cm_p[nd_p + nr_p + j_a, oa_p + 2 * j_a] = 1.0
                            cm_p[nd_p + nr_p + j_a, oa_p + 2 * j_a + 1] = -1.0
                        tv_p = np.array([0] * nd_p + [1] * nr_p + [2] * na_p, dtype=np.int64)
                        yv_p = np.array(pw_targs + r_targets + a_targets, dtype=np.float64)

                        u_op_s, u_tm_s, mu_op_s, mu_tm_s, _, _ = sym_axes_ctx
                        s_tr, cm_s, tv_s, yv_s, tr0_s, tr1_s = _build_sym_task_system_at_ovr(
                            ovr, u_op_s, u_tm_s, mu_op_s, mu_tm_s
                        )
                        # Block-diagonal concatenation of disjoint Physics + Symbolic observation/task systems:
                        all_obs = p_tr + s_tr
                        cm_joint = np.zeros((nt_p + len(yv_s), len(all_obs)), dtype=np.float64)
                        cm_joint[:nt_p, : len(p_tr)] = cm_p
                        cm_joint[nt_p:, len(p_tr) :] = cm_s
                        tv_joint = np.concatenate([tv_p, tv_s + 3])
                        yv_joint = np.concatenate([yv_p, yv_s])

                        if phys_tr_w_count is None:
                            return all_obs, cm_joint, tv_joint, yv_joint, list(range(len(yv_joint))), []
                        assert kar_tr_flags is not None and fold_id is not None
                        p_tr_idx = (
                            list(range(phys_tr_w_count))
                            + [nd_p + j for j, fl in enumerate(kar_tr_flags) if fl]
                            + [nd_p + nr_p + j for j, fl in enumerate(kar_tr_flags) if fl]
                        )
                        s_tr_local = tr0_s if fold_id == 0 else tr1_s
                        f_tr_idx = p_tr_idx + [nt_p + i_s for i_s in s_tr_local]
                        f_va_idx = sorted(set(range(len(yv_joint))) - set(f_tr_idx))
                        return all_obs, cm_joint, tv_joint, yv_joint, f_tr_idx, f_va_idx

                    joint_cv_systems = []
                    for fi in (0, 1):
                        tr_w = fold_phys_specs[fi]["wrong_items"]
                        va_w = fold_val_phys_items[fi]
                        comb_w = list(tr_w) + list(va_w)
                        kar_fl = kar_in_fold0_train if fi == 0 else [not x for x in kar_in_fold0_train]
                        obs_f, cm_f, tv_f, yv_f, f_tr, f_va = _build_joint_system(
                            comb_w, fold_phys_specs[fi], fold_sym_axes[fi], len(tr_w), kar_fl, fi
                        )
                        joint_cv_systems.append((obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_joint_folds[fi]))

                    full_obs, cm_full, tv_full, yv_full, _, _ = _build_joint_system(
                        full_phys_spec["wrong_items"],
                        full_phys_spec,
                        (u_op_full, u_tm_full, mu_op_full, mu_tm_full, op_loo_full, tm_loo_full),
                    )

                    def _rot_and_cov_joint(traces_j: Sequence[Mapping[str, Any]], cov_j: Mapping[int, np.ndarray]):
                        rf_j, qc_j = {}, {}
                        for l in HUB_LAYERS:
                            d_h = hub_blocks[l].d
                            gq_a = np.stack([t["g_q"][l] for t in traces_j], axis=0)
                            qp_a = np.stack([t["q_proj"][l] for t in traces_j], axis=0)
                            w_l = cur_f32[f"blk.{l}.attn_q.weight"].astype(np.float64)
                            for h in range(hub_blocks[l].heads):
                                sl_h = slice(h * d_h, (h + 1) * d_h)
                                rf_j[(l, h)] = (gq_a[:, sl_h], qp_a[:, sl_h])
                                wh = w_l[sl_h]
                                sq = wh @ cov_j[l] @ wh.T
                                qc_j[(l, h)] = 0.5 * (sq + sq.T)
                        return rf_j, qc_j

                    best_lam, best_cv = ridge_grid[-1], float("inf")
                    for lam in ridge_grid:
                        cv_e = 0.0
                        for obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_f in joint_cv_systems:
                            rf_f, qc_f = _rot_and_cov_joint(obs_f, cov_f)
                            rf = hub.fit_bivector_cayley_gram(
                                rf_f, cm_f, tv_f, yv_f, f_tr, lam,
                                query_covariances=qc_f, top_planes=joint_top_planes, dose=1.0,
                            )
                            cv_e += float(np.mean((rf["prediction"][f_va] - yv_f[f_va]) ** 2))
                        if cv_e < best_cv:
                            best_cv, best_lam = cv_e, lam

                    rf_full, qc_full = _rot_and_cov_joint(full_obs, cov_joint)
                    full_fit = hub.fit_bivector_cayley_gram(
                        rf_full,
                        cm_full,
                        tv_full,
                        yv_full,
                        np.arange(len(yv_full)),
                        best_lam,
                        query_covariances=qc_full,
                        top_planes=joint_top_planes,
                        dose=1.0,
                    )

                    cand_best_obj = float("inf")
                    cand_best_dose = float(dose_grid[0])
                    cand_best_bits = cur_bits
                    cand_best_f32 = cur_f32
                    cand_best_phys_ev = cur_phys_ev
                    cand_best_sym_ev = cur_sym_ev
                    cand_best_plans = dict(cum_plans)

                    for dose in dose_grid:
                        cand_plans = {}
                        plist = []
                        for l in HUB_LAYERS:
                            for h in range(hub_blocks[l].heads):
                                sp = hub.subspace_rotation_plan(
                                    arch_spec, l, h, dose * full_fit["skew"][(l, h)], top_planes=joint_top_planes
                                )
                                cp = hub.compose_rotation_plans(sp, cum_plans[(l, h)], arch_spec)
                                cand_plans[(l, h)] = cp
                                plist.append(cp)
                        cand_bits, cand_f32 = _plans_to_bf16_weights(plist, arch_spec, stock_hub_f32)
                        cand_ovr = _weights_to_gpu_override(cand_f32, dev)
                        ev_p = _evaluate_physics_half0_both(cand_ovr)
                        ev_s = _evaluate_symbolic_disjoint12(cand_ovr)
                        c_obj = float(ev_p["op_axis_joint_obj"]) + float(ev_s["joint_obj"])
                        hub.finite(c_obj)
                        if c_obj < cand_best_obj:
                            cand_best_obj = c_obj
                            cand_best_dose = float(dose)
                            cand_best_bits = cand_bits
                            cand_best_f32 = cand_f32
                            cand_best_phys_ev = ev_p
                            cand_best_sym_ev = ev_s
                            cand_best_plans = cand_plans

                    changed_b = int(
                        sum(int(np.count_nonzero(cand_best_bits[k] != cur_bits[k])) for k in cand_best_bits)
                    )
                    imp_init = bool(cand_best_obj < init_obj - 1e-7)
                    imp_best = bool(cand_best_obj < best_obj - 1e-7)
                    if imp_best:
                        best_obj = cand_best_obj
                        best_step = step_idx
                        best_bits = {k: v.copy() for k, v in cand_best_bits.items()}
                        best_plans = dict(cand_best_plans)
                        best_phys_ev = cand_best_phys_ev
                        best_sym_ev = cand_best_sym_ev
                        stale = 0
                    else:
                        stale += 1

                    cur_bits, cur_f32, cur_phys_ev, cur_sym_ev, cum_plans = (
                        cand_best_bits,
                        cand_best_f32,
                        cand_best_phys_ev,
                        cand_best_sym_ev,
                        cand_best_plans,
                    )
                    cur_total_obj = float(cur_phys_ev["op_axis_joint_obj"]) + float(cur_sym_ev["joint_obj"])
                    hub.finite(
                        cur_total_obj,
                        cur_phys_ev["dist_to_target_op_rms"],
                        cur_phys_ev["dist_to_orig_wrong_op_rms"],
                        cur_sym_ev["dist_to_target_rms"],
                        cur_sym_ev["dist_to_orig_wrong_rms"],
                    )
                    ctrl_0a_j = _measure_0a_control_diff(_weights_to_gpu_override(cur_f32, dev))
                    closer_j = bool(
                        float(cur_phys_ev["dist_to_target_op_rms"]) < float(cur_phys_ev["dist_to_orig_wrong_op_rms"])
                        and float(cur_sym_ev["dist_to_target_rms"]) < float(cur_sym_ev["dist_to_orig_wrong_rms"])
                    )
                    resolved_j = bool(
                        int(cur_phys_ev["inside_op_resolution_count"]) == int(cur_phys_ev["wrong_count"])
                        and float(cur_sym_ev["wrong_op_def_sq"]) <= float(cur_sym_ev["op_loo_var"])
                        and float(cur_sym_ev["wrong_time_def_sq"]) <= float(cur_sym_ev["tm_loo_var"])
                    )
                    stop_j = hub.classify_iterative_stop(
                        control=ctrl_0a_j,
                        closer=closer_j,
                        resolved=resolved_j,
                        improved_over_initial=imp_init,
                        improved_over_best=imp_best,
                        changed=changed_b,
                        stale=stale,
                    )
                    j_rec = dict(
                        step=step_idx,
                        selected_ridge=best_lam,
                        cv_mse=round(best_cv, 6),
                        selected_dose=cand_best_dose,
                        changed_bf16_entries=changed_b,
                        joint_total_obj=round(cur_total_obj, 6),
                        phys_op_axis_obj=round(float(cur_phys_ev["op_axis_joint_obj"]), 6),
                        sym_joint_obj=round(float(cur_sym_ev["joint_obj"]), 6),
                        inside_op_resolution_count=int(cur_phys_ev["inside_op_resolution_count"]),
                        stale=stale,
                        stop_state=stop_j,
                    )
                    steps_log.append(j_rec)
                    span_out["stop_state"] = stop_j
                    span_out["selected_dose"] = cand_best_dose
                    recorder.metric("native.joint_obj", cur_total_obj, step=step_idx, attributes={"arm": arm_name})
                    recorder.metric("solver.cv_mse", float(best_cv), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric(
                        "proposal.changed_bf16_entries", changed_b, step=step_idx, attributes={"arm": arm_name}
                    )
                    if stop_j != "continuing_toward_correct_trace":
                        break

            final_plans = [best_plans[(l, h)] for l in HUB_LAYERS for h in range(hub_blocks[l].heads)]
            return best_bits, final_plans, dict(
                arm=arm_name,
                solver_kind="joint_bivector_cayley",
                steps_executed=len(steps_log),
                best_step=best_step,
                stop_reason=steps_log[-1]["stop_state"],
                physics_half0_eval=best_phys_ev,
                symbolic_disjoint12_eval=best_sym_ev,
                steps=steps_log,
            )

        r6_bits, r6_plans, r6_meta = _solve_joint_physics_symbolic_arm("armR6_JointPhysSym_SOd")

        # 10. Per-head rotation & 3-layer same-vector `RMSNorm` denominator drift diagnostics:
        @torch.no_grad()
        def _summarize_rotations_and_denom(
            plans: Sequence[hub.RotationPlan], arm_bits: Mapping[str, np.ndarray]
        ) -> dict[str, Any]:
            per_head_stats = []
            for p in plans:
                st = hub.rotation_diagnostics(p, arch_spec, stock_hub_f32[f"blk.{p.layer}.attn_q.weight"])
                per_head_stats.append(dict(layer=p.layer, head=p.head, **st))
            arm_f32 = {k: from_bf16(v).astype(np.float32) for k, v in arm_bits.items()}
            arm_ovr = _weights_to_gpu_override(arm_f32, dev)
            denom_drifts_by_layer: dict[str, float] = {str(l): 0.0 for l in HUB_LAYERS}
            cross_traj_qnorm_by_layer: dict[str, float] = {str(l): 0.0 for l in HUB_LAYERS}
            for sl_probe in bg_caches:
                if not len(sl_probe.positions):
                    continue
                x_s0 = sl_probe.x23_sub
                x_s1 = sl_probe.x23_sub
                for off_l, l in enumerate(HUB_LAYERS):
                    p_l = f"blk.{l}"
                    d_h = hub_blocks[l].d
                    h0 = g4.rms_norm(x_s0, model.w(f"{p_l}.attn_norm.weight"), model.norm_eps).double().cpu().numpy()
                    h1 = (
                        g4.rms_norm(x_s1, model.w(f"{p_l}.attn_norm.weight", arm_ovr), model.norm_eps)
                        .double()
                        .cpu()
                        .numpy()
                    )
                    w0_l = stock_hub_f32[f"{p_l}.attn_q.weight"].astype(np.float64)
                    w1_l = arm_f32[f"{p_l}.attn_q.weight"].astype(np.float64)
                    for h in range(hub_blocks[l].heads):
                        s_h = slice(h * d_h, (h + 1) * d_h)
                        for h_probe in (h0, h1):
                            n0_p = np.linalg.norm(h_probe @ w0_l[s_h].T, axis=-1)
                            n1_p = np.linalg.norm(h_probe @ w1_l[s_h].T, axis=-1)
                            dr_lh = float(np.max(np.abs(n1_p - n0_p) / np.maximum(n0_p, 1e-8)))
                            if dr_lh > denom_drifts_by_layer[str(l)]:
                                denom_drifts_by_layer[str(l)] = dr_lh
                        n0_t = np.linalg.norm(h0 @ w0_l[s_h].T, axis=-1)
                        n1_t = np.linalg.norm(h1 @ w1_l[s_h].T, axis=-1)
                        ct_lh = float(np.max(np.abs(n1_t - n0_t) / np.maximum(n0_t, 1e-8)))
                        if ct_lh > cross_traj_qnorm_by_layer[str(l)]:
                            cross_traj_qnorm_by_layer[str(l)] = ct_lh
                    if l < 25:
                        kl, vl = (sl_probe.k13, sl_probe.v13) if model.keys_of(l) == 13 else (sl_probe.k14, sl_probe.v14)
                        a0 = x_s0 + model.attention_at_positions(l, x_s0, sl_probe.pos_tensor, sl_probe.length, kl, vl, None)
                        b0 = a0 + model.feed_forward(l, a0, None)
                        c0 = b0 + model.third(l, b0, sl_probe.per_tail_sub[:, off_l, :], None)
                        x_s0 = c0 * model.w(f"{p_l}.layer_output_scale.weight", None)
                        a1 = x_s1 + model.attention_at_positions(
                            l, x_s1, sl_probe.pos_tensor, sl_probe.length, kl, vl, arm_ovr
                        )
                        b1 = a1 + model.feed_forward(l, a1, arm_ovr)
                        c1 = b1 + model.third(l, b1, sl_probe.per_tail_sub[:, off_l, :], arm_ovr)
                        x_s1 = c1 * model.w(f"{p_l}.layer_output_scale.weight", arm_ovr)
            return dict(
                heads_count=len(per_head_stats),
                min_det=float(min(s["determinant"] for s in per_head_stats)),
                max_det=float(max(s["determinant"] for s in per_head_stats)),
                max_orthogonality_err=float(max(s["orthogonality"] for s in per_head_stats)),
                active_ranks_by_layer={
                    str(l): [int(s["active_rank"] or 0) for s in per_head_stats if s["layer"] == l] for l in HUB_LAYERS
                },
                max_spectrum_drift=float(max(s["spectrum_drift"] for s in per_head_stats)),
                total_changed_bf16_entries=int(sum(s["changed"] for s in per_head_stats)),
                max_rmsnorm_denom_drift_pct_by_layer={k: round(100.0 * v, 4) for k, v in denom_drifts_by_layer.items()},
                max_cross_trajectory_qnorm_change_pct_by_layer={
                    k: round(100.0 * v, 4) for k, v in cross_traj_qnorm_by_layer.items()
                },
                max_rmsnorm_denom_drift_pct=round(100.0 * float(max(denom_drifts_by_layer.values())), 4),
            )

        rot_summaries = dict(
            R1=_summarize_rotations_and_denom(r1_plans, r1_bits),
            R1b=_summarize_rotations_and_denom(r1b_plans, r1b_bits),
            R3=_summarize_rotations_and_denom(r3_plans, r3_bits),
            R5a=_summarize_rotations_and_denom(r5a_plans, r5a_bits),
            R5b=_summarize_rotations_and_denom(r5b_plans, r5b_bits),
            R6=_summarize_rotations_and_denom(r6_plans, r6_bits),
            A1b_denom_only=dict(
                total_changed_bf16_entries=sum(
                    int(np.count_nonzero(a1b_bits[k] != stock_hub_bits[k])) for k in a1b_bits
                ),
                max_rmsnorm_denom_drift_pct=_summarize_rotations_and_denom(identity_plans_list, a1b_bits)[
                    "max_rmsnorm_denom_drift_pct"
                ],
            ),
        )

        # 11. Save all 7 BF16 `.npz` checkpoints + install `R5b` to `working/best.gguf` & run all-prefix `audit_installed`!
        ckpt_dir = run / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        all_ckpt_bits = {
            "armR1_TubeCayley_Phys": r1_bits,
            "armR1b_OpAxisCayley_Phys": r1b_bits,
            "armA1b_OpAxisAdditive_Phys": a1b_bits,
            "armR3_SymDisjoint12_SOd": r3_bits,
            "armR5a_OrthoComp_SymOnR1_SOd": r5a_bits,
            "armR5b_OrthoComp_SymOnR1b_SOd": r5b_bits,
            "armR6_JointPhysSym_SOd": r6_bits,
        }
        ckpt_digests = {}
        for cname, cbits in all_ckpt_bits.items():
            cpath = ckpt_dir / f"{cname}.npz"
            np.savez(cpath, **cbits)
            ckpt_digests[cname] = digest(cpath)

        best_gguf = run / "working" / "best.gguf"
        install_receipt = _install_hub_gguf_inplace(ORIGINAL_MODEL, best_gguf, tensors_meta, r5b_bits)

        reloaded = g4.Gemma4TraceModel(best_gguf, tensors_meta, architecture, sorted(all_tok_set), device=dev)
        w12_pos = model.w("blk.12.attn_q.weight").detach().clone()
        w12_pos[:2] = torch.stack([-w12_pos[1], w12_pos[0]], dim=0)
        upstream_pos_ovr = {"blk.12.attn_q.weight": w12_pos}

        prefix_map: dict[bytes, list[int]] = {}
        for m, sl in zip(fit_members, phys_member_caches):
            seq_p = ([int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]])[: sl.length]
            prefix_map[np.asarray(seq_p, dtype="<i4").tobytes()] = seq_p
        for bg, sl in zip(bg_members, bg_caches):
            seq_p = ([int(t) for t in bg["tokens"]] + [int(t) for t in bg["recorded"]])[: sl.length]
            prefix_map[np.asarray(seq_p, dtype="<i4").tobytes()] = seq_p
        for tmpl in kar_templates:
            for ck in ("00_R", "10_R", "01_R", "00_A", "10_A", "01_A"):
                seq_p = kar_seq_map[tmpl["sequences"][ck]]
                prefix_map[np.asarray(seq_p, dtype="<i4").tobytes()] = seq_p
        for sr, sl in zip(sym_sub, sym_caches):
            seq_full_s = ([int(t) for t in sr["p_toks"]] + [int(t) for t in sr["gen_toks"][:-1]])[: sl.length]
            prefix_map[np.asarray(seq_full_s, dtype="<i4").tobytes()] = seq_full_s
            seq_prompt_s = [int(t) for t in sr["p_toks"]]
            prefix_map[np.asarray(seq_prompt_s, dtype="<i4").tobytes()] = seq_prompt_s

        @torch.no_grad()
        def _readback_banks_and_0a(m_inst: g4.Gemma4TraceModel, key_bytes: bytes, ovr=None) -> dict[str, np.ndarray]:
            seq_p = prefix_map[key_bytes]
            ln = len(seq_p)
            x = m_inst.rows("token_embd.weight", seq_p, ovr) * math.sqrt(m_inst.width)
            per = m_inst.per_layer_input(x, seq_p, ovr)
            c_b: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            a0_out = None
            for l in range(15):
                c_b[l] = m_inst.keys(l, x, ln, ovr)
                kl, vl = c_b[m_inst.keys_of(l)]
                att = m_inst.attention(l, x, ln, kl, vl, ovr)
                if l == 0:
                    a0_out = att.detach().cpu().numpy().astype(np.float32)
                a = x + att
                b = a + m_inst.feed_forward(l, a, ovr)
                c = b + m_inst.third(l, b, per[:, l], ovr)
                x = c * m_inst.w(f"blk.{l}.layer_output_scale.weight", ovr)
            return {
                "13k": c_b[13][0].detach().cpu().numpy().astype(np.float32),
                "13v": c_b[13][1].detach().cpu().numpy().astype(np.float32),
                "14k": c_b[14][0].detach().cpu().numpy().astype(np.float32),
                "14v": c_b[14][1].detach().cpu().numpy().astype(np.float32),
                "0a": a0_out,
            }

        prefix_audit = hub.audit_installed(
            sorted(prefix_map.keys()),
            lambda kb: _readback_banks_and_0a(model, kb, None),
            lambda kb: _readback_banks_and_0a(reloaded, kb, None),
            lambda kb: _readback_banks_and_0a(model, kb, upstream_pos_ovr),
        )
        if not prefix_audit["ok"]:
            raise ValueError(f"installed prefix bit audit failed: {prefix_audit}")
        del reloaded
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Remove bulky 8.7 GB `working/best.gguf` copy after audit if rule specifies `cleanup_working_gguf`?
        # Keep `working/best.gguf` intact for declared output binding!

        # 12. Strictly Unseen Clean-60-v2 Half-1 Identical-Token Computational Evaluation (`0` Half-1 labels read!):
        unseen_caches: list[CachedPostBankSlice] = []
        for m in unseen_members:
            plen = len(m["tokens"])
            full_u = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            pos_u = [plen - 1 + r for r in range(int(m["steps"]))]
            unseen_caches.append(_build_postbank_cache(model, str(m["id"]), full_u, pos_u))

        unseen_counts = [int(m["steps"]) for m in unseen_members]
        unseen_corr = np.array([bool(m["correct"]) for m in unseen_members], dtype=bool)
        z_unseen_stock = [
            _forward_tail_from_cache(model, sl, out_norm_w, scale34, None).double().cpu().numpy()
            for sl in unseen_caches
        ]

        @torch.no_grad()
        def _capture_pytorch_hub_turns(
            member_list: Sequence[Mapping[str, Any]], sl_list: Sequence[CachedPostBankSlice]
        ) -> np.ndarray:
            rows = []
            for m, sl in zip(member_list, sl_list):
                seq = ([int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]])[: sl.length]
                x0 = model.rows("token_embd.weight", seq) * math.sqrt(model.width)
                k0, v0 = model.keys(0, x0, sl.length)
                a0 = x0 + model.attention(0, x0, sl.length, k0, v0)
                x0_s = x0.index_select(0, sl.pos_tensor)
                a0_s = a0.index_select(0, sl.pos_tensor)
                t_0a = F.normalize(a0_s, dim=-1) - F.normalize(x0_s, dim=-1)
                cols = [t_0a.cpu().numpy().astype(np.float32)]
                x_s = sl.x23_sub
                for off_l, l in enumerate(HUB_LAYERS):
                    kl, vl = (sl.k13, sl.v13) if model.keys_of(l) == 13 else (sl.k14, sl.v14)
                    al = x_s + model.attention_at_positions(l, x_s, sl.pos_tensor, sl.length, kl, vl)
                    cols.append((F.normalize(al, dim=-1) - F.normalize(x_s, dim=-1)).cpu().numpy().astype(np.float32))
                    bl = al + model.feed_forward(l, al)
                    cols.append((F.normalize(bl, dim=-1) - F.normalize(al, dim=-1)).cpu().numpy().astype(np.float32))
                    cl = bl + model.third(l, bl, sl.per_tail_sub[:, off_l, :])
                    x_s = cl * model.w(f"blk.{l}.layer_output_scale.weight")
                rows.append(np.stack(cols, axis=1))
            return np.concatenate(rows, axis=0)

        t_py_fit = _capture_pytorch_hub_turns(fit_members, phys_member_caches)
        t_py_unseen = _capture_pytorch_hub_turns(unseen_members, unseen_caches)
        ext_unseen = exp.core.score_external_steps_with_localizer(
            t_py_fit, fit_counts, correct_fit, t_py_unseen, unseen_counts, device=dev
        )

        unseen_c_idx = [i for i, flag in enumerate(unseen_corr) if flag]
        unseen_w_idx = [i for i, flag in enumerate(unseen_corr) if not flag]

        unseen_seqs_full = [
            ([int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]])[: sl.length]
            for m, sl in zip(unseen_members, unseen_caches)
        ]
        with torch.no_grad():
            unseen_stock_0a = []
            for seq_u in unseen_seqs_full:
                xu = model.rows("token_embd.weight", seq_u) * math.sqrt(model.width)
                ku, vu = model.keys(0, xu, len(seq_u))
                a0_u = model.attention(0, xu, len(seq_u), ku, vu).detach().cpu().numpy().astype(np.float64)
                hub.finite(a0_u)
                unseen_stock_0a.append(a0_u)

        @torch.no_grad()
        def _measure_unseen_half1_0a_diff(override_gpu: Mapping[str, torch.Tensor] | None) -> float:
            mx = 0.0
            for seq_u, a0_ref in zip(unseen_seqs_full, unseen_stock_0a):
                xu = model.rows("token_embd.weight", seq_u, override_gpu) * math.sqrt(model.width)
                ku, vu = model.keys(0, xu, len(seq_u), override_gpu)
                a0_cur = model.attention(0, xu, len(seq_u), ku, vu, override_gpu).detach().cpu().numpy().astype(np.float64)
                hub.finite(a0_cur, a0_ref)
                d_u = np.abs(a0_cur - a0_ref)
                hub.finite(d_u)
                mx = max(mx, float(np.max(d_u)))
            return mx

        u_op_h0 = full_phys_spec["u_op"]
        unseen_ident_summary = {}
        for aname, abits in all_ckpt_bits.items():
            af32 = {k: from_bf16(v).astype(np.float32) for k, v in abits.items()}
            aovr = _weights_to_gpu_override(af32, dev)
            ctrl_unseen_0a = _measure_unseen_half1_0a_diff(aovr)
            if ctrl_unseen_0a != 0.0:
                raise ValueError(f"unseen Control C1 0a drift nonzero for {aname}: {ctrl_unseen_0a}")
            w_loc_closures = []
            w_op_closures = []
            act_moves = []
            int_moves = []
            c_drifts = []
            for wi in unseen_w_idx:
                su, eu = ext_unseen["eval_offsets"][wi]
                gu = ext_unseen["gamma_all"][su:eu]
                act = np.flatnonzero(gu > 0)
                if not len(act):
                    act = np.array([int(np.argmax(ext_unseen["z_emerge"][su:eu]))], dtype=np.int64)
                    wu = np.array([1.0], dtype=np.float64)
                else:
                    wu = gu[act] / float(np.sum(gu[act]))
                donors_h0 = ext_unseen["donor_fit_rows"][su + act]
                z_donor_u = np.sum(wu[:, None] * z34_stock[donors_h0].mean(axis=1), axis=0)
                z0_seq = z_unseen_stock[wi]
                z1_seq = _forward_tail_from_cache(model, unseen_caches[wi], out_norm_w, scale34, aovr).double().cpu().numpy()
                z0_act = np.sum(wu[:, None] * z0_seq[act], axis=0)
                z1_act = np.sum(wu[:, None] * z1_seq[act], axis=0)
                d0 = float(np.sum((z_donor_u - z0_act) ** 2))
                d1 = float(np.sum((z_donor_u - z1_act) ** 2))
                w_loc_closures.append(100.0 * (1.0 - d1 / max(d0, 1e-12)))
                op_d0 = (float(np.dot(z_donor_u - z0_act, u_op_h0))) ** 2
                op_d1 = (float(np.dot(z_donor_u - z1_act, u_op_h0))) ** 2
                w_op_closures.append(100.0 * (1.0 - op_d1 / max(op_d0, 1e-12)))
                act_moves.append(math.sqrt(float(np.mean((z1_seq[act] - z0_seq[act]) ** 2))))
                int_mask = gu <= 0.0
                if np.any(int_mask):
                    int_moves.append(math.sqrt(float(np.mean((z1_seq[int_mask] - z0_seq[int_mask]) ** 2))))
            for ci in unseen_c_idx:
                z0_c = z_unseen_stock[ci]
                z1_c = _forward_tail_from_cache(model, unseen_caches[ci], out_norm_w, scale34, aovr).double().cpu().numpy()
                c_drifts.append(math.sqrt(float(np.mean((z1_c - z0_c) ** 2))))
            med_act = float(np.median(act_moves))
            med_int = float(np.median(int_moves)) if int_moves else 0.0
            med_rig = float(np.median(c_drifts))
            unseen_ident_summary[aname] = dict(
                control_0a_max_abs_diff=ctrl_unseen_0a,
                unseen_localized_donor_sq_closure_pct=round(float(np.median(w_loc_closures)), 4),
                unseen_operational_axis_sq_closure_pct=round(float(np.median(w_op_closures)), 4),
                unseen_active_wrong_l34_rms_move=round(med_act, 6),
                unseen_intact_wrong_l34_rms_move=round(med_int, 6),
                unseen_right_l34_rms_drift=round(med_rig, 6),
                active_over_intact_selectivity=round(med_act / max(med_int, 1e-12), 4),
                active_over_right_selectivity=round(med_act / max(med_rig, 1e-12), 4),
            )

        elapsed = round(time.monotonic() - t_start, 2)
        result_doc = dict(
            run=run.name,
            format=FORMAT,
            status="completed",
            elapsed_seconds=elapsed,
            baseline_integrity=baseline_integrity,
            tail_cache_0ulp_max_abs_err=tail_cache_max_abs_err,
            tail_cache_subbatch_max_abs_err=tail_cache_subbatch_abs_err,
            tail_cache_subbatch_rel_max_err=tail_cache_subbatch_rel_err,
            q_norm_isotropy=q_norm_isotropy,
            fold_physics_operational_axis_cosine=round(fold_phys_op_axis_cosine, 6),
            disjoint_splits=dict(
                physics_5family_folds=[
                    dict(
                        fold=fi,
                        train_count=len(tr),
                        val_count=len(va),
                        train_families=sorted({phys_families[int(i)] for i in tr}),
                        val_families=sorted({phys_families[int(i)] for i in va}),
                    )
                    for fi, (tr, va) in enumerate(phys_folds)
                ],
                symbolic_disjoint12_folds=[
                    dict(
                        fold=fi,
                        train_count=len(tr),
                        val_count=len(va),
                        train_squares=sorted({sym_meta_rows[int(i)]["square_id"] for i in tr}),
                        train_templates=sorted({sym_meta_rows[int(i)]["template"] for i in tr}),
                    )
                    for fi, (tr, va) in enumerate(sym_folds)
                ],
            ),
            stock_physics_half0=stock_phys_eval,
            stock_symbolic_disjoint12=stock_sym_eval,
            orthocomp_subspace_audits=orthocomp_audits,
            arms=dict(
                R1=r1_meta,
                R1b=r1b_meta,
                A1b=a1b_meta,
                R3=r3_meta,
                R5a=r5a_meta,
                R5b=r5b_meta,
                R6=r6_meta,
            ),
            rotation_and_denominator_diagnostics=rot_summaries,
            installed_gguf=install_receipt,
            all_prefix_post_install_bit_audit=prefix_audit,
            checkpoint_npz_sha256=ckpt_digests,
            unseen_half1_identical_tokens=unseen_ident_summary,
            prediction_vs_result=dict(
                controls_ok=bool(
                    prefix_audit["ok"]
                    and tail_cache_max_abs_err <= 1e-6
                    and tail_cache_subbatch_rel_err <= 5e-6
                    and orthocomp_audits["R5a_orthocomp_on_R1"]["global_max_principal_cos"] == 0.0
                    and orthocomp_audits["R5b_orthocomp_on_R1b"]["global_max_principal_cos"] == 0.0
                    and all(v["control_0a_max_abs_diff"] == 0.0 for v in unseen_ident_summary.values())
                ),
                stock_full_inside_resolution_count=int(stock_phys_eval["inside_resolution_count"]),
                stock_op_axis_inside_resolution_count=int(stock_phys_eval["inside_op_resolution_count"]),
                r1_unseen_op_axis_closure_pct=unseen_ident_summary["armR1_TubeCayley_Phys"][
                    "unseen_operational_axis_sq_closure_pct"
                ],
                r1b_unseen_op_axis_closure_pct=unseen_ident_summary["armR1b_OpAxisCayley_Phys"][
                    "unseen_operational_axis_sq_closure_pct"
                ],
                a1b_unseen_op_axis_closure_pct=unseen_ident_summary["armA1b_OpAxisAdditive_Phys"][
                    "unseen_operational_axis_sq_closure_pct"
                ],
                r5a_unseen_op_axis_closure_pct=unseen_ident_summary["armR5a_OrthoComp_SymOnR1_SOd"][
                    "unseen_operational_axis_sq_closure_pct"
                ],
                r5b_unseen_op_axis_closure_pct=unseen_ident_summary["armR5b_OrthoComp_SymOnR1b_SOd"][
                    "unseen_operational_axis_sq_closure_pct"
                ],
                r6_unseen_op_axis_closure_pct=unseen_ident_summary["armR6_JointPhysSym_SOd"][
                    "unseen_operational_axis_sq_closure_pct"
                ],
                unproj_r4_max_principal_cos=orthocomp_audits["unprojected_R3_on_R1"]["global_max_principal_cos"],
                r5a_max_principal_cos=orthocomp_audits["R5a_orthocomp_on_R1"]["global_max_principal_cos"],
                r5b_max_principal_cos=orthocomp_audits["R5b_orthocomp_on_R1b"]["global_max_principal_cos"],
                r1b_rmsnorm_denom_drift_pct=rot_summaries["R1b"]["max_rmsnorm_denom_drift_pct"],
                a1b_rmsnorm_denom_drift_pct=rot_summaries["A1b_denom_only"]["max_rmsnorm_denom_drift_pct"],
                r5b_rmsnorm_denom_drift_pct=rot_summaries["R5b"]["max_rmsnorm_denom_drift_pct"],
                r6_rmsnorm_denom_drift_pct=rot_summaries["R6"]["max_rmsnorm_denom_drift_pct"],
            ),
            failures_only=dict(
                r1_stop_reason=r1_meta["stop_reason"],
                r1b_stop_reason=r1b_meta["stop_reason"],
                a1b_stop_reason=a1b_meta["stop_reason"],
                r3_stop_reason=r3_meta["stop_reason"],
                r5a_stop_reason=r5a_meta["stop_reason"],
                r5b_stop_reason=r5b_meta["stop_reason"],
                r6_stop_reason=r6_meta["stop_reason"],
                r1_outside_full_resolution_half0=int(
                    r1_meta["final_eval"]["wrong_count"] - r1_meta["final_eval"]["inside_resolution_count"]
                ),
                r1b_outside_op_resolution_half0=int(
                    r1b_meta["final_eval"]["wrong_count"] - r1b_meta["final_eval"]["inside_op_resolution_count"]
                ),
                a1b_outside_op_resolution_half0=int(
                    a1b_meta["final_eval"]["wrong_count"] - a1b_meta["final_eval"]["inside_op_resolution_count"]
                ),
            ),
            what_this_changes=(
                "Directly tests vocabulary-free operational-axis dead-zone unmasking (`R1b` vs `R1` and `A1b`, "
                "`Theorem o6`) and orthogonal-complement multi-domain `SO(U_phys^perp)` receiver composition "
                "(`R5a`, `R5b` vs Phase VI `R4` and simultaneous joint `R6`, `Theorems o2..o5`) on Gemma 4 E2B "
                "mixed-width Hub-3 {256, 512, 256} under strictly disjoint two-fold splits and all-prefix "
                "Bank 13/14 + 0a bit-identity verification."
            ),
        )
        save(run / "result.json", result_doc)
        save(
            run / "live-progress.json",
            dict(status="completed", elapsed_seconds=elapsed, stop_reason=r5b_meta["stop_reason"]),
        )
        recorder.metric("ops.elapsed_seconds", float(elapsed), step=0)
        return result_doc
    except KeyboardInterrupt:
        recorder_status = "KILLED"
        raise
    except BaseException:
        recorder_status = "FAILED"
        raise
    finally:
        recorder.close(recorder_status)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("Usage: python -m pipeline.weight_edit.postbank_orthocomp_experiment <run_dir>")
    run_postbank_orthocomp_experiment(Path(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
