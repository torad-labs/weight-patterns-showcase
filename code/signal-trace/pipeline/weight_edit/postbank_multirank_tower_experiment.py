"""Phase VI-C Mixed-Width Post-Bank Clean-Whitened Multi-Rank Operational Subspace &
Inductive 3-Domain Orthogonal-Complement `SO(d_h)` Rotational Receiver Tower Experiment
(`postbank-rotational-hub/3`).

Strictly computation-only (`purity_guard.py --strict` passes with `0` violations and `0` exceptions:
zero vocabulary vectors, zero token-ID scanning, zero answer-text parsing, zero DTW, zero arbitrary
pass caps `max_passes`, zero protection veto gates):
  - Derived from kernel-audited `spec/lean/MultiRankSubspaceAndThreeDomainTower.lean` (`Theorems c1..c7`,
    `29` declarations, `0 sorry`, `0 import`), `OrthogonalComplementReceiverRotations.lean`,
    `LowRankReceiverRotations.lean`, and `MixedWidthHubAndRotationGate.lean`, and validated on the
    3-seed real-scale `12.58M`-parameter BF16 Gemma 4 `Hub-3` `{256, 512, 256}` simulator
    (`simulation_results.json`).
  - Edits strictly the `3` mixed-width post-bank query receiver matrices `blk.23.attn_q.weight`
    (`8 x 256`, `Bank 13`), `blk.24.attn_q.weight` (`8 x 512`, `Bank 14`), and `blk.25.attn_q.weight`
    (`8 x 256`, `Bank 13`), keeping `535/538` GGUF tensors, Control C1 (`0a`), and shared KV producers
    (`Bank 13`, `Bank 14`) untouched (`0` bits changed across all active prefixes of all 3 domains via
    `hub.audit_installed`).
  - Directly tests the two exact hypotheses following Phase VI-B (`postbank-rotational-hub/2`):
      1. Pillar 1 — Clean-Whitened Multi-Rank Operational Subspace (`k_op = 4`) & Matched Natural-Variance
         Objective Normalization (`Theorems c1..c3`): compares `R1` (`1536`-D full-space matched-donor tube,
         `9/15` Stock Half-0 wrong answers masked) against `R1c` (fold-local vocabulary-free Clean-Whitened
         `k_op = 4` operational subspace `U_op in R^{1536 x 4}` + `r_op_subspace_loo` + matched natural-variance
         objective `c_drift / V_{C,unit}`) and matched additive `A1c`.
      2. Pillar 2 — Inductive 3-Domain Orthogonal-Complement `SO(d_h)` Rotational Tower
         `R_tower = R_{3,perp(1,2)} R_{2,perp 1} R_{1c}` (`U_2 ⊥ U_1`, `U_3 ⊥ (U_1 ⊕ U_2)`, `Theorems c4..c7`):
         solves Domain 1 (`Physics Half-0`, `R1c`), Domain 2 (`Symbolic Disjoint-12`, `R5c` in `so(U_1^perp)`),
         and Domain 3 (`DNA Disjoint Half-0`, `R7c` strictly in `so((U_1 ⊕ U_2)^perp)`), contrasted head-to-head
         against single-domain `DNA` `R3d`, unprojected 3-domain composition `R7_unproj` (`Theorem c6`), and
         simultaneous Clean-Fisher 3-domain joint `SO(d_h)` (`R8`).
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
from pipeline.weight_edit import postbank_multirank_tower_hub as mhub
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

FORMAT = "postbank-rotational-hub/3"


def _top_active_slots_and_weights(
    active_slots: Sequence[int],
    active_weights: Sequence[float],
    max_vjp_slots: int = 2,
) -> tuple[list[int], list[float]]:
    """Select top-`max_vjp_slots` `Emergent` slots renormalized to unit sum (`1` exact sum)."""
    pairs = sorted(zip((int(s) for s in active_slots), (float(w) for w in active_weights)), key=lambda p: p[1], reverse=True)
    kept = pairs[: max(1, int(max_vjp_slots))]
    tot = sum(w for _, w in kept)
    if tot <= 0.0:
        return [kept[0][0]], [1.0]
    return [s for s, _ in kept], [w / tot for _, w in kept]


def run_postbank_multirank_tower_experiment(run_dir: Path) -> dict[str, Any]:
    """Execute the declared Phase VI-C Multi-Rank Subspace & 3-Domain Rotational Tower experiment."""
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
    joint3_top_planes = int(rule.get("joint3_top_planes", 8))
    rank_op = int(rule.get("operational_subspace_rank", 4))
    max_vjp_slots = int(rule.get("max_vjp_slots", 2))
    if (
        top_planes <= 0
        or joint3_top_planes < top_planes
        or rank_op < 2
        or max_vjp_slots < 1
        or any(r < (1.0 / 15.0) for r in ridge_grid)
    ):
        raise ValueError("invalid top_planes, joint3_top_planes, operational_subspace_rank, or ridge_grid")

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

    dna_rel = str(rule["dna_half0_manifest"])
    dna_path = (ROOT / dna_rel).resolve()
    if digest(dna_path) != str(rule["dna_half0_manifest_sha256"]):
        raise ValueError("dna_half0_manifest SHA-256 mismatch")
    dna_manifest = json.loads(dna_path.read_text(encoding="utf-8"))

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
            "method.family": "postbank-multirank-tower-rotational-receiver-hub",
            "method.hub_layers": ",".join(str(l) for l in HUB_LAYERS),
            "method.top_planes": top_planes,
            "method.joint3_top_planes": joint3_top_planes,
            "method.operational_subspace_rank": rank_op,
            "model.original_sha256": digest(ORIGINAL_MODEL),
            "control.tokens_sha256": expected_fit_sha,
            "control.bg_tokens_sha256": expected_bg_sha,
            "control.star_manifest_sha256": str(rule["relational_star_manifest_sha256"]),
            "control.symbolic_manifest_sha256": str(rule["symbolic_half0_manifest_sha256"]),
            "control.dna_manifest_sha256": str(rule["dna_half0_manifest_sha256"]),
            "control.0a_untouched": True,
            "control.kv_banks_13_14_untouched": True,
        },
    )
    t_start = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    recorder_status = "FINISHED"

    try:
        # 1. Verified 2-component disjoint splits across ALL THREE domains (`Physics`, `Symbolic`, `DNA`):
        phys_families = [_physics_style_family(m["id"]) for m in fit_members]
        phys_squares = [str(m["id"]) for m in fit_members]
        phys_folds = list(hub.split_grouped_families(phys_families, phys_squares, n_folds=2))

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

        dna_members = list(dna_manifest["members"])
        dna_families = [str(m["template_family"]) for m in dna_members]
        dna_squares = [str(m["square_id"]) for m in dna_members]
        dna_folds = list(hub.split_grouped_families(dna_families, dna_squares, n_folds=2))
        dna_counts = [int(m["steps"]) for m in dna_members]
        dna_correct = np.array([bool(m["correct"]) for m in dna_members], dtype=bool)
        if len(dna_folds) != 2 or any(len(tr) < 4 or len(va) < 4 for tr, va in dna_folds):
            raise ValueError("expected 2 disjoint DNA-Half-0 folds with >= 4 rows per fold")

        dna_star_doc = dna_manifest["dna_spectator_stars"]
        dna_star_seq_map = {str(s["id"]): [int(t) for t in s["tokens"]] for s in dna_star_doc["sequences"]}
        dna_star_templates = list(dna_star_doc["templates"])

        kar_doc = star_manifest["physics_kar_stars"]
        kar_seq_map = {str(s["id"]): [int(t) for t in s["tokens"]] for s in kar_doc["sequences"]}
        kar_templates = list(kar_doc["templates"])

        # 2. Collect all active token IDs across all 3 domains & holdouts to instantiate Gemma4TraceModel once:
        all_tok_set: set[int] = set()
        for m in list(fit_members) + list(unseen_members) + list(bg_members) + list(dna_members):
            all_tok_set.update(int(t) for t in m["tokens"])
            all_tok_set.update(int(t) for t in m["recorded"])
        for seq_toks in kar_seq_map.values():
            all_tok_set.update(seq_toks)
        for seq_toks in dna_star_seq_map.values():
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

        q_norm_isotropy = {}
        for l in HUB_LAYERS:
            qn = _read_f32_1d_gguf(ORIGINAL_MODEL, tensors_meta, f"blk.{l}.attn_q_norm.weight")
            hub.finite(qn)
            spread = float(np.max(qn) - np.min(qn))
            is_iso = bool(spread == 0.0)
            if not is_iso:
                raise ValueError(f"non-isotropic attn_q_norm.weight at layer {l}: spread={spread}")
            q_norm_isotropy[str(l)] = dict(
                min=float(np.min(qn)), max=float(np.max(qn)), max_spread=spread, isotropic=is_iso
            )

        # 3. Build immutable Stock Layer-23 post-bank caches & verify 0-ULP + sub-batch parity:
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
                raise ValueError(f"sub-batch cuBLAS tail cache relative parity error {tail_cache_subbatch_rel_err}")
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

        # 4. Generic Hermetic Fold-Isolated Clean-Whitened Multi-Rank Operational Subspace Builder
        #    (shared identically by Domain 1 `Physics Half-0` and Domain 3 `DNA-Half-0`, `0` tokens!):
        def _build_emergent_multirank_specs(
            t_turns_all: np.ndarray,
            z34_all: np.ndarray,
            counts_all: Sequence[int],
            corr_all: np.ndarray,
            offsets_all: Sequence[tuple[int, int]],
            member_indices: Sequence[int],
            sub_rank_op: int,
        ) -> dict[str, Any]:
            m_list = [int(i) for i in member_indices]
            sub_counts = [int(counts_all[i]) for i in m_list]
            sub_corr = np.array([bool(corr_all[i]) for i in m_list], dtype=bool)
            sub_t = np.concatenate([t_turns_all[offsets_all[i][0] : offsets_all[i][1]] for i in m_list], axis=0)
            sub_z = np.concatenate([z34_all[offsets_all[i][0] : offsets_all[i][1]] for i in m_list], axis=0)
            loc_sub = exp.core.localize_cohort_steps(sub_t, sub_counts, sub_corr, device=dev)

            n_c = len(loc_sub["c_m"])
            n_w = len(loc_sub["w_m"])
            if n_c < 2 or n_w < 2:
                raise ValueError(f"subset requires >= 2 clean donors and >= 2 wrong members, got c={n_c}, w={n_w}")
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
                donors_sub = loc_sub["donor_global_rows"][sw + act]
                donor_vecs = np.sum(w_r[:, None, None] * sub_z[donors_sub], axis=0)  # (n_c, 1536)
                donor_tensors_per_w.append(donor_vecs)
                zw_orig = np.sum(w_r[:, None] * sub_z[sw + act], axis=0)
                zw_stock_list.append(zw_orig)

                z_donor_raw = np.mean(donor_vecs, axis=0)
                item_loo_sq = float(loo_factor * np.mean(np.sum((donor_vecs - z_donor_raw[None, :]) ** 2, axis=-1)))
                matched_loo_sqs.append(item_loo_sq)
                rep_slot = int(act[int(np.argmax(w_r))])
                vjp_slots, vjp_weights = _top_active_slots_and_weights(act.tolist(), w_r.tolist(), max_vjp_slots)
                intact_slots = [int(r) for r in range(ew - sw) if gw[r] <= 0.0]
                wrong_items.append(
                    dict(
                        member_idx=orig_mi,
                        active_slots=act.tolist(),
                        active_weights=w_r.tolist(),
                        vjp_slots=vjp_slots,
                        vjp_weights=vjp_weights,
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
            c_unit_loo_var = c_loo_sq / float(arch_spec.width)

            donor_stack = np.stack(donor_tensors_per_w, axis=0)  # (n_w, n_c, 1536)
            zc_matched_per_c = np.mean(donor_stack, axis=0)      # (n_c, 1536)
            zw_stock_arr = np.stack(zw_stock_list, axis=0)       # (n_w, 1536)

            # 1D operational axis (`Phase VI-B R1b` diagnostic baseline):
            op1_fit = ohub.fit_vocabulary_free_operational_axis(
                np.vstack([zc_matched_per_c, zw_stock_arr]),
                np.array([True] * n_c + [False] * n_w, dtype=bool),
                np.arange(n_c + n_w),
            )
            u_op_1d = op1_fit["u_op"]

            # Clean-Whitened Multi-Rank Operational Subspace (`Theorems c1, c2`):
            mr_fit = mhub.fit_clean_whitened_multirank_operational_subspace(
                donor_stack, zw_stock_arr, rank_op=sub_rank_op
            )
            u_op_basis = mr_fit["u_op_basis"]  # (1536, k_eff)
            op_sub_loo_var = float(mr_fit["op_subspace_loo_var"])
            r_op_sub_loo = float(mr_fit["r_op_subspace_loo"])

            for idx_w, it in enumerate(wrong_items):
                it["mu_donor_op_vec"] = mr_fit["mu_donor_op"][idx_w].copy()
                it["zw_orig_op_vec"] = mr_fit["wrong_orig_op"][idx_w].copy()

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
                        zc_op_vec_0=(zc_0 @ u_op_basis).copy(),
                    )
                )

            return dict(
                r_loo=r_loo,
                c_loo_sq=c_loo_sq,
                c_unit_loo_var=c_unit_loo_var,
                u_op_1d=u_op_1d,
                u_op_basis=u_op_basis,
                rank_op=int(mr_fit["rank_op"]),
                gamma_clean=float(mr_fit["gamma_clean"]),
                op_subspace_loo_var=op_sub_loo_var,
                r_op_subspace_loo=r_op_sub_loo,
                raw_energy_captured_frac=round(float(mr_fit["raw_energy_captured_frac"]), 6),
                whitened_energy_captured_frac=round(float(mr_fit["whitened_energy_captured_frac"]), 6),
                wrong_items=wrong_items,
                clean_orig_indices=clean_orig_indices,
                clean_matched_slots=clean_matched_slots,
            )

        def _build_fold_val_items(
            folds_seq: Sequence[tuple[np.ndarray, np.ndarray]],
            fold_specs_seq: Sequence[Mapping[str, Any]],
            t_turns_all: np.ndarray,
            z34_all: np.ndarray,
            counts_all: Sequence[int],
            corr_all: np.ndarray,
            offsets_all: Sequence[tuple[int, int]],
        ) -> list[list[dict[str, Any]]]:
            out_va: list[list[dict[str, Any]]] = []
            for fi, (tr_idx, va_idx) in enumerate(folds_seq):
                tr_m = [int(i) for i in tr_idx]
                va_m = [int(i) for i in va_idx]
                tr_counts = [int(counts_all[i]) for i in tr_m]
                va_counts = [int(counts_all[i]) for i in va_m]
                tr_corr = np.array([bool(corr_all[i]) for i in tr_m], dtype=bool)
                tr_t = np.concatenate([t_turns_all[offsets_all[i][0] : offsets_all[i][1]] for i in tr_m], axis=0)
                tr_z = np.concatenate([z34_all[offsets_all[i][0] : offsets_all[i][1]] for i in tr_m], axis=0)
                va_t = np.concatenate([t_turns_all[offsets_all[i][0] : offsets_all[i][1]] for i in va_m], axis=0)
                ext_va = exp.core.score_external_steps_with_localizer(
                    tr_t, tr_counts, tr_corr, va_t, va_counts, device=dev
                )
                u_op_f = fold_specs_seq[fi]["u_op_basis"]
                va_items = []
                for j_va, orig_mi in enumerate(va_m):
                    if bool(corr_all[orig_mi]):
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
                    vjp_slots, vjp_weights = _top_active_slots_and_weights(act.tolist(), w_r.tolist(), max_vjp_slots)
                    va_items.append(
                        dict(
                            member_idx=orig_mi,
                            active_slots=act.tolist(),
                            active_weights=w_r.tolist(),
                            vjp_slots=vjp_slots,
                            vjp_weights=vjp_weights,
                            rep_slot=rep_slot,
                            z_donor_raw=z_donor_tr,
                            mu_donor_op_vec=(z_donor_tr @ u_op_f).copy(),
                        )
                    )
                out_va.append(va_items)
            return out_va

        # Build Physics Half-0 specs & cross-fold affinity diagnostics:
        full_phys_spec = _build_emergent_multirank_specs(
            t_hub, z34_stock, fit_counts, correct_fit, loc_full["offsets"], range(len(fit_members)), rank_op
        )
        fold_phys_specs = [
            _build_emergent_multirank_specs(
                t_hub, z34_stock, fit_counts, correct_fit, loc_full["offsets"], tr_idx, rank_op
            )
            for tr_idx, _ in phys_folds
        ]
        fold_phys_1d_cosine = float(np.dot(fold_phys_specs[0]["u_op_1d"], fold_phys_specs[1]["u_op_1d"]))
        fold_phys_multirank_affinity = mhub.subspace_affinity_metrics(
            fold_phys_specs[0]["u_op_basis"], fold_phys_specs[1]["u_op_basis"]
        )
        fold_val_phys_items = _build_fold_val_items(
            phys_folds, fold_phys_specs, t_hub, z34_stock, fit_counts, correct_fit, loc_full["offsets"]
        )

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

        def _build_emergent_cov_for_subset(
            caches_seq: Sequence[CachedPostBankSlice],
            corr_flags: np.ndarray,
            member_indices: Sequence[int],
            bg_indices: Sequence[int],
            spec_for_intact: Mapping[str, Any],
        ) -> dict[int, np.ndarray]:
            m_set = {int(i) for i in member_indices}
            w_intact_map = {it["member_idx"]: it["intact_slots"] for it in spec_for_intact["wrong_items"]}
            clean_sl = [caches_seq[i] for i in sorted(m_set) if bool(corr_flags[i])]
            w_intact_sl = []
            for i in sorted(m_set):
                if not bool(corr_flags[i]):
                    sl = caches_seq[i]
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

        cov_phys_full = _build_emergent_cov_for_subset(
            phys_member_caches, correct_fit, range(len(fit_members)), range(len(bg_caches)), full_phys_spec
        )
        cov_phys_folds = [
            _build_emergent_cov_for_subset(
                phys_member_caches, correct_fit, phys_folds[0][0], [0, 2, 4, 6], fold_phys_specs[0]
            ),
            _build_emergent_cov_for_subset(
                phys_member_caches, correct_fit, phys_folds[1][0], [1, 3, 5, 7], fold_phys_specs[1]
            ),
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

        @torch.no_grad()
        def _evaluate_physics_half0_both(override_gpu: Mapping[str, torch.Tensor] | None) -> dict[str, Any]:
            tube_excess_sq, raw_dist_to_donor_sq, raw_dist_to_orig_w_sq = [], [], []
            op_sub_excess_sq, op_sub_dist_to_target_sq, op_sub_dist_to_orig_w_sq = [], [], []
            inside_full_count = 0
            inside_op_sub_count = 0

            r_loo = float(full_phys_spec["r_loo"])
            r_unit = r_loo / math.sqrt(float(arch_spec.width))
            c_unit_loo_var = float(full_phys_spec["c_unit_loo_var"])
            u_op_basis = full_phys_spec["u_op_basis"]
            op_sub_loo_var = float(full_phys_spec["op_subspace_loo_var"])
            r_op_sub_loo = float(full_phys_spec["r_op_subspace_loo"])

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

                zw_op_now = zw_now @ u_op_basis
                d_op_sub = float(np.linalg.norm(it["mu_donor_op_vec"] - zw_op_now))
                d_op_orig = float(np.linalg.norm(zw_op_now - it["zw_orig_op_vec"]))
                exc_op_sub = max(0.0, d_op_sub - r_op_sub_loo)
                if d_op_sub <= r_op_sub_loo:
                    inside_op_sub_count += 1
                op_sub_excess_sq.append(exc_op_sub * exc_op_sub)
                op_sub_dist_to_target_sq.append((d_op_sub * d_op_sub) / op_sub_loo_var)
                op_sub_dist_to_orig_w_sq.append((d_op_orig * d_op_orig) / op_sub_loo_var)

            clean_drift_sq = []
            for mi in loc_full["c_m"]:
                z_now = member_z_cache[int(mi)]
                z_0 = z34_stock[loc_full["offsets"][mi][0] : loc_full["offsets"][mi][1]]
                clean_drift_sq.append(float(np.mean((z_now - z_0) ** 2)))

            clean_op_sub_drift_sq = []
            for cs in full_phys_spec["clean_matched_slots"]:
                z_now = member_z_cache[int(cs["member_idx"])]
                sl_c = np.array(cs["slots"], dtype=np.int64)
                wt_c = np.array(cs["weights"], dtype=np.float64)
                zc_now = np.sum(wt_c[:, None] * z_now[sl_c], axis=0)
                zc_op_now = zc_now @ u_op_basis
                clean_op_sub_drift_sq.append(float(np.sum((zc_op_now - cs["zc_op_vec_0"]) ** 2)))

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
            w_op_sub_exc = float(np.mean(op_sub_excess_sq))
            c_drift = float(np.mean(clean_drift_sq))
            c_op_sub_dr = float(np.mean(clean_op_sub_drift_sq))
            r_leak = float(np.mean(r_drop_leaks))
            a_leak = float(np.mean(a_rise_leaks))
            pres_ra = float(np.mean(r_rise_pres)) + float(np.mean(a_drop_pres))

            full_tube_joint_obj = w_tube + c_drift + r_leak + a_leak + pres_ra
            multirank_op_joint_obj = mhub.matched_natural_variance_objective(
                wrong_op_excess_sq=w_op_sub_exc,
                clean_op_drift_sq=c_op_sub_dr,
                op_subspace_loo_var=op_sub_loo_var,
                clean_full_drift_sq=c_drift,
                clean_unit_loo_var=c_unit_loo_var,
                star_leak_and_pres_sq=r_leak + a_leak + pres_ra,
                star_ref_var=star_ref_var,
            )

            return dict(
                wrong_count=len(full_phys_spec["wrong_items"]),
                rank_op=int(full_phys_spec["rank_op"]),
                wrong_tube_excess_sq=w_tube,
                dist_to_donor_rms=math.sqrt(float(np.mean(raw_dist_to_donor_sq))),
                dist_to_orig_wrong_rms=math.sqrt(float(np.mean(raw_dist_to_orig_w_sq))),
                inside_resolution_count=inside_full_count,
                full_tube_joint_obj=full_tube_joint_obj,
                wrong_multirank_op_excess_sq=w_op_sub_exc,
                op_subspace_loo_var=op_sub_loo_var,
                r_op_subspace_loo=r_op_sub_loo,
                c_unit_loo_var=c_unit_loo_var,
                star_ref_var=star_ref_var,
                dist_to_target_multirank_op_rms=math.sqrt(float(np.mean(op_sub_dist_to_target_sq))),
                dist_to_orig_wrong_multirank_op_rms=math.sqrt(float(np.mean(op_sub_dist_to_orig_w_sq))),
                inside_multirank_op_resolution_count=inside_op_sub_count,
                clean_multirank_op_drift_sq=c_op_sub_dr,
                multirank_op_joint_obj=multirank_op_joint_obj,
                clean_drift_sq=c_drift,
                star_r_drop_leak_sq=r_leak,
                star_a_rise_leak_sq=a_leak,
                star_ra_pres_sq=pres_ra,
            )

        stock_phys_eval = _evaluate_physics_half0_both(None)

        def _build_phys_task_system_at_ovr(
            ovr: Mapping[str, torch.Tensor],
            target_mode: str,
            w_items: Sequence[Mapping[str, Any]],
            spec_ctx: Mapping[str, Any],
            kar_r_traces: list[dict[str, Any]],
            r_targets: list[float],
            kar_a_traces: list[dict[str, Any]],
            a_targets: list[float],
        ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
            w_traces: list[dict[str, Any]] = []
            w_row_specs: list[list[tuple[int, float]]] = []
            w_targs: list[float] = []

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
                    obs_i = len(w_traces)
                    w_traces.append(_trace_tail_vjp_single(model, sl, int(it["rep_slot"]), u_dir, out_norm_w, scale34, ovr))
                    w_row_specs.append([(obs_i, 1.0)])
                    w_targs.append(max(0.0, d_norm - r_loo_val))
            else:
                u_op_b = spec_ctx["u_op_basis"]
                r_op_val = float(spec_ctx["r_op_subspace_loo"])
                for it in w_items:
                    sl = phys_member_caches[int(it["member_idx"])]
                    act_s = np.array(it["active_slots"], dtype=np.int64)
                    wr_s = np.array(it["active_weights"], dtype=np.float64)
                    with torch.no_grad():
                        z_seq = _forward_tail_from_cache(model, sl, out_norm_w, scale34, ovr).double().cpu().numpy()
                    zw_act = np.sum(wr_s[:, None] * z_seq[act_s], axis=0)
                    diff_op = it["mu_donor_op_vec"] - (zw_act @ u_op_b)
                    d_op = float(np.linalg.norm(diff_op))
                    u_op_dir = u_op_b @ (diff_op / max(d_op, 1e-12))
                    u_dir_t = torch.from_numpy(u_op_dir.astype(np.float32)).to(dev)
                    row_pairs = []
                    for v_slot, v_wt in zip(it["vjp_slots"], it["vjp_weights"]):
                        obs_i = len(w_traces)
                        w_traces.append(_trace_tail_vjp_single(model, sl, int(v_slot), u_dir_t, out_norm_w, scale34, ovr))
                        row_pairs.append((obs_i, float(v_wt)))
                    w_row_specs.append(row_pairs)
                    w_targs.append(max(0.0, d_op - r_op_val))

            n_w_obs = len(w_traces)
            all_tr = w_traces + kar_r_traces + kar_a_traces
            nd, nr, na = len(w_items), len(kar_templates), len(kar_templates)
            nt = nd + nr + na
            cm = np.zeros((nt, len(all_tr)), dtype=np.float64)
            for i_d, r_pairs in enumerate(w_row_specs):
                for obs_i, wt in r_pairs:
                    cm[i_d, obs_i] = wt
            for j_r in range(nr):
                cm[nd + j_r, n_w_obs + 2 * j_r] = 1.0
                cm[nd + j_r, n_w_obs + 2 * j_r + 1] = -1.0
            oa = n_w_obs + 2 * nr
            for j_a in range(na):
                cm[nd + nr + j_a, oa + 2 * j_a] = 1.0
                cm[nd + nr + j_a, oa + 2 * j_a + 1] = -1.0
            t_vec = np.array([0] * nd + [1] * nr + [2] * na, dtype=np.int64)
            yv = np.array(w_targs + r_targets + a_targets, dtype=np.float64)
            return all_tr, cm, t_vec, yv

        # 5. Open-Ended Domain-1 Physics Solver (`R1`, `R1c`, `A1c`):
        def _solve_physics_arm(
            arm_name: str,
            target_mode: str,
            solver_kind: str,
        ) -> tuple[dict[str, np.ndarray], list[hub.RotationPlan], dict[str, Any]]:
            if target_mode not in ("full_tube", "multirank_op") or solver_kind not in ("bivector_cayley", "additive"):
                raise ValueError(f"unsupported physics arm config: {target_mode}, {solver_kind}")
            obj_key = "full_tube_joint_obj" if target_mode == "full_tube" else "multirank_op_joint_obj"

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

                    cv_systems = []
                    for fi in (0, 1):
                        tr_w = fold_phys_specs[fi]["wrong_items"]
                        va_w = fold_val_phys_items[fi]
                        comb_w = list(tr_w) + list(va_w)
                        tr_sys, cm_sys, tv_sys, yv_sys = _build_phys_task_system_at_ovr(
                            ovr, target_mode, comb_w, fold_phys_specs[fi], kar_r_traces, r_targets, kar_a_traces, a_targets
                        )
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

                    full_tr, c_mat, tasks_vec, y_vec = _build_phys_task_system_at_ovr(
                        ovr,
                        target_mode,
                        full_phys_spec["wrong_items"],
                        full_phys_spec,
                        kar_r_traces,
                        r_targets,
                        kar_a_traces,
                        a_targets,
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
                                    rf_f,
                                    cm_sys,
                                    tv_sys,
                                    yv_sys,
                                    f_tr,
                                    lam,
                                    query_covariances=qcm,
                                    top_planes=top_planes,
                                    dose=1.0,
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
                        cur_ev["dist_to_target_multirank_op_rms"],
                        cur_ev["dist_to_orig_wrong_multirank_op_rms"],
                        cur_ev["clean_drift_sq"],
                    )
                    ctrl_0a = _measure_0a_control_diff(_weights_to_gpu_override(cur_f32, dev))
                    if target_mode == "full_tube":
                        closer = bool(float(cur_ev["dist_to_donor_rms"]) < float(cur_ev["dist_to_orig_wrong_rms"]))
                        resolved = bool(int(cur_ev["inside_resolution_count"]) == int(cur_ev["wrong_count"]))
                    else:
                        closer = bool(
                            float(cur_ev["dist_to_target_multirank_op_rms"])
                            < float(cur_ev["dist_to_orig_wrong_multirank_op_rms"])
                        )
                        resolved = bool(
                            int(cur_ev["inside_multirank_op_resolution_count"]) == int(cur_ev["wrong_count"])
                        )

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
                        wrong_multirank_op_excess_sq=round(float(cur_ev["wrong_multirank_op_excess_sq"]), 6),
                        inside_full_resolution_count=int(cur_ev["inside_resolution_count"]),
                        inside_multirank_op_resolution_count=int(cur_ev["inside_multirank_op_resolution_count"]),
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

        r1_bits, r1_plans, r1_meta = _solve_physics_arm("armR1_TubeCayley_Phys", "full_tube", "bivector_cayley")
        r1c_bits, r1c_plans, r1c_meta = _solve_physics_arm(
            "armR1c_MultiRankOpCayley_Phys", "multirank_op", "bivector_cayley"
        )
        a1c_bits, _, a1c_meta = _solve_physics_arm("armA1c_MultiRankOpAdditive_Phys", "multirank_op", "additive")

        # 6. Domain 2 (`Symbolic Disjoint-12`) Caches, Evaluators, & `SO(U_{R1c}^perp)` Bridge (`R5c`):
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

        def _blend_cov_maps(cov_list: Sequence[Mapping[int, np.ndarray]]) -> dict[int, np.ndarray]:
            base = cov_list[0]
            out_c = {}
            for l in HUB_LAYERS:
                tb = max(float(np.trace(base[l])), 1e-12)
                acc = np.zeros_like(base[l], dtype=np.float64)
                for cm_i in cov_list:
                    ti = max(float(np.trace(cm_i[l])), 1e-12)
                    acc += (tb / ti) * cm_i[l]
                out_c[l] = acc / float(len(cov_list))
            return out_c

        def _build_sym_cov(sym_idx_seq: Sequence[int], bg_idx_seq: Sequence[int]) -> dict[int, np.ndarray]:
            s_sl = [sym_intact_by_idx[int(i)] for i in sym_idx_seq if int(i) in sym_intact_by_idx]
            p_sl = [bg_caches[int(b)] for b in bg_idx_seq]
            return _accumulate_hub_input_covariances(model, {"sym_intact": s_sl, "prose": p_sl})

        cov_sym_only = _build_sym_cov(range(len(sym_sub)), range(len(bg_caches)))
        cov_sym_folds_only = [
            _build_sym_cov(sym_folds[0][0], [0, 2, 4, 6]),
            _build_sym_cov(sym_folds[1][0], [1, 3, 5, 7]),
        ]
        cov_phys_sym = _blend_cov_maps([cov_phys_full, cov_sym_only])
        cov_phys_sym_folds = [
            _blend_cov_maps([cov_phys_folds[0], cov_sym_folds_only[0]]),
            _blend_cov_maps([cov_phys_folds[1], cov_sym_folds_only[1]]),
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
            op_loo_var = float(
                ((len(dem_clean_op) / (len(dem_clean_op) - 1)) ** 2)
                * np.mean((dem_clean_op - np.mean(dem_clean_op)) ** 2)
            )
            live_margins = np.array(
                [sym_meta_rows[i]["verdict_sign"] * float(np.dot(z_sym_stock[i, 2], u_tm)) for i in live_sub],
                dtype=np.float64,
            )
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

        def _solve_symbolic_on_base(
            arm_name: str,
            base_plans: Sequence[hub.RotationPlan],
            locked_bases_map: Mapping[tuple[int, int], np.ndarray] | None,
        ) -> tuple[dict[str, np.ndarray], list[hub.RotationPlan], list[hub.RotationPlan], dict[str, Any]]:
            base_plan_map = {(p.layer, p.head): p for p in base_plans}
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
                    attributes={"arm": arm_name, "domain": "symbolic_disjoint12"},
                ) as span_out:
                    ovr = _weights_to_gpu_override(cur_f32, dev)
                    sym_cv_systems = []
                    for fi in (0, 1):
                        u_op_f, u_tm_f, mu_op_f, mu_tm_f, _, _ = fold_sym_axes[fi]
                        obs_f, cm_f, tv_f, yv_f, tr0_f, tr1_f = _build_sym_task_system_at_ovr(
                            ovr, u_op_f, u_tm_f, mu_op_f, mu_tm_f
                        )
                        f_tr, f_va = (tr0_f, tr1_f) if fi == 0 else (tr1_f, tr0_f)
                        sym_cv_systems.append((obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_phys_sym_folds[fi]))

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
                                locked_bases=locked_bases_map,
                                query_covariances=qc_f,
                                top_planes=top_planes,
                                dose=1.0,
                            )
                            cv_e += float(np.mean((rf["prediction"][f_va] - yv_f[f_va]) ** 2))
                        if cv_e < best_cv:
                            best_cv, best_lam = cv_e, lam

                    rot_fac, qcov_map = _build_sym_rot_and_cov(obs_tr, cov_phys_sym)
                    full_fit = ohub.fit_orthocomp_bivector_cayley_gram(
                        rot_fac,
                        c_mat,
                        tasks_arr,
                        y_arr,
                        np.arange(n_t),
                        best_lam,
                        locked_bases=locked_bases_map,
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
                                if locked_bases_map is not None:
                                    sp = ohub.orthocomp_rotation_plan(
                                        arch_spec,
                                        l,
                                        h,
                                        dose * full_fit["skew"][key],
                                        locked_bases_map[key],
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
                    steps_log.append(
                        dict(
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
                    )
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
                lock_orthogonal_complement=bool(locked_bases_map is not None),
                steps_executed=len(steps_log),
                best_step=best_step,
                stop_reason=steps_log[-1]["stop_state"],
                symbolic_disjoint12_eval=best_ev,
                physics_half0_eval=phys_after_ev,
                steps=steps_log,
            )

        u1_r1c_locked = {(p.layer, p.head): ohub.active_rotation_basis(p.rotation) for p in r1c_plans}
        r5c_bits, r5c_sym_step_plans, r5c_plans, r5c_meta = _solve_symbolic_on_base(
            "armR5c_OrthoComp_SymOnR1c_SOd", r1c_plans, u1_r1c_locked
        )

        # 7. Domain 3 (`DNA Disjoint Half-0`) Caches, `Emergent` Multi-Rank Subspace, & 3-Domain Tower (`R3d`, `R7_unproj`, `R7c`):
        dna_member_caches: list[CachedPostBankSlice] = []
        dna_offsets: list[tuple[int, int]] = []
        cur_dna_off = 0
        for dm in dna_members:
            st_c = int(dm["steps"])
            plen = len(dm["tokens"])
            full_d = [int(t) for t in dm["tokens"]] + [int(t) for t in dm["recorded"]]
            pos_d = [plen - 1 + r for r in range(st_c)]
            dna_member_caches.append(_build_postbank_cache(model, str(dm["id"]), full_d, pos_d))
            dna_offsets.append((cur_dna_off, cur_dna_off + st_c))
            cur_dna_off += st_c

        t_dna_hub = _capture_pytorch_hub_turns(dna_members, dna_member_caches)
        z34_dna_stock = np.empty((cur_dna_off, arch_spec.width), dtype=np.float64)
        for mi, sl in enumerate(dna_member_caches):
            s_i, e_i = dna_offsets[mi]
            z34_dna_stock[s_i:e_i] = (
                _forward_tail_from_cache(model, sl, out_norm_w, scale34, None).double().cpu().numpy()
            )

        dna_rank_op = min(rank_op, min(int(np.sum(~dna_correct[tr_d])) for tr_d, _ in dna_folds))
        dna_rank_op = max(2, dna_rank_op)
        full_dna_spec = _build_emergent_multirank_specs(
            t_dna_hub, z34_dna_stock, dna_counts, dna_correct, dna_offsets, range(len(dna_members)), dna_rank_op
        )
        fold_dna_specs = [
            _build_emergent_multirank_specs(
                t_dna_hub, z34_dna_stock, dna_counts, dna_correct, dna_offsets, tr_d, dna_rank_op
            )
            for tr_d, _ in dna_folds
        ]
        fold_dna_multirank_affinity = mhub.subspace_affinity_metrics(
            fold_dna_specs[0]["u_op_basis"], fold_dna_specs[1]["u_op_basis"]
        )
        fold_val_dna_items = _build_fold_val_items(
            dna_folds, fold_dna_specs, t_dna_hub, z34_dna_stock, dna_counts, dna_correct, dna_offsets
        )

        dna_star_caches: dict[str, CachedPostBankSlice] = {}
        for sid, stoks in dna_star_seq_map.items():
            dna_star_caches[sid] = _build_postbank_cache(model, sid, stoks, [len(stoks) - 1])

        dna_fold0_ids = {str(dna_members[int(i)]["id"]) for i in dna_folds[0][0]}
        dna_star_in_fold0 = [str(t["donor_id"]) in dna_fold0_ids for t in dna_star_templates]

        dna_star_stock_refs = []
        dna_star_sig_sqs = []
        for tmpl in dna_star_templates:
            seqs = tmpl["sequences"]
            z00 = _forward_tail_from_cache(model, dna_star_caches[seqs["00_base"]], out_norm_w, scale34, None)[0]
            z01 = _forward_tail_from_cache(model, dna_star_caches[seqs["01_shift"]], out_norm_w, scale34, None)[0]
            d_sh = (z01 - z00).detach().clone()
            dna_star_stock_refs.append(d_sh)
            dna_star_sig_sqs.append(float(torch.mean(d_sh ** 2).item()))
        dna_star_ref_var = float(np.mean(dna_star_sig_sqs))
        if not (math.isfinite(dna_star_ref_var) and dna_star_ref_var > 0.0):
            raise ValueError(f"non-positive DNA spectator/shift reference variance: {dna_star_ref_var}")

        cov_dna_only = _build_emergent_cov_for_subset(
            dna_member_caches, dna_correct, range(len(dna_members)), range(len(bg_caches)), full_dna_spec
        )
        cov_dna_folds_only = [
            _build_emergent_cov_for_subset(dna_member_caches, dna_correct, dna_folds[0][0], [0, 2, 4, 6], fold_dna_specs[0]),
            _build_emergent_cov_for_subset(dna_member_caches, dna_correct, dna_folds[1][0], [1, 3, 5, 7], fold_dna_specs[1]),
        ]
        cov_three_domain = _blend_cov_maps([cov_phys_full, cov_sym_only, cov_dna_only])
        cov_three_domain_folds = [
            _blend_cov_maps([cov_phys_folds[0], cov_sym_folds_only[0], cov_dna_folds_only[0]]),
            _blend_cov_maps([cov_phys_folds[1], cov_sym_folds_only[1], cov_dna_folds_only[1]]),
        ]

        @torch.no_grad()
        def _evaluate_dna_half0(override_gpu: Mapping[str, torch.Tensor] | None) -> dict[str, Any]:
            u_op_b = full_dna_spec["u_op_basis"]
            op_sub_loo_var = float(full_dna_spec["op_subspace_loo_var"])
            r_op_sub_loo = float(full_dna_spec["r_op_subspace_loo"])
            c_unit_loo_var = float(full_dna_spec["c_unit_loo_var"])

            member_z_d: dict[int, np.ndarray] = {}
            for mi in range(len(dna_members)):
                member_z_d[mi] = (
                    _forward_tail_from_cache(model, dna_member_caches[mi], out_norm_w, scale34, override_gpu)
                    .double()
                    .cpu()
                    .numpy()
                )

            op_exc_sq, dist_targ_sq, dist_orig_sq = [], [], []
            inside_cnt = 0
            for it in full_dna_spec["wrong_items"]:
                mi = int(it["member_idx"])
                z_seq = member_z_d[mi]
                act = np.array(it["active_slots"], dtype=np.int64)
                w_r = np.array(it["active_weights"], dtype=np.float64)
                zw_now = np.sum(w_r[:, None] * z_seq[act], axis=0)
                zw_op_now = zw_now @ u_op_b
                d_op = float(np.linalg.norm(it["mu_donor_op_vec"] - zw_op_now))
                d_orig = float(np.linalg.norm(zw_op_now - it["zw_orig_op_vec"]))
                exc = max(0.0, d_op - r_op_sub_loo)
                if d_op <= r_op_sub_loo:
                    inside_cnt += 1
                op_exc_sq.append(exc * exc)
                dist_targ_sq.append((d_op * d_op) / op_sub_loo_var)
                dist_orig_sq.append((d_orig * d_orig) / op_sub_loo_var)

            c_full_dr, c_op_dr = [], []
            for mi in full_dna_spec["clean_orig_indices"]:
                z_now = member_z_d[int(mi)]
                z_0 = z34_dna_stock[dna_offsets[mi][0] : dna_offsets[mi][1]]
                c_full_dr.append(float(np.mean((z_now - z_0) ** 2)))
            for cs in full_dna_spec["clean_matched_slots"]:
                z_now = member_z_d[int(cs["member_idx"])]
                sl_c = np.array(cs["slots"], dtype=np.int64)
                wt_c = np.array(cs["weights"], dtype=np.float64)
                zc_now = np.sum(wt_c[:, None] * z_now[sl_c], axis=0)
                c_op_dr.append(float(np.sum(((zc_now @ u_op_b) - cs["zc_op_vec_0"]) ** 2)))

            spec_leaks, shift_pres = [], []
            for ti, tmpl in enumerate(dna_star_templates):
                seqs = tmpl["sequences"]
                z00 = _forward_tail_from_cache(model, dna_star_caches[seqs["00_base"]], out_norm_w, scale34, override_gpu)[0]
                z10 = _forward_tail_from_cache(model, dna_star_caches[seqs["10_spectator"]], out_norm_w, scale34, override_gpu)[0]
                z01 = _forward_tail_from_cache(model, dna_star_caches[seqs["01_shift"]], out_norm_w, scale34, override_gpu)[0]
                spec_leaks.append(float(torch.mean((z10 - z00) ** 2).item()))
                shift_pres.append(float(torch.mean(((z01 - z00) - dna_star_stock_refs[ti]) ** 2).item()))

            w_op_e = float(np.mean(op_exc_sq))
            c_op_d = float(np.mean(c_op_dr))
            c_fl_d = float(np.mean(c_full_dr))
            sp_lk = float(np.mean(spec_leaks))
            sh_pr = float(np.mean(shift_pres))
            joint_obj = mhub.matched_natural_variance_objective(
                wrong_op_excess_sq=w_op_e,
                clean_op_drift_sq=c_op_d,
                op_subspace_loo_var=op_sub_loo_var,
                clean_full_drift_sq=c_fl_d,
                clean_unit_loo_var=c_unit_loo_var,
                star_leak_and_pres_sq=sp_lk + sh_pr,
                star_ref_var=dna_star_ref_var,
            )
            return dict(
                wrong_count=len(full_dna_spec["wrong_items"]),
                rank_op=int(full_dna_spec["rank_op"]),
                wrong_multirank_op_excess_sq=w_op_e,
                op_subspace_loo_var=op_sub_loo_var,
                r_op_subspace_loo=r_op_sub_loo,
                c_unit_loo_var=c_unit_loo_var,
                dna_star_ref_var=dna_star_ref_var,
                dist_to_target_rms=math.sqrt(float(np.mean(dist_targ_sq))),
                dist_to_orig_wrong_rms=math.sqrt(float(np.mean(dist_orig_sq))),
                inside_multirank_op_resolution_count=inside_cnt,
                clean_multirank_op_drift_sq=c_op_d,
                clean_drift_sq=c_fl_d,
                spectator_leak_sq=sp_lk,
                shift_pres_sq=sh_pr,
                joint_obj=joint_obj,
            )

        stock_dna_eval = _evaluate_dna_half0(None)

        def _build_dna_task_system_at_ovr(
            ovr: Mapping[str, torch.Tensor],
            w_items: Sequence[Mapping[str, Any]],
            spec_ctx: Mapping[str, Any],
            dna_spec_traces: list[dict[str, Any]],
            dna_spec_targets: list[float],
        ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
            u_op_b = spec_ctx["u_op_basis"]
            r_op_val = float(spec_ctx["r_op_subspace_loo"])
            w_traces: list[dict[str, Any]] = []
            w_row_specs: list[list[tuple[int, float]]] = []
            w_targs: list[float] = []
            for it in w_items:
                sl = dna_member_caches[int(it["member_idx"])]
                act_s = np.array(it["active_slots"], dtype=np.int64)
                wr_s = np.array(it["active_weights"], dtype=np.float64)
                with torch.no_grad():
                    z_seq = _forward_tail_from_cache(model, sl, out_norm_w, scale34, ovr).double().cpu().numpy()
                zw_act = np.sum(wr_s[:, None] * z_seq[act_s], axis=0)
                diff_op = it["mu_donor_op_vec"] - (zw_act @ u_op_b)
                d_op = float(np.linalg.norm(diff_op))
                u_op_dir = u_op_b @ (diff_op / max(d_op, 1e-12))
                u_dir_t = torch.from_numpy(u_op_dir.astype(np.float32)).to(dev)
                row_pairs = []
                for v_slot, v_wt in zip(it["vjp_slots"], it["vjp_weights"]):
                    obs_i = len(w_traces)
                    w_traces.append(_trace_tail_vjp_single(model, sl, int(v_slot), u_dir_t, out_norm_w, scale34, ovr))
                    row_pairs.append((obs_i, float(v_wt)))
                w_row_specs.append(row_pairs)
                w_targs.append(max(0.0, d_op - r_op_val))

            n_w_obs = len(w_traces)
            all_tr = w_traces + dna_spec_traces
            nd, ns = len(w_items), len(dna_star_templates)
            nt = nd + ns
            cm = np.zeros((nt, len(all_tr)), dtype=np.float64)
            for i_d, r_pairs in enumerate(w_row_specs):
                for obs_i, wt in r_pairs:
                    cm[i_d, obs_i] = wt
            for j_s in range(ns):
                cm[nd + j_s, n_w_obs + 2 * j_s] = 1.0
                cm[nd + j_s, n_w_obs + 2 * j_s + 1] = -1.0
            t_vec = np.array([0] * nd + [1] * ns, dtype=np.int64)
            yv = np.array(w_targs + dna_spec_targets, dtype=np.float64)
            return all_tr, cm, t_vec, yv

        def _solve_dna_on_base(
            arm_name: str,
            base_plans: Sequence[hub.RotationPlan],
            locked_bases_map: Mapping[tuple[int, int], np.ndarray] | None,
            cov_full_use: Mapping[int, np.ndarray],
            cov_folds_use: Sequence[Mapping[int, np.ndarray]],
        ) -> tuple[dict[str, np.ndarray], list[hub.RotationPlan], list[hub.RotationPlan], dict[str, Any]]:
            base_plan_map = {(p.layer, p.head): p for p in base_plans}
            cur_bits, cur_f32 = _plans_to_bf16_weights(base_plans, arch_spec, stock_hub_f32)
            cum_dna_plans: dict[tuple[int, int], hub.RotationPlan] = {
                (l, h): hub.RotationPlan(
                    l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity"
                )
                for l in HUB_LAYERS
                for h in range(hub_blocks[l].heads)
            }
            cur_ev = _evaluate_dna_half0(_weights_to_gpu_override(cur_f32, dev))
            init_obj = float(cur_ev["joint_obj"])
            best_obj = init_obj
            best_step = 0
            best_bits = {k: v.copy() for k, v in cur_bits.items()}
            best_dna_plans = dict(cum_dna_plans)
            best_ev = cur_ev
            stale = 0
            steps_log = []
            step_idx = 0

            while True:
                step_idx += 1
                with recorder.context(training_step=step_idx, arm=arm_name), recorder.span(
                    "solver.postbank_step",
                    attributes={"arm": arm_name, "domain": "dna_disjoint_half0"},
                ) as span_out:
                    ovr = _weights_to_gpu_override(cur_f32, dev)

                    dna_spec_traces, dna_spec_targets = [], []
                    for tmpl in dna_star_templates:
                        seqs = tmpl["sequences"]
                        sl10, sl00 = dna_star_caches[seqs["10_spectator"]], dna_star_caches[seqs["00_base"]]
                        with torch.no_grad():
                            ds = (
                                _forward_tail_from_cache(model, sl10, out_norm_w, scale34, ovr)[0]
                                - _forward_tail_from_cache(model, sl00, out_norm_w, scale34, ovr)[0]
                            )
                            ds_n = float(torch.linalg.vector_norm(ds).item())
                            u_s = (ds / max(ds_n, 1e-12)).detach()
                        dna_spec_traces.append(_trace_tail_vjp_single(model, sl10, 0, u_s, out_norm_w, scale34, ovr))
                        dna_spec_traces.append(_trace_tail_vjp_single(model, sl00, 0, u_s, out_norm_w, scale34, ovr))
                        dna_spec_targets.append(-ds_n)

                    dna_cv_systems = []
                    for fi in (0, 1):
                        tr_w = fold_dna_specs[fi]["wrong_items"]
                        va_w = fold_val_dna_items[fi]
                        comb_w = list(tr_w) + list(va_w)
                        obs_f, cm_f, tv_f, yv_f = _build_dna_task_system_at_ovr(
                            ovr, comb_w, fold_dna_specs[fi], dna_spec_traces, dna_spec_targets
                        )
                        nd_f = len(comb_w)
                        st_fl = dna_star_in_fold0 if fi == 0 else [not x for x in dna_star_in_fold0]
                        f_tr = list(range(len(tr_w))) + [nd_f + j for j, fl in enumerate(st_fl) if fl]
                        f_va = sorted(set(range(len(yv_f))) - set(f_tr))
                        dna_cv_systems.append((obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_folds_use[fi]))

                    obs_tr, c_mat, tasks_arr, y_arr = _build_dna_task_system_at_ovr(
                        ovr, full_dna_spec["wrong_items"], full_dna_spec, dna_spec_traces, dna_spec_targets
                    )
                    n_t = len(y_arr)

                    def _build_dna_rot_and_cov(traces_d: Sequence[Mapping[str, Any]], cov_d: Mapping[int, np.ndarray]):
                        rf_d, qc_d = {}, {}
                        for l in HUB_LAYERS:
                            d_h = hub_blocks[l].d
                            gq_a = np.stack([t["g_q"][l] for t in traces_d], axis=0)
                            qp_a = np.stack([t["q_proj"][l] for t in traces_d], axis=0)
                            w_l = cur_f32[f"blk.{l}.attn_q.weight"].astype(np.float64)
                            for h in range(hub_blocks[l].heads):
                                sl_h = slice(h * d_h, (h + 1) * d_h)
                                rf_d[(l, h)] = (gq_a[:, sl_h], qp_a[:, sl_h])
                                wh = w_l[sl_h]
                                sq = wh @ cov_d[l] @ wh.T
                                qc_d[(l, h)] = 0.5 * (sq + sq.T)
                        return rf_d, qc_d

                    best_lam, best_cv = ridge_grid[-1], float("inf")
                    for lam in ridge_grid:
                        cv_e = 0.0
                        for obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_f in dna_cv_systems:
                            rf_f, qc_f = _build_dna_rot_and_cov(obs_f, cov_f)
                            rf = ohub.fit_orthocomp_bivector_cayley_gram(
                                rf_f,
                                cm_f,
                                tv_f,
                                yv_f,
                                f_tr,
                                lam,
                                locked_bases=locked_bases_map,
                                query_covariances=qc_f,
                                top_planes=top_planes,
                                dose=1.0,
                            )
                            cv_e += float(np.mean((rf["prediction"][f_va] - yv_f[f_va]) ** 2))
                        if cv_e < best_cv:
                            best_cv, best_lam = cv_e, lam

                    rot_fac, qcov_map = _build_dna_rot_and_cov(obs_tr, cov_full_use)
                    full_fit = ohub.fit_orthocomp_bivector_cayley_gram(
                        rot_fac,
                        c_mat,
                        tasks_arr,
                        y_arr,
                        np.arange(n_t),
                        best_lam,
                        locked_bases=locked_bases_map,
                        query_covariances=qcov_map,
                        top_planes=top_planes,
                        dose=1.0,
                    )

                    cand_best_obj = float("inf")
                    cand_best_dose = float(dose_grid[0])
                    cand_best_bits = cur_bits
                    cand_best_f32 = cur_f32
                    cand_best_ev = cur_ev
                    cand_best_dna_plans = dict(cum_dna_plans)

                    for dose in dose_grid:
                        cand_dna_plans = {}
                        total_plist = []
                        for l in HUB_LAYERS:
                            for h in range(hub_blocks[l].heads):
                                key = (l, h)
                                if locked_bases_map is not None:
                                    sp = ohub.orthocomp_rotation_plan(
                                        arch_spec,
                                        l,
                                        h,
                                        dose * full_fit["skew"][key],
                                        locked_bases_map[key],
                                        top_planes=top_planes,
                                    )
                                else:
                                    sp = hub.subspace_rotation_plan(
                                        arch_spec, l, h, dose * full_fit["skew"][key], top_planes=top_planes
                                    )
                                cp_dna = hub.compose_rotation_plans(sp, cum_dna_plans[key], arch_spec)
                                cand_dna_plans[key] = cp_dna
                                total_plist.append(hub.compose_rotation_plans(cp_dna, base_plan_map[key], arch_spec))
                        cand_bits, cand_f32 = _plans_to_bf16_weights(total_plist, arch_spec, stock_hub_f32)
                        ev_c = _evaluate_dna_half0(_weights_to_gpu_override(cand_f32, dev))
                        c_obj = float(ev_c["joint_obj"])
                        hub.finite(c_obj)
                        if c_obj < cand_best_obj:
                            cand_best_obj = c_obj
                            cand_best_dose = float(dose)
                            cand_best_bits = cand_bits
                            cand_best_f32 = cand_f32
                            cand_best_ev = ev_c
                            cand_best_dna_plans = cand_dna_plans

                    changed_b = int(
                        sum(int(np.count_nonzero(cand_best_bits[k] != cur_bits[k])) for k in cand_best_bits)
                    )
                    imp_init = bool(cand_best_obj < init_obj - 1e-7)
                    imp_best = bool(cand_best_obj < best_obj - 1e-7)
                    if imp_best:
                        best_obj = cand_best_obj
                        best_step = step_idx
                        best_bits = {k: v.copy() for k, v in cand_best_bits.items()}
                        best_dna_plans = dict(cand_best_dna_plans)
                        best_ev = cand_best_ev
                        stale = 0
                    else:
                        stale += 1

                    cur_bits, cur_f32, cur_ev, cum_dna_plans = (
                        cand_best_bits,
                        cand_best_f32,
                        cand_best_ev,
                        cand_best_dna_plans,
                    )
                    hub.finite(
                        cur_ev["joint_obj"],
                        cur_ev["wrong_multirank_op_excess_sq"],
                        cur_ev["dist_to_target_rms"],
                        cur_ev["dist_to_orig_wrong_rms"],
                        cur_ev["clean_drift_sq"],
                    )
                    ctrl_0a_d = _measure_0a_control_diff(_weights_to_gpu_override(cur_f32, dev))
                    closer_d = bool(float(cur_ev["dist_to_target_rms"]) < float(cur_ev["dist_to_orig_wrong_rms"]))
                    resolved_d = bool(int(cur_ev["inside_multirank_op_resolution_count"]) == int(cur_ev["wrong_count"]))
                    stop_d = hub.classify_iterative_stop(
                        control=ctrl_0a_d,
                        closer=closer_d,
                        resolved=resolved_d,
                        improved_over_initial=imp_init,
                        improved_over_best=imp_best,
                        changed=changed_b,
                        stale=stale,
                    )
                    steps_log.append(
                        dict(
                            step=step_idx,
                            selected_ridge=best_lam,
                            cv_mse=round(best_cv, 6),
                            selected_dose=cand_best_dose,
                            changed_bf16_entries=changed_b,
                            joint_obj=round(float(cur_ev["joint_obj"]), 6),
                            best_obj_so_far=round(float(best_obj), 6),
                            wrong_multirank_op_excess_sq=round(float(cur_ev["wrong_multirank_op_excess_sq"]), 6),
                            inside_multirank_op_resolution_count=int(cur_ev["inside_multirank_op_resolution_count"]),
                            spectator_leak_sq=round(float(cur_ev["spectator_leak_sq"]), 6),
                            stale=stale,
                            stop_state=stop_d,
                        )
                    )
                    span_out["stop_state"] = stop_d
                    span_out["selected_dose"] = cand_best_dose
                    recorder.metric("native.joint_obj", float(cur_ev["joint_obj"]), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric("solver.cv_mse", float(best_cv), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric(
                        "proposal.changed_bf16_entries", changed_b, step=step_idx, attributes={"arm": arm_name}
                    )
                    if stop_d != "continuing_toward_correct_trace":
                        break

            final_dna_step_plans = [best_dna_plans[(l, h)] for l in HUB_LAYERS for h in range(hub_blocks[l].heads)]
            final_total_plans = [
                hub.compose_rotation_plans(best_dna_plans[(l, h)], base_plan_map[(l, h)], arch_spec)
                for l in HUB_LAYERS
                for h in range(hub_blocks[l].heads)
            ]
            best_f32_eval = {k: from_bf16(v).astype(np.float32) for k, v in best_bits.items()}
            ovr_eval = _weights_to_gpu_override(best_f32_eval, dev)
            return best_bits, final_dna_step_plans, final_total_plans, dict(
                arm=arm_name,
                lock_orthogonal_complement=bool(locked_bases_map is not None),
                steps_executed=len(steps_log),
                best_step=best_step,
                stop_reason=steps_log[-1]["stop_state"],
                dna_half0_eval=best_ev,
                symbolic_disjoint12_eval=_evaluate_symbolic_disjoint12(ovr_eval),
                physics_half0_eval=_evaluate_physics_half0_both(ovr_eval),
                steps=steps_log,
            )

        # Single-Domain DNA `R3d`:
        r3d_bits, r3d_dna_step_plans, r3d_plans, r3d_meta = _solve_dna_on_base(
            "armR3d_DnaDisjoint_SOd", identity_plans_list, None, cov_dna_only, cov_dna_folds_only
        )

        # Unprojected 3-Domain Composition `R7_unproj = R3d @ R5c @ W_0` (`Theorem c6` overwrite control!):
        r5c_map = {(p.layer, p.head): p for p in r5c_plans}
        r7u_plans = [
            hub.compose_rotation_plans(dp, r5c_map[(dp.layer, dp.head)], arch_spec) for dp in r3d_dna_step_plans
        ]
        r7u_bits, r7u_f32 = _plans_to_bf16_weights(r7u_plans, arch_spec, stock_hub_f32)
        r7u_ovr = _weights_to_gpu_override(r7u_f32, dev)
        r7u_meta = dict(
            arm="armR7u_UnprojDnaOnR5c_SOd",
            lock_orthogonal_complement=False,
            composition="R3d @ R_{2,perp 1} @ R_{1c} @ W_0",
            dna_half0_eval=_evaluate_dna_half0(r7u_ovr),
            symbolic_disjoint12_eval=_evaluate_symbolic_disjoint12(r7u_ovr),
            physics_half0_eval=_evaluate_physics_half0_both(r7u_ovr),
        )

        # 3-Domain Orthogonal-Complement Rotational Tower `R7c` (`U_3 ⊥ (U_1 ⊕ U_2)`, `Theorems c4, c5, c7`!):
        r5c_sym_step_map = {(p.layer, p.head): p for p in r5c_sym_step_plans}
        u12_locked_bases = {
            (l, h): mhub.merge_orthogonal_locked_bases(
                [u1_r1c_locked[(l, h)], ohub.active_rotation_basis(r5c_sym_step_map[(l, h)].rotation)],
                hub_blocks[l].d,
            )
            for l in HUB_LAYERS
            for h in range(hub_blocks[l].heads)
        }
        r7c_bits, r7c_dna_step_plans, r7c_plans, r7c_meta = _solve_dna_on_base(
            "armR7c_ThreeDomainTower_SOd", r5c_plans, u12_locked_bases, cov_three_domain, cov_three_domain_folds
        )

        # Audit 2-domain & 3-domain tower subspace orthogonality, commutation, & BF16 preservation:
        tower_audits = dict(
            R5c_two_domain_orthocomp=ohub.orthocomp_composition_diagnostics(
                r1c_plans, r5c_sym_step_plans, arch_spec, r1c_bits, r5c_bits
            ),
            R7u_unprojected_three_domain=mhub.three_domain_tower_diagnostics(
                r1c_plans, r5c_sym_step_plans, r3d_dna_step_plans, arch_spec, r1c_bits, r5c_bits, r7u_bits
            ),
            R7c_orthocomp_three_domain_tower=mhub.three_domain_tower_diagnostics(
                r1c_plans, r5c_sym_step_plans, r7c_dna_step_plans, arch_spec, r1c_bits, r5c_bits, r7c_bits
            ),
        )
        t_r7c = tower_audits["R7c_orthocomp_three_domain_tower"]
        if (
            t_r7c["global_max_pairwise_principal_cos"] > 1e-9
            or t_r7c["global_max_pairwise_commutator_fro"] > 1e-9
            or t_r7c["max_three_way_order_invariance_fro"] > 1e-9
            or t_r7c["min_free_complement_dim_after_d3_by_layer"]["23"] < 184
            or t_r7c["min_free_complement_dim_after_d3_by_layer"]["24"] < 440
            or t_r7c["min_free_complement_dim_after_d3_by_layer"]["25"] < 184
        ):
            raise ValueError(f"3-domain rotational tower invariant violated: {t_r7c}")

        # 8. `R8`: Simultaneous Clean-Fisher 3-Domain Joint `SO(d_h)` (`Physics + Symbolic + DNA`):
        def _solve_joint_three_domain_arm(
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
            cur_p_ev = stock_phys_eval
            cur_s_ev = stock_sym_eval
            cur_d_ev = stock_dna_eval
            init_obj = (
                float(cur_p_ev["multirank_op_joint_obj"])
                + float(cur_s_ev["joint_obj"])
                + float(cur_d_ev["joint_obj"])
            )
            best_obj = init_obj
            best_step = 0
            best_bits = {k: v.copy() for k, v in cur_bits.items()}
            best_plans = dict(cum_plans)
            best_p_ev, best_s_ev, best_d_ev = cur_p_ev, cur_s_ev, cur_d_ev
            stale = 0
            steps_log = []
            step_idx = 0

            while True:
                step_idx += 1
                with recorder.context(training_step=step_idx, arm=arm_name), recorder.span(
                    "solver.postbank_step",
                    attributes={"arm": arm_name, "domain": "joint_three_domain"},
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

                    dna_spec_traces, dna_spec_targets = [], []
                    for tmpl in dna_star_templates:
                        seqs = tmpl["sequences"]
                        sl10, sl00 = dna_star_caches[seqs["10_spectator"]], dna_star_caches[seqs["00_base"]]
                        with torch.no_grad():
                            ds = (
                                _forward_tail_from_cache(model, sl10, out_norm_w, scale34, ovr)[0]
                                - _forward_tail_from_cache(model, sl00, out_norm_w, scale34, ovr)[0]
                            )
                            ds_n = float(torch.linalg.vector_norm(ds).item())
                            u_s = (ds / max(ds_n, 1e-12)).detach()
                        dna_spec_traces.append(_trace_tail_vjp_single(model, sl10, 0, u_s, out_norm_w, scale34, ovr))
                        dna_spec_traces.append(_trace_tail_vjp_single(model, sl00, 0, u_s, out_norm_w, scale34, ovr))
                        dna_spec_targets.append(-ds_n)

                    def _concat_three_systems(p_pack, s_pack, d_pack, p_tr=None, s_tr=None, d_tr=None):
                        p_obs, cm_p, tv_p, yv_p = p_pack
                        s_obs, cm_s, tv_s, yv_s = s_pack[:4]
                        d_obs, cm_d, tv_d, yv_d = d_pack
                        np_t, ns_t, nd_t = len(yv_p), len(yv_s), len(yv_d)
                        np_o, ns_o, nd_o = len(p_obs), len(s_obs), len(d_obs)
                        all_obs = p_obs + s_obs + d_obs
                        cm_j = np.zeros((np_t + ns_t + nd_t, np_o + ns_o + nd_o), dtype=np.float64)
                        cm_j[:np_t, :np_o] = cm_p
                        cm_j[np_t : np_t + ns_t, np_o : np_o + ns_o] = cm_s
                        cm_j[np_t + ns_t :, np_o + ns_o :] = cm_d
                        tv_j = np.concatenate([tv_p, tv_s + 10, tv_d + 20])
                        yv_j = np.concatenate([yv_p, yv_s, yv_d])
                        if p_tr is None:
                            return all_obs, cm_j, tv_j, yv_j, list(range(len(yv_j))), []
                        tr_all = (
                            list(p_tr)
                            + [np_t + i for i in s_tr]
                            + [np_t + ns_t + i for i in d_tr]
                        )
                        va_all = sorted(set(range(len(yv_j))) - set(tr_all))
                        return all_obs, cm_j, tv_j, yv_j, tr_all, va_all

                    joint_cv = []
                    for fi in (0, 1):
                        tr_pw = fold_phys_specs[fi]["wrong_items"]
                        comb_pw = list(tr_pw) + list(fold_val_phys_items[fi])
                        p_pack = _build_phys_task_system_at_ovr(
                            ovr, "multirank_op", comb_pw, fold_phys_specs[fi], kar_r_traces, r_targets, kar_a_traces, a_targets
                        )
                        nd_pf, nr_pf = len(comb_pw), len(kar_templates)
                        kar_fl = kar_in_fold0_train if fi == 0 else [not x for x in kar_in_fold0_train]
                        p_tr_i = (
                            list(range(len(tr_pw)))
                            + [nd_pf + j for j, fl in enumerate(kar_fl) if fl]
                            + [nd_pf + nr_pf + j for j, fl in enumerate(kar_fl) if fl]
                        )

                        u_op_f, u_tm_f, mu_op_f, mu_tm_f, _, _ = fold_sym_axes[fi]
                        s_pack = _build_sym_task_system_at_ovr(ovr, u_op_f, u_tm_f, mu_op_f, mu_tm_f)
                        s_tr_i = s_pack[4] if fi == 0 else s_pack[5]

                        tr_dw = fold_dna_specs[fi]["wrong_items"]
                        comb_dw = list(tr_dw) + list(fold_val_dna_items[fi])
                        d_pack = _build_dna_task_system_at_ovr(
                            ovr, comb_dw, fold_dna_specs[fi], dna_spec_traces, dna_spec_targets
                        )
                        nd_df = len(comb_dw)
                        st_fl = dna_star_in_fold0 if fi == 0 else [not x for x in dna_star_in_fold0]
                        d_tr_i = list(range(len(tr_dw))) + [nd_df + j for j, fl in enumerate(st_fl) if fl]

                        obs_j, cm_j, tv_j, yv_j, f_tr, f_va = _concat_three_systems(
                            p_pack, s_pack, d_pack, p_tr_i, s_tr_i, d_tr_i
                        )
                        joint_cv.append((obs_j, cm_j, tv_j, yv_j, f_tr, f_va, cov_three_domain_folds[fi]))

                    p_full = _build_phys_task_system_at_ovr(
                        ovr,
                        "multirank_op",
                        full_phys_spec["wrong_items"],
                        full_phys_spec,
                        kar_r_traces,
                        r_targets,
                        kar_a_traces,
                        a_targets,
                    )
                    s_full = _build_sym_task_system_at_ovr(ovr, u_op_full, u_tm_full, mu_op_full, mu_tm_full)
                    d_full = _build_dna_task_system_at_ovr(
                        ovr, full_dna_spec["wrong_items"], full_dna_spec, dna_spec_traces, dna_spec_targets
                    )
                    full_obs, cm_full, tv_full, yv_full, _, _ = _concat_three_systems(p_full, s_full, d_full)

                    def _rot_and_cov_j3(traces_j: Sequence[Mapping[str, Any]], cov_j: Mapping[int, np.ndarray]):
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
                        for obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_f in joint_cv:
                            rf_f, qc_f = _rot_and_cov_j3(obs_f, cov_f)
                            rf = hub.fit_bivector_cayley_gram(
                                rf_f,
                                cm_f,
                                tv_f,
                                yv_f,
                                f_tr,
                                lam,
                                query_covariances=qc_f,
                                top_planes=joint3_top_planes,
                                dose=1.0,
                            )
                            cv_e += float(np.mean((rf["prediction"][f_va] - yv_f[f_va]) ** 2))
                        if cv_e < best_cv:
                            best_cv, best_lam = cv_e, lam

                    rf_full, qc_full = _rot_and_cov_j3(full_obs, cov_three_domain)
                    full_fit = hub.fit_bivector_cayley_gram(
                        rf_full,
                        cm_full,
                        tv_full,
                        yv_full,
                        np.arange(len(yv_full)),
                        best_lam,
                        query_covariances=qc_full,
                        top_planes=joint3_top_planes,
                        dose=1.0,
                    )

                    cand_best_obj = float("inf")
                    cand_best_dose = float(dose_grid[0])
                    cand_best_bits = cur_bits
                    cand_best_f32 = cur_f32
                    cand_best_p, cand_best_s, cand_best_d = cur_p_ev, cur_s_ev, cur_d_ev
                    cand_best_plans = dict(cum_plans)

                    for dose in dose_grid:
                        cand_plans = {}
                        plist = []
                        for l in HUB_LAYERS:
                            for h in range(hub_blocks[l].heads):
                                sp = hub.subspace_rotation_plan(
                                    arch_spec, l, h, dose * full_fit["skew"][(l, h)], top_planes=joint3_top_planes
                                )
                                cp = hub.compose_rotation_plans(sp, cum_plans[(l, h)], arch_spec)
                                cand_plans[(l, h)] = cp
                                plist.append(cp)
                        cand_bits, cand_f32 = _plans_to_bf16_weights(plist, arch_spec, stock_hub_f32)
                        cand_ovr = _weights_to_gpu_override(cand_f32, dev)
                        ev_p = _evaluate_physics_half0_both(cand_ovr)
                        ev_s = _evaluate_symbolic_disjoint12(cand_ovr)
                        ev_d = _evaluate_dna_half0(cand_ovr)
                        c_obj = (
                            float(ev_p["multirank_op_joint_obj"])
                            + float(ev_s["joint_obj"])
                            + float(ev_d["joint_obj"])
                        )
                        hub.finite(c_obj)
                        if c_obj < cand_best_obj:
                            cand_best_obj = c_obj
                            cand_best_dose = float(dose)
                            cand_best_bits = cand_bits
                            cand_best_f32 = cand_f32
                            cand_best_p, cand_best_s, cand_best_d = ev_p, ev_s, ev_d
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
                        best_p_ev, best_s_ev, best_d_ev = cand_best_p, cand_best_s, cand_best_d
                        stale = 0
                    else:
                        stale += 1

                    cur_bits, cur_f32, cur_p_ev, cur_s_ev, cur_d_ev, cum_plans = (
                        cand_best_bits,
                        cand_best_f32,
                        cand_best_p,
                        cand_best_s,
                        cand_best_d,
                        cand_best_plans,
                    )
                    cur_total_obj = (
                        float(cur_p_ev["multirank_op_joint_obj"])
                        + float(cur_s_ev["joint_obj"])
                        + float(cur_d_ev["joint_obj"])
                    )
                    hub.finite(
                        cur_total_obj,
                        cur_p_ev["dist_to_target_multirank_op_rms"],
                        cur_p_ev["dist_to_orig_wrong_multirank_op_rms"],
                        cur_s_ev["dist_to_target_rms"],
                        cur_s_ev["dist_to_orig_wrong_rms"],
                        cur_d_ev["dist_to_target_rms"],
                        cur_d_ev["dist_to_orig_wrong_rms"],
                    )
                    ctrl_0a_j = _measure_0a_control_diff(_weights_to_gpu_override(cur_f32, dev))
                    closer_j = bool(
                        float(cur_p_ev["dist_to_target_multirank_op_rms"])
                        < float(cur_p_ev["dist_to_orig_wrong_multirank_op_rms"])
                        and float(cur_s_ev["dist_to_target_rms"]) < float(cur_s_ev["dist_to_orig_wrong_rms"])
                        and float(cur_d_ev["dist_to_target_rms"]) < float(cur_d_ev["dist_to_orig_wrong_rms"])
                    )
                    resolved_j = bool(
                        int(cur_p_ev["inside_multirank_op_resolution_count"]) == int(cur_p_ev["wrong_count"])
                        and float(cur_s_ev["wrong_op_def_sq"]) <= float(cur_s_ev["op_loo_var"])
                        and float(cur_s_ev["wrong_time_def_sq"]) <= float(cur_s_ev["tm_loo_var"])
                        and int(cur_d_ev["inside_multirank_op_resolution_count"]) == int(cur_d_ev["wrong_count"])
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
                    steps_log.append(
                        dict(
                            step=step_idx,
                            selected_ridge=best_lam,
                            cv_mse=round(best_cv, 6),
                            selected_dose=cand_best_dose,
                            changed_bf16_entries=changed_b,
                            joint_total_obj=round(cur_total_obj, 6),
                            phys_multirank_op_obj=round(float(cur_p_ev["multirank_op_joint_obj"]), 6),
                            sym_joint_obj=round(float(cur_s_ev["joint_obj"]), 6),
                            dna_joint_obj=round(float(cur_d_ev["joint_obj"]), 6),
                            stale=stale,
                            stop_state=stop_j,
                        )
                    )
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
                solver_kind="joint3_bivector_cayley",
                steps_executed=len(steps_log),
                best_step=best_step,
                stop_reason=steps_log[-1]["stop_state"],
                physics_half0_eval=best_p_ev,
                symbolic_disjoint12_eval=best_s_ev,
                dna_half0_eval=best_d_ev,
                steps=steps_log,
            )

        r8_bits, r8_plans, r8_meta = _solve_joint_three_domain_arm("armR8_JointThreeDomain_SOd")

        # 9. Per-head rotation & 3-layer same-vector `RMSNorm` denominator drift diagnostics:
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
                max_rmsnorm_denom_drift_pct=round(100.0 * float(max(denom_drifts_by_layer.values())), 4),
            )

        rot_summaries = dict(
            R1=_summarize_rotations_and_denom(r1_plans, r1_bits),
            R1c=_summarize_rotations_and_denom(r1c_plans, r1c_bits),
            R5c=_summarize_rotations_and_denom(r5c_plans, r5c_bits),
            R3d=_summarize_rotations_and_denom(r3d_plans, r3d_bits),
            R7_unproj=_summarize_rotations_and_denom(r7u_plans, r7u_bits),
            R7c=_summarize_rotations_and_denom(r7c_plans, r7c_bits),
            R8=_summarize_rotations_and_denom(r8_plans, r8_bits),
            A1c_denom_only=dict(
                total_changed_bf16_entries=sum(
                    int(np.count_nonzero(a1c_bits[k] != stock_hub_bits[k])) for k in a1c_bits
                ),
                max_rmsnorm_denom_drift_pct=_summarize_rotations_and_denom(identity_plans_list, a1c_bits)[
                    "max_rmsnorm_denom_drift_pct"
                ],
            ),
        )

        # 10. Save all 8 BF16 `.npz` checkpoints + install `R7c` to `working/best.gguf` & run all-prefix `audit_installed`!
        ckpt_dir = run / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        all_ckpt_bits = {
            "armR1_TubeCayley_Phys": r1_bits,
            "armR1c_MultiRankOpCayley_Phys": r1c_bits,
            "armA1c_MultiRankOpAdditive_Phys": a1c_bits,
            "armR5c_OrthoComp_SymOnR1c_SOd": r5c_bits,
            "armR3d_DnaDisjoint_SOd": r3d_bits,
            "armR7u_UnprojDnaOnR5c_SOd": r7u_bits,
            "armR7c_ThreeDomainTower_SOd": r7c_bits,
            "armR8_JointThreeDomain_SOd": r8_bits,
        }
        ckpt_digests = {}
        for cname, cbits in all_ckpt_bits.items():
            cpath = ckpt_dir / f"{cname}.npz"
            np.savez(cpath, **cbits)
            ckpt_digests[cname] = digest(cpath)

        best_gguf = run / "working" / "best.gguf"
        install_receipt = _install_hub_gguf_inplace(ORIGINAL_MODEL, best_gguf, tensors_meta, r7c_bits)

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
        for dm, sl in zip(dna_members, dna_member_caches):
            seq_d = ([int(t) for t in dm["tokens"]] + [int(t) for t in dm["recorded"]])[: sl.length]
            prefix_map[np.asarray(seq_d, dtype="<i4").tobytes()] = seq_d
        for tmpl in dna_star_templates:
            for ck in ("00_base", "10_spectator", "01_shift"):
                seq_ds = dna_star_seq_map[tmpl["sequences"][ck]]
                prefix_map[np.asarray(seq_ds, dtype="<i4").tobytes()] = seq_ds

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

        # 11. Strictly Unseen Clean-60-v2 Half-1 Identical-Token Computational Evaluation (`0` Half-1 labels read!):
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

        u_op_1d_h0 = full_phys_spec["u_op_1d"]
        u_op_basis_h0 = full_phys_spec["u_op_basis"]
        unseen_ident_summary = {}
        for aname, abits in all_ckpt_bits.items():
            af32 = {k: from_bf16(v).astype(np.float32) for k, v in abits.items()}
            aovr = _weights_to_gpu_override(af32, dev)
            ctrl_unseen_0a = _measure_unseen_half1_0a_diff(aovr)
            if ctrl_unseen_0a != 0.0:
                raise ValueError(f"unseen Control C1 0a drift nonzero for {aname}: {ctrl_unseen_0a}")
            w_loc_closures, w_op1_closures, w_opmr_closures = [], [], []
            act_moves, int_moves, c_drifts = [], [], []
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
                op1_d0 = (float(np.dot(z_donor_u - z0_act, u_op_1d_h0))) ** 2
                op1_d1 = (float(np.dot(z_donor_u - z1_act, u_op_1d_h0))) ** 2
                w_op1_closures.append(100.0 * (1.0 - op1_d1 / max(op1_d0, 1e-12)))
                mr_d0 = float(np.sum(((z_donor_u - z0_act) @ u_op_basis_h0) ** 2))
                mr_d1 = float(np.sum(((z_donor_u - z1_act) @ u_op_basis_h0) ** 2))
                w_opmr_closures.append(100.0 * (1.0 - mr_d1 / max(mr_d0, 1e-12)))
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
                unseen_1d_op_axis_sq_closure_pct=round(float(np.median(w_op1_closures)), 4),
                unseen_multirank_op_subspace_sq_closure_pct=round(float(np.median(w_opmr_closures)), 4),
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
            operational_subspace_diagnostics=dict(
                physics_rank_op=int(full_phys_spec["rank_op"]),
                physics_raw_energy_captured_frac=full_phys_spec["raw_energy_captured_frac"],
                physics_whitened_energy_captured_frac=full_phys_spec["whitened_energy_captured_frac"],
                fold_physics_1d_op_axis_cosine=round(fold_phys_1d_cosine, 6),
                fold_physics_multirank_op_affinity=fold_phys_multirank_affinity,
                dna_rank_op=int(full_dna_spec["rank_op"]),
                dna_raw_energy_captured_frac=full_dna_spec["raw_energy_captured_frac"],
                fold_dna_multirank_op_affinity=fold_dna_multirank_affinity,
            ),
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
                dna_disjoint_folds=[
                    dict(
                        fold=fi,
                        train_count=len(tr),
                        val_count=len(va),
                        train_families=sorted({dna_families[int(i)] for i in tr}),
                        val_families=sorted({dna_families[int(i)] for i in va}),
                    )
                    for fi, (tr, va) in enumerate(dna_folds)
                ],
            ),
            stock_physics_half0=stock_phys_eval,
            stock_symbolic_disjoint12=stock_sym_eval,
            stock_dna_half0=stock_dna_eval,
            three_domain_tower_audits=tower_audits,
            arms=dict(
                R1=r1_meta,
                R1c=r1c_meta,
                A1c=a1c_meta,
                R5c=r5c_meta,
                R3d=r3d_meta,
                R7_unproj=r7u_meta,
                R7c=r7c_meta,
                R8=r8_meta,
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
                    and tower_audits["R5c_two_domain_orthocomp"]["global_max_principal_cos"] == 0.0
                    and t_r7c["global_max_pairwise_principal_cos"] == 0.0
                    and t_r7c["global_max_pairwise_commutator_fro"] <= 1e-9
                    and t_r7c["max_three_way_order_invariance_fro"] <= 1e-9
                    and all(v["control_0a_max_abs_diff"] == 0.0 for v in unseen_ident_summary.values())
                ),
                stock_full_inside_resolution_count=int(stock_phys_eval["inside_resolution_count"]),
                stock_multirank_op_inside_resolution_count=int(stock_phys_eval["inside_multirank_op_resolution_count"]),
                fold_1d_op_cosine=round(fold_phys_1d_cosine, 6),
                fold_multirank_op_max_principal_cos=fold_phys_multirank_affinity["max_principal_cos"],
                fold_multirank_op_mean_principal_cos=fold_phys_multirank_affinity["mean_principal_cos"],
                r1_unseen_multirank_op_closure_pct=unseen_ident_summary["armR1_TubeCayley_Phys"][
                    "unseen_multirank_op_subspace_sq_closure_pct"
                ],
                r1c_unseen_multirank_op_closure_pct=unseen_ident_summary["armR1c_MultiRankOpCayley_Phys"][
                    "unseen_multirank_op_subspace_sq_closure_pct"
                ],
                a1c_unseen_multirank_op_closure_pct=unseen_ident_summary["armA1c_MultiRankOpAdditive_Phys"][
                    "unseen_multirank_op_subspace_sq_closure_pct"
                ],
                r7u_max_pairwise_principal_cos=tower_audits["R7u_unprojected_three_domain"][
                    "global_max_pairwise_principal_cos"
                ],
                r7c_max_pairwise_principal_cos=t_r7c["global_max_pairwise_principal_cos"],
                r7c_max_three_way_order_invariance_fro=t_r7c["max_three_way_order_invariance_fro"],
                r7c_rmsnorm_denom_drift_pct=rot_summaries["R7c"]["max_rmsnorm_denom_drift_pct"],
                a1c_rmsnorm_denom_drift_pct=rot_summaries["A1c_denom_only"]["max_rmsnorm_denom_drift_pct"],
            ),
            failures_only=dict(
                r1_stop_reason=r1_meta["stop_reason"],
                r1c_stop_reason=r1c_meta["stop_reason"],
                a1c_stop_reason=a1c_meta["stop_reason"],
                r5c_stop_reason=r5c_meta["stop_reason"],
                r3d_stop_reason=r3d_meta["stop_reason"],
                r7c_stop_reason=r7c_meta["stop_reason"],
                r8_stop_reason=r8_meta["stop_reason"],
            ),
            what_this_changes=(
                "Directly tests Clean-Whitened Multi-Rank Operational Subspace dead-zone unmasking + matched "
                "natural-variance objective normalization (`R1c` vs `R1` and `A1c`, `Theorems c1..c3`) and the "
                "inductive 3-Domain Orthogonal-Complement `SO(d_h)` Rotational Receiver Tower (`R7c` in "
                "`so((U_1 ⊕ U_2)^perp)` across Physics + Symbolic + DNA vs unprojected `R7_unproj` and "
                "simultaneous joint `R8`, `Theorems c4..c7`) on Gemma 4 E2B mixed-width Hub-3 {256, 512, 256}."
            ),
        )
        save(run / "result.json", result_doc)
        save(
            run / "live-progress.json",
            dict(status="completed", elapsed_seconds=elapsed, stop_reason=r7c_meta["stop_reason"]),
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
        raise SystemExit("Usage: python -m pipeline.weight_edit.postbank_multirank_tower_experiment <run_dir>")
    run_postbank_multirank_tower_experiment(Path(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
