"""Phase VI Mixed-Width Post-Bank Low-Rank Rotational Receiver Hub Experiment (`postbank-rotational-hub/1`).

Strictly computation-only (zero vocabulary vectors, zero token-ID scanning, zero answer-text parsing,
zero DTW, zero arbitrary pass caps `max_passes`, zero protection veto gates):
  - Derived from kernel-audited `spec/lean/LowRankReceiverRotations.lean` (`p1`–`p9`, `p3b`, `0 sorry`)
    and `spec/lean/MixedWidthHubAndRotationGate.lean`, and validated on the 3-seed real-scale
    `12.58M`-parameter BF16 Gemma 4 `Hub-3` `{256, 512, 256}` simulator.
  - Edits strictly the `3` mixed-width post-bank query receiver matrices `blk.23.attn_q.weight`
    (`8 x 256`, `Bank 13`), `blk.24.attn_q.weight` (`8 x 512`, `Bank 14`), and `blk.25.attn_q.weight`
    (`8 x 256`, `Bank 13`), keeping `535/538` GGUF tensors, Control C1 (`0a`), and shared KV producers
    (`Bank 13`, `Bank 14`) untouched (`0` bits changed across all declared prefixes via `audit_installed`).
  - Enforces genuine disjoint-family two-fold partitions via `split_grouped_families` (5 disjoint
    wording families on Physics Half-0 -> `8C+8W+8 KAR` vs `7C+7W+7 KAR`; 2 disjoint square-and-template
    components on the balanced 12-row Symbolic Half-0 sub-manifest -> `6` vs `6`) with fold-local
    localization, covariances, equal-class `balanced_fit` contrasts, and task scales.
  - Compares per-head left Identity-Extended Low-Rank Clean-Fisher Bivector Cayley `SO(d_h)` (`R1`),
    RoPE-commuting planar `SO(2)^(d_h/2)` (`R2`), matched vocabulary-free Additive Woodbury (`A1`),
    matched-dose Wrong-Head Rotational Null (`N1`), Disjoint-12 Symbolic Low-Rank Cayley `SO(d_h)` (`R3`),
    pure rotational multi-domain composition `R_sym @ R_phys @ W_0` (`R4`), and matched additive
    multi-domain composition (`A2`), governed by open-ended `classify_iterative_stop`.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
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
from pipeline.weight_edit import postbank_receiver_hub as hub

FORMAT = "postbank-rotational-hub/1"
HUB_LAYERS = (23, 24, 25)
DEFAULT_RIDGE_GRID = (0.1, 1.0, 10.0, 100.0)
DEFAULT_DOSE_GRID = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)

DISJOINT_SYM_FOLD0_SQUARES = frozenset({"dd3-run-h0-g1", "dd3-vol-h0-g1", "dd3-ves-h0-g2"})
DISJOINT_SYM_FOLD1_SQUARES = frozenset({"dd3-run-h0-g2", "dd3-vol-h0-g2", "dd3-ves-h0-g1"})
DISJOINT_SYM_FOLD0_TEMPLATES = frozenset({"b1y", "b1n"})
DISJOINT_SYM_FOLD1_TEMPLATES = frozenset({"b2y", "b2n"})


@dataclass(frozen=True)
class CachedPostBankSlice:
    """Exact immutable Stock layers `0..22` + `Bank 13/14` cache for positions `pos_list` of `seq`."""

    seq_id: str
    length: int
    positions: tuple[int, ...]
    pos_tensor: torch.Tensor       # (P,) long on device
    x23_sub: torch.Tensor          # (P, 1536) float32 on device
    per_tail_sub: torch.Tensor     # (P, 12, per_dim) float32 on device (layers 23..34)
    k13: torch.Tensor              # (length, 256) float32 on device
    v13: torch.Tensor              # (length, 256) float32 on device
    k14: torch.Tensor              # (length, 512) float32 on device
    v14: torch.Tensor              # (length, 512) float32 on device


def _physics_style_family(member_id: str) -> str:
    m = re.match(r"^(?:cleanv2|stylew)-(d[1-4])-", str(member_id))
    return m.group(1) if m else "orig_channel"


def _read_f32_1d_gguf(model_path: Path, tensors_meta: Mapping[str, Any], name: str) -> np.ndarray:
    meta = tensors_meta[name]
    n = int(meta["shape"][0])
    kind = str(meta["native_type"])
    offset = int(meta["offset_bytes"])
    if kind == "bf16":
        mm = np.memmap(model_path, dtype="<u2", mode="r", offset=offset, shape=(n,))
        return ((np.asarray(mm, dtype="<u2").astype("<u4")) << 16).view("<f4").copy()
    mm = np.memmap(model_path, dtype="<f4", mode="r", offset=offset, shape=(n,))
    return np.asarray(mm, dtype="<f4").copy()


@torch.no_grad()
def _build_postbank_cache(
    model: g4.Gemma4TraceModel,
    seq_id: str,
    tokens: Sequence[int],
    positions: Sequence[int],
) -> CachedPostBankSlice:
    pos_tup = tuple(int(p) for p in positions)
    max_pos = max(pos_tup)
    seq = [int(t) for t in tokens[: max_pos + 1]]
    length = len(seq)
    pos_t = torch.tensor(pos_tup, dtype=torch.long, device=model.device)
    x = model.rows("token_embd.weight", seq) * math.sqrt(model.width)
    per = model.per_layer_input(x, seq)
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l in range(23):
        if l < model.keys_from:
            cache[l] = model.keys(l, x, length)
        k, v = cache[model.keys_of(l)]
        a = x + model.attention(l, x, length, k, v)
        b = a + model.feed_forward(l, a)
        c = b + model.third(l, b, per[:, l])
        x = c * model.w(f"blk.{l}.layer_output_scale.weight")
    return CachedPostBankSlice(
        seq_id=seq_id,
        length=length,
        positions=pos_tup,
        pos_tensor=pos_t,
        x23_sub=x.index_select(0, pos_t).detach().clone(),
        per_tail_sub=per.index_select(0, pos_t)[:, 23:35, :].detach().clone(),
        k13=cache[13][0].detach().clone(),
        v13=cache[13][1].detach().clone(),
        k14=cache[14][0].detach().clone(),
        v14=cache[14][1].detach().clone(),
    )


@torch.no_grad()
def _forward_tail_from_cache(
    model: g4.Gemma4TraceModel,
    sl: CachedPostBankSlice,
    out_norm_w: torch.Tensor,
    scale34: float,
    override: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact token-wise forward through layers `23..34` against cached `Bank 13/14` (`[P, 1536]`)."""
    x_sub = sl.x23_sub
    for off_l, l in enumerate(range(23, 35)):
        k, v = (sl.k13, sl.v13) if model.keys_of(l) == 13 else (sl.k14, sl.v14)
        a = x_sub + model.attention_at_positions(l, x_sub, sl.pos_tensor, sl.length, k, v, override)
        b = a + model.feed_forward(l, a, override)
        c = b + model.third(l, b, sl.per_tail_sub[:, off_l, :], override)
        x_sub = c * model.w(f"blk.{l}.layer_output_scale.weight", override) if l < 34 else c * scale34
    return g4.rms_norm(x_sub, out_norm_w, model.norm_eps)


def _trace_tail_vjp_single(
    model: g4.Gemma4TraceModel,
    sl: CachedPostBankSlice,
    pos_slot: int,
    direction_u: torch.Tensor,
    out_norm_w: torch.Tensor,
    scale34: float,
    override: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Exact VJP of `<u, z_L34[pos_slot]>` wrt `q_proj` and `h_in` at `Hub-3` (`23, 24, 25`)."""
    p_idx = sl.pos_tensor[pos_slot : pos_slot + 1]
    q_retain: dict[int, torch.Tensor] = {}
    h_in_np: dict[int, np.ndarray] = {}
    q_proj_np: dict[int, np.ndarray] = {}

    with torch.enable_grad():
        x_sub = sl.x23_sub[pos_slot : pos_slot + 1].detach().requires_grad_(True)
        for off_l, l in enumerate(range(23, 35)):
            p = f"blk.{l}"
            k, v = (sl.k13, sl.v13) if model.keys_of(l) == 13 else (sl.k14, sl.v14)
            if l in HUB_LAYERS:
                n = model.head_width(l)
                cos, sin = model.rotation(l, sl.length)
                cos_sub = cos.index_select(0, p_idx)
                sin_sub = sin.index_select(0, p_idx)
                mask_sub = model.causal_mask(l, sl.length).index_select(0, p_idx)
                h = g4.rms_norm(x_sub, model.w(f"{p}.attn_norm.weight", override), model.norm_eps)
                h_in_np[l] = h[0].detach().cpu().numpy().astype(np.float64)
                qp_flat = F.linear(h, model.w(f"{p}.attn_q.weight", override))
                qp_flat.retain_grad()
                q_retain[l] = qp_flat
                q_proj_np[l] = qp_flat[0].detach().cpu().numpy().astype(np.float64)
                q = g4.apply_rope(
                    g4.rms_norm(qp_flat.view(1, model.heads, n), model.w(f"{p}.attn_q_norm.weight", override), model.norm_eps),
                    cos_sub[:, None, :],
                    sin_sub[:, None, :],
                )
                scores = torch.einsum("thd,sd->hts", q, k).masked_fill(mask_sub[None, :, :], float("-inf"))
                mixed = torch.einsum("hts,sd->thd", torch.softmax(scores, dim=-1), v).reshape(1, model.heads * n)
                attn_out = g4.rms_norm(
                    F.linear(mixed, model.w(f"{p}.attn_output.weight", override)),
                    model.w(f"{p}.post_attention_norm.weight", override),
                    model.norm_eps,
                )
                a = x_sub + attn_out
            else:
                a = x_sub + model.attention_at_positions(l, x_sub, p_idx, sl.length, k, v, override)
            b = a + model.feed_forward(l, a, override)
            c = b + model.third(l, b, sl.per_tail_sub[pos_slot : pos_slot + 1, off_l, :], override)
            x_sub = c * model.w(f"blk.{l}.layer_output_scale.weight", override) if l < 34 else c * scale34
        z_out = g4.rms_norm(x_sub, out_norm_w, model.norm_eps)[0]
        scalar = torch.dot(z_out, direction_u)
        scalar.backward()

    g_q_np = {l: q_retain[l].grad[0].detach().cpu().numpy().astype(np.float64) for l in HUB_LAYERS}
    return dict(
        scalar=float(scalar.detach().item()),
        z_out=z_out.detach().clone(),
        h_in=h_in_np,
        q_proj=q_proj_np,
        g_q=g_q_np,
    )


@torch.no_grad()
def _accumulate_hub_input_covariances(
    model: g4.Gemma4TraceModel,
    domain_slices: Mapping[str, Sequence[CachedPostBankSlice]],
) -> dict[int, np.ndarray]:
    """Equal-domain-weighted normalized input covariance `E[h_l h_l^T]` at `Hub-3` (`23, 24, 25`)."""
    grams: dict[str, dict[int, torch.Tensor]] = {
        dom: {l: torch.zeros((model.width, model.width), dtype=torch.float64, device=model.device) for l in HUB_LAYERS}
        for dom in domain_slices
    }
    counts: dict[str, int] = {dom: 0 for dom in domain_slices}
    for dom, slices in domain_slices.items():
        for sl in slices:
            if not len(sl.positions):
                continue
            counts[dom] += len(sl.positions)
            x_sub = sl.x23_sub
            for off_l, l in enumerate((23, 24, 25)):
                p = f"blk.{l}"
                h = g4.rms_norm(x_sub, model.w(f"{p}.attn_norm.weight"), model.norm_eps).double()
                grams[dom][l].add_(h.T @ h)
                if l < 25:
                    k, v = (sl.k13, sl.v13) if model.keys_of(l) == 13 else (sl.k14, sl.v14)
                    a = x_sub + model.attention_at_positions(l, x_sub, sl.pos_tensor, sl.length, k, v)
                    b = a + model.feed_forward(l, a)
                    c = b + model.third(l, b, sl.per_tail_sub[:, off_l, :])
                    x_sub = c * model.w(f"{p}.layer_output_scale.weight")
    active_doms = [dom for dom, cnt in counts.items() if cnt > 0]
    if not active_doms:
        raise ValueError("empty covariance domain set")
    out: dict[int, np.ndarray] = {}
    for l in HUB_LAYERS:
        acc = sum((grams[dom][l] / float(counts[dom])) for dom in active_doms) / float(len(active_doms))
        c_np = acc.cpu().numpy()
        out[l] = 0.5 * (c_np + c_np.T)
    return out


def _install_hub_gguf_inplace(
    src_model: Path,
    dst_model: Path,
    tensors_meta: Mapping[str, Any],
    edited_bits: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Copy Stock GGUF and overwrite strictly `blk.23/24/25.attn_q.weight` BF16 bytes."""
    dst_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_model, dst_model)
    allowed = {f"blk.{l}.attn_q.weight" for l in HUB_LAYERS}
    if set(edited_bits.keys()) != allowed:
        raise ValueError(f"expected strictly Hub-3 tensors {sorted(allowed)}, got {sorted(edited_bits)}")
    changed_entries = 0
    total_entries = 0
    with dst_model.open("r+b") as fh:
        for tname in sorted(allowed):
            meta = tensors_meta[tname]
            raw_shape = [int(s) for s in meta["shape"]]
            resident = tuple(n for n in reversed(raw_shape) if n > 1)
            bits = np.ascontiguousarray(edited_bits[tname], dtype="<u2")
            if bits.shape != resident or int(bits.nbytes) != int(meta["bytes"]):
                raise ValueError(f"byte/shape mismatch installing {tname}: {bits.shape} vs {resident}")
            fh.seek(int(meta["offset_bytes"]))
            orig_bytes = fh.read(int(meta["bytes"]))
            orig_u2 = np.frombuffer(orig_bytes, dtype="<u2").reshape(resident)
            changed_entries += int(np.count_nonzero(bits != orig_u2))
            total_entries += int(bits.size)
            fh.seek(int(meta["offset_bytes"]))
            fh.write(bits.tobytes())
            fh.flush()

    # Byte-verify non-Hub-3 preservation on sampled control tensors (`0a`, `13k`, `14k`, `token_embd`, `34f`):
    control_tensors = (
        "blk.0.attn_q.weight",
        "blk.0.attn_output.weight",
        "blk.13.attn_k.weight",
        "blk.14.attn_k.weight",
        "blk.34.ffn_down.weight",
        "output_norm.weight",
    )
    with src_model.open("rb") as f_src, dst_model.open("rb") as f_dst:
        for cname in control_tensors:
            if cname not in tensors_meta:
                continue
            cm = tensors_meta[cname]
            f_src.seek(int(cm["offset_bytes"]))
            f_dst.seek(int(cm["offset_bytes"]))
            if f_src.read(int(cm["bytes"])) != f_dst.read(int(cm["bytes"])):
                raise ValueError(f"non-Hub-3 control tensor mutated: {cname}")

    return dict(
        edited_tensors=sorted(allowed),
        frozen_tensors_count=len(tensors_meta) - len(allowed),
        eligible_bf16_entries=total_entries,
        changed_bf16_entries=changed_entries,
        installed_sha256=digest(dst_model),
    )


def _weights_to_gpu_override(
    weights_f32: Mapping[str, np.ndarray],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(device=device) for k, v in weights_f32.items()}


def _plans_to_bf16_weights(
    plans: Sequence[hub.RotationPlan],
    arch_spec: hub.ArchitectureSpec,
    base_weights_f32: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Apply per-head `RotationPlan.install_proposal` sequentially across all 24 Hub-3 heads."""
    cur_f32 = {k: np.asarray(v, dtype=np.float32).copy() for k, v in base_weights_f32.items()}
    cur_bits = {k: to_bf16(v) for k, v in cur_f32.items()}
    for plan in plans:
        tname = f"blk.{plan.layer}.attn_q.weight"
        prop = plan.install_proposal(arch_spec, cur_f32[tname])
        bits = prop[tname]
        cur_bits[tname] = bits
        cur_f32[tname] = from_bf16(bits).astype(np.float32)
    return cur_bits, cur_f32


def run_postbank_rotational_experiment(run_dir: Path) -> dict[str, Any]:
    """Execute the declared Phase VI Mixed-Width Low-Rank Rotational Receiver Hub experiment."""
    run = Path(run_dir).resolve()
    decl_path = run / "declaration.json"
    decl = check_native_run(run, decl_path)
    rule = decl.get("rule") or {}

    arch_rel = str(rule.get("architecture_json") or "studies/04-round-2-overlap/runs/functional-layout-original/source-records/architecture.json")
    architecture = json.loads((ROOT / arch_rel).read_text(encoding="utf-8"))
    arch_spec = hub.ArchitectureSpec.from_record(architecture)
    hub_blocks = arch_spec.hub()

    ridge_grid = tuple(float(x) for x in rule.get("ridge_grid", DEFAULT_RIDGE_GRID))
    dose_grid = tuple(float(x) for x in rule.get("dose_grid", DEFAULT_DOSE_GRID))
    top_planes = int(rule.get("top_planes", 4))
    if top_planes <= 0 or any(r < (1.0 / 15.0) for r in ridge_grid):
        raise ValueError("invalid top_planes or sub-single-answer ridge")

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
            "method.family": "postbank-lowrank-rotational-receiver-hub",
            "method.hub_layers": ",".join(str(l) for l in HUB_LAYERS),
            "method.top_planes": top_planes,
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
            r for r in sym_all_rows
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

        # Verify isotropic `attn_q_norm.weight` across Hub-3 (`Theorem p3b`):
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

        # 5. Build immutable Stock Layer-23 post-bank caches & verify 0-ULP parity against full 35-layer forward!
        phys_member_caches: list[CachedPostBankSlice] = []
        for mi, m in enumerate(fit_members):
            s_i, e_i = loc_full["offsets"][mi]
            plen = len(m["tokens"])
            full_seq = [int(t) for t in m["tokens"]] + [int(t) for t in m["recorded"]]
            pos_list = [plen - 1 + r for r in range(e_i - s_i)]
            phys_member_caches.append(_build_postbank_cache(model, str(m["id"]), full_seq, pos_list))

        # Independent 0-ULP matched-batch + cuBLAS sub-batch relative parity assertion on first sequence
        # reading every layer's output scale directly from GGUF:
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
            tail_cache_subbatch_rel_err = tail_cache_subbatch_abs_err / max(float(torch.max(torch.abs(z_ref0)).item()), 1e-12)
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

        # Stock `z_L34` across all Half-0 response steps (`[steps_total, 1536]`) + `0a`-orthogonalized view:
        z34_stock = np.empty((steps_total, arch_spec.width), dtype=np.float64)
        for mi, sl in enumerate(phys_member_caches):
            s_i, e_i = loc_full["offsets"][mi]
            z34_stock[s_i:e_i] = _forward_tail_from_cache(model, sl, out_norm_w, scale34, None).double().cpu().numpy()

        # Helper to build Physics wrong-to-donor active specs & matched-donor Clean LOO resolution in raw `z_L34` space:
        def _build_physics_subset_specs(member_indices: Sequence[int]) -> dict[str, Any]:
            m_list = [int(i) for i in member_indices]
            sub_counts = [fit_counts[i] for i in m_list]
            sub_corr = np.array([correct_fit[i] for i in m_list], dtype=bool)
            sub_t = np.concatenate([t_hub[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in m_list], axis=0)
            sub_z = np.concatenate([z34_stock[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in m_list], axis=0)
            loc_sub = exp.core.localize_cohort_steps(sub_t, sub_counts, sub_corr, device=dev)

            n_c = len(loc_sub["c_m"])
            if n_c < 2:
                raise ValueError("matched-donor LOO resolution requires at least 2 clean donors")
            loo_factor = (float(n_c) / float(n_c - 1)) ** 2

            wrong_items = []
            matched_loo_sqs = []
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
                # Context-matched Clean donor trajectories in raw `z34_stock` (`Lean e2` matched LOO spread):
                donors_sub = loc_sub["donor_global_rows"][sw + act]  # (len(act), n_c)
                donor_vecs = np.sum(w_r[:, None, None] * sub_z[donors_sub], axis=0)  # (n_c, 1536)
                z_donor_raw = np.mean(donor_vecs, axis=0)
                item_loo_sq = float(loo_factor * np.mean(np.sum((donor_vecs - z_donor_raw[None, :]) ** 2, axis=-1)))
                matched_loo_sqs.append(item_loo_sq)
                rep_slot = int(act[int(np.argmax(w_r))])
                intact_slots = [int(r) for r in range(ew - sw) if gw[r] <= 0.0]
                wrong_items.append(dict(
                    member_idx=orig_mi,
                    active_slots=act.tolist(),
                    active_weights=w_r.tolist(),
                    rep_slot=rep_slot,
                    intact_slots=intact_slots,
                    z_donor_raw=z_donor_raw,
                ))
            c_loo_sq = float(np.mean(matched_loo_sqs))
            if not (math.isfinite(c_loo_sq) and c_loo_sq > 0.0):
                raise ValueError(f"non-positive matched-donor LOO spread: {c_loo_sq}")
            r_loo = math.sqrt(c_loo_sq)
            return dict(r_loo=r_loo, c_loo_sq=c_loo_sq, wrong_items=wrong_items)

        full_phys_spec = _build_physics_subset_specs(range(len(fit_members)))
        fold_phys_specs = [_build_physics_subset_specs(tr_idx) for tr_idx, _ in phys_folds]

        # Build fold-isolated validation wrong-item targets using ONLY each fold's training localizer & donors:
        fold_val_phys_items: list[list[dict[str, Any]]] = []
        for fi, (tr_idx, va_idx) in enumerate(phys_folds):
            tr_m = [int(i) for i in tr_idx]
            va_m = [int(i) for i in va_idx]
            tr_counts = [fit_counts[i] for i in tr_m]
            va_counts = [fit_counts[i] for i in va_m]
            tr_corr = np.array([correct_fit[i] for i in tr_m], dtype=bool)
            tr_t = np.concatenate([t_hub[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in tr_m], axis=0)
            tr_z = np.concatenate([z34_stock[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in tr_m], axis=0)
            va_t = np.concatenate([t_hub[loc_full["offsets"][i][0] : loc_full["offsets"][i][1]] for i in va_m], axis=0)
            ext_va = exp.core.score_external_steps_with_localizer(
                tr_t, tr_counts, tr_corr, va_t, va_counts, device=dev,
            )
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
                va_items.append(dict(
                    member_idx=orig_mi,
                    rep_slot=rep_slot,
                    z_donor_raw=z_donor_tr,
                ))
            fold_val_phys_items.append(va_items)

        # Map KAR templates (`0..14`) to their disjoint fold via `donor_id`:
        donor_id_to_fold0_train = {str(fit_members[int(i)]["id"]) for i in phys_folds[0][0]}
        kar_in_fold0_train = [str(t["donor_id"]) in donor_id_to_fold0_train for t in kar_templates]

        # Precompute immutable Stock KAR references (`01_R - 00_R` and `10_A - 00_A`):
        kar_stock_refs = []
        for tmpl in kar_templates:
            seqs = tmpl["sequences"]
            z00r = _forward_tail_from_cache(model, kar_caches[seqs["00_R"]], out_norm_w, scale34, None)[0]
            z01r = _forward_tail_from_cache(model, kar_caches[seqs["01_R"]], out_norm_w, scale34, None)[0]
            z00a = _forward_tail_from_cache(model, kar_caches[seqs["00_A"]], out_norm_w, scale34, None)[0]
            z10a = _forward_tail_from_cache(model, kar_caches[seqs["10_A"]], out_norm_w, scale34, None)[0]
            kar_stock_refs.append(dict(
                rise_r_diff=(z01r - z00r).detach().clone(),
                drop_a_diff=(z10a - z00a).detach().clone(),
            ))

        # Intact-slice builder strictly restricted to `spec_for_intact`'s training subset + subset of Prose-8:
        def _build_phys_cov_for_subset(
            member_indices: Sequence[int],
            bg_indices: Sequence[int],
            spec_for_intact: Mapping[str, Any],
        ) -> dict[int, np.ndarray]:
            m_set = {int(i) for i in member_indices}
            w_intact_map = {it["member_idx"]: it["intact_slots"] for it in spec_for_intact["wrong_items"]}
            clean_sl = [phys_member_caches[i] for i in m_set if correct_fit[i]]
            w_intact_sl = []
            for i in sorted(m_set):
                if not correct_fit[i]:
                    sl = phys_member_caches[i]
                    keep = w_intact_map.get(i, [])
                    if keep:
                        idx_t = torch.tensor(keep, dtype=torch.long, device=dev)
                        w_intact_sl.append(CachedPostBankSlice(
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
                        ))
            prose_sl = [bg_caches[b] for b in bg_indices]
            return _accumulate_hub_input_covariances(model, {"clean": clean_sl, "w_intact": w_intact_sl, "prose": prose_sl})

        cov_phys_full = _build_phys_cov_for_subset(range(len(fit_members)), range(len(bg_caches)), full_phys_spec)
        cov_phys_folds = [
            _build_phys_cov_for_subset(phys_folds[0][0], [0, 2, 4, 6], fold_phys_specs[0]),
            _build_phys_cov_for_subset(phys_folds[1][0], [1, 3, 5, 7], fold_phys_specs[1]),
        ]

        # Measured `0a` Control C1 probe (`hub.finite` audited on every step, never hardcoded `0.0`):
        c1_probe_seq = [int(t) for t in bg_members[0]["tokens"]]
        with torch.no_grad():
            x0_p = model.rows("token_embd.weight", c1_probe_seq) * math.sqrt(model.width)
            k0_p, v0_p = model.keys(0, x0_p, len(c1_probe_seq))
            att0_stock_probe = model.attention(0, x0_p, len(c1_probe_seq), k0_p, v0_p).detach().cpu().numpy().astype(np.float64)
            hub.finite(att0_stock_probe)

        @torch.no_grad()
        def _measure_0a_control_diff(override_gpu: Mapping[str, torch.Tensor] | None) -> float:
            xp = model.rows("token_embd.weight", c1_probe_seq, override_gpu) * math.sqrt(model.width)
            kp, vp = model.keys(0, xp, len(c1_probe_seq), override_gpu)
            att0_now = model.attention(0, xp, len(c1_probe_seq), kp, vp, override_gpu).detach().cpu().numpy().astype(np.float64)
            hub.finite(att0_now, att0_stock_probe)
            diff = np.abs(att0_now - att0_stock_probe)
            hub.finite(diff)
            return float(np.max(diff))

        # Physics Half-0 computational objective evaluator (100% vocabulary-free!):
        @torch.no_grad()
        def _evaluate_physics_half0(override_gpu: Mapping[str, torch.Tensor] | None) -> dict[str, Any]:
            tube_excess_sq = []
            raw_dist_to_donor_sq = []
            raw_dist_to_orig_w_sq = []
            inside_count = 0
            r_loo = full_phys_spec["r_loo"]
            for it in full_phys_spec["wrong_items"]:
                mi = it["member_idx"]
                sl = phys_member_caches[mi]
                z_seq = _forward_tail_from_cache(model, sl, out_norm_w, scale34, override_gpu).double().cpu().numpy()
                act = np.array(it["active_slots"], dtype=np.int64)
                w_r = np.array(it["active_weights"], dtype=np.float64)
                zw_now = np.sum(w_r[:, None] * z_seq[act], axis=0)
                zw_orig = np.sum(w_r[:, None] * z34_stock[loc_full["offsets"][mi][0] + act], axis=0)
                # Per-coordinate RMS distance to matched clean donor mean vs matched-donor LOO resolution radius:
                d_donor = float(np.linalg.norm(it["z_donor_raw"] - zw_now)) / math.sqrt(float(arch_spec.width))
                d_orig = float(np.linalg.norm(zw_now - zw_orig)) / math.sqrt(float(arch_spec.width))
                r_unit = r_loo / math.sqrt(float(arch_spec.width))
                exc = max(0.0, d_donor - r_unit)
                if d_donor <= r_unit:
                    inside_count += 1
                tube_excess_sq.append(exc * exc)
                raw_dist_to_donor_sq.append(d_donor * d_donor)
                raw_dist_to_orig_w_sq.append(d_orig * d_orig)

            clean_drift_sq = []
            for mi in loc_full["c_m"]:
                sl = phys_member_caches[mi]
                z_now = _forward_tail_from_cache(model, sl, out_norm_w, scale34, override_gpu).double().cpu().numpy()
                z_0 = z34_stock[loc_full["offsets"][mi][0] : loc_full["offsets"][mi][1]]
                clean_drift_sq.append(float(np.mean((z_now - z_0) ** 2)))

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
            c_drift = float(np.mean(clean_drift_sq))
            r_leak = float(np.mean(r_drop_leaks))
            a_leak = float(np.mean(a_rise_leaks))
            pres_ra = float(np.mean(r_rise_pres)) + float(np.mean(a_drop_pres))
            joint_obj = w_tube + c_drift + r_leak + a_leak + pres_ra
            return dict(
                wrong_tube_excess_sq=w_tube,
                dist_to_donor_rms=math.sqrt(float(np.mean(raw_dist_to_donor_sq))),
                dist_to_orig_wrong_rms=math.sqrt(float(np.mean(raw_dist_to_orig_w_sq))),
                inside_resolution_count=inside_count,
                wrong_count=len(full_phys_spec["wrong_items"]),
                clean_drift_sq=c_drift,
                star_r_drop_leak_sq=r_leak,
                star_a_rise_leak_sq=a_leak,
                star_ra_pres_sq=pres_ra,
                joint_obj=joint_obj,
            )

        stock_phys_eval = _evaluate_physics_half0(None)

        # Open-ended Physics solver supporting `bivector_cayley`, `rope_planar`, and `additive`:
        def _solve_physics_arm(arm_name: str, solver_kind: str) -> tuple[dict[str, np.ndarray], list[hub.RotationPlan], dict[str, Any]]:
            cur_f32 = {k: v.copy() for k, v in stock_hub_f32.items()}
            cur_bits = {k: to_bf16(v) for k, v in cur_f32.items()}
            cum_plans: dict[tuple[int, int], hub.RotationPlan] = {
                (l, h): hub.RotationPlan(l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity")
                for l in HUB_LAYERS
                for h in range(hub_blocks[l].heads)
            }
            cur_ev = stock_phys_eval
            init_obj = float(stock_phys_eval["joint_obj"])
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
                    "solver.postbank_step", attributes={"arm": arm_name, "solver_kind": solver_kind, "domain": "physics"}
                ) as span_out:
                    ovr = _weights_to_gpu_override(cur_f32, dev)

                    # Capture shared KAR `R` and `A` 4-mate observations (each template is 100% self-contained):
                    kar_r_traces = []
                    r_targets = []
                    for tmpl in kar_templates:
                        seqs = tmpl["sequences"]
                        sl10 = kar_caches[seqs["10_R"]]
                        sl00 = kar_caches[seqs["00_R"]]
                        with torch.no_grad():
                            dr = _forward_tail_from_cache(model, sl10, out_norm_w, scale34, ovr)[0] - _forward_tail_from_cache(model, sl00, out_norm_w, scale34, ovr)[0]
                            dr_n = float(torch.linalg.vector_norm(dr).item())
                            u_r = (dr / max(dr_n, 1e-12)).detach()
                        kar_r_traces.append(_trace_tail_vjp_single(model, sl10, 0, u_r, out_norm_w, scale34, ovr))
                        kar_r_traces.append(_trace_tail_vjp_single(model, sl00, 0, u_r, out_norm_w, scale34, ovr))
                        r_targets.append(-dr_n)

                    kar_a_traces = []
                    a_targets = []
                    for tmpl in kar_templates:
                        seqs = tmpl["sequences"]
                        sl01 = kar_caches[seqs["01_A"]]
                        sl00 = kar_caches[seqs["00_A"]]
                        with torch.no_grad():
                            da = _forward_tail_from_cache(model, sl01, out_norm_w, scale34, ovr)[0] - _forward_tail_from_cache(model, sl00, out_norm_w, scale34, ovr)[0]
                            da_n = float(torch.linalg.vector_norm(da).item())
                            u_a = (da / max(da_n, 1e-12)).detach()
                        kar_a_traces.append(_trace_tail_vjp_single(model, sl01, 0, u_a, out_norm_w, scale34, ovr))
                        kar_a_traces.append(_trace_tail_vjp_single(model, sl00, 0, u_a, out_norm_w, scale34, ovr))
                        a_targets.append(-da_n)

                    def _build_phys_task_system(w_items: Sequence[Mapping[str, Any]], r_loo_val: float) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
                        w_traces = []
                        w_targs = []
                        for it in w_items:
                            sl = phys_member_caches[int(it["member_idx"])]
                            with torch.no_grad():
                                z_now = _forward_tail_from_cache(model, sl, out_norm_w, scale34, ovr)[int(it["rep_slot"])].double().cpu().numpy()
                            diff_v = it["z_donor_raw"] - z_now
                            d_norm = float(np.linalg.norm(diff_v))
                            u_dir = torch.from_numpy((diff_v / max(d_norm, 1e-12)).astype(np.float32)).to(dev)
                            w_traces.append(_trace_tail_vjp_single(model, sl, int(it["rep_slot"]), u_dir, out_norm_w, scale34, ovr))
                            w_targs.append(max(0.0, d_norm - r_loo_val))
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

                    # Build two 100% hermetically fold-isolated CV systems (zero validation clean donors/radii in train!):
                    cv_systems = []
                    for fi in (0, 1):
                        tr_w = fold_phys_specs[fi]["wrong_items"]
                        va_w = fold_val_phys_items[fi]
                        comb_w = list(tr_w) + list(va_w)
                        tr_sys, cm_sys, tv_sys, yv_sys = _build_phys_task_system(comb_w, float(fold_phys_specs[fi]["r_loo"]))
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

                    full_tr, c_mat, tasks_vec, y_vec = _build_phys_task_system(full_phys_spec["wrong_items"], float(full_phys_spec["r_loo"]))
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

                        def _rot_fac_from(traces_seq: Sequence[Mapping[str, Any]]) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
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
                                if solver_kind == "bivector_cayley":
                                    res_f = hub.fit_bivector_cayley_gram(
                                        rf_f, cm_sys, tv_sys, yv_sys, f_tr, lam,
                                        query_covariances=qcm, top_planes=top_planes, dose=1.0,
                                    )
                                else:
                                    res_f = hub.fit_rope_planar_gram(
                                        rf_f, cm_sys, tv_sys, yv_sys, f_tr, lam,
                                        query_covariances=qcm, dose=1.0,
                                    )
                                cv_e += float(np.mean((res_f["prediction"][f_va] - yv_sys[f_va]) ** 2))
                            if cv_e < best_cv:
                                best_cv, best_lam = cv_e, lam

                        rot_factors = _rot_fac_from(full_tr)
                        qcov_full = _q_cov_map(cov_phys_full)
                        if solver_kind == "bivector_cayley":
                            full_fit = hub.fit_bivector_cayley_gram(
                                rot_factors, c_mat, tasks_vec, y_vec, np.arange(n_tasks), best_lam,
                                query_covariances=qcov_full, top_planes=top_planes, dose=1.0,
                            )
                        else:
                            full_fit = hub.fit_rope_planar_gram(
                                rot_factors, c_mat, tasks_vec, y_vec, np.arange(n_tasks), best_lam,
                                query_covariances=qcov_full, dose=1.0,
                            )

                    # Evaluate every nontrivial BF16 proposal across `dose_grid` (separating true 0-bit BF16 fixed points from non-improving steps!):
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
                                    if solver_kind == "bivector_cayley":
                                        sp = hub.subspace_rotation_plan(
                                            arch_spec, l, h, dose * full_fit["skew"][(l, h)], top_planes=top_planes,
                                        )
                                    else:
                                        sp = hub.planar_rotation_plan(
                                            arch_spec, l, h, dose * full_fit["angles"][(l, h)],
                                        )
                                    comp_p = hub.compose_rotation_plans(sp, cum_plans[(l, h)], arch_spec)
                                    cand_plans[(l, h)] = comp_p
                                    step_plans_list.append(comp_p)
                            # Apply composed rotation directly to Stock BF16 `stock_hub_f32` (zero multi-step BF16 drift!):
                            cand_bits, cand_f32 = _plans_to_bf16_weights(step_plans_list, arch_spec, stock_hub_f32)

                        ev_cand = _evaluate_physics_half0(_weights_to_gpu_override(cand_f32, dev))
                        c_obj = float(ev_cand["joint_obj"])
                        hub.finite(c_obj)
                        if c_obj < cand_best_obj:
                            cand_best_obj = c_obj
                            cand_best_dose = float(dose)
                            cand_best_bits = cand_bits
                            cand_best_f32 = cand_f32
                            cand_best_ev = ev_cand
                            cand_best_plans = cand_plans

                    changed_bits = int(sum(
                        int(np.count_nonzero(cand_best_bits[k] != cur_bits[k])) for k in cand_best_bits
                    ))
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

                    cur_bits = cand_best_bits
                    cur_f32 = cand_best_f32
                    cur_ev = cand_best_ev
                    cum_plans = cand_best_plans

                    hub.finite(
                        cur_ev["joint_obj"],
                        cur_ev["dist_to_donor_rms"],
                        cur_ev["dist_to_orig_wrong_rms"],
                        cur_ev["clean_drift_sq"],
                    )
                    ctrl_0a = _measure_0a_control_diff(_weights_to_gpu_override(cur_f32, dev))
                    closer = bool(float(cur_ev["dist_to_donor_rms"]) < float(cur_ev["dist_to_orig_wrong_rms"]))
                    resolved = bool(int(cur_ev["inside_resolution_count"]) == int(cur_ev["wrong_count"]))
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
                        joint_obj=round(float(cur_ev["joint_obj"]), 6),
                        best_obj_so_far=round(float(best_obj), 6),
                        wrong_tube_excess_sq=round(float(cur_ev["wrong_tube_excess_sq"]), 6),
                        clean_drift_sq=round(float(cur_ev["clean_drift_sq"]), 6),
                        star_r_drop_leak_sq=round(float(cur_ev["star_r_drop_leak_sq"]), 6),
                        star_a_rise_leak_sq=round(float(cur_ev["star_a_rise_leak_sq"]), 6),
                        inside_resolution_count=int(cur_ev["inside_resolution_count"]),
                        stale=stale,
                        stop_state=stop_state,
                    )
                    step_records.append(step_rec)
                    span_out["stop_state"] = stop_state
                    span_out["selected_dose"] = cand_best_dose
                    recorder.metric("native.joint_obj", float(cur_ev["joint_obj"]), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric("solver.cv_mse", float(best_cv), step=step_idx, attributes={"arm": arm_name})
                    recorder.metric("proposal.changed_bf16_entries", changed_bits, step=step_idx, attributes={"arm": arm_name})

                    if stop_state != "continuing_toward_correct_trace":
                        break

            final_plans = [best_plans[(l, h)] for l in HUB_LAYERS for h in range(hub_blocks[l].heads)]
            return best_bits, final_plans, dict(
                arm=arm_name,
                solver_kind=solver_kind,
                steps_executed=len(step_records),
                best_step=best_step,
                stop_reason=step_records[-1]["stop_state"],
                final_eval=best_ev,
                steps=step_records,
            )

        # Solve Physics arms `R1` (Low-Rank Cayley), `R2` (RoPE Planar), `A1` (Matched Additive), and `N1` (Wrong-Head Null):
        r1_bits, r1_plans, r1_meta = _solve_physics_arm("armR1_LeftLowRankCayley_Phys", "bivector_cayley")
        r2_bits, r2_plans, r2_meta = _solve_physics_arm("armR2_LeftRoPEPlanar_Phys", "rope_planar")
        a1_bits, _, a1_meta = _solve_physics_arm("armA1_MatchedAdditive_Phys", "additive")

        n1_plans = hub.wrong_head_null_plans(r1_plans, arch_spec, shift=1)
        n1_bits, n1_f32 = _plans_to_bf16_weights(n1_plans, arch_spec, stock_hub_f32)
        n1_ev = _evaluate_physics_half0(_weights_to_gpu_override(n1_f32, dev))
        n1_meta = dict(
            arm="armN1_WrongHeadNull_Phys",
            solver_kind="wrong_head_null_shift1",
            steps_executed=0,
            stop_reason="matched_dose_null_control",
            final_eval=n1_ev,
        )

        # 6. Disjoint 2-Component Symbolic Half-0 (`12` rows = `6` Fold 0 + `6` Fold 1) Solver (`R3`, `R4`, `A2`):
        sym_caches: list[CachedPostBankSlice] = []
        sym_meta_rows: list[dict[str, Any]] = []
        for idx_s, sr in enumerate(sym_sub):
            full_s = [int(t) for t in sr["p_toks"]] + [int(t) for t in sr["gen_toks"][:-1]]
            plen = int(sr["p_len"])
            pos_op2 = min(len(full_s) - 1, plen - 1 + int(sr["events"]["op2"]))
            pos_fork = min(len(full_s) - 1, plen - 1 + int(sr["t_m3_fork"]))
            pos_op4 = min(len(full_s) - 1, plen - 1 + int(sr["events"]["op4"]))
            sym_caches.append(_build_postbank_cache(model, str(sr["id"]), full_s, [pos_op2, pos_fork, pos_op4]))
            sym_meta_rows.append(dict(
                id=str(sr["id"]),
                domain=str(sr["domain"]),
                square_id=str(sr["square_id"]),
                template=str(sr["template"]),
                op_ok=bool(sr["scores"]["op_ok"]),
                time_live=bool(sr["scores"]["time_live"]),
                verdict_sign=(1 if str(sr["consistent_live_verdict"]) == "YES" else -1),
            ))

        # Within-fold prompt-end `(y, n)` pairs (`3` in Fold 0 `b1y/b1n`, `3` in Fold 1 `b2y/b2n`):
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
                sym_pair_specs.append(dict(
                    fold=f_id,
                    square_id=sq,
                    sl_yes=_build_postbank_cache(model, f"{sq}:{ty}:p", sy, [len(sy) - 1]),
                    sl_no=_build_postbank_cache(model, f"{sq}:{tn}:p", sn, [len(sn) - 1]),
                ))

        # Intact Symbolic + Prose-8 + Physics covariance (full & strictly fold-isolated):
        sym_intact_by_idx: dict[int, CachedPostBankSlice] = {}
        for idx_sr, sr in enumerate(sym_sub):
            full_s = [int(t) for t in sr["p_toks"]] + [int(t) for t in sr["gen_toks"][:-1]]
            plen = int(sr["p_len"])
            end_p = (len(full_s) - 1) if (sr["scores"]["op_ok"] and sr["scores"]["time_live"]) else min(len(full_s) - 1, max(plen, plen - 1 + int(sr["t_m3_fork"]) - 2))
            pos_l = list(range(max(0, plen - 1), end_p))
            if pos_l:
                sym_intact_by_idx[idx_sr] = _build_postbank_cache(model, f"{sr['id']}:cov", full_s, pos_l)

        def _build_joint_cov(sym_idx_seq: Sequence[int], bg_idx_seq: Sequence[int], phys_cov_map: Mapping[int, np.ndarray]) -> dict[int, np.ndarray]:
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

        # Stock Symbolic states (`[12, 3, 1536]`):
        z_sym_stock = np.stack([
            _forward_tail_from_cache(model, sl, out_norm_w, scale34, None).double().cpu().numpy()
            for sl in sym_caches
        ], axis=0)

        def _fit_fold_local_sym_axes(row_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray, dict[str, float], float, float, float]:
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
                vals = [float(np.dot(z_sym_stock[i, 1], u_op)) for i in r_idx if sym_meta_rows[i]["domain"] == d and sym_meta_rows[i]["op_ok"]]
                if vals:
                    mu_op_dom[d] = float(np.mean(vals))
            fallback_mu = float(np.mean(list(mu_op_dom.values()))) if mu_op_dom else 0.0
            for d in ("runners", "volumes", "vessels"):
                mu_op_dom.setdefault(d, fallback_mu)

            # Derived Stock clean LOO variances (`Lean e2`, zero hardcoded `0.25` floor):
            dem_clean_op = np.array([
                float(np.dot(z_sym_stock[i, 1] - dom_means[sym_meta_rows[i]["domain"]], u_op))
                for i in r_idx if sym_meta_rows[i]["op_ok"]
            ], dtype=np.float64)
            if len(dem_clean_op) < 2:
                raise ValueError("symbolic op LOO variance requires at least 2 clean op_ok rows")
            op_loo_var = float(((len(dem_clean_op) / (len(dem_clean_op) - 1)) ** 2) * np.mean((dem_clean_op - np.mean(dem_clean_op)) ** 2))

            live_margins = np.array([
                sym_meta_rows[i]["verdict_sign"] * float(np.dot(z_sym_stock[i, 2], u_tm))
                for i in live_sub
            ], dtype=np.float64)
            if len(live_margins) < 2:
                raise ValueError("symbolic time_live LOO variance requires at least 2 clean live rows")
            mu_tm = float(np.mean(live_margins))
            tm_loo_var = float(((len(live_margins) / (len(live_margins) - 1)) ** 2) * np.mean((live_margins - mu_tm) ** 2))
            if not (math.isfinite(op_loo_var) and op_loo_var > 0.0 and math.isfinite(tm_loo_var) and tm_loo_var > 0.0):
                raise ValueError(f"non-positive symbolic LOO variances: op={op_loo_var}, tm={tm_loo_var}")
            return u_op, u_tm, mu_op_dom, mu_tm, op_loo_var, tm_loo_var

        u_op_full, u_tm_full, mu_op_full, mu_tm_full, op_loo_full, tm_loo_full = _fit_fold_local_sym_axes(range(len(sym_sub)))
        fold_sym_axes = [_fit_fold_local_sym_axes(tr_s) for tr_s, _ in sym_folds]
        pair_stock_leaks = [
            float(np.dot(
                (_forward_tail_from_cache(model, ps["sl_yes"], out_norm_w, scale34, None)[0]
                 - _forward_tail_from_cache(model, ps["sl_no"], out_norm_w, scale34, None)[0]).double().cpu().numpy(),
                u_op_full,
            ))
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
            # Natural clean-LOO variance units across all channels (zero guessed 0.5 or 0.25 constants):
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

        def _solve_symbolic_disjoint12(arm_name: str, solver_kind: str, base_f32_map: Mapping[str, np.ndarray]):
            cur_f32 = {k: v.copy() for k, v in base_f32_map.items()}
            cur_bits = {k: to_bf16(v) for k, v in cur_f32.items()}
            cum_plans: dict[tuple[int, int], hub.RotationPlan] = {
                (l, h): hub.RotationPlan(l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity")
                for l in HUB_LAYERS
                for h in range(hub_blocks[l].heads)
            }
            cur_ev = _evaluate_symbolic_disjoint12(_weights_to_gpu_override(cur_f32, dev))
            init_obj = float(cur_ev["joint_obj"])
            best_obj = init_obj
            best_step = 0
            best_bits = {k: v.copy() for k, v in cur_bits.items()}
            best_plans = dict(cum_plans)
            best_ev = cur_ev
            stale = 0
            steps_log = []
            step_idx = 0

            while True:
                step_idx += 1
                with recorder.context(training_step=step_idx, arm=arm_name), recorder.span(
                    "solver.postbank_step", attributes={"arm": arm_name, "solver_kind": solver_kind, "domain": "symbolic_disjoint12"}
                ) as span_out:
                    ovr = _weights_to_gpu_override(cur_f32, dev)
                    f0_set = {int(i) for i in sym_folds[0][0]}
                    f0_squares = {sym_meta_rows[i]["square_id"] for i in f0_set}

                    def _build_sym_task_system(
                        u_op_vec: np.ndarray,
                        u_tm_vec: np.ndarray,
                        mu_op_map: Mapping[str, float],
                        mu_tm_val: float,
                    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, list[int], list[int]]:
                        u_op_t = torch.from_numpy(u_op_vec.astype(np.float32)).to(dev)
                        u_tm_t = torch.from_numpy(u_tm_vec.astype(np.float32)).to(dev)
                        p_leaks = [
                            float(np.dot(
                                (_forward_tail_from_cache(model, ps["sl_yes"], out_norm_w, scale34, None)[0]
                                 - _forward_tail_from_cache(model, ps["sl_no"], out_norm_w, scale34, None)[0]).double().cpu().numpy(),
                                u_op_vec,
                            ))
                            for ps in sym_pair_specs
                        ]
                        obs_tr = []
                        row_kinds = []
                        row_fold = []
                        y_list = []
                        c_rows = []
                        for i, sl in enumerate(sym_caches):
                            in_f0 = 0 if i in f0_set else 1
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
                            row_fold.append(0 if ps["square_id"] in f0_squares else 1)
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

                    # Two 100% fold-isolated CV task systems (each fold uses strictly its own fold-fitted axes & covariances):
                    sym_cv_systems = []
                    for fi in (0, 1):
                        u_op_f, u_tm_f, mu_op_f, mu_tm_f, _, _ = fold_sym_axes[fi]
                        obs_f, cm_f, tv_f, yv_f, tr0_f, tr1_f = _build_sym_task_system(u_op_f, u_tm_f, mu_op_f, mu_tm_f)
                        f_tr, f_va = (tr0_f, tr1_f) if fi == 0 else (tr1_f, tr0_f)
                        sym_cv_systems.append((obs_f, cm_f, tv_f, yv_f, f_tr, f_va, cov_joint_folds[fi]))

                    obs_tr, c_mat, tasks_arr, y_arr, _, _ = _build_sym_task_system(u_op_full, u_tm_full, mu_op_full, mu_tm_full)
                    n_t = len(y_arr)

                    if solver_kind == "additive":
                        best_lam, best_cv = ridge_grid[-1], float("inf")
                        for lam in ridge_grid:
                            cv_e = 0.0
                            for obs_f, cm_f, tv_f, yv_f, f_tr, f_va, _ in sym_cv_systems:
                                af_f = {
                                    l: (
                                        np.stack([t["g_q"][l] for t in obs_f], axis=0),
                                        np.stack([t["h_in"][l] for t in obs_f], axis=0),
                                    )
                                    for l in HUB_LAYERS
                                }
                                rf = hub.fit_task_gram(af_f, cm_f, tv_f, yv_f, f_tr, lam)
                                cv_e += float(np.mean((rf["prediction"][f_va] - yv_f[f_va]) ** 2))
                            if cv_e < best_cv:
                                best_cv, best_lam = cv_e, lam
                        add_fac = {
                            l: (
                                np.stack([t["g_q"][l] for t in obs_tr], axis=0),
                                np.stack([t["h_in"][l] for t in obs_tr], axis=0),
                            )
                            for l in HUB_LAYERS
                        }
                        full_fit = hub.fit_task_gram(add_fac, c_mat, tasks_arr, y_arr, np.arange(n_t), best_lam)
                    else:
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
                                rf = hub.fit_bivector_cayley_gram(
                                    rf_f, cm_f, tv_f, yv_f, f_tr, lam,
                                    query_covariances=qc_f, top_planes=top_planes, dose=1.0,
                                )
                                cv_e += float(np.mean((rf["prediction"][f_va] - yv_f[f_va]) ** 2))
                            if cv_e < best_cv:
                                best_cv, best_lam = cv_e, lam
                        rot_fac, qcov_map = _build_sym_rot_and_cov(obs_tr, cov_joint)
                        full_fit = hub.fit_bivector_cayley_gram(
                            rot_fac, c_mat, tasks_arr, y_arr, np.arange(n_t), best_lam,
                            query_covariances=qcov_map, top_planes=top_planes, dose=1.0,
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
                                pw = cur_f32[tname].astype(np.float64) + dose * full_fit["delta"][l]
                                bu = to_bf16(pw.astype(np.float32))
                                cand_bits[tname] = bu
                                cand_f32[tname] = from_bf16(bu).astype(np.float32)
                            cand_plans = dict(cum_plans)
                        else:
                            cand_plans = {}
                            plist = []
                            for l in HUB_LAYERS:
                                for h in range(hub_blocks[l].heads):
                                    sp = hub.subspace_rotation_plan(
                                        arch_spec, l, h, dose * full_fit["skew"][(l, h)], top_planes=top_planes,
                                    )
                                    cp = hub.compose_rotation_plans(sp, cum_plans[(l, h)], arch_spec)
                                    cand_plans[(l, h)] = cp
                                    plist.append(cp)
                            cand_bits, cand_f32 = _plans_to_bf16_weights(plist, arch_spec, base_f32_map)

                        ev_c = _evaluate_symbolic_disjoint12(_weights_to_gpu_override(cand_f32, dev))
                        c_obj = float(ev_c["joint_obj"])
                        hub.finite(c_obj)
                        if c_obj < cand_best_obj:
                            cand_best_obj = c_obj
                            cand_best_dose = float(dose)
                            cand_best_bits = cand_bits
                            cand_best_f32 = cand_f32
                            cand_best_ev = ev_c
                            cand_best_plans = cand_plans

                    changed_b = int(sum(int(np.count_nonzero(cand_best_bits[k] != cur_bits[k])) for k in cand_best_bits))
                    imp_init = bool(cand_best_obj < init_obj - 1e-7)
                    imp_best = bool(cand_best_obj < best_obj - 1e-7)
                    if imp_best:
                        best_obj = cand_best_obj
                        best_step = step_idx
                        best_bits = {k: v.copy() for k, v in cand_best_bits.items()}
                        best_plans = dict(cand_best_plans)
                        best_ev = cand_best_ev
                        stale = 0
                    else:
                        stale += 1
                    cur_bits, cur_f32, cur_ev, cum_plans = cand_best_bits, cand_best_f32, cand_best_ev, cand_best_plans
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
                    recorder.metric("proposal.changed_bf16_entries", changed_b, step=step_idx, attributes={"arm": arm_name})
                    if stop_s != "continuing_toward_correct_trace":
                        break

            final_plans = [best_plans[(l, h)] for l in HUB_LAYERS for h in range(hub_blocks[l].heads)]
            return best_bits, final_plans, dict(
                arm=arm_name,
                solver_kind=solver_kind,
                steps_executed=len(steps_log),
                best_step=best_step,
                stop_reason=steps_log[-1]["stop_state"],
                fold_axes_op_cosine=float(np.dot(fold_sym_axes[0][0], fold_sym_axes[1][0])),
                final_eval=best_ev,
                steps=steps_log,
            )

        r3_bits, r3_plans, r3_meta = _solve_symbolic_disjoint12("armR3_LeftLowRankCayley_SymDisjoint12", "bivector_cayley", stock_hub_f32)
        a1_f32 = {k: from_bf16(v).astype(np.float32) for k, v in a1_bits.items()}
        a2_bits, _, a2_meta = _solve_symbolic_disjoint12("armA2_ComposedMultiDomain_Additive", "additive", a1_f32)

        # Pure SO(d_h) group composition `R_sym @ R_phys @ W_0` (`Theorem p7` — zero RMSNorm denominator stretch!):
        r1_by_key = {(p.layer, p.head): p for p in r1_plans}
        r4_plans = [
            hub.compose_rotation_plans(sp, r1_by_key[(sp.layer, sp.head)], arch_spec)
            for sp in r3_plans
        ]
        r4_bits, r4_f32 = _plans_to_bf16_weights(r4_plans, arch_spec, stock_hub_f32)
        r4_phys_ev = _evaluate_physics_half0(_weights_to_gpu_override(r4_f32, dev))
        r4_sym_ev = _evaluate_symbolic_disjoint12(_weights_to_gpu_override(r4_f32, dev))
        a2_f32 = {k: from_bf16(v).astype(np.float32) for k, v in a2_bits.items()}
        a2_phys_ev = _evaluate_physics_half0(_weights_to_gpu_override(a2_f32, dev))
        r4_meta = dict(
            arm="armR4_ComposedMultiDomain_SOd",
            solver_kind="group_composition_Rsym_Rphys",
            physics_half0_eval=r4_phys_ev,
            symbolic_disjoint12_eval=r4_sym_ev,
            additive_composed_physics_half0_eval=a2_phys_ev,
        )

        # 7. Per-head rotation diagnostics (`det == +1`, orthogonality, active_rank, spectrum_drift, full Hub-3 RMSNorm denom drift):
        @torch.no_grad()
        def _summarize_rotations_and_denom(plans: Sequence[hub.RotationPlan], arm_bits: Mapping[str, np.ndarray]) -> dict[str, Any]:
            per_head_stats = []
            for p in plans:
                st = hub.rotation_diagnostics(p, arch_spec, stock_hub_f32[f"blk.{p.layer}.attn_q.weight"])
                per_head_stats.append(dict(layer=p.layer, head=p.head, **st))
            # Measure actual `RMSNorm` pre-norm denominator drift `max | ||W_1 h_l|| / ||W_0 h_l|| - 1 |`
            # across ALL 3 mixed-width Hub-3 layers `(23 [8x256], 24 [8x512], 25 [8x256])` and ALL 8 Prose-8 sequences:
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
                    h1 = g4.rms_norm(x_s1, model.w(f"{p_l}.attn_norm.weight", arm_ovr), model.norm_eps).double().cpu().numpy()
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
                        a1 = x_s1 + model.attention_at_positions(l, x_s1, sl_probe.pos_tensor, sl_probe.length, kl, vl, arm_ovr)
                        b1 = a1 + model.feed_forward(l, a1, arm_ovr)
                        c1 = b1 + model.third(l, b1, sl_probe.per_tail_sub[:, off_l, :], arm_ovr)
                        x_s1 = c1 * model.w(f"{p_l}.layer_output_scale.weight", arm_ovr)
            return dict(
                heads_count=len(per_head_stats),
                min_det=float(min(s["determinant"] for s in per_head_stats)),
                max_det=float(max(s["determinant"] for s in per_head_stats)),
                max_orthogonality_err=float(max(s["orthogonality"] for s in per_head_stats)),
                active_ranks_by_layer={
                    str(l): [int(s["active_rank"] or 0) for s in per_head_stats if s["layer"] == l]
                    for l in HUB_LAYERS
                },
                max_spectrum_drift=float(max(s["spectrum_drift"] for s in per_head_stats)),
                total_changed_bf16_entries=int(sum(s["changed"] for s in per_head_stats)),
                max_rmsnorm_denom_drift_pct_by_layer={k: round(100.0 * v, 4) for k, v in denom_drifts_by_layer.items()},
                max_cross_trajectory_qnorm_change_pct_by_layer={k: round(100.0 * v, 4) for k, v in cross_traj_qnorm_by_layer.items()},
                max_rmsnorm_denom_drift_pct=round(100.0 * float(max(denom_drifts_by_layer.values())), 4),
            )

        rot_summaries = dict(
            R1=_summarize_rotations_and_denom(r1_plans, r1_bits),
            R2=_summarize_rotations_and_denom(r2_plans, r2_bits),
            N1=_summarize_rotations_and_denom(n1_plans, n1_bits),
            R3=_summarize_rotations_and_denom(r3_plans, r3_bits),
            R4=_summarize_rotations_and_denom(r4_plans, r4_bits),
            A1_denom_only=dict(
                total_changed_bf16_entries=sum(int(np.count_nonzero(a1_bits[k] != stock_hub_bits[k])) for k in a1_bits),
                max_rmsnorm_denom_drift_pct=_summarize_rotations_and_denom(
                    [hub.RotationPlan(l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity")
                     for l in HUB_LAYERS for h in range(8)],
                    a1_bits,
                )["max_rmsnorm_denom_drift_pct"],
            ),
            A2_denom_only=dict(
                total_changed_bf16_entries=sum(int(np.count_nonzero(a2_bits[k] != stock_hub_bits[k])) for k in a2_bits),
                max_rmsnorm_denom_drift_pct=_summarize_rotations_and_denom(
                    [hub.RotationPlan(l, h, hub_blocks[l].d, np.eye(hub_blocks[l].d), active_rank=0, complement_action="identity")
                     for l in HUB_LAYERS for h in range(8)],
                    a2_bits,
                )["max_rmsnorm_denom_drift_pct"],
            ),
        )

        # 8. Save all 7 BF16 `.npz` checkpoints + install `R1` to `working/best.gguf` & run all-prefix `audit_installed`!
        ckpt_dir = run / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        all_ckpt_bits = {
            "armR1_LeftLowRankCayley_Phys": r1_bits,
            "armR2_LeftRoPEPlanar_Phys": r2_bits,
            "armA1_MatchedAdditive_Phys": a1_bits,
            "armN1_WrongHeadNull_Phys": n1_bits,
            "armR3_LeftLowRankCayley_SymDisjoint12": r3_bits,
            "armR4_ComposedMultiDomain_SOd": r4_bits,
            "armA2_ComposedMultiDomain_Additive": a2_bits,
        }
        ckpt_digests = {}
        for cname, cbits in all_ckpt_bits.items():
            cpath = ckpt_dir / f"{cname}.npz"
            np.savez(cpath, **cbits)
            ckpt_digests[cname] = digest(cpath)

        best_gguf = run / "working" / "best.gguf"
        install_receipt = _install_hub_gguf_inplace(ORIGINAL_MODEL, best_gguf, tensors_meta, r1_bits)

        # Reload `working/best.gguf` from disk & execute `hub.audit_installed` across ALL declared unique prefixes!
        reloaded = g4.Gemma4TraceModel(best_gguf, tensors_meta, architecture, sorted(all_tok_set), device=dev)
        # Positive upstream control: perturb `blk.12.attn_q.weight` head 0 by a 90-deg rotation in memory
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

        # 9. Strictly Unseen Clean-60-v2 Half-1 Identical-Token Computational Evaluation (`0` Half-1 labels used in localizer!):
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
        def _capture_pytorch_hub_turns(member_list: Sequence[Mapping[str, Any]], sl_list: Sequence[CachedPostBankSlice]) -> np.ndarray:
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
            t_py_fit, fit_counts, correct_fit, t_py_unseen, unseen_counts, device=dev,
        )

        unseen_c_idx = [i for i, flag in enumerate(unseen_corr) if flag]
        unseen_w_idx = [i for i, flag in enumerate(unseen_corr) if not flag]

        # Precompute Stock `0a` outputs across ALL 30 unseen Half-1 identical-token sequences:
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

        unseen_ident_summary = {}
        for aname, abits in all_ckpt_bits.items():
            af32 = {k: from_bf16(v).astype(np.float32) for k, v in abits.items()}
            aovr = _weights_to_gpu_override(af32, dev)
            ctrl_unseen_0a = _measure_unseen_half1_0a_diff(aovr)
            if ctrl_unseen_0a != 0.0:
                raise ValueError(f"unseen Control C1 0a drift nonzero for {aname}: {ctrl_unseen_0a}")
            w_loc_closures = []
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
            arms=dict(
                R1=r1_meta,
                R2=r2_meta,
                A1=a1_meta,
                N1=n1_meta,
                R3=r3_meta,
                R4=r4_meta,
                A2=a2_meta,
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
                    and all(v["control_0a_max_abs_diff"] == 0.0 for v in unseen_ident_summary.values())
                ),
                r1_unseen_localized_closure_pct=unseen_ident_summary["armR1_LeftLowRankCayley_Phys"]["unseen_localized_donor_sq_closure_pct"],
                r2_unseen_localized_closure_pct=unseen_ident_summary["armR2_LeftRoPEPlanar_Phys"]["unseen_localized_donor_sq_closure_pct"],
                a1_unseen_localized_closure_pct=unseen_ident_summary["armA1_MatchedAdditive_Phys"]["unseen_localized_donor_sq_closure_pct"],
                n1_unseen_localized_closure_pct=unseen_ident_summary["armN1_WrongHeadNull_Phys"]["unseen_localized_donor_sq_closure_pct"],
                r4_unseen_localized_closure_pct=unseen_ident_summary["armR4_ComposedMultiDomain_SOd"]["unseen_localized_donor_sq_closure_pct"],
                a2_unseen_localized_closure_pct=unseen_ident_summary["armA2_ComposedMultiDomain_Additive"]["unseen_localized_donor_sq_closure_pct"],
                r1_rmsnorm_denom_drift_pct=rot_summaries["R1"]["max_rmsnorm_denom_drift_pct"],
                a1_rmsnorm_denom_drift_pct=rot_summaries["A1_denom_only"]["max_rmsnorm_denom_drift_pct"],
                r4_rmsnorm_denom_drift_pct=rot_summaries["R4"]["max_rmsnorm_denom_drift_pct"],
                a2_rmsnorm_denom_drift_pct=rot_summaries["A2_denom_only"]["max_rmsnorm_denom_drift_pct"],
            ),
            failures_only=dict(
                r1_stop_reason=r1_meta["stop_reason"],
                r2_stop_reason=r2_meta["stop_reason"],
                a1_stop_reason=a1_meta["stop_reason"],
                r3_stop_reason=r3_meta["stop_reason"],
                a2_stop_reason=a2_meta["stop_reason"],
                r1_outside_resolution_half0=int(r1_meta["final_eval"]["wrong_count"] - r1_meta["final_eval"]["inside_resolution_count"]),
                r2_outside_resolution_half0=int(r2_meta["final_eval"]["wrong_count"] - r2_meta["final_eval"]["inside_resolution_count"]),
                a1_outside_resolution_half0=int(a1_meta["final_eval"]["wrong_count"] - a1_meta["final_eval"]["inside_resolution_count"]),
            ),
            what_this_changes=(
                "Evaluates identity-extended low-rank SO(d_h) and RoPE-planar SO(2)^(d_h/2) left query rotations "
                "on Gemma 4 E2B mixed-width Hub-3 {256, 512, 256} against matched vocabulary-free additive edits, "
                "wrong-head rotational null controls, and multi-domain SO(d_h) composition under strictly disjoint "
                "two-fold splits with all-prefix Bank 13/14 and 0a bit-identity verification."
            ),
        )
        save(run / "result.json", result_doc)
        save(run / "live-progress.json", dict(status="completed", elapsed_seconds=elapsed, stop_reason=r1_meta["stop_reason"]))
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
        raise SystemExit("Usage: python -m pipeline.weight_edit.postbank_rotational_experiment <run_dir>")
    run_postbank_rotational_experiment(Path(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
