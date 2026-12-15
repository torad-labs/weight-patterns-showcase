"""Proportionality Ratio Depth Loss (`proportional-ratio/1`) over frozen `subspace-signal/2`.

Replaces raw unweighted per-cell squared sums (`L_sig = sum w_p rho s^2`, which lets
large-magnitude layers dominate by ~70x, drives RMS residuals below the natural reference
floor toward 0, and allows adjacent layers to buckle or flip Attention->FFN triangle signs)
with a smooth, purely computational Sobolev-type proportionality loss in log-RMS ratio space:

  1. Per-merge weighted decode RMS delta along the frozen two-group signal axis `g_hat`:
       q_m(W) = (sum_p mass_p * rho_{i_p, m} * s_{p, m}(W)^2) / (sum_p mass_p * rho_{i_p, m})
       r_m(W) = sqrt(q_m(W))

  2. Frozen Reference RMS floor computed directly from `original_turns` (`expanded-004-h1`):
       q_m^ref = (sum_i rho_{i, m} * s_{i, m}^ref^2) / (sum_i rho_{i, m})
       r_m^ref = sqrt(q_m^ref)

  3. Per-merge proportional log-ratio (smooth IEEE-754 floor guard `eps64 * q_m^ref`):
       e_m(W) = 0.5 * log((q_m(W) + eps64 * q_m^ref) / q_m^ref)  =  log(r_m(W) / r_m^ref)

  4. Pure sum-of-squares residual formulation (natively compatible with VJP, PyTorch
     `forward_ad` JVP, and response-scaled native BF16 updates):
       R_amp[m]     = sqrt(amp_weight / M_act) * max(0, e_m(W))
       R_shape[m-1] = sqrt(lambda_shape / M_edges) * (e_m(W) - e_{m-1}(W))
       L_prop(W)    = sum_m R_amp[m]^2 + sum_e R_shape[e]^2
                    = amp_weight * L_amp(W) + lambda_shape * L_shape(W)

Zero tokens, zero wording, zero borrowed constants: `q_m^ref` comes directly from the frozen
reference trace and artifact, and `lambda_shape` (plus `lambda_pre`) is calibrated from
pristine stock's exact generation-0 538-tensor gradient cone before any training run.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import chain
import math
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

from pipeline.weight_edit import full_loss_maps, subspace_signal
from pipeline.weight_edit.vector_chance import Outside, Turns

FORMAT = 'proportional-ratio-subspace/1'
LOSS_VERSION = 'proportional-ratio-v1'
TOLERANCE_POLICY = 'proportional-ratio-ref-floor-and-depth-lock'
EPS64 = subspace_signal.EPS64

METRICS = dict(
    objective='proportional.objective',
    l_amp='proportional.l_amp',
    l_shape_raw='proportional.l_shape_raw',
    l_shape_weighted='proportional.l_shape_weighted',
    shape_roughness_105='proportional.shape_roughness_105',
    shape_roughness_70='proportional.shape_roughness_70',
    triangle_flips='proportional.triangle_flips',
    merges_above_ref='proportional.merges_above_ref',
    mean_log_ratio='proportional.mean_log_ratio',
    readonly_subspace_sig_loss='proportional.readonly_subspace_sig_loss',
)


def compute_reference_q_floor(
    original_turns: Sequence[torch.Tensor],
    g_hat: Sequence[torch.Tensor],
    alpha: Sequence[torch.Tensor],
    rho: Sequence[torch.Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-merge reference mean-squared residual `q_ref` and `w_ref` (float64)."""
    merges = len(original_turns)
    q_ref = np.zeros(merges, dtype=np.float64)
    w_ref = np.zeros(merges, dtype=np.float64)
    for m in range(merges):
        t = original_turns[m].detach().double().cpu()
        g = g_hat[m].detach().double().cpu()
        a = alpha[m].detach().double().cpu()
        r = rho[m].detach().double().cpu()
        w_sum = float(r.sum())
        w_ref[m] = w_sum
        if w_sum > 0.0:
            s = (t * g).sum(dim=-1) - a
            q_ref[m] = float((r * s.square()).sum() / w_sum)
    return q_ref, w_ref


def compute_triangle_flips(rms_merges: np.ndarray, ref_rms_merges: np.ndarray) -> int:
    """Count Attention->FFN triangle slope flips (`ffn - attn` sign vs Reference) across layers."""
    merges = len(rms_merges)
    blocks = merges // 3
    flips = 0
    for blk in range(blocks):
        a_idx, f_idx = 3 * blk, 3 * blk + 1
        ref_diff = float(ref_rms_merges[f_idx] - ref_rms_merges[a_idx])
        cur_diff = float(rms_merges[f_idx] - rms_merges[a_idx])
        if ref_diff != 0.0 and (cur_diff * ref_diff < 0.0):
            flips += 1
    return flips


def _merge_log_ratio(
    current_m: torch.Tensor,
    g_m: torch.Tensor,
    a_m: torch.Tensor,
    r_m: torch.Tensor,
    mass: torch.Tensor,
    q_ref_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Differentiable per-merge weighted mean-square `q_m`, log-ratio `e_m`, and `s` (VJP + forward_ad safe)."""
    cur = current_m.double()
    w = mass * r_m
    w_sum = w.sum()
    s = (cur * g_m).sum(dim=-1) - a_m
    if float(w_sum.detach()) <= 0.0 or q_ref_m <= 0.0:
        zero = (cur.sum() * 0.0).reshape(())
        return zero, zero, s, False
    q_m = (w * s.square()).sum() / w_sum
    eps_floor = EPS64 * q_ref_m
    e_m = 0.5 * torch.log((q_m + eps_floor) / q_ref_m)
    return q_m, e_m, s, True


class ProportionalRatioReference:
    """Drop-in reference implementing `proportional-ratio/1` over a frozen `subspace-signal/2` artifact.

    Preserves full compatibility with `run.py`, `prechoice_trace_driver.py`, `full_graph.weight_gradient`,
    and `full_graph.directional_response` (PyTorch `forward_ad` JVP):
      - `self.rows`, `self.width`, `self.merges`, `self._reference`, `self._g_hat`, `self._alpha`, `self._rho`
      - `measure(forward, pairs)` yields exactly `self.merges` `Outside` records whose summed squared
        residuals equal `amp_weight * L_amp(W) + lambda_shape * L_shape(W)` identically.
    """

    def __init__(
        self,
        subspace_ref: subspace_signal.SubspaceReference,
        *,
        lambda_shape: float,
        amp_weight: float = 1.0,
        shape_mode: str = 'mat70_only',
    ):
        if not math.isfinite(lambda_shape) or lambda_shape < 0.0:
            raise ValueError(f'lambda_shape must be finite and >= 0, got {lambda_shape!r}')
        if not math.isfinite(amp_weight) or amp_weight < 0.0:
            raise ValueError(f'amp_weight must be finite and >= 0, got {amp_weight!r}')
        if amp_weight == 0.0 and lambda_shape == 0.0:
            raise ValueError('At least one of amp_weight or lambda_shape must be positive')
        if shape_mode not in ('mat70_only', 'mat70_plus_pe', 'causal_105'):
            raise ValueError(f'Unsupported shape_mode {shape_mode!r}')

        self._subspace = subspace_ref
        self._reference = subspace_ref._reference
        self._g_hat = subspace_ref._g_hat
        self._alpha = subspace_ref._alpha
        self._rho = subspace_ref._rho
        self._chance = subspace_ref._chance
        self.rows = subspace_ref.rows
        self.width = subspace_ref.width
        self.merges = subspace_ref.merges
        self.lambda_shape = float(lambda_shape)
        self.amp_weight = float(amp_weight)
        self.shape_mode = shape_mode

        q_ref, w_ref = compute_reference_q_floor(self._reference, self._g_hat, self._alpha, self._rho)
        if not bool(np.all(np.isfinite(q_ref))) or not bool(np.all(np.isfinite(w_ref))):
            raise ValueError('Non-finite reference RMS floor computed from original turns')
        active_mask = (w_ref > 0.0) & (q_ref > 0.0)
        active_count = int(active_mask.sum())
        if active_count == 0:
            raise ValueError('No active merges with positive rho weight and positive reference RMS floor')

        self._q_ref = q_ref
        self._w_ref = w_ref
        self._ref_rms = np.sqrt(q_ref)
        self._active_mask = active_mask
        self._active_count = active_count

        # Build predecessor map `pred[m]` for each shape edge `(pred[m] -> m)`.
        # Default `mat70_only` couples ONLY the 70 attn/ffn weight-matrix merges (m % 3 != 2),
        # matching Chart 2's clean 0a->0f->1a->...->34f depth chain while keeping all 105 merges
        # (including pe_out) connected in L_amp so every learned parameter receives gradient.
        pred: dict[int, int] = {}
        if shape_mode == 'causal_105':
            prev = None
            for m in range(self.merges):
                if active_mask[m]:
                    if prev is not None:
                        pred[m] = prev
                    prev = m
        elif shape_mode == 'mat70_only':
            prev_mat = None
            for m in range(self.merges):
                if active_mask[m] and (m % 3 != 2):
                    if prev_mat is not None:
                        pred[m] = prev_mat
                    prev_mat = m
        else:
            prev_mat = None
            prev_pe = None
            for m in range(self.merges):
                if not active_mask[m]:
                    continue
                if m % 3 == 2:
                    if prev_pe is not None:
                        pred[m] = prev_pe
                    prev_pe = m
                else:
                    if prev_mat is not None:
                        pred[m] = prev_mat
                    prev_mat = m
        self._shape_pred = pred
        self._edge_count = len(pred)
        if self.lambda_shape > 0.0 and self._edge_count == 0:
            raise ValueError('lambda_shape > 0 requires at least two active merges for shape edges')

        self._amp_scale = math.sqrt(self.amp_weight / self._active_count) if self.amp_weight > 0.0 else 0.0
        self._shape_scale = (
            math.sqrt(self.lambda_shape / self._edge_count)
            if (self.lambda_shape > 0.0 and self._edge_count > 0)
            else 0.0
        )

    @classmethod
    def from_artifact(
        cls,
        artifact_dir: Path,
        original_turns: Sequence[torch.Tensor] | np.ndarray,
        *,
        lambda_shape: float,
        amp_weight: float = 1.0,
        shape_mode: str = 'mat70_only',
        sphere_chance: Sequence[torch.Tensor] | np.ndarray | None = None,
        verify_hashes: bool = True,
    ) -> ProportionalRatioReference:
        sub_ref = subspace_signal.SubspaceReference.from_artifact(
            artifact_dir,
            original_turns,
            sphere_chance=sphere_chance,
            verify_hashes=verify_hashes,
        )
        return cls(sub_ref, lambda_shape=lambda_shape, amp_weight=amp_weight, shape_mode=shape_mode)

    @property
    def q_ref(self) -> np.ndarray:
        return self._q_ref.copy()

    @property
    def ref_rms(self) -> np.ndarray:
        return self._ref_rms.copy()

    def _validated_pairs(self, pairs, current_len: int):
        return self._subspace._validated_pairs(pairs, current_len)

    def measure(self, forward, pairs) -> Iterator[Outside]:
        """Stream all `self.merges` residual blocks (VJP + PyTorch `forward_ad` JVP exact)."""
        stream = iter(Turns(forward, expected_merges=self.merges))
        first = next(stream)
        current = chain([first], stream)
        if first.shape[1] != self.width:
            raise ValueError('the current coordinates differ from the original')
        original, reached, mass = self._validated_pairs(pairs, len(first))

        # Keep only the scalar `e_m` needed by downstream edges (<= 2 scalars live at any time).
        saved_e: dict[int, torch.Tensor] = {}
        # Precompute last consumer of each merge so saved scalars are released immediately.
        last_consumer: dict[int, int] = {}
        for m, p_m in self._shape_pred.items():
            last_consumer[p_m] = max(last_consumer.get(p_m, p_m), m)

        for m, (value, g_m, a_m, r_m) in enumerate(zip(current, self._g_hat, self._alpha, self._rho)):
            device = value.device
            if not self._active_mask[m]:
                zero = (value.double().sum() * 0.0).reshape(1)
                yield Outside(residual=zero, outside=torch.zeros(1, dtype=torch.bool, device=device))
                continue

            _, e_m, _, active = _merge_log_ratio(
                value[reached.to(device)],
                g_m[original].to(device),
                a_m[original].to(device),
                r_m[original].to(device),
                mass.to(device),
                float(self._q_ref[m]),
            )
            if not active:
                zero = (value.double().sum() * 0.0).reshape(1)
                yield Outside(residual=zero, outside=torch.zeros(1, dtype=torch.bool, device=device))
                continue

            if m in last_consumer:
                saved_e[m] = e_m

            parts = []
            if self._amp_scale > 0.0:
                parts.append((self._amp_scale * torch.clamp_min(e_m, 0.0)).reshape(1))
            if self._shape_scale > 0.0 and m in self._shape_pred:
                p_m = self._shape_pred[m]
                if p_m in saved_e:
                    e_prev = saved_e[p_m].to(device)
                    parts.append((self._shape_scale * (e_m - e_prev)).reshape(1))
                    if last_consumer.get(p_m) == m:
                        del saved_e[p_m]

            if not parts:
                res = (e_m * 0.0).reshape(1)
            elif len(parts) == 1:
                res = parts[0]
            else:
                res = torch.cat(parts, dim=0)

            # `outside` counts active merges currently strictly above the Reference RMS floor (`e_m > 0`).
            out_flag = (e_m.detach() > 0.0).reshape(1)
            yield Outside(residual=res, outside=out_flag)

    def measure_detailed(self, current_turns: Sequence[torch.Tensor], pairs) -> dict[str, Any]:
        """Exact read-only decomposition matching `measure()` bit-for-bit, plus read-only diagnostics."""
        if len(current_turns) != self.merges:
            raise ValueError('expected every declared merge in current_turns')
        original, reached, mass = self._validated_pairs(pairs, len(current_turns[0]))

        q_cur = np.zeros(self.merges, dtype=np.float64)
        e_cur = np.zeros(self.merges, dtype=np.float64)
        active_cur = np.zeros(self.merges, dtype=bool)
        amp_terms: list[float] = []
        shape_raw_terms: list[float] = []
        shape_weighted_terms: list[float] = []
        per_merge_terms: list[float] = []
        sig_terms: list[float] = []
        above_ref = 0

        with torch.no_grad():
            for m, value in enumerate(current_turns):
                cur = value.detach().double().cpu()[reached]
                g_m = self._g_hat[m][original]
                a_m = self._alpha[m][original]
                r_m = self._rho[m][original]
                if not self._active_mask[m]:
                    per_merge_terms.append(0.0)
                    sig_terms.append(0.0)
                    continue
                q_m, e_m, s, active = _merge_log_ratio(cur, g_m, a_m, r_m, mass, float(self._q_ref[m]))
                sig_sq = ((mass * r_m).sqrt() * s).square().sum()
                sig_terms.append(float(sig_sq))
                if not active:
                    per_merge_terms.append(0.0)
                    continue
                q_val = float(q_m)
                e_val = float(e_m)
                q_cur[m] = q_val
                e_cur[m] = e_val
                active_cur[m] = True
                if e_val > 0.0:
                    above_ref += 1

                m_sq = 0.0
                if self._amp_scale > 0.0:
                    r_amp = self._amp_scale * max(0.0, e_val)
                    amp_sq = r_amp * r_amp
                    amp_terms.append(amp_sq)
                    m_sq += amp_sq
                else:
                    amp_terms.append((max(0.0, e_val) ** 2) / self._active_count)

                if m in self._shape_pred:
                    p_m = self._shape_pred[m]
                    if active_cur[p_m]:
                        diff = e_val - e_cur[p_m]
                        raw_sq = (diff * diff) / self._edge_count
                        shape_raw_terms.append(raw_sq)
                        if self._shape_scale > 0.0:
                            r_sh = self._shape_scale * diff
                            w_sq = r_sh * r_sh
                            shape_weighted_terms.append(w_sq)
                            m_sq += w_sq
                per_merge_terms.append(m_sq)

        rms_cur = np.sqrt(q_cur)
        # Compute 70-matrix (attn/ffn) roughness and full 105-merge roughness independently
        m70 = [m for m in range(self.merges) if (m % 3 != 2) and active_cur[m]]
        rough_70 = float(np.sqrt(np.mean(np.diff(e_cur[m70]) ** 2))) if len(m70) >= 2 else 0.0
        m105 = [m for m in range(self.merges) if active_cur[m]]
        rough_105 = float(np.sqrt(np.mean(np.diff(e_cur[m105]) ** 2))) if len(m105) >= 2 else 0.0
        l_shape_raw = math.fsum(shape_raw_terms)
        l_amp_weighted = math.fsum(amp_terms) if self.amp_weight > 0.0 else 0.0
        l_amp_raw = (l_amp_weighted / self.amp_weight) if self.amp_weight > 0.0 else math.fsum(amp_terms)
        l_shape_weighted = math.fsum(shape_weighted_terms)
        total_obj = math.fsum(per_merge_terms)

        return dict(
            objective=total_obj,
            l_amp=l_amp_raw,
            l_amp_weighted=l_amp_weighted,
            l_shape_raw=l_shape_raw,
            l_shape_weighted=l_shape_weighted,
            shape_roughness_105=rough_105,
            shape_roughness_70=rough_70,
            triangle_flips=compute_triangle_flips(rms_cur, self._ref_rms),
            merges_above_ref=above_ref,
            outside=above_ref,
            pair_merge_cells=len(original) * self.merges,
            mean_log_ratio=float(e_cur[active_cur].mean()) if active_cur.any() else 0.0,
            readonly_subspace_sig_loss=math.fsum(sig_terms),
            e_merges=e_cur.tolist(),
            rms_merges=rms_cur.tolist(),
            ref_rms_merges=self._ref_rms.tolist(),
            per_merge_objective=per_merge_terms,
        )


def build_proportional_loss_maps(
    reference: ProportionalRatioReference,
    current_turns: Sequence[torch.Tensor],
    pairs,
    *,
    merge_labels: Sequence[Mapping[str, Any]],
    identity: full_loss_maps.LossIdentity,
    observation: Mapping[str, Any],
    declared_objective: float,
    objective_reduction: str = 'fsum',
    watchdog_summary: Mapping[str, Any] | None = None,
) -> full_loss_maps.LossMaps:
    """Canonical `LossMaps` for `proportional-ratio/1` keeping exact scalar parity with `declared_objective`."""
    expected_merges = reference.merges
    if len(current_turns) != expected_merges:
        raise ValueError('expected every declared merge in current_turns')
    labels = full_loss_maps._labels(merge_labels, expected_merges)
    obs = dict(observation)
    if (obs.get('kind') not in ('fresh_native', 'held_history',
                                'continuous_prediction', 'installed_displacement_surrogate')
            or any(k not in obs or obs[k] is None for k in ('model_revision', 'acquisition_id', 'history_id'))
            or type(obs.get('complete')) is not bool):
        raise ValueError('label measurement kind, model revision, acquisition and history')

    first = full_loss_maps._tensor(current_turns[0])
    c_len, width = int(first.shape[0]), int(first.shape[1])
    rows = reference.rows
    original, reached, mass = reference._validated_pairs(pairs, c_len)
    index = np.stack([original.numpy(), reached.numpy()], axis=1).astype(np.int64)
    multiplicity = torch.bincount(original, minlength=rows)

    detailed = reference.measure_detailed(current_turns, pairs)
    terms = detailed['per_merge_objective']
    if objective_reduction == 'fsum':
        total = math.fsum(terms)
    elif objective_reduction == 'torch_sum':
        total = float(torch.tensor(terms, dtype=torch.float64).sum())
    else:
        raise ValueError('name the actual declared scalar reduction: fsum or torch_sum')
    declared = full_loss_maps._number(declared_objective, nonnegative=True)
    if total != declared:
        raise ValueError(f'local canonical proportional scalar {total!r} differs from declared {declared!r}')

    # Preserve full `full_loss_maps.LossMaps` array contract (`distance`, `radius`, `excess`,
    # `weighted_loss`, `outside`, `reference_radius` of fixed shape `(rows, expected_merges)`,
    # `reference/current_position_{merge,block}_loss`) so `render_loss_views`, `correspondence_changes`,
    # `response_comparison`, and `render_cell_overlay` work cleanly across changing DTW pairs.
    arrays: dict[str, np.ndarray] = {
        key: np.empty((len(index), expected_merges), dtype=np.float64)
        for key in ('distance', 'radius', 'signed_projection', 'rho', 'excess', 'weighted_loss', 'formula_weighted_loss')
    }
    arrays['outside'] = np.empty((len(index), expected_merges), dtype=np.bool_)
    arrays['reference_radius'] = np.broadcast_to(
        reference._ref_rms[None, :], (rows, expected_merges)
    ).astype(np.float64, copy=True)
    per_merge: list[dict[str, Any]] = []
    with torch.no_grad():
        for m, value in enumerate(current_turns):
            cur = full_loss_maps._tensor(value)[reached]
            g_m = reference._g_hat[m][original]
            a_m = reference._alpha[m][original]
            r_m = reference._rho[m][original]
            s = (cur * g_m).sum(dim=-1) - a_m
            sig_sq = ((mass * r_m).sqrt() * s).square()
            arrays['signed_projection'][:, m] = s.numpy()
            arrays['distance'][:, m] = s.abs().numpy()
            arrays['radius'][:, m] = 0.0
            arrays['rho'][:, m] = r_m.numpy()
            arrays['excess'][:, m] = np.maximum(0.0, detailed['e_merges'][m])
            arrays['weighted_loss'][:, m] = sig_sq.numpy()
            arrays['formula_weighted_loss'][:, m] = (mass * r_m * s.square()).numpy()
            arrays['outside'][:, m] = (r_m > 0.0).numpy()
            per_merge.append(
                labels[m] | dict(
                    objective=float(terms[m]),
                    e_log_ratio=float(detailed['e_merges'][m]),
                    rms_delta=float(detailed['rms_merges'][m]),
                    ref_rms_delta=float(detailed['ref_rms_merges'][m]),
                    subspace_sig_loss=float(sig_sq.sum()),
                    outside=int(detailed['e_merges'][m] > 0.0),
                    cells=len(index),
                    max_distance=float(s.abs().max()),
                    max_excess=float(max(0.0, detailed['e_merges'][m])),
                    max_pair_weighted_loss=float(sig_sq.max()),
                )
            )

    reference_loss = np.zeros((rows, expected_merges), dtype=np.float64)
    current_loss = np.zeros((c_len, expected_merges), dtype=np.float64)
    np.add.at(reference_loss, index[:, 0], arrays['weighted_loss'])
    np.add.at(current_loss, index[:, 1], arrays['weighted_loss'])
    arrays.update(
        pairs=index,
        pair_mass=mass.numpy(),
        reference_multiplicity=multiplicity.numpy(),
        current_multiplicity=np.bincount(index[:, 1], minlength=c_len),
        reference_position_merge_loss=reference_loss,
        current_position_merge_loss=current_loss,
        reference_position_block_loss=reference_loss.reshape(rows, -1, 3).sum(axis=2),
        current_position_block_loss=current_loss.reshape(c_len, -1, 3).sum(axis=2),
        e_merges=np.asarray(detailed['e_merges'], dtype=np.float64),
        rms_merges=np.asarray(detailed['rms_merges'], dtype=np.float64),
        ref_rms_merges=np.asarray(detailed['ref_rms_merges'], dtype=np.float64),
        per_merge_objective=np.asarray(terms, dtype=np.float64),
    )

    summary = dict(
        format='proportional-ratio-loss-maps/1',
        loss_version=identity.loss_version,
        objective=declared,
        canonical_objective=total,
        canonical_matches_declared=True,
        objective_reduction=objective_reduction,
        reference_positions=rows,
        current_positions=c_len,
        coordinates=width,
        pairs=len(index),
        merges=expected_merges,
        blocks=expected_merges // 3,
        pair_merge_cells=len(index) * expected_merges,
        outside=int(detailed['outside']),
        merges_above_ref=int(detailed['merges_above_ref']),
        l_amp=float(detailed['l_amp']),
        l_amp_weighted=float(detailed['l_amp_weighted']),
        l_shape_raw=float(detailed['l_shape_raw']),
        l_shape_weighted=float(detailed['l_shape_weighted']),
        shape_roughness_105=float(detailed['shape_roughness_105']),
        shape_roughness_70=float(detailed['shape_roughness_70']),
        triangle_flips=int(detailed['triangle_flips']),
        mean_log_ratio=float(detailed['mean_log_ratio']),
        readonly_subspace_sig_loss=float(detailed['readonly_subspace_sig_loss']),
        max_distance=float(arrays['distance'].max()),
        max_excess=float(arrays['excess'].max()),
        max_pair_weighted_loss=float(arrays['weighted_loss'].max()),
        represented_mass=float(mass.sum()) * expected_merges,
        lambda_shape=float(reference.lambda_shape),
        amp_weight=float(reference.amp_weight),
        shape_mode=reference.shape_mode,
        observation_complete=obs['complete'],
        tolerance_numeric_sha256=hashlib.sha256(arrays['reference_radius'].tobytes()).hexdigest(),
    )
    if watchdog_summary is not None:
        summary['readonly_watchdog'] = dict(watchdog_summary)
    return full_loss_maps.LossMaps(identity, obs, labels, arrays, summary, per_merge)
