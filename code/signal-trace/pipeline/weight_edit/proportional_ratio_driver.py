"""Non-invasive driver hook connecting `proportional-ratio/1` + regional watchdog to `prechoice_trace_driver`.

Keeps all sealed Paper 1 modules (`subspace_signal.py`, `subspace_trace_driver.py`,
`prechoice_trace_driver.py`, `full_loss_maps.py`, `run.py`) completely untouched while providing:
  - `ProportionalRatioReference` substitution (`L_amp + lambda_shape * L_shape` over frozen
    `subspace-signal/2` artifact + `expanded-004-h1` reference floor `q_m^ref`),
  - Canonical `proportional-ratio/1` loss maps intercepting `full_loss_maps.build_loss_maps`,
  - Safe `residuals()` wrapper suppressing cell-indexed `selected_moments` on merge-aggregated
    residuals so `run.py`'s JVP/VJP/BF16 installer runs natively unchanged,
  - Strictly read-only `RegionalDriftWatchdog` metrics (`L_O` by region + spherical `L_trace` +
    read-only `L_sig`, `shape_roughness_70`, and `triangle_flips`) recorded cleanly under
    `research-operations/1` without touching gradients or closure.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import inspect
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from pipeline.weight_edit import full_loss_maps, proportional_ratio, subspace_signal


class ProportionalTrainingHook:
    """Attach `proportional-ratio/1` reference, loss maps, and read-only watchdog onto a `run.py` app."""

    def __init__(
        self,
        app,
        run: Path,
        artifact_dir: Path,
        *,
        lambda_shape: float,
        amp_weight: float = 1.0,
        shape_mode: str = 'mat70_only',
        sphere_chance: np.ndarray | None = None,
        stock_ref_aligned_turns: np.ndarray | None = None,
        verify_hashes: bool = True,
    ):
        self.app = app
        self.run = Path(run).resolve()
        self.artifact_dir = Path(artifact_dir)
        self.lambda_shape = float(lambda_shape)
        self.amp_weight = float(amp_weight)
        self.shape_mode = shape_mode
        self.sphere_chance = sphere_chance
        self.stock_ref_aligned_turns = stock_ref_aligned_turns
        self.verify_hashes = verify_hashes
        self.loaded = subspace_signal.load_artifact(self.artifact_dir, verify_hashes=verify_hashes)
        self.reference: proportional_ratio.ProportionalRatioReference | None = None
        self.watchdog: subspace_signal.RegionalDriftWatchdog | None = None

    def make_reference(
        self,
        original_turns: np.ndarray | list[torch.Tensor],
        *,
        reference_sha256: str | None = None,
    ) -> tuple[proportional_ratio.ProportionalRatioReference, full_loss_maps.LossIdentity]:
        ref = proportional_ratio.ProportionalRatioReference.from_artifact(
            self.artifact_dir,
            original_turns,
            lambda_shape=self.lambda_shape,
            amp_weight=self.amp_weight,
            shape_mode=self.shape_mode,
            sphere_chance=self.sphere_chance,
            verify_hashes=False,
        )
        self.reference = ref
        self.watchdog = subspace_signal.RegionalDriftWatchdog.from_artifact(
            self.artifact_dir,
            reference_turns=ref._reference,
            sphere_chance=ref._chance if self.sphere_chance is not None else None,
            stock_ref_aligned_turns=self.stock_ref_aligned_turns,
            verify_hashes=False,
        )
        meta = self.loaded['metadata']
        ref_sha = meta['reference']['sha256'] if reference_sha256 is None else reference_sha256
        identity = full_loss_maps.LossIdentity(
            proportional_ratio.LOSS_VERSION,
            ref_sha,
            self.loaded['metadata_sha256'],
            proportional_ratio.TOLERANCE_POLICY,
        )
        return ref, identity

    def record_metrics(self, recorder, step: int, detailed: dict[str, Any], watchdog: dict[str, Any]) -> None:
        if recorder is None:
            return
        pm = proportional_ratio.METRICS
        for key in (
            'objective', 'l_amp', 'l_shape_raw', 'l_shape_weighted',
            'shape_roughness_105', 'shape_roughness_70', 'triangle_flips',
            'merges_above_ref', 'mean_log_ratio', 'readonly_subspace_sig_loss',
        ):
            if key in detailed:
                recorder.metric(pm[key], detailed[key], step=step)

        sm = subspace_signal.METRICS
        for key in (
            'readonly_sphere_loss', 'readonly_l_o_rms', 'readonly_l_o_max',
            'o_outside_rms_cells', 'o_outside_max_cells', 'ke_setup_stock_dist',
        ):
            if key in watchdog:
                recorder.metric(sm[key], watchdog[key], step=step)
        regions = watchdog.get('regions') or {}
        for rname, mkey in (
            ('ke_setup', 'ke_setup_l_o_rms'),
            ('descent', 'descent_l_o_rms'),
            ('friction', 'friction_l_o_rms'),
            ('climb_verdict', 'climb_verdict_l_o_rms'),
        ):
            if rname in regions:
                recorder.metric(sm[mkey], regions[rname]['l_o_rms'], step=step)

    @contextmanager
    def connected(self):
        """Patch `acquire`, `residuals`, and `render_cell_overlay` cleanly without touching `run.py`."""
        app = self.app
        orig_acquire = app.acquire
        orig_residuals = app.residuals
        orig_render_overlay = app.full_loss_maps.render_cell_overlay

        @wraps(orig_residuals)
        def residuals_without_cell_selection(reference, pairs, moments, selected_moments=None):
            if isinstance(reference, proportional_ratio.ProportionalRatioReference):
                return orig_residuals(reference, pairs, moments, selected_moments=None)
            return orig_residuals(reference, pairs, moments, selected_moments)

        @wraps(orig_render_overlay)
        def dispatch_render_overlay(maps, reference_turns, current_turns, *, pair_index, merge, path):
            if maps.summary.get('format') == 'proportional-ratio-loss-maps/1':
                if self.reference is None:
                    raise ValueError('ProportionalTrainingHook.reference must be initialized before rendering overlay')
                return subspace_signal.render_subspace_cell_overlay(
                    maps, self.reference._subspace, current_turns, pair_index=pair_index, merge=merge, path=path
                )
            return orig_render_overlay(
                maps, reference_turns, current_turns, pair_index=pair_index, merge=merge, path=path
            )

        @wraps(orig_acquire)
        def acquire_with_proportional(*args, **kwargs):
            bound = inspect.signature(orig_acquire).bind(*args, **kwargs).arguments
            if (Path(bound['run']).resolve() != self.run
                    or not isinstance(bound['reference'], proportional_ratio.ProportionalRatioReference)):
                return orig_acquire(*args, **kwargs)

            ref: proportional_ratio.ProportionalRatioReference = bound['reference']
            self.reference = ref
            step = int(bound['number'])
            recorder = bound.get('recorder')
            captured_detail: dict[str, Any] = {}
            captured_watchdog: dict[str, Any] = {}

            def prop_build_loss_maps(
                reference_turns, current_turns, radius, pairs, *,
                expected_merges, merge_labels, identity, observation,
                declared_objective, objective_reduction='fsum',
            ):
                detailed = ref.measure_detailed(current_turns, pairs)
                wd = self.watchdog.evaluate(current_turns, pairs) if self.watchdog is not None else {}
                captured_detail.update(detailed)
                captured_watchdog.update(wd)
                return proportional_ratio.build_proportional_loss_maps(
                    ref,
                    current_turns,
                    pairs,
                    merge_labels=merge_labels,
                    identity=identity,
                    observation=observation,
                    declared_objective=declared_objective,
                    objective_reduction=objective_reduction,
                    watchdog_summary=wd,
                )

            with patch.object(app.full_loss_maps, 'build_loss_maps', prop_build_loss_maps):
                result = orig_acquire(*args, **kwargs)

            if captured_detail:
                self.record_metrics(recorder, step, captured_detail, captured_watchdog)
                save_fn = getattr(app, 'save', None)
                if callable(save_fn):
                    save_fn(
                        self.run / 'loop' / str(step) / 'proportional-diagnostics.json',
                        dict(
                            format=proportional_ratio.FORMAT,
                            step=step,
                            proportional_detail=captured_detail,
                            readonly_watchdog=captured_watchdog,
                        ),
                    )
            return result

        with (
            patch.object(app, 'acquire', acquire_with_proportional),
            patch.object(app, 'residuals', residuals_without_cell_selection),
            patch.object(app.full_loss_maps, 'render_cell_overlay', dispatch_render_overlay),
        ):
            yield
