"""Non-invasive driver hook connecting `subspace-signal/2` + regional watchdog to `prechoice_trace_driver`.

Keeps live spherical `prechoice_trace_driver.py`, `vector_chance.py`, and `full_loss_maps.py`
completely untouched while providing:
  - `SubspaceReference` substitution (bit-exact `expanded-004-h1` DTW reference + `L_sig` residuals),
  - Canonical `subspace-signal/2` loss maps intercepting `full_loss_maps.build_loss_maps`,
  - Subspace-aware cell overlay intercepting `full_loss_maps.render_cell_overlay` (preventing
    the spherical Euclidean distance assertion at `full_loss_maps.py:396`),
  - Strictly read-only `RegionalDriftWatchdog` metrics (`L_O` by region + spherical `L_trace`)
    recorded cleanly under `research-operations/1` without touching gradients or closure,
  - Wired Step-0 preview `changed_values` diagnostic tracker and rolling lowest-`combined_carried_objective`
    best-checkpoint metadata tracker inside `connected()`.

Launcher integration note (for future `subspace_trace_experiment.py`):
  When starting from `joint-pristine-stock-origin`, `run.py:760` (`continuation.validate`) checks
  `candidate['loss_identity'] == declaration['loss_identity']`, so the experiment launcher must
  explicitly admit the stock-origin loss-version transition (`single-original-vector-chance/1` ->
  `subspace-signal-v2`) and patch `app.load_reference` to call `hook.make_reference(...)`.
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

from pipeline.weight_edit import full_loss_maps, subspace_signal


class SubspaceTrainingHook:
    """Attach `subspace-signal/2` reference, loss maps, overlay, and regional watchdog onto a `run.py` app."""

    def __init__(
        self,
        app,
        run: Path,
        artifact_dir: Path,
        *,
        sphere_chance: np.ndarray | None = None,
        stock_ref_aligned_turns: np.ndarray | None = None,
        verify_hashes: bool = True,
    ):
        self.app = app
        self.run = Path(run).resolve()
        self.artifact_dir = Path(artifact_dir)
        self.sphere_chance = sphere_chance
        self.stock_ref_aligned_turns = stock_ref_aligned_turns
        self.verify_hashes = verify_hashes
        self.loaded = subspace_signal.load_artifact(self.artifact_dir, verify_hashes=verify_hashes)
        self.reference: subspace_signal.SubspaceReference | None = None
        self.watchdog: subspace_signal.RegionalDriftWatchdog | None = None
        self.best_step: dict[str, Any] | None = None
        self.step0_preview: dict[str, Any] | None = None

    def make_reference(
        self,
        original_turns: np.ndarray | list[torch.Tensor],
        *,
        reference_sha256: str | None = None,
    ) -> tuple[subspace_signal.SubspaceReference, full_loss_maps.LossIdentity]:
        ref = subspace_signal.SubspaceReference.from_artifact(
            self.artifact_dir,
            original_turns,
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
            meta['loss_version'],
            ref_sha,
            self.loaded['metadata_sha256'],
            meta['tolerance_policy'],
        )
        return ref, identity

    def record_watchdog_metrics(self, recorder, step: int, detailed: dict[str, Any], watchdog: dict[str, Any]) -> None:
        if recorder is None:
            return
        m = subspace_signal.METRICS
        recorder.metric(m['sig_loss'], detailed['objective'], step=step)
        recorder.metric(m['sig_loss_pos'], detailed['sig_loss_pos'], step=step)
        recorder.metric(m['sig_loss_neg'], detailed['sig_loss_neg'], step=step)
        recorder.metric(m['sig_active_cells'], detailed['sig_active_cells'], step=step)
        for key in ('readonly_sphere_loss', 'readonly_l_o_rms', 'readonly_l_o_max',
                    'o_outside_rms_cells', 'o_outside_max_cells', 'ke_setup_stock_dist'):
            if key in watchdog:
                recorder.metric(m[key], watchdog[key], step=step)
        regions = watchdog.get('regions') or {}
        for rname, mkey in (
            ('ke_setup', 'ke_setup_l_o_rms'),
            ('descent', 'descent_l_o_rms'),
            ('friction', 'friction_l_o_rms'),
            ('climb_verdict', 'climb_verdict_l_o_rms'),
        ):
            if rname in regions:
                recorder.metric(m[mkey], regions[rname]['l_o_rms'], step=step)
        if 'ke_setup' in regions:
            recorder.metric(m['ke_setup_l_o_max'], regions['ke_setup']['l_o_max'], step=step)
        if 'climb_verdict' in regions:
            recorder.metric(m['climb_verdict_l_o_max'], regions['climb_verdict']['l_o_max'], step=step)

    def update_rolling_best(
        self, step: int, combined_carried: float, sig_loss: float, measurement_record: Any
    ) -> dict[str, Any]:
        """Track lowest `combined_carried_objective` across bounded Stage A steps (Carbon Refinement 5)."""
        candidate = dict(
            step=int(step),
            combined_carried_objective=float(combined_carried),
            subspace_sig_loss=float(sig_loss),
            measurement=measurement_record,
        )
        if self.best_step is None or candidate['combined_carried_objective'] < self.best_step['combined_carried_objective']:
            self.best_step = candidate
        return dict(self.best_step)

    @contextmanager
    def connected(self):
        """Patch `acquire`, `full_loss_maps.render_cell_overlay`, and `propose` cleanly without touching `run.py`."""
        app = self.app
        orig_acquire = app.acquire
        orig_render_overlay = app.full_loss_maps.render_cell_overlay
        orig_propose = getattr(app, 'propose', None)

        @wraps(orig_render_overlay)
        def dispatch_render_overlay(maps, reference_turns, current_turns, *, pair_index, merge, path):
            if maps.summary.get('format') == 'subspace-signal-loss-maps/2':
                if self.reference is None:
                    raise ValueError('SubspaceTrainingHook.reference must be initialized before rendering overlay')
                return subspace_signal.render_subspace_cell_overlay(
                    maps, self.reference, current_turns, pair_index=pair_index, merge=merge, path=path
                )
            return orig_render_overlay(
                maps, reference_turns, current_turns, pair_index=pair_index, merge=merge, path=path
            )

        @wraps(orig_acquire)
        def acquire_with_subspace(*args, **kwargs):
            bound = inspect.signature(orig_acquire).bind(*args, **kwargs).arguments
            if (Path(bound['run']).resolve() != self.run
                    or not isinstance(bound['reference'], subspace_signal.SubspaceReference)):
                return orig_acquire(*args, **kwargs)

            ref: subspace_signal.SubspaceReference = bound['reference']
            self.reference = ref
            step = int(bound['number'])
            recorder = bound.get('recorder')
            captured_detail: dict[str, Any] = {}
            captured_watchdog: dict[str, Any] = {}

            def subspace_build_loss_maps(reference_turns, current_turns, radius, pairs, *,
                                         expected_merges, merge_labels, identity, observation,
                                         declared_objective, objective_reduction='fsum'):
                detailed = ref.measure_detailed(current_turns, pairs)
                wd = self.watchdog.evaluate(current_turns, pairs) if self.watchdog is not None else {}
                captured_detail.update(detailed)
                captured_watchdog.update(wd)
                return subspace_signal.build_subspace_loss_maps(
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

            with patch.object(app.full_loss_maps, 'build_loss_maps', subspace_build_loss_maps):
                result = orig_acquire(*args, **kwargs)

            if captured_detail:
                self.record_watchdog_metrics(recorder, step, captured_detail, captured_watchdog)
                # Track rolling lowest objective if result is an Acquisition tuple carrying measured dict
                measured_dict = None
                meas_binding = None
                if isinstance(result, tuple) and len(result) >= 6 and isinstance(result[3], dict):
                    measured_dict = result[3]
                    meas_binding = result[5]
                combined_val = (
                    measured_dict.get('combined_carried_objective', measured_dict.get('objective'))
                    if measured_dict is not None else captured_detail['objective']
                )
                rolling = self.update_rolling_best(step, combined_val, captured_detail['objective'], meas_binding)
                save_fn = getattr(app, 'save', None)
                if callable(save_fn):
                    save_fn(
                        self.run / 'loop' / str(step) / 'subspace-diagnostics.json',
                        dict(
                            format=subspace_signal.FORMAT,
                            step=step,
                            subspace_detail=captured_detail,
                            readonly_watchdog=captured_watchdog,
                            rolling_best=rolling,
                        ),
                    )
            return result

        patches = [
            patch.object(app, 'acquire', acquire_with_subspace),
            patch.object(app.full_loss_maps, 'render_cell_overlay', dispatch_render_overlay),
        ]

        if callable(orig_propose):
            @wraps(orig_propose)
            def propose_with_step0_check(*args, **kwargs):
                res = orig_propose(*args, **kwargs)
                if self.step0_preview is None and isinstance(res, tuple) and res and isinstance(res[0], dict):
                    proposal_dict = res[0]
                    installed = proposal_dict.get('installed') or {}
                    self.step0_preview = dict(
                        applied_length=proposal_dict.get('applied_length'),
                        changed_values=installed.get('changed_values', proposal_dict.get('changed_values')),
                        changed_tensors=installed.get('changed_tensors', proposal_dict.get('changed_tensors')),
                        before_objective=(proposal_dict.get('before') or {}).get('objective'),
                    )
                return res

            patches.append(patch.object(app, 'propose', propose_with_step0_check))

        with patches[0], patches[1]:
            if len(patches) == 3:
                with patches[2]:
                    yield
            else:
                yield
