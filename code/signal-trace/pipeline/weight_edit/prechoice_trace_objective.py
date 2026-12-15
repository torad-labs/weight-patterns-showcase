"""Corroborated pre-choice descent residual paired with whole-trace reference training.

Freezes the signed pre-choice FFN20 projection target (`descent-presign-witness-target`),
its unit axis (`axis-row312-merge61.npy`), its landmark operation matcher
(`matcher.py` + `downhill-matcher.json`), and its generation-0 dual-descent gradient
calibration (`gradient-calibration.json`).

The pre-choice term contributes to the differentiated objective only when both the
landmark stage matcher and the native whole-trace DTW correspondence agree on the
pre-choice event (`confirm_full_trace=True`). When unmatched or uncorroborated, the
gradient falls back cleanly to the whole-trace anchor while `CarriedLedger` continues to
charge the cell's last measured weighted loss in the monitored/stopping objective.
"""

from dataclasses import dataclass
import importlib.util
import math

import numpy as np
import torch

from pipeline.weight_edit import common_prefix_objective as prefix, final_experiment as baseline
from pipeline.weight_edit.turn_pair import turns

FORMAT = 'prechoice-trace-objective/1'
CALIBRATION_FORMAT = 'prechoice-gradient-calibration/1'

METRICS = {
    'weighted_loss': 'native.prechoice.weighted_loss',
    'corroborated': 'native.prechoice.corroborated',
    'carried_charge': 'native.prechoice.carried_charge',
    'carried_loss': 'native.prechoice.carried_loss',
}
OPTIONAL_METRICS = {
    'signed_error': 'native.prechoice.signed_error',
    'raw_squared_error': 'native.prechoice.raw_squared_error',
}
COMBINED_DIFF_METRIC = 'native.combined.differentiated_objective'
COMBINED_CARRIED_METRIC = 'native.combined.carried_objective'


def check_calibration(calibration_binding):
    """Validate a generation-0 dual-descent gradient calibration record."""
    record = baseline.read(prefix.checked(calibration_binding))
    if record.get('format') != CALIBRATION_FORMAT:
        raise ValueError(f'Expected a {CALIBRATION_FORMAT} calibration record')
    required_pos = ('g_trace_norm_sq', 'g_pre_norm_sq', 'lambda_pre', 'lambda_balanced')
    for key in required_pos:
        val = record.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
            raise ValueError(f'Calibration needs positive finite {key}, got {val!r}')
    inner = record.get('gradient_inner_product')
    cosine = record.get('gradient_cosine')
    if (not isinstance(inner, (int, float)) or isinstance(inner, bool) or not math.isfinite(inner)
            or not isinstance(cosine, (int, float)) or isinstance(cosine, bool) or not math.isfinite(cosine)):
        raise ValueError('Calibration requires finite gradient inner product and cosine')
    if not record.get('admissible') or abs(cosine) >= 1.0 - 1e-12:
        raise ValueError('Calibration is not admissible for simultaneous dual first-order descent')
    lam = float(record['lambda_pre'])
    g_tr_sq = float(record['g_trace_norm_sq'])
    g_pre_sq = float(record['g_pre_norm_sq'])
    denom = math.sqrt(g_tr_sq * g_pre_sq)
    if abs(inner) >= denom * (1.0 - 1e-12):
        raise ValueError('Calibration inner product is collinear with gradient norms')
    expected_cosine = inner / denom
    if not math.isclose(float(cosine), expected_cosine, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f'Calibration gradient_cosine ({cosine}) disagrees with inner / sqrt(||g_tr||^2 * ||g_pre||^2) '
            f'({expected_cosine})'
        )
    # Verify strict first-order descent on both components:
    #   <g_tr, g_tr + lam*g_pre> > 0  and  <g_pre, g_tr + lam*g_pre> > 0
    dot_tr = g_tr_sq + lam * inner
    dot_pre = inner + lam * g_pre_sq
    if dot_tr <= 0.0 or dot_pre <= 0.0:
        raise ValueError(
            f'lambda_pre={lam} lies outside the strict dual-descent cone '
            f'(dot_tr={dot_tr:.6e}, dot_pre={dot_pre:.6e})'
        )
    return record


def specification(binding, *, require_calibration=True):
    """Validate every SHA-256-bound component of a pre-choice trace objective policy."""
    spec = baseline.read(prefix.checked(binding))
    if spec.get('format') != FORMAT:
        raise ValueError(f'Expected a {FORMAT} policy')
    member = spec.get('member')
    if not isinstance(member, str) or not member or '/' in member or '\\' in member:
        raise ValueError('Pre-choice policy requires a valid member identifier')
    target_data = baseline.read(prefix.checked(spec['target']))
    axis_path = prefix.checked(spec['axis'])
    if target_data.get('axis', {}).get('sha256') != spec['axis']['sha256']:
        raise ValueError('Policy axis hash differs from the frozen witness target axis')
    ref_pos = spec.get('reference_position')
    merge = spec.get('merge')
    if (type(ref_pos) is not int or ref_pos != target_data.get('reference_position')
            or type(merge) is not int or merge != target_data.get('merge') or merge < 0):
        raise ValueError('Policy site differs from the frozen witness target reference_position/merge')
    matcher = spec.get('matcher') or {}
    prefix.checked(matcher['program'])
    matcher_policy = baseline.read(prefix.checked(matcher['policy']))
    stage = matcher.get('stage')
    if (not isinstance(stage, dict) or stage.get('phase') not in ('symbolic', 'numeric')
            or type(stage.get('offset')) is not int):
        raise ValueError('Matcher stage must declare phase ("symbolic" or "numeric") and integer offset')
    inputs = [binding, spec['target'], spec['axis'], matcher['policy']]
    for donor in matcher_policy.get('donors', ()):
        donor_binding = {k: donor['turns'][k] for k in ('record', 'sha256')}
        prefix.checked(donor_binding)
        inputs.append(donor_binding)
    calibration = None
    if require_calibration:
        if 'calibration' not in spec:
            raise ValueError('Training policy must bind a generation-0 gradient calibration record')
        calibration = check_calibration(spec['calibration'])
        inputs.append(spec['calibration'])
    elif 'calibration' in spec:
        calibration = check_calibration(spec['calibration'])
        inputs.append(spec['calibration'])
    for row in spec.get('inputs', ()):
        prefix.checked(row)
        inputs.append(row)
    axis = np.load(axis_path, allow_pickle=False)
    if (axis.ndim != 1 or not np.isfinite(axis).all()
            or not np.isclose(np.linalg.norm(axis.astype(np.float64)), 1.0,
                              rtol=8 * np.finfo(np.float32).eps, atol=0.0)):
        raise ValueError('Frozen pre-choice axis must be a finite 1D unit vector')
    unique_inputs = list({row['record']: row for row in inputs}.values())
    return spec, target_data, matcher_policy, calibration, unique_inputs


@dataclass(frozen=True)
class RegisteredPrechoice:
    member: str
    operation: str
    role: str
    reference_position: int
    merge: int
    event: int | None
    axis: torch.Tensor
    target_projection: float
    lambda_pre: float
    accepted: bool
    receipt: dict

    def residual(self, forward):
        """Differentiable scalar residual sqrt(lambda_pre) * (dot(turn, axis) - theta*), or None."""
        if not self.accepted or self.event is None:
            return None
        idx = torch.tensor([self.event], dtype=torch.int64, device=forward['incoming'][self.merge].device)
        picked = {
            key: [forward[key][self.merge].index_select(0, idx)]
            for key in ('incoming', 'merged')
        }
        [current] = turns(picked, expected_merges=1)
        axis = self.axis.to(device=current.device, dtype=current.dtype)
        projection = (current[0] * axis).sum()
        signed_error = projection - self.target_projection
        return signed_error * math.sqrt(self.lambda_pre)

    def raw_residual(self, forward):
        """Unweighted residual (dot(turn, axis) - theta*) for generation-0 gradient calibration."""
        if not self.accepted or self.event is None:
            return None
        idx = torch.tensor([self.event], dtype=torch.int64, device=forward['incoming'][self.merge].device)
        picked = {
            key: [forward[key][self.merge].index_select(0, idx)]
            for key in ('incoming', 'merged')
        }
        [current] = turns(picked, expected_merges=1)
        axis = self.axis.to(device=current.device, dtype=current.dtype)
        return (current[0] * axis).sum() - self.target_projection

    def measure(self, forward):
        if not self.accepted or self.event is None:
            return dict(
                member=self.member,
                operation=self.operation,
                role=self.role,
                reference_position=self.reference_position,
                merge=self.merge,
                event=None,
                corroborated=0,
                status='uncorroborated',
                lambda_pre=self.lambda_pre,
                target_projection=self.target_projection,
                projection=None,
                signed_error=None,
                raw_squared_error=None,
                weighted_loss=0.0,
                registration=self.receipt,
                cells=[],
            )
        raw = self.raw_residual(forward)
        signed = float(raw.detach())
        raw_sq = signed * signed
        weighted = self.lambda_pre * raw_sq
        cell = dict(
            member=self.member,
            operation=self.operation,
            role=self.role,
            source_event=self.reference_position,
            merge=self.merge,
            event=self.event,
            signed_error=signed,
            raw_squared_error=raw_sq,
            weighted_loss=weighted,
        )
        return dict(
            member=self.member,
            operation=self.operation,
            role=self.role,
            reference_position=self.reference_position,
            merge=self.merge,
            event=self.event,
            corroborated=1,
            status='corroborated',
            lambda_pre=self.lambda_pre,
            target_projection=self.target_projection,
            projection=signed + self.target_projection,
            signed_error=signed,
            raw_squared_error=raw_sq,
            weighted_loss=weighted,
            registration=self.receipt,
            cells=[cell],
        )


class Objective:
    """Frozen landmark-corroborated pre-choice descent objective."""

    def __init__(self, spec, target_data, matcher_policy, calibration=None, *, calibration_mode=False):
        if calibration is None and not calibration_mode:
            raise ValueError('Non-calibration execution requires a validated gradient calibration record')
        self.spec = spec
        self.member = spec['member']
        self.operation = spec.get('operation', 'downhill_prechoice')
        self.role = spec.get('role', 'failing')
        self.reference_position = int(spec['reference_position'])
        self.merge = int(spec['merge'])
        self.target_projection = float(target_data['absolute_turn_projection'])
        self.lambda_pre = 1.0 if calibration_mode else float(calibration['lambda_pre'])
        self.axis = torch.from_numpy(
            np.load(baseline.ROOT / spec['axis']['record'], allow_pickle=False).astype(np.float64)
        )
        self.width = int(self.axis.shape[0])
        self.matcher_policy = matcher_policy
        self.stage = dict(spec['matcher']['stage'])
        matcher_path = prefix.checked(spec['matcher']['program'])
        mod_spec = importlib.util.spec_from_file_location('prechoice_trace_matcher', matcher_path)
        if mod_spec is None or mod_spec.loader is None:
            raise ValueError('Cannot load bound landmark operation matcher')
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        self.matcher = module.Matcher.from_spec(matcher_policy, baseline.ROOT)

    @classmethod
    def from_binding(cls, binding, *, calibration_mode=False):
        spec, target_data, matcher_policy, calibration, _ = specification(
            binding, require_calibration=not calibration_mode
        )
        return cls(spec, target_data, matcher_policy, calibration, calibration_mode=calibration_mode)

    @torch.no_grad()
    def register(self, native, *, prompt_events, full_trace_pairs, precomputed_turns=None):
        """Register the generation, optionally reusing its full canonical CPU turns.

        The caller must keep those turns with the native acquisition they were
        computed from; matching shape alone does not establish correspondence.
        """
        incoming, merged = native['incoming'], native['merged']
        merges = len(incoming)
        if not 0 <= self.merge < merges or len(merged) != merges:
            raise ValueError('Current native acquisition differs from the frozen merge inventory')
        first = prompt_events - 1
        length = len(incoming[0])
        if not 0 <= first < length:
            raise ValueError('Prompt event offset exceeds native acquisition length')
        query = np.empty((length - first, merges, self.width), dtype=np.float32)
        if precomputed_turns is None:
            for m, (a, y) in enumerate(zip(incoming, merged, strict=True)):
                if tuple(a.shape) != (length, self.width) or a.shape != y.shape:
                    raise ValueError('Incomplete all-merge turn stream for pre-choice registration')
                [turn] = turns({'incoming': [a[first:]], 'merged': [y[first:]]}, expected_merges=1)
                query[:, m] = turn.float().numpy()
        else:
            if len(precomputed_turns) != merges:
                raise ValueError('Incomplete all-merge turn stream for pre-choice registration')
            for m, turn in enumerate(precomputed_turns):
                if tuple(turn.shape) != (length, self.width) or turn.device.type != 'cpu':
                    raise ValueError('Incomplete all-merge turn stream for pre-choice registration')
                query[:, m] = turn[first:].float().numpy()

        measured = self.matcher.register(query, self.matcher_policy)
        phase_events = []
        if measured['accepted']:
            [pair] = measured['pairs']
            phases = dict(zip(('symbolic', 'numeric'), pair, strict=True))
            offset_event = phases[self.stage['phase']] + self.stage['offset']
            if 0 <= offset_event < len(query):
                phase_events = [int(first + offset_event)]
            else:
                raise ValueError('Matched stage offset fell outside the native generation')

        pairs_arr = np.asarray(full_trace_pairs)
        mates = pairs_arr[pairs_arr[:, 0] == self.reference_position, 1].astype(int).tolist()
        agrees = len(mates) == 1 and mates[0] in phase_events
        event = mates[0] if agrees else None
        receipt = dict(
            phase_read=dict(first_query_event=first, stage=self.stage, **measured),
            reference_event=self.reference_position,
            merge=self.merge,
            full_trace_events=mates,
            phase_events=phase_events,
            accepted=agrees,
            target_projection=self.target_projection,
        )
        return RegisteredPrechoice(
            member=self.member,
            operation=self.operation,
            role=self.role,
            reference_position=self.reference_position,
            merge=self.merge,
            event=event,
            axis=self.axis,
            target_projection=self.target_projection,
            lambda_pre=self.lambda_pre,
            accepted=agrees,
            receipt=receipt,
        )
