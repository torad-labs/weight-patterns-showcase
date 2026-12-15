"""The frozen Lean specification of computational training stays whole, proved, and kernel-clean.

`spec/lean/ComputationalTraining.lean` states, in exact rational arithmetic, what the active
solver (`pipeline/weight_edit/io_influence_path.py`) relies on:
  (a) MergeIO tangent-sphere orthogonality, regularized RMS radial response, adjoint exactness, weight pullback;
  (b) the unified reference-anchored loss, zero gradient at reference, and transposition symmetry;
  (c) coupled multi-trace Gauss-Newton self-healing and shared-drift visibility;
  (d) `combined_output_action` PSD, Kronecker preconditioner PD, Gauss-Newton PD/descent, and
      the stationary BF16 quantization energy `q_round`;
  (e) the non-cancelling per-answer LOO resolution gate and exact leave-one-out spread identities.

`check()` verifies three layers:
  1. Single-pass lexical scan (handling `--` line comments, nested `/- ... -/` block comments,
     and string literals so line-comment `/-` tricks cannot hide declarations): every theorem in
     `THEOREMS` is stated, no `import` is present, and no assumption/escape keyword appears.
  2. Compilation of the exact source under `lean` (exit 0, no diagnostics).
  3. In that same compiler invocation, kernel axiom audit via `#print axioms ComputationalTraining.<thm>` on every theorem in
     `THEOREMS`, permitting only Lean's standard logic axioms (`propext`, `Classical.choice`,
     `Quot.sound`) — rejecting `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`, or any
     user-introduced axiom regardless of surface syntax.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

SPEC = Path('spec/lean/ComputationalTraining.lean')

# Bind the reviewed definitions and statements, not just their names.
FROZEN_CODE_SHA256 = '7d220434ff0d75be6eb2fc9356cc96d67efa00d38cdd0c5f43553b664c51e8f7'

THEOREMS = (
    # (a) MergeIO tangent orthogonality, forward/adjoint exactness, and weight pullback
    'merge_tangent_orthogonal_to_unit', 'merge_adjoint_exact', 'weight_pullback_exact',
    'merge_weight_gradient_exact', 'adjoint_zero',
    # (b) unified reference-anchored loss: zero discrepancy, zero gradient, transposition symmetry
    'unifiedLoss_expansion', 'unified_zero_discrepancy', 'unified_zero_weight_gradient',
    'unified_label_free',
    # (c) coupled weight-space Gauss-Newton self-healing and visibility of shared drift
    'unified_positive_of_discrepancy', 'unified_restoring_force', 'unified_self_heals',
    'realizable_drift_has_nonzero_gradient', 'unified_shared_shift_expansion',
    'unified_sees_shared_drift', 'difference_blind_to_shared_drift',
    # (d) preconditioner PSD/PD, regularized Gauss-Newton PD/descent, and BF16 rounding energy
    'combined_output_psd', 'kronecker_preconditioner_pd', 'gn_quadratic_form',
    'gn_positive_definite', 'gn_step_strictly_downhill', 'gn_exact_step_model_decrease',
    'gn_quantization_excess_at_optimum',
    # (e) non-cancelling per-answer LOO resolution gate and leave-one-out identities
    'per_answer_signal_noncancelling', 'pooled_signed_error_cancels',
    'per_answer_loo_gate_rejects_cancelling_errors', 'leave_one_out_identity',
    'leave_one_out_spread',
    # (f) preconditioner solution-invariance and ridge-independent Kronecker reuse
    'pcg_preconditioner_downhill', 'gn_solution_preconditioner_invariant',
    'kronecker_ridge_reuse_pd',
    # (g) full-parameter harmony (no frozen participating weights, no separate protection)
    'frozen_subset_blocked_full_unlocks', 'full_parameter_harmony_min_norm',
    'wrong_only_unprotected_dynamics',
    # (h) coupled full-parameter VJP+JVP directional step, BF16 conservation & Block-Jacobi curvature
    'coupled_jvp_step_downhill', 'coupled_harmony_unfreezing_strict_slope',
    'error_feedback_bf16_conservation',
    'hutchinson_block_trace_identity', 'block_jacobi_reparameterization_invariant',
    # (i) layer-by-layer causal forward sweep with full-block scale-invariant Gauss-Newton harmony
    'causal_forward_sweep_eliminates_cross_layer_overshoot',
    'block_metric_gn_pd_and_descent',
    'block_metric_gn_reparameterization_invariant',
    'floored_block_metric_pd_and_ridge_lower_bound',
    # (j) spotless correct manifold (convex-hull) + clean-resolution-ball projection & Clean-Fisher Natural GN
    'convex_hull_projection_beats_centroid_and_discards_mode_collapse',
    'convex_hull_projection_zero_on_clean_manifold',
    'resolution_ball_residual_exact_equivalence',
    'manifold_tube_floored_gn_zero_inside_and_descent_outside',
    'clean_fisher_natural_gn_zero_gradient_and_descent',
)

FORBIDDEN = (
    'sorry', 'admit', 'axiom', 'opaque', 'partial', 'noncomputable',
    'native_decide', 'implemented_by', 'extern', 'unsafe',
    'sorryAx', 'ofReduceBool', 'trustCompiler',
)

ALLOWED_KERNEL_AXIOMS = frozenset({'propext', 'Classical.choice', 'Quot.sound'})


def _strip_comments(text: str) -> tuple[str, bool]:
    """Single-pass Lean 4 comment stripper handling `--`, nested `/- ... -/`, and strings.

    Returns `(stripped_code, unclosed_block_comment)`. Preserves newlines so line-anchored
    checks remain accurate, and replaces string contents so keywords in strings cannot spoof
    theorem declarations while comments cannot smuggle `/-` across `--` line comments.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ''
        if block_depth > 0:
            if ch == '/' and nxt == '-':
                block_depth += 1
                out.append('  ')
                i += 2
            elif ch == '-' and nxt == '/':
                block_depth -= 1
                out.append('  ')
                i += 2
            else:
                out.append('\n' if ch == '\n' else ' ')
                i += 1
            continue
        if ch == '-' and nxt == '-':
            i += 2
            while i < n and text[i] != '\n':
                i += 1
            continue
        if ch == '/' and nxt == '-':
            block_depth = 1
            out.append('  ')
            i += 2
            continue
        if ch == '"':
            out.append('""')
            i += 1
            while i < n:
                if text[i] == '\\' and i + 1 < n:
                    if text[i + 1] == '\n':
                        out.append('\n')
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    if text[i] == '\n':
                        out.append('\n')
                    i += 1
            continue
        out.append(ch)
        i += 1
    return ''.join(out), (block_depth > 0)


def lean_binary() -> str | None:
    found = shutil.which('lean')
    if found:
        return found
    candidate = Path.home() / '.elan/bin/lean'
    return str(candidate) if candidate.is_file() else None


def _verify_kernel_axioms(lean: str, raw_text: str, root: Path, problems: list[str]) -> bool:
    """Ask Lean's kernel for the transitive axiom set of every named theorem in `THEOREMS`."""
    probe_lines = [raw_text, '']
    for name in THEOREMS:
        probe_lines.append(f'#print axioms ComputationalTraining.{name}')
    fd, tmp_name = tempfile.mkstemp(prefix='lean_spec_axioms_', suffix='.lean')
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(probe_lines) + '\n')
        res = subprocess.run([lean, str(tmp_path)], capture_output=True, text=True, cwd=str(root))
    finally:
        tmp_path.unlink(missing_ok=True)

    stderr_clean = '\n'.join(
        ln for ln in res.stderr.splitlines()
        if not ln.strip().startswith('info: Version ') or ' of elan is available!' not in ln
    )
    combined = (res.stdout + '\n' + stderr_clean).strip()
    if res.returncode != 0:
        first = combined.splitlines()[0] if combined else f'exit {res.returncode}'
        problems.append(f'{SPEC}: does not check under {lean}: {first}')
        return False

    # Collapse wrapped `#print axioms` lines into one record per theorem.
    collapsed = re.sub(r'\n\s+', ' ', combined)
    seen: dict[str, set[str]] = {}
    for line in collapsed.splitlines():
        line = line.strip()
        if not line:
            continue
        m_none = re.match(r"^'ComputationalTraining\.([A-Za-z0-9_']+)' does not depend on any axioms$", line)
        if m_none:
            seen[m_none.group(1)] = set()
            continue
        m_ax = re.match(r"^'ComputationalTraining\.([A-Za-z0-9_']+)' depends on axioms:\s*\[([^\]]*)\]$", line)
        if m_ax:
            axs = {a.strip() for a in m_ax.group(2).split(',') if a.strip()}
            seen[m_ax.group(1)] = axs
            continue
        problems.append(f'{SPEC}: unexpected Lean output during axiom audit: {line}')
        return False

    ok = True
    for name in THEOREMS:
        if name not in seen:
            problems.append(f'{SPEC}: kernel axiom report missing for ComputationalTraining.{name}')
            ok = False
            continue
        disallowed = sorted(seen[name] - ALLOWED_KERNEL_AXIOMS)
        if disallowed:
            problems.append(
                f'{SPEC}: theorem {name} depends on disallowed kernel axioms {disallowed}'
            )
            ok = False
    return ok


def check(root, problems, *, compile_proofs: bool = True, require_lean: bool = True) -> str:
    """Append problems; return `'compiled'`, `'not_compiled_no_lean'`, `'not_compiled'`, or `'failed'`."""
    root_path = Path(root)
    path = root_path / SPEC
    if not path.is_file():
        problems.append(f'{SPEC}: frozen Lean specification is missing')
        return 'failed'
    raw_text = path.read_text(encoding='utf-8')
    code, unclosed = _strip_comments(raw_text)
    before = len(problems)
    if unclosed:
        problems.append(f'{SPEC}: unclosed `/- ... -/` block comment')
    if '«' in code or '»' in code:
        problems.append(f'{SPEC}: guillemet identifier escapes are forbidden')
    declared = set(re.findall(r'^\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_\'.]*)', code, flags=re.M))
    for name in THEOREMS:
        if name not in declared:
            problems.append(f'{SPEC}: theorem {name} is no longer stated')
    for word in FORBIDDEN:
        if re.search(rf'(?<![A-Za-z0-9_.]){word}(?![A-Za-z0-9_])', code):
            problems.append(f'{SPEC}: `{word}` assumes or escapes instead of proving')
    if re.search(r'^\s*import\s', code, flags=re.M):
        problems.append(f'{SPEC}: imports a library; the specification is core Lean only')
    if len(problems) > before:
        return 'failed'
    if not compile_proofs:
        return 'not_compiled'
    lean = lean_binary()
    if lean is None:
        if require_lean:
            problems.append(f'{SPEC}: `lean` compiler not found; cannot verify proofs')
            return 'failed'
        return 'not_compiled_no_lean'
    if not _verify_kernel_axioms(lean, raw_text, root_path, problems):
        return 'failed'
    if hashlib.sha256(' '.join(code.split()).encode()).hexdigest() != FROZEN_CODE_SHA256:
        problems.append(f'{SPEC}: compiled source differs from the frozen mathematical specification')
        return 'failed'
    return 'compiled'


if __name__ == '__main__':
    import sys
    repo_root = Path(__file__).resolve().parents[4]
    found: list[str] = []
    state = check(repo_root, found)
    for problem in found:
        print(problem)
    print(f'lean-spec: {state} ({len(THEOREMS)} named theorems)')
    sys.exit(1 if found else 0)
