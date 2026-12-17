"""AST-based Token-Purity & Anti-Drift Guard for active weight-patterns code.

Invoked automatically by `verify_round2.py` (pre-commit hook and every native run
launch via `run_declaration.py`) to structurally prevent post-compaction drift back
toward token/vocab/answer-text scoring, free-gen word-chasing, arbitrary pass count
caps (`max_passes`), or outdated Nov-17 single-pair DTW / monotonic alignment loops.

Design (zero exemptions — post-v7 strict enforcement):
1. All active computation-only modules (`io_influence_*.py` under `pipeline/weight_edit/`,
   excluding standalone historical `io_influence_eval_recovery.py`) AND every local
   `pipeline.*` module reachable transitively through their AST imports (including
   relative imports, package `__init__.py` modules, and `pipeline/research_guard/`
   modules, including `purity_guard.py` itself — with ONLY the string literal constants
   inside top-level `FORBIDDEN_STRING_SUBSTRINGS` exempted from self-matching)
   must have ZERO AST token-purity, pass-cap, DTW/alignment, or dynamic-import/code-exec violations.
2. Importing legacy `ladder.py`, `sent_overlap.py`, `trace_overlap.py`, `complete_overlap.py`,
   or any other alignment/DTW module, or using dynamic loaders (`importlib`, `runpy`, `imp`,
   `__import__`, `eval`, `exec`, `compile`) from active `io_influence_*.py` code (directly
   or transitively) is forbidden; pure numerical/capture/order helpers live in `io_influence_ops.py`.
3. Enforces the canonical anti-drift lock in `STATE.md` (<= 150 lines) and `AGENTS.md`,
   and SHA-256 immutability of spotless `Clean-60-v2` inputs + frozen baseline manifest.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Iterable

ACTIVE_DIR = Path('code/signal-trace/pipeline/weight_edit')
PIPELINE_ROOT = Path('code/signal-trace')

# Historical standalone files preserved only for completed-run reproducibility (never active runners)
HISTORICAL_EXEMPT_FILES = frozenset({
    'io_influence_eval_recovery.py',
})

FORBIDDEN_FUNC_DEFS = frozenset({
    '_read_gguf_vocab',
    '_parse_physics_answer',
    'evaluate_fresh_generation',
    'build_iterative_passes',
    'overlap_of',
    'distance_path',
})

FORBIDDEN_IMPORT_MODULES = frozenset({
    'ladder',
    'sent_overlap',
    'trace_overlap',
    'complete_overlap',
    'native_events',
    'vector_chance',
    'full_graph',
    'subspace_trace_driver',
})

FORBIDDEN_IMPORT_NAMES = frozenset({
    'distance_path',
    'overlap_of',
    'cross_entropy',
    'CrossEntropyLoss',
    'nll_loss',
    'NLLLoss',
    '_read_gguf_vocab',
    '_parse_physics_answer',
    'evaluate_fresh_generation',
    'build_iterative_passes',
})

FORBIDDEN_IDENTIFIERS = frozenset({
    'cross_entropy',
    'CrossEntropyLoss',
    'nll_loss',
    'NLLLoss',
    'overlap_of',
    'distance_path',
    '_read_gguf_vocab',
    '_parse_physics_answer',
    'evaluate_fresh_generation',
    'build_iterative_passes',
    'verdict_ok',
    'avail_ok',
    'req_ok',
    'complete_ok',
})

FORBIDDEN_STRING_SUBSTRINGS = (
    'tokenizer.ggml.tokens',
    '2026-11-17-final-experiment/run.py',
    'trace_approx_stage1',
    'monotone_j_nat',
    'stay_ceiling_full_horizon',
    'monotone_j_loc',
    'stay_ceiling_j_loc',
    'max_passes',
    'reached_max_passes',
)

FORBIDDEN_DYNAMIC_MODULES = frozenset({
    'importlib',
    'runpy',
    'imp',
})

FORBIDDEN_DYNAMIC_NAMES = frozenset({
    '__import__',
    'import_module',
    'spec_from_file_location',
    'exec_module',
    'find_spec',
    'load_source',
    'run_module',
    'run_path',
    'eval',
    'exec',
    'compile',
})

FORBIDDEN_DYNAMIC_ATTRS = frozenset({
    '__import__',
    'import_module',
    'spec_from_file_location',
    'exec_module',
    'find_spec',
    'load_source',
    'run_module',
    'run_path',
})

FORBIDDEN_BUILTINS_ATTRS = frozenset({
    '__import__',
    'eval',
    'exec',
    'compile',
})

CLEAN60_V2_IMMUTABLE_SHAS = {
    'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json':
        'd8373509e138c2cf6cdf1b0011c8c9d68acd1a462f64fff8572c6f0e885a142e',
    'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-observe-tokens.json':
        '37120cb82bde0d8e8a1544a576c9bbc5287b30d93852ee039e6002f0f407a1ff',
    'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-emergent-diagnostic.json':
        '5394a83bc617c823b0a06fe45d04501a57e69757e0ca0b8f1508f28d113aa8fa',
    'studies/04-round-2-overlap/inputs/clean-60-v2/background-anchor-8.json':
        'a194f1338950de80c43b4e0d2ad0f3ee29fae6bb07bae2a0411406d3f1b5ebeb',
    'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-half0-baseline-sha256.json':
        'c9009a10fd18d5e810671c50b3cdbec70c4324cc8b7658df1d4ba8aadaf0c1fe',
}

ACTIVE_MODULES = ('io_influence_*.py', 'harmony_*.py', 'layerwise_harmony_*.py',
                  'gemma4_trace_graph.py', 'postbank_*.py')

REQUIRED_CORE_MODULES = (
    'code/signal-trace/pipeline/weight_edit/postbank_receiver_hub.py',
    'code/signal-trace/pipeline/weight_edit/postbank_rotational_experiment.py',
    'code/signal-trace/pipeline/weight_edit/io_influence_path.py',
    'code/signal-trace/pipeline/weight_edit/io_influence_experiment.py',
    'code/signal-trace/pipeline/weight_edit/io_influence_ops.py',
)


def _file_sha256(path: Path) -> str:
    with path.open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Return AST node ids of module/class/function docstrings so explanatory prose is not flagged."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                ids.add(id(node.body[0].value))
    return ids


def _exempt_table_string_ids(tree: ast.AST, table_names: frozenset[str]) -> set[int]:
    """Return AST node ids ONLY of literal string constants inside named top-level pattern tables.

    Never exempts any function def, import, name, attribute, call, or executable string literal.
    """
    if not table_names or not isinstance(tree, ast.Module):
        return set()
    ids: set[int] = set()
    for stmt in tree.body:
        target_name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target_name = stmt.targets[0].id
            val_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            target_name = stmt.target.id
            val_node = stmt.value
        if target_name not in table_names or val_node is None:
            continue
        # Only exempt pure literal string entries of a tuple/list/set of constants (never calls or expressions).
        if isinstance(val_node, (ast.Tuple, ast.List, ast.Set)):
            for elt in val_node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    ids.add(id(elt))
    return ids


def scan_python_source(
    source: str,
    label: str,
    *,
    exempt_table_assignments: frozenset[str] = frozenset(),
) -> list[str]:
    """Return all AST token-purity, anti-drift, and dynamic-import violations found in Python source text."""
    violations: list[str] = []
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as err:
        return [f'{label}:{err.lineno}: syntax error ({err.msg})']

    doc_ids = _docstring_node_ids(tree)
    exempt_str_ids = _exempt_table_string_ids(tree, exempt_table_assignments)

    def _check_forbidden_substr(text: str, lineno: int, kind_label: str) -> None:
        low = text.lower()
        for needle in FORBIDDEN_STRING_SUBSTRINGS:
            if needle.lower() in low:
                violations.append(
                    f'{label}:{lineno}: forbidden legacy/pass-cap {kind_label} `{text}` containing `{needle}`'
                )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in FORBIDDEN_FUNC_DEFS:
                violations.append(
                    f'{label}:{node.lineno}: forbidden token/alignment/free-gen function def `{node.name}`'
                )
            _check_forbidden_substr(node.name, node.lineno, 'function def')
        elif isinstance(node, ast.ClassDef):
            _check_forbidden_substr(node.name, node.lineno, 'class def')
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = set(alias.name.split('.'))
                if parts & FORBIDDEN_DYNAMIC_MODULES:
                    violations.append(
                        f'{label}:{node.lineno}: forbidden dynamic import module `{alias.name}`'
                    )
                if parts & FORBIDDEN_IMPORT_MODULES:
                    violations.append(
                        f'{label}:{node.lineno}: forbidden legacy/alignment import `{alias.name}`'
                    )
                _check_forbidden_substr(alias.name, node.lineno, 'import')
                if alias.asname:
                    _check_forbidden_substr(alias.asname, node.lineno, 'import alias')
        elif isinstance(node, ast.ImportFrom):
            mod_parts = set((node.module or '').split('.'))
            if mod_parts & FORBIDDEN_DYNAMIC_MODULES:
                violations.append(
                    f'{label}:{node.lineno}: forbidden dynamic import from `{node.module}`'
                )
            if mod_parts & FORBIDDEN_IMPORT_MODULES:
                violations.append(
                    f'{label}:{node.lineno}: forbidden legacy/alignment import from `{node.module}`'
                )
            if node.module:
                _check_forbidden_substr(node.module, node.lineno, 'import module')
            for alias in node.names:
                if alias.name in FORBIDDEN_DYNAMIC_MODULES or alias.name in FORBIDDEN_DYNAMIC_ATTRS:
                    violations.append(
                        f'{label}:{node.lineno}: forbidden dynamic loader imported symbol `{alias.name}`'
                    )
                if alias.name in FORBIDDEN_IMPORT_NAMES or alias.name in FORBIDDEN_IMPORT_MODULES:
                    violations.append(
                        f'{label}:{node.lineno}: forbidden token/alignment imported symbol `{alias.name}`'
                    )
                _check_forbidden_substr(alias.name, node.lineno, 'imported symbol')
                if alias.asname:
                    _check_forbidden_substr(alias.asname, node.lineno, 'import alias')
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_DYNAMIC_NAMES:
                violations.append(
                    f'{label}:{node.lineno}: forbidden dynamic loader / code-exec identifier `{node.id}`'
                )
            if node.id in FORBIDDEN_IDENTIFIERS:
                violations.append(
                    f'{label}:{node.lineno}: forbidden token/alignment/free-gen identifier `{node.id}`'
                )
            _check_forbidden_substr(node.id, node.lineno, 'identifier')
        elif isinstance(node, ast.arg):
            if node.arg in FORBIDDEN_IDENTIFIERS:
                violations.append(
                    f'{label}:{node.lineno}: forbidden token/alignment/free-gen parameter `{node.arg}`'
                )
            _check_forbidden_substr(node.arg, node.lineno, 'parameter')
        elif isinstance(node, ast.keyword) and node.arg is not None:
            if node.arg in FORBIDDEN_IDENTIFIERS:
                violations.append(
                    f'{label}:{node.lineno}: forbidden token/alignment/free-gen keyword `{node.arg}`'
                )
            _check_forbidden_substr(node.arg, node.lineno, 'keyword')
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DYNAMIC_ATTRS:
                violations.append(
                    f'{label}:{node.lineno}: forbidden dynamic loader attribute `.{node.attr}`'
                )
            elif (
                node.attr in FORBIDDEN_BUILTINS_ATTRS
                and isinstance(node.value, ast.Name)
                and node.value.id in ('builtins', '__builtins__')
            ):
                violations.append(
                    f'{label}:{node.lineno}: forbidden dynamic builtins attribute `{node.value.id}.{node.attr}`'
                )
            if node.attr in FORBIDDEN_IDENTIFIERS:
                violations.append(
                    f'{label}:{node.lineno}: forbidden token/alignment/free-gen attribute `.{node.attr}`'
                )
            _check_forbidden_substr(node.attr, node.lineno, 'attribute')
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in doc_ids or id(node) in exempt_str_ids:
                continue
            low_val = node.value.lower()
            for needle in FORBIDDEN_STRING_SUBSTRINGS:
                if needle.lower() in low_val:
                    violations.append(
                        f'{label}:{node.lineno}: forbidden token/legacy/pass-cap string literal containing `{needle}`'
                    )

    return violations


def active_io_influence_modules(root: Path) -> list[Path]:
    """Discover all active non-test `io_influence_*.py`, `*harmony_*.py`, and `gemma4_trace_graph.py` modules."""
    folder = Path(root) / ACTIVE_DIR
    if not folder.is_dir():
        return []
    seen: set[Path] = set()
    out: list[Path] = []
    for pattern in ACTIVE_MODULES:
        for path in sorted(folder.glob(pattern)):
            if path.name in HISTORICAL_EXEMPT_FILES or path in seen:
                continue
            seen.add(path)
            out.append(path)
    return out


def _package_parts_of(pipe_base: Path, path: Path) -> list[str] | None:
    """Return dotted package parts for `path` under `pipe_base` (e.g. `['pipeline', 'weight_edit']`)."""
    try:
        rel = path.resolve().relative_to(pipe_base.resolve())
    except ValueError:
        return None
    parts = list(rel.parts)
    if not parts:
        return None
    # Strip filename (`foo.py` or `__init__.py`) to get enclosing package parts
    return parts[:-1]


def _resolve_module_files(pipe_base: Path, mod_name: str) -> list[Path]:
    """Resolve a dotted local `pipeline.*` module name to existing `.py` and package `__init__.py` files."""
    if not (mod_name == 'pipeline' or mod_name.startswith('pipeline.')):
        return []
    parts = mod_name.split('.')
    out: list[Path] = []
    # Include enclosing package `__init__.py` files that Python executes on import
    for depth in range(1, len(parts) + 1):
        init_f = (pipe_base / Path(*parts[:depth]) / '__init__.py').resolve()
        if init_f.is_file():
            out.append(init_f)
    py_f = (pipe_base / Path(*parts)).with_suffix('.py').resolve()
    if py_f.is_file():
        out.append(py_f)
    return out


def _direct_local_pipeline_imports(root: Path, path: Path) -> list[Path]:
    """Resolve all direct local `pipeline.*` AST imports (absolute + relative + package `__init__.py`)."""
    pipe_base = (Path(root) / PIPELINE_ROOT).resolve()
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    except (SyntaxError, OSError):
        return []

    pkg_parts = _package_parts_of(pipe_base, path)
    found: list[Path] = []
    seen: set[Path] = set()

    def _add_mod(mod_name: str) -> None:
        for cand_file in _resolve_module_files(pipe_base, mod_name):
            if cand_file not in seen and cand_file != path.resolve():
                seen.add(cand_file)
                found.append(cand_file)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add_mod(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base_mod: str | None = None
            if node.level and node.level > 0:
                if pkg_parts is not None and (node.level - 1) <= len(pkg_parts):
                    prefix = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                    if node.module:
                        base_mod = '.'.join(prefix + node.module.split('.'))
                    elif prefix:
                        base_mod = '.'.join(prefix)
            elif node.module:
                base_mod = node.module
            if base_mod:
                _add_mod(base_mod)
                for alias in node.names:
                    if alias.name != '*':
                        _add_mod(f'{base_mod}.{alias.name}')
    return found


def resolve_transitive_active_modules(root: Path, seeds: list[Path]) -> list[tuple[Path, list[str]]]:
    """Return every `(path, chain)` reachable from `seeds` via local `pipeline.*` imports (BFS)."""
    root = Path(root).resolve()
    visited: set[Path] = set()
    queue: list[tuple[Path, list[str]]] = []
    for s in seeds:
        rs = s.resolve()
        if rs not in visited:
            visited.add(rs)
            queue.append((rs, [str(rs.relative_to(root))]))
    result: list[tuple[Path, list[str]]] = []
    idx = 0
    while idx < len(queue):
        cur, chain = queue[idx]
        idx += 1
        result.append((cur, chain))
        for dep in _direct_local_pipeline_imports(root, cur):
            if dep not in visited:
                visited.add(dep)
                dep_rel = str(dep.relative_to(root)) if dep.is_relative_to(root) else str(dep)
                queue.append((dep, chain + [dep_rel]))
    return result


def check_active_modules(
    root: Path,
    problems: list[str],
    *,
    strict: bool = False,
    require_core: bool = False,
) -> None:
    """Enforce zero-exception AST token-purity on all active `io_influence_*.py` modules and their transitive `pipeline.*` imports."""
    _ = strict  # Strict and normal modes are identical: zero exemptions remain.
    root = Path(root).resolve()
    modules = active_io_influence_modules(root)
    if require_core:
        for req_rel in REQUIRED_CORE_MODULES:
            if not (root / req_rel).is_file():
                problems.append(f'{req_rel}: required active module missing')
    reachable = resolve_transitive_active_modules(root, modules)
    guard_self = (root / 'code/signal-trace/pipeline/research_guard/purity_guard.py').resolve()
    for path, chain in reachable:
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        exempt_tables = frozenset({'FORBIDDEN_STRING_SUBSTRINGS'}) if path.resolve() == guard_self else frozenset()
        hits = scan_python_source(path.read_text(encoding='utf-8'), rel, exempt_table_assignments=exempt_tables)
        if len(chain) > 1 and hits:
            via = ' -> '.join(chain)
            hits = [f'{h} (transitively imported via {via})' for h in hits]
        problems.extend(hits)


def check_anti_drift_locks(root: Path, problems: list[str]) -> None:
    """Verify STATE.md, AGENTS.md anti-drift locks and spotless Clean-60-v2 immutability."""
    root = Path(root).resolve()
    is_showcase_export = (
        (root / 'MANIFEST.sha256').is_file()
        and not (root / 'STATE.md').exists()
        and not (root / 'AGENTS.md').exists()
    )

    state_path = root / 'STATE.md'
    if not state_path.is_file():
        if not is_showcase_export:
            problems.append('STATE.md: missing repository state file')
    else:
        state_text = state_path.read_text(encoding='utf-8')
        line_count = len(state_text.splitlines())
        if line_count > 150:
            problems.append(f'STATE.md: {line_count} lines exceeds 150-line cap')
        for marker in (
            'Canonical Active Method & Anti-Drift Lock',
            'io-influence-path/6',
            'clean-60-v2',
            'wrong_trace_approximated_correct_trace',
        ):
            if marker not in state_text:
                problems.append(f'STATE.md: missing anti-drift lock marker `{marker}`')

    agents_path = root / 'AGENTS.md'
    if not agents_path.is_file():
        if not is_showcase_export:
            problems.append('AGENTS.md: missing repository rules file')
    else:
        agents_text = agents_path.read_text(encoding='utf-8')
        for marker in (
            'Anti-Drift & Token-Purity Lock',
            'purity_guard.py',
            'Four Research Constants',
            'wrong_trace_approximated_correct_trace',
        ):
            if marker not in agents_text:
                problems.append(f'AGENTS.md: missing anti-drift lock marker `{marker}`')

    audit_readme = root / 'records/development/2026-11-28-token-dependence-audit/README.md'
    if audit_readme.is_file():
        if 'PRIMARY REUSE!' in audit_readme.read_text(encoding='utf-8'):
            problems.append(
                'records/development/2026-11-28-token-dependence-audit/README.md: '
                'still contains contradictory Nov-17 "PRIMARY REUSE!" directive'
            )

    for rel, expected_sha in CLEAN60_V2_IMMUTABLE_SHAS.items():
        p = root / rel
        if not p.is_file():
            problems.append(f'{rel}: spotless Clean-60-v2 input missing')
        else:
            actual = _file_sha256(p)
            if actual != expected_sha:
                problems.append(
                    f'{rel}: spotless Clean-60-v2 SHA-256 mismatch (expected {expected_sha}, got {actual})'
                )


REPO_ROOT = Path(__file__).resolve().parents[4]


def check_all(root: Path, problems: list[str], *, strict: bool = False) -> None:
    root_resolved = Path(root).resolve()
    is_full_repo = root_resolved == REPO_ROOT or (root_resolved / 'STATE.md').exists()
    check_active_modules(root_resolved, problems, strict=strict, require_core=is_full_repo)
    if is_full_repo:
        check_anti_drift_locks(root_resolved, problems)


def main(argv: Iterable[str] | None = None) -> int:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    strict = '--strict' in args
    root = Path(__file__).resolve().parents[4]
    problems: list[str] = []
    check_all(root, problems, strict=strict)
    if problems:
        for p in problems:
            print('purity-guard:', p, file=sys.stderr)
        print(f'purity-guard: {len(problems)} violation(s) (strict={strict})', file=sys.stderr)
        return 1
    print('purity-guard: CLEAN — 0 violations, 0 exceptions (active + transitive pipeline imports verified)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
