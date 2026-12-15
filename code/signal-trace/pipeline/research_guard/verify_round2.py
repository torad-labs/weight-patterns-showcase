"""Round-two drift verifier. Exit 1 with every violation if the work leaves the method.

Run: python3 code/signal-trace/pipeline/research_guard/verify_round2.py
It runs in the pre-commit hook and before any native run. The invariants live in
studies/04-round-2-overlap/round-2-method.json.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_SCRIPT_PKG_ROOT = str(Path(__file__).resolve().parents[2])
if __name__ == '__main__':
    # Pin this script's own `code/signal-trace` root ahead of any inherited PYTHONPATH so
    # staged-index invocations never load helper modules from the working tree.
    sys.path.insert(0, _SCRIPT_PKG_ROOT)

try:                                # a member of the pipeline package, or a script beside its sibling
    from pipeline.research_guard import forbidden_bytes, input_archives, lean_spec, purity_guard, recorded_losses
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import forbidden_bytes
    import input_archives
    import lean_spec
    import purity_guard
    import recorded_losses

ROOT = Path(__file__).resolve().parents[4]
METHOD = ROOT / 'studies/04-round-2-overlap/round-2-method.json'
SELF = {Path(__file__).resolve(), METHOD.resolve()}
PARAMETER_FIELDS = ('measured_from', 'derivation', 'scales_with')
BULK_DATA_SUFFIXES = frozenset({
    '.bf16', '.bin', '.f32', '.gguf', '.jsonl', '.npy', '.npz', '.pt', '.safetensors', '.z',
})
RUN_METADATA_NAMES = frozenset({'declaration.json', 'result.json'})


def _resolve_repo_path(root_res, item):
    """Resolve a repository-relative path strictly inside `root_res`, or return None.

    Rejects absolute paths and any relative/symlink traversal that escapes `root_res`.
    """
    if not isinstance(item, str) or not item:
        return None
    rel = Path(item)
    if rel.is_absolute():
        return None
    resolved = (root_res / rel).resolve()
    if not resolved.is_relative_to(root_res):
        return None
    return resolved


def _resolve_live_bulk_path(data_res, item):
    """Resolve an untracked live bulk candidate strictly inside `data_res` with zero symlinks or reserved names.

    Walks every path component BEFORE resolving so neither a directly cited symlink file,
    an intermediate symlink directory, nor any `reserved` path component can satisfy live fallback.
    """
    if not isinstance(item, str) or not item:
        return None
    rel = Path(item)
    if rel.is_absolute() or '..' in rel.parts:
        return None
    cur = data_res
    for part in rel.parts:
        if 'reserved' in part.lower():
            return None
        cur = cur / part
        if cur.is_symlink():
            return None
    resolved = cur.resolve()
    if not resolved.is_relative_to(data_res):
        return None
    if any('reserved' in part.lower() for part in resolved.relative_to(data_res).parts):
        return None
    return resolved


def _is_permitted_live_bulk(live_path, allowed_roots, *, forbidden_roots=(), run_base=None, allow_bulk_dir=False):
    """Return True iff `live_path` is an existing bulk data artifact under an allowed live root.

    Metadata files (`.json`, `.md`, `.py`, `.log`, `declaration.json`, `result.json`, etc.)
    never qualify for live `data_root` fallback during staged-index verification.
    """
    if not live_path.exists():
        return False
    if any(live_path.is_relative_to(forb) for forb in forbidden_roots):
        return False
    if not any(live_path == allowed or live_path.is_relative_to(allowed) for allowed in allowed_roots):
        return False
    if live_path.is_file():
        return live_path.suffix.lower() in BULK_DATA_SUFFIXES and live_path.name not in RUN_METADATA_NAMES
    if allow_bulk_dir and live_path.is_dir():
        if run_base is not None and (live_path == run_base or live_path.parent == run_base):
            return False
        has_bulk = False
        for child in live_path.rglob('*'):
            if child.is_symlink() or any('reserved' in part.lower() for part in child.relative_to(live_path).parts):
                return False
            if child.name in RUN_METADATA_NAMES:
                return False
            if child.is_file() and child.suffix.lower() in BULK_DATA_SUFFIXES:
                has_bulk = True
        return has_bulk
    return False


def steps_of(declaration):
    value = (declaration or {}).get('method_step')
    values = value if isinstance(value, list) else [value]
    return {int(v) for v in values if str(v).isdigit()}


def load_runs(root, method):
    runs = {}
    base = root / method['runs_root']
    if not base.exists():
        return runs
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        declaration, result = folder / 'declaration.json', folder / 'result.json'
        runs[folder.name] = dict(
            folder=folder,
            declaration=json.loads(declaration.read_text()) if declaration.exists() else None,
            result=json.loads(result.read_text()) if result.exists() else None)
    return runs




def _ref_overlaps_any(item, targets):
    return isinstance(item, str) and bool(item) and any(_paths_overlap(item, t) for t in targets)


def check_run(root, name, run, runs, method, problems, archives=(), lost=None, data_root=None, only_refs=None):
    d, folder = run['declaration'], run['folder']
    if d is None:
        problems.append(f'{name}: no declaration.json (the run record is missing)')
        return
    if only_refs is None:
        for field in method['declaration_fields']:
            if not d.get(field):
                problems.append(f'{name}: declaration lacks {field}')
    steps = steps_of(d)
    if only_refs is None and (not steps or not steps <= set(range(1, 7))):
        problems.append(f'{name}: method_step must be among 1-6 (see round-2-method.json)')
    root_res = Path(root).resolve()
    data_res = Path(data_root).resolve() if data_root is not None else root_res
    shared = (root_res / method['read_only_inputs']).resolve()
    base = (root_res / method['runs_root']).resolve()
    model = method.get('read_only_model')
    data_shared = (data_res / method['read_only_inputs']).resolve()
    data_clean60 = (data_res / 'studies/04-round-2-overlap/inputs/clean-60-v2').resolve()
    data_base = (data_res / method['runs_root']).resolve()
    data_model = (data_res / model['path']).resolve() if model else None
    live_input_roots = (data_base, data_shared, data_model) if data_model else (data_base, data_shared)
    live_cited_roots = (data_base, data_model) if data_model else (data_base,)
    for item in d.get('inputs', []):
        if only_refs is not None and not _ref_overlaps_any(item, only_refs):
            continue
        if not isinstance(item, str) or not item:
            problems.append(f'{name}: input {item!r} is not a path')
            continue
        path = _resolve_repo_path(root_res, item)
        if path is None:
            problems.append(f'{name}: input {item} escapes repository root or is not a relative path')
            continue
        # A verified archive record may stand for a file that is not here (input_archives); where the input comes from is checked all the same.
        archived = input_archives.historical(root_res, path, archives)
        problems.extend(f'{name}: input {item}: {problem}' for problem in archived or [])
        # During staged-index verification, ONLY bulk binary/trace artifacts (or bulk data subdirs)
        # may fall back to `data_root`; every metadata file (`.json`, etc.) and `clean-60-v2/*` must be staged.
        if path.exists():
            exists_here = True
        elif data_res != root_res:
            live_input = _resolve_live_bulk_path(data_res, item)
            exists_here = bool(
                live_input and _is_permitted_live_bulk(
                    live_input,
                    live_input_roots,
                    forbidden_roots=(data_clean60,),
                    run_base=data_base,
                    allow_bulk_dir=True,
                )
            )
        else:
            exists_here = False
        # A recorded loss (recorded_losses) excuses the absence of that very path, to the declaration the list names for it as the bytes it
        # hashed, and nothing else: where the input comes from is checked below.
        if archived is None and not exists_here and not recorded_losses.declared(lost, item, name, folder / 'declaration.json'):
            problems.append(f'{name}: input {item} does not exist' + (recorded_losses.NOT_THIS_DECLARATION if item in (lost or {}) else ''))
        elif path == base:
            problems.append(f'{name}: input {item} is the whole runs folder, not a run or a file of one')
        elif path.is_relative_to(base):
            source = path.relative_to(base).parts[0]
            if source != name and source not in runs:
                problems.append(f'{name}: input {item} comes from {source}, which is not a run')
        elif model and path == (root_res / model['path']).resolve():
            if d.get('model_sha256') != model['sha256']:
                problems.append(f'{name}: reading the original model requires model_sha256 = {model["sha256"]}')
        elif not path.is_relative_to(shared):
            problems.append(f'{name}: input {item} is outside the read-only inputs, the original model and round-2 runs')
    if only_refs is None:
        for item in d.get('outputs', []):
            out_path = _resolve_repo_path(root_res, item)
            if out_path is None or not out_path.is_relative_to(folder.resolve()):
                problems.append(f'{name}: output {item} is outside its own folder')
    if steps & {5, 6}:
        target = d.get('target_source')
        if only_refs is None or _ref_overlaps_any(target, only_refs):
            path = _resolve_repo_path(root_res, target) if isinstance(target, str) and target else None      # a target that is no path is no target
            source = path.relative_to(base).parts[0] if path and path != base and path.is_relative_to(base) else None
            archived = input_archives.historical(root_res, path, archives) if path else None
            problems.extend(f'{name}: target_source {target}: {problem}' for problem in archived or [])
            if path is None:
                target_exists = False
            elif path.exists():
                target_exists = True
            elif data_res != root_res:
                live_target = _resolve_live_bulk_path(data_res, target)
                target_exists = bool(
                    live_target and _is_permitted_live_bulk(
                        live_target,
                        (data_base,),
                        forbidden_roots=(data_clean60,),
                        run_base=data_base,
                        allow_bulk_dir=False,
                    )
                )
            else:
                target_exists = False
            if path is None or (archived is None and not target_exists) or source not in runs \
                    or not ({3, 4} & steps_of(runs[source]['declaration'])):
                problems.append(f'{name}: edit steps need target_source inside a step-3/4 overlap run')
    for key, value in (d.get('parameters') or {}).items():
        if not isinstance(value, dict):
            if only_refs is None:
                problems.append(f'{name}: parameter {key} is a bare number; give {", ".join(PARAMETER_FIELDS)}')
            continue
        if only_refs is None:
            for field in PARAMETER_FIELDS:
                if not value.get(field):
                    problems.append(f'{name}: parameter {key} lacks {field}')
        cited = value.get('measured_from')
        if cited:
            if only_refs is not None and not _ref_overlaps_any(cited, only_refs):
                continue
            cited_path = _resolve_repo_path(root_res, cited)
            # In staged-index verification, EVERY metadata citation (including run declarations,
            # results, JSON records, reports, and code) MUST exist inside the staged snapshot;
            # only identified bulk binary/trace files under `runs_root` (or the pinned GGUF)
            # may fall back to `data_root`.
            if cited_path is None:
                cited_exists = False
            elif cited_path.exists():
                cited_exists = True
            elif data_res != root_res:
                live_cited = _resolve_live_bulk_path(data_res, cited)
                cited_exists = bool(
                    live_cited and _is_permitted_live_bulk(
                        live_cited,
                        live_cited_roots,
                        forbidden_roots=(data_clean60,),
                        run_base=data_base,
                        allow_bulk_dir=False,
                    )
                )
            else:
                cited_exists = False
            if not cited_exists:
                problems.append(f'{name}: parameter {key} cites a missing record {cited}')
    if only_refs is None and run['result'] is not None:
        for field in method['result_fields']:
            if field not in run['result']:
                problems.append(f'{name}: result.json lacks {field}')


def check_forbidden(root, method, problems):
    pattern = re.compile('|'.join(re.escape(s) for s in method['forbidden_references']))
    table = forbidden_bytes.needles(method['forbidden_references'])
    for place in (root / 'code/signal-trace/pipeline', root / method['runs_root']):
        if not place.exists():
            continue
        for path in place.rglob('*'):
            if not path.is_file() or path.suffix not in {'.py', '.json', '.md'} or path.resolve() in SELF:
                continue
            if path.stat().st_size > 2_000_000:
                continue
            if table is not None and forbidden_bytes.without_a_reference(path.read_bytes(), table):
                continue
            hit = pattern.search(path.read_text(errors='ignore'))
            if hit:
                problems.append(f'{path.relative_to(root)}: references deleted first-attempt work ({hit.group()})')


def check_status_page(root, method, runs, problems):
    page = (root / method['status_page']).read_text()
    # Run IDs allow internal dots, underscores and hyphens. A retry cannot
    # stand in for the shorter parent, even inside a Markdown path.
    mentions = set(re.findall(r'[\w-]+(?:\.[\w-]+)*', page))
    for name in runs:
        if name not in mentions:
            problems.append(f'{method["status_page"]}: does not mention run {name}; update the status page')


def verify(root=ROOT, data_root=None):
    root = Path(root).resolve()
    data_root = Path(data_root).resolve() if data_root is not None else root
    method = json.loads((root / 'studies/04-round-2-overlap/round-2-method.json').read_text())
    problems = []
    runs = load_runs(root, method)
    lost, unlisted = recorded_losses.load(root, method)
    problems.extend(unlisted)
    archives, unsound = input_archives.load(root, method, runs, lost)
    problems.extend(unsound)
    for name, run in runs.items():
        check_run(root, name, run, runs, method, problems, archives, lost, data_root=data_root)
    check_forbidden(root, method, problems)
    check_status_page(root, method, runs, problems)
    purity_guard.check_all(root, problems)
    lean_spec.check(root, problems)
    return problems


def _declaration_refs(declaration):
    """Return every repository-relative reference string in `inputs`, `target_source`, and `parameters[*].measured_from`."""
    if not isinstance(declaration, dict):
        return []
    refs = []
    raw_inputs = declaration.get('inputs')
    if isinstance(raw_inputs, list):
        refs.extend(x for x in raw_inputs if isinstance(x, str) and x)
    raw_target = declaration.get('target_source')
    if isinstance(raw_target, str) and raw_target:
        refs.append(raw_target)
    raw_params = declaration.get('parameters')
    if isinstance(raw_params, dict):
        for val in raw_params.values():
            if isinstance(val, dict) and isinstance(val.get('measured_from'), str) and val['measured_from']:
                refs.append(val['measured_from'])
    return refs


def _paths_overlap(a, b):
    na = a.strip().rstrip('/')
    nb = b.strip().rstrip('/')
    if not na or not nb:
        return False
    return na == nb or na.startswith(nb + '/') or nb.startswith(na + '/')


def _read_archive_input_from_json_bytes(raw):
    try:
        doc = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
    if isinstance(doc, dict) and isinstance(doc.get('input'), str) and doc['input']:
        return doc['input']
    return None


def _read_archive_input_from_git_head(repo_root, rel_path):
    """Read an archive record's `input` strictly from Git `HEAD` (never from the working tree)."""
    if repo_root is None or not _is_safe_index_rel(rel_path):
        return None
    repo_res = Path(repo_root).resolve()
    if not (repo_res / '.git').exists():
        return None
    proc = subprocess.run(
        ['git', 'show', f'HEAD:{rel_path}'],
        cwd=repo_res,
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    return _read_archive_input_from_json_bytes(proc.stdout)


def _changed_archive_inputs(norm_changed, stage_root=None, repo_root=None, head_root=None):
    archive_inputs = []
    seen_arch_in = set()
    reg_prefix = input_archives.REGISTRY.rstrip('/') + '/'
    stage_res = Path(stage_root).resolve() if stage_root is not None else None
    head_res = Path(head_root).resolve() if head_root is not None else None
    for cp in norm_changed:
        if cp.startswith(reg_prefix) and cp.endswith('.json'):
            # 1) New/current staged mapping from `stage_root` (Git index)
            if stage_res is not None and (stage_res / cp).is_file():
                try:
                    new_in = _read_archive_input_from_json_bytes((stage_res / cp).read_bytes())
                except OSError:
                    new_in = None
                if new_in and new_in not in seen_arch_in:
                    seen_arch_in.add(new_in)
                    archive_inputs.append(new_in)
            # 2) Previous commit mapping strictly from Git `HEAD` (or `head_root` in non-git tests),
            #    NEVER from the working tree.
            old_in = None
            if head_res is not None and (head_res / cp).is_file():
                try:
                    old_in = _read_archive_input_from_json_bytes((head_res / cp).read_bytes())
                except OSError:
                    old_in = None
            elif repo_root is not None:
                old_in = _read_archive_input_from_git_head(repo_root, cp)
            if old_in and old_in not in seen_arch_in:
                seen_arch_in.add(old_in)
                archive_inputs.append(old_in)
    return archive_inputs


def affected_staged_runs(staged_runs, changed_paths, method, stage_root=None, repo_root=None, head_root=None):
    """Return sorted run names in `staged_runs` affected by any path in `changed_paths`.

    Determined strictly from Git (`stage_root` for the staged index and Git `HEAD` via
    `repo_root` — or `head_root` in synthetic tests — for previous commit mappings on
    deletions, edits, and renames; NEVER reads the working tree).

    A staged run is affected if:
      1. A changed path lies inside `<runs_root>/<run>/`, OR
      2. Any declared `inputs`, `target_source`, or `parameters[*].measured_from` path overlaps
         any changed path (even when the run's own declaration did not change), OR
      3. A changed, deleted, or renamed archive record under `input-archives/` covered (in `HEAD`)
         or covers (in `stage_root`) a path overlapping the run's declared references.
    """
    if changed_paths is None:
        return sorted(staged_runs)
    norm_changed = [p.strip().rstrip('/') for p in changed_paths if isinstance(p, str) and p.strip()]
    if not norm_changed:
        return []

    runs_rel = method['runs_root'].rstrip('/')
    archive_inputs = _changed_archive_inputs(
        norm_changed, stage_root=stage_root, repo_root=repo_root, head_root=head_root,
    )

    affected = set()
    for name, run in staged_runs.items():
        run_prefix = f'{runs_rel}/{name}'
        if any(cp == run_prefix or cp.startswith(run_prefix + '/') for cp in norm_changed):
            affected.add(name)
            continue
        refs = _declaration_refs(run.get('declaration'))
        if any(_paths_overlap(ref, cp) for ref in refs for cp in norm_changed):
            affected.add(name)
            continue
        if archive_inputs and any(_paths_overlap(ref, ai) for ref in refs for ai in archive_inputs):
            affected.add(name)
    return sorted(affected)


def _archive_name_from_problem(problem):
    prefix = 'input archive '
    if not problem.startswith(prefix):
        return None
    rest = problem[len(prefix):]
    return rest.split(':', 1)[0].strip() or None


def verify_staged_index(stage_root, data_root=ROOT, changed_runs=None, changed_paths=None, head_root=None):
    """Verify an exported Git index snapshot (`stage_root`) without reading working-tree code or metadata.

    Checks strictly against `stage_root`:
      1. `recorded_losses.load(stage_root, method, disk_root=data_root)` — reads loss metadata
         strictly from `stage_root` and reports every `unlisted` violation (zero discarded errors).
      2. `input_archives.load(stage_root, method, staged_runs, lost)` — reads archive metadata
         strictly from `stage_root` (NEVER working-tree archive JSONs), always reporting global
         registry/exclusion errors plus any unsound record touched in `changed_paths` or covering
         any checked ref (or all unsound records when neither `changed_runs` nor `changed_paths`
         filters the staged check).
      3. Full `check_run` for every directly changed run (`changed_runs` or changed path inside
         `<runs_root>/<run>/`), and reference-scoped `check_run` on every unchanged run whose
         declared `inputs`/`target_source`/`measured_from` overlaps `changed_paths` or a changed/
         deleted archive's `input` (so editing `STATE.md` re-verifies every `STATE.md` citation
         without falsely rejecting untouched `.gitignore`d / restored historical run artifacts).
      4. `check_forbidden`, `check_status_page`, and `purity_guard.check_all(..., strict=True)`.
    """
    stage_res = Path(stage_root).resolve()
    data_res = Path(data_root).resolve()
    method = json.loads((stage_res / 'studies/04-round-2-overlap/round-2-method.json').read_text())
    problems = []
    staged_runs = load_runs(stage_res, method)

    # Read recorded_losses and input_archives metadata STRICTLY from stage_res (never live working tree).
    lost, unlisted = recorded_losses.load(stage_res, method, disk_root=data_res)
    problems.extend(unlisted)
    archives, unsound = input_archives.load(stage_res, method, staged_runs, lost)

    runs_rel = method['runs_root'].rstrip('/')
    norm_changed = [
        p.strip().rstrip('/') for p in (changed_paths or ()) if isinstance(p, str) and p.strip()
    ]
    archive_inputs = (
        _changed_archive_inputs(
            norm_changed, stage_root=stage_res, repo_root=data_res, head_root=head_root,
        )
        if changed_paths is not None else []
    )
    ref_targets = tuple(norm_changed) + tuple(archive_inputs)

    if changed_runs is None and changed_paths is None:
        direct_runs = set(staged_runs)
        ref_only_runs = set()
    else:
        direct_runs = set()
        if changed_runs is not None:
            direct_runs.update(set(changed_runs) & set(staged_runs))
        for name in staged_runs:
            run_prefix = f'{runs_rel}/{name}'
            if any(cp == run_prefix or cp.startswith(run_prefix + '/') for cp in norm_changed):
                direct_runs.add(name)
        affected_all = (
            set(
                affected_staged_runs(
                    staged_runs, changed_paths, method,
                    stage_root=stage_res, repo_root=data_res, head_root=head_root,
                )
            )
            if changed_paths is not None else set()
        )
        ref_only_runs = (affected_all & set(staged_runs)) - direct_runs

    reg_prefix = input_archives.REGISTRY.rstrip('/') + '/'
    changed_archive_names = {
        Path(cp).name
        for cp in norm_changed
        if cp.startswith(reg_prefix) and cp.endswith('.json')
    }
    checked_run_refs = [
        ref for name in sorted(direct_runs) for ref in _declaration_refs(staged_runs[name].get('declaration'))
    ]
    for name in sorted(ref_only_runs):
        for ref in _declaration_refs(staged_runs[name].get('declaration')):
            if _ref_overlaps_any(ref, ref_targets):
                checked_run_refs.append(ref)

    report_all_unsound = (changed_runs is None and changed_paths is None)
    for prob in unsound:
        if report_all_unsound or prob.startswith('input archives:'):
            problems.append(prob)
            continue
        aname = _archive_name_from_problem(prob)
        if aname is None:
            problems.append(prob)
            continue
        if aname in changed_archive_names:
            problems.append(prob)
            continue
        # Also surface any unsound staged archive record whose declared `input` overlaps a checked ref!
        rec_file = stage_res / input_archives.REGISTRY / aname
        if rec_file.is_file() and checked_run_refs:
            try:
                rec_doc = json.loads(rec_file.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                rec_doc = None
            rec_in = rec_doc.get('input') if isinstance(rec_doc, dict) else None
            if isinstance(rec_in, str) and any(_paths_overlap(ref, rec_in) for ref in checked_run_refs):
                problems.append(prob)

    for name in sorted(direct_runs):
        check_run(stage_res, name, staged_runs[name], staged_runs, method, problems, archives, lost, data_root=data_res)
    for name in sorted(ref_only_runs):
        check_run(
            stage_res, name, staged_runs[name], staged_runs, method, problems, archives, lost,
            data_root=data_res, only_refs=ref_targets,
        )
    check_forbidden(stage_res, method, problems)
    check_status_page(stage_res, method, staged_runs, problems)
    purity_guard.check_all(stage_res, problems, strict=True)
    lean_spec.check(stage_res, problems)
    return problems


def _is_safe_index_rel(path_str):
    if not isinstance(path_str, str) or not path_str:
        return False
    rel = Path(path_str)
    if rel.is_absolute() or '..' in rel.parts:
        return False
    return not any('reserved' in part.lower() for part in rel.parts)


def export_changed_run_indexed_refs(stage_root, repo_root, changed_runs):
    """Export non-sealed Git-indexed `inputs`, `target_source`, and `measured_from` refs of `changed_runs`.

    Reads each run's staged `declaration.json` inside `stage_root`, queries `git ls-files -z` in
    `repo_root`, filters EVERY indexed entry against `reserved` before `git checkout-index`, and
    also exports indexed symlink targets resolving inside `stage_root`.
    """
    stage_res = Path(stage_root).resolve()
    repo_res = Path(repo_root).resolve()
    method = json.loads((stage_res / 'studies/04-round-2-overlap/round-2-method.json').read_text())
    runs_rel = method['runs_root']

    refs = [lean_spec.SPEC.as_posix(), 'lean-toolchain']
    seen_refs = set(refs)
    rec_loss_path = (method.get('recorded_losses') or {}).get('record')
    if _is_safe_index_rel(rec_loss_path):
        seen_refs.add(rec_loss_path)
        refs.append(rec_loss_path)
    # Export tracked non-sealed sources/evidence named by staged parameter-source refinements
    # so `input_archives.kept_local` evaluates staged refinements identically to the live repo.
    ps_dir = stage_res / input_archives.REGISTRY / 'parameter-sources'
    if ps_dir.is_dir():
        for ps_file in sorted(ps_dir.glob('*.json')):
            try:
                ps_doc = json.loads(ps_file.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            if not isinstance(ps_doc, dict):
                continue
            for field in ('sources', 'evidence'):
                mapping = ps_doc.get(field)
                if isinstance(mapping, dict):
                    for c in mapping.keys():
                        if _is_safe_index_rel(c) and c not in seen_refs:
                            seen_refs.add(c)
                            refs.append(c)
    for run_name in changed_runs or ():
        if not run_name:
            continue
        decl = stage_res / runs_rel / run_name / 'declaration.json'
        if not decl.is_file():
            continue
        doc = json.loads(decl.read_text(encoding='utf-8'))
        candidates = []
        raw_inputs = doc.get('inputs')
        if isinstance(raw_inputs, list):
            candidates.extend(x for x in raw_inputs if isinstance(x, str))
        raw_target = doc.get('target_source')
        if isinstance(raw_target, str):
            candidates.append(raw_target)
        raw_params = doc.get('parameters')
        if isinstance(raw_params, dict):
            for val in raw_params.values():
                if isinstance(val, dict) and isinstance(val.get('measured_from'), str):
                    candidates.append(val['measured_from'])
        for c in candidates:
            if _is_safe_index_rel(c) and c not in seen_refs:
                seen_refs.add(c)
                refs.append(c)

    def _checkout_safe(paths):
        if not paths:
            return []
        raw = subprocess.check_output(['git', 'ls-files', '-z', '--', *paths], cwd=repo_res)
        safe_files = []
        seen = set()
        for entry in raw.split(b'\0'):
            if not entry:
                continue
            rel = entry.decode('utf-8')
            if _is_safe_index_rel(rel) and rel not in seen:
                seen.add(rel)
                safe_files.append(rel)
        if safe_files:
            payload = b'\0'.join(s.encode('utf-8') for s in safe_files) + b'\0'
            subprocess.run(
                ['git', 'checkout-index', '-f', '--stdin', '-z', f'--prefix={stage_res}/'],
                cwd=repo_res,
                input=payload,
                check=True,
            )
        return safe_files

    exported = _checkout_safe(refs)
    frontier = list(exported)
    visited = set(exported)
    for _ in range(4):
        targets = []
        for rel in frontier:
            p = stage_res / rel
            if p.is_symlink():
                resolved = (p.parent / os.readlink(p)).resolve()
                if resolved.is_relative_to(stage_res):
                    t_rel = resolved.relative_to(stage_res).as_posix()
                    if _is_safe_index_rel(t_rel) and t_rel not in visited:
                        visited.add(t_rel)
                        targets.append(t_rel)
        if not targets:
            break
        frontier = _checkout_safe(targets)
        exported.extend(frontier)
    return exported


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Round-two drift verifier.')
    parser.add_argument('--root', type=Path, default=ROOT, help='Repository root to verify.')
    parser.add_argument('--staged-root', type=Path, default=None, help='Exported Git index root for staged-snapshot verification.')
    parser.add_argument(
        '--data-root', type=Path, default=None,
        help='Optional checkout root for untracked read-only bulk data existence checks only.',
    )
    parser.add_argument('--changed-run', action='append', default=None, help='Staged run folder name(s) to check via check_run.')
    parser.add_argument(
        '--changed-paths-file', type=Path, default=None,
        help='Optional newline-delimited list of all staged paths so unchanged declarations referencing changed files are also checked.',
    )
    parser.add_argument(
        '--export-changed-refs', action='store_true',
        help='Export non-sealed Git-indexed inputs/target_source/measured_from refs of affected runs into --staged-root before verifying.',
    )
    args = parser.parse_args(argv)
    if args.staged_root is not None:
        changed_paths = None
        if args.changed_paths_file is not None:
            raw_lines = args.changed_paths_file.read_text(encoding='utf-8').splitlines()
            changed_paths = [ln.strip() for ln in raw_lines if ln.strip()]
        eff_runs = args.changed_run
        if changed_paths is not None:
            stage_res = args.staged_root.resolve()
            method = json.loads((stage_res / 'studies/04-round-2-overlap/round-2-method.json').read_text())
            staged_runs = load_runs(stage_res, method)
            affected = set(
                affected_staged_runs(
                    staged_runs, changed_paths, method,
                    stage_root=stage_res, repo_root=args.data_root or ROOT,
                )
            )
            if eff_runs:
                affected.update(r for r in eff_runs if r)
            eff_runs = sorted(affected)
        if args.export_changed_refs:
            export_changed_run_indexed_refs(args.staged_root, args.data_root or ROOT, eff_runs)
        problems = verify_staged_index(
            args.staged_root,
            data_root=args.data_root or ROOT,
            changed_runs=args.changed_run,
            changed_paths=changed_paths,
        )
    else:
        problems = verify(args.root, data_root=args.data_root)
    for p in problems:
        print('round-2 drift:', p, file=sys.stderr)
    if problems:
        print(f'round-2 drift: {len(problems)} violation(s). Read ROUND-2.md and round-2-method.json.', file=sys.stderr)
        sys.exit(1)
    print('round-2 verifier: no drift')


if __name__ == '__main__':
    main()
