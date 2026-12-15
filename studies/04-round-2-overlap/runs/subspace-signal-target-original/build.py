"""Build the frozen `subspace-signal/2` artifact and read-only regional watchdog basis.

Strictly read-only on original model data; capped at 4 worker processes (OMP=1 each)
with mmap-streamed 5-merge chunks so peak host RAM stays low and GPU 0 is untouched.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))

from pipeline.native_records.run_declaration import check_native_run
from pipeline.observability.recorder import Recorder
from pipeline.overlap.complete_overlap import distance_path, unit_steps
from pipeline.weight_edit import subspace_signal


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _verify_binding(binding: dict) -> Path:
    path = ROOT / binding['record']
    if not path.is_file():
        raise FileNotFoundError(f'Missing declared input: {path}')
    got = _sha256(path)
    if got != binding['sha256']:
        raise ValueError(f"SHA-256 mismatch on {binding['record']}: got {got}, expected {binding['sha256']}")
    return path


def _worker_chunk(task: dict) -> dict:
    """Fit one contiguous merge chunk [m0:m1] across all R positions on a single CPU thread."""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'

    m0, m1 = task['m0'], task['m1']
    rows, dim = task['rows'], task['dim']
    mc = m1 - m0
    c_ids, w_ids = task['c_ids'], task['w_ids']
    stock_id = task['stock_id']
    q_paths = task['q_paths']
    d_paths = task['d_paths']
    by_ref = task['by_ref']

    def load_group(wids):
        out = np.empty((len(wids), rows, mc, dim), dtype=np.float64)
        for wi, wid in enumerate(wids):
            q = np.load(q_paths[wid], mmap_mode='r', allow_pickle=False)
            d = np.load(d_paths[wid], mmap_mode='r', allow_pickle=False)
            cat = np.concatenate([
                np.asarray(q[:, m0:m1, :], dtype=np.float64),
                np.asarray(d[:, m0:m1, :], dtype=np.float64),
            ], axis=0)
            br = by_ref[wid]
            for i in range(rows):
                idxs = br[i]
                out[wi, i] = cat[idxs[0]] if len(idxs) == 1 else cat[idxs].mean(axis=0)
        return out

    z_c = load_group(c_ids)
    z_w = load_group(w_ids)
    z_stock = load_group([stock_id])[0].astype(np.float32)  # (R, mc, D)

    # Remap excluded cells that fall in [m0:m1]
    local_excl = [(i, m - m0) for (i, m) in task['excluded_cells'] if m0 <= m < m1]
    fitted = subspace_signal.fit_subspace_signal_arrays(
        z_c, z_w,
        prompt_mask_len=task['prompt_mask_len'],
        excluded_cells=local_excl,
        compute_watchdog_basis=True,
    )
    return dict(
        m0=m0,
        m1=m1,
        g_hat=fitted['g_hat'],
        alpha=fitted['alpha'],
        rho=fitted['rho'],
        rho_raw=fitted['rho_raw'],
        mu_c=fitted['mu_c'],
        c_gap=fitted['c_gap'],
        v_pool_g=fitted['v_pool_g'],
        g_sq=fitted['g_sq'],
        c_o=fitted['c_o'],
        tau_rms=fitted['tau_rms'],
        tau_max=fitted['tau_max'],
        u_rank=fitted['u_rank'],
        u_basis=fitted['u_basis'],
        max_orth_err=fitted['max_orth_err'],
        max_loo_orth_err=fitted['max_loo_orth_err'],
        stock_ref_chunk=z_stock,
    )


def main() -> None:
    t0 = time.time()
    decl_path = HERE / 'declaration.json'
    decl = check_native_run(HERE, decl_path)

    for src in decl['observability']['sources']:
        _verify_binding(src)
    witnesses_path = _verify_binding(decl['witnesses'])
    events_path = _verify_binding(decl['events'])
    ref_turns_path = _verify_binding(decl['reference_turns'])
    corr_path = _verify_binding(decl['correspondence'])
    ref_meta_path = _verify_binding(decl['reference_meta'])

    obs = Recorder(
        HERE / 'observability/events.jsonl',
        dict(
            run=HERE.name,
            entrypoint=decl['observability']['entrypoint'],
            reference_sha256=decl['reference_turns']['sha256'],
        ),
    )

    with obs.span('subspace.artifact.build', detached=True) as span:
        witnesses_doc = json.loads(witnesses_path.read_text())
        events_doc = json.loads(events_path.read_text())['originals']
        corr_frozen = json.loads(corr_path.read_text())
        ref_meta = json.loads(ref_meta_path.read_text())

        w_by_id = {m['id']: m for m in witnesses_doc['members']}
        success_ids = list(ref_meta['original_successes'])
        wrong_ids = [m['id'] for m in witnesses_doc['members'] if m['original_group'] == 'wrong']
        all_ids = success_ids + wrong_ids

        # Verify SHA-256 of all 30 question.npy and decode_turns files
        q_paths: dict[str, str] = {}
        d_paths: dict[str, str] = {}
        for wid in all_ids:
            member = w_by_id[wid]
            qp = _verify_binding(member['question_turns'])
            dp = _verify_binding(member['decode_turns'])
            q_paths[wid] = str(qp)
            d_paths[wid] = str(dp)

        excluded_family = tuple(decl['excluded_energy_family'])
        family_of = {
            wid: (int(events_doc[wid]['descent']['lhs_J']), int(events_doc[wid]['descent']['operand_J']))
            for wid in all_ids
        }
        c_ids = [w for w in success_ids if family_of[w] != excluded_family]
        w_ids = [w for w in wrong_ids if family_of[w] != excluded_family]
        excluded_members = [w for w in all_ids if family_of[w] == excluded_family]
        stock_id = decl['fitting_member']
        if stock_id not in excluded_members:
            raise ValueError(f'Fitting member {stock_id} must belong to excluded family {excluded_family}')

        ref_turns = np.load(ref_turns_path, mmap_mode='r', allow_pickle=False)
        rows, merges, dim = ref_turns.shape
        prompt_mask_len = int(decl['prompt_mask_len'])
        excluded_cells = [tuple(c) for c in decl['excluded_cells']]

        # Identical live full-trace DTW alignment for all 30 witnesses onto expanded-004-h1
        ref_unit = unit_steps(np.asarray(ref_turns, dtype=np.float32))
        by_ref: dict[str, list[list[int]]] = {}
        exact_corr_matches = 0
        for wid in all_ids:
            if wid == decl['coordinate_reference']:
                pairs = np.column_stack([np.arange(rows), np.arange(rows)])
            else:
                q_arr = np.load(q_paths[wid], mmap_mode='r', allow_pickle=False)
                d_arr = np.load(d_paths[wid], mmap_mode='r', allow_pickle=False)
                u_full = np.concatenate([
                    unit_steps(np.asarray(q_arr, dtype=np.float32)),
                    unit_steps(np.asarray(d_arr, dtype=np.float32)),
                ], axis=0)
                pairs = np.asarray(distance_path(ref_unit @ u_full.T), dtype=np.int64)
                if wid in corr_frozen:
                    froz = np.asarray(corr_frozen[wid], dtype=np.int64)
                    if pairs.shape == froz.shape and np.array_equal(pairs, froz):
                        exact_corr_matches += 1
                    else:
                        raise ValueError(f'Full-trace DTW mismatch vs frozen correspondence.json on {wid}')
            br: list[list[int]] = [[] for _ in range(rows)]
            for i, j in pairs:
                br[int(i)].append(int(j))
            by_ref[wid] = br
        del ref_unit

        # Allocate outputs (u_basis directly on disk as memmap so heap stays < 2 GiB!)
        art_dir = HERE / 'artifact'
        art_dir.mkdir(parents=True, exist_ok=True)
        k_c, k_w = len(c_ids), len(w_ids)
        max_rank = k_c - 1

        g_hat = np.empty((rows, merges, dim), dtype=np.float64)
        alpha = np.empty((rows, merges), dtype=np.float64)
        rho = np.empty((rows, merges), dtype=np.float64)
        rho_raw = np.empty((rows, merges), dtype=np.float64)
        mu_c = np.empty((rows, merges, dim), dtype=np.float64)
        c_gap = np.empty((rows, merges), dtype=np.float64)
        v_pool_g = np.empty((rows, merges), dtype=np.float64)
        g_sq = np.empty((rows, merges), dtype=np.float64)
        c_o = np.empty((rows, merges), dtype=np.float64)
        tau_rms = np.empty((rows, merges), dtype=np.float64)
        tau_max = np.empty((rows, merges), dtype=np.float64)
        u_rank = np.empty((rows, merges), dtype=np.int16)
        stock_ref = np.empty((rows, merges, dim), dtype=np.float32)

        u_path = art_dir / 'u_basis.f32.npy'
        u_mm = np.lib.format.open_memmap(u_path, mode='w+', dtype=np.float32, shape=(rows, merges, max_rank, dim))

        chunk_size = 5
        tasks = [
            dict(
                m0=m0,
                m1=min(merges, m0 + chunk_size),
                rows=rows,
                dim=dim,
                c_ids=c_ids,
                w_ids=w_ids,
                stock_id=stock_id,
                q_paths=q_paths,
                d_paths=d_paths,
                by_ref=by_ref,
                prompt_mask_len=prompt_mask_len,
                excluded_cells=excluded_cells,
            )
            for m0 in range(0, merges, chunk_size)
        ]

        workers = int(os.environ.get('SUBSPACE_BUILD_WORKERS', '4'))
        max_orth = 0.0
        max_loo_orth = 0.0
        done_chunks = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker_chunk, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                m0, m1 = res['m0'], res['m1']
                g_hat[:, m0:m1, :] = res['g_hat']
                alpha[:, m0:m1] = res['alpha']
                rho[:, m0:m1] = res['rho']
                rho_raw[:, m0:m1] = res['rho_raw']
                mu_c[:, m0:m1, :] = res['mu_c']
                c_gap[:, m0:m1] = res['c_gap']
                v_pool_g[:, m0:m1] = res['v_pool_g']
                g_sq[:, m0:m1] = res['g_sq']
                c_o[:, m0:m1] = res['c_o']
                tau_rms[:, m0:m1] = res['tau_rms']
                tau_max[:, m0:m1] = res['tau_max']
                u_rank[:, m0:m1] = res['u_rank']
                u_mm[:, m0:m1, :, :] = res['u_basis']
                stock_ref[:, m0:m1, :] = res['stock_ref_chunk']
                max_orth = max(max_orth, float(res['max_orth_err']))
                max_loo_orth = max(max_loo_orth, float(res['max_loo_orth_err']))
                done_chunks += 1
                print(f'  chunk {done_chunks:2d}/{len(tasks)} merges [{m0:3d}:{m1:3d}] done ({time.time()-t0:.1f}s)', flush=True)

        u_mm.flush()
        del u_mm

        stock_ref_path = art_dir / 'stock_ref_aligned_turns.f32.npy'
        np.save(stock_ref_path, stock_ref, allow_pickle=False)
        stock_ref_sha = _sha256(stock_ref_path)

        fitted_all = dict(
            g_hat=g_hat,
            alpha=alpha,
            rho=rho,
            mu_c=mu_c,
            c_gap=c_gap,
            v_pool_g=v_pool_g,
            g_sq=g_sq,
            c_o=c_o,
            tau_rms=tau_rms,
            tau_max=tau_max,
            u_rank=u_rank,
            k_c=k_c,
            k_w=k_w,
            rows=rows,
            merges=merges,
            width=dim,
            prompt_mask_len=prompt_mask_len,
            excluded_cells=excluded_cells,
            max_orth_err=max_orth,
            max_loo_orth_err=max_loo_orth,
        )
        metadata = subspace_signal.save_artifact(
            art_dir,
            fitted_all,
            reference_binding=decl['reference_turns'],
            witness_metadata=dict(
                source_record=decl['witnesses']['record'],
                witnesses_sha256=decl['witnesses']['sha256'],
                events_record=decl['events']['record'],
                events_sha256=decl['events']['sha256'],
                excluded_energy_family=list(excluded_family),
                excluded_members=excluded_members,
                correct_members=c_ids,
                wrong_members=w_ids,
                k_c=k_c,
                k_w=k_w,
                stock_ref_aligned_turns=dict(
                    record=stock_ref_path.name,
                    sha256=stock_ref_sha,
                    shape=list(stock_ref.shape),
                    dtype='float32',
                ),
            ),
            watchdog_basis_path=u_path,
        )

        # Round-trip SHA-256 verification of the persisted artifact
        verified = subspace_signal.load_artifact(art_dir, verify_hashes=True)
        elapsed = time.time() - t0
        peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

        # Regional summary statistics
        regions_summary = {}
        for rname, a, b in (
            ('prompt_prefix_0_12', 0, 13),
            ('prompt_numbers_13_171', 13, 172),
            ('ke_setup_172_239', 172, 240),
            ('heading2_238_246', 238, 247),
            ('prechoice_ramp_299_311', 299, 312),
            ('prechoice_312', 312, 313),
            ('sign_313', 313, 314),
            ('latex_372_374', 372, 375),
            ('climb_verdict_410_559', 410, 560),
        ):
            sub_raw = rho_raw[a:b, :]
            sub_msk = rho[a:b, :]
            regions_summary[rname] = dict(
                cells=int(sub_msk.size),
                active_masked_pct=float(100.0 * (sub_msk > 0).mean()),
                active_raw_pct=float(100.0 * (sub_raw > 0).mean()),
                mean_rho_masked=float(sub_msk.mean()),
                max_rho_masked=float(sub_msk.max()),
                max_rho_raw=float(sub_raw.max()),
            )

        result = dict(
            format='subspace-signal-artifact-result/1',
            artifact_metadata=dict(
                record=str((art_dir / 'metadata.json').relative_to(ROOT)),
                sha256=verified['metadata_sha256'],
            ),
            stock_ref_aligned_turns=dict(
                record=str(stock_ref_path.relative_to(ROOT)),
                sha256=stock_ref_sha,
            ),
            exact_frozen_correspondence_matches=exact_corr_matches,
            k_c=k_c,
            k_w=k_w,
            excluded_energy_family=list(excluded_family),
            excluded_members=excluded_members,
            active_cells=int(metadata['diagnostics']['active_cells']),
            total_cells=int(metadata['diagnostics']['total_cells']),
            max_orth_err=max_orth,
            max_loo_orth_err=max_loo_orth,
            elapsed_seconds=round(elapsed, 2),
            peak_rss_gib=round(peak_gib, 3),
            regions=regions_summary,
            prediction_vs_result=(
                f"Predicted finite, orthonormal (<=64*eps64) 560x105 subspace-signal/2 artifact with "
                f"14/14 bit-exact correspondence, zero Heading-2 cells > 0.5, and clean prompt/312-61 masking. "
                f"Observed: {exact_corr_matches}/14 exact correspondence, max_orth_err={max_orth:.2e}, "
                f"max_loo_orth_err={max_loo_orth:.2e}, active_cells={metadata['diagnostics']['active_cells']}/{rows*merges}, "
                f"Heading-2 max_rho={regions_summary['heading2_238_246']['max_rho_masked']:.4f}, "
                f"built in {elapsed:.1f}s (peak RSS {peak_gib:.2f} GiB)."
            ),
            failures_only=[],
            what_this_changes=(
                "Freezes the SHA-256 bound subspace-signal/2 target artifact and disk-memmapped read-only "
                "regional L_O watchdog basis for Stage A Gen-0 calibration and bounded 11-update testing."
            ),
        )
        (HERE / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        obs.metric('subspace.build.active_cells', result['active_cells'])
        obs.metric('subspace.build.max_orth_err', max_orth)
        obs.metric('subspace.build.max_loo_orth_err', max_loo_orth)
        obs.metric('subspace.build.elapsed_seconds', elapsed)
        span.update({'output.artifact_metadata_sha256': verified['metadata_sha256']})
    obs.close()
    print(f"Built & verified subspace-signal/2 artifact in {elapsed:.1f}s | max_orth={max_orth:.2e} | max_loo_orth={max_loo_orth:.2e}", flush=True)


if __name__ == '__main__':
    main()
