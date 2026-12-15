"""Read-only native 60 Clean-60-v2 + 30 ordinary question evaluation on v2 Step 3.

Because CloudRift RTX 5090 box 98c59ed4 was destroyed after syncing pass-3 JSON records
(only 8 matrices changed between local pass-2/model.gguf and Step 3, all <= 0.0072% dW/W),
this script deterministically reconstructs Step 3's exact 8 written matrices
(5a, 8a, 12f, 13a, 24a, 25f, 31f, 34f) on top of local pass-2/model.gguf at their exact
recorded ridge_exp from pass-3/edit.json on local RTX 5080 GPU 0, runs greedy native
generation on all 60 Clean-60-v2 prompts + 30 ordinary/general prompts, compares against
Stock & Step 1, saves the responses, and cleans up the temporary 8.7 GB GGUF in finally:.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))
sys.path.insert(0, str(ROOT / 'records/development/2026-11-30-v2-pass1-fresh-and-spillover'))

from pipeline.weight_edit.a2 import save
from pipeline.weight_edit import io_influence_path as core
from pipeline.weight_edit import io_influence_experiment as exp
import eval_v2_pass1 as p1eval

OUT = Path(__file__).resolve().parent
RUN = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-clean60-unified-revision-v2'
P1_OUT = ROOT / 'records/development/2026-11-30-v2-pass1-fresh-and-spillover'


def now_ct() -> str:
    return datetime.now(ZoneInfo('America/Chicago')).isoformat()


def reconstruct_step3_model(dst_model: Path) -> dict:
    """Reconstruct Step 3's 8 written matrices on top of local pass-2/model.gguf."""
    t_all = time.monotonic()
    decl = json.loads((RUN / 'declaration.json').read_text())
    rule = decl['rule']
    params = decl['parameters']
    p2_model = RUN / 'pass-2/model.gguf'
    p2_jloc = json.loads((RUN / 'pass-2/half0-jloc.json').read_text())
    p3_edit = json.loads((RUN / 'pass-3/edit.json').read_text())

    written_specs = {m['matrix']: m for m in p3_edit['matrices'] if m.get('written')}
    print(f'[1/3] Reconstructing Step 3 ({len(written_specs)} written matrices) from pass-2/model.gguf...', flush=True)
    exp._copy_and_verify_model_gguf(p2_model, dst_model, p2_jloc['model_sha256'], label='pass-2 -> step3 recon')

    members, index = exp.load_cohort(decl)
    fit_members, _ = exp.split_halves(members)
    tensors = json.loads(exp.TENSORS.read_text())
    order = list(exp.matrices(index['layers']))

    objective_mode = str(rule['objective_mode'])
    localized_stay_terms = bool(rule.get('localized_stay_terms', True))
    localized_unshrunk_donor = bool(rule.get('localized_unshrunk_donor', False))
    localized_live_differential = bool(rule.get('localized_live_differential', False))
    exclude_first_turn = bool(rule.get('exclude_first_merge_turn', True))
    step_scale = float((params.get('step_scale') or {}).get('value', 1.0))

    stock_baseline_dir = ROOT / 'studies/04-round-2-overlap/runs/io-influence-path-clean60-multipass/baseline'
    cur_eval_h0_dir = RUN / 'pass-2/eval-half0'

    correct_fit = np.array([m['correct'] for m in fit_members], dtype=bool)
    steps_total = sum(int(m['steps']) for m in fit_members)
    q_total = sum(int(m['question']) for m in fit_members)
    answer_of = np.concatenate([
        np.repeat(np.arange(len(fit_members)), [int(m['steps']) for m in fit_members]),
        np.repeat(np.arange(len(fit_members)), [int(m['question']) for m in fit_members]),
    ])
    is_answer_step = np.zeros(steps_total + q_total, dtype=bool)
    is_answer_step[:steps_total] = True
    cv_half = np.zeros(len(fit_members), dtype=bool)
    for grp in (~correct_fit, correct_fit):
        cv_half[np.flatnonzero(grp)[::2]] = True
    all_fit_mask = np.ones(len(fit_members), dtype=bool)

    t_h0 = np.empty((steps_total, len(order), 1536), dtype=np.float32)
    for pos_i, layer_i, kind_i in order:
        t_h0[:, pos_i, :] = exp._read_turn_prefix(
            stock_baseline_dir / f'turn-{kind_i}-{layer_i}.f32',
            steps_total,
            expected_total_rows=steps_total + q_total,
        )
    fit_counts = [int(m['steps']) for m in fit_members]
    loc_full = core.localize_cohort_steps(t_h0, fit_counts, correct_fit, device=exp.DEVICE)
    h0_off = loc_full['offsets']
    f0_m = [i for i in range(len(fit_members)) if cv_half[i]]
    f1_m = [i for i in range(len(fit_members)) if not cv_half[i]]
    loc_f0 = core.localize_cohort_steps(
        np.concatenate([t_h0[h0_off[i][0]:h0_off[i][1]] for i in f0_m], axis=0),
        [fit_counts[i] for i in f0_m],
        correct_fit[f0_m],
        device=exp.DEVICE,
    )
    loc_f1 = core.localize_cohort_steps(
        np.concatenate([t_h0[h0_off[i][0]:h0_off[i][1]] for i in f1_m], axis=0),
        [fit_counts[i] for i in f1_m],
        correct_fit[f1_m],
        device=exp.DEVICE,
    )
    del t_h0
    torch.cuda.empty_cache()

    recon_rows = []
    for position, layer, kind in order:
        mat_name = f'{layer}{"a" if kind == "attention" else "f"}'
        if mat_name not in written_specs:
            continue
        spec = written_specs[mat_name]
        k_exp = float(spec['ridge_exp'])
        t0 = time.monotonic()
        binding, w, g = exp.weights_of_from_model(dst_model, tensors, layer, kind)
        orig_turn = torch.from_numpy(
            np.fromfile(stock_baseline_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
        ).to(exp.DEVICE)
        orig_gain = torch.from_numpy(
            np.fromfile(stock_baseline_dir / f'gain-{kind}-{layer}.f32', dtype='<f4')
        ).to(exp.DEVICE)
        cur_turn = torch.from_numpy(
            np.fromfile(cur_eval_h0_dir / f'turn-{kind}-{layer}.f32', dtype='<f4').reshape(-1, 1536)
        ).to(exp.DEVICE)
        cur_gain = torch.from_numpy(
            np.fromfile(cur_eval_h0_dir / f'gain-{kind}-{layer}.f32', dtype='<f4')
        ).to(exp.DEVICE)

        target, orig_m_T, orig_m_L = core.compute_stock_target(
            position, layer, kind, orig_turn[:steps_total], orig_gain[:steps_total],
            answer_of[:steps_total], correct_fit, exclude_first_merge_turn=exclude_first_turn,
        )
        tag_name = f'p3recon-m{position:02d}-{mat_name}'
        x_fit_np, h_fit_np = exp.passed(dst_model, RUN, tag_name, exp.labels_of(layer, kind), fit_members)
        x_all = core.rounded_bf16_exact(torch.from_numpy(np.ascontiguousarray(x_fit_np)).to(exp.DEVICE))
        h_all = torch.from_numpy(np.ascontiguousarray(h_fit_np)).to(exp.DEVICE)
        del x_fit_np, h_fit_np
        with torch.no_grad():
            y0_all = x_all @ w

        f0 = core.make_problem(
            x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
            answer_of, is_answer_step, correct_fit, cv_half, target,
            step_scale=step_scale, objective_mode=objective_mode, localized_cohort=loc_f0,
            cur_turn_all=cur_turn, cur_gain_all=cur_gain,
            localized_stay_terms=localized_stay_terms,
            localized_unshrunk_donor=localized_unshrunk_donor,
            localized_live_differential=localized_live_differential,
        )
        f1 = core.make_problem(
            x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
            answer_of, is_answer_step, correct_fit, ~cv_half, target,
            step_scale=step_scale, objective_mode=objective_mode, localized_cohort=loc_f1,
            cur_turn_all=cur_turn, cur_gain_all=cur_gain,
            localized_stay_terms=localized_stay_terms,
            localized_unshrunk_donor=localized_unshrunk_donor,
            localized_live_differential=localized_live_differential,
        )
        full_p = core.make_problem(
            x_all, h_all, y0_all, orig_turn, orig_gain, orig_m_T, orig_m_L,
            answer_of, is_answer_step, correct_fit, all_fit_mask, target,
            step_scale=step_scale, objective_mode=objective_mode, localized_cohort=loc_full,
            cur_turn_all=cur_turn, cur_gain_all=cur_gain,
            localized_stay_terms=localized_stay_terms,
            localized_unshrunk_donor=localized_unshrunk_donor,
            localized_live_differential=localized_live_differential,
        )

        # Exact single-ridge solve at recorded ridge_exp (zero CV search)
        fold_merges = [core.MergeIO(f['y0'], f['h'], g) for f in (f0, f1)]
        fold_bases = [core.build_preconditioner(f, fm) for f, fm in zip((f0, f1), fold_merges)]
        fold_zeros = [core._build_zero_state(f, fm) for f, fm in zip((f0, f1), fold_merges)]
        top = max(float(fb[0].max() * fb[2].max()) for fb in fold_bases)
        ridge = top * (2.0 ** -k_exp)
        c0, _ = core.refine_io(f0, g, ridge, fold_bases[0], zero_state=fold_zeros[0], w=w)
        c1, _ = core.refine_io(f1, g, ridge, fold_bases[1], zero_state=fold_zeros[1], w=w)
        warm = ((c0 + c1) * 0.5).to(w.device)
        del fold_merges, fold_bases, fold_zeros, c0, c1

        full_merge = core.MergeIO(full_p['y0'], full_p['h'], g)
        full_basis = core.build_preconditioner(full_p, full_merge)
        full_zero = core._build_zero_state(full_p, full_merge)
        final_change, _ = core.refine_io(full_p, g, ridge, full_basis, start=warm, zero_state=full_zero, w=w)
        realized = core.rounded_bf16_exact(w + final_change)
        changed = int((realized != w).sum().item())
        dw_pct = float((realized - w).norm().item() / max(float(w.norm().item()), 1e-12) * 100.0)
        exp._write_gguf_matrix(dst_model, binding, realized)

        dt = round(time.monotonic() - t0, 2)
        print(
            f'  [{mat_name}] ridge_exp={k_exp} changed={changed} (5090={spec["changed_values"]}) '
            f'dW/W={dw_pct:.4f}% (5090={spec["dw_over_w_pct"]:.4f}%) ({dt}s)',
            flush=True,
        )
        recon_rows.append(dict(
            matrix=mat_name,
            ridge_exp=k_exp,
            changed_recon=changed,
            changed_5090=int(spec['changed_values']),
            dw_over_w_pct_recon=round(dw_pct, 4),
            dw_over_w_pct_5090=float(spec['dw_over_w_pct']),
            seconds=dt,
        ))
        del binding, w, g, orig_turn, orig_gain, cur_turn, cur_gain, x_all, h_all, y0_all
        del f0, f1, full_p, full_merge, full_basis, full_zero, warm, final_change, realized
        gc.collect()
        torch.cuda.empty_cache()

    h = hashlib.sha256()
    with dst_model.open('rb') as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    sha = h.hexdigest()
    return dict(
        reconstructed_sha256=sha,
        remote_5090_sha256=json.loads((RUN / 'pass-3/half0-jloc.json').read_text())['model_sha256'],
        exact_sha_match=(sha == json.loads((RUN / 'pass-3/half0-jloc.json').read_text())['model_sha256']),
        matrices=recon_rows,
        total_seconds=round(time.monotonic() - t_all, 2),
    )


def main() -> None:
    p1eval.OUT = OUT
    tmp_model = OUT / 'model.step3-reconstructed.gguf'
    try:
        recon_info = reconstruct_step3_model(tmp_model)
        print('  Reconstruction done:', json.dumps({k: v for k, v in recon_info.items() if k != 'matrices'}), flush=True)

        # Load Stock baseline responses from pass-1 eval (identical Stock model, avoids re-running Stock)
        st60_prev = {r['id']: r for r in json.loads((P1_OUT / 'clean60_responses.json').read_text())}
        st_ord_prev = {r['id']: r for r in json.loads((P1_OUT / 'ordinary_responses.json').read_text())}

        cohort = json.loads(p1eval.COHORT.read_text())
        assert len(cohort) == 60
        cases_60 = [dict(id=c['id'], prompt=c['prompt'], max_tokens=1024) for c in cohort]

        print('[2/3] Running greedy native generation on 60 Clean-60-v2 prompts (v2 Step 3, GPU 0)...', flush=True)
        ed60_dir, t_ed60 = p1eval.run_observe(tmp_model, cases_60, 'clean60-v2p3', 'plain')
        print(f'  v2 Step 3 Clean-60-v2 greedy done in {t_ed60}s', flush=True)

        c60_rows, c60_dump = [], []
        for c in cohort:
            qid = c['id']
            st_rec = st60_prev[qid]
            st_txt = st_rec['stock_text']
            st_g = st_rec['stock_grade']
            p1_txt = st_rec['edited_text']
            ed_j = json.loads((ed60_dir / qid / 'result.json').read_text())
            ed_txt = ed_j['content']
            ed_toks = [int(s['selected']) for s in ed_j['steps']]
            ed_g = p1eval.grade_physics(ed_txt, c['expected'])
            c60_rows.append(dict(
                id=qid,
                half=int(c['half']),
                cohort_correct=bool(c['correct']),
                edited_steps=len(ed_toks),
                same_text_as_stock=(ed_txt == st_txt),
                same_text_as_step1=(ed_txt == p1_txt),
                edited_cutoff=bool(ed_j.get('stopped_limit', False)),
                edited_doubled=p1eval.prose_doubled_words(ed_txt),
                stock_grade=st_g,
                edited_grade=ed_g,
            ))
            c60_dump.append(dict(
                id=qid,
                half=int(c['half']),
                cohort_correct=bool(c['correct']),
                expected=c['expected'],
                stock_text=st_txt,
                edited_text=ed_txt,
                stock_grade=st_g,
                edited_grade=ed_g,
                same_text_as_step1=(ed_txt == p1_txt),
            ))
        p1eval.cleanup_temp('clean60-v2p3')

        def summarize_split(sub: list[dict]) -> dict:
            st_ok = sum(1 for r in sub if r['stock_grade']['complete_ok'])
            ed_ok = sum(1 for r in sub if r['edited_grade']['complete_ok'])
            return dict(
                n=len(sub),
                stock_greedy_complete=st_ok,
                edited_greedy_complete=ed_ok,
                edited_avail_ok=sum(1 for r in sub if r['edited_grade']['avail_ok']),
                edited_req_ok=sum(1 for r in sub if r['edited_grade']['req_ok']),
                edited_verdict_ok=sum(1 for r in sub if r['edited_grade']['verdict_ok']),
                stock_wrong_repaired=sum(1 for r in sub if (not r['stock_grade']['complete_ok']) and r['edited_grade']['complete_ok']),
                stock_right_kept=sum(1 for r in sub if r['stock_grade']['complete_ok'] and r['edited_grade']['complete_ok']),
                edited_cutoffs=sum(1 for r in sub if r['edited_cutoff']),
                edited_doubled_words=sum(r['edited_doubled'] for r in sub),
                same_text_as_step1=sum(1 for r in sub if r['same_text_as_step1']),
            )

        c60_summary = dict(
            edited_plain_60_seconds=t_ed60,
            half0_all_30=summarize_split([r for r in c60_rows if r['half'] == 0]),
            half0_cohort_W15=summarize_split([r for r in c60_rows if r['half'] == 0 and not r['cohort_correct']]),
            half0_cohort_C15=summarize_split([r for r in c60_rows if r['half'] == 0 and r['cohort_correct']]),
            half1_unseen_all_30=summarize_split([r for r in c60_rows if r['half'] == 1]),
            half1_unseen_cohort_W15=summarize_split([r for r in c60_rows if r['half'] == 1 and not r['cohort_correct']]),
            half1_unseen_cohort_C15=summarize_split([r for r in c60_rows if r['half'] == 1 and r['cohort_correct']]),
        )
        print('  Clean-60-v2 Step 3 summary:', json.dumps(c60_summary, indent=2), flush=True)

        print('[3/3] Running 30 ordinary/general prompts (v2 Step 3 greedy, GPU 0)...', flush=True)
        ord_cases = p1eval.load_30_ordinary_prompts()
        ord_payload = [dict(id=c['id'], prompt=c['prompt'], max_tokens=c['max_tokens']) for c in ord_cases]
        ed_ord_dir, t_ed_ord = p1eval.run_observe(tmp_model, ord_payload, 'ord-v2p3', 'plain')
        print(f'  v2 Step 3 ordinary-30 greedy done in {t_ed_ord}s', flush=True)

        ord_rows, ord_dump = [], []
        for c in ord_cases:
            qid = c['id']
            st_rec = st_ord_prev[qid]
            st_txt = st_rec['stock_text']
            p1_txt = st_rec['edited_text']
            ed_r = json.loads((ed_ord_dir / qid / 'result.json').read_text())
            ed_txt = ed_r['content']
            ed_chk = p1eval.check_verifiable_answer(c, ed_txt)
            ord_rows.append(dict(
                id=qid,
                group=c['group'],
                same_text_as_stock=(ed_txt == st_txt),
                same_text_as_step1=(ed_txt == p1_txt),
                edited_cutoff=bool(ed_r.get('stopped_limit', False)),
                edited_doubled=p1eval.prose_doubled_words(ed_txt),
                stock_check=st_rec['stock_check'],
                edited_check=ed_chk,
            ))
            ord_dump.append(dict(
                id=qid,
                group=c['group'],
                prompt=c['prompt'],
                stock_text=st_txt,
                edited_text=ed_txt,
                stock_check=st_rec['stock_check'],
                edited_check=ed_chk,
                same_text_as_step1=(ed_txt == p1_txt),
            ))
        p1eval.cleanup_temp('ord-v2p3')

        verif = [r for r in ord_rows if r['edited_check'] is not None]
        ord_summary = dict(
            edited_plain_30_seconds=t_ed_ord,
            total_prompts=len(ord_rows),
            verifiable_total=len(verif),
            stock_verifiable_ok=sum(1 for r in verif if r['stock_check']['ok']),
            edited_verifiable_ok=sum(1 for r in verif if r['edited_check']['ok']),
            verifiable_failures=[
                dict(id=r['id'], group=r['group'], expected=r['edited_check']['expected'], actual=r['edited_check']['actual'])
                for r in verif if not r['edited_check']['ok']
            ],
            edited_cutoffs=sum(1 for r in ord_rows if r['edited_cutoff']),
            edited_doubled_words=sum(r['edited_doubled'] for r in ord_rows),
            same_text_as_step1=sum(1 for r in ord_rows if r['same_text_as_step1']),
            language_exact_identical=sum(1 for r in ord_rows if r['group'] == 'language' and r['same_text_as_stock']),
        )
        print('  Ordinary-30 Step 3 summary:', json.dumps(ord_summary, indent=2), flush=True)

        summary = dict(
            timestamp_ct=now_ct(),
            run='io-influence-path-clean60-unified-revision-v2',
            step=3,
            reconstruction=recon_info,
            clean60_greedy=c60_summary,
            ordinary_30_greedy=ord_summary,
        )
        save(OUT / 'summary.json', summary)
        save(OUT / 'clean60_responses.json', c60_dump)
        save(OUT / 'ordinary_responses.json', ord_dump)
        print('ALL DONE ->', OUT / 'summary.json', flush=True)
    finally:
        if tmp_model.exists():
            tmp_model.unlink()
        for p_tmp in (RUN / 'passes').glob('p3recon-*'):
            if p_tmp.is_dir():
                shutil.rmtree(p_tmp, ignore_errors=True)
            else:
                p_tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
