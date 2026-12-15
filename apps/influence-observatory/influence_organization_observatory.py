#!/usr/bin/env python3
"""Read-only archive, proof and live-run views of the influence experiments."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import torad_kit

REPO = Path(__file__).resolve().parents[2]
STAGE5_DIR = REPO / 'records/development/2026-12-12-stage5-io-separation-and-invocation'
DELIB_DIR = REPO / 'records/development/2026-12-12-joint-deliberation-and-proposal'
TRACK2_DIR = REPO / 'records/development/2026-12-12-track2-equivariant-relay-probe'
TRACK3_DIR = REPO / 'records/development/2026-12-12-track3-downstream-rule-composition'
TRACK4_DIR = REPO / 'records/development/2026-12-12-track4-physics-conditioning-gate'
TRACK5_DIR = REPO / 'records/development/2026-12-12-track5-sealed-69core-attribution'
TRACK6_DIR = REPO / 'records/development/2026-12-12-track6-dna-transfer-and-climb-polarity'
TRACK1B_PROBE_PATH = REPO / 'records/development/2026-12-12-track1b-design/track1b_design_probe_results.json'
TRACK1A_EVAL_PATH = REPO / 'records/development/2026-12-12-track1a-v3-69core-fisher-eval/summary.json'
TRACK1B_EVAL_PATH = REPO / 'records/development/2026-12-13-track1b-v4-stock-deadzone-eval/summary.json'
TRACK1C_EVAL_PATH = REPO / 'records/development/2026-12-13-track1c-v5-floored-ridge-eval/summary.json'
TRACK1D_EVAL_PATH = REPO / 'records/development/2026-12-13-track1d-v6-stock-zero-dz-eval/summary.json'
TRACK1E_EVAL_PATH = REPO / 'records/development/2026-12-13-track1e-v7-relational-stars-eval/summary.json'
RECEIVER_STAR_SIM_PATH = REPO / 'records/development/2026-12-13-track1d-and-relational-stars/simulation_results.json'
FOUR_MATE_READOUT_DIR = REPO / 'records/development/2026-12-13-four-mate-receiver-readout'
LEAN_SPEC_PATH = REPO / 'spec/lean/InfluenceOrganization.lean'
LEAN_RELAY_SPEC_PATH = REPO / 'spec/lean/EquivariantRelayAndExecution.lean'
LEAN_DEADZONE_SPEC_PATH = REPO / 'spec/lean/DeadZoneCvAndRelationalStars.lean'
LEAN_RECEIVER_STAR_SPEC_PATH = REPO / 'spec/lean/StockZeroDzAndReceiverStars.lean'
LEAN_WITNESS_PATH = DELIB_DIR / 'influence_organization_lean_witness.json'
LEAN_RELAY_WITNESS_PATH = DELIB_DIR / 'equivariant_relay_execution_lean_witness.json'
DEFAULT_RUN_DIR = REPO / 'studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v6-69core-stock-zero-dz'


def _safe_json(path: Path) -> dict[str, Any]:
    if 'reserved-40' in str(path.resolve()).lower() or not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _extract_arm_scores(arm_key: str, arm_doc: MappingLike, group: str) -> dict[str, Any]:
    sym = arm_doc.get('symbolic_unseen_half1') or {}
    p2 = (
        arm_doc.get('physics_p2_dollar_safe_audit')
        or arm_doc.get('physics_p2_1792_summary')
        or arm_doc.get('physics_p2_1792')
        or {}
    )
    da = arm_doc.get('dna_and_arith_summary') or arm_doc.get('dna_and_arith') or {}
    by_dom = da.get('by_domain') if isinstance(da.get('by_domain'), dict) else da
    dna_raw = by_dom.get('antiparallel_dna_indel_frame', by_dom.get('dna_indel'))
    ar_raw = by_dom.get('nonframe_3digit_alternating_arith', by_dom.get('arith_3d'))
    cond = arm_doc.get('conditional_30') or {}

    p2_exact = p2.get('dollar_safe_exact_of_16', p2.get('exact_of_16', p2.get('exact', 0)))
    dna_exact = (
        dna_raw.get('exact', 0)
        if isinstance(dna_raw, dict)
        else (dna_raw if isinstance(dna_raw, (int, float)) else da.get('dna_indel_exact_of_10', 0))
    )
    ar_exact = (
        ar_raw.get('exact', 0)
        if isinstance(ar_raw, dict)
        else (ar_raw if isinstance(ar_raw, (int, float)) else da.get('arith_3d_exact_of_10', 0))
    )

    return {
        'id': arm_key,
        'group': group,
        'description': str(arm_doc.get('description', arm_key)),
        'sym_exact_24': int(sym.get('task_exact', 0)),
        'sym_op_rate': round(float(sym.get('M_op_rate', 0.0)) * 100.0, 1),
        'sym_time_rate': round(float(sym.get('M_time_rate_valid', 0.0)) * 100.0, 1),
        'p2_exact_16': int(p2_exact or 0),
        'p2_climb_add': int(p2.get('climb_add', (arm_doc.get('physics_p2_1792') or {}).get('climb_add', 0)) or 0),
        'p2_req_err': int(p2.get('req_err', (arm_doc.get('physics_p2_1792') or {}).get('req_err', 0)) or 0),
        'dna_exact_10': int(dna_exact or 0),
        'arith_exact_10': int(ar_exact or 0),
        'cond30_exact': int(cond['total_full_exact_of_30']) if 'total_full_exact_of_30' in cond else None,
    }


MappingLike = dict[str, Any]


def load_static_bundle() -> dict[str, Any]:
    """Load real empirical Stage 5a/5b/5c, carbon_test6, and Lean m1-m11 records."""
    d5a = _safe_json(STAGE5_DIR / 'stage5a_io_separation_and_hv1_probe.json')
    d5b = _safe_json(STAGE5_DIR / 'stage5b_uv_chimera_results.json')
    d5c = _safe_json(STAGE5_DIR / 'stage5c_receiving_organization_results.json')
    d6 = _safe_json(DELIB_DIR / 'carbon_test6_fisher_star_69core_results.json')
    witness = _safe_json(LEAN_WITNESS_PATH)

    # 1. Per-matrix whitened vs unwhitened carrier selectivity (`stage5a`)
    matrix_selectivity = []
    for m_name, m_doc in (d5a.get('per_matrix') or {}).items():
        wf = m_doc.get('v_sym_whitened_firing') or {}
        uf = m_doc.get('v_sym_unwhitened_firing') or {}
        matrix_selectivity.append({
            'matrix': m_name,
            'rank1_energy': round(float(m_doc.get('sym_rank1_energy', 0.0)), 5),
            'whitened_sel': round(float(wf.get('sym_h1_selectivity', 0.0)), 3),
            'unwhitened_sel': round(float(uf.get('sym_h1_selectivity', 0.0)), 3),
            'whitened_bg_rms': round(float(wf.get('sym_h1_bg_rms', 0.0)), 4),
            'unwhitened_bg_rms': round(float(uf.get('sym_h1_bg_rms', 0.0)), 4),
            'emitted_cos': round(float(m_doc.get('sym_emitted_self_consistency_sym_vs_phys_cos', 0.0)), 4),
        })

    # 2. 15-arm U x V chimera & receiver experiments (`stage5b` + `stage5c`)
    uv_arms = []
    for k, v in (d5b.get('arms') or {}).items():
        if isinstance(v, dict):
            uv_arms.append(_extract_arm_scores(k, v, 'U x V Factorization (Stage 5B)'))
    for k, v in (d5c.get('arms') or {}).items():
        if isinstance(v, dict) and not k.endswith('_reference'):
            uv_arms.append(_extract_arm_scores(k, v, 'Receiving Organization (Stage 5C)'))

    # 3. 69-Core Multi-Context Fisher experiments (`carbon_test6`)
    fisher_arms = []
    tr_arms = d6.get('training_arms') or {}
    h1_arms = d6.get('unseen_clean60_half1_identical_token_traces') or {}
    lg_arms = d6.get('live_generation_arms') or {}
    for arm_id, lg_doc in lg_arms.items():
        tr_doc = tr_arms.get(arm_id) or {}
        h1_doc = h1_arms.get(arm_id) or {}
        base_row = _extract_arm_scores(arm_id, lg_doc, '69-Core Fisher (carbon_test6)')
        p2_aud = lg_doc.get('physics_p2_dollar_safe_audit') or {}
        base_row.update({
            'selected_pass': tr_doc.get('selected_best_pass'),
            'passes_executed': tr_doc.get('passes_executed'),
            'matrices_modified': tr_doc.get('matrices_modified_of_69'),
            'med_dw_pct': tr_doc.get('median_rel_dw_pct'),
            'max_dw_pct': tr_doc.get('max_rel_dw_pct'),
            'h1_tube_closed_pct': h1_doc.get('unseen_half1_median_tube_excess_closed_pct'),
            'h1_hull_closed_pct': h1_doc.get('unseen_half1_median_hull_sq_err_closed_pct'),
            'h1_right_drift': h1_doc.get('unseen_half1_right_step_rms_over_turn'),
            'h1_selectivity_x': h1_doc.get('unseen_half1_selectivity_active_over_right_x'),
            'p2_kept_8': p2_aud.get('kept_of_8'),
            'p2_new_8': p2_aud.get('new_of_8'),
            'p2_lost_8': p2_aud.get('lost_of_8'),
            'p2_tiers': p2_aud.get('dollar_safe_by_tier') or {},
            'sha256': str(lg_doc.get('verified_memfd_core70_bf16_sha256', ''))[:16],
        })
        fisher_arms.append(base_row)

    # 4. Lean 4 theorem inventory (`InfluenceOrganization` + `EquivariantRelay` + `DeadZoneCv` + `StockZeroDzAndReceiverStars`)
    theorems = []
    sorry_count = 0
    for spec_label, spec_path in [
        ('InfluenceOrganization.lean', LEAN_SPEC_PATH),
        ('EquivariantRelayAndExecution.lean', LEAN_RELAY_SPEC_PATH),
        ('DeadZoneCvAndRelationalStars.lean', LEAN_DEADZONE_SPEC_PATH),
        ('StockZeroDzAndReceiverStars.lean', LEAN_RECEIVER_STAR_SPEC_PATH),
    ]:
        lean_source = spec_path.read_text(encoding='utf-8') if spec_path.is_file() else ''
        stripped_lean = re.sub(r'/-.*?-/', '', lean_source, flags=re.S)
        stripped_lean = re.sub(r'--[^\n]*', '', stripped_lean)
        stripped_lean = re.sub(r'"(?:\\.|[^"\\])*"', '""', stripped_lean)
        sorry_count += len(re.findall(r'\bsorry\b', stripped_lean))
        lines = lean_source.splitlines()
        for idx, ln in enumerate(lines):
            s = ln.strip()
            if s.startswith('theorem '):
                t_name = s.split()[1]
                if t_name.startswith(('vsum_', 'sq_', 'normSq_', 'dot_', 'matVec_', 'matSmul_', 'matAdd_')):
                    continue
                doc_lines = []
                j = idx - 1
                while j >= 0 and (lines[j].strip().startswith(('/--', '*', '-/')) or (doc_lines and lines[j].strip())):
                    doc_lines.append(lines[j].strip())
                    if lines[j].strip().startswith('/--'):
                        break
                    j -= 1
                doc_text = ' '.join(reversed(doc_lines)).replace('/--', '').replace('-/', '').strip()
                snippet = '\n'.join(lines[max(0, j):min(len(lines), idx + 22)])
                theorems.append({
                    'file': spec_label,
                    'name': t_name,
                    'line': idx + 1,
                    'summary': doc_text or t_name,
                    'snippet': snippet,
                })

    # 5. Track II Multiplexed Dual-Route & 19->24->34 Execution Funnel (`tables.json`)
    t2 = _safe_json(TRACK2_DIR / 'tables.json')
    r_c1 = (t2.get('routes') or {}).get('c1_19_24') or {}
    r_c2 = (t2.get('routes') or {}).get('c2_19_24') or {}
    route_specs = [
        ('Request Switch', 'tables/request', 'routing'),
        ('Fact Order Only', 'tables/fact_order', 'order_leak'),
        ('Reassign Facts', 'tables/binding', 'routing'),
        ('Physics Depth+', 'p2/plus_d', 'quantity'),
        ('Physics Loss+', 'p2/plus_Q', 'quantity'),
        ('Queue Position', 'queue/position', 'quantity'),
    ]
    track2_routes = []
    for label, rkey, kind in route_specs:
        v1_m = float((r_c1.get(rkey) or {}).get('mixed', 0.0))
        v2_m = float((r_c2.get(rkey) or {}).get('mixed', 0.0))
        if v1_m > 0 or v2_m > 0:
            track2_routes.append({
                'label': label,
                'key': rkey,
                'kind': kind,
                'v1_read_over_direct': round(v1_m, 3),
                'v2_read_over_direct': round(v2_m, 3),
            })
    if 'D1_read_over_direct' in t2:
        track2_routes.append({
            'label': 'D1 O16→17 Base',
            'key': 'D1_base',
            'kind': 'quantity',
            'v1_read_over_direct': round(float(t2['D1_read_over_direct']), 3),
            'v2_read_over_direct': round(float(t2['D1_read_over_direct']), 3),
        })

    ord_doc = t2.get('order') or {}
    funnel_specs = [
        ('number', 'Add / Subtract', 8, 16, 11, 11),
        ('north', 'Turn Facing North', 8, 16, 7, 6),
        ('south', 'Turn Facing South', 8, 16, 6, 0),
        ('capital', 'Country → Capital', 8, 10, 1, 0),
    ]
    track2_funnel = []
    for fkey, flabel, b_pos, req_mov, q24_both, ans_both in funnel_specs:
        f_arms = ord_doc.get(fkey) or {}
        joined_84 = 0.0
        write_84 = 0.0
        split_84 = 0.0
        for arm_n in ('pro', 'anti', 'both'):
            conc = ((f_arms.get(arm_n) or {}).get('concordance') or {})
            joined_84 += float((conc.get('joined') or {}).get('of28', 0.0))
            split_84 += float((conc.get('split') or {}).get('of28', 0.0))
            write_84 += float((conc.get('write_rel') or conc.get('write') or {}).get('of28', 0.0))
        track2_funnel.append({
            'id': fkey,
            'family': flabel,
            'b_pos_of_8': b_pos,
            'req_motion_of_16': req_mov,
            'q24_both_pref_of_16': q24_both,
            'exec_both_correct_of_16': ans_both,
            'joined_forecast_of_84': int(round(joined_84)),
            'split_forecast_of_84': int(round(split_84)),
            'write_norm_of_84': int(round(write_84)),
        })

    relay_witness = _safe_json(LEAN_RELAY_WITNESS_PATH)
    combined_witness = {
        'influence_organization': witness,
        'equivariant_relay_and_execution': relay_witness,
    }

    # 6. Track III Block-24 Head-5 Value Isolation & FFN24..34 Conditioning Cascade
    t3_ext = (_safe_json(TRACK3_DIR / 'external.json').get('arms') or {})
    t3_fu = (_safe_json(TRACK3_DIR / 'followup.json').get('arms') or {})
    t3_hc = (_safe_json(TRACK3_DIR / 'head-choices.json').get('arms') or {})

    def _south_row(label: str, doc: dict[str, Any] | None, role: str) -> dict[str, Any] | None:
        if not isinstance(doc, dict) or 'first' not in doc or 'margin' not in doc:
            return None
        sf = doc['first'][32:64]
        sm = doc['margin'][32:64]
        if not sf or not sm:
            return None
        east_c = sf.count('east')
        west_c = sf.count('west')
        return {
            'label': label,
            'role': role,
            'east_of_32': east_c,
            'west_of_32': west_c,
            'other_of_32': len(sf) - east_c - west_c,
            'center': round(sum(float(v) for v in sm) / len(sm), 2),
        }

    track3_gates = []
    for lbl, doc, role in [
        ('Unchanged Stock South', t3_ext.get('cube_0000'), 'baseline'),
        ('Action-Slot Payloads Only (24a)', t3_ext.get('at24_slot_other'), 'baseline'),
        ('Force All Late Attn A25–34 to North', t3_ext.get('cue_a'), 'late_attn'),
        ('Heading Key Only (24a Pos 5)', t3_fu.get('heading_k'), 'baseline'),
        ('Heading Value — All 8 Heads (24a)', t3_fu.get('heading_v'), 'head5'),
        ('Heading Value — Head 5 ONLY (24a)', t3_fu.get('heading_v_h5'), 'head5'),
        ('Heading Value — All 7 Except Head 5', t3_hc.get('omit_5'), 'other_heads'),
        ('Head 5 + Hold FFN24 at South', t3_hc.get('only_5_keep24'), 'ffn_gate'),
        ('Head 5 + Hold FFN25 at South', t3_hc.get('only_5_keep25'), 'ffn_gate'),
        ('Head 5 + Hold FFN24 & FFN25 at South', t3_hc.get('only_5_keep_both'), 'ffn_gate'),
        ('Head 5 + Hold ALL A25–A34 at South', t3_hc.get('only_5_keep_attention'), 'late_attn_clamped'),
    ]:
        row = _south_row(lbl, doc, role)
        if row is not None:
            track3_gates.append(row)

    track3_bars = []
    for h_i in range(8):
        r_h = _south_row(f'H{h_i}', t3_fu.get(f'heading_v_h{h_i}'), 'head5' if h_i == 5 else 'head')
        if r_h is not None:
            track3_bars.append(r_h)
    for l_i in range(24, 35):
        r_f = _south_row(f'Hold F{l_i}', t3_fu.get(f'heading_v_keep_f{l_i}'), 'ffn_hold')
        if r_f is not None:
            track3_bars.append(r_f)

    # 7. Track IV Physics Dual-Bank Reader Rivalry (`21a H6` vs `24a H3`) & `FFN20–26 -> FFN29–33` Gate
    t4_rt = (_safe_json(TRACK4_DIR / 'routing.json').get('conditions') or {})
    track4_heads = []
    for rdr in ('21', '24'):
        for h_i in range(8):
            q = t4_rt.get(f'{rdr}/swap/h{h_i}/live')
            if isinstance(q, dict) and 'change' in q and len(q['change']) >= 5:
                role = 'r21_h6' if (rdr == '21' and h_i == 6) else ('r24_h3' if (rdr == '24' and h_i == 3) else f'r{rdr}')
                track4_heads.append({
                    'label': f'{rdr}a H{h_i}',
                    'reader': rdr,
                    'head': h_i,
                    'role': role,
                    'd_045_wrong': round(float(q['change'][0]), 3),
                    'd_05_wrong': round(float(q['change'][4]), 3),
                    'd_029_right': round(float(q['change'][2]), 3),
                })

    track4_cascade = []
    for lbl, rkey, role in [
        ('21a All Heads (Bank 13)', '21/swap/all/live', 'r21_good'),
        ('21a Head 6 ONLY (Bank 13)', '21/swap/h6/live', 'r21_good'),
        ('21a Other 7 Heads (Omit H6)', '21/swap/omit6/live', 'neutral'),
        ('21a Head 6 + Hold FFN20–26 (Gate)', '21/swap/h6/mid', 'ffn_gate'),
        ('21a Head 6 + Hold A25–34 (Late Attn)', '21/swap/h6/reads', 'late_attn_clamped'),
        ('21a Head 6 + Hold FFN29–33 (Terminal)', '21/swap/h6/terminal', 'ffn_gate'),
        ('24a All Heads (Bank 14)', '24/swap/all/live', 'r24_bad'),
        ('24a Head 3 ONLY (Bank 14)', '24/swap/h3/live', 'r24_bad'),
        ('24a Other 7 Heads (Omit H3)', '24/swap/omit3/live', 'neutral'),
        ('Joint 21a + 24a All Heads (Rivalry)', 'joint/swap/all/live', 'rivalry_cancel'),
    ]:
        q = t4_rt.get(rkey)
        if isinstance(q, dict) and 'change' in q and 'margin' in q and len(q['change']) >= 5:
            lf = q.get('late_fixed') or [0.0] * 5
            track4_cascade.append({
                'label': lbl,
                'key': rkey,
                'role': role,
                'd_045': round(float(q['change'][0]), 3),
                'd_05': round(float(q['change'][4]), 3),
                'd_029': round(float(q['change'][2]), 3),
                'm_045': round(float(q['margin'][0]), 3),
                'm_05': round(float(q['margin'][4]), 3),
                'm_029': round(float(q['margin'][2]), 3),
                'ffn29_33_045': round(float(lf[0]), 3),
                'ffn29_33_05': round(float(lf[4]), 3),
            })

    # 8. Track V Sealed 69-Core Attribution (`Early O 1..19 -> X20 -> FFN20..26 -> FFN29..33` & `X20 vs KV13/14`)
    # The export includes the source margins but not the derived contrasts.
    # Like analyze5.phys_table, compare paired changes on stock failures.
    external = _safe_json(TRACK5_DIR / "external.json")
    panel = _safe_json(TRACK5_DIR / "panel.json").get("physics", {})
    t5_arms = external.get("slices", {})
    t5_exch = external.get("exchanges", {})
    t5_be = (_safe_json(TRACK5_DIR / "boundary-effects.json").get("arms") or {}).get("0") or {}
    plus = external.get("physics_ids", {}).get("plus")
    minus = external.get("physics_ids", {}).get("minus")
    descent = [i for i, name in enumerate(panel.get("names", [])) if name.endswith("/descent")]
    friction = [i for i, name in enumerate(panel.get("names", [])) if name.endswith("/friction")]
    stock = t5_arms.get("0", {}).get("winner", [])
    pairs = [(d, f) for d, f in panel.get("roles", []) if stock and stock[d] != plus]
    if not pairs:
        t5_arms, t5_exch, t5_be = {}, {}, {}

    def _mean_dd_df(row):
        change = row["change"]
        return (sum(change[d] for d, _ in pairs) / len(pairs),
                sum(change[f] for _, f in pairs) / len(pairs),
                sum(row["winner"][i] == plus for i in descent))

    track5_masks = []
    for mask_id, lbl, role in [
        ('0', 'Stock (0/69)', 'baseline'),
        ('1', 'Early O Alone (1a–19a)', 'early_o'),
        ('2', 'Early F Alone (0f–19f)', 'other'),
        ('4', 'Middle O Alone (20a–26a)', 'other'),
        ('8', 'Middle F Alone (20f–26f)', 'mid_f'),
        ('16', 'Late O Alone (27a–34a Brake)', 'late_o_brake'),
        ('32', 'Late F Alone (27f–34f)', 'other'),
        ('3', 'All Early (0–19)', 'early_o'),
        ('12', 'All Middle (20–26)', 'mid_f'),
        ('21', 'All attention outputs (34)', 'early_o'),
        ('42', 'All feed-forward outputs (35)', 'other'),
        ('63', 'Full pass 2 checkpoint', 'full_best'),
    ]:
        if mask_id in t5_arms:
            dd, df, dc = _mean_dd_df(t5_arms[mask_id])
            m_int = int(mask_id)
            if 0 < m_int < 63 and str(63 ^ m_int) in t5_arms:
                dd63, _, _ = _mean_dd_df(t5_arms['63'])
                dd_comp, _, _ = _mean_dd_df(t5_arms[str(63 ^ m_int)])
                dd_on_ed = round(dd63 - dd_comp, 3)
            else:
                dd_on_ed = round(dd, 3)
            track5_masks.append({
                'mask': mask_id,
                'label': lbl,
                'role': role,
                'dd_alone': round(dd, 3),
                'df_alone': round(df, 3),
                'widening_d_minus_f': round(dd - df, 3),
                'dd_on_edited_bg': dd_on_ed,
                'downhill_of_10': dc,
            })

    fail_desc_rows = [d for d, _ in pairs]
    track5_relay = []
    if isinstance(t5_be.get('0'), dict):
        m_base = (t5_be['0'].get('physics') or {}).get('margin') or []
        for b_code, b_lbl, b_role in [
            ('1', 'X20 Residual Alone → Stock 20..34', 'star_x20'),
            ('2', 'Local Bank 13 (KV13) Alone', 'bank_zero'),
            ('4', 'Global Bank 14 (KV14) Alone', 'bank_zero'),
            ('6', 'Both Revised KV13 + KV14 Alone', 'bank_zero'),
            ('7', 'X20 + Both Banks Together', 'star_x20'),
            ('8', 'Only Mid FFN20–26 Writes Transplanted', 'star_gate'),
            ('9', 'All Early-O On EXCEPT FFN20–26 Writes', 'gate_clamped'),
        ]:
            p_doc = (t5_be.get(b_code) or {}).get('physics') or {}
            mg = p_doc.get('margin') or []
            wn = p_doc.get('winner') or []
            if len(mg) == 19 and len(m_base) == 19:
                dd_b = sum(float(mg[i]) - float(m_base[i]) for i in fail_desc_rows) / len(fail_desc_rows)
                dc_b = sum(1 for i in descent if wn[i] == plus)
                track5_relay.append({
                    'label': b_lbl,
                    'role': b_role,
                    'dd_fail6': round(dd_b, 3),
                    'downhill_of_10': dc_b,
                    'friction_of_9': sum(wn[i] == minus for i in friction),
                })
    for ex_k, ex_lbl, ex_role in [
        ('best/cross/mid', 'Full Pass 2 + Hold FFN20–26 at Stock', 'gate_clamped'),
        ('stock/cross/mid', 'Stock + Receive Pass-2 FFN20–26 Writes', 'star_gate'),
        ('best/cross/reads', 'Full Pass 2 + Hold Late Attn A25–34', 'star_x20'),
        ('current/self', 'Full Sealed Pass 4 (current.gguf)', 'full_pass4'),
    ]:
        if ex_k in t5_exch:
            dd_e, _, dc_e = _mean_dd_df(t5_exch[ex_k])
            track5_relay.append({
                'label': ex_lbl,
                'role': ex_role,
                'dd_fail6': round(dd_e, 3),
                'downhill_of_10': dc_e,
                'friction_of_9': sum(t5_exch[ex_k]['winner'][i] == minus for i in friction),
            })

    # 9. Track VI Sublayer Polarity Separation (`Early O` vs `FFN`) & Native vs CPU DNA / Faraday P2 Audit
    t6_doc = _safe_json(TRACK6_DIR / 'result.json')
    t6_ev_b = ((t6_doc.get('fixed') or {}).get('best') or {}).get('events') or {}
    t6_ev_c = ((t6_doc.get('fixed') or {}).get('current') or {}).get('events') or {}
    track6_polarity = []
    if all(k in t6_ev_b for k in ('symbolic.d', 'symbolic.f', 'symbolic.c')):
        for bit_k, g_lbl, g_role in [
            ('1', 'Early O (1a–19a)', 'early_o_selective'),
            ('2', 'Early F (0f–19f)', 'ffn_ascent_push'),
            ('4', 'Middle O (20a–26a)', 'mid_o_oppose'),
            ('8', 'Middle F (20f–26f)', 'ffn_ascent_push'),
            ('16', 'Late O (27a–34a)', 'late'),
            ('32', 'Late F (27f–34f)', 'late'),
        ]:
            d2 = float(((t6_ev_b['symbolic.d'].get('mean_toggle') or {}).get(bit_k, 0.0)))
            f2 = float(((t6_ev_b['symbolic.f'].get('mean_toggle') or {}).get(bit_k, 0.0)))
            c2 = float(((t6_ev_b['symbolic.c'].get('mean_toggle') or {}).get(bit_k, 0.0)))
            c4 = float((((t6_ev_c.get('symbolic.c') or {}).get('mean_toggle') or {}).get(bit_k, 0.0)))
            track6_polarity.append({
                'bit': bit_k,
                'label': g_lbl,
                'role': g_role,
                'dd_p2': round(d2, 3),
                'df_p2': round(f2, 3),
                'dc_p2': round(c2, 3),
                'dc_p4': round(c4, 3),
                'widen_d_minus_f_p2': round(d2 - f2, 3),
                'widen_d_minus_c_p2': round(d2 - c2, 3),
            })
        fd2 = float((t6_ev_b['symbolic.d'].get('delta') or {}).get('mean', 0.0))
        ff2 = float((t6_ev_b['symbolic.f'].get('delta') or {}).get('mean', 0.0))
        fc2 = float((t6_ev_b['symbolic.c'].get('delta') or {}).get('mean', 0.0))
        fc4 = float(((t6_ev_c.get('symbolic.c') or {}).get('delta') or {}).get('mean', 0.0))
        track6_polarity.append({
            'bit': '63',
            'label': 'Full Pass 2 (69 Core)',
            'role': 'full',
            'dd_p2': round(fd2, 3),
            'df_p2': round(ff2, 3),
            'dc_p2': round(fc2, 3),
            'dc_p4': round(fc4, 3),
            'widen_d_minus_f_p2': round(fd2 - ff2, 3),
            'widen_d_minus_c_p2': round(fd2 - fc2, 3),
        })

    t6_arch = t6_doc.get('archive') or {}
    t6_cpu = t6_doc.get('cpu') or {}
    track6_transfer = []
    for key_n, mode_lbl, src_dict, is_arch in [
        ('stock', 'Native GPU Stock (Stage 4B/4C)', t6_arch, True),
        ('best', 'Native GPU Pass 2 (best.gguf)', t6_arch, True),
        ('current', 'Native GPU Pass 4 (current.gguf)', t6_arch, True),
        ('stock', 'CPU Stock Continuation', t6_cpu, False),
        ('early_O_only', 'CPU Early O Alone (1a–19a)', t6_cpu, False),
        ('best', 'CPU Full Pass 2 (best.gguf)', t6_cpu, False),
        ('current', 'CPU Full Pass 4 (current.gguf)', t6_cpu, False),
    ]:
        entry = src_dict.get(key_n)
        if not isinstance(entry, dict):
            continue
        if is_arch:
            track6_transfer.append({
                'label': mode_lbl,
                'env': 'native_gpu',
                'p2_exact_16': len(entry.get('exact') or []),
                'sub_err': len(entry.get('sub_err') or []),
                'climb_add': len(entry.get('climb_add') or []),
                'flagged_losses': len(entry.get('flagged_losses') or []),
                'dna_exact_10': len(entry.get('index_exact') or []),
                'dna_new_ids': [s.replace('dna-', '') for s in (entry.get('index_gain') or [])],
            })
        else:
            ph = entry.get('physics') or {}
            ix = entry.get('index') or {}
            track6_transfer.append({
                'label': mode_lbl,
                'env': 'cpu_replay',
                'p2_exact_16': int(ph.get('correct', 0)),
                'sub_err': None,
                'climb_add': None,
                'flagged_losses': None,
                'dna_exact_10': int(ix.get('correct', 0)),
                'dna_new_ids': [s.replace('dna-', '') for s in (ix.get('new') or [])],
            })

    # 10. Track I-B Design: Live-GPU Sublayer-Star Dissection (`memfd`) & 3-Seed Coupled BF16 Lean-(r9) Simulator
    t1b_doc = _safe_json(TRACK1B_PROBE_PATH)
    t1a_doc = _safe_json(TRACK1A_EVAL_PATH)
    t1b_h1 = t1b_doc.get('unseen_clean60_half1_identical_token_traces') or {}
    t1b_lg = t1b_doc.get('live_generation_slices') or {}
    t1b_meta = t1b_doc.get('sealed_track1a_slices') or {}
    track1b_slices = []
    slice_labels = [
        ('slice_t1a_p2_early_o_1_19', 'Pass 2 Early-O Only (1a–19a)', 'early_o'),
        ('slice_t1a_p2_all_o_1_34', 'Pass 2 All-O Only (1a–34a)', 'all_o'),
        ('slice_t1a_p4_all_o_1_34', 'Pass 4 All-O Only (1a–34a)', 'p4_o'),
        ('slice_t1a_p2_all_f_0_34', 'Pass 2 All-F Only (0f–34f)', 'all_f'),
    ]
    for sid, slbl, srole in slice_labels:
        lg_s = t1b_lg.get(sid)
        h1_s = t1b_h1.get(sid) or {}
        ms_s = t1b_meta.get(sid) or {}
        if not isinstance(lg_s, dict):
            continue
        ds_s = lg_s.get('physics_p2_dollar_safe_audit') or {}
        p2_s = lg_s.get('physics_p2_1792') or {}
        da_s = (lg_s.get('dna_and_arith') or {}).get('by_domain') or {}
        track1b_slices.append({
            'id': sid,
            'label': slbl,
            'role': srole,
            'matrices': int(ms_s.get('matrices_modified', 0)),
            'tube_closed_pct': round(float(h1_s.get('unseen_half1_median_tube_excess_closed_pct', 0.0)), 2),
            'right_drift': round(float(h1_s.get('unseen_half1_right_step_rms_over_turn', 0.0)), 4),
            'selectivity_x': round(float(h1_s.get('unseen_half1_selectivity_active_over_right_x', 0.0)), 2),
            'p2_exact_16': int(ds_s.get('dollar_safe_exact_of_16', 0)),
            'p2_knl': [int(ds_s.get('kept_of_8', 0)), int(ds_s.get('new_of_8', 0)), int(ds_s.get('lost_of_8', 0))],
            'sub_err': int(p2_s.get('sub_err', 0)),
            'climb_add': int(p2_s.get('climb_add', 0)),
            'req_err': int(p2_s.get('req_err', 0)),
            'dna_exact_10': int((da_s.get('antiparallel_dna_indel_frame') or {}).get('exact', 0)),
            'arith_exact_10': int((da_s.get('nonframe_3digit_alternating_arith') or {}).get('exact', 0)),
        })
    t1a_h1_all = t1a_doc.get('unseen_clean60_half1_manifold_tube') or {}
    t1a_cd_all = t1a_doc.get('cross_domain_90_prompts') or {}
    for ck_h1, ck_cd, flbl, frole in [
        ('track1a_v3_best_pass2', 'best_pass2', 'Full Track I-A Pass 2 (O + F)', 'full_p2'),
        ('track1a_v3_final_pass4', 'final_pass4', 'Full Track I-A Pass 4 (O + F)', 'full_p4'),
    ]:
        fh1 = t1a_h1_all.get(ck_h1) or {}
        fcd = t1a_cd_all.get(ck_cd) or {}
        if fh1 and fcd:
            fds = fcd.get('physics_p2_dollar_safe_audit') or {}
            fp2 = fcd.get('physics_p2_1792') or {}
            fda = (fcd.get('dna_and_arith') or {}).get('by_domain') or {}
            track1b_slices.append({
                'id': ck_cd,
                'label': flbl,
                'role': frole,
                'matrices': 44,
                'tube_closed_pct': round(float(fh1.get('unseen_half1_median_tube_excess_closed_pct', 0.0)), 2),
                'right_drift': round(float(fh1.get('unseen_half1_right_step_rms_over_turn', 0.0)), 4),
                'selectivity_x': round(float(fh1.get('unseen_half1_selectivity_active_over_right_x', 0.0)), 2),
                'p2_exact_16': int(fds.get('dollar_safe_exact_of_16', 0)),
                'p2_knl': [int(fds.get('kept_of_8', 0)), int(fds.get('new_of_8', 0)), int(fds.get('lost_of_8', 0))],
                'sub_err': int(fp2.get('sub_err', 0)),
                'climb_add': int(fp2.get('climb_add', 0)),
                'req_err': int(fp2.get('req_err', 0)),
                'dna_exact_10': int((fda.get('antiparallel_dna_indel_frame') or {}).get('exact', 0)),
                'arith_exact_10': int((fda.get('nonframe_3digit_alternating_arith') or {}).get('exact', 0)),
            })

    sim_arms = ((t1b_doc.get('coupled_bf16_lean_r9_simulator') or {}).get('arms_3seed_mean') or {})
    track1b_simulator = []
    for sim_k, sim_lbl in [
        ('sim_zero_radius_point_anchor', 'Zero-Radius Point Anchor (Run C)'),
        ('sim_recentered_unfloored_1e4', 'Pass-Re-Centered (λ_min = 1e-4, Track I-A)'),
        ('sim_recentered_floored_0p05', 'Pass-Re-Centered (λ_min = 0.05)'),
        ('sim_stock_deadzone_69core', 'Stock-Dead-Zone 69-Core (Track I-B, Lean r9a-b)'),
        ('sim_relational_attn_only_dz', 'Relational O-Only + Stock-DZ (Lean r9d)'),
    ]:
        sr = sim_arms.get(sim_k)
        if isinstance(sr, dict):
            track1b_simulator.append({
                'id': sim_k,
                'label': sim_lbl,
                'tube_closed_pct': round(float(sr.get('unseen_tube_closed_pct', 0.0)), 2),
                'clean_drift': round(float(sr.get('unseen_clean_drift', 0.0)), 4),
                'bg_drift': round(float(sr.get('unseen_bg_drift', 0.0)), 4),
                'selectivity_x': round(float(sr.get('selectivity_w_over_c', 0.0)), 2),
            })

    # 11. Front 1 & Front 2: Stock-Zero-DZ vs Natural-Unit K/A/R Receiver-Star BF16 Simulator (Lean t1-t7)
    rstar_doc = _safe_json(RECEIVER_STAR_SIM_PATH)
    rstar_arms_raw = (rstar_doc.get('summary_by_arm') or {})
    receiver_star_simulator = []
    for rk, rlbl in [
        ('track_1a_recentered', 'Track I-A (Pass-Re-Centered, r_dz=0)'),
        ('track_1b_stock_dz_unfloored', 'Track I-B (Stock-DZ r_dz>0, unfloored)'),
        ('track_1c_stock_dz_floored', 'Track I-C (Stock-DZ r_dz>0, λ≥0.1)'),
        ('track_1d_stock_zero_dz', 'Track I-D (Stock-Zero-DZ r_dz=0, Lean t1–t3)'),
        ('front2_inv_trace_blown_stars', 'Inverse-Trace 1/tr_s Stars (0-leverage blowup)'),
        ('front2_natural_unit_stars', 'Front 2 Natural-Unit K/A/R + Dom2 Stars (Lean t4–t7)'),
    ]:
        rd = rstar_arms_raw.get(rk)
        if isinstance(rd, dict):
            receiver_star_simulator.append({
                'id': rk,
                'label': rlbl,
                'tube_closed_pct': round(float(rd.get('unseen_tube_closed_pct', 0.0)), 2),
                'clean_drift': round(float(rd.get('unseen_clean_drift_rms', 0.0)), 4),
                'dna_survived_3': round(float(rd.get('delicate_dna_survived_of_10', 0.0)), 2),
                'climb_leak': round(float(rd.get('m_a_rise_climb_add_leak', 0.0)), 4),
                'k_drift': round(float(rd.get('k_anchor_level_drift', 0.0)), 4),
                'receiver_sep_g': round(float(rd.get('receiver_separation_G', 0.0)), 3),
                'dom2_acc_pct': round(float(rd.get('unseen_symbolic_pair_acc_pct', 0.0)), 1),
            })

    return {
        'matrix_selectivity': matrix_selectivity,
        'uv_arms': uv_arms,
        'fisher_arms': fisher_arms,
        'track2_routes': track2_routes,
        'track2_funnel': track2_funnel,
        'track3_gates': track3_gates,
        'track3_bars': track3_bars,
        'track4_heads': track4_heads,
        'track4_cascade': track4_cascade,
        'track5_masks': track5_masks,
        'track5_relay': track5_relay,
        'track6_polarity': track6_polarity,
        'track6_transfer': track6_transfer,
        'track1b_slices': track1b_slices,
        'track1b_simulator': track1b_simulator,
        'receiver_star_simulator': receiver_star_simulator,
        'lean_witness': combined_witness,
        'lean_theorems': theorems,
        'lean_theorem_count': len(theorems),
        'lean_sorry_count': sorry_count,
    }


def _resolve_run_dir(default_run_dir: Path, follow_file: Path | None) -> Path:
    if follow_file is not None and follow_file.is_file():
        try:
            raw = follow_file.read_text(encoding='utf-8').strip()
            if raw:
                cand = Path(raw)
                if not cand.is_absolute():
                    cand = (REPO / cand).resolve()
                if cand.is_dir():
                    return cand
        except OSError:
            pass
    return default_run_dir


def _compact_track1a_eval_summary(eval_path: Path) -> dict[str, Any] | None:
    """Load compact post-run Track I-A unseen Half-1 & cross-domain summary once `summary.json` is written."""
    if not eval_path.is_file():
        return None
    doc = _safe_json(eval_path)
    if not doc:
        return None
    g2 = doc.get('gguf_audit_best_pass2') or {}
    g4_f = doc.get('gguf_audit_final_pass4') or {}
    ut = doc.get('unseen_clean60_half1_manifold_tube') or {}
    id_nat = doc.get('identical_tokens_unseen_native_summary') or {}
    cd = doc.get('cross_domain_90_prompts') or {}
    ord_s = doc.get('ordinary_30_live_summary_best_pass2') or {}
    ord_sp = doc.get('ordinary_30_computational_spillover_best_pass2') or {}
    c60_g = doc.get('clean60_greedy_diagnostic_best_pass2') or {}

    arms_summary = []
    for label, arm_k, cd_k, g_doc in [
        ('best.gguf (Pass 2 · Selected)', 'track1a_v3_best_pass2', 'best_pass2', g2),
        ('current.gguf (Pass 4 · Final)', 'track1a_v3_final_pass4', 'final_pass4', g4_f),
    ]:
        u_a = ut.get(arm_k) or {}
        c_a = cd.get(cd_k) or {}
        p2_a = c_a.get('physics_p2_dollar_safe_audit') or {}
        st_a = (c_a.get('round3b_strict_partner_and_family_audit') or {})
        c30_a = st_a.get('cond30_strict_audit') or {}
        p12_a = st_a.get('symbolic_12_pairs') or {}
        da_dom = ((c_a.get('dna_and_arith') or {}).get('by_domain') or {})
        sym_a = c_a.get('symbolic_unseen_half1') or {}
        arms_summary.append({
            'label': label,
            'sha12': str(g_doc.get('model_sha256', ''))[:12],
            'changed_tensors_of_69': g_doc.get('target_changed_tensors'),
            'non_core69_exact_of_532': g_doc.get('non_editable_exact'),
            'med_dw_pct': g_doc.get('cumulative_median_dw_pct_all69'),
            'max_dw_pct': g_doc.get('cumulative_max_dw_pct'),
            'max_tensor': g_doc.get('cumulative_max_tensor'),
            'med_stable_rank': g_doc.get('median_dw_stable_rank_changed'),
            'unseen_tube_excess_closed_pct': u_a.get('unseen_half1_median_tube_excess_closed_pct'),
            'unseen_hull_sq_closed_pct': u_a.get('unseen_half1_median_hull_sq_err_closed_pct'),
            'unseen_donor_mean_sq_closed_pct': u_a.get('unseen_half1_median_donor_mean_sq_err_closed_pct'),
            'unseen_right_rms': u_a.get('unseen_half1_right_step_rms_over_turn'),
            'unseen_sel_act_right_x': u_a.get('unseen_half1_selectivity_active_over_right_x'),
            'unseen_sel_act_intact_x': u_a.get('unseen_half1_selectivity_active_over_intact_x'),
            'p2_dollar_safe_16': p2_a.get('dollar_safe_exact_of_16'),
            'p2_kept_new_lost': [p2_a.get('kept_of_8'), p2_a.get('new_of_8'), p2_a.get('lost_of_8')],
            'cond30_full_exact_30': c30_a.get('full_exact_answers_of_30'),
            'cond30_end_rule_30': c30_a.get('ended_with_rule_of_30'),
            'dna_exact_10': (da_dom.get('antiparallel_dna_indel_frame') or {}).get('exact'),
            'arith3d_exact_10': (da_dom.get('nonframe_3digit_alternating_arith') or {}).get('exact'),
            'sym_h1_task_24': sym_a.get('task_exact'),
            'sym_h1_pairs_12': p12_a.get('both_tasks_right_of_12'),
        })

    return {
        'completed_at_ct': doc.get('completed_at_ct'),
        'prospective_predictions_audit': doc.get('prospective_predictions_audit'),
        'arms': arms_summary,
        'per_tensor_69_pass2': g2.get('per_tensor_69') or [],
        'by_sublayer_pass2': g2.get('by_sublayer') or {},
        'by_window_pass2': g2.get('by_window') or {},
        'native_identical_tokens_summary': id_nat,
        'ordinary_verifiable_ok_of_18': ord_s.get('edited_verifiable_ok'),
        'ordinary_resp_rms_all30': ((ord_sp.get('ordinary_response_rms_move_over_turn') or {}).get('all_30') or {}).get('median_1_69'),
        'ordinary_prompt_rms': (ord_sp.get('ordinary_prompt_rms_move_over_turn') or {}).get('median_1_69'),
        'clean60_unseen_greedy_complete_30': (c60_g.get('half1_unseen_all_30') or {}).get('edited_greedy_complete'),
        'clean60_unseen_stock_complete_30': (c60_g.get('half1_unseen_all_30') or {}).get('stock_greedy_complete'),
    }


def _load_four_mate_receiver_readout() -> dict[str, Any] | None:
    """Load peer Four-Mate Receiver Control readout (`receiver_star_summary.json` or `result.json`) if present."""
    for fn in ('receiver_star_summary.json', 'result.json'):
        p = FOUR_MATE_READOUT_DIR / fn
        if p.is_file():
            doc = _safe_json(p)
            if doc:
                return doc
    return None


def load_live_track_snapshot(run_dir: Path) -> dict[str, Any]:
    """Read live Track `live-progress.json` and latest `pass-<p>/build.jsonl` without blocking."""
    four_mate = _load_four_mate_receiver_readout()
    if "reserved-40" in str(run_dir.resolve()).lower() or not run_dir.is_dir():
        return {
            'exists': False,
            'run': run_dir.name,
            'status': 'preparing',
            'phase': 'awaiting_launch',
            'current_pass': 0,
            'best_pass': 0,
            'completed_matrices': 0,
            'total_matrices': 70,
            'blocks': [],
            'passes': [],
            'post_run_eval': None,
            'four_mate_readout': four_mate,
        }

    prog = _safe_json(run_dir / 'live-progress.json')
    if not prog:
        result = _safe_json(run_dir / "result.json")
        steps = [step for step in (result.get("steps") or [])
                 if isinstance(step, dict) and "pass_idx" in step and "dist_to_correct" in step]
        if steps:
            prog = {
                "archived": True,
                "status": "complete",
                "phase": "archived",
                "done": True,
                "format": result.get("format"),
                "current_pass": steps[-1]["pass_idx"],
                "best_pass": result.get("best_step"),
                "updated_at_ct": result.get("completed_at_ct"),
                "initial_distance": result.get("initial_distance_to_correct_answer_trace"),
                "passes": steps,
            }
    cur_pass = int(prog.get('current_pass', 0) or 0)
    blocks = list(prog.get('matrices') or [])
    if not prog.get('archived') and not blocks and cur_pass >= 1:
        bpath = run_dir / f'pass-{cur_pass}' / 'build.jsonl'
        if bpath.is_file():
            try:
                blocks = [
                    json.loads(ln)
                    for ln in bpath.read_text(encoding='utf-8').splitlines()
                    if ln.strip()
                ]
            except (OSError, json.JSONDecodeError):
                blocks = []

    post_eval = _compact_track1a_eval_summary(TRACK1A_EVAL_PATH)

    raw_status = str(prog.get('status', 'running'))
    raw_phase = str(prog.get('phase', 'initializing'))
    ev_path = run_dir / 'observability' / 'events.jsonl'
    if raw_status == 'running' and not (run_dir / 'result.json').is_file() and ev_path.is_file():
        try:
            lines = [ln for ln in ev_path.read_text(encoding='utf-8').splitlines()[-8:] if ln.strip()]
            for ln in reversed(lines):
                ev_obj = json.loads(ln)
                ev_st = str(ev_obj.get('status') or (ev_obj.get('attributes') or {}).get('status') or '')
                if ev_st.upper() == 'FAILED':
                    err_nm = str(ev_obj.get('error') or (ev_obj.get('attributes') or {}).get('error') or 'error')
                    raw_status = 'failed'
                    if not raw_phase.lower().startswith('failed'):
                        raw_phase = f'FAILED ({err_nm}) at {raw_phase}'
                    break
        except (OSError, json.JSONDecodeError):
            pass

    if not prog and raw_status == 'running':
        raw_status = 'preparing'
        raw_phase = 'awaiting_launch'
    return {
        'exists': True,
        'archived': bool(prog.get('archived')),
        'initial_distance': prog.get('initial_distance'),
        'run': str(prog.get('run', run_dir.name)),
        'format': str(prog.get('format', 'layerwise-harmony/3')),
        'status': raw_status,
        'phase': raw_phase,
        'done': bool(prog.get('done', False)),
        'current_pass': cur_pass,
        'best_pass': int(prog.get('best_pass', 0) or 0),
        'completed_matrices': int(prog.get('completed_matrices', len(blocks)) or len(blocks)),
        'total_matrices': int(prog.get('total_matrices', 70) or 70),
        'updated_at_ct': str(prog.get('updated_at_ct', '')),
        'blocks': blocks,
        'passes': list(prog.get('passes') or []),
        'post_run_eval': post_eval,
        'four_mate_readout': four_mate,
    }


HTML_PAGE = r"""<!doctype html>
<html lang="en" data-theme="day">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stars of influence &amp; 69-core Fisher observatory · Torad Labs</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Ccircle cx='12' cy='12' r='7' fill='%23095e52'/%3E%3C/svg%3E">
<script>
(function() {
  try {
    var saved = localStorage.getItem("torad-theme");
    if (saved === "day" || saved === "night" || saved === "temple") {
      document.documentElement.dataset.theme = saved;
    } else {
      document.documentElement.dataset.theme = "day";
    }
  } catch (_e) {
    document.documentElement.dataset.theme = "day";
  }
})();
</script>
<link rel="stylesheet" href="/torad-kit/tokens.css">
<link rel="stylesheet" href="/torad-kit/components/bundle.css">
<script src="/torad-kit/react-globals.js"></script>
<script src="/torad-kit/components/bundle.js"></script>
<script src="/torad-kit/workspaces.js"></script>
<style>
  :root {
    --layout-wide: 100%;
    --frame-max: 100%;
    --layout-measure: clamp(7.5rem, 18vw, 15rem);
    --layout-gutter: clamp(var(--step-5), 3vw, var(--step-16));
  }
  /* Group by space; keep the kit's focus ring and forced-colour edges. */
  @media (forced-colors: none) {
    #root {
      --line: var(--step-none);
      --control-fill: var(--selected-fill);
    }
  }
  @media (max-width: 23.75rem) {
    #root nav { --step-6: var(--gap-hug); }
  }
  @media (min-width: 46.875rem) {
    #root { --step-6: var(--gap-heading); }
  }
  @media (min-width: 118.75rem) {
    #root { --step-6: var(--gap-block); --step-4: var(--step-5); }
  }

  html, body {
    margin: 0;
    min-height: 100%;
    background: var(--ground);
    color: var(--ink-strong);
    font-family: var(--font-sans);
  }
  [hidden] {
    display: none !important;
  }
  .io-stack {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--gap-heading);
    min-width: 0;
  }
  .io-summary-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: var(--step-4) var(--gap-block);
    padding-block: var(--gap-text);
    --measure: 100%;
    --plot-fill: var(--info);
    --layout-bars: var(--size-track);
  }
  .io-metric-card {
    display: grid;
    grid-row: span 3;
    grid-template-rows: subgrid;
    grid-template-columns: minmax(0, 1fr);
    align-items: end;
    min-width: 0;
    font-variant-numeric: tabular-nums;
  }
  .io-reading { display: grid; gap: var(--step-3); align-self: start; }
  .io-reading strong { line-height: var(--leading-tight); }
  .io-metric-card > :last-child { align-self: start; color: var(--ink-quiet); text-wrap: pretty; }
  .io-bars-axis { display: flex; justify-content: space-between; gap: var(--gap-hug); flex-wrap: wrap; }
  @media (min-width: 118.75rem) {
    .io-summary-grid { column-gap: var(--gap-section); padding-block: var(--gap-heading); }
  }
  @media (max-width: 74.375rem) {
    .io-summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .io-metric-card:nth-child(n+3) { margin-block-start: var(--step-4); }
  }
  @media (max-width: 38rem) {
    .io-summary-grid { grid-template-columns: minmax(0, 1fr); }
    .io-metric-card + .io-metric-card { margin-block-start: var(--gap-text); }
    .io-reading { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; }
  }
  @media (max-width: 23.75rem) {
    .io-reading { display: grid; }
  }
  .io-pass-history {
    display: grid;
    gap: var(--gap-hug);
    --layout-bars: var(--step-3);
  }
  .io-pass-values { display: flex; gap: var(--step-1); }
  .io-pass-values > span { flex: 1; text-align: center; }
  .io-header { display: grid; gap: var(--step-3); }
  .io-header-line { display: flex; align-items: baseline; flex-wrap: wrap; gap: var(--gap-hug) var(--gap-text); }
  .io-header h1 { text-wrap: balance; }
  @media (max-width: 32.5rem) {
    #canvas-3d { height: var(--size-bench); }
  }
  @media (min-width: 118.75rem) {
    .io-bench { --size-bench: clamp(26rem, 28vh, 40rem); }
    .io-bench-foot { font-size: var(--type-base); }
  }
  .io-pair-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--gap-text) var(--gap-block);
    align-items: stretch;
    padding-block: var(--step-4);
    min-width: 0;
  }
  @media (width < 68rem) { .io-pair-grid { grid-template-columns: minmax(0, 1fr); } }
  .io-figure-unit {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--gap-text);
    min-width: 0;
  }
  @media (min-width: 68rem) {
    .io-pair-grid:not(.io-history) > .io-figure-unit { grid-row: span 4; grid-template-rows: subgrid; }
    .io-pair-grid:not(.io-history) .io-bench { grid-row: 3; }
    .io-history { align-items: start; }
  }
  .io-unit-head h3 { margin: 0; text-wrap: balance; }
  .io-unit-head {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: var(--step-2) var(--step-3);
    min-width: 0;
  }
  .io-unit-sub {
    color: var(--ink-quiet);
  }
  .io-toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--step-3) var(--gap-text);
    min-width: 0;
  }
  .io-bench {
    background: var(--bench-screen);
    color: var(--bench-light);
    border-radius: var(--corner-surface);
    padding: var(--layout-panel);
    margin: 0;
    width: 100%;
    min-width: 0;
    box-sizing: border-box;
  }
  .io-bench-head {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: var(--gap-hug) var(--step-4);
    margin-bottom: var(--gap-text);
  }
  .io-bench-copy {
    color: var(--bench-copy);
  }
  .io-canvas {
    display: block;
    width: 100%;
    height: var(--size-bench);
    border-radius: var(--corner-control);
    touch-action: pan-y;
  }
  .io-canvas-compact {
    height: var(--size-bench-small);
  }
  .io-canvas-3d {
    height: var(--size-bench);
    cursor: grab;
    touch-action: none;
  }
  .io-canvas-3d:active {
    cursor: grabbing;
  }
  .io-canvas:focus-visible {
    outline: var(--ring) solid var(--die-face);
    outline-offset: var(--ring);
  }
  .io-bench-foot {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--gap-hug) var(--step-4);
    margin-top: var(--gap-text);
    color: var(--bench-copy);
  }
  .io-meters-cell {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--step-3);
    align-content: start;
    min-width: 0;
  }
  .io-colophon {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: var(--step-3) var(--step-6);
    padding-top: var(--step-4);
    color: var(--ink-faint);
  }
</style>
</head>
<body>
<div id="root"></div>
<script>
(function() {
"use strict";
const T = window.Torad;
const R = window.React;
const h = R.createElement;



const SECTION_TABS = [
  "69-core",
  "Factorized U × V",
  "Relay & polarity",
  "Lean 4 proofs",
  "All"
];

const HASH_TO_TAB = {
  "live": "69-core",
  "folio-1": "69-core",
  "uv": "Factorized U × V",
  "folio-2": "Factorized U × V",
  "relay": "Relay & polarity",
  "folio-3": "Relay & polarity",
  "lean": "Lean 4 proofs",
  "folio-4": "Lean 4 proofs",
  "all": "All",
  "folio-all": "All"
};

const TAB_TO_HASH = {
  "69-core": "live",
  "Factorized U × V": "uv",
  "Relay & polarity": "relay",
  "Lean 4 proofs": "lean",
  "All": "all"
};

const THEME_LABELS = { day: "Day", night: "Night", temple: "Temple" };
const LABEL_TO_THEME = { Day: "day", Night: "night", Temple: "temple" };

const BENCH_LINKS = window.Workspaces.links;

const ARM_NAMES = {
  tube69_target_only: "69-Core Target-Only Tube (No Fisher)",
  tube69_clean_prose8_fisher: "69-Core Clean + Prose-8 Fisher",
  fisher_star_69core: "69-Core Fisher + Double-Counted Star",
  composed_fisher_star_69_plus_sym_z23: "Composed 69-Core + Symbolic Z2/Z3",
  stock_reference: "Stock Gemma 4 E2B Reference",
  symU_x_symV: "Symbolic U × Whitened Symbolic V",
  symU_x_rawV: "Symbolic U × Raw Unwhitened V",
  hv1U_x_hv1V: "Harmony-v1 U × Harmony-v1 V",
  hv1U_x_symV: "Chimera · Harmony-v1 U × Symbolic V",
  symU_x_hv1V: "Reverse · Symbolic U × Harmony-v1 V",
  symU_x_iter3V: "Alien-Key · Symbolic U × iter3 V",
  iter3U_x_symV: "Chimera · iter3 U × Symbolic V",
  randGpostU_x_symV: "Null Output · Orthogonal Random U × Sym V",
  swap_U_across_Z2_Z3: "Swap U Across Zone II (L13) & Zone III",
  transplant_U_to_late_L28_31: "Transplant U to Late Layers 28–31",
  Z2_U_null_L14_KV: "Zone II U in L14 KV Nullspace",
  Z3_U_only_Stage2_Q196: "Zone III U Restricted to Q-Receiver (196-D)",
  Z3_U_only_Stage2_FFN1340: "Zone III U Restricted to FFN (1340-D)",
  neg_iter3U_x_symV: "Phase-Inverted · −iter3 U × Symbolic V"
};

function humanArm(id) {
  if (ARM_NAMES[id]) return ARM_NAMES[id];
  return String(id || "").replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
}

function uniqueLabels(items, fn) {
  const seen = new Map();
  return items.map(item => {
    const base = String(fn(item) || "Arm");
    const count = seen.get(base) || 0;
    seen.set(base, count + 1);
    return count === 0 ? base : `${base} (${count + 1})`;
  });
}

function humanRunTitle(runName) {
  const r = String(runName || "");
  if (r.includes("v4") || r.includes("deadzone")) return "Track I-B · Stock-Dead-Zone 69-Core Fisher";
  if (r.includes("v6")) return "Track I-D · Stock-zero dead zone";
  if (r.includes("v5")) return "Track I-C · Relational 69-Core Fisher";
  if (r.includes("v3")) return "Track I-A · Multi-Context 69-Core Fisher";
  return r || "69-Core Multi-Context Fisher Run";
}

function humanPhase(phase, status) {
  const p = String(phase || "");
  if (status === "failed" || p.toUpperCase().startsWith("FAILED")) return p;
  if (p === "awaiting_launch") return "Awaiting native solver launch";
  if (p === "initializing") return "Initializing model & baseline capture";
  const m = p.match(/^pass_(\d+)_building$/);
  if (m) return `Pass ${m[1]} · Solving 69 core matrices`;
  const me = p.match(/^pass_(\d+)_evaluating$/);
  if (me) return `Pass ${me[1]} · Evaluating full-path trace distance`;
  return p.replace(/_/g, " ") || "Ready";
}

function formatChicagoTime(isoStr) {
  if (!isoStr) return "Live 1.5s poll";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr);
  try {
    return "Updated " + d.toLocaleTimeString("en-US", {
      timeZone: "America/Chicago",
      hour: "numeric",
      minute: "2-digit",
      second: "2-digit"
    }) + " CT";
  } catch (_e) {
    return String(isoStr);
  }
}

function medianOf(arr) {
  if (!arr.length) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function clamp01(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(1, n));
}

function resolveBenchPalette(canvas) {
  const cs = window.getComputedStyle(canvas);
  const pick = (name, fallback) => (cs.getPropertyValue(name) || "").trim() || fallback;
  const fontSans = pick("--font-sans", '"Torad", system-ui, sans-serif');
  const px = window.matchMedia("(min-width: 118.75rem)").matches ? 16 : 13;
  const fontMono = pick("--font-mono", '"JetBrains Mono", ui-monospace, monospace');
  return {
    benchScreen: pick("--bench-screen", "#071f21"),
    benchLight: pick("--bench-light", "#f0faf6"),
    benchCopy: pick("--bench-copy", "#b2cfca"),
    dieFace: pick("--die-face", "#8ae1c6"),
    dieFree: pick("--die-free", "#183c3d"),
    dieEdge: pick("--die-edge", "#447572"),
    dieLine: pick("--die-line", "#0f4641"),
    dieAlert: pick("--die-alert", "#ffb99f"),
    verdigris: pick("--pig-verdigris", "#69dfc3"),
    prussian: pick("--pig-prussian", "#9ec9eb"),
    ormolu: pick("--pig-ormolu", "#f0c685"),
    vermilion: pick("--pig-vermilion", "#ffab99"),
    mono12: `500 ${px}px ${fontMono}`,
    monoBold12: `600 ${px}px ${fontMono}`,
    sans12: `500 ${px}px ${fontSans}`,
    sansBold13: `600 14px ${fontSans}`
  };
}

function prepCanvas(id) {
  const c = document.getElementById(id);
  if (!c) return { ctx: null, W: 0, H: 0, pal: null, canvas: null };
  const r = c.getBoundingClientRect();
  if (r.width < 16 || r.height < 16) return { ctx: null, W: 0, H: 0, pal: null, canvas: c };
  const ctx = c.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const pw = Math.round(r.width * dpr);
  const ph = Math.round(r.height * dpr);
  if (c.width !== pw || c.height !== ph) {
    c.width = pw;
    c.height = ph;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const pal = resolveBenchPalette(c);
  ctx.fillStyle = pal.benchScreen;
  ctx.fillRect(0, 0, r.width, r.height);
  return { ctx, W: r.width, H: r.height, pal, canvas: c };
}

function wrapTextLines(ctx, text, maxW) {
  const words = String(text || "").split(/\s+/);
  const lines = [];
  let cur = "";
  for (const w of words) {
    const cand = cur ? `${cur} ${w}` : w;
    if (cur && ctx.measureText(cand).width > maxW) {
      lines.push(cur);
      cur = w;
    } else {
      cur = cand;
    }
  }
  if (cur) lines.push(cur);
  return lines.length ? lines : [""];
}

function drawLegendItems(ctx, x0, maxW, y0, items, pal) {
  ctx.font = pal.mono12;
  let x = x0, y = y0, rows = 1;
  items.forEach(([col, txt]) => {
    const tw = ctx.measureText(txt).width + 24;
    if (x > x0 && x + tw > maxW) {
      x = x0;
      y += 18;
      rows += 1;
    }
    ctx.fillStyle = col;
    ctx.fillRect(x, y - 8, 8, 8);
    ctx.fillStyle = pal.benchCopy;
    ctx.fillText(txt, x + 12, y);
    x += tw;
  });
  return rows;
}

function drawStaggeredTicks(ctx, ticks, yBase, minGap, pal) {
  ctx.font = pal.mono12;
  let prevRight0 = -999, prevRight1 = -999;
  const needStagger = ticks.length > 1 && ((ticks[1].x - ticks[0].x) < minGap);
  ticks.forEach((t, idx) => {
    const tw = ctx.measureText(t.text).width;
    const row = needStagger ? (idx % 2) : 0;
    const lx = t.x - tw * 0.5;
    if (row === 0 && lx < prevRight0 + 4) return;
    if (row === 1 && lx < prevRight1 + 4) return;
    ctx.fillStyle = t.color || pal.benchCopy;
    ctx.fillText(t.text, lx, yBase + row * 14);
    if (row === 0) prevRight0 = lx + tw;
    else prevRight1 = lx + tw;
  });
}

function proj3D(p, W, H, yaw, pitch) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = p[0] * cy - p[2] * sy;
  const z1 = p[0] * sy + p[2] * cy;
  const y2 = p[1] * cp - z1 * sp;
  const z2 = p[1] * sp + z1 * cp;
  const sc = Math.min(W, H) * 0.30 * (4.4 / (4.4 + z2 * 0.42));
  return { x: W * 0.5 + x1 * sc, y: H * 0.58 - y2 * sc, z: z2 };
}

function arrow3D(ctx, W, H, a, b, color, width, yaw, pitch) {
  const p0 = proj3D(a, W, H, yaw, pitch);
  const p1 = proj3D(b, W, H, yaw, pitch);
  return drawProjectedArrow(ctx, p0, p1, color, width);
}

function drawProjectedArrow(ctx, p0, p1, color, width) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(p0.x, p0.y);
  ctx.lineTo(p1.x, p1.y);
  ctx.stroke();
  const ang = Math.atan2(p1.y - p0.y, p1.x - p0.x);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(p1.x, p1.y);
  ctx.lineTo(p1.x - 9 * Math.cos(ang - 0.35), p1.y - 9 * Math.sin(ang - 0.35));
  ctx.lineTo(p1.x - 9 * Math.cos(ang + 0.35), p1.y - 9 * Math.sin(ang + 0.35));
  ctx.closePath();
  ctx.fill();
  return p1;
}

function placeDeCollidedLabels(ctx, labels, W, H, minLabelY, pal) {
  ctx.font = pal.mono12;
  const placed = [];
  const gapY = 22;
  labels.forEach(lb => {
    const tw = ctx.measureText(lb.text).width;
    let x = Math.max(8, Math.min(W - tw - 8, lb.x));
    let y = Math.max(minLabelY, Math.min(H - 10, lb.y));
    const preferred = y;
    for (let i = 0; i < 2 * H / gapY; i++) {
      const next = preferred + Math.ceil(i / 2) * (i % 2 ? gapY : -gapY);
      if (next < minLabelY || next > H - 10) continue;
      if (placed.some(q => x < q.x + q.w + 8 && x + tw + 8 > q.x && Math.abs(next - q.y) < gapY)) continue;
      if (labels.some(q => q.ax > x - 6 && q.ax < x + tw + 6 && Math.abs(next - 5 - q.ay) < 12)) continue;
      y = next;
      break;
    }
    if (typeof lb.ax === "number" && typeof lb.ay === "number") {
      const nearX = x + tw * 0.5 > lb.ax ? x - 2 : x + tw + 2;
      if (Math.hypot(nearX - lb.ax, (y - 4) - lb.ay) > 10) {
        ctx.strokeStyle = pal.dieEdge;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(lb.ax, lb.ay);
        ctx.lineTo(nearX, y - 4);
        ctx.stroke();
      }
    }
    placed.push({ x, y, w: tw });
    ctx.fillStyle = pal.benchScreen;
    ctx.fillRect(x - 2, y - 15, tw + 4, 19);
    ctx.fillStyle = lb.color || pal.benchLight;
    ctx.fillText(lb.text, x, y);
  });
}

/* ===================================================================== */
/* 11+1 INTERACTIVE 2D/3D BENCH-SCREEN CANVAS INSTRUMENTS                */
/* ===================================================================== */
function drawReceiverStarsCanvas(staticData, liveData, metricMode, selectedCol) {
  const { ctx, W, H, pal } = prepCanvas("canvas-receiver-stars");
  if (!ctx) return;
  const rows = (staticData && staticData.receiver_star_simulator) || [];
  if (!rows.length) {
    ctx.fillStyle = pal.benchCopy;
    ctx.font = pal.sansBold13;
    ctx.fillText("Loading coupled BF16 K/A/R receiver-star simulator…", 18, H * 0.48);
    return;
  }
  const isLeak = metricMode === "Cross-talk & K-drift";
  const legendSpec = isLeak
    ? [[pal.dieAlert, "Climb→Avail leak"], [pal.ormolu, "K-anchor drift"], [pal.verdigris, "10× Clean drift"]]
    : [[pal.prussian, "Unseen tube closed %"], [pal.verdigris, "Unseen Dom-2 Symbolic %"]];
  const legRows = drawLegendItems(ctx, 44, W - 12, 18, legendSpec, pal);
  const pad = { l: 48, r: 16, t: 16 + legRows * 20, b: 36 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

  ctx.strokeStyle = pal.dieEdge;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  const shortNames = ["I-A", "I-B", "I-C", "I-D (r=0)", "1/tr_s", "Front 2"];
  const n = rows.length;
  const slotW = plotW / Math.max(n, 1);

  if (isLeak) {
    const maxV = Math.max(1.5, ...rows.map(r => Math.max(r.climb_leak || 0, r.k_drift || 0, (r.clean_drift || 0) * 10))) * 1.12;
    const yOf = v => H - pad.b - (Math.min(Math.max(v, 0), maxV) / maxV) * plotH;
    ctx.font = pal.mono12;
    ctx.fillStyle = pal.benchCopy;
    ctx.fillText(maxV.toFixed(1), 6, pad.t + 10);
    ctx.fillText("0.0", 10, H - pad.b);

    rows.forEach((r, idx) => {
      const x0 = pad.l + idx * slotW;
      if (r.label === selectedCol) {
        ctx.fillStyle = pal.dieFree;
        ctx.fillRect(x0 + 2, pad.t, slotW - 4, plotH);
      }
      const bw = Math.max(6, (slotW - 16) / 3);
      const vals = [
        [r.climb_leak || 0, pal.dieAlert],
        [r.k_drift || 0, pal.ormolu],
        [(r.clean_drift || 0) * 10, pal.verdigris]
      ];
      vals.forEach(([val, col], j) => {
        const py = yOf(val);
        const bh = Math.max(2, (H - pad.b) - py);
        ctx.fillStyle = col;
        ctx.fillRect(x0 + 6 + j * (bw + 2), py, bw, bh);
      });
      ctx.fillStyle = pal.benchCopy;
      ctx.font = pal.mono12;
      ctx.fillText(shortNames[idx] || r.id, x0 + 6, H - pad.b + 18);
    });
  } else {
    const maxV = 100.0;
    const yOf = v => H - pad.b - (Math.min(Math.max(v, 0), maxV) / maxV) * plotH;
    ctx.font = pal.mono12;
    ctx.fillStyle = pal.benchCopy;
    ctx.fillText("100%", 6, pad.t + 10);
    ctx.fillText("0%", 14, H - pad.b);

    rows.forEach((r, idx) => {
      const x0 = pad.l + idx * slotW;
      if (r.label === selectedCol) {
        ctx.fillStyle = pal.dieFree;
        ctx.fillRect(x0 + 2, pad.t, slotW - 4, plotH);
      }
      const bw = Math.max(8, (slotW - 16) / 2);
      const vals = [
        [r.tube_closed_pct || 0, pal.prussian],
        [r.dom2_acc_pct || 0, pal.verdigris]
      ];
      vals.forEach(([val, col], j) => {
        const py = yOf(val);
        const bh = Math.max(2, (H - pad.b) - py);
        ctx.fillStyle = col;
        ctx.fillRect(x0 + 8 + j * (bw + 3), py, bw, bh);
      });
      ctx.fillStyle = pal.benchCopy;
      ctx.font = pal.mono12;
      ctx.fillText(shortNames[idx] || r.id, x0 + 6, H - pad.b + 18);
    });
  }
}

function drawLiveCanvas(liveData, liveMetric, showDzHighlight, inspectedPos) {
  const { ctx, W, H, pal } = prepCanvas("canvas-live");
  if (!ctx) return;

  if (!liveData || !liveData.blocks || liveData.blocks.length <= 1) {
    const isFail = liveData && liveData.status === "failed";
    ctx.fillStyle = isFail ? pal.dieAlert : pal.benchCopy;
    ctx.font = pal.sansBold13;
    const msg = liveData
      ? (isFail ? `Run halted: ${liveData.phase}` : `${humanPhase(liveData.phase, liveData.status)} — awaiting first solved matrix…`)
      : "Connecting to live GPU-0 solver telemetry…";
    const lines = wrapTextLines(ctx, msg, Math.max(140, W - 36));
    lines.forEach((ln, idx) => ctx.fillText(ln, 18, H * 0.45 + idx * 20));
    return;
  }

  const blks = liveData.blocks.filter(b => b.position > 0);
  const n = 69;

  const isFisherMode = liveMetric === "Fisher scales" || liveMetric === "Fisher β_c & β_bg";
  const isWeightMode = liveMetric === "Weight shift" || liveMetric === "Weight dW/W & drift";
  const legendSpec = isFisherMode
    ? [[pal.prussian, "Clean-60 scale"], [pal.ormolu, "Prose-8 scale"], ...(showDzHighlight ? [[pal.dieEdge, "Dead-Zone active"]] : [])]
    : isWeightMode
      ? [[pal.prussian, "Weight shift %"], [pal.verdigris, "10× Clean drift"], [pal.ormolu, "10× Prose-8 drift"]]
      : [[pal.dieFace, "Squared gap closed %"], [pal.dieAlert, "Regression"]];

  const legRows = drawLegendItems(ctx, 46, W - 12, 18, legendSpec, pal);
  const pad = { l: 46, r: 16, t: 16 + legRows * 20, b: 30 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const xOf = idx => pad.l + ((idx + 0.5) / n) * plotW;

  ctx.strokeStyle = pal.dieEdge;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  if (inspectedPos !== null && inspectedPos >= 1 && inspectedPos <= 69) {
    const ix = xOf(inspectedPos - 1);
    ctx.fillStyle = pal.dieFree;
    ctx.fillRect(ix - (plotW / n) * 0.5, pad.t, plotW / n, plotH);
  }

  if (isFisherMode) {
    const maxB = Math.max(2.4, ...blks.map(b => Math.max(b.beta_eff || 0, b.beta_bg_eff || 0))) * 1.1;
    const yOf = v => H - pad.b - (Math.min(v, maxB) / maxB) * plotH;
    ctx.strokeStyle = pal.dieEdge;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yOf(1.0));
    ctx.lineTo(W - pad.r, yOf(1.0));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = pal.mono12;
    ctx.fillStyle = pal.benchCopy;
    ctx.fillText("1.0", 8, yOf(1.0) + 4);
    ctx.fillText(maxB.toFixed(1), 8, pad.t + 10);

    if (showDzHighlight) {
      blks.forEach(b => {
        const tf = b.tube_active_any_frac || ((b.loss_before_clean_dz || 0) > 0 ? 0.5 : 0);
        const bh = tf * plotH;
        if (bh > 0.5) {
          ctx.fillStyle = pal.dieEdge;
          ctx.fillRect(xOf(b.position - 1) - (plotW / n) * 0.38, H - pad.b - bh, (plotW / n) * 0.76, bh);
        }
      });
    }
    [["beta_eff", pal.prussian], ["beta_bg_eff", pal.ormolu]].forEach(([key, col]) => {
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      blks.forEach((b, idx) => {
        const px = xOf(b.position - 1), py = yOf(b[key] || 0);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });
  } else if (isWeightMode) {
    const maxV = Math.max(0.5, ...blks.map(b => Math.max(b.dw_over_w_pct || 0, (b.post_corr_drift_rms || 0) * 10, (b.post_bg_drift_rms || 0) * 10))) * 1.12;
    const yOf = v => H - pad.b - (Math.min(v, maxV) / maxV) * plotH;
    ctx.font = pal.mono12;
    ctx.fillStyle = pal.benchCopy;
    ctx.fillText(maxV.toFixed(1), 8, pad.t + 10);
    ctx.fillText("0.0", 8, H - pad.b);

    blks.forEach(b => {
      const dw = b.dw_over_w_pct || 0;
      const bh = (dw / maxV) * plotH;
      ctx.fillStyle = b.written ? pal.prussian : pal.dieFree;
      ctx.fillRect(xOf(b.position - 1) - (plotW / n) * 0.36, H - pad.b - bh, (plotW / n) * 0.72, Math.max(bh, 2));
    });
    [["post_corr_drift_rms", pal.verdigris], ["post_bg_drift_rms", pal.ormolu]].forEach(([key, col]) => {
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      blks.forEach((b, idx) => {
        const px = xOf(b.position - 1), py = yOf((b[key] || 0) * 10);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    });
  } else {
    const maxC = Math.max(40, ...blks.map(b => Math.abs(b.post_path_sq_closed_pct || 0))) * 1.1;
    const yZero = H - pad.b - 0.22 * plotH;
    ctx.strokeStyle = pal.dieEdge;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yZero);
    ctx.lineTo(W - pad.r, yZero);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = pal.mono12;
    ctx.fillStyle = pal.benchCopy;
    ctx.fillText("0%", 12, yZero + 4);
    ctx.fillText(`+${Math.round(maxC)}%`, 4, pad.t + 10);

    blks.forEach(b => {
      const v = b.post_path_sq_closed_pct || 0;
      const bh = (v / maxC) * (plotH * 0.74);
      ctx.fillStyle = v >= 0 ? pal.dieFace : pal.dieAlert;
      ctx.fillRect(xOf(b.position - 1) - (plotW / n) * 0.36, yZero - Math.max(0, bh), (plotW / n) * 0.72, Math.max(2, Math.abs(bh)));
    });
  }

  ctx.font = pal.mono12;
  ctx.fillStyle = pal.benchCopy;
  [0, 13, 27, 40, 55, 68].forEach(i => {
    const lbl = `${Math.floor((i + 1) / 2)}${(i + 1) % 2 === 0 ? "a" : "f"}`;
    ctx.fillText(lbl, xOf(i) - 10, H - 8);
  });
}

function drawStars3DCanvas(starMode, orbit) {
  const { ctx, W, H, pal } = prepCanvas("canvas-3d");
  if (!ctx) return;

  const modeKey = starMode === "No Fisher" ? "unfiltered" : ((starMode === "Double-counted" || starMode === "P_in double-count") ? "pin_double" : "fisher69");
  const legRows = drawLegendItems(ctx, 14, W - 14, 18, [
    [pal.prussian, "Capability response"],
    [pal.ormolu, "Prose-8 & background"],
    [pal.verdigris, "Selectivity axis"],
    ...(modeKey === "unfiltered" ? [[pal.dieAlert, "Background leak"]] : [])
  ], pal);
  const minLabelY = 18 + legRows * 20;

  const { yaw, pitch } = orbit;
  const labels = [];
  const contexts = [
    { name: "P2-A05", pos: [1.68, 0.28, 0.92], kind: "rel", off: [14, -4] },
    { name: "P2-B02", pos: [1.46, 0.14, 1.12], kind: "rel", off: [14, 18] },
    { name: "P2-C03", pos: [1.26, 0.34, 0.80], kind: "rel", off: [-84, -12] },
    { name: "DNA-Indel", pos: [1.18, 0.16, 1.08], kind: "dna", off: [-96, 16] },
    { name: "Sym-Z3", pos: [1.78, 0.40, 0.70], kind: "rel", off: [14, -18] },
    { name: "Arith30", pos: [0.08, 0.03, 1.72], kind: "bg", off: [-84, -10] },
    { name: "Prose-8", pos: [-0.08, -0.04, 1.98], kind: "bg", off: [-84, 18] },
    { name: "Cond30", pos: [0.16, 0.06, 1.52], kind: "bg", off: [14, -14] }
  ];

  contexts.forEach(c => {
    let resp;
    if (modeKey === "fisher69") {
      const act = Math.max(0, c.pos[0]) * 0.92;
      const leak = c.pos[2] * 0.04;
      resp = [c.pos[0] + 0.12 * act, c.pos[1] + act + leak, c.pos[2] + 0.03 * leak];
    } else if (modeKey === "unfiltered") {
      const flood = c.pos[2] * 0.72 + c.pos[0] * 0.45;
      resp = [c.pos[0] + 0.25 * flood, c.pos[1] + 0.55 * flood, c.pos[2] + 0.48 * flood];
    } else {
      const tiny = Math.max(0, c.pos[0]) * 0.09;
      resp = [c.pos[0] + 0.02 * tiny, c.pos[1] + tiny, c.pos[2]];
    }
    c.response = resp;
  });

  // Fit the entire projected scene below the wrapped legend at every orbit.
  const axes = [
    [[2.15, 0, 0], "Selectivity axis", pal.verdigris],
    [[0, 1.95, 0], "Output star", pal.prussian],
    [[0, 0, 2.15], "Background carrier", pal.vermilion]
  ];
  const ring = Array.from({length: 49}, (_, i) => {
    const t = i * Math.PI / 24;
    return [(modeKey === "pin_double" ? 0.38 : 1.55) * Math.cos(t), 0,
            (modeKey === "unfiltered" ? 1.85 : 0.28) * Math.sin(t)];
  });
  const origin = [0, 0, 0];
  const points = [origin, ...ring, ...axes.map(a => a[0]), ...contexts.flatMap(c => [c.pos, c.response])];
  const projected = points.map(p => proj3D(p, 1, 1, yaw, pitch));
  const xs = projected.map(p => p.x), ys = projected.map(p => p.y);
  const x0 = Math.min(...xs), y0 = Math.min(...ys);
  const dx = Math.max(...xs) - x0, dy = Math.max(...ys) - y0;
  const scale = Math.min((W - 64) / dx, (H - minLabelY - 100) / dy);
  const screen = new Map(points.map((point, i) => [point, {
    x: W / 2 + (projected[i].x - x0 - dx / 2) * scale,
    y: (H + minLabelY) / 2 - 20 + (projected[i].y - y0 - dy / 2) * scale
  }]));
  ctx.strokeStyle = modeKey === "unfiltered" ? pal.dieAlert : pal.dieEdge;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ring.forEach(v => ctx.lineTo(screen.get(v).x, screen.get(v).y));
  ctx.stroke();
  axes.forEach(([v, text, color]) => {
    const tip = drawProjectedArrow(ctx, screen.get(origin), screen.get(v), color, 2);
    labels.push({text, color, x: tip.x + 12, y: tip.y - 10, ax: tip.x, ay: tip.y});
  });
  contexts.forEach(c => {
    const p = screen.get(c.pos);
    const vecCol = c.kind === "bg"
      ? (modeKey === "unfiltered" ? pal.dieAlert : pal.ormolu)
      : (modeKey === "pin_double" ? pal.dieEdge : pal.prussian);
    drawProjectedArrow(ctx, p, screen.get(c.response), vecCol, c.kind === "bg" ? 2.0 : 2.4);
    ctx.fillStyle = c.kind === "bg" ? pal.ormolu : pal.dieFace;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 4.8, 0, Math.PI * 2);
    ctx.fill();
    const left = c.kind === "bg";
    const offset = W < 480 ? (left ? 38 : 64) : 26;
    const labelX = left ? p.x - 88 : p.x + c.off[0];
    labels.push({ text: c.name, x: labelX, y: p.y + offset + c.off[1],
      ax: p.x, ay: p.y, color: left ? pal.ormolu : pal.benchLight });
  });

  placeDeCollidedLabels(ctx, labels, W, H, minLabelY, pal);
}

function drawTrack1BCanvas(staticData, t1bMode, selectedSliceCol, selectedSimCol) {
  const { ctx, W, H, pal } = prepCanvas("canvas-track1b");
  if (!ctx || !staticData) return;

  if (t1bMode === "Lean r9 BF16 simulator (5)") {
    const sims = staticData.track1b_simulator || [];
    if (!sims.length) return;
    const legRows = drawLegendItems(ctx, 44, W - 12, 16, [
      [pal.prussian, "Unseen tube closed %"],
      [pal.verdigris, "10× selectivity (active/clean)"],
      [pal.dieAlert, "100× clean drift RMS"]
    ], pal);
    const pad = { l: 44, r: 16, t: 16 + legRows * 18, b: 44 };
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

    ctx.strokeStyle = pal.dieEdge;
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t);
    ctx.lineTo(pad.l, H - pad.b);
    ctx.lineTo(W - pad.r, H - pad.b);
    ctx.stroke();

    ctx.font = pal.mono12;
    ctx.fillStyle = pal.benchCopy;
    ctx.fillText("100%", 4, pad.t + 10);
    ctx.fillText("50%", 10, pad.t + plotH * 0.5 + 4);

    const shortSim = {
      sim_zero_radius_point_anchor: "Zero-R",
      sim_recentered_unfloored_1e4: "ReCtr 1e-4",
      sim_recentered_floored_0p05: "ReCtr 0.05",
      sim_stock_deadzone_69core: "Stock-DZ",
      sim_relational_attn_only_dz: "O-Only DZ"
    };
    const bw = plotW / sims.length;
    const ticks = [];
    sims.forEach((s, idx) => {
      const cx = pad.l + (idx + 0.5) * bw;
      if (selectedSimCol && s.label === selectedSimCol) {
        ctx.fillStyle = pal.dieFree;
        ctx.fillRect(pad.l + idx * bw + 2, pad.t, bw - 4, plotH);
      }
      const hTube = clamp01(s.tube_closed_pct / 100.0) * plotH;
      const hSel = clamp01((s.selectivity_x * 10) / 100.0) * plotH;
      const hDrift = clamp01(s.clean_drift) * plotH;

      ctx.fillStyle = pal.prussian;
      ctx.fillRect(cx - bw * 0.36, H - pad.b - hTube, bw * 0.22, Math.max(2, hTube));
      ctx.fillStyle = pal.verdigris;
      ctx.fillRect(cx - bw * 0.11, H - pad.b - hSel, bw * 0.22, Math.max(2, hSel));
      ctx.fillStyle = pal.dieAlert;
      ctx.fillRect(cx + bw * 0.14, H - pad.b - hDrift, bw * 0.22, Math.max(2, hDrift));

      ctx.fillStyle = pal.benchLight;
      ctx.font = pal.monoBold12;
      const txt = `+${s.tube_closed_pct.toFixed(0)}%`;
      ctx.fillText(txt, cx - ctx.measureText(txt).width * 0.5, H - pad.b - Math.max(hTube, hSel, hDrift) - 6);
      ticks.push({ x: cx, text: shortSim[s.id] || s.label.slice(0, 9), color: pal.benchCopy });
    });
    drawStaggeredTicks(ctx, ticks, H - pad.b + 16, 72, pal);
    return;
  }

  const rows = staticData.track1b_slices || [];
  if (!rows.length) return;
  const legRows = drawLegendItems(ctx, 44, W - 12, 16, [
    [pal.prussian, "H1 tube closed %"],
    [pal.dieFace, "Faraday P2 % (ca=0)"],
    [pal.dieAlert, "P2 % (ca>0 drift)"],
    [pal.ormolu, "DNA Indel %"]
  ], pal);
  const pad = { l: 44, r: 16, t: 16 + legRows * 18, b: 44 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

  ctx.strokeStyle = pal.dieEdge;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  ctx.font = pal.mono12;
  ctx.fillStyle = pal.benchCopy;
  ctx.fillText("100%", 4, pad.t + 10);
  ctx.fillText("50%", 10, pad.t + plotH * 0.5 + 4);

  const shortNames = {
    early_o: "P2 Early-O",
    all_o: "P2 All-O",
    p4_o: "P4 All-O",
    all_f: "P2 All-F",
    full_p2: "Full P2",
    full_p4: "Full P4"
  };
  const bw = plotW / rows.length;
  const ticks = [];

  rows.forEach((r, idx) => {
    const cx = pad.l + (idx + 0.5) * bw;
    if (selectedSliceCol && r.label === selectedSliceCol) {
      ctx.fillStyle = pal.dieFree;
      ctx.fillRect(pad.l + idx * bw + 2, pad.t, bw - 4, plotH);
    }
    const hTube = clamp01(r.tube_closed_pct / 100.0) * plotH;
    const hP2 = (r.p2_exact_16 / 16.0) * plotH;
    const hDna = (r.dna_exact_10 / 10.0) * plotH;

    ctx.fillStyle = pal.prussian;
    ctx.fillRect(cx - bw * 0.36, H - pad.b - hTube, bw * 0.22, Math.max(hTube, 2));
    ctx.fillStyle = r.climb_add === 0 ? pal.dieFace : pal.dieAlert;
    ctx.fillRect(cx - bw * 0.11, H - pad.b - hP2, bw * 0.22, Math.max(hP2, 2));
    ctx.fillStyle = pal.ormolu;
    ctx.fillRect(cx + bw * 0.14, H - pad.b - hDna, bw * 0.22, Math.max(hDna, 2));

    ctx.fillStyle = r.climb_add === 0 ? pal.dieFace : pal.dieAlert;
    ctx.font = pal.monoBold12;
    const scoreTxt = `${r.p2_exact_16}/16`;
    ctx.fillText(scoreTxt, cx - ctx.measureText(scoreTxt).width * 0.5, H - pad.b - hP2 - 6);

    ticks.push({ x: cx, text: shortNames[r.role] || r.label.slice(0, 10), color: pal.benchCopy });
  });
  drawStaggeredTicks(ctx, ticks, H - pad.b + 16, 76, pal);
}

function drawT1AWeightsCanvas(liveData, sublayerFilter) {
  const { ctx, W, H, pal } = prepCanvas("canvas-t1a-weights");
  if (!ctx) return;
  const ev = liveData && liveData.post_run_eval;
  if (!ev || !ev.per_tensor_69_pass2 || !ev.per_tensor_69_pass2.length) {
    ctx.fillStyle = pal.benchCopy;
    ctx.font = pal.sansBold13;
    ctx.fillText("Awaiting post-run summary.json 69-core weight energy profile…", 18, H * 0.5);
    return;
  }

  const rows = ev.per_tensor_69_pass2;
  const legRows = drawLegendItems(ctx, 44, W - 12, 16, [
    [pal.prussian, "Attention (1a..34a)"],
    [pal.ormolu, "Feed-forward (0f..34f)"],
    [pal.dieFree, "20..26 Conditioning Gate"]
  ], pal);
  const pad = { l: 42, r: 14, t: 16 + legRows * 18, b: 28 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const maxD = Math.max(0.4, ...rows.map(r => r.dw_over_w_pct || 0)) * 1.12;

  ctx.strokeStyle = pal.dieEdge;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  const xStart20 = pad.l + (39 / 69) * plotW, xEnd26 = pad.l + (53 / 69) * plotW;
  ctx.fillStyle = pal.dieFree;
  ctx.fillRect(xStart20, pad.t, xEnd26 - xStart20, plotH);

  ctx.font = pal.mono12;
  ctx.fillStyle = pal.benchCopy;
  ctx.fillText(`${maxD.toFixed(2)}%`, 4, pad.t + 10);

  const bw = plotW / Math.max(rows.length, 1);
  rows.forEach((r, idx) => {
    const isAttn = r.sublayer === "attn_output";
    const active = sublayerFilter === "All 69 matrices"
      || (sublayerFilter === "Attention (34)" && isAttn)
      || (sublayerFilter === "Feed-forward (35)" && !isAttn);
    const hVal = ((r.dw_over_w_pct || 0) / maxD) * plotH;
    ctx.fillStyle = !active ? pal.dieEdge : (isAttn ? pal.prussian : pal.ormolu);
    ctx.globalAlpha = active ? 1.0 : 0.28;
    ctx.fillRect(pad.l + idx * bw + bw * 0.12, H - pad.b - hVal, bw * 0.76, Math.max(1.5, hVal));
  });
  ctx.globalAlpha = 1.0;

  ctx.fillStyle = pal.benchCopy;
  ctx.font = pal.mono12;
  [[0, "0f"], [19, "10a"], [39, "20a"], [52, "26f"], [68, "34f"]].forEach(([idx, lbl]) => {
    ctx.fillText(lbl, pad.l + (idx + 0.5) * bw - 10, H - 8);
  });
}

function drawSelectivityCanvas(staticData) {
  const { ctx, W, H, pal } = prepCanvas("canvas-sel");
  if (!ctx || !staticData) return;
  const rows = staticData.matrix_selectivity || [];
  const legRows = drawLegendItems(ctx, 48, W - 12, 16, [
    [pal.dieFace, "Clean-Fisher whitened V (×)"],
    [pal.dieAlert, "Raw unwhitened V (~1.2× carrier)"]
  ], pal);
  const pad = { l: 48, r: 16, t: 18 + legRows * 18, b: 32 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const maxS = Math.max(16, ...rows.map(r => Math.max(r.whitened_sel, r.unwhitened_sel))) * 1.16;

  ctx.strokeStyle = pal.dieEdge;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  const bw = plotW / Math.max(rows.length, 1);
  rows.forEach((r, idx) => {
    const cx = pad.l + (idx + 0.5) * bw;
    const hW = (r.whitened_sel / maxS) * plotH;
    const hU = (r.unwhitened_sel / maxS) * plotH;
    ctx.fillStyle = pal.dieFace;
    ctx.fillRect(cx - bw * 0.34, H - pad.b - hW, bw * 0.31, Math.max(2, hW));
    ctx.fillStyle = pal.dieAlert;
    ctx.fillRect(cx + bw * 0.03, H - pad.b - hU, bw * 0.31, Math.max(2, hU));

    ctx.font = pal.mono12;
    ctx.fillStyle = pal.benchCopy;
    const mw = ctx.measureText(r.matrix).width;
    ctx.fillText(r.matrix, cx - mw * 0.5, H - 10);

    ctx.font = pal.monoBold12;
    ctx.fillStyle = pal.dieFace;
    const valTxt = `${r.whitened_sel.toFixed(1)}×`;
    ctx.fillText(valTxt, cx - bw * 0.18 - ctx.measureText(valTxt).width * 0.5, H - pad.b - hW - 6);
  });
}

function drawUvStars3DCanvas(staticData, uvGeomMode, selectedUvCol, orbit) {
  const { ctx, W, H, pal } = prepCanvas("canvas-uv-stars");
  if (!ctx || !staticData) return;
  const arms = staticData.uv_arms || [];

  const hud = uvGeomMode === "PLE shear & KV nullspace"
    ? "Stage 5C PLE Shear & L14 KV Nullspace: Swapping U across Z2/Z3 or into KV14-null rotates U out of receiver cone"
    : uvGeomMode === "Q (196-D) vs FFN (1340-D)"
      ? "Downstream Receiver Split: Q196 subspace carries rule addressing while FFN1340 carries direct magnitude"
      : "Stage 5B Factorized ΔW = U V^T: Whitened V gates Arith3D survival while receiver-aligned U drives Faraday P2";

  ctx.font = pal.sans12;
  const hudLines = wrapTextLines(ctx, hud, Math.max(140, W - 28));
  const boxH = 12 + hudLines.length * 17;
  ctx.fillStyle = pal.dieFree;
  ctx.fillRect(8, 8, W - 16, boxH);
  ctx.fillStyle = pal.dieFace;
  hudLines.forEach((ln, i) => ctx.fillText(ln, 14, 22 + i * 17));
  const minLabelY = boxH + 22;

  const { yaw, pitch } = orbit;
  const labels = [];
  const tipV = arrow3D(ctx, W, H, [0, 0, 0], [2.15, 0, 0], pal.verdigris, 1.7, yaw, pitch);
  const tipR = arrow3D(ctx, W, H, [0, 0, 0], [0, 2.05, 0], pal.prussian, 1.9, yaw, pitch);
  const tipS = arrow3D(ctx, W, H, [0, 0, 0], [0, 0, 2.15], pal.ormolu, 1.7, yaw, pitch);
  labels.push({ text: "V Gate (Arith survival)", x: tipV.x + 8, y: tipV.y + 12, color: pal.verdigris });
  labels.push({ text: "Q196 / KV14 Receiver U", x: tipR.x + 8, y: tipR.y - 4, color: pal.prussian });
  labels.push({
    text: uvGeomMode === "Q (196-D) vs FFN (1340-D)" ? "FFN1340 Direct Cone" : "PLE Shear / KV-Null",
    x: tipS.x + 8,
    y: tipS.y + 14,
    color: pal.ormolu
  });

  // Receiver acceptance ellipse in (V, U_recv) plane
  ctx.strokeStyle = pal.dieEdge;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = 0; i <= 44; i++) {
    const t = (i / 44) * Math.PI * 2;
    const pt = proj3D([1.35 * Math.cos(t), 1.35 * Math.sin(t), 0], W, H, yaw, pitch);
    if (i === 0) ctx.moveTo(pt.x, pt.y); else ctx.lineTo(pt.x, pt.y);
  }
  ctx.stroke();

  const focusIds = uvGeomMode === "PLE shear & KV nullspace"
    ? ["hv1U_x_symV", "swap_U_across_Z2_Z3", "transplant_U_to_late_L28_31", "Z2_U_null_L14_KV", "neg_iter3U_x_symV", "stock_reference"]
    : uvGeomMode === "Q (196-D) vs FFN (1340-D)"
      ? ["Z3_U_only_Stage2_Q196", "Z3_U_only_Stage2_FFN1340", "symU_x_symV", "hv1U_x_symV", "Z2_U_null_L14_KV"]
      : ["hv1U_x_symV", "symU_x_symV", "symU_x_rawV", "iter3U_x_symV", "symU_x_iter3V", "randGpostU_x_symV", "neg_iter3U_x_symV"];

  const shortArm = {
    stock_reference: "Stock",
    symU_x_symV: "symU×symV",
    symU_x_rawV: "symU×rawV",
    hv1U_x_hv1V: "hv1U×hv1V",
    hv1U_x_symV: "★ hv1U×symV",
    symU_x_hv1V: "symU×hv1V",
    symU_x_iter3V: "symU×iter3V",
    iter3U_x_symV: "iter3U×symV",
    randGpostU_x_symV: "randU×symV",
    swap_U_across_Z2_Z3: "Swap Z2↔Z3 (PLE)",
    transplant_U_to_late_L28_31: "Late L28–31",
    Z2_U_null_L14_KV: "L14 KV-Null",
    Z3_U_only_Stage2_Q196: "Stage2 Q196",
    Z3_U_only_Stage2_FFN1340: "Stage2 FFN1340",
    neg_iter3U_x_symV: "−iter3U (Inverted)"
  };

  arms.forEach(a => {
    const label = humanArm(a.id);
    const isSel = selectedUvCol === label || selectedUvCol === a.id;
    if (!isSel && !focusIds.includes(a.id)) return;

    const vGate = (a.arith_exact_10 / 10.0) * 1.85;
    const uRecv = (a.p2_exact_16 / 16.0) * 1.85 * (a.id.startsWith("neg_") ? -0.65 : 1.0);
    const isSheared = ["swap_U_across_Z2_Z3", "transplant_U_to_late_L28_31", "Z2_U_null_L14_KV", "symU_x_rawV"].includes(a.id);
    const isFfnCone = a.id === "Z3_U_only_Stage2_FFN1340";
    const zShear = isSheared ? 1.55 : (isFfnCone ? 1.45 : ((a.sym_op_rate || 0) / 100.0) * 0.85);
    const vec = [vGate, uRecv, zShear];

    const col = isSel
      ? pal.benchLight
      : (isSheared || a.arith_exact_10 < 4 ? pal.dieAlert : (a.p2_exact_16 >= 10 ? pal.dieFace : pal.ormolu));
    const tip = arrow3D(ctx, W, H, [0, 0, 0], vec, col, isSel ? 2.8 : 2.0, yaw, pitch);
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(tip.x, tip.y, isSel ? 5.5 : 4.0, 0, Math.PI * 2);
    ctx.fill();
    labels.push({
      text: `${shortArm[a.id] || a.id.slice(0, 12)} (${a.p2_exact_16}/16)`,
      x: tip.x + 7,
      y: tip.y + 4,
      color: isSel ? pal.benchLight : col
    });
  });

  placeDeCollidedLabels(ctx, labels, W, H, minLabelY, pal);
}

function drawTrack2RoutesCanvas(staticData) {
  const { ctx, W, H, pal } = prepCanvas("canvas-routes");
  if (!ctx || !staticData) return;
  const rows = staticData.track2_routes || [];
  const legRows = drawLegendItems(ctx, 48, W - 12, 16, [
    [pal.prussian, "Rule / binding (O→Q read)"],
    [pal.dieAlert, "Fact-order shortcut leak"],
    [pal.ormolu, "Physical quantity (Direct-FFN)"]
  ], pal);
  const pad = { l: 48, r: 16, t: 16 + legRows * 18, b: 44 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const maxV = Math.max(2.1, ...rows.map(r => Math.max(r.v1_read_over_direct, r.v2_read_over_direct))) * 1.12;

  ctx.strokeStyle = pal.dieEdge;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  const y1 = H - pad.b - (1.0 / maxV) * plotH;
  ctx.strokeStyle = pal.ormolu;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, y1);
  ctx.lineTo(W - pad.r, y1);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.font = pal.mono12;
  ctx.fillStyle = pal.ormolu;
  ctx.fillText("1.0× parity", Math.max(pad.l + 6, W - pad.r - 86), y1 - 6);

  const shortRoute = {
    "tables/request": "Request",
    "tables/fact_order": "Fact Order",
    "tables/binding": "Binding",
    "p2/plus_d": "Depth +d",
    "p2/plus_Q": "Loss +Q",
    "queue/position": "Queue Pos",
    "D1_base": "D1 Base"
  };

  const bw = plotW / Math.max(rows.length, 1);
  const ticks = [];
  rows.forEach((r, idx) => {
    const cx = pad.l + (idx + 0.5) * bw;
    const h1 = (r.v1_read_over_direct / maxV) * plotH;
    const h2 = (r.v2_read_over_direct / maxV) * plotH;
    const col1 = r.kind === "routing" ? pal.prussian : (r.kind === "order_leak" ? pal.dieAlert : pal.ormolu);
    ctx.fillStyle = col1;
    ctx.fillRect(cx - bw * 0.34, H - pad.b - h1, bw * 0.30, Math.max(2, h1));
    ctx.globalAlpha = 0.55;
    ctx.fillRect(cx + bw * 0.02, H - pad.b - h2, bw * 0.30, Math.max(2, h2));
    ctx.globalAlpha = 1.0;

    ctx.font = pal.mono12;
    ctx.fillStyle = col1;
    const vTxt = `${r.v1_read_over_direct.toFixed(2)}×`;
    ctx.fillText(vTxt, cx - ctx.measureText(vTxt).width * 0.5, H - pad.b - Math.max(h1, h2) - 6);
    ticks.push({ x: cx, text: shortRoute[r.key] || r.label.slice(0, 10), color: pal.benchCopy });
  });
  drawStaggeredTicks(ctx, ticks, H - pad.b + 16, 72, pal);
}

function drawTrack3BarsCanvas(staticData) {
  const { ctx, W, H, pal } = prepCanvas("canvas-track3");
  if (!ctx || !staticData) return;
  const rows = staticData.track3_bars || [];
  const legRows = drawLegendItems(ctx, 42, W - 12, 16, [
    [pal.dieFace, "24a H5 value alone (25/32 East)"],
    [pal.dieAlert, "Essential FFN gates (Hold → 0)"],
    [pal.prussian, "Non-blocking holds"]
  ], pal);
  const pad = { l: 42, r: 14, t: 18 + legRows * 18, b: 44 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

  ctx.strokeStyle = pal.dieEdge;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  const bw = plotW / Math.max(rows.length, 1);
  const ticks = [];
  rows.forEach((r, idx) => {
    const cx = pad.l + (idx + 0.5) * bw;
    const bh = (r.east_of_32 / 32.0) * plotH;
    const col = r.role === "head5"
      ? pal.dieFace
      : (r.role === "head" ? pal.dieEdge : (r.east_of_32 === 0 ? pal.dieAlert : pal.prussian));
    ctx.fillStyle = col;
    ctx.fillRect(cx - bw * 0.34, H - pad.b - Math.max(bh, 3), bw * 0.68, Math.max(bh, 3));

    if (r.east_of_32 > 0 && (bw >= 22 || r.role === "head5")) {
      ctx.font = pal.monoBold12;
      ctx.fillStyle = col;
      const s = String(r.east_of_32);
      ctx.fillText(s, cx - ctx.measureText(s).width * 0.5, H - pad.b - bh - 6);
    }
    const shortLbl = r.label.replace("Hold ", "");
    ticks.push({
      x: cx,
      text: shortLbl,
      color: (r.role === "head5" || r.east_of_32 === 0) ? pal.benchLight : pal.benchCopy
    });
  });
  drawStaggeredTicks(ctx, ticks, H - pad.b + 16, 32, pal);
}

function drawTrack4HeadsCanvas(staticData) {
  const { ctx, W, H, pal } = prepCanvas("canvas-track4");
  if (!ctx || !staticData) return;
  const rows = staticData.track4_heads || [];
  const legRows = drawLegendItems(ctx, 46, W - 12, 16, [
    [pal.dieFace, "Δ045 repair (21a H6 +2.60)"],
    [pal.prussian, "Other Δ045"],
    [pal.dieAlert, "Δ029 regression (24a H3 −4.70)"],
    [pal.ormolu, "Other Δ029"]
  ], pal);
  const pad = { l: 46, r: 14, t: 16 + legRows * 18, b: 48 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const maxAbs = Math.max(5.2, ...rows.map(r => Math.max(Math.abs(r.d_045_wrong), Math.abs(r.d_029_right)))) * 1.1;
  const yZero = pad.t + plotH * 0.44;
  const scaleY = (plotH * 0.48) / maxAbs;

  ctx.strokeStyle = pal.dieEdge;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, yZero);
  ctx.lineTo(W - pad.r, yZero);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.font = pal.mono12;
  ctx.fillStyle = pal.benchCopy;
  ctx.fillText("0", 22, yZero + 4);

  const bw = plotW / Math.max(rows.length, 1);
  const ticks = [];
  rows.forEach((r, idx) => {
    const cx = pad.l + (idx + 0.5) * bw;
    const hW = r.d_045_wrong * scaleY;
    const hR = r.d_029_right * scaleY;
    ctx.fillStyle = r.role === "r21_h6" ? pal.dieFace : pal.prussian;
    ctx.fillRect(cx - bw * 0.36, hW >= 0 ? yZero - hW : yZero, bw * 0.33, Math.max(Math.abs(hW), 2));
    ctx.fillStyle = r.role === "r24_h3" ? pal.dieAlert : pal.ormolu;
    ctx.fillRect(cx + bw * 0.03, hR >= 0 ? yZero - hR : yZero, bw * 0.33, Math.max(Math.abs(hR), 2));

    ticks.push({
      x: cx,
      text: `H${r.head}`,
      color: (r.role === "r21_h6" || r.role === "r24_h3") ? pal.benchLight : pal.benchCopy
    });
  });
  drawStaggeredTicks(ctx, ticks, H - pad.b + 15, 26, pal);

  ctx.font = pal.mono12;
  ctx.fillStyle = pal.dieFace;
  ctx.fillText("21a · Bank 13", pad.l + plotW * 0.12, H - 6);
  ctx.fillStyle = pal.dieAlert;
  ctx.fillText("24a · Bank 14", pad.l + plotW * 0.62, H - 6);
}

function drawTrack5MasksCanvas(staticData, t5MetricMode) {
  const { ctx, W, H, pal } = prepCanvas("canvas-track5");
  if (!ctx || !staticData) return;
  const rows = (staticData.track5_masks || []).filter(r => r.mask !== "0");
  const showWidening = t5MetricMode === "Contrast widening (Δd − Δf)";
  const legRows = drawLegendItems(ctx, 46, W - 12, 16, showWidening ? [
    [pal.dieFace, "Widening Δd − Δf (≥7/10 downhill)"],
    [pal.prussian, "Other Δd − Δf"],
    [pal.dieAlert, "Negative widening"]
  ] : [
    [pal.dieFace, "Standalone Δd ≥7/10 (Early O +4.24)"],
    [pal.prussian, "Other standalone Δd"],
    [pal.dieAlert, "Brake (−Δd)"],
    [pal.ormolu, "Marginal Δd on edited bg"]
  ], pal);
  const pad = { l: 46, r: 14, t: 16 + legRows * 18, b: 44 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const maxAbs = Math.max(5.8, ...rows.map(r => Math.max(Math.abs(r.dd_alone), Math.abs(r.dd_on_edited_bg), Math.abs(r.widening_d_minus_f)))) * 1.1;
  const yZero = pad.t + plotH * 0.74;
  const scaleY = (plotH * 0.68) / maxAbs;

  ctx.strokeStyle = pal.dieEdge;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, yZero);
  ctx.lineTo(W - pad.r, yZero);
  ctx.stroke();
  ctx.setLineDash([]);

  const shortMask = {
    "1": "Early O", "2": "Early F", "4": "Mid O", "8": "Mid F",
    "16": "Late O", "32": "Late F", "3": "All 0–19", "12": "All 20–26",
    "21": "All O", "42": "All F", "63": "Pass 2"
  };

  const bw = plotW / Math.max(rows.length, 1);
  const ticks = [];
  rows.forEach((r, idx) => {
    const cx = pad.l + (idx + 0.5) * bw;
    if (showWidening) {
      const hW = r.widening_d_minus_f * scaleY;
      ctx.fillStyle = r.downhill_of_10 >= 7 ? pal.dieFace : (r.widening_d_minus_f < 0 ? pal.dieAlert : pal.prussian);
      ctx.fillRect(cx - bw * 0.28, hW >= 0 ? yZero - hW : yZero, bw * 0.56, Math.max(Math.abs(hW), 2));
    } else {
      const hAlone = r.dd_alone * scaleY;
      const hEd = r.dd_on_edited_bg * scaleY;
      ctx.fillStyle = r.downhill_of_10 >= 7 ? pal.dieFace : (r.dd_alone < 0 ? pal.dieAlert : pal.prussian);
      ctx.fillRect(cx - bw * 0.36, hAlone >= 0 ? yZero - hAlone : yZero, bw * 0.33, Math.max(Math.abs(hAlone), 2));
      ctx.fillStyle = pal.ormolu;
      ctx.fillRect(cx + bw * 0.03, hEd >= 0 ? yZero - hEd : yZero, bw * 0.33, Math.max(Math.abs(hEd), 2));
    }
    ticks.push({ x: cx, text: shortMask[r.mask] || r.mask, color: r.downhill_of_10 >= 7 ? pal.benchLight : pal.benchCopy });
  });
  drawStaggeredTicks(ctx, ticks, H - pad.b + 16, 62, pal);
}

function drawTrack6PolarityCanvas(staticData, t6PassMode) {
  const { ctx, W, H, pal } = prepCanvas("canvas-track6");
  if (!ctx || !staticData) return;
  const rows = staticData.track6_polarity || [];
  const compareP4 = t6PassMode === "Pass 4 Δc comparison";
  const legRows = drawLegendItems(ctx, 46, W - 12, 16, compareP4 ? [
    [pal.ormolu, "Pass 2 Δc ascent"],
    [pal.dieAlert, "Pass 4 Δc ascent push"]
  ] : [
    [pal.dieFace, "Δd downhill (+)"],
    [pal.prussian, "Δf friction (−)"],
    [pal.ormolu, "Δc ascent calm"],
    [pal.dieAlert, "Δc ascent push (+0.60 FFN)"]
  ], pal);
  const pad = { l: 46, r: 14, t: 16 + legRows * 18, b: 44 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const maxAbs = Math.max(0.85, ...rows.map(r => Math.max(Math.abs(r.dd_p2), Math.abs(r.df_p2), Math.abs(r.dc_p2), Math.abs(r.dc_p4)))) * 1.14;
  const yZero = pad.t + plotH * 0.52;
  const scaleY = (plotH * 0.45) / maxAbs;

  ctx.strokeStyle = pal.dieEdge;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, yZero);
  ctx.lineTo(W - pad.r, yZero);
  ctx.stroke();
  ctx.setLineDash([]);

  const shortBit = {
    "1": "Early O", "2": "Early F", "4": "Mid O", "8": "Mid F",
    "16": "Late O", "32": "Late F", "63": "Full 69"
  };

  const bw = plotW / Math.max(rows.length, 1);
  const ticks = [];
  rows.forEach((r, idx) => {
    const cx = pad.l + (idx + 0.5) * bw;
    if (compareP4) {
      [[r.dc_p2, pal.ormolu], [r.dc_p4, pal.dieAlert]].forEach(([v, col], j) => {
        const bh = v * scaleY;
        const x0 = cx - bw * 0.34 + j * (bw * 0.35);
        ctx.fillStyle = col;
        ctx.fillRect(x0, bh >= 0 ? yZero - bh : yZero, bw * 0.30, Math.max(Math.abs(bh), 2));
      });
    } else {
      const vals = [
        [r.dd_p2, pal.dieFace],
        [r.df_p2, pal.prussian],
        [r.dc_p2, r.dc_p2 > 0.2 ? pal.dieAlert : pal.ormolu]
      ];
      vals.forEach(([v, col], j) => {
        const bh = v * scaleY;
        const x0 = cx - bw * 0.39 + j * (bw * 0.26);
        ctx.fillStyle = col;
        ctx.fillRect(x0, bh >= 0 ? yZero - bh : yZero, bw * 0.23, Math.max(Math.abs(bh), 2));
      });
    }
    ticks.push({
      x: cx,
      text: shortBit[r.bit] || r.label.slice(0, 8),
      color: r.bit === "1" ? pal.dieFace : (r.role === "ffn_ascent_push" ? pal.dieAlert : pal.benchCopy)
    });
  });
  drawStaggeredTicks(ctx, ticks, H - pad.b + 16, 62, pal);
}

/* ===================================================================== */
/* LEAN 4 THEOREM GROUPING HELPER                                        */
/* ===================================================================== */
const LEAN_GROUPS = [
  "Carrier & PLE (m1–m6)",
  "Fisher & Tube (m7–m11)",
  "Relay & Rivalry (r1–r6)",
  "Stars & Dead-Zone (r7–r9, s1–s4)",
  "Stock-Zero-DZ & K/A/R Stars (t1–t7)",
  "All 49"
];

function theoremMatchesGroup(t, idx, group) {
  if (group === "All 49" || group === "All 38") return true;
  if (group === "Carrier & PLE (m1–m6)") return t.file === "InfluenceOrganization.lean" && idx <= 8;
  if (group === "Fisher & Tube (m7–m11)") return t.file === "InfluenceOrganization.lean" && idx > 8;
  if (group === "Relay & Rivalry (r1–r6)") return t.file === "EquivariantRelayAndExecution.lean" && idx <= 28;
  if (group === "Stars & Dead-Zone (r7–r9, s1–s4)" || group === "Stars & Dead-Zone (r7–r9)") {
    return (t.file === "EquivariantRelayAndExecution.lean" && idx > 28) || t.file === "DeadZoneCvAndRelationalStars.lean";
  }
  if (group === "Stock-Zero-DZ & K/A/R Stars (t1–t7)") return t.file === "StockZeroDzAndReceiverStars.lean";
  return true;
}

/* ===================================================================== */
/* MAIN TORAD REACT APPLICATION                                          */
/* ===================================================================== */
function ObservatoryApp() {
  const [theme, setTheme] = R.useState(() => {
    const t = document.documentElement.dataset.theme;
    return (t === "day" || t === "night" || t === "temple") ? t : "day";
  });

  const [sectionTab, setSectionTab] = R.useState(() => {
    const raw = (window.location.hash || "").replace(/^#/, "");
    return HASH_TO_TAB[raw] || "69-core";
  });

  const [staticData, setStaticData] = R.useState(null);
  const [liveData, setLiveData] = R.useState(null);

  // Interactive controls state (all rendered via window.Torad on --control-fill)
  const [liveMetric, setLiveMetric] = R.useState("Fisher scales");
  const [showDzHighlight, setShowDzHighlight] = R.useState(true);
  const [inspectedBlockPos, setInspectedBlockPos] = R.useState(null);
  const [selectedPassCol, setSelectedPassCol] = R.useState("");

  const [starMode, setStarMode] = R.useState("Clean + Prose-8");
  const [selectedFisherCol, setSelectedFisherCol] = R.useState("69-Core Clean + Prose-8 Fisher");

  const [t1bChartMode, setT1bChartMode] = R.useState("GPU slices (6)");
  const [selectedSliceCol, setSelectedSliceCol] = R.useState("Full Track I-A Pass 2 (O + F)");
  const [selectedSimCol, setSelectedSimCol] = R.useState("Stock-Dead-Zone 69-Core (Track I-B, Lean r9a-b)");

  const [selectedT1ACol, setSelectedT1ACol] = R.useState("best.gguf (Pass 2 · Selected)");
  const [t1aWeightSublayer, setT1aWeightSublayer] = R.useState("All 69 matrices");
  const [rstarMetricMode, setRstarMetricMode] = R.useState("Cross-talk & K-drift");
  const [selectedRstarCol, setSelectedRstarCol] = R.useState("Front 2 Natural-Unit K/A/R + Dom2 Stars (Lean t4–t7)");

  const [uvGeomMode, setUvGeomMode] = R.useState("U × V chimera stars");
  const [uvFamilyFilter, setUvFamilyFilter] = R.useState("All Stage 5 arms");
  const [selectedUvCol, setSelectedUvCol] = R.useState("Chimera · Harmony-v1 U × Symbolic V");

  const [t5MetricMode, setT5MetricMode] = R.useState("Standalone vs edited-bg Δd");
  const [t6PassMode, setT6PassMode] = R.useState("Pass 2 (best.gguf)");

  const [selectedT2Col, setSelectedT2Col] = R.useState("Turn Facing South");
  const [selectedT3Col, setSelectedT3Col] = R.useState("Heading Value — Head 5 ONLY (24a)");
  const [selectedT4Col, setSelectedT4Col] = R.useState("21a Head 6 ONLY (Bank 13)");
  const [selectedT5Col, setSelectedT5Col] = R.useState("X20 Residual Alone → Stock 20..34");
  const [selectedT6Col, setSelectedT6Col] = R.useState("Native GPU Pass 2 (best.gguf)");
  const [selectedWitnessCol, setSelectedWitnessCol] = R.useState("Carrier Filter Advantage (m2)");

  const [leanGroup, setLeanGroup] = R.useState("Carrier & PLE (m1–m6)");
  const [leanQuery, setLeanQuery] = R.useState("");
  const [selectedThmId, setSelectedThmId] = R.useState("0");

  const orbit3dRef = R.useRef({ yaw: 0.45, pitch: 0.34, dragging: false, lx: 0, ly: 0 });
  const orbitUvRef = R.useRef({ yaw: -0.52, pitch: 0.30, dragging: false, lx: 0, ly: 0 });
  const drawStateRef = R.useRef({});
  const rafRef = R.useRef(0);

  drawStateRef.current = {
    staticData,
    liveData,
    liveMetric,
    showDzHighlight,
    inspectedBlockPos,
    starMode,
    t1bChartMode,
    selectedSliceCol,
    selectedSimCol,
    t1aWeightSublayer,
    uvGeomMode,
    selectedUvCol,
    t5MetricMode,
    t6PassMode,
    rstarMetricMode,
    selectedRstarCol
  };

  const scheduleRedraw = R.useCallback(() => {
    if (rafRef.current) window.cancelAnimationFrame(rafRef.current);
    rafRef.current = window.requestAnimationFrame(() => {
      rafRef.current = 0;
      const st = drawStateRef.current;
      drawLiveCanvas(st.liveData, st.liveMetric, st.showDzHighlight, st.inspectedBlockPos);
      drawStars3DCanvas(st.starMode, orbit3dRef.current);
      drawTrack1BCanvas(st.staticData, st.t1bChartMode, st.selectedSliceCol, st.selectedSimCol);
      drawT1AWeightsCanvas(st.liveData, st.t1aWeightSublayer);
      drawReceiverStarsCanvas(st.staticData, st.liveData, st.rstarMetricMode, st.selectedRstarCol);
      drawSelectivityCanvas(st.staticData);
      drawUvStars3DCanvas(st.staticData, st.uvGeomMode, st.selectedUvCol, orbitUvRef.current);
      drawTrack2RoutesCanvas(st.staticData);
      drawTrack3BarsCanvas(st.staticData);
      drawTrack4HeadsCanvas(st.staticData);
      drawTrack5MasksCanvas(st.staticData, st.t5MetricMode);
      drawTrack6PolarityCanvas(st.staticData, st.t6PassMode);
    });
  }, []);

  const fetchLive = R.useCallback(async () => {
    try {
      const r = await fetch("/api/live");
      if (r.ok) {
        const snap = await r.json();
        setLiveData(snap);
      }
    } catch (_e) {}
  }, []);

  R.useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const r = await fetch("/api/static");
        if (r.ok && alive) {
          const d = await r.json();
          setStaticData(d);
        }
      } catch (_e) {}
    })();
    fetchLive();
    const timer = window.setInterval(fetchLive, 1500);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [fetchLive]);

  R.useEffect(() => {
    const onResize = () => scheduleRedraw();
    window.addEventListener("resize", onResize);
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => scheduleRedraw()).catch(() => {});
    }
    return () => window.removeEventListener("resize", onResize);
  }, [scheduleRedraw]);

  R.useEffect(() => {
    scheduleRedraw();
  }, [
    theme,
    sectionTab,
    staticData,
    liveData,
    liveMetric,
    showDzHighlight,
    inspectedBlockPos,
    starMode,
    t1bChartMode,
    selectedSliceCol,
    selectedSimCol,
    t1aWeightSublayer,
    uvGeomMode,
    selectedUvCol,
    t5MetricMode,
    t6PassMode,
    rstarMetricMode,
    selectedRstarCol,
    scheduleRedraw
  ]);

  // Pointer/touch orbit listeners for both 3D figures
  R.useEffect(() => {
    const onUp = () => {
      orbit3dRef.current.dragging = false;
      orbitUvRef.current.dragging = false;
    };
    const onMove = e => {
      const pt = e.touches && e.touches.length === 1 ? e.touches[0] : e;
      if (orbit3dRef.current.dragging) {
        if (e.cancelable) e.preventDefault();
        orbit3dRef.current.yaw += (pt.clientX - orbit3dRef.current.lx) * 0.0085;
        orbit3dRef.current.pitch = Math.max(-1.25, Math.min(1.25, orbit3dRef.current.pitch + (pt.clientY - orbit3dRef.current.ly) * 0.0085));
        orbit3dRef.current.lx = pt.clientX;
        orbit3dRef.current.ly = pt.clientY;
        drawStars3DCanvas(drawStateRef.current.starMode, orbit3dRef.current);
      } else if (orbitUvRef.current.dragging) {
        if (e.cancelable) e.preventDefault();
        orbitUvRef.current.yaw += (pt.clientX - orbitUvRef.current.lx) * 0.0085;
        orbitUvRef.current.pitch = Math.max(-1.25, Math.min(1.25, orbitUvRef.current.pitch + (pt.clientY - orbitUvRef.current.ly) * 0.0085));
        orbitUvRef.current.lx = pt.clientX;
        orbitUvRef.current.ly = pt.clientY;
        drawUvStars3DCanvas(drawStateRef.current.staticData, drawStateRef.current.uvGeomMode, drawStateRef.current.selectedUvCol, orbitUvRef.current);
      }
    };
    window.addEventListener("mouseup", onUp);
    window.addEventListener("touchend", onUp, { passive: true });
    window.addEventListener("mousemove", onMove);
    window.addEventListener("touchmove", onMove, { passive: false });
    return () => {
      window.removeEventListener("mouseup", onUp);
      window.removeEventListener("touchend", onUp);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("touchmove", onMove);
    };
  }, []);

  const handleThemeChange = nextLabel => {
    const nextTheme = LABEL_TO_THEME[nextLabel] || "day";
    document.documentElement.dataset.theme = nextTheme;
    try { localStorage.setItem("torad-theme", nextTheme); } catch (_e) {}
    setTheme(nextTheme);
  };

  const handleSectionChange = nextTab => {
    setSectionTab(nextTab);
    const slug = TAB_TO_HASH[nextTab] || "live";
    try { window.history.replaceState(null, "", "#" + slug); } catch (_e) {}
  };

  const handleFisherArmSelect = col => {
    setSelectedFisherCol(col);
    if (col.includes("No Fisher")) setStarMode("No Fisher");
    else if (col.includes("Double-Counted")) setStarMode("Double-counted");
    else if (col.includes("Clean + Prose-8")) setStarMode("Clean + Prose-8");
  };

  const handleStarModeChange = nextMode => {
    setStarMode(nextMode);
    if (nextMode === "No Fisher") setSelectedFisherCol("69-Core Target-Only Tube (No Fisher)");
    else if (nextMode === "Double-counted" || nextMode === "P_in double-count") setSelectedFisherCol("69-Core Fisher + Double-Counted Star");
    else setSelectedFisherCol("69-Core Clean + Prose-8 Fisher");
  };

  const benchThemeAttr = theme === "day" ? "temple" : theme;

  // Derived Live Monitor Telemetry
  const rawStatus = liveData ? (liveData.done ? "complete" : (liveData.status || "preparing")) : "preparing";
  const completed = liveData ? Math.max(0, Math.min(70, Number(liveData.completed_matrices || 0))) : 0;
  const total = liveData ? Math.max(1, Number(liveData.total_matrices || 70)) : 70;
  const currentPass = liveData ? Number(liveData.current_pass || 0) : 0;
  const bestPass = liveData ? Number(liveData.best_pass || 0) : 0;
  const blocks = (liveData && liveData.blocks) || [];
  const coreBlocks = blocks.filter(b => Number(b.position) > 0);
  const passes = (liveData && liveData.passes) || [];
  const lastPass = passes.length ? passes[passes.length - 1] : null;
  const runName = (liveData && liveData.run) || "layerwise-harmony-clean60-v3-69core-fisher";
  const runTitle = humanRunTitle(runName);

  const archived = liveData?.archived;
  const STOCK_DIST = liveData?.initial_distance ?? 3.7505;
  const curDist = lastPass && lastPass.dist_to_correct !== undefined ? Number(lastPass.dist_to_correct) : STOCK_DIST;
  const closedPct = lastPass && lastPass.closed_pct !== undefined
    ? Number(lastPass.closed_pct)
    : ((STOCK_DIST - curDist) / STOCK_DIST) * 100;
  const sqClosedPct = lastPass && lastPass.sq_closed_pct !== undefined ? Number(lastPass.sq_closed_pct) : 0;

  const betaC = lastPass && lastPass.med_beta_eff ? Number(lastPass.med_beta_eff) : medianOf(coreBlocks.map(b => b.beta_eff || 0));
  const betaBg = lastPass && lastPass.med_beta_bg_eff ? Number(lastPass.med_beta_bg_eff) : medianOf(coreBlocks.map(b => b.beta_bg_eff || 0));
  const c1Val = lastPass && lastPass.control_0a_turn !== undefined ? Number(lastPass.control_0a_turn) : 0;
  const c1Ok = c1Val <= 1e-4;

  const liveWritten = coreBlocks.filter(b => b.written).length;
  const liveDz = coreBlocks.filter(b =>
    (b.loss_before_clean_dz || b.loss_before_clean || 0) > 0
    || (b.loss_before_bg_dz || b.loss_before_bg || 0) > 0
    || (b.tube_active_any_frac || 0) > 0.05
  ).length;
  const shownWritten = liveWritten > 0 ? liveWritten : (lastPass ? Number(lastPass.blocks_written || 0) : 0);
  const shownDz = liveDz > 0 ? liveDz : (lastPass && lastPass.dz_restoring_blocks !== undefined ? Number(lastPass.dz_restoring_blocks) : 0);
  const blockDwValues = coreBlocks.map(b => Math.max(0, Number((b.dw_over_w_pct || 0).toFixed(4))));
  const maxBlockDw = Math.max(0, ...blockDwValues);
  // Keep peaks visible at compact widths; matrix 0a is the untouched control.
  const shiftPeaks = Array(23).fill(0);
  coreBlocks.forEach((b, i) => {
    const group = Math.floor((b.position - 1) / 3);
    shiftPeaks[group] = Math.max(shiftPeaks[group], blockDwValues[i]);
  });
  const recent = passes.slice(-4);
  const passDistances = recent.map(p => Number(p.dist_to_correct));
  const gains = passDistances.map(v => STOCK_DIST - v);
  const showGains = gains.every(v => v >= 0) && gains.some(v => v > 0);
  const reading = (value, label) => h("div", { className: "io-reading" },
    h("span", { className: "t-title" }, label),
    h("strong", { className: "t-section" }, value));

  // Build observed RunProgress steps (strictly from recorded passes + active pass — zero max_passes!)
  const passSteps = [];
  const seenPassNums = new Set();
  passes.forEach(p => {
    const pIdx = Number(p.pass_idx);
    seenPassNums.add(pIdx);
    const star = bestPass === pIdx ? " ★" : "";
    passSteps.push({
      name: `Pass ${pIdx} · ${Number(p.dist_to_correct).toFixed(4)}${star}`,
      state: "done"
    });
  });
  if (rawStatus !== "complete" && currentPass > 0 && !seenPassNums.has(currentPass)) {
    passSteps.push({
      name: `Pass ${currentPass} · ${completed}/${total}`,
      state: rawStatus === "running" ? "active" : "next"
    });
  }
  const visiblePassSteps = passSteps.slice(-4);

  // Status / RunProgress / Notice in Monitor header
  let monitorBanner;
  if (!liveData) {
    monitorBanner = h(T.Status, { tone: "waiting", working: true }, "Reading measurements…");
  } else if (rawStatus === "failed") {
    monitorBanner = h(
      T.Notice,
      {
        tone: "danger",
        title: "Run failed",
        action: h(T.Button, { tone: "quiet", onClick: fetchLive }, "Refresh snapshot")
      },
      `Run ${runName} halted during ${liveData.phase || "FAILED"}. Kept on disk: ${completed} / ${total} matrices in Pass ${currentPass}` +
      (bestPass > 0 ? ` (best sealed checkpoint: Pass ${bestPass}, ${shownWritten}/69 written). ` : ". ") +
      "Inspect observability/events.jsonl before relaunching."
    );
  } else if (currentPass === 0 && completed === 0 && rawStatus !== "complete") {
    monitorBanner = h(
      T.Status,
      { tone: "waiting", working: true },
      `${runTitle} · ${humanPhase(liveData.phase, rawStatus)} (0 / ${total} matrices)`
    );
  } else {
    const rpPhase = rawStatus === "complete"
      ? "complete"
      : (rawStatus === "paused" ? "paused" : (rawStatus === "running" ? "running" : "ready"));
    const rpStatus = rawStatus === "complete"
      ? `Sealed · Pass ${bestPass || currentPass} selected (${completed}/${total} matrices)`
      : `${humanPhase(liveData.phase, rawStatus)} · ${completed}/${total} matrices`;
    monitorBanner = h(T.RunProgress, {
      label: runTitle,
      value: clamp01(completed / total),
      phase: rpPhase,
      status: rpStatus,
      steps: visiblePassSteps
    });
  }

  const showLive = sectionTab === "69-core" || sectionTab === "All";
  const showUv = sectionTab === "Factorized U × V" || sectionTab === "All";
  const showRelay = sectionTab === "Relay & polarity" || sectionTab === "All";
  const showLean = sectionTab === "Lean 4 proofs" || sectionTab === "All";

  // Inspected block telemetry line on canvas-live
  const inspectedBlock = inspectedBlockPos !== null
    ? coreBlocks.find(b => Number(b.position) === inspectedBlockPos)
    : (coreBlocks.length ? coreBlocks[coreBlocks.length - 1] : null);

  const onLiveCanvasPointer = e => {
    if (!coreBlocks.length) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const padL = 44, padR = 16;
    const plotW = rect.width - padL - padR;
    if (plotW <= 10) return;
    const rel = (e.clientX - rect.left - padL) / plotW;
    const pos = Math.max(1, Math.min(69, Math.floor(rel * 69) + 1));
    setInspectedBlockPos(pos);
  };

  // Top Bar with real Torad.Bar + Theme Torad.Choice
  const topBar = h(T.Bar, {
    home: window.Workspaces.home,
    current: "Influence",
    links: BENCH_LINKS,
    tools: h(T.Choice, {
      label: "Theme",
      options: ["Day", "Night", "Temple"],
      value: THEME_LABELS[theme] || "Day",
      onChange: handleThemeChange
    })
  });

  /* ------------------------------------------------------------------- */
  /* COMPARE TABLES BUILDERS                                             */
  /* ------------------------------------------------------------------- */
  // 0. Live Pass Trajectory Compare (when >= 1 completed pass exists)
  let passCompareNode = null;
  if (passes.length > 0) {
    const fractions = key => {
      const values = passes.map(p => Number(p[key] || 0));
      const peak = Math.max(...values);
      return values.map(v => peak ? v / peak : 0);
    };
    const passCols = uniqueLabels(passes, p => `Pass ${p.pass_idx}${Number(p.pass_idx) === bestPass ? " ★ (best)" : ""}`);
    const activePassCol = passCols.includes(selectedPassCol)
      ? selectedPassCol
      : (passCols.find(c => c.includes("★")) || passCols[passCols.length - 1]);
    passCompareNode = h(T.Compare, {
      label: "Completed pass trajectory against Spotless Correct Trace",
      columns: passCols,
      value: activePassCol,
      onChange: setSelectedPassCol,
      rows: [
        {
          label: "Distance to correct",
          values: passes.map(p => `${Number(p.dist_to_correct).toFixed(4)} RMS`),
          fractions: passes.map(p => clamp01(Number(p.dist_to_correct) / STOCK_DIST)),
          tones: passes.map(p => Number(p.pass_idx) === bestPass ? "live" : "info")
        },
        {
          label: "Linear distance closed",
          values: passes.map(p => `${Number(p.closed_pct) >= 0 ? "+" : ""}${Number(p.closed_pct).toFixed(2)}%`),
          fractions: passes.map(p => clamp01(Number(p.closed_pct) / 100))
        },
        {
          label: "Squared gap closed",
          values: passes.map(p => `+${Number(p.sq_closed_pct || 0).toFixed(2)}%`),
          fractions: passes.map(p => clamp01(Number(p.sq_closed_pct || 0) / 100))
        },
        {
          label: "Core matrices written",
          values: passes.map(p => `${p.blocks_written ?? 0} / 69`),
          fractions: passes.map(p => clamp01(Number(p.blocks_written || 0) / 69))
        },
        {
          label: "Weight shift · median / peak",
          fractions: fractions("max_dw_pct"),
          values: passes.map(p => `${Number(p.med_dw_pct || 0).toFixed(3)}% / ${Number(p.max_dw_pct || 0).toFixed(2)}%`)
        },
        {
          label: "Fisher · clean / prose",
          fractions: fractions("med_beta_eff"),
          values: passes.map(p => `${Number(p.med_beta_eff || 0).toFixed(2)}× / ${Number(p.med_beta_bg_eff || 0).toFixed(2)}×`)
        },
        {
          label: "Untouched prefix (0a)",
          values: passes.map(p => `${Number(p.control_0a_turn || 0).toFixed(6)} RMS`),
          tones: passes.map(p => Number(p.control_0a_turn || 0) <= 1e-4 ? "live" : "danger")
        }
      ]
    });
  }

  // 1A. Track I-B Live-GPU memfd Sublayer Slices Compare
  const t1bSlices = (staticData && staticData.track1b_slices) || [];
  const sliceCols = uniqueLabels(t1bSlices, r => r.label);
  const t1bSlicesCompare = t1bSlices.length ? h(T.Compare, {
    label: "Track I-B live-GPU sublayer-star slices",
    columns: sliceCols,
    value: sliceCols.includes(selectedSliceCol) ? selectedSliceCol : sliceCols[0],
    onChange: col => { setSelectedSliceCol(col); setT1bChartMode("GPU slices (6)"); },
    rows: [
      {
        label: "Edited core matrices",
        values: t1bSlices.map(r => `${r.matrices} / 69`),
        fractions: t1bSlices.map(r => clamp01(r.matrices / 69))
      },
      {
        label: "Unseen H1 tube closed",
        values: t1bSlices.map(r => `${r.tube_closed_pct >= 0 ? "+" : ""}${r.tube_closed_pct.toFixed(2)}%`),
        fractions: t1bSlices.map(r => clamp01(r.tube_closed_pct / 100))
      },
      {
        label: "Clean right drift",
        values: t1bSlices.map(r => `${r.right_drift.toFixed(4)} RMS`)
      },
      {
        label: "Active / right selectivity",
        values: t1bSlices.map(r => `${r.selectivity_x.toFixed(2)}×`)
      },
      {
        label: "Faraday P2 dollar-safe",
        values: t1bSlices.map(r => `${r.p2_exact_16} / 16`),
        fractions: t1bSlices.map(r => clamp01(r.p2_exact_16 / 16)),
        tones: t1bSlices.map(r => r.p2_exact_16 >= 12 ? "live" : (r.p2_exact_16 >= 10 ? "info" : "waiting"))
      },
      {
        label: "Ascent errors",
        values: t1bSlices.map(r => `${r.climb_add} errors`),
        tones: t1bSlices.map(r => r.climb_add === 0 ? "live" : (r.climb_add <= 2 ? "waiting" : "danger"))
      },
      {
        label: "DNA Indel zero-shot",
        values: t1bSlices.map(r => `${r.dna_exact_10} / 10`),
        fractions: t1bSlices.map(r => clamp01(r.dna_exact_10 / 10))
      },
      {
        label: "3-digit Arith survival",
        values: t1bSlices.map(r => `${r.arith_exact_10} / 10`),
        fractions: t1bSlices.map(r => clamp01(r.arith_exact_10 / 10))
      }
    ]
  }) : null;

  // 1B. Track I-B 3-Seed Coupled BF16 Lean r9 Simulator Compare
  const t1bSims = (staticData && staticData.track1b_simulator) || [];
  const simCols = uniqueLabels(t1bSims, s => s.label);
  const t1bSimCompare = t1bSims.length ? h(T.Compare, {
    label: "3-seed coupled BF16 6-pass Lean r9 dead-zone simulator",
    columns: simCols,
    value: simCols.includes(selectedSimCol) ? selectedSimCol : simCols[0],
    onChange: col => { setSelectedSimCol(col); setT1bChartMode("Lean r9 BF16 simulator (5)"); },
    rows: [
      {
        label: "Unseen tube closed",
        values: t1bSims.map(s => `+${s.tube_closed_pct.toFixed(2)}%`),
        fractions: t1bSims.map(s => clamp01(s.tube_closed_pct / 100))
      },
      {
        label: "Unseen clean drift",
        values: t1bSims.map(s => `${s.clean_drift.toFixed(4)} RMS`),
        tones: t1bSims.map(s => s.clean_drift <= 0.55 ? "live" : (s.clean_drift >= 0.70 ? "danger" : "waiting"))
      },
      {
        label: "Background drift",
        values: t1bSims.map(s => `${s.bg_drift.toFixed(4)} RMS`)
      },
      {
        label: "Active / clean selectivity",
        values: t1bSims.map(s => `${s.selectivity_x.toFixed(2)}×`),
        tones: t1bSims.map(s => s.selectivity_x >= 3.5 ? "live" : "info")
      }
    ]
  }) : null;

  // 2. Sealed Track I-A Cross-Domain & Unseen Half-1 Evaluation Compare
  const t1aEval = liveData && liveData.post_run_eval;
  const t1aArms = (t1aEval && t1aEval.arms) || [];
  const t1aCols = uniqueLabels(t1aArms, a => a.label);
  const t1aCompare = t1aArms.length ? h(T.Compare, {
    label: "Sealed Track I-A unseen Half-1 and 90-prompt cross-domain evaluation",
    columns: t1aCols,
    value: t1aCols.includes(selectedT1ACol) ? selectedT1ACol : t1aCols[0],
    onChange: setSelectedT1ACol,
    rows: [
      {
        label: "Edited core matrices",
        values: t1aArms.map(a => `${a.changed_tensors_of_69} / 69`),
        fractions: t1aArms.map(a => clamp01(Number(a.changed_tensors_of_69 || 0) / 69))
      },
      {
        label: "Non-core tensors exact",
        values: t1aArms.map(a => `${a.non_core69_exact_of_532} / 532`),
        tones: t1aArms.map(a => Number(a.non_core69_exact_of_532) === 532 ? "live" : "danger")
      },
      {
        label: "Max BF16 dW/W (tensor)",
        values: t1aArms.map(a => `${Number(a.max_dw_pct || 0).toFixed(2)}% (${a.max_tensor || "—"})`)
      },
      {
        label: "Unseen H1 tube closed",
        values: t1aArms.map(a => `+${Number(a.unseen_tube_excess_closed_pct || 0).toFixed(2)}%`),
        fractions: t1aArms.map(a => clamp01(Number(a.unseen_tube_excess_closed_pct || 0) / 100))
      },
      {
        label: "Unseen H1 hull sq-closed",
        values: t1aArms.map(a => `+${Number(a.unseen_hull_sq_closed_pct || 0).toFixed(2)}%`),
        fractions: t1aArms.map(a => clamp01(Number(a.unseen_hull_sq_closed_pct || 0) / 100))
      },
      {
        label: "Unseen right drift / sel",
        values: t1aArms.map(a => `${Number(a.unseen_right_rms || 0).toFixed(4)} RMS (${Number(a.unseen_sel_act_intact_x || 0).toFixed(2)}×)`)
      },
      {
        label: "Faraday P2 dollar-safe",
        values: t1aArms.map(a => {
          const knl = a.p2_kept_new_lost || [0, 0, 0];
          return `${a.p2_dollar_safe_16} / 16 (k${knl[0]}/n${knl[1]}/l${knl[2]})`;
        }),
        fractions: t1aArms.map(a => clamp01(Number(a.p2_dollar_safe_16 || 0) / 16)),
        tones: t1aArms.map(a => Number(a.p2_dollar_safe_16 || 0) >= 12 ? "live" : "waiting")
      },
      {
        label: "Conditional-30 exact",
        values: t1aArms.map(a => `${a.cond30_full_exact_30} / 30`),
        fractions: t1aArms.map(a => clamp01(Number(a.cond30_full_exact_30 || 0) / 30)),
        tones: t1aArms.map(a => Number(a.cond30_full_exact_30 || 0) === 30 ? "live" : "info")
      },
      {
        label: "DNA Indel zero-shot",
        values: t1aArms.map(a => `${a.dna_exact_10} / 10`),
        fractions: t1aArms.map(a => clamp01(Number(a.dna_exact_10 || 0) / 10))
      },
      {
        label: "3-digit Arith / Sym H1",
        values: t1aArms.map(a => `${a.arith3d_exact_10} / 10 Arith · ${a.sym_h1_task_24} / 24 Sym`)
      }
    ]
  }) : h(T.EmptyState, { title: "Awaiting post-run evaluation summary" }, "Post-run 180-prompt unseen Half-1 and cross-domain summary will appear once summary.json is written.");

  // 3. 69-Core Multi-Context Fisher Ablation Compare (carbon_test6)
  const fisherArms = (staticData && staticData.fisher_arms) || [];
  const fisherCols = uniqueLabels(fisherArms, a => humanArm(a.id));
  const fisherCompare = fisherArms.length ? h(T.Compare, {
    label: "69-core multi-context Riemannian Fisher ablation (carbon_test6)",
    columns: fisherCols,
    value: fisherCols.includes(selectedFisherCol) ? selectedFisherCol : fisherCols[0],
    onChange: handleFisherArmSelect,
    rows: [
      {
        label: "Selected pass · modified",
        values: fisherArms.map(a => `P${a.selected_pass ?? "—"}/${a.passes_executed ?? "—"} · ${a.matrices_modified ?? "—"}/69`)
      },
      {
        label: "Median / max BF16 dW/W",
        values: fisherArms.map(a => a.med_dw_pct != null ? `${Number(a.med_dw_pct).toFixed(3)}% / ${Number(a.max_dw_pct).toFixed(2)}%` : "—")
      },
      {
        label: "Unseen H1 tube closed",
        values: fisherArms.map(a => a.h1_tube_closed_pct != null ? `${Number(a.h1_tube_closed_pct) >= 0 ? "+" : ""}${Number(a.h1_tube_closed_pct).toFixed(1)}%` : "—"),
        fractions: fisherArms.map(a => clamp01(Number(a.h1_tube_closed_pct || 0) / 100))
      },
      {
        label: "Faraday P2 dollar-safe",
        values: fisherArms.map(a => `${a.p2_exact_16} / 16`),
        fractions: fisherArms.map(a => clamp01(a.p2_exact_16 / 16)),
        tones: fisherArms.map(a => a.p2_exact_16 >= 12 ? "live" : "waiting")
      },
      {
        label: "Conditional-30 exact",
        values: fisherArms.map(a => a.cond30_exact !== null ? `${a.cond30_exact} / 30` : "—"),
        fractions: fisherArms.map(a => clamp01(Number(a.cond30_exact || 0) / 30))
      },
      {
        label: "DNA Indel / Arith3D",
        values: fisherArms.map(a => `${a.dna_exact_10} / 10 DNA · ${a.arith_exact_10} / 10 Arith`)
      }
    ]
  }) : null;

  // 4. Stage 5B / 5C Factorized U x V & Receiver Alignment Matrix Compare
  const allUvArms = (staticData && staticData.uv_arms) || [];
  const filteredUvArms = allUvArms.filter(a => {
    if (uvFamilyFilter === "Stage 5B · U × V") return String(a.group || "").includes("5B");
    if (uvFamilyFilter === "Stage 5C · Receivers") return String(a.group || "").includes("5C");
    return true;
  });
  const uvCols = uniqueLabels(filteredUvArms, a => humanArm(a.id));
  const activeUvCol = uvCols.includes(selectedUvCol) ? selectedUvCol : (uvCols[0] || "");
  const uvCompare = filteredUvArms.length ? h(T.Compare, {
    label: "Stage 5B/5C factorized U × V chimera and receiver alignment matrix",
    columns: uvCols,
    value: activeUvCol,
    onChange: setSelectedUvCol,
    rows: [
      {
        label: "Stage family",
        values: filteredUvArms.map(a => String(a.group || "").includes("5B") ? "Stage 5B · U × V" : "Stage 5C · Receivers")
      },
      {
        label: "Symbolic H1 exact",
        values: filteredUvArms.map(a => `${a.sym_exact_24} / 24`),
        fractions: filteredUvArms.map(a => clamp01(a.sym_exact_24 / 24))
      },
      {
        label: "Symbolic op / time rate",
        values: filteredUvArms.map(a => `${a.sym_op_rate}% / ${a.sym_time_rate}%`)
      },
      {
        label: "Faraday P2 exact",
        values: filteredUvArms.map(a => `${a.p2_exact_16} / 16`),
        fractions: filteredUvArms.map(a => clamp01(a.p2_exact_16 / 16)),
        tones: filteredUvArms.map(a => a.p2_exact_16 >= 10 ? "live" : "waiting")
      },
      {
        label: "DNA Indel exact",
        values: filteredUvArms.map(a => `${a.dna_exact_10} / 10`),
        fractions: filteredUvArms.map(a => clamp01(a.dna_exact_10 / 10))
      },
      {
        label: "3-digit Arith survival",
        values: filteredUvArms.map(a => `${a.arith_exact_10} / 10`),
        fractions: filteredUvArms.map(a => clamp01(a.arith_exact_10 / 10)),
        tones: filteredUvArms.map(a => a.arith_exact_10 >= 5 ? "live" : "danger")
      }
    ]
  }) : null;

  // 5–9. Tracks II–VI Compare Tables
  const t2Funnel = (staticData && staticData.track2_funnel) || [];
  const t2Cols = uniqueLabels(t2Funnel, f => f.family);
  const t2Compare = t2Funnel.length ? h(T.Compare, {
    label: "Track II 19 → 24 → 34 addressing-to-execution funnel",
    columns: t2Cols,
    value: t2Cols.includes(selectedT2Col) ? selectedT2Col : t2Cols[0],
    onChange: setSelectedT2Col,
    rows: [
      {
        label: "2×2 interaction B > 0",
        values: t2Funnel.map(f => `${f.b_pos_of_8} / 8`),
        fractions: t2Funnel.map(f => clamp01(f.b_pos_of_8 / 8)),
        tones: t2Funnel.map(() => "live")
      },
      {
        label: "Request motion",
        values: t2Funnel.map(f => `${f.req_motion_of_16} / 16`),
        fractions: t2Funnel.map(f => clamp01(f.req_motion_of_16 / 16))
      },
      {
        label: "Q24 both-order addressed",
        values: t2Funnel.map(f => `${f.q24_both_pref_of_16} / 16`),
        fractions: t2Funnel.map(f => clamp01(f.q24_both_pref_of_16 / 16))
      },
      {
        label: "Executed both-order correct",
        values: t2Funnel.map(f => `${f.exec_both_correct_of_16} / 16`),
        fractions: t2Funnel.map(f => clamp01(f.exec_both_correct_of_16 / 16)),
        tones: t2Funnel.map(f => (f.q24_both_pref_of_16 > 0 && f.exec_both_correct_of_16 === 0) ? "danger" : (f.exec_both_correct_of_16 >= 6 ? "live" : "waiting"))
      },
      {
        label: "Joined / split forecast",
        values: t2Funnel.map(f => `${f.joined_forecast_of_84} / 84 (split ${f.split_forecast_of_84})`)
      }
    ]
  }) : null;

  const t3Gates = (staticData && staticData.track3_gates) || [];
  const t3Cols = uniqueLabels(t3Gates, g => g.label);
  const t3Compare = t3Gates.length ? h(T.Compare, {
    label: "Track III Block-24 Head-5 value isolation and FFN24/25 gate counterfactuals",
    columns: t3Cols,
    value: t3Cols.includes(selectedT3Col) ? selectedT3Col : t3Cols[0],
    onChange: setSelectedT3Col,
    rows: [
      {
        label: "Center margin (East − West)",
        values: t3Gates.map(g => `${g.center >= 0 ? "+" : ""}${g.center.toFixed(2)} logits`)
      },
      {
        label: "East turns executed",
        values: t3Gates.map(g => `${g.east_of_32} / 32`),
        fractions: t3Gates.map(g => clamp01(g.east_of_32 / 32)),
        tones: t3Gates.map(g => g.east_of_32 >= 20 ? "live" : (g.role === "ffn_gate" ? "danger" : "waiting"))
      },
      {
        label: "West / other turns",
        values: t3Gates.map(g => `${g.west_of_32} / 32 West · ${g.other_of_32} other`)
      }
    ]
  }) : null;

  const t4Cascade = (staticData && staticData.track4_cascade) || [];
  const t4Cols = uniqueLabels(t4Cascade, r => r.label);
  const t4Compare = t4Cascade.length ? h(T.Compare, {
    label: "Track IV dual-bank reader rivalry and two-stage physics conditioning gate",
    columns: t4Cols,
    value: t4Cols.includes(selectedT4Col) ? selectedT4Col : t4Cols[0],
    onChange: setSelectedT4Col,
    rows: [
      {
        label: "Δ045 shift (wrong pair)",
        values: t4Cascade.map(r => `${r.d_045 >= 0 ? "+" : ""}${r.d_045.toFixed(2)} logits`),
        tones: t4Cascade.map(r => r.m_045 > 0 ? "live" : "waiting")
      },
      {
        label: "Δ05 shift (wrong pair)",
        values: t4Cascade.map(r => `${r.d_05 >= 0 ? "+" : ""}${r.d_05.toFixed(2)} logits`),
        tones: t4Cascade.map(r => r.m_05 > 0 ? "live" : "waiting")
      },
      {
        label: "Δ029 shift (intact right)",
        values: t4Cascade.map(r => `${r.d_029 >= 0 ? "+" : ""}${r.d_029.toFixed(2)} logits`),
        tones: t4Cascade.map(r => r.m_029 > 0 ? "live" : "danger")
      },
      {
        label: "FFN29–33 terminal (045 / 05)",
        values: t4Cascade.map(r => `${r.ffn29_33_045 >= 0 ? "+" : ""}${r.ffn29_33_045.toFixed(2)} / ${r.ffn29_33_05 >= 0 ? "+" : ""}${r.ffn29_33_05.toFixed(2)}`)
      }
    ]
  }) : null;

  const t5Relay = (staticData && staticData.track5_relay) || [];
  const t5Cols = uniqueLabels(t5Relay, r => r.label);
  const t5Compare = t5Relay.length ? h(T.Compare, {
    label: "Track V three-star boundary relay (X20 residual vs KV13/KV14 banks)",
    columns: t5Cols,
    value: t5Cols.includes(selectedT5Col) ? selectedT5Col : t5Cols[0],
    onChange: setSelectedT5Col,
    rows: [
      {
        label: "Mean Δd (6 paired failures)",
        values: t5Relay.map(r => `${r.dd_fail6 >= 0 ? "+" : ""}${r.dd_fail6.toFixed(3)} logits`)
      },
      {
        label: "Downhill exact",
        values: t5Relay.map(r => `${r.downhill_of_10} / 10`),
        fractions: t5Relay.map(r => clamp01(r.downhill_of_10 / 10)),
        tones: t5Relay.map(r => r.downhill_of_10 >= 7 ? "live" : ((r.role === "gate_clamped" || r.role === "bank_zero") ? "danger" : "waiting"))
      },
      {
        label: "Friction preserved",
        values: t5Relay.map(r => `${r.friction_of_9} / 9`),
        fractions: t5Relay.map(r => clamp01(r.friction_of_9 / 9)),
        tones: t5Relay.map(() => "live")
      }
    ]
  }) : null;

  const t6Transfer = (staticData && staticData.track6_transfer) || [];
  const t6Cols = uniqueLabels(t6Transfer, r => r.label);
  const t6Compare = t6Transfer.length ? h(T.Compare, {
    label: "Track VI zero-shot DNA Indel strategy switch and Faraday P2 archive vs CPU replay",
    columns: t6Cols,
    value: t6Cols.includes(selectedT6Col) ? selectedT6Col : t6Cols[0],
    onChange: setSelectedT6Col,
    rows: [
      {
        label: "Faraday P2 exact",
        values: t6Transfer.map(r => `${r.p2_exact_16} / 16`),
        fractions: t6Transfer.map(r => clamp01(r.p2_exact_16 / 16))
      },
      {
        label: "Descent / ascent errors / losses",
        values: t6Transfer.map(r => r.sub_err !== null ? `${r.sub_err} / ${r.climb_add} / ${r.flagged_losses}L` : "CPU continuation")
      },
      {
        label: "DNA Indel exact",
        values: t6Transfer.map(r => `${r.dna_exact_10} / 10`),
        fractions: t6Transfer.map(r => clamp01(r.dna_exact_10 / 10)),
        tones: t6Transfer.map(r => r.dna_exact_10 >= 7 ? "live" : (r.dna_exact_10 >= 5 ? "info" : "waiting"))
      },
      {
        label: "Gained DNA prompt IDs",
        values: t6Transfer.map(r => (r.dna_new_ids || []).length ? `+${r.dna_new_ids.join(", ")}` : "—")
      }
    ]
  }) : null;

  /* ------------------------------------------------------------------- */
  /* LEAN 4 INSPECTOR & EXACT-RAT WITNESSES                              */
  /* ------------------------------------------------------------------- */
  const allTheorems = ((staticData && staticData.lean_theorems) || []).map((t, idx) => ({
    ...t,
    globalIdx: idx
  }));
  const qLower = leanQuery.trim().toLowerCase();
  const filteredTheorems = allTheorems.filter(t => {
    const groupOk = qLower ? true : theoremMatchesGroup(t, t.globalIdx, leanGroup);
    if (!groupOk) return false;
    if (!qLower) return true;
    return [t.name, t.file, t.summary, t.snippet].join(" ").toLowerCase().includes(qLower);
  });

  const effectiveThmId = filteredTheorems.some(t => String(t.globalIdx) === selectedThmId)
    ? selectedThmId
    : String(filteredTheorems[0]?.globalIdx ?? "0");
  const activeTheorem = allTheorems[Number(effectiveThmId)] || filteredTheorems[0] || null;

  const inspectorItems = filteredTheorems.map(t => ({
    id: String(t.globalIdx),
    name: String(t.name || "").replace(/_/g, " "),
    tone: "live",
    outcome: "0 sorry · kernel verified",
    facts: [
      { label: "Theorem ID", value: t.name },
      { label: "Specification", value: t.file },
      { label: "Source line", value: `Line ${t.line}` },
      { label: "Axiom audit", value: "0 sorry · clean" }
    ]
  }));

  const selectOptions = (filteredTheorems.length ? filteredTheorems : allTheorems).map(
    t => `${t.globalIdx + 1}. ${t.name} (${t.file.replace(".lean", "")} L${t.line})`
  );
  const currentSelectOption = activeTheorem
    ? `${activeTheorem.globalIdx + 1}. ${activeTheorem.name} (${activeTheorem.file.replace(".lean", "")} L${activeTheorem.line})`
    : (selectOptions[0] || "");

  const witnessBundle = (staticData && staticData.lean_witness) || {};
  const wIo = witnessBundle.influence_organization || {};
  const wEr = witnessBundle.equivariant_relay_and_execution || {};
  const wCf = wIo.carrierFilterVsMatchedBgScalar || {};
  const wCs = wIo.coadaptedSeveranceWitness || {};
  const wTf = wIo.track1AFisherAndFoldInvarianceWitness || {};

  const witnessSpecs = [
    {
      col: "Carrier Filter Advantage (m2)",
      val: `${Number(wCf.taskEnergyAdvantageOverMatchedScalarX || 90601).toLocaleString()}×`,
      tone: "live",
      scope: "Active relational energy over matched scalar damping at identical 1.1e−5 background leak"
    },
    {
      col: "Double-Counted P_in (m10b)",
      val: `${wTf.betaCleanUnfiltered ?? 1.10} → ${wTf.betaCleanWithPinDoubleCounting ?? 4.51}`,
      tone: "danger",
      scope: "Applying P_in inside trace-ratio inflates β_c 4.1×; fold cohort scale diff = 0.0"
    },
    {
      col: "Co-Adapted Severance (m4)",
      val: `${wCs.errJoint ?? 0.0} vs ${wCs.errSeveredOutputOnly ?? 4.0}`,
      tone: "waiting",
      scope: "Joint inner+output edit hits 0.0 error; severed output-only degrades 4× worse than Stock"
    },
    {
      col: "First-Order Leak (r1a)",
      val: String(wEr.r1_first_order_fact_order_leak_at_s0 ?? "-18/5"),
      tone: "danger",
      scope: "Order shortcut leaks at s=0 while 2nd-order Binding × Request contrast B(s0) = 0"
    },
    {
      col: "FFN24 Zero-Direct Gate (r5b)",
      val: String(wEr.r5b_ffn24_zero_direct_gate_downstream_shift ?? "247/25"),
      tone: "live",
      scope: "FFN24 conditioning gate unlocks downstream terminal shift with zero direct readout"
    },
    {
      col: "South Repaired Margins (r2b)",
      val: JSON.stringify(wEr.r2_south_repaired_margins_east_west ?? ["2/5", "-12/5"]),
      tone: "live",
      scope: "Repaired downstream execution flips Stock both-West [−3/5, −7/5] to East/West separation"
    }
  ];
  const witnessCols = witnessSpecs.map(w => w.col);
  const witnessCompare = h(T.Compare, {
    label: "Exact-Rat machine-checked witness ledger",
    columns: witnessCols,
    value: witnessCols.includes(selectedWitnessCol) ? selectedWitnessCol : witnessCols[0],
    onChange: setSelectedWitnessCol,
    rows: [
      {
        label: "Exact rational witness",
        values: witnessSpecs.map(w => w.val),
        tones: witnessSpecs.map(w => w.tone)
      },
      {
        label: "Certified meaning",
        values: witnessSpecs.map(w => w.scope)
      }
    ]
  });

  const leanCount = staticData ? staticData.lean_theorem_count : 38;
  const sorryCount = staticData ? staticData.lean_sorry_count : 0;

  // Selected UV arm readout for canvas-uv-stars footer
  const activeUvObj = allUvArms.find(a => humanArm(a.id) === activeUvCol) || allUvArms[0] || null;

  const startOrbitDrag = (ref, e) => {
    const pt = e.touches && e.touches.length === 1 ? e.touches[0] : e;
    ref.current.dragging = true;
    ref.current.lx = pt.clientX;
    ref.current.ly = pt.clientY;
  };

  const handleOrbitKey = (ref, redrawFn, e) => {
    const step = 0.085;
    if (e.key === "ArrowLeft") { e.preventDefault(); ref.current.yaw -= step; redrawFn(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); ref.current.yaw += step; redrawFn(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); ref.current.pitch = Math.min(1.25, ref.current.pitch + step); redrawFn(); }
    else if (e.key === "ArrowDown") { e.preventDefault(); ref.current.pitch = Math.max(-1.25, ref.current.pitch - step); redrawFn(); }
  };

  const bwWin = (t1aEval && t1aEval.by_window_pass2) || {};
  const bsSub = (t1aEval && t1aEval.by_sublayer_pass2) || {};
  const t1aEnergyNote = (bsSub.attn_output && bsSub.ffn_down)
    ? `Energy: attention ${bsSub.attn_output.energy_share_pct}% vs feed-forward ${bsSub.ffn_down.energy_share_pct}% · Gate 20..26 ${(bwWin.conditioning_20_26 || {}).energy_share_pct || 0}%`
    : "69 core output matrices (1a–34a attention and 0f–34f feed-forward; 0a locked)";

  return h(
    T.Page,
    { kind: "workspace", bar: topBar },

    // Run context and aligned measurements
    h("div", { className: "io-stack" },
      h("header", { className: "io-header" },
        h("div", { className: "io-header-line" },
          h("h1", { className: "t-page" }, "Stars of influence"),
          h(T.Status, {
            tone: rawStatus === "failed" ? "danger" : rawStatus === "complete" ? "info" : rawStatus === "running" ? "live" : "waiting",
            working: rawStatus === "running"
          }, archived ? "Archived" : rawStatus === "failed" ? "Failed" : rawStatus === "complete" ? "Complete" : rawStatus === "running" ? "Running" : "Awaiting solver")
        ),
        h("div", { className: "io-header-line t-meta io-unit-sub" },
          h("span", null, runTitle),
          h("span", null, formatChicagoTime(liveData && liveData.updated_at_ct)),
          h("span", null, `Pass ${currentPass} · best ${bestPass || "—"}`),
          h(T.Status, { tone: c1Ok ? "info" : "danger" }, `Prefix 0a · ${c1Val.toFixed(6)} RMS`)
        )
      ),
      rawStatus === "failed" && monitorBanner,
      h("section", { className: "io-summary-grid", "aria-label": "69-core readings" },
        h("div", { className: "io-metric-card" },
          archived ? reading(passes.length, "Passes recorded") : reading(`${completed} / ${total}`, "Matrices processed"),
          h("div", { className: "io-pass-history" },
            h("div", { className: "io-pass-values t-output" },
              recent.map((p, i) => h("span", { key: p.pass_idx, title: `Pass ${p.pass_idx}: ${p.dist_to_correct} RMS` },
                (showGains ? gains[i] : passDistances[i]).toFixed(3)))),
            recent.length > 0 && h(T.Bars, {
              label: showGains ? "Reduction from stock by pass, RMS" : "Distance by pass, RMS",
              values: showGains ? gains : passDistances,
              max: showGains ? Math.max(...gains) : Math.max(STOCK_DIST, ...passDistances)
            })),
          h("span", { className: "t-body" }, recent.length
            ? `${showGains ? "RMS gain" : "RMS"} · ${recent.length === 1 ? "pass " + lastPass.pass_idx : "passes " + recent[0].pass_idx + "–" + lastPass.pass_idx}`
            : "Awaiting first completed pass")
        ),
        h("div", { className: "io-metric-card" },
          reading(curDist.toFixed(4), "Trace distance · RMS"),
          h(T.Meter, {
            label: "Squared closure (%)",
            value: Math.max(0, Math.min(100, Math.round(sqClosedPct * 10) / 10)),
            max: 100
          }),
          h("span", { className: "t-body" }, `Stock ${STOCK_DIST.toFixed(4)} RMS · ${closedPct >= 0 ? "+" : ""}${closedPct.toFixed(2)}% linear`)
        ),
        h("div", { className: "io-metric-card" },
          reading(shownWritten, "Core matrices edited"),
          h(T.Meter, { label: "Written", value: shownWritten, max: 69 }),
          h("span", { className: "t-body" }, `Restoring drift · ${shownDz} / 69`)
        ),
        h("div", { className: "io-metric-card" },
          reading(archived ? `${lastPass.max_dw_pct}%` : coreBlocks.length ? `${maxBlockDw.toFixed(3)}%` : "—", "Peak weight shift"),
          archived ? h(T.Bars, {
            label: "Peak weight shift per pass", values: passes.map(p => p.max_dw_pct),
            max: Math.max(...passes.map(p => p.max_dw_pct))
          }) :
          h(T.Bars, { label: "Peak weight shift per three core matrices", values: shiftPeaks, max: maxBlockDw || 1 }),
          h("div", { className: "io-bars-axis t-output" },
            h("span", null, archived ? "1" : "0f"),
            h("span", null, archived ? "Pass" : "Peaks per 3 matrices"),
            h("span", null, archived ? currentPass : "34f")
          )
        )
      )
    ),

    // Scenario Navigation (preserved across 1.5s polls)
    h("div", { className: "io-toolbar" },
      h(T.Choice, {
        label: "Observatory section",
        options: SECTION_TABS,
        value: sectionTab,
        onChange: handleSectionChange
      }),
      h("div", { className: "io-header-line t-meta" },
        h("span", null, `Fisher · clean ${betaC.toFixed(2)}× · prose ${betaBg.toFixed(2)}×`),
        h(T.Badge, { tone: sorryCount === 0 ? "info" : "danger" }, `Lean 4 · ${leanCount} theorems · ${sorryCount} unproved`))
    ),

    /* ================================================================= */
    /* SECTION 1: LIVE 69-CORE FISHER BENCH & TRACK I-A / I-B DISSECTION */
    /* ================================================================= */
    h("div", { hidden: !showLive, className: "io-stack" },
      h(
        T.Section,
        {
          kind: "figure",
          asks: "Multi-context Fisher scales & 3D carrier separation across 69 core matrices",
          title: "Fisher scales and carrier separation"
        },
        h("div", { className: archived ? "io-pair-grid io-history" : "io-pair-grid" },
          // A summary is not a per-matrix recording.
          archived ? h("div", { className: "io-figure-unit" },
            h(T.EvidencePlot, {
              title: "Distance to the correct trace",
              unit: "RMS",
              series: passes.map(p => ({
                id: String(p.pass_idx), label: "Pass " + p.pass_idx,
                value: Number(p.dist_to_correct.toFixed(4)),
                detail: `${p.blocks_written} matrices edited · ${p.closed_pct}% linear closure` +
                        (p.pass_idx === bestPass ? " · selected checkpoint" : "")
              })),
              defaultValue: String(bestPass),
              caption: "Archived pass results · lower is closer. The run ended after pass " + currentPass +
                       ". Per-matrix telemetry is not included."
            })
          ) :
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "69-core matrix trajectory"),
              h("span", { className: "t-meta io-unit-sub" }, "Click or move across matrices")
            ),
            h("div", { className: "io-toolbar" },
              h(T.Choice, {
                label: "Live telemetry view",
                options: ["Fisher scales", "Weight shift", "Closure %"],
                value: liveMetric,
                onChange: setLiveMetric
              }),
              (liveMetric === "Fisher scales" || liveMetric === "Fisher β_c & β_bg") && h(T.Toggle, {
                label: "Dead-Zone",
                checked: showDzHighlight,
                onChange: setShowDzHighlight
              })
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("div", { className: "io-bench-head" },
                h("span", { className: "t-instrument" }, `${liveMetric} · Pass ${currentPass}`),
                h("span", { className: "t-output io-bench-copy" }, `${coreBlocks.length} / 69 matrices`)
              ),
              h("canvas", {
                id: "canvas-live",
                className: "io-canvas",
                role: "img",
                "aria-label": "69-core block solver trajectory across matrices 0f to 34f",
                onMouseMove: onLiveCanvasPointer,
                onClick: onLiveCanvasPointer
              }),
              h("figcaption", { className: "io-bench-foot t-output" },
                inspectedBlock
                  ? h("span", null, `Matrix ${inspectedBlock.matrix} (${inspectedBlock.position}/69): ${inspectedBlock.written ? "written" : "held"} · Clean ${Number(inspectedBlock.beta_eff || 0).toFixed(2)}× · Prose-8 ${Number(inspectedBlock.beta_bg_eff || 0).toFixed(2)}× · shift ${Number(inspectedBlock.dw_over_w_pct || 0).toFixed(3)}%`)
                  : h("span", null, "Awaiting per-matrix telemetry…")
              )
            ),
            h(T.Disclosure, { title: "Fisher scales, Stock Dead-Zone & run provenance" },
              h("div", { className: "io-stack" },
                h("p", { className: "t-ui" }, "Clean-60-v2 and Prose-8 Fisher scales whiten universal carrier variation before Gauss-Newton installation while Stock Dead-Zone anchors staying loss to Stock clean spread."),
                h(T.Readout, {
                  value: `${completed} / ${total}`,
                  label: `Active run: ${runName}`,
                  context: `Pass ${currentPass} · best pass ${bestPass || "—"}`
                }),
                rawStatus !== "failed" && monitorBanner
              )
            )
          ),

          // Figure 2: 3D Stars of Influence & Carrier Filter
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "3D carrier filter"),
              h("span", { className: "t-meta io-unit-sub" }, "Drag or Arrow keys to orbit")
            ),
            h("div", { className: "io-toolbar" },
              h(T.Choice, {
                label: "3D Riemannian filter mode",
                options: ["Clean + Prose-8", "No Fisher", "Double-counted"],
                value: starMode === "P_in double-count" ? "Double-counted" : starMode,
                onChange: handleStarModeChange
              }),
              h(T.Button, {
                tone: "quiet",
                onClick: () => {
                  orbit3dRef.current.yaw = 0.45;
                  orbit3dRef.current.pitch = 0.34;
                  drawStars3DCanvas(starMode, orbit3dRef.current);
                }
              }, "Reset")
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("div", { className: "io-bench-head" },
                h("span", { className: "t-instrument" }, `Filter: ${starMode === "P_in double-count" ? "Double-counted" : starMode}`),
                h("span", { className: "t-output io-bench-copy" }, "Illustrative response")
              ),
              h("canvas", {
                id: "canvas-3d",
                className: "io-canvas io-canvas-3d",
                tabIndex: 0,
                role: "img",
                "aria-label": "Interactive 3D Stars of Influence subspace apparatus. Drag or press arrow keys to orbit.",
                onMouseDown: e => startOrbitDrag(orbit3dRef, e),
                onTouchStart: e => startOrbitDrag(orbit3dRef, e),
                onKeyDown: e => handleOrbitKey(orbit3dRef, () => drawStars3DCanvas(drawStateRef.current.starMode, orbit3dRef.current), e)
              }),
              h("figcaption", { className: "io-bench-foot t-output" },
                h("span", null, starMode === "Clean + Prose-8"
                  ? "13/16 Faraday P2 · 30/30 Cond30 · Prose-8 & Arith30 stay quiet"
                  : (starMode === "No Fisher" ? "Background carrier floods Arith30 & Prose-8 (2.1× drift)" : "Double-counted input filter inflates Clean scale 1.10× → 4.51×"))
              )
            ),
            h(T.Disclosure, { title: "Why input pre-filtering double-counts shrinkage (Lean m10b)" },
              h("p", { className: "t-ui" }, "Pre-filtering inputs before computing the trace-ratio Fisher scale shrinks the denominator without shrinking the target numerator, inflating Clean scale 4.1× (1.10 → 4.51) and starving writes down to 3/69 matrices.")
            )
          )
        ),
        passCompareNode
      ),

      // Track I-B Dissection & Sealed Track I-A Weight Profile
      h(
        T.Section,
        {
          kind: "figure",
          asks: "What caused Pass-4 ascent regression and how does Stock-Dead-Zone resolve the Fisher trilemma?",
          title: "Track I-B sublayer dissection, Lean r9 simulator & Pass-2 weight energy"
        },
        h("div", { className: "io-pair-grid" },
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "Track I-B sublayer slices & Lean r9 simulator"),
              h("p", { className: "t-meta io-unit-sub" }, "Without pass 4’s feed-forward edits, ascent errors fall from 4 to 0.")
            ),
            h("div", { className: "io-toolbar" },
              h(T.Choice, {
                label: "Track I-B view",
                options: ["GPU slices (6)", "Lean r9 BF16 simulator (5)"],
                value: t1bChartMode,
                onChange: setT1bChartMode
              })
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("div", { className: "io-bench-head" },
                h("span", { className: "t-instrument" }, t1bChartMode),
                h("span", { className: "t-output io-bench-copy" }, t1bChartMode.includes("GPU") ? selectedSliceCol : selectedSimCol)
              ),
              h("canvas", {
                id: "canvas-track1b",
                className: "io-canvas io-canvas-compact",
                role: "img",
                "aria-label": "Track I-B sublayer dissection and Lean r9 coupled BF16 simulator chart"
              })
            )
          ),

          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "Sealed Track I-A Pass-2 69-core weight energy"),
              h("p", { className: "t-meta io-unit-sub" }, t1aEnergyNote)
            ),
            h("div", { className: "io-toolbar" },
              h(T.Choice, {
                label: "Sublayer highlight",
                options: ["All 69 matrices", "Attention (34)", "Feed-forward (35)"],
                value: t1aWeightSublayer,
                onChange: setT1aWeightSublayer
              })
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("div", { className: "io-bench-head" },
                h("span", { className: "t-instrument" }, "best.gguf (Pass 2) BF16 dW/W (%)"),
                h("span", { className: "t-output io-bench-copy" }, t1aWeightSublayer)
              ),
              h("canvas", {
                id: "canvas-t1a-weights",
                className: "io-canvas io-canvas-compact",
                role: "img",
                "aria-label": "69-core weight energy profile comparing attention and feed-forward across layers 0 to 34"
              })
            )
          )
        ),
        t1bSlicesCompare,
        t1bSimCompare,
        t1aCompare
      ),

      // Front 1 & Front 2: Multi-Receiver Star (K / A / R) Cross-Talk Radar & Stock-Zero-DZ
      (() => {
        const rstarArms = (staticData && staticData.receiver_star_simulator) || [];
        const rstarCols = uniqueLabels(rstarArms, a => a.label);
        const fourMate = liveData && liveData.four_mate_readout;
        const rstarCompare = rstarArms.length ? h(T.Compare, {
          label: "Coupled 3-seed BF16 Stock-Zero-DZ (Lean t1–t3) and Natural-Unit K/A/R + Symbolic Stars (Lean t4–t7)",
          columns: rstarCols,
          value: rstarCols.includes(selectedRstarCol) ? selectedRstarCol : rstarCols[0],
          onChange: setSelectedRstarCol,
          rows: [
            {
              label: "Unseen tube excess closed",
              values: rstarArms.map(a => `+${Number(a.tube_closed_pct || 0).toFixed(2)}%`),
              fractions: rstarArms.map(a => clamp01(Number(a.tube_closed_pct || 0) / 100))
            },
            {
              label: "Unseen clean drift RMS",
              values: rstarArms.map(a => Number(a.clean_drift || 0).toFixed(4)),
              tones: rstarArms.map(a => Number(a.clean_drift || 1) <= 0.105 ? "live" : "waiting")
            },
            {
              label: "Delicate DNA margin (/ 3)",
              values: rstarArms.map(a => `${Number(a.dna_survived_3 || 0).toFixed(2)} / 3`),
              fractions: rstarArms.map(a => clamp01(Number(a.dna_survived_3 || 0) / 3)),
              tones: rstarArms.map(a => Number(a.dna_survived_3 || 0) >= 2.8 ? "live" : "waiting")
            },
            {
              label: "Climb→Avail cross-talk leak",
              values: rstarArms.map(a => Number(a.climb_leak || 0).toFixed(4)),
              tones: rstarArms.map(a => Number(a.climb_leak || 9) < 0.85 ? "live" : "info")
            },
            {
              label: "Initial-KE (K) anchor drift",
              values: rstarArms.map(a => Number(a.k_drift || 0).toFixed(4))
            },
            {
              label: "Receiver separation G",
              values: rstarArms.map(a => Number(a.receiver_sep_g || 0).toFixed(3))
            },
            {
              label: "Unseen Dom-2 Symbolic acc",
              values: rstarArms.map(a => `${Number(a.dom2_acc_pct || 0).toFixed(1)}%`),
              fractions: rstarArms.map(a => clamp01(Number(a.dom2_acc_pct || 0) / 100))
            }
          ]
        }) : null;

        return h(
          T.Section,
          {
            kind: "figure",
            asks: "How do Pass-0 Stock-Zero-DZ (Track I-D) and Natural-Unit K/A/R + Symbolic Stars (Front 2) separate competing receivers without 1/tr_s blowup?",
            title: "Multi-receiver star (K / A / R) cross-talk radar & Stock-Zero-DZ synthesis (Lean t1–t7)"
          },
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "Coupled BF16 K/A/R receiver-star cross-talk & cross-domain composition"),
              h("p", { className: "t-meta io-unit-sub" }, "Stock-Zero-DZ cuts clean drift 58.3% (0.1092 → 0.0455); natural 1/(N·S) star units cut climb_add leak 34.1% and lift unseen Domain-2 Symbolic 4.2% → 75.0% while avoiding 1/tr_s token-local FFN blowup.")
            ),
            h("div", { className: "io-toolbar" },
              h(T.Choice, {
                label: "Receiver-star metric",
                options: ["Cross-talk & K-drift", "Tube & Dom-2 transfer"],
                value: rstarMetricMode,
                onChange: setRstarMetricMode
              })
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("div", { className: "io-bench-head" },
                h("span", { className: "t-instrument" }, rstarMetricMode),
                h("span", { className: "t-output io-bench-copy" }, selectedRstarCol)
              ),
              h("canvas", {
                id: "canvas-receiver-stars",
                className: "io-canvas io-canvas-compact",
                role: "img",
                "aria-label": "Multi-receiver K A R cross-talk leak, K-anchor drift, and cross-domain transfer comparison chart"
              })
            )
          ),
          rstarCompare,
          fourMate && h(
            T.Disclosure,
            { title: "Four-Mate Receiver Control readout (7 sealed R2 checkpoints)" },
            h(T.Code, { label: "2026-12-13-four-mate-receiver-readout" }, JSON.stringify(fourMate, null, 2))
          )
        );
      })()
    ),

    /* ================================================================= */
    /* SECTION 2: FACTORIZED U x V, PLE SHEAR & RECEIVER ROTATION        */
    /* ================================================================= */
    h("div", { hidden: !showUv, className: "io-stack" },
      h(
        T.Section,
        {
          kind: "figure",
          asks: "How do input invocation cones V, output stars U, PLE shear, and Q/KV receivers factorize?",
          title: "Factorized U × V stars, PLE shear & receiver alignment"
        },
        h("div", { className: "io-pair-grid" },
          // Stage 5A Right-Subspace V Selectivity Jump
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "Stage 5A right-subspace V carrier whitening"),
              h("p", { className: "t-meta io-unit-sub" }, "Whitening V against Clean-Fisher covariance lifts selectivity from ~1.2× carrier noise to 11×–16×.")
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("div", { className: "io-bench-head" },
                h("span", { className: "t-instrument" }, "Active-over-background selectivity (×)"),
                h("span", { className: "t-output io-bench-copy" }, "Gemma 4 E2B Zone I–III")
              ),
              h("canvas", {
                id: "canvas-sel",
                className: "io-canvas",
                role: "img",
                "aria-label": "Bar chart comparing Clean-Fisher whitened V selectivity against raw unwhitened V"
              })
            )
          ),

          // Interactive 3D U vs V Stars, PLE Shear & Receiver Rotation
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "3D U × V stars, PLE shear & receiver rotation"),
              h("p", { className: "t-meta io-unit-sub" }, "Select any Stage 5B/5C arm or geometry view and orbit to inspect V gating vs Q196/KV14 alignment.")
            ),
            h("div", { className: "io-toolbar" },
              h(T.Choice, {
                label: "Subspace geometry",
                options: ["U × V chimera stars", "PLE shear & KV nullspace", "Q (196-D) vs FFN (1340-D)"],
                value: uvGeomMode,
                onChange: setUvGeomMode
              }),
              h(T.Button, {
                tone: "quiet",
                onClick: () => {
                  orbitUvRef.current.yaw = -0.52;
                  orbitUvRef.current.pitch = 0.30;
                  drawUvStars3DCanvas(staticData, uvGeomMode, activeUvCol, orbitUvRef.current);
                }
              }, "Reset orbit")
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("div", { className: "io-bench-head" },
                h("span", { className: "t-instrument" }, activeUvCol || "Stage 5B/5C"),
                h("span", { className: "t-output io-bench-copy" }, "Drag or Arrow keys to rotate")
              ),
              h("canvas", {
                id: "canvas-uv-stars",
                className: "io-canvas io-canvas-3d",
                tabIndex: 0,
                role: "img",
                "aria-label": "Interactive 3D U versus V factorization, PLE shear, and receiver rotation figure",
                onMouseDown: e => startOrbitDrag(orbitUvRef, e),
                onTouchStart: e => startOrbitDrag(orbitUvRef, e),
                onKeyDown: e => handleOrbitKey(orbitUvRef, () => drawUvStars3DCanvas(drawStateRef.current.staticData, drawStateRef.current.uvGeomMode, drawStateRef.current.selectedUvCol, orbitUvRef.current), e)
              }),
              h("figcaption", { className: "io-bench-foot t-output" },
                activeUvObj
                  ? h("span", null, `${humanArm(activeUvObj.id)}: Faraday P2 ${activeUvObj.p2_exact_16}/16 · Sym ${activeUvObj.sym_exact_24}/24 · DNA ${activeUvObj.dna_exact_10}/10 · Arith ${activeUvObj.arith_exact_10}/10`)
                  : h("span", null, "Loading Stage 5B/5C arms…")
              )
            )
          )
        ),
        fisherCompare,
        h("div", { className: "io-toolbar" },
          h(T.Choice, {
            label: "Stage 5 matrix filter",
            options: ["All Stage 5 arms", "Stage 5B · U × V", "Stage 5C · Receivers"],
            value: uvFamilyFilter,
            onChange: setUvFamilyFilter
          }),
          uvCols.length > 0 && h(T.Select, {
            label: "Highlighted Stage 5 arm",
            options: uvCols,
            value: activeUvCol,
            onChange: setSelectedUvCol
          })
        ),
        uvCompare
      )
    ),

    /* ================================================================= */
    /* SECTION 3: EQUIVARIANT RELAY, RIVALRY & POLARITY (TRACKS II–VI)   */
    /* ================================================================= */
    h("div", { hidden: !showRelay, className: "io-stack" },
      h(
        T.Section,
        {
          kind: "figure",
          asks: "How does early attention cross block 20, pass the FFN20–26 gate, and separate polarity?",
          title: "Equivariant relay, Head-5 gate, reader rivalry & sublayer polarity (Tracks II–VI)"
        },

        // Track II & Track III Figures + Tables
        h("div", { className: "io-pair-grid" },
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "Track II · Multiplexed dual-route ratio (19 → 24)"),
              h("p", { className: "t-meta io-unit-sub" }, "Rules ride O→Q reads (>1.0×); physical quantities ride Direct-FFN (Lean r1a, r3).")
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("canvas", {
                id: "canvas-routes",
                className: "io-canvas io-canvas-compact",
                role: "img",
                "aria-label": "Track II read-mediated over direct-FFN ratio across task types"
              })
            )
          ),
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "Track III · 24a Head-5 isolation & FFN24..34 clamps"),
              h("p", { className: "t-meta io-unit-sub" }, "Head 5 value alone drives 25/32 East; clamping six essential FFN gates zeroes it (Lean r5a–c).")
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("canvas", {
                id: "canvas-track3",
                className: "io-canvas io-canvas-compact",
                role: "img",
                "aria-label": "Track III 24a single-head value isolation and FFN24 to FFN34 clamp profile"
              })
            )
          )
        ),
        t2Compare,
        t3Compare,

        // Track IV & Track V Figures + Tables
        h("div", { className: "io-pair-grid" },
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "Track IV · Dual-bank reader rivalry (21a vs 24a)"),
              h("p", { className: "t-meta io-unit-sub" }, "21a H6 (Bank 13) repairs +2.60; 24a H3 (Bank 14) opposes −4.70 (Lean r6a).")
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("canvas", {
                id: "canvas-track4",
                className: "io-canvas io-canvas-compact",
                role: "img",
                "aria-label": "Track IV dual-bank reader rivalry across 21a and 24a attention heads"
              })
            )
          ),
          h("div", { className: "io-figure-unit" },
            h("div", { className: "io-unit-head" },
              h("h3", { className: "t-instrument" }, "Track V · Sealed 2⁶ regional × sublayer attribution"),
              h("p", { className: "t-meta io-unit-sub" }, "Early O alone lifts Δd +4.24 (7/10); Mid F adds +1.23 edited synergy (Lean r7a–b).")
            ),
            h("div", { className: "io-toolbar" },
              h(T.Choice, {
                label: "Track V measure",
                options: ["Standalone vs edited-bg Δd", "Contrast widening (Δd − Δf)"],
                value: t5MetricMode,
                onChange: setT5MetricMode
              })
            ),
            h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
              h("canvas", {
                id: "canvas-track5",
                className: "io-canvas io-canvas-compact",
                role: "img",
                "aria-label": "Track V 64-mask regional and sublayer attribution on paired physics failures"
              })
            )
          )
        ),
        t4Compare,
        t5Compare,

        // Track VI Figure + Table
        h("div", { className: "io-figure-unit" },
          h("div", { className: "io-unit-head" },
            h("h3", { className: "t-instrument" }, "Track VI · Sublayer polarity separation (Δd, Δf, Δc)"),
            h("p", { className: "t-meta io-unit-sub" }, "Early O separates downhill (+0.44) from friction (−0.60) and ascent (−0.14), while FFN pushes ascent (+0.60, Lean r8a).")
          ),
          h("div", { className: "io-toolbar" },
            h(T.Choice, {
              label: "Track VI checkpoint view",
              options: ["Pass 2 (best.gguf)", "Pass 4 Δc comparison"],
              value: t6PassMode,
              onChange: setT6PassMode
            })
          ),
          h("figure", { className: "io-bench", "data-theme": benchThemeAttr },
            h("canvas", {
              id: "canvas-track6",
              className: "io-canvas io-canvas-compact",
              role: "img",
              "aria-label": "Track VI sublayer polarity separation on downhill, friction, and ascent"
            })
          )
        ),
        t6Compare
      )
    ),

    /* ================================================================= */
    /* SECTION 4: LEAN 4.36.0 PROOFS & EXACT-RAT WITNESSES               */
    /* ================================================================= */
    h("div", { hidden: !showLean, className: "io-stack" },
      h(
        T.Section,
        {
          kind: "reference",
          asks: "Which machine-checked Lean 4 theorems certify carrier filtering, equivariant relay, and Stock-Dead-Zone?",
          title: `Lean 4.36.0 kernel-verified theorems (${leanCount} theorems · ${sorryCount} sorry)`
        },
        h("div", { className: "io-toolbar" },
          h(T.Choice, {
            label: "Specification chapter",
            options: LEAN_GROUPS,
            value: leanGroup,
            onChange: setLeanGroup
          }),
          h(T.Search, {
            label: "Search theorems",
            placeholder: "Filter by name, statement, or tactic…",
            value: leanQuery,
            onChange: setLeanQuery
          }),
          selectOptions.length > 0 && h(T.Select, {
            label: "Jump to theorem",
            options: selectOptions,
            value: currentSelectOption,
            onChange: val => {
              const m = String(val).match(/^(\d+)\./);
              if (m) setSelectedThmId(String(Number(m[1]) - 1));
            }
          })
        ),
        inspectorItems.length > 0
          ? h(
              T.Inspector,
              {
                label: "Kernel-verified Lean 4 theorem",
                items: inspectorItems,
                value: effectiveThmId,
                onChange: setSelectedThmId
              },
              activeTheorem && h("div", { className: "io-stack" },
                h("p", { className: "t-ui" }, activeTheorem.summary),
                h(
                  T.Code,
                  { label: `${activeTheorem.file} · Line ${activeTheorem.line}` },
                  activeTheorem.snippet
                )
              )
            )
          : h(
              T.EmptyState,
              {
                title: "No matching Lean 4 theorems",
                action: h(T.Button, {
                  tone: "quiet",
                  onClick: () => { setLeanQuery(""); setLeanGroup("All 49"); }
                }, "Clear filters")
              },
              "Try another theorem name, tactic keyword, or chapter."
            ),
        witnessCompare,
        h(
          T.Disclosure,
          { title: "Inspect raw exact-Rat JSON witness bundle" },
          h(T.Code, { label: "Lean 4 exact-Rat witness JSON" }, JSON.stringify(witnessBundle, null, 2))
        )
      )
    ),

    // Footer Colophon
    h("footer", { className: "io-colophon t-meta" },
      h("span", null, "Torad Labs · Influence observatory · read only"),
      h("span", null, "Measurements and simulations are shown separately.")
    )
  );
}

window.ReactDOM.createRoot(document.getElementById("root")).render(h(ObservatoryApp));
})();
</script>
</body>
</html>
"""


def create_observatory_server(
    port: int,
    default_run_dir: Path,
    follow_file: Path | None = None,
) -> ThreadingHTTPServer:
    static_cache = load_static_bundle()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _serve_route(self, head_only: bool = False) -> None:
            if torad_kit.try_serve_torad_asset(self, head_only=head_only):
                return
            path = self.path.split('?', 1)[0]
            if path == '/api/static':
                body = json.dumps(static_cache, separators=(',', ':')).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
                return
            if path == '/api/live':
                cur_run = _resolve_run_dir(default_run_dir, follow_file)
                snap = load_live_track_snapshot(cur_run)
                body = json.dumps(snap, separators=(',', ':')).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
                return
            if path == '/favicon.ico':
                self.send_response(204)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            if path in ('/', '/index.html'):
                body = HTML_PAGE.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
                return
            self.send_error(404)

        def do_HEAD(self) -> None:  # noqa: N802
            self._serve_route(head_only=True)

        def do_GET(self) -> None:  # noqa: N802
            self._serve_route(head_only=False)

    class _ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    return _ReusableHTTPServer(('127.0.0.1', port), Handler)


def serve_observatory(port: int, default_run_dir: Path, follow_file: Path | None = None) -> int:
    srv = create_observatory_server(port, default_run_dir, follow_file=follow_file)
    print(f'Serving Stars of Influence & 69-Core Fisher Observatory at http://127.0.0.1:{srv.server_port}/ (run={default_run_dir.name})', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description='Serve the Stars of Influence & 69-Core Fisher Observatory.')
    ap.add_argument('--port', type=int, default=8097, help='HTTP port on 127.0.0.1 (default: 8097)')
    ap.add_argument('--run', default=str(DEFAULT_RUN_DIR), help='Live Track I-A run directory to watch')
    ap.add_argument('--follow-file', default='', help='Optional pointer file switching active run automatically')
    args = ap.parse_args()
    follow_p = Path(args.follow_file).resolve() if args.follow_file else None
    return serve_observatory(int(args.port), Path(args.run).resolve(), follow_file=follow_p)


if __name__ == '__main__':
    raise SystemExit(main())
