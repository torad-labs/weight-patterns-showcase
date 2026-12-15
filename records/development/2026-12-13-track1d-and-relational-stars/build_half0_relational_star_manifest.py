#!/usr/bin/env python3
"""Build static, SHA-256-verifiable Half-0 Relational-Star & Symbolic Half-0 manifest for Front 2.

Strictly uses Half-0 fitting-side records ONLY (zero Half-1, zero Faraday P2, zero reserved-40*):
  1. `physics_kar_stars` (15/15 Clean-60-v2 Half-0 spotless `C_clean` templates, 8 Fold 0 + 7 Fold 1):
     For each template, builds exact 1-token height perturbations `(00 base, 10 drop+1, 01 rise+1)`
     paired with the 3 computational receiver cues `(K, A, R)` (`15 * 9 = 135` short prefill token
     arrays; `endpoint = len(tokens) - 1`).
  2. `symbolic_half0_stars` (ended `half == 0` trajectories from `step3b_stock_48.json` with valid
     pre-deduction `t_m3_fork`, `op2`, `op3` integer indices, split 50/50 across Fold 0 and Fold 1):
     Pre-tokenized causal prefixes truncated at `max(t_m3_fork, op3) + 2` so active solver code
     contains zero tokenizers, zero vocabulary decoding, and zero text/regex inspection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = ROOT / 'records/development/2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json'
TOK_PATH = ROOT / 'models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json'
COHORT_PATH = ROOT / 'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json'
OBS_TOKS_PATH = ROOT / 'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-observe-tokens.json'
S48_PATH = ROOT / 'records/development/2026-12-02-stage3-primitive-double-dissociation/step3b_stock_48.json'

CHAT_HEAD = [2, 105, 2364, 107]
CHAT_TAIL = [106, 107, 105, 4368, 107]
RECEIVER_CUES = {
    'K': 'Initial kinetic energy =',
    'A': 'Available energy =',
    'R': 'Required energy =',
}


def _find_m3_fork_rel(tok: Tokenizer, gen_toks: list[int]) -> int:
    pcs = [tok.id_to_token(t).replace('\u2581', ' ') if tok.id_to_token(t) is not None else '' for t in gen_toks]
    cum, cur = [], 0
    for pc in pcs:
        cum.append((cur, cur + len(pc)))
        cur += len(pc)
    full = ''.join(pcs)
    m3 = re.search(
        r'(?i)(?:\*\*|\b)(?:adjustment\s*3|move\s*3|maneuver\s*3|step\s*3|3\.\s*(?:third|pull|move))[^\n]*\n',
        full,
    )
    if not m3:
        return -1
    ch = m3.end() - 1
    return next((k for k, (_a, b) in enumerate(cum) if b > ch), -1)


def _perturb_single_height_in_prompt(prompt: str, kind: str, old_val: int, new_val: int) -> str:
    if kind == 'drop':
        pat = re.compile(rf'(\b(?:descends|drops)\s+){old_val}(\s*m\b)')
    elif kind == 'rise':
        pat = re.compile(rf'(\b(?:destination|height|platform|ledge|summit)\s+){old_val}(\s*m\b)')
    else:
        raise ValueError(kind)
    matches = list(pat.finditer(prompt))
    if len(matches) != 1:
        raise RuntimeError(f'Expected exactly 1 {kind}={old_val} match in prompt, got {len(matches)}: {prompt!r}')
    m = matches[0]
    return prompt[:m.start(2) - len(str(old_val))] + str(new_val) + prompt[m.start(2):]


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    cohort = json.loads(COHORT_PATH.read_text(encoding='utf-8'))
    obs_by_id = {m['id']: m for m in json.loads(OBS_TOKS_PATH.read_text(encoding='utf-8'))}

    cue_tokens = {k: tok.encode(v, add_special_tokens=False).ids for k, v in RECEIVER_CUES.items()}
    assert cue_tokens['K'] == [22995, 26070, 2778, 578]
    assert cue_tokens['A'] == [21550, 2778, 578]
    assert cue_tokens['R'] == [23520, 2778, 578]

    # 1. All 15 Half-0 Clean-60-v2 C_clean donors (exact fold parity with right_members[idx % 2])
    fit_members = [m for m in cohort if m.get('half') == 0]
    right_members = [m for m in fit_members if bool(m['correct'])]
    assert len(right_members) == 15

    physics_templates: list[dict[str, Any]] = []
    physics_sequences: list[dict[str, Any]] = []

    for idx, m in enumerate(right_members):
        mid = str(m['id'])
        fold = idx % 2
        ot = obs_by_id[mid]
        p_len = int(ot['prompt_tokens'])
        pt_00 = list(ot['tokens'][:p_len])
        pr_00 = str(m['prompt'])
        enc_00 = CHAT_HEAD + tok.encode(pr_00, add_special_tokens=False).ids + CHAT_TAIL
        assert enc_00 == pt_00, f'Prompt token mismatch on {mid}'

        drop0 = int(m['parameters']['drop'])
        rise0 = int(m['parameters']['rise'])
        assert 1 <= drop0 <= 8 and 1 <= rise0 <= 8

        pr_10 = _perturb_single_height_in_prompt(pr_00, 'drop', drop0, drop0 + 1)
        pr_01 = _perturb_single_height_in_prompt(pr_00, 'rise', rise0, rise0 + 1)
        pt_10 = CHAT_HEAD + tok.encode(pr_10, add_special_tokens=False).ids + CHAT_TAIL
        pt_01 = CHAT_HEAD + tok.encode(pr_01, add_special_tokens=False).ids + CHAT_TAIL
        assert len(pt_10) == len(pt_00) and len(pt_01) == len(pt_00)

        diff_10 = [j for j in range(len(pt_00)) if pt_10[j] != pt_00[j]]
        diff_01 = [j for j in range(len(pt_00)) if pt_01[j] != pt_00[j]]
        assert len(diff_10) == 1 and len(diff_01) == 1 and diff_10[0] != diff_01[0]

        cell_prompts = {'00': pt_00, '10': pt_10, '01': pt_01}
        seq_ids_map: dict[str, str] = {}
        for cell_key, base_pt in cell_prompts.items():
            for rec_key in ('K', 'A', 'R'):
                full_toks = base_pt + cue_tokens[rec_key]
                sid = f'pstar-{idx:02d}-{mid}-c{cell_key}-{rec_key}'
                seq_ids_map[f'{cell_key}_{rec_key}'] = sid
                physics_sequences.append({
                    'id': sid,
                    'template_index': idx,
                    'donor_id': mid,
                    'fold': fold,
                    'cell': cell_key,
                    'receiver': rec_key,
                    'prompt_tokens': len(base_pt),
                    'endpoint': len(full_toks) - 1,
                    'tokens': full_toks,
                })

        physics_templates.append({
            'template_index': idx,
            'donor_id': mid,
            'fold': fold,
            'm_kg': int(m['parameters']['m']),
            'v_m_s': int(m['parameters']['v']),
            'loss_J': int(m['parameters']['loss']),
            'drop_base_m': drop0,
            'drop_pert_m': drop0 + 1,
            'rise_base_m': rise0,
            'rise_pert_m': rise0 + 1,
            'drop_slot': diff_10[0],
            'rise_slot': diff_01[0],
            'common_prompt_len': len(pt_00),
            'sequences': seq_ids_map,
        })

    # 2. Symbolic Half-0 operational trajectories (`half == 0` ONLY from step3b_stock_48.json)
    s48 = json.loads(S48_PATH.read_text(encoding='utf-8'))
    h0_records = [r for r in s48['records'] if int(r.get('half', -1)) == 0]
    assert len(h0_records) == 24

    sym_clean: list[dict[str, Any]] = []
    sym_wrong: list[dict[str, Any]] = []
    for r in h0_records:
        sc = r['scores']
        ev = r['events']
        if not bool(sc.get('ended')):
            continue
        gen_toks = [int(t) for t in r['gen_toks']]
        tf_rel = _find_m3_fork_rel(tok, gen_toks)
        op2_rel = int(ev.get('op2', -1))
        op3_rel = int(ev.get('op3', -1))
        if tf_rel < 0 or op2_rel < 0 or op3_rel < 0 or op2_rel >= tf_rel or tf_rel >= len(gen_toks):
            continue
        pr_toks = CHAT_HEAD + tok.encode(str(r['prompt']), add_special_tokens=False).ids + CHAT_TAIL
        assert len(pr_toks) == int(r['p_len']), f"p_len mismatch on {r['id']}: {len(pr_toks)} vs {r['p_len']}"
        cut_rel = min(len(gen_toks), max(tf_rel, op3_rel) + 2)
        full_toks = pr_toks + gen_toks[:cut_rel]
        # Note: in observe-stream, step 0 of response is predicted at token index `p_len - 1`,
        # and `gen_toks[k]` is fed at token index `p_len + k` ( wait: let's store BOTH exact
        # sequence token positions `p_len - 1 + rel` matching step3b_fit_half0_prefork_op.py! ).
        p0 = len(pr_toks) - 1
        entry = {
            'id': f"sstar-{r['id']}",
            'source_id': str(r['id']),
            'domain': str(r['domain']),
            'template': str(r['template']),
            'op_ok': bool(sc['op_ok']),
            'task_exact': bool(sc['task_exact']),
            'prompt_tokens': len(pr_toks),
            'idx_op2': p0 + op2_rel,
            'idx_m3_fork': p0 + tf_rel,
            'idx_op3': p0 + op3_rel,
            'tokens': full_toks,
        }
        assert 0 <= entry['idx_op2'] < len(full_toks)
        assert 0 <= entry['idx_m3_fork'] < len(full_toks)
        assert 0 <= entry['idx_op3'] < len(full_toks)
        if entry['op_ok']:
            sym_clean.append(entry)
        else:
            sym_wrong.append(entry)

    # Deterministic alternating fold assignment within op_ok=True and op_ok=False
    for i, e in enumerate(sym_clean):
        e['fold'] = i % 2
    for i, e in enumerate(sym_wrong):
        e['fold'] = i % 2
    symbolic_sequences = sym_clean + sym_wrong

    def _canon_tok_sha(items: list[dict[str, Any]]) -> str:
        payload = [{'id': str(it['id']), 'tokens': [int(x) for x in it['tokens']]} for it in items]
        return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode('utf-8')).hexdigest()

    manifest = {
        'format': 'half0-relational-stars/1',
        'provenance': {
            'clean60_cohort': 'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-cohort.json',
            'clean60_tokens': 'studies/04-round-2-overlap/inputs/clean-60-v2/clean-60-v2-observe-tokens.json',
            'symbolic_half0_source': 'records/development/2026-12-02-stage3-primitive-double-dissociation/step3b_stock_48.json',
            'half_restriction': 'strictly half == 0 only (zero Half-1, zero Faraday P2, zero reserved-40*)',
            'Lean_theorems': 'spec/lean/StockZeroDzAndReceiverStars.lean (t4-t7)',
        },
        'physics_kar_stars': {
            'template_count': len(physics_templates),
            'fold0_templates': sum(1 for t in physics_templates if t['fold'] == 0),
            'fold1_templates': sum(1 for t in physics_templates if t['fold'] == 1),
            'sequence_count': len(physics_sequences),
            'tokens_sha256': _canon_tok_sha(physics_sequences),
            'templates': physics_templates,
            'sequences': physics_sequences,
        },
        'symbolic_half0_stars': {
            'clean_count': len(sym_clean),
            'wrong_count': len(sym_wrong),
            'fold0_clean': sum(1 for e in sym_clean if e['fold'] == 0),
            'fold1_clean': sum(1 for e in sym_clean if e['fold'] == 1),
            'fold0_wrong': sum(1 for e in sym_wrong if e['fold'] == 0),
            'fold1_wrong': sum(1 for e in sym_wrong if e['fold'] == 1),
            'sequence_count': len(symbolic_sequences),
            'tokens_sha256': _canon_tok_sha(symbolic_sequences),
            'sequences': symbolic_sequences,
        },
    }
    OUT_PATH.write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    sha = hashlib.file_digest(OUT_PATH.open('rb'), 'sha256').hexdigest()
    print(
        f'WROTE {OUT_PATH}\n'
        f'  sha256={sha}\n'
        f'  physics_kar_stars: {len(physics_templates)} templates ({len(physics_sequences)} seqs)\n'
        f'  symbolic_half0_stars: {len(sym_clean)} clean + {len(sym_wrong)} wrong ({len(symbolic_sequences)} seqs)'
    )


if __name__ == '__main__':
    main()
