#!/usr/bin/env python3
"""Unit tests for the pure-computation 3-line path feed & live UI card."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

OBS_DIR = Path(__file__).resolve().parent
REPO = OBS_DIR.parents[1]
if str(OBS_DIR) not in sys.path:
    sys.path.insert(0, str(OBS_DIR))

import trace_path_card as card  # noqa: E402
import trace_snapshot as feed  # noqa: E402


class TestTracePathStream(unittest.TestCase):
    def test_refuses_reserved_40b_and_binary_paths(self) -> None:
        with self.assertRaises(PermissionError):
            feed.build_snapshot(REPO / 'studies/04-round-2-overlap/inputs/acquisition/reserved-40b')
        with self.assertRaises(PermissionError):
            feed._read_json(Path('reserved-40b/declaration.json'))
        with self.assertRaises(PermissionError):
            feed._read_json(Path('reserved-40-original/declaration.json'))
        with self.assertRaises(PermissionError):
            feed._read_json(Path('turn-attention-0.f32'))
        with self.assertRaises(PermissionError):
            feed._read_json(Path('model.gguf'))
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / 'secret.f32'
            target.write_bytes(b'\x00' * 16)
            link = Path(td) / 'innocent.json'
            link.symlink_to(target)
            with self.assertRaises(PermissionError):
                feed._read_json(link)

    def test_missing_archive_is_not_running(self):
        with tempfile.TemporaryDirectory() as td:
            snap = feed.build_snapshot(Path(td))
            self.assertEqual(snap['status'], 'queued')
            self.assertEqual(snap['path']['n_done'], 0)

    def test_native_live_three_line_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / 'run-a-synthetic'
            rdir.mkdir()
            (rdir / 'declaration.json').write_text(
                json.dumps({
                    'rule': {
                        'objective_mode': 'localized',
                        'localized_stay_terms': True,
                        'localized_unshrunk_donor': False,
                    },
                    'parameters': {'step_scale': {'value': 1.0}},
                }),
                encoding='utf-8',
            )
            rows = []
            for pos in range(5):
                layer = pos // 2
                kind = 'attention' if pos % 2 == 0 else 'feedforward'
                mat = f'{layer}{"a" if kind == "attention" else "f"}'
                rows.append({
                    'position': pos,
                    'layer': layer,
                    'kind': kind,
                    'matrix': mat,
                    'written': pos > 0,
                    'ask_turn_rms': 0.0 if pos == 0 else 0.10,
                    'sigma_turn': 0.0 if pos == 0 else 0.90,
                    'pre_wrong_turn_rem_rms': 0.0 if pos == 0 else 0.08,
                    'post_wrong_turn_rem_rms': 0.0 if pos == 0 else 0.04,
                    'pre_corr_drift_rms': 0.0,
                    'post_corr_drift_rms': 0.0 if pos == 0 else 0.004,
                    'dw_over_w_pct': 0.0 if pos == 0 else 1.25,
                    'path_gap_rms': 0.0 if pos == 0 else 0.12,
                    'pre_path_wrong_proj': 0.0 if pos == 0 else 0.15,
                    'post_path_wrong_proj': 0.0 if pos == 0 else 0.55,
                    'pre_path_sq_closed_pct': 0.0 if pos == 0 else 25.0,
                    'post_path_sq_closed_pct': 0.0 if pos == 0 else 72.5,
                    'post_path_orth_rms': 0.0 if pos == 0 else 0.012,
                    'pre_path_corr_proj': 1.0,
                    'post_path_corr_proj': 1.0 if pos == 0 else 1.01,
                    'post_path_net_sep_closed': 0.0 if pos == 0 else 0.54,
                })
            (rdir / 'build.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            (rdir / 'live-progress.json').write_text(
                json.dumps({
                    'format': 'io-influence-path-live/2',
                    'run': rdir.name,
                    'objective_mode': 'localized',
                    'step_scale': 1.0,
                    'max_passes': 1,
                    'current_pass': 1,
                    'phase': 'pass_1_building',
                    'done': False,
                    'completed_matrices': 5,
                    'total_matrices': 70,
                    'matrices': rows,
                }),
                encoding='utf-8',
            )

            snap = feed.build_snapshot(rdir)
            p = snap['path']
            self.assertEqual(p['source'], 'native_live')
            self.assertEqual(p['n_total'], 70)
            self.assertEqual(p['n_done'], 5)
            self.assertEqual(p['current_matrix'], '2a')
            # Control merge 0a locked exact
            self.assertEqual(p['g'][0], 0.0)
            self.assertEqual(p['w'][0], 0.0)
            self.assertEqual(p['c'][0], 1.0)
            # Completed merges carry exact native values
            self.assertAlmostEqual(p['g'][1], 0.12, places=4)
            self.assertAlmostEqual(p['w'][1], 0.55, places=4)
            self.assertAlmostEqual(p['wp'][1], 0.15, places=4)
            self.assertAlmostEqual(p['sq'][1], 72.5, places=2)
            self.assertAlmostEqual(p['c'][1], 1.01, places=4)
            # Pending merges are None (not fabricated)
            self.assertIsNone(p['w'][5])
            self.assertIsNone(p['c'][5])

            line = json.dumps(snap, allow_nan=False)
            parsed = json.loads(line)
            self.assertEqual(parsed['format'], 'trace-path/2')

    def test_real_localized_and_comparison_snapshot_and_card_html(self) -> None:
        loc_dir = REPO / 'studies/04-round-2-overlap/runs/io-influence-path-localized'
        compare_dir = REPO / 'studies/04-round-2-overlap/runs/io-influence-path-clean60-c-livediff'
        if not loc_dir.exists():
            self.skipTest('io-influence-path-localized not present')

        refs = []
        if compare_dir.exists():
            ref = feed.build_compact_reference(compare_dir, label='Run C')
            self.assertIsNotNone(ref)
            refs.append(ref)

        snap = feed.build_snapshot(loc_dir, compare_refs=refs)
        p = snap['path']
        self.assertEqual(p['source'], 'eval_identical_tokens')
        self.assertEqual(p['n_done'], 70)
        edit = json.loads((loc_dir / 'edit.json').read_text())
        self.assertEqual(snap['accepted_matrices'], edit['matrices_written'])
        self.assertEqual(max(p['dw']), max(row['dw_over_w_pct'] for row in edit['matrices']))
        self.assertEqual(p['control_0a_diff'], 0.0)
        self.assertGreater(p['median_wrong_proj'], 0.35)
        self.assertGreater(p['median_sq_closed_pct'], 55.0)
        self.assertIn('h1_w', p)
        self.assertEqual(len(p['h1_w']), 70)
        self.assertGreater(p['h1_median_sq_closed_pct'], 50.0)

        # Replay slice keeps n_done bounded without mutating full files
        snap_mid = feed.build_snapshot(loc_dir, limit_n=25)
        self.assertEqual(snap_mid['status'], 'replaying')
        self.assertEqual(snap_mid['path']['n_done'], 25)
        self.assertIsNotNone(snap_mid['path']['w'][24])
        self.assertIsNone(snap_mid['path']['w'][25])

        html = card.render_path_card_html(snap)
        self.assertIn('/torad-kit/components/bundle.js', html)
        self.assertIn('/api/snap', html)
        self.assertIn('ReactDOM.createRoot', html)
        self.assertNotIn('</script><script>bad', card.render_path_card_html({'run': '</script><script>bad'}))
        self.assertIn('Correct Path', html)
        self.assertIn('Wrong Path', html)
        self.assertIn('Edited model', html)


if __name__ == '__main__':
    unittest.main()
