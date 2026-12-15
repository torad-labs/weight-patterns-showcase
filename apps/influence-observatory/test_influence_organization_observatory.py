"""Unit tests for `apps/influence-observatory/influence_organization_observatory.py`."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'apps/influence-observatory') not in sys.path:
    sys.path.insert(0, str(ROOT / 'apps/influence-observatory'))

import influence_organization_observatory as ioo


class TestInfluenceOrganizationObservatory(unittest.TestCase):
    def test_static_bundle_loads_real_empirical_and_lean_records(self):
        bundle = ioo.load_static_bundle()
        self.assertEqual(bundle['lean_sorry_count'], 0)
        self.assertGreaterEqual(bundle['lean_theorem_count'], 48)
        self.assertEqual(len(bundle['receiver_star_simulator']), 6)
        rstar_by_id = {r['id']: r for r in bundle['receiver_star_simulator']}
        self.assertLess(rstar_by_id['track_1d_stock_zero_dz']['clean_drift'], rstar_by_id['track_1c_stock_dz_floored']['clean_drift'] * 0.5)
        self.assertLess(rstar_by_id['front2_natural_unit_stars']['clean_drift'], rstar_by_id['front2_inv_trace_blown_stars']['clean_drift'])
        self.assertGreater(rstar_by_id['front2_natural_unit_stars']['dom2_acc_pct'], 60.0)
        self.assertGreaterEqual(len(bundle['matrix_selectivity']), 5)
        self.assertGreaterEqual(len(bundle['uv_arms']), 12)
        self.assertGreaterEqual(len(bundle['fisher_arms']), 3)
        self.assertGreaterEqual(len(bundle['track2_routes']), 6)
        self.assertEqual(len(bundle['track2_funnel']), 4)
        self.assertEqual(sum(r['joined_forecast_of_84'] for r in bundle['track2_funnel']), 282)
        south = next(r for r in bundle['track2_funnel'] if r['id'] == 'south')
        self.assertEqual(south['q24_both_pref_of_16'], 6)
        self.assertEqual(south['exec_both_correct_of_16'], 0)
        self.assertGreaterEqual(len(bundle['track3_gates']), 9)
        self.assertEqual(len(bundle['track3_bars']), 19)
        h5 = next(r for r in bundle['track3_bars'] if r['label'] == 'H5')
        self.assertEqual(h5['east_of_32'], 25)
        self.assertEqual(len(bundle['track4_heads']), 16)
        h21_6 = next(r for r in bundle['track4_heads'] if r['label'] == '21a H6')
        h24_3 = next(r for r in bundle['track4_heads'] if r['label'] == '24a H3')
        self.assertAlmostEqual(h21_6['d_045_wrong'], 2.596, places=2)
        self.assertAlmostEqual(h24_3['d_029_right'], -4.704, places=2)
        self.assertEqual(len(bundle['track4_cascade']), 10)
        joint = next(r for r in bundle['track4_cascade'] if r['key'] == 'joint/swap/all/live')
        self.assertLess(joint['m_045'], 0.0)
        self.assertLess(joint['m_029'], 0.0)
        self.assertEqual(len(bundle['track5_masks']), 12)
        eo = next(r for r in bundle['track5_masks'] if r['mask'] == '1')
        p2_full = next(r for r in bundle['track5_masks'] if r['mask'] == '63')
        self.assertEqual(eo['downhill_of_10'], 7)
        self.assertAlmostEqual(eo['dd_alone'], 4.242, places=2)
        self.assertAlmostEqual(p2_full['widening_d_minus_f'], 5.362, places=2)
        self.assertGreaterEqual(len(bundle['track5_relay']), 10)
        x20_only = next(r for r in bundle['track5_relay'] if r['label'].startswith('X20 Residual Alone'))
        banks_only = next(r for r in bundle['track5_relay'] if r['label'].startswith('Both Revised KV13'))
        self.assertEqual(x20_only['downhill_of_10'], 7)
        self.assertEqual(banks_only['downhill_of_10'], 3)
        self.assertEqual(len(bundle['track6_polarity']), 7)
        t6_eo = next(r for r in bundle['track6_polarity'] if r['bit'] == '1')
        t6_mf = next(r for r in bundle['track6_polarity'] if r['bit'] == '8')
        self.assertAlmostEqual(t6_eo['dd_p2'], 0.439, places=2)
        self.assertAlmostEqual(t6_eo['df_p2'], -0.600, places=2)
        self.assertAlmostEqual(t6_eo['dc_p2'], -0.136, places=2)
        self.assertAlmostEqual(t6_mf['dc_p2'], 0.601, places=2)
        self.assertEqual(len(bundle['track6_transfer']), 7)
        nat_st = next(r for r in bundle['track6_transfer'] if r['label'].startswith('Native GPU Stock'))
        cpu_eo = next(r for r in bundle['track6_transfer'] if r['label'].startswith('CPU Early O'))
        self.assertEqual(nat_st['dna_exact_10'], 4)
        self.assertEqual(cpu_eo['dna_exact_10'], 5)

        fisher_by_id = {r['id']: r for r in bundle['fisher_arms']}
        self.assertIn('tube69_clean_prose8_fisher', fisher_by_id)
        win = fisher_by_id['tube69_clean_prose8_fisher']
        self.assertEqual(win['p2_exact_16'], 13)
        self.assertEqual(win['cond30_exact'], 30)
        self.assertEqual(win['dna_exact_10'], 4)

        self.assertEqual(len(bundle['track1b_slices']), 6)
        slices_by_role = {r['role']: r for r in bundle['track1b_slices']}
        self.assertEqual(slices_by_role['p4_o']['p2_exact_16'], 11)
        self.assertEqual(slices_by_role['p4_o']['climb_add'], 0)
        self.assertEqual(slices_by_role['early_o']['p2_exact_16'], 11)
        self.assertEqual(slices_by_role['early_o']['climb_add'], 0)
        self.assertEqual(slices_by_role['all_f']['arith_exact_10'], 7)
        self.assertEqual(slices_by_role['full_p2']['dna_exact_10'], 7)
        self.assertAlmostEqual(slices_by_role['full_p2']['tube_closed_pct'], 40.17, places=2)

        self.assertEqual(len(bundle['track1b_simulator']), 5)
        sim_by_id = {r['id']: r for r in bundle['track1b_simulator']}
        self.assertLess(
            sim_by_id['sim_stock_deadzone_69core']['clean_drift'],
            sim_by_id['sim_recentered_unfloored_1e4']['clean_drift'] * 0.75,
        )
        self.assertGreater(
            sim_by_id['sim_stock_deadzone_69core']['tube_closed_pct'],
            sim_by_id['sim_zero_radius_point_anchor']['tube_closed_pct'] + 10.0,
        )
        self.assertGreater(
            sim_by_id['sim_stock_deadzone_69core']['selectivity_x'],
            sim_by_id['sim_recentered_unfloored_1e4']['selectivity_x'],
        )

    def test_archive_uses_real_passes_not_matrix_events(self):
        snap = ioo.load_live_track_snapshot(ioo.DEFAULT_RUN_DIR)
        self.assertTrue(snap["archived"])
        self.assertEqual(snap["best_pass"], 7)
        self.assertEqual(snap["current_pass"], 9)
        self.assertEqual(len(snap["passes"]), 9)
        self.assertEqual(snap["blocks"], [])

    def test_live_track_snapshot_handles_preparing_and_running_states(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / 'nonexistent-run'
            s0 = ioo.load_live_track_snapshot(missing)
            self.assertFalse(s0['exists'])
            self.assertEqual(s0['status'], 'preparing')

            rdir = Path(td) / 'harmony-live'
            (rdir / 'pass-1').mkdir(parents=True)
            row1 = {'position': 1, 'matrix': '0f', 'written': True, 'beta_eff': 1.12, 'beta_bg_eff': 1.04}
            (rdir / 'pass-1' / 'build.jsonl').write_text(json.dumps(row1) + '\n', encoding='utf-8')
            (rdir / 'live-progress.json').write_text(
                json.dumps({'run': 'harmony-live', 'status': 'running', 'phase': 'pass_1_building', 'current_pass': 1}),
                encoding='utf-8',
            )
            s1 = ioo.load_live_track_snapshot(rdir)
            self.assertTrue(s1['exists'])
            self.assertEqual(s1['current_pass'], 1)
            self.assertEqual(len(s1['blocks']), 1)
            self.assertAlmostEqual(s1['blocks'][0]['beta_bg_eff'], 1.04)

            (rdir / 'observability').mkdir(parents=True)
            (rdir / 'observability' / 'events.jsonl').write_text(
                json.dumps({'status': 'FAILED', 'error': 'CalledProcessError'}) + '\n',
                encoding='utf-8',
            )
            s_fail = ioo.load_live_track_snapshot(rdir)
            self.assertEqual(s_fail['status'], 'failed')
            self.assertIn('CalledProcessError', s_fail['phase'])

    def test_torad_design_system_contract_and_invariants(self):
        html = ioo.HTML_PAGE
        lower_html = html.lower()

        # 1. Official Torad Design System stylesheets, React globals, and bundle
        for include in (
            '/torad-kit/tokens.css',
            '/torad-kit/components/bundle.css',
            '/torad-kit/react-globals.js',
            '/torad-kit/components/bundle.js',
            'window.Torad',
            'window.React',
            'window.ReactDOM',
            'localStorage.getItem("torad-theme")',
        ):
            self.assertIn(include, html)

        # 2. Real mounted window.Torad components
        for comp in (
            'T.Page', 'T.Bar', 'T.RunProgress', 'T.Notice', 'T.Status', 'T.Badge',
            'T.Section', 'T.Readout', 'T.Meter', 'T.Bars', 'T.Choice', 'T.Select',
            'T.Search', 'T.Compare', 'T.Inspector', 'T.Code', 'T.Disclosure',
            'T.Button', 'T.Toggle', 'T.EmptyState',
        ):
            self.assertIn(comp, html)

        # 3. Zero retired serif / brown-leather or legacy slate / neon styling
        for forbidden in (
            'fraunces', 'source serif', 'ibm plex mono',
            '#17110c', '#281c13', '#110c08', '#21170f', '#eee0c2', '#c2b391',
            '#a99c7c', '#978a6f', '#070b14', '#0e1525', '#121c31', '#a78bfa',
            '#c4b5fd', '#ff6b6b', '#38d9c0', '#56c2ff', '#3dd68c', '#8ea2c6',
        ):
            self.assertNotIn(forbidden, lower_html)

        self.assertIn('window.Workspaces.links', html)
        self.assertIn('/torad-kit/workspaces.js', html)
        for tab_name in ('69-core', 'Factorized U × V', 'Relay & polarity', 'Lean 4 proofs', 'All'):
            self.assertIn(tab_name, html)
        self.assertIn('requestAnimationFrame', html)
        self.assertIn('getComputedStyle', html)

        # 5. Layout & typography guardrails: zero host overrides on .tr-*/.tk-*/.tl-*, >= 12px floor
        style_match = re.search(r'<style>(.*?)</style>', html, flags=re.S)
        self.assertIsNotNone(style_match)
        style_css = style_match.group(1)
        self.assertNotIn('.tr-', style_css)
        self.assertNotIn('.tk-', style_css)
        self.assertNotIn('.tl-', style_css)
        self.assertNotIn('max-height:', lower_html)

        font_px = [
            float(m)
            for m in re.findall(r'(?:font-size\s*:\s*|\b\d{3}\s+)(\d+(?:\.\d+)?)px', html)
        ]
        self.assertTrue(font_px, 'Expected explicit px font sizes in canvas drawing routines')
        self.assertGreaterEqual(min(font_px), 12.0)

        # 6. All 12 interactive 2D/3D bench-screen canvases present
        for canvas_id in (
            'canvas-live', 'canvas-3d', 'canvas-track1b', 'canvas-t1a-weights',
            'canvas-receiver-stars',
            'canvas-sel', 'canvas-uv-stars', 'canvas-routes', 'canvas-track3',
            'canvas-track4', 'canvas-track5', 'canvas-track6',
        ):
            self.assertIn(f'"{canvas_id}"', html)

    def test_ephemeral_http_server_serves_torad_kit_and_api_routes(self):
        srv = ioo.create_observatory_server(0, ioo.DEFAULT_RUN_DIR)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            base = f'http://127.0.0.1:{port}'
            with urlopen(f'{base}/torad-kit/tokens.css', timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                tokens_body = resp.read().decode('utf-8')
                self.assertIn('--ground: #fcfdfb;', tokens_body)
                self.assertIn('--bench-screen: #071f21;', tokens_body)

            for asset_path in (
                '/torad-kit/components/bundle.css',
                '/torad-kit/components/bundle.js',
                '/torad-kit/react-globals.js',
                '/torad-kit/fonts/manrope.ttf',
                '/',
            ):
                with urlopen(f'{base}{asset_path}', timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertGreater(len(resp.read()), 64)

            head_req = Request(f'{base}/torad-kit/tokens.css', method='HEAD')
            with urlopen(head_req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)

            with urlopen(f'{base}/api/static', timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                st = json.loads(resp.read().decode('utf-8'))
                self.assertGreaterEqual(st['lean_theorem_count'], 37)

            with urlopen(f'{base}/api/live', timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                lv = json.loads(resp.read().decode('utf-8'))
                self.assertIn('status', lv)
                self.assertIn('total_matrices', lv)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
