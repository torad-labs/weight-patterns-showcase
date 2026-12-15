"""Prospective device routing preserves the actual inverse/BF16 connection."""
import copy
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from typing import Any

import numpy as np
import torch

from pipeline.observability import Recorder
from pipeline.observability.instrumentation import TARGETS, instrument
from pipeline.weight_edit import joint_functional_step as joint, joint_inverse, turn_correction
from pipeline.weight_edit import vector_device_loop as device_loop
from tests.test_joint_functional_step import SmallModel
from tests import test_turn_correction as correction_fixture


class DeviceRouteTests(unittest.TestCase):
    def test_complete_inverse_and_bf16_adapter_match_without_modifying_weights(self):
        graph = correction_fixture.TwoMatrixGraph()
        weights = graph.w
        snapshots = {name: weight.clone() for name, weight in weights.items()}
        reference = correction_fixture.TurnCorrectionTests().reference(graph, [7], target=.5)
        original_solver = joint_inverse.solve
        expected = turn_correction.propose(graph, [7], reference, member='one')
        callbacks = []
        with device_loop.solver_route('cpu', 'cpu', None):
            self.assertIs(joint_inverse.solve, original_solver)
            actual = turn_correction.propose(graph, [7], reference, member='one',
                progress=lambda iteration, objective: callbacks.append((iteration, objective)))
        self.assertIs(joint.joint_inverse, joint_inverse)
        self.assertIs(graph.w, weights)
        self.assertEqual(actual.native.status, expected.native.status)
        self.assertEqual(actual.native.status, 'accepted')
        assert actual.inverse is not None and expected.inverse is not None
        assert actual.native.weights is not None and expected.native.weights is not None
        self.assertEqual(actual.inverse.objectives, expected.inverse.objectives)
        self.assertEqual(callbacks, list(enumerate(actual.inverse.objectives)))
        self.assertEqual(actual.native.value, expected.native.value)
        self.assertEqual(actual.native.length, expected.native.length)
        self.assertEqual(actual.native.trials, expected.native.trials)
        np.testing.assert_array_equal(actual.pairs, expected.pairs)
        self.assertFalse(actual.native.closure)
        for name in graph.leaves:
            torch.testing.assert_close(graph.w[name], snapshots[name], rtol=0, atol=0)
            self.assertIsNone(graph.w[name].grad)
            np.testing.assert_array_equal(actual.native.weights[name], expected.native.weights[name])
        self.assertTrue(all(weight.device.type == 'cpu' for weight in actual.inverse.changes))

    def test_callback_failure_restores_adapter_and_graph_mapping(self):
        model = SmallModel()
        weights = model.w
        traces = {'one': joint.Trace(model, [1], lambda forward: forward['value'] - 1)}
        def stopped(iteration, objective):
            raise RuntimeError('deliberate callback failure')
        with self.assertRaisesRegex(RuntimeError, 'deliberate callback'):
            with device_loop.solver_route('cpu', 'cpu', None):
                joint.inverse(model, tuple(weights), traces, expected_members=['one'], progress=stopped)
        self.assertIs(joint.joint_inverse, joint_inverse)
        self.assertIs(model.w, weights)
        with device_loop.solver_route('cpu', 'cpu', None):
            _, result = joint.inverse(model, tuple(weights), traces, expected_members=['one'])
        self.assertEqual(result.objectives[-1], 0.)

    def test_wrong_graph_device_is_rejected_before_any_vector_allocation(self):
        with device_loop.solver_route('cuda:0', 'cuda:1', 1):
            with patch.object(device_loop.joint_inverse_device, 'solve') as candidate:
                with self.assertRaisesRegex(ValueError, 'graph device'):
                    joint.joint_inverse.solve(lambda weight: weight - 1, (torch.zeros(1),))
                candidate.assert_not_called()
        self.assertIs(joint.joint_inverse, joint_inverse)

    def test_nested_routes_are_rejected_without_losing_outer_route(self):
        with device_loop.solver_route('cpu', 'cpu', None):
            outer = joint.joint_inverse
            with self.assertRaisesRegex(RuntimeError, 'only one'):
                with device_loop.solver_route('cpu', 'cpu', None):
                    self.fail('nested route should not open')
            self.assertIs(joint.joint_inverse, outer)
        self.assertIs(joint.joint_inverse, joint_inverse)

    def test_observer_records_one_solve_with_scoped_products_and_restores_both_modules(self):
        model = SmallModel()
        traces = {'one': joint.Trace(model, [1], lambda forward: forward['value'] - 1)}
        old = joint_inverse.solve
        selected = tuple(item for item in TARGETS if item[0] in
                         ('joint_inverse', 'joint_inverse_device', 'joint_functional_step'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'events.jsonl'
            recorder = Recorder(path, dict(folder='device-fixture', original_model_sha256='original',
                                           reference_sha256='reference'))
            with instrument(recorder, selected), recorder.context(training_step=4, model_sha256='current'):
                with device_loop.solver_route('cpu', 'cpu', None):
                    _, solved = joint.inverse(model, tuple(model.w), traces, expected_members=['one'])
            recorder.close()
            events = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertIs(joint_inverse.solve, old)
        self.assertIs(joint.joint_inverse, joint_inverse)
        starts = [row for row in events if row['event'] == 'span_start']
        solves = [row for row in starts if row['name'] == 'solver.solve']
        self.assertEqual(len(solves), 1)
        products = [row for row in starts if row['name'] in ('solver.jvp', 'solver.vjp')]
        self.assertGreaterEqual(len(products), 3)
        self.assertEqual([row['attributes']['solver_product_index'] for row in products],
                         list(range(1, len(products) + 1)))
        for row in products:
            self.assertEqual(row['parent_trace_id'], solves[0]['trace_id'])
            self.assertEqual(row['attributes']['training_step'], 4)
            self.assertEqual(row['attributes']['model_sha256'], 'current')
            self.assertEqual(row['attributes']['trace_level'], 'detail')
        metrics = [row for row in events if row.get('name') == 'solver.step_4.linear_objective']
        self.assertEqual(len(metrics), len(solved.objectives))
        self.assertFalse(any(row['event'] == 'warning' for row in events))


class DevicePlacementTests(unittest.TestCase):
    def setUp(self):
        self.spec: dict[str, Any] = dict(device='cuda:0', card=0, vector_solver=dict(format=device_loop.FORMAT,
            device='cuda:1', card=1, visible_devices=['GPU-graph', 'GPU-vectors']))
        self.environment = {'CUDA_VISIBLE_DEVICES': 'GPU-graph,GPU-vectors'}
        self.inventory = {0: 'GPU-graph', 1: 'GPU-vectors'}

    def validate(self, declaration=None):
        return device_loop.validate_placement(self.spec if declaration is None else declaration,
                                              environment=self.environment, inventory=self.inventory)

    def test_physical_cards_and_logical_devices_are_both_bound(self):
        self.assertEqual(self.validate()['vector_card'], 1)
        self.environment['CUDA_VISIBLE_DEVICES'] = '0,1'
        with self.assertRaisesRegex(ValueError, 'UUID mapping'):
            self.validate()

    def test_acquisition_child_keeps_graph_uuid_and_physical_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = object.__new__(device_loop.Backend)
            backend.root = Path(folder)
            backend.run = backend.root / 'run'
            backend.declaration = self.spec
            backend.device, backend.card = 'cuda:0', 0
            step = backend.run / 'loop/2'
            step.mkdir(parents=True)
            plan = dict(env=dict(PASS='2'), commands=[['native', 'model'], ['read', 'events']])
            with patch.object(device_loop.vector_loop, 'capture_commands', return_value=plan), \
                    patch.object(device_loop.subprocess, 'run') as command:
                self.assertEqual(backend._acquire(2, Path('model')), step / 'reading')
            self.assertEqual(command.call_count, 2)
            for call in command.call_args_list:
                env = call.kwargs['env']
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-graph')
                self.assertTrue(env['RECORDER_UNDER'].endswith('/gpu0.lock'))
                self.assertEqual(env['PASS'], '2')
            self.assertEqual(json.loads((step / 'capture-plan.json').read_text())['physical_graph_uuid'],
                             'GPU-graph')

    def test_card_reenumeration_cannot_silently_acquire_another_lock(self):
        self.inventory = {0: 'GPU-vectors', 1: 'GPU-graph'}
        with self.assertRaisesRegex(ValueError, 'lock cards'):
            self.validate()

    def test_ambiguous_devices_duplicate_cards_and_reverse_lock_order_are_refused(self):
        for field, value in (('device', 'cuda'), ('device', 'cuda:0'), ('card', 0), ('card', -1)):
            with self.subTest(field=field, value=value):
                spec = copy.deepcopy(self.spec)
                spec['vector_solver'][field] = value
                with self.assertRaises(ValueError):
                    self.validate(spec)
        self.spec['card'], self.spec['vector_solver']['card'] = 1, 0
        with self.assertRaisesRegex(ValueError, 'increasing order'):
            self.validate()


class DeviceSourceTests(unittest.TestCase):
    def test_qualification_cannot_outlive_its_graph_sources_or_scope(self):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            sources = []
            for module in (device_loop.joint_inverse_device, joint_inverse, joint,
                           device_loop.pair_loop, device_loop.vector_loop, device_loop):
                file = root / (module.__name__.split('.')[-1] + '.py')
                file.write_text('# bound fixture source\n')
                stack.enter_context(patch.object(module, '__file__', str(file)))
                sources.append(dict(record=file.name, sha256=device_loop.digest(file)))
            declaration: dict[str, Any] = dict(implementation=sources, model_sha256='original',
                reference={'record': 'reference', 'sha256': 'reference-hash'},
                source_definition={'record': 'definition', 'sha256': 'definition-hash'},
                tensors={'record': 'tensors', 'sha256': 'tensors-hash'},
                architecture={'record': 'layout', 'sha256': 'layout-hash'},
                forward={'record': 'forward', 'sha256': 'forward-hash'}, device='cuda:0',
                functional_loop=dict(matrices=['left', 'right'], training_members=['one']),
                vector_solver=dict(source=sources[0], device='cuda:1',
                                   visible_devices=['GPU-graph', 'GPU-vectors']))
            qualified = dict(format='joint-inverse-two-device-qualification/1', complete=True,
                source=sources[0], implementation=sources, model_sha256='original',
                reference=declaration['reference'], source_definition=declaration['source_definition'],
                tensors=declaration['tensors'], architecture=declaration['architecture'],
                forward=declaration['forward'], graph_device='cuda:0', vector_device='cuda:1',
                matrices=['left', 'right'], training_members=['one'],
                visible_devices=['GPU-graph', 'GPU-vectors'], complete_graph_products=True,
                noninitial_candidate_error=True)
            file = root / 'qualification.json'
            def bind(value):
                file.write_text(json.dumps(value))
                declaration['vector_solver']['qualification'] = dict(record=file.name,
                                                                    sha256=device_loop.digest(file))
            bind(qualified)
            self.assertEqual(device_loop.validate_sources(declaration, root=root), qualified)
            for key, value in (('implementation', sources[:-1]), ('forward', {}),
                               ('noninitial_candidate_error', False),
                               ('training_members', ['another']), ('complete_graph_products', False)):
                with self.subTest(key=key):
                    bind(qualified | {key: value})
                    with self.assertRaisesRegex(ValueError, 'qualification'):
                        device_loop.validate_sources(declaration, root=root)
            bind(qualified)
            file.write_text(json.dumps(qualified | {'complete': False}))
            with self.assertRaisesRegex(ValueError, 'sha256'):
                device_loop.validate_sources(declaration, root=root)


if __name__ == '__main__':
    unittest.main()
