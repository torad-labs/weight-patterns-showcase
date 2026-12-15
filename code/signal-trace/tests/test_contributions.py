"""What a merge adds beside what it inherits (pipeline/weight_edit/contributions.py): the four terms are the rows the module says they are and
add up to the outgoing one, a reading along the builders' sum is the one made vector by vector and adds over the terms, and no difference of
coefficients gives a term a larger change than kappa allows.

Loads the production definitions by name and runs them on the CPU with small made-up answers; no model, no card, no file of a run.
"""
import ast
from pathlib import Path
from typing import Any
import unittest

import torch

WANTED = ('compared', 'zero_sum', 'rooted', 'kappa', 'term_rows')
TINY = float(torch.finfo(torch.float32).tiny)
DOUBLE = dict(dtype=torch.float64)


def production():
    path = Path(__file__).resolve().parents[1] / 'pipeline/weight_edit/contributions.py'
    definitions: list[ast.stmt] = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name in WANTED]
    assert len(definitions) == len(WANTED)
    scope: dict[str, Any] = dict(torch=torch, TINY=TINY, INF=float('inf'))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), scope)
    return scope


class Made:
    """Three wrong answers and four correct ones at two places, the last correct answer tested against the other three: made-up incoming states,
    contributions and two sets of coefficients (rows of a mixture: none negative, summing to one)."""

    def __init__(self, seed=0, places=2, wrong=3, right=4, width=7):
        make = torch.Generator().manual_seed(seed)
        self.places, self.W, self.R, self.j = places, wrong, right, right - 1
        self.others = [k for k in range(right) if k != self.j]
        self.low = torch.randn((places, wrong + right, width), generator=make, **DOUBLE)     # H-
        self.added = torch.randn((places, wrong + right, width), generator=make, **DOUBLE)   # A
        mixtures = lambda: torch.softmax(torch.randn((places, wrong + 1, len(self.others)), generator=make, **DOUBLE), -1)
        self.before, self.after = mixtures(), mixtures()   # alpha-, alpha+: the wrong answers and then j

    def tested(self, values, t):
        """The tested answer's own row of some values: a wrong answer, or j after them."""
        return values[:, t] if t < self.W else values[:, self.W + self.j]

    def reference(self, values):
        return values[:, [self.W + k for k in self.others]]

    def parts(self, alpha):
        out = torch.zeros((self.places, self.W + 1, self.W + self.R), **DOUBLE)
        out[:, :self.W, :self.W] = torch.eye(self.W, **DOUBLE)
        out[:, self.W, self.W + self.j] = 1
        out[:, :, [self.W + k for k in self.others]] = -alpha
        return out


class TheTermsAreTheModulesIdentity(unittest.TestCase):
    def setUp(self):
        self.made, self.term_rows = Made(), production()['term_rows']
        self.raw, self.feature = self.term_rows(self.made.parts(self.made.before), self.made.parts(self.made.after))

    def test_each_raw_term_is_its_definition(self):
        m = self.made
        stacked, high = torch.cat([m.low, m.added], 1), m.low + m.added
        vectors = {term: rows @ stacked for term, rows in self.raw.items()}
        for t in range(m.W + 1):
            mixed = lambda values, alpha: torch.einsum('pk,pkw->pw', alpha[:, t], m.reference(values))
            expected = dict(incoming=m.tested(m.low, t) - mixed(m.low, m.before), added=m.tested(m.added, t) - mixed(m.added, m.before),
                            comparison=-mixed(high, m.after - m.before), outgoing=m.tested(high, t) - mixed(high, m.after))
            for term, value in expected.items():
                self.assertTrue(torch.allclose(vectors[term][:, t], value, atol=1e-12), term)
            self.assertTrue(torch.allclose(vectors['outgoing'][:, t], vectors['incoming'][:, t] + vectors['added'][:, t] + vectors['comparison'][:, t], atol=1e-12))

    def test_each_feature_term_is_its_definition_and_they_add_up(self):
        m = self.made
        incoming, outgoing = m.low, m.added   # any two sets of features: here the made-up arrays stand for those before and after a step
        vectors = {term: rows @ torch.cat([incoming, outgoing], 1) for term, rows in self.feature.items()}
        for t in range(m.W + 1):
            mixed = lambda values, alpha: torch.einsum('pk,pkw->pw', alpha[:, t], m.reference(values))
            expected = dict(incoming=m.tested(incoming, t) - mixed(incoming, m.before), through=m.tested(outgoing - incoming, t) - mixed(outgoing - incoming, m.before),
                            comparison=-mixed(outgoing, m.after - m.before), outgoing=m.tested(outgoing, t) - mixed(outgoing, m.after))
            for term, value in expected.items():
                self.assertTrue(torch.allclose(vectors[term][:, t], value, atol=1e-12), term)
            self.assertTrue(torch.allclose(vectors['outgoing'][:, t], vectors['incoming'][:, t] + vectors['through'][:, t] + vectors['comparison'][:, t], atol=1e-12))

    def test_every_row_sums_to_nothing_in_each_half(self):
        half = self.made.W + self.made.R
        for rows in list(self.raw.values()) + list(self.feature.values()):
            self.assertLess(float(rows[:, :, :half].sum(2).abs().max()), 1e-12)
            self.assertLess(float(rows[:, :, half:].sum(2).abs().max()), 1e-12)


class AReadingIsTheOneMadeVectorByVector(unittest.TestCase):
    def setUp(self):
        self.compared = production()['compared']
        make = torch.Generator().manual_seed(1)
        self.places, self.W, width = 3, 5, 6
        self.builders = torch.randn((self.places, self.W, width), generator=make, **DOUBLE)   # the builders' vector of each wrong answer
        self.parts = [torch.randn((self.places, self.W + 1, width), generator=make, **DOUBLE) for _ in range(3)]   # three terms of each tested answer: the wrong answers and then the correct one
        self.left = torch.eye(self.W, **DOUBLE)
        self.left[0, 1] = self.left[1, 0] = 1   # the first two wrong answers are one case
        self.left[:, 4] = 1                     # the last wrong answer answers the correct answer's case

    def read(self, tested, unsure_t, unsure_b):
        products = lambda a, b: a @ b.transpose(1, 2)
        return self.compared(products(tested[:, :self.W], self.builders), products(tested[:, self.W:], self.builders)[:, 0], products(self.builders, self.builders),
                             (tested[:, :self.W] ** 2).sum(2), (tested[:, self.W] ** 2).sum(1), unsure_t[:, :self.W], unsure_t[:, self.W], unsure_b, self.left)

    def test_it_is_the_projection_on_the_sum_of_the_builders_kept(self):
        tested = sum(self.parts)
        unsure_t, unsure_b = torch.full((self.places, self.W + 1), 1e-3, **DOUBLE), torch.full((self.places, self.W), 2e-3, **DOUBLE)
        a, b, long_a, long_b, resolved = self.read(tested, unsure_t, unsure_b)
        for p in range(self.places):
            for i in range(self.W):
                kept = [x for x in range(self.W) if not self.left[i, x]]
                common = self.builders[p, kept].sum(0)
                along = lambda vector: float(vector @ common / common.norm())
                self.assertAlmostEqual(float(a[p, i]), along(tested[p, i]), places=12)
                self.assertAlmostEqual(float(b[p, i]), along(tested[p, self.W]), places=12)
                self.assertAlmostEqual(float(long_a[p, i]), float(tested[p, i].norm()), places=12)
                self.assertAlmostEqual(float(long_b[p, i]), float(tested[p, self.W].norm()), places=12)
                turn = 2 * 2e-3 * len(kept) / float(common.norm())
                within = 1e-3 + float(tested[p, i].norm()) * turn + 1e-3 + float(tested[p, self.W].norm()) * turn
                self.assertEqual(bool(resolved[p, i]), abs(along(tested[p, i]) - along(tested[p, self.W])) > within)

    def test_the_terms_readings_add_up_to_the_whole(self):
        nothing_t, nothing_b = torch.zeros((self.places, self.W + 1), **DOUBLE), torch.zeros((self.places, self.W), **DOUBLE)
        whole = self.read(sum(self.parts), nothing_t, nothing_b)
        each = [self.read(part, nothing_t, nothing_b) for part in self.parts]
        self.assertTrue(torch.allclose(whole[0], sum(one[0] for one in each), atol=1e-12))
        self.assertTrue(torch.allclose(whole[1], sum(one[1] for one in each), atol=1e-12))

    def test_nothing_is_resolved_where_a_vector_is_not_determined(self):
        unsure_t, unsure_b = torch.zeros((self.places, self.W + 1), **DOUBLE), torch.zeros((self.places, self.W), **DOUBLE)
        self.assertTrue(bool(self.read(sum(self.parts), unsure_t, unsure_b)[4].all()))
        unsure_t[1, 2] = float('inf')   # one tested wrong answer at one place
        unsure_b[2] = float('inf')      # every builder at another
        resolved = self.read(sum(self.parts), unsure_t, unsure_b)[4]
        self.assertFalse(bool(resolved[1, 2]))
        self.assertFalse(bool(resolved[2].any()))
        self.assertTrue(bool(resolved[0].all()) and bool(resolved[1, [0, 1, 3, 4]].all()))


class NoDifferenceOfCoefficientsMovesATermByMoreThanKappa(unittest.TestCase):
    def setUp(self):
        scope = production()
        self.zero_sum, self.rooted, self.kappa = scope['zero_sum'], scope['rooted'], scope['kappa']
        make = torch.Generator().manual_seed(2)
        self.K = 6
        self.features = torch.randn((4, self.K, 9), generator=make, **DOUBLE)   # Z: four problems, six members
        self.vectors = torch.randn((4, self.K, 5), generator=make, **DOUBLE)    # M
        self.differences = torch.randn((2000, self.K), generator=make, **DOUBLE)
        self.differences -= self.differences.mean(1, keepdim=True)
        self.basis = self.zero_sum(self.K, **DOUBLE)

    def reach(self, features, vectors):
        gram = lambda members: members @ members.transpose(1, 2)
        return self.kappa(gram(vectors), *self.rooted(gram(features), self.basis), self.basis)

    def test_the_basis_is_the_differences_of_coefficients(self):
        self.assertEqual(tuple(self.basis.shape), (self.K, self.K - 1))
        self.assertLess(float(self.basis.sum(0).abs().max()), 1e-12)
        self.assertTrue(torch.allclose(self.basis.T @ self.basis, torch.eye(self.K - 1, **DOUBLE), atol=1e-12))

    def test_it_bounds_every_difference_and_one_reaches_it(self):
        reach = self.reach(self.features, self.vectors)
        ratio = torch.einsum('dk,pkw->pdw', self.differences, self.vectors).norm(dim=2) / torch.einsum('dk,pkw->pdw', self.differences, self.features).norm(dim=2)
        self.assertTrue(bool((ratio <= reach[:, None] * (1 + 1e-9)).all()))
        for p in range(4):   # the largest ratio itself, from the two matrices on the basis
            under = self.basis.T @ self.features[p] @ self.features[p].T @ self.basis
            over = self.basis.T @ self.vectors[p] @ self.vectors[p].T @ self.basis
            most = torch.linalg.eigvals(torch.linalg.solve(under, over)).real.max().sqrt()
            self.assertAlmostEqual(float(reach[p]), float(most), places=9)

    def test_members_with_the_same_features_leave_it_undetermined(self):
        features = self.features.clone()
        features[1, 3] = features[1, 0]   # two members of the second problem stand at one point
        reach = self.reach(features, self.vectors)
        self.assertEqual(float(reach[1]), float('inf'))
        self.assertTrue(bool(torch.isfinite(reach[[0, 2, 3]]).all()))

    def test_the_features_themselves_are_reached_once(self):
        self.assertTrue(torch.allclose(self.reach(self.features, self.features), torch.ones(4, **DOUBLE), atol=1e-9))


if __name__ == '__main__':
    unittest.main()
