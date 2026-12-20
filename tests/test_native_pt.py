"""Numerical and scheduling regression checks for the native engine."""

from importlib.util import find_spec
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pyTEMPEH.equilibrium_counting import stepping_stones
from pyTEMPEH.periodic_chain import field, jacobian
from pyTEMPEH.bistable_reference import EQUILIBRIA, determinant, residual


@unittest.skipUnless(find_spec("pyTEMPEH._native"), "Build native extension")
class NativeTests(unittest.TestCase):
    def setUp(self):
        from pyTEMPEH import models, sampler

        self.models = models
        self.sampler = sampler
        self.rng = np.random.default_rng(918)

    def test_euclidean_force_and_log_determinant(self):
        epsilon = 0.15
        model = self.models.bistable()
        points = np.vstack((EQUILIBRIA, self.rng.normal(size=(12, 2))))
        for x in points:
            value, gradient, log_det, volume = model.evaluate(x, epsilon)
            f, J = model.residual_jacobian(x)
            assert_allclose(f, residual(x), atol=1e-14)
            assert_allclose(value, 0.5*f @ f/epsilon**2, atol=1e-14)
            assert_allclose(gradient, J.T @ f/epsilon**2, atol=1e-13)
            assert_allclose(log_det, np.log(abs(determinant(x))), atol=1e-14)
            self.assertEqual(volume, 0)

        for d in (3, 10, 20):
            model = self.models.bistable(d)
            points = self.rng.uniform(-1.25, 1.25, (150, d))
            points[0, 0] = np.sqrt(0.9/3)
            for x in points:
                value, gradient, log_det, _ = model.evaluate(x, epsilon)
                f, J = field(x), jacobian(x)
                assert_allclose(value, 0.5*f @ f/epsilon**2, atol=3e-13)
                assert_allclose(gradient, J @ f/epsilon**2, atol=3e-13)
                assert_allclose(log_det, np.linalg.slogdet(J)[1], atol=1e-10)

    def test_network_coordinates_and_tree_determinant(self):
        for extra in (0, 2):
            omega, edges, weights = self.models.network_instance(
                7, "tree", 1.3, self.rng, extra_edges=extra)
            B = self.models.incidence(7, edges)
            for full in (False, True):
                model = self.models.kuramoto(omega, edges, weights,
                                             orthonormal=full)
                x = self.rng.normal(size=6)
                f, J = model.residual_jacobian(x)
                value, gradient, log_det, _ = model.evaluate(x, 0.3)
                assert_allclose(value, f @ f/(2*0.3**2), atol=1e-12)
                assert_allclose(gradient, J.T @ f/0.3**2, atol=1e-12)
                assert_allclose(log_det, np.linalg.slogdet(J)[1], atol=1e-12)
                shifted = x + 2*np.pi*self.rng.integers(-3, 4, size=6)
                assert_allclose(model.evaluate(shifted, 0.3)[0:1], [value],
                                atol=1e-12)

            cycles = self.models.cycles(7, edges)
            assert_allclose(B @ cycles.T, 0, atol=1e-14)
            self.assertEqual(cycles.shape, (extra, len(edges)))

    def test_network_extensions_hold_frequencies_fixed(self):
        instances = [self.models.network_instance(
            21, "tree", 1.0, np.random.default_rng(10), extra_edges=k)
            for k in (0, 1, 2)]
        omega, edges, _ = instances[0]
        for current, larger, _ in instances[1:]:
            assert_array_equal(current, omega)
            assert_array_equal(larger[:len(edges)], edges)

    def test_simplex_gradient_and_volume(self):
        exponents, coefficients = self.models.kostlan_polynomials(3, 3,
                                                                   self.rng)
        model = self.models.ecology(exponents, coefficients)
        y = self.rng.normal(size=3)
        z0 = 1/(1+np.exp(y).sum())
        z = z0*np.exp(y)
        dz_dy = np.diag(z) - np.outer(z, z)
        f, J = model.residual_jacobian(z)
        value, derivative, correction, volume = model.evaluate(y, 0.08)
        assert_allclose(value, f @ f/(2*0.08**2), atol=1e-12)
        assert_allclose(derivative, dz_dy @ J.T @ f/0.08**2, atol=1e-12)
        assert_allclose(correction, np.linalg.slogdet(J)[1], atol=1e-12)
        assert_allclose(volume, np.linalg.slogdet(dz_dy)[1], atol=1e-12)

        direction = self.rng.normal(size=3)
        ds = 1e-6
        plus = model.evaluate(y+ds*direction, 0.08)[0]
        minus = model.evaluate(y-ds*direction, 0.08)[0]
        assert_allclose((plus-minus)/(2*ds), derivative @ direction, rtol=1e-7)

    def test_abundance_exponents_are_homogenized(self):
        model = self.models.ecology(np.array([[0], [1], [2]]),
                                    np.array([[0.5], [-1.5], [1.0]]))
        for abundance in (0.5, 1.0):
            z = np.array([abundance/(1+abundance)])
            residual, _ = model.residual_jacobian(z)
            assert_allclose(residual, 0, atol=1e-15)

    def test_ecology_growth_and_spherical_residuals(self):
        powers, coefficients = self.models.kostlan_polynomials(3, 4, self.rng)
        y = self.rng.uniform(-2, 1, size=3)
        x = np.exp(y)
        z0 = 1/(1+x.sum())
        z = z0*x
        raw = np.prod(np.r_[1., x]**powers, axis=1) @ coefficients
        for kind, expected in (
                ("growth", raw),
                ("spherical", raw/(1+x @ x)**2)):
            model = self.models.ecology(powers, coefficients, residual=kind)
            f, jac = model.residual_jacobian(z)
            assert_allclose(f, expected, atol=2e-12)
            eps = .5
            value, grad, logdet, volume = model.evaluate(y, eps)
            chart_jac = np.diag(z)-np.outer(z, z)
            assert_allclose(value, f @ f/(2*eps**2), rtol=1e-11)
            assert_allclose(grad, chart_jac @ jac.T @ f/eps**2, rtol=1e-10)
            assert_allclose(logdet, np.linalg.slogdet(jac)[1], atol=1e-11)
            assert_allclose(volume, np.linalg.slogdet(chart_jac)[1],
                            atol=1e-11)
            h = 1e-6
            direction = self.rng.normal(size=3)
            difference = (model.evaluate(y+h*direction, eps)[0]
                          - model.evaluate(y-h*direction, eps)[0])/(2*h)
            assert_allclose(difference, grad @ direction, rtol=2e-7)

    def test_worker_reproducibility_and_odd_even_cadence(self):
        model = self.models.bistable()
        beta = np.geomspace(1, 0.04, 5)
        starts = self.sampler.random_starts(model, (3, 5), self.rng)
        config = self.sampler.SamplerConfig()
        config.windows, config.settle, config.draws = 0, 0, 39
        config.workers = 1
        serial = self.sampler.sample(model, starts, beta, config)
        config.workers = 3
        parallel = self.sampler.sample(model, starts, beta, config)
        for a, b in zip(serial, parallel):
            self.assertEqual(a["counts"], b["counts"])
            self.assertEqual(a["counts"]["swaps_proposed"], [2, 1, 2, 1])
            assert_array_equal(a["positions"], b["positions"])
            assert_array_equal(a["energies"], b["energies"])

        config.draws = 9
        first = self.sampler.sample(model, starts, beta, config)[0]
        self.assertEqual(first["counts"]["swaps_proposed"], [0]*4)

    def test_separable_growth_index_penalty(self):
        powers, coef = self.models.separable_polynomials(3, 3)
        base = self.models.ecology(powers, coef, residual="growth")
        tilt = self.models.ecology(powers, coef, residual="growth",
                                   index_penalty=2.5)
        x = np.array([.25, .75, .75])
        actual = tilt.target_energy(np.log(x), .04)
        expected = base.target_energy(np.log(x), .04)+5.0
        assert_allclose(actual, expected, atol=1e-10)
        with self.assertRaises(ValueError):
            self.models.ecology(powers, coef, index_penalty=1)
        coef[0, 1] = 1
        coef[1, 1] = 1
        with self.assertRaises(ValueError):
            self.models.ecology(powers, coef, residual="growth",
                                index_penalty=1)

    def test_compact_chain_returns_valid_positions_and_cached_energies(self):
        powers, coefficients = self.models.separable_polynomials(2, 2)
        model = self.models.ecology(powers, coefficients)
        starts = self.sampler.random_starts(model, (2, 6), self.rng)
        beta = np.r_[np.geomspace(1, 0.02, 5), 0]
        config = self.sampler.SamplerConfig()
        config.windows, config.window = 3, 60
        config.calibration, config.settle, config.draws = 120, 40, 90
        config.epsilon, config.workers = 0.01, 2
        rows = self.sampler.sample(model, starts, beta, config)
        for row in rows:
            x = row["positions"]
            self.assertTrue(np.all(x > 0))
            self.assertTrue(np.all(x.sum(axis=1) < 1))
            self.assertEqual(row["counts"]["proposed"][-1], 0)
            self.assertEqual(row["beta"][-1], 0)
            _, overlap = stepping_stones(row["beta"][::-1],
                                         row["energies"][:, ::-1])
            self.assertTrue(np.all((0 < overlap) & (overlap <= 1)))
            for z, energy in zip(x[::7], row["energies"][::7, 0]):
                y = np.log(z/(1-z.sum()))
                evaluated = model.evaluate(y, config.epsilon)
                residual_energy, _, log_det, _ = evaluated
                assert_allclose(energy, residual_energy-log_det, atol=1e-9)

    def test_uniform_hot_singular_draw_has_zero_stone_weight(self):
        beta = [0.0, 0.4, 1.0]
        energy = np.array([[np.inf, 1.0, 1.0], [0.0, 1.0, 1.0]])
        ratios, kish = stepping_stones(beta, energy)
        assert_allclose(ratios, [-np.log(2), -0.6])
        assert_allclose(kish, [0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
