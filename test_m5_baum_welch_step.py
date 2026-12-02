"""Unit tests for m5_baum_welch_step.py (standard-library unittest)."""

import unittest
import numpy as np

from m2_initialization import get_params, validate_params
from m5_baum_welch_step import (
    _fallback_backward_scaled,
    _fallback_forward_scaled,
    baum_welch_step,
    compute_gamma,
    compute_xi,
)


class TestBaumWelchStep(unittest.TestCase):
    def setUp(self):
        self.obs_train = np.load("obs_train.npy")
        self.pi_a, self.P_a, self.E_a = get_params("A", scheme="light")
        self.pi_b, self.P_b, self.E_b = get_params("B", seed=42)

    def test_gamma_and_xi_consistency(self):
        obs = self.obs_train[:200]
        alpha, c, _ = _fallback_forward_scaled(obs, self.P_a, self.E_a, self.pi_a)
        beta = _fallback_backward_scaled(obs, self.P_a, self.E_a, c)

        gamma = compute_gamma(alpha, beta)
        xi = compute_xi(obs, self.P_a, self.E_a, alpha, beta)

        self.assertEqual(gamma.shape, (len(obs), 2))
        self.assertEqual(xi.shape, (len(obs) - 1, 2, 2))
        np.testing.assert_allclose(gamma.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(xi.sum(axis=(1, 2)), 1.0, atol=1e-12)
        # Marginalizing xi over next state j must equal gamma[:-1]
        np.testing.assert_allclose(xi.sum(axis=2), gamma[:-1], atol=1e-10)

    def test_scaling_invariance_of_posteriors(self):
        # Even if M4 scales beta differently (e.g., without c[t] at step T-1),
        # normalized gamma and xi must remain identical.
        obs = self.obs_train[:50]
        alpha, c, _ = _fallback_forward_scaled(obs, self.P_a, self.E_a, self.pi_a)
        beta = _fallback_backward_scaled(obs, self.P_a, self.E_a, c)
        beta_rescaled = beta * 7.5

        np.testing.assert_allclose(
            compute_gamma(alpha, beta), compute_gamma(alpha, beta_rescaled), atol=1e-12
        )
        np.testing.assert_allclose(
            compute_xi(obs, self.P_a, self.E_a, alpha, beta),
            compute_xi(obs, self.P_a, self.E_a, alpha, beta_rescaled),
            atol=1e-12,
        )

    def test_monotonic_log_likelihood_strategy_a(self):
        P, E, pi = self.P_a.copy(), self.E_a.copy(), self.pi_a.copy()
        prev_ll = -np.inf
        for _ in range(5):
            P, E, pi, ll = baum_welch_step(self.obs_train, P, E, pi)
            validate_params(pi, P, E)
            self.assertGreaterEqual(ll, prev_ll - 1e-10)
            prev_ll = ll

    def test_monotonic_log_likelihood_strategy_b(self):
        P, E, pi = self.P_b.copy(), self.E_b.copy(), self.pi_b.copy()
        prev_ll = -np.inf
        for _ in range(5):
            P, E, pi, ll = baum_welch_step(self.obs_train, P, E, pi)
            validate_params(pi, P, E)
            self.assertGreaterEqual(ll, prev_ll - 1e-10)
            prev_ll = ll

    def test_inputs_not_mutated(self):
        P_orig = self.P_a.copy()
        E_orig = self.E_a.copy()
        pi_orig = self.pi_a.copy()
        baum_welch_step(self.obs_train[:100], P_orig, E_orig, pi_orig)
        np.testing.assert_array_equal(P_orig, self.P_a)
        np.testing.assert_array_equal(E_orig, self.E_a)
        np.testing.assert_array_equal(pi_orig, self.pi_a)


if __name__ == "__main__":
    unittest.main()