"""Tests for M3 (run with python -B -m unittest -v test_m3_forward)."""

from itertools import product
from pathlib import Path
import unittest

import numpy as np

from m2_initialization import get_params
from m3_forward import forward_scaled


class TestForwardMath(unittest.TestCase):
    def setUp(self):
        self.pi = np.array([0.6, 0.4])
        self.A = np.array([[0.7, 0.3], [0.4, 0.6]])
        self.B = np.array([[0.5, 0.5], [0.1, 0.9]])

    def test_manual_example(self):
        alpha, c, log_likelihood = forward_scaled([0, 1], self.A, self.B, self.pi)
        # Unscaled joint state probabilities from the two steps by hand.
        np.testing.assert_allclose(alpha[0], [0.30 / 0.34, 0.04 / 0.34])
        np.testing.assert_allclose(alpha[1], [0.113 / 0.2156, 0.1026 / 0.2156])
        np.testing.assert_allclose(c, [1 / 0.34, 0.34 / 0.2156])
        self.assertAlmostEqual(log_likelihood, np.log(0.2156))

    def test_likelihood_against_exhaustive_state_paths(self):
        obs = [0, 1, 1, 0]
        likelihood = 0.0
        for states in product(range(self.pi.size), repeat=len(obs)):
            weight = self.pi[states[0]] * self.B[states[0], obs[0]]
            for t in range(1, len(obs)):
                weight *= self.A[states[t - 1], states[t]] * self.B[states[t], obs[t]]
            likelihood += weight

        _, _, log_likelihood = forward_scaled(obs, self.A, self.B, self.pi)
        self.assertAlmostEqual(log_likelihood, np.log(likelihood))

    def test_against_unscaled_forward(self):
        for obs in ([1, 0], [0, 0, 1, 1, 0]):
            with self.subTest(obs=obs):
                joint = np.zeros((len(obs), self.pi.size))
                for j in range(self.pi.size):
                    joint[0, j] = self.pi[j] * self.B[j, obs[0]]
                for t in range(1, len(obs)):
                    for j in range(self.pi.size):
                        joint[t, j] = self.B[j, obs[t]] * sum(
                            joint[t - 1, i] * self.A[i, j] for i in range(self.pi.size)
                        )

                prefix_likelihood = joint.sum(axis=1)
                alpha, c, log_likelihood = forward_scaled(obs, self.A, self.B, self.pi)
                np.testing.assert_allclose(alpha, joint / prefix_likelihood[:, None])
                np.testing.assert_allclose(c, np.r_[1.0, prefix_likelihood[:-1]] / prefix_likelihood)
                self.assertAlmostEqual(log_likelihood, np.log(prefix_likelihood[-1]))

    def test_one_observation(self):
        alpha, c, log_likelihood = forward_scaled([1], self.A, self.B, self.pi)
        self.assertEqual(alpha.shape, (1, 2))
        self.assertEqual(c.shape, (1,))
        self.assertEqual(alpha.dtype, np.float64)
        self.assertEqual(c.dtype, np.float64)
        self.assertIsInstance(log_likelihood, np.float64)
        np.testing.assert_allclose(alpha, [[0.30 / 0.66, 0.36 / 0.66]])
        np.testing.assert_allclose(c, [1 / 0.66])
        self.assertAlmostEqual(log_likelihood, np.log(0.66))

    def test_long_sequence_stays_finite(self):
        obs = np.zeros(5000, dtype=int)
        B = np.full((2, 2), 0.5)
        self.assertEqual(0.5 ** len(obs), 0.0)  # An ordinary likelihood underflows.

        alpha, c, log_likelihood = forward_scaled(obs, self.A, B, self.pi)
        self.assertTrue(np.isfinite(alpha).all())
        self.assertTrue(np.isfinite(c).all() and (c > 0).all())
        self.assertTrue(np.isfinite(log_likelihood))
        np.testing.assert_allclose(alpha.sum(axis=1), 1.0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(c, 2.0)
        self.assertAlmostEqual(log_likelihood, len(obs) * np.log(0.5))

    def test_inputs_are_unchanged(self):
        inputs = (np.array([0, 1, 0]), self.A, self.B, self.pi)
        copies = [array.copy() for array in inputs]
        for array in inputs:
            array.setflags(write=False)
        forward_scaled(*inputs)
        for array, original in zip(inputs, copies):
            np.testing.assert_array_equal(array, original)


class TestForwardValidation(unittest.TestCase):
    def setUp(self):
        self.A = np.eye(2)
        self.B = np.eye(2)
        self.pi = np.array([1.0, 0.0])

    def test_invalid_model_dimensions(self):
        cases = (
            (self.A, self.B, []),
            (self.A, self.B, [[1.0, 0.0]]),
            (np.ones((2, 3)), self.B, self.pi),
            (self.A, [1.0, 0.0], self.pi),
            (self.A, np.ones((3, 2)), self.pi),
            (self.A, np.empty((2, 0)), self.pi),
        )
        for A, B, pi in cases:
            with self.subTest(shapes=(np.shape(A), np.shape(B), np.shape(pi))):
                with self.assertRaisesRegex(ValueError, "shape"):
                    forward_scaled([0], A, B, pi)

    def test_invalid_observations(self):
        for obs in (0, [[0]], [0.0], [True], [-1], [2]):
            with self.subTest(obs=obs), self.assertRaisesRegex(ValueError, "obs"):
                forward_scaled(obs, self.A, self.B, self.pi)

    def test_empty_sequence(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            forward_scaled(np.array([], dtype=int), self.A, self.B, self.pi)

    def test_invalid_probability_distributions(self):
        cases = (
            (self.A, self.B, [0.2, 0.2]),
            (self.A, self.B, [-0.1, 1.1]),
            (self.A, self.B, [1.1, 0.0]),
            (self.A, self.B, [1.0 + 1.0j, 0.0]),
            (self.A * 0.9, self.B, self.pi),
            (self.A, self.B * 0.9, self.pi),
            (self.A, [[1.0, np.nan], [0.0, 1.0]], self.pi),
            ([[np.inf, 0.0], [0.0, 1.0]], self.B, self.pi),
        )
        for i, (A, B, pi) in enumerate(cases):
            with self.subTest(case=i), self.assertRaisesRegex(ValueError, r"pi|P|E"):
                forward_scaled([0], A, B, pi)

    def test_impossible_observation_prefix(self):
        for obs, t in (([1], 0), ([0, 0, 1], 2)):
            with self.subTest(obs=obs), self.assertRaisesRegex(ValueError, f"t={t}"):
                forward_scaled(obs, self.A, self.B, self.pi)

    def test_reciprocal_overflow(self):
        with self.assertRaisesRegex(FloatingPointError, "float64 range at t=0"):
            forward_scaled([0], [[1.0]], [[1e-310, 1.0]], [1.0])

    def test_deterministic_model_with_other_dimensions(self):
        A = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        B = [[0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0]]
        alpha, c, log_likelihood = forward_scaled([3, 0, 2, 3], A, B, [1, 0, 0])
        np.testing.assert_array_equal(alpha, np.eye(3)[[0, 1, 2, 0]])
        np.testing.assert_array_equal(c, np.ones(4))
        self.assertEqual(log_likelihood, 0.0)


class TestM1M2Integration(unittest.TestCase):
    def test_light_observations_with_both_initializations(self):
        here = Path(__file__).resolve().parent
        strategies = (get_params("A", scheme="light"), get_params("B", seed=42))
        for dataset, length in (("train", 8143), ("test1", 2665), ("test2", 9752)):
            obs = np.load(here / f"obs_{dataset}.npy", allow_pickle=False)
            self.assertEqual(obs.shape, (length,))
            for strategy, (pi, A, B) in zip(("A", "B"), strategies):
                with self.subTest(dataset=dataset, strategy=strategy):
                    alpha, c, log_likelihood = forward_scaled(obs, A, B, pi)
                    self.assertEqual(alpha.shape, (length, 2))
                    self.assertEqual(c.shape, (length,))
                    np.testing.assert_allclose(alpha.sum(axis=1), 1.0, rtol=0, atol=1e-14)
                    self.assertTrue(np.isfinite(alpha).all())
                    self.assertTrue(np.isfinite(c).all() and (c > 0).all())
                    self.assertTrue(np.isfinite(log_likelihood) and log_likelihood < 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
