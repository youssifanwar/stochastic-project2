"""Unit tests for P2-M7: multi-initialization comparison and random restarts."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from m7_multi_init_comparison import (
    align_states_by_bright_emission,
    compare_initializations,
    plot_restart_distribution,
    run_random_restarts,
)


class TestM7MultiInit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.obs = rng.integers(0, 3, size=120)

    def test_align_states_swaps_when_state0_brighter(self):
        P = np.array([[0.9, 0.1], [0.2, 0.8]])
        E = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]])
        pi = np.array([0.3, 0.7])
        P_a, E_a, pi_a, swapped = align_states_by_bright_emission(P, E, pi)
        self.assertTrue(swapped)
        self.assertGreater(E_a[1, 2], E_a[0, 2])
        self.assertTrue(np.allclose(P_a, np.array([[0.8, 0.2], [0.1, 0.9]])))
        self.assertTrue(np.allclose(pi_a, np.array([0.7, 0.3])))

    def test_align_states_no_swap_when_state1_brighter(self):
        P = np.array([[0.8, 0.2], [0.1, 0.9]])
        E = np.array([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]])
        pi = np.array([0.6, 0.4])
        _, _, _, swapped = align_states_by_bright_emission(P, E, pi)
        self.assertFalse(swapped)

    def test_compare_initializations_returns_valid_summary(self):
        comp = compare_initializations(self.obs, seed_b=42, tol=1e-3, max_iter=15)
        self.assertIn("A", comp)
        self.assertIn("B", comp)
        self.assertGreaterEqual(comp["ll_diff"], 0.0)
        self.assertTrue(np.allclose(comp["A"]["P_aligned"].sum(axis=1), 1.0))
        self.assertTrue(np.allclose(comp["B"]["E_aligned"].sum(axis=1), 1.0))

    def test_run_random_restarts_and_plot(self):
        restarts = run_random_restarts(self.obs, seeds=range(3), tol=1e-3, max_iter=10)
        self.assertEqual(restarts["n_total"], 3)
        self.assertGreaterEqual(restarts["n_best"], 1)
        self.assertLessEqual(restarts["n_best"], 3)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "restarts.png"
            saved = plot_restart_distribution(restarts, restarts["best_ll"], out_path=str(out))
            self.assertTrue(Path(saved).exists())


if __name__ == "__main__":
    unittest.main()
