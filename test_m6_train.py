"""Unit tests for M6 (convergence loop). Run: python -m unittest test_m6_train -v"""
import unittest
import numpy as np

from m2_initialization import get_params, validate_params
from m3_forward import forward_scaled
from m6_train import train_baum_welch, check_monotonic, identify_states


def _synthetic(T=3000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.array([[0.97, 0.03], [0.05, 0.95]])
    E = np.array([[0.7, 0.25, 0.05], [0.05, 0.25, 0.7]])
    s, obs = 0, np.empty(T, dtype=int)
    for t in range(T):
        obs[t] = rng.choice(3, p=E[s])
        s = rng.choice(2, p=P[s])
    return obs


class TestM6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = _synthetic()

    def test_monotonic_both_strategies(self):
        for strat, kw in (("A", {"scheme": "co2"}), ("B", {"seed": 42})):
            pi, P, E = get_params(strat, **kw)
            r = train_baum_welch(self.obs, P, E, pi)
            self.assertTrue(r["monotonic"])
            self.assertTrue(check_monotonic(r["log_likelihoods"])[0])

    def test_improves_over_initial(self):
        pi, P, E = get_params("B", seed=42)
        r = train_baum_welch(self.obs, P, E, pi)
        self.assertGreater(r["final_ll"], r["log_likelihoods"][0])

    def test_valid_params_and_final_ll_matches(self):
        pi, P, E = get_params("A", scheme="co2")
        r = train_baum_welch(self.obs, P, E, pi)
        self.assertTrue(all(ok for _, ok in validate_params(r["pi"], r["P"], r["E"])))
        ll = forward_scaled(self.obs, r["P"], r["E"], r["pi"])[2]
        self.assertAlmostEqual(ll, r["final_ll"], places=9)
        self.assertEqual(r["n_iters"], len(r["log_likelihoods"]) - 1)

    def test_stopping_rules(self):
        pi, P, E = get_params("A", scheme="co2")
        r = train_baum_welch(self.obs, P, E, pi, max_iter=3)
        self.assertEqual(r["n_iters"], 3)
        self.assertFalse(r["converged"])
        r = train_baum_welch(self.obs, P, E, pi, tol=1e-4, max_iter=200)
        self.assertTrue(r["converged"])

    def test_inputs_not_mutated(self):
        pi, P, E = get_params("A", scheme="co2")
        P0, E0, pi0 = P.copy(), E.copy(), pi.copy()
        train_baum_welch(self.obs, P, E, pi, max_iter=5)
        self.assertTrue(np.array_equal(P, P0) and np.array_equal(E, E0) and np.array_equal(pi, pi0))

    def test_recovers_structure_on_synthetic_data(self):
        pi, P, E = get_params("A", scheme="co2")
        r = train_baum_welch(self.obs, P, E, pi, tol=1e-6, max_iter=300)
        occ, emp = identify_states(r["E"])
        self.assertGreater(r["E"][occ, 2], 0.6)
        self.assertGreater(r["P"][occ, occ], 0.9)
        self.assertGreater(r["P"][emp, emp], 0.9)

    def test_m7_interface(self):
        """M7 expects train_fn(obs, P, E, pi, tol=, max_iter=) -> dict with these keys."""
        pi, P, E = get_params("A", scheme="co2")
        r = train_baum_welch(self.obs, P, E, pi, tol=1e-4, max_iter=100)
        for k in ("P", "E", "pi", "log_likelihoods", "final_ll", "n_iters"):
            self.assertIn(k, r)


if __name__ == "__main__":
    unittest.main(verbosity=2)
