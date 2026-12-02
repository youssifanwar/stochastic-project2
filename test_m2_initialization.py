"""Tests for M2 (run:  python test_m2_initialization.py   or   python -m unittest -v).
Reads ONLY obs_*.npy from M1 (never labels_*.npy)."""
import os, re, subprocess, sys, tempfile, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m2_initialization as m2


class TestStructure(unittest.TestCase):
    def test_dimensions_and_constraints(self):
        for strat, scheme in [("A", "light"), ("A", "co2"), ("B", None)]:
            pi, P, E = m2.get_params(strat, scheme=scheme)
            self.assertEqual((pi.shape, P.shape, E.shape), ((2,), (2, 2), (2, 3)))
            self.assertTrue(all(ok for _, ok in m2.validate_params(pi, P, E)))
            m2.assert_valid_params(pi, P, E)

    def test_row_column_meaning(self):
        # P rows = current state, E rows = hidden state: row sums 1, column sums need not be 1
        _, P, E = m2.get_params("A", scheme="light")
        np.testing.assert_allclose(P.sum(axis=1), 1); np.testing.assert_allclose(E.sum(axis=1), 1)
        self.assertNotAlmostEqual(P.sum(axis=0)[0], 1.0)   # columns are not distributions

    def test_domain_semantics(self):
        for scheme in ("light", "co2"):
            pi, P, E = m2.get_params("A", scheme=scheme)
            self.assertGreater(P[0, 0], 0.5); self.assertGreater(P[1, 1], 0.5)   # persistence
            self.assertTrue((P > 0).all() and (E > 0).all() and (pi > 0).all())  # EM can move
            self.assertGreater(E[1, 2], E[0, 2])   # occupied favours symbol 2 (Bright / High)
            self.assertGreater(E[0, 0], E[1, 0])   # unoccupied favours symbol 0 (Dark / Low)
        np.testing.assert_allclose(pi @ P, pi)      # pi is stationary for P

    def test_invalid_detected(self):
        pi, P, E = m2.get_params("A", scheme="light")
        for bad in [(pi, P * 1.1, E), (pi, P, E[:, :2]), (-pi, P, E), (pi * 2, P, E)]:
            self.assertFalse(all(ok for _, ok in m2.validate_params(*bad)))
        with self.assertRaises(ValueError): m2.assert_valid_params(pi, P * 1.1, E)

    def test_get_params_api(self):
        with self.assertRaises(ValueError): m2.get_params("A")            # scheme required
        with self.assertRaises(ValueError): m2.get_params("C", scheme="light")
        with self.assertRaises(ValueError): m2.get_params("A", scheme="temperature")
        a1 = m2.get_params("a", scheme="light")                            # case-insensitive
        a1[0][:] = 9                                                       # mutate the copy
        np.testing.assert_allclose(m2.pi_A.sum(), 1)

    def test_module_names_match_get_params(self):
        for got, want in [(m2.get_params("A", scheme="light"), (m2.pi_A, m2.P_A, m2.E_A)),
                          (m2.get_params("A", scheme="light"), (m2.pi_A_light, m2.P_A_light, m2.E_A_light)),
                          (m2.get_params("A", scheme="co2"), (m2.pi_A_co2, m2.P_A_co2, m2.E_A_co2)),
                          (m2.get_params("B"), (m2.pi_B, m2.P_B, m2.E_B))]:
            for g, w in zip(got, want): np.testing.assert_array_equal(g, w)


class TestRandom(unittest.TestCase):
    def test_reproducible_and_seed_sensitive(self):
        a, b = m2.random_params(42), m2.random_params(42)
        for x, y in zip(a, b): np.testing.assert_array_equal(x, y)
        np.random.seed(0); np.random.random(5)                  # global RNG state is irrelevant
        for x, y in zip(a, m2.random_params(42)): np.testing.assert_array_equal(x, y)
        self.assertFalse(np.array_equal(a[1], m2.random_params(43)[1]))

    def test_pinned_seed42_values(self):
        # regression guard against NumPy stream changes (values observed on NumPy 2.5.4)
        pi, P, E = m2.random_params(42)
        np.testing.assert_allclose(pi, [0.5072, 0.4928], atol=5e-5)
        np.testing.assert_allclose(P, [[0.8950, 0.1050], [0.0562, 0.9438]], atol=5e-5)
        np.testing.assert_allclose(E, [[0.3056, 0.6772, 0.0172], [0.4744, 0.0319, 0.4937]], atol=5e-5)

    def test_many_seeds_valid(self):
        for s in range(200):
            self.assertTrue(all(ok for _, ok in m2.validate_params(*m2.random_params(s))))

    def test_saved_npz_matches(self):
        z = np.load(os.path.join(HERE, "m2_params.npz"))
        for k, v in [("pi_A", m2.pi_A), ("P_A", m2.P_A), ("E_A", m2.E_A), ("pi_A_co2", m2.pi_A_co2),
                     ("P_A_co2", m2.P_A_co2), ("E_A_co2", m2.E_A_co2),
                     ("pi_B", m2.pi_B), ("P_B", m2.P_B), ("E_B", m2.E_B)]:
            np.testing.assert_array_equal(z[k], v)


class TestM1Integration(unittest.TestCase):
    def test_obs_files(self):
        for n in ("train", "test1", "test2"):
            p = os.path.join(HERE, f"obs_{n}.npy")
            if not os.path.exists(p): self.skipTest("M1 obs files not present")
            obs = m2.validate_observations(np.load(p), name=n)
            pi, P, E = m2.get_params("A", scheme="light")
            self.assertEqual(E[:, obs].shape, (2, len(obs)))        # indexable by M1 symbols

    def test_validate_observations_rejects_bad(self):
        for bad in (np.array([0, 1, 3]), np.array([0.0, 1.0]), np.array([[0, 1]]), np.array([], dtype=int), np.array([-1, 0])):
            with self.assertRaises(ValueError): m2.validate_observations(bad)

    def test_m2_never_reads_labels(self):
        with open(os.path.join(HERE, "m2_initialization.py")) as fh:
            src = fh.read()
        code = re.sub(r'""".*?"""', "", src, flags=re.S)
        code = "\n".join(l.split("#")[0] for l in code.splitlines())
        for token in ("labels_", "Occupancy", "np.load", "read_csv", "open("):
            self.assertNotIn(token, code)


class TestIndependentImport(unittest.TestCase):
    def test_import_from_other_directory(self):
        with tempfile.TemporaryDirectory() as d:
            code = ("from m2_initialization import get_params, pi_B, P_B, E_B, pi_A, P_A, E_A;"
                    "import numpy as np;"
                    "p=get_params('B');"
                    "assert all(np.array_equal(x,y) for x,y in zip(p,(pi_B,P_B,E_B)));"
                    "print('ok', p[0].shape, p[1].shape, p[2].shape)")
            r = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": HERE})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("ok (2,) (2, 2) (2, 3)", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
