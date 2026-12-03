"""
Tests for P2-M4: backward_scaled (m4_backward.py).

Run:  python test_m4_backward.py   (or: pytest test_m4_backward.py)

Checks:
  1. Scaled beta matches the UNSCALED brute-force backward pass on a short
     sequence, after undoing the scaling: beta_u[t] = beta_hat[t] / D[t],
     where D[t] = prod_{s=t..T-1} c[s].
  2. Identity:  sum_i alpha_hat[t, i] * beta_hat[t, i] == c[t]  for all t.
  3. Identity:  gamma[t] = alpha_hat[t] * beta_hat[t] / c[t]  sums to 1.
  4. Stability: on a long random sequence the scaled beta stays finite and
     O(1) while the unscaled one underflows to exactly 0.
"""

import numpy as np

from m4_backward import backward_scaled

rng = np.random.default_rng(42)


def forward_scaled(obs, P, E, pi):
    """Test helper replicating M3's forward_scaled (guide P2-M3).

    M3 owns the real deliverable; this copy exists only so the M4 tests and
    the demo can produce the scaling vector c.
    """
    obs = np.asarray(obs, dtype=int)
    T = len(obs)
    N = P.shape[0]
    alpha = np.zeros((T, N))
    c = np.zeros(T)

    alpha[0] = pi * E[:, obs[0]]
    c[0] = 1.0 / alpha[0].sum()
    alpha[0] *= c[0]

    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ P) * E[:, obs[t]]
        c[t] = 1.0 / alpha[t].sum()
        alpha[t] *= c[t]

    log_lik = -np.sum(np.log(c))
    return alpha, c, log_lik


def brute_force_backward(obs, P, E):
    """Unscaled textbook backward pass (no scaling)."""
    T = len(obs)
    N = P.shape[0]
    beta = np.zeros((T, N))
    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (E[:, obs[t + 1]] * beta[t + 1])
    return beta


def random_hmm(N, M):
    P = rng.random((N, N)); P /= P.sum(axis=1, keepdims=True)
    E = rng.random((N, M)); E /= E.sum(axis=1, keepdims=True)
    pi = rng.random(N); pi /= pi.sum()
    return P, E, pi


def test_against_unscaled_brute_force():
    """Scaled beta equals the brute-force beta once scaling is undone."""
    N, M, T = 3, 4, 8
    P, E, pi = random_hmm(N, M)
    obs = rng.integers(0, M, size=T)

    _, c, _ = forward_scaled(obs, P, E, pi)
    beta_s = backward_scaled(obs, P, E, c)
    beta_u = brute_force_backward(obs, P, E)

    D = np.cumprod(c[::-1])[::-1]          # D[t] = prod_{s=t..T-1} c[s]
    assert np.allclose(beta_s, beta_u * D[:, None], rtol=1e-10, atol=1e-12)
    print("PASS  scaled beta == unscaled beta * prod(c)  (short sequence)")


def test_dot_identity():
    """sum_i alpha_hat[t, i] * beta_hat[t, i] == c[t] for every t."""
    N, M, T = 2, 3, 50
    P, E, pi = random_hmm(N, M)
    obs = rng.integers(0, M, size=T)

    alpha, c, log_lik = forward_scaled(obs, P, E, pi)
    beta = backward_scaled(obs, P, E, c)

    dots = np.sum(alpha * beta, axis=1)
    assert np.allclose(dots, c, rtol=1e-10, atol=1e-12)
    print("PASS  alpha_hat[t] . beta_hat[t] == c[t]  for all t")


def test_gamma_rows_sum_to_one():
    """gamma[t] = alpha_hat[t] * beta_hat[t] / c[t] is a distribution."""
    N, M, T = 2, 3, 50
    P, E, pi = random_hmm(N, M)
    obs = rng.integers(0, M, size=T)

    alpha, c, _ = forward_scaled(obs, P, E, pi)
    beta = backward_scaled(obs, P, E, c)

    gamma = alpha * beta / c[:, None]
    assert np.allclose(gamma.sum(axis=1), 1.0, rtol=1e-10, atol=1e-12)
    print("PASS  gamma[t] rows sum to 1  for all t")


def test_gamma_matches_unscaled_posteriors():
    """Scaled gamma equals the brute-force posterior P(state t | obs)."""
    N, M, T = 3, 3, 6
    P, E, pi = random_hmm(N, M)
    obs = rng.integers(0, M, size=T)

    alpha, c, _ = forward_scaled(obs, P, E, pi)
    beta = backward_scaled(obs, P, E, c)
    gamma_s = alpha * beta / c[:, None]

    # brute-force forward
    alpha_u = np.zeros((T, N))
    alpha_u[0] = pi * E[:, obs[0]]
    for t in range(1, T):
        alpha_u[t] = (alpha_u[t - 1] @ P) * E[:, obs[t]]
    beta_u = brute_force_backward(obs, P, E)
    gamma_u = alpha_u * beta_u
    gamma_u /= gamma_u.sum(axis=1, keepdims=True)

    assert np.allclose(gamma_s, gamma_u, rtol=1e-8, atol=1e-10)
    print("PASS  scaled gamma == brute-force posterior  (exact match)")


def test_no_underflow_on_long_sequence():
    """Scaled beta stays O(1) where the unscaled pass underflows to 0."""
    N, M, T = 2, 3, 5000
    P = np.array([[0.95, 0.05], [0.10, 0.90]])
    E = np.array([[0.60, 0.30, 0.10], [0.15, 0.35, 0.50]])
    pi = np.array([0.7, 0.3])
    obs = rng.integers(0, M, size=T)

    _, c, _ = forward_scaled(obs, P, E, pi)
    beta_s = backward_scaled(obs, P, E, c)
    beta_u = brute_force_backward(obs, P, E)

    # scaled beta stays finite and does not collapse to 0 (it is bounded by
    # prod c, which can exceed 1, so no upper bound at 1)
    assert np.all(np.isfinite(beta_s))
    assert beta_s.min() > 1e-100, "scaled beta should not underflow"
    # far from the end the unscaled beta has fully underflowed to 0
    assert np.all(beta_u[: T // 2] == 0.0), "expected unscaled beta to underflow"
    print(f"PASS  T={T}: scaled beta in [{beta_s.min():.2e}, {beta_s.max():.2e}], "
          f"unscaled underflowed to 0")


if __name__ == "__main__":
    test_against_unscaled_brute_force()
    test_dot_identity()
    test_gamma_rows_sum_to_one()
    test_gamma_matches_unscaled_posteriors()
    test_no_underflow_on_long_sequence()
    print("\nAll tests passed.")
