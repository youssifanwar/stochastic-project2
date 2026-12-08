"""
Project 2 - M5: Gamma, Xi Computation & Baum-Welch Re-estimation Step (R4)
Computes state posteriors (gamma), transition posteriors (xi), and one full
EM re-estimation update (P_new, E_new, pi_new, log_lik) from scratch in NumPy.
"""

from typing import Callable
import numpy as np

from m2_initialization import (
    N_SYMBOLS,
    get_params,
    validate_observations,
    validate_params,
)
from m3_forward import forward_scaled
from m4_backward import backward_scaled


def _fallback_forward_scaled(
    obs: np.ndarray, P: np.ndarray, E: np.ndarray, pi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Spec-compliant scaled Forward algorithm (M3 fallback until M3 is merged).
    Returns (alpha, c, log_lik).
    """
    T = len(obs)
    N = P.shape[0]
    alpha = np.zeros((T, N), dtype=np.float64)
    c = np.zeros(T, dtype=np.float64)

    alpha[0] = pi * E[:, obs[0]]
    c[0] = 1.0 / alpha[0].sum()
    alpha[0] *= c[0]

    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ P) * E[:, obs[t]]
        c[t] = 1.0 / alpha[t].sum()
        alpha[t] *= c[t]

    log_lik = float(-np.sum(np.log(c)))
    return alpha, c, log_lik


def _fallback_backward_scaled(
    obs: np.ndarray, P: np.ndarray, E: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """
    Spec-compliant scaled Backward algorithm (M4 fallback until M4 is merged).
    Returns scaled beta matrix of shape (T, N).
    """
    T = len(obs)
    N = P.shape[0]
    beta = np.zeros((T, N), dtype=np.float64)

    beta[T - 1] = np.ones(N, dtype=np.float64) * c[T - 1]
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (E[:, obs[t + 1]] * beta[t + 1])
        beta[t] *= c[t]

    return beta


def compute_gamma(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """
    Compute state occupancy posteriors gamma[t, i] = P(S_t = i | O, lambda),
    normalized so each time step sums to 1.0.
    """
    raw = alpha * beta
    denom = raw.sum(axis=1, keepdims=True)
    if np.any(denom <= 0.0):
        raise ValueError("Zero normalization constant encountered while computing gamma.")
    return raw / denom


def compute_xi(
    obs: np.ndarray,
    P: np.ndarray,
    E: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    """
    Compute transition posteriors xi[t, i, j] = P(S_t = i, S_{t+1} = j | O, lambda)
    for t = 0..T-2, normalized over (i, j) at each time step t.
    """
    # Vectorized over all t = 0..T-2:
    # raw_xi[t, i, j] = alpha[t, i] * P[i, j] * E[j, obs[t+1]] * beta[t+1, j]
    e_next = E[:, obs[1:]].T  # shape (T-1, N)
    raw_xi = alpha[:-1, :, None] * P[None, :, :] * (e_next * beta[1:])[:, None, :]
    denom = raw_xi.sum(axis=(1, 2), keepdims=True)
    if np.any(denom <= 0.0):
        raise ValueError("Zero normalization constant encountered while computing xi.")
    return raw_xi / denom


def reestimate_parameters(
    obs: np.ndarray,
    gamma: np.ndarray,
    xi: np.ndarray,
    n_symbols: int = N_SYMBOLS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    M-step parameter re-estimation from gamma and xi.
    Returns (P_new, E_new, pi_new).
    """
    N = gamma.shape[1]

    pi_new = gamma[0].copy()

    gamma_trans_denom = gamma[:-1].sum(axis=0)[:, None]
    if np.any(gamma_trans_denom <= 0.0):
        raise ValueError("Zero expected state visits in gamma[:-1]; cannot update P.")
    P_new = xi.sum(axis=0) / gamma_trans_denom

    gamma_emit_denom = gamma.sum(axis=0)
    if np.any(gamma_emit_denom <= 0.0):
        raise ValueError("Zero expected state visits in gamma; cannot update E.")
    E_new = np.zeros((N, n_symbols), dtype=np.float64)
    for k in range(n_symbols):
        E_new[:, k] = gamma[obs == k].sum(axis=0) / gamma_emit_denom

    return P_new, E_new, pi_new


def baum_welch_step(
    obs: np.ndarray,
    P: np.ndarray,
    E: np.ndarray,
    pi: np.ndarray,
    forward_fn: Callable = forward_scaled,
    backward_fn: Callable = backward_scaled,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Perform one Baum-Welch (EM) iteration.

    Parameters
    ----------
    obs : 1-D integer array of observation symbols (values in 0..M-1)
    P   : (N, N) transition matrix (A in M2 notation)
    E   : (N, M) emission matrix (B in M2 notation)
    pi  : (N,) initial state distribution
    forward_fn  : M3's forward_scaled(obs, P, E, pi) -> (alpha, c, log_lik)
    backward_fn : M4's backward_scaled(obs, P, E, c) -> beta

    Returns
    -------
    (P_new, E_new, pi_new, log_lik)
    """
    obs = np.asarray(obs, dtype=int)
    P = np.asarray(P, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    pi = np.asarray(pi, dtype=np.float64)

    alpha, c, log_lik = forward_fn(obs, P, E, pi)
    beta = backward_fn(obs, P, E, c)

    gamma = compute_gamma(alpha, beta)
    xi = compute_xi(obs, P, E, alpha, beta)
    P_new, E_new, pi_new = reestimate_parameters(obs, gamma, xi, n_symbols=E.shape[1])

    return P_new, E_new, pi_new, log_lik


if __name__ == "__main__":
    obs_train = np.load("obs_train.npy")
    validate_observations(obs_train)

    for label, (pi0, A0, B0) in [
        ("Strategy A (Light)", get_params("A", scheme="light")),
        ("Strategy B (Random seed=42)", get_params("B", seed=42)),
    ]:
        print(f"=== {label} ===")
        P1, E1, pi1, ll1 = baum_welch_step(obs_train, A0, B0, pi0)
        validate_params(pi1, P1, E1)

        P2, E2, pi2, ll2 = baum_welch_step(obs_train, P1, E1, pi1)
        validate_params(pi2, P2, E2)

        print(f"  Step 1 log-likelihood : {ll1:.6f}")
        print(f"  Step 2 log-likelihood : {ll2:.6f} (delta = {ll2 - ll1:+.6f})")
        print(f"  Monotonic increase    : {ll2 >= ll1}")
        print(f"  pi_1 : {np.round(pi1, 6)}")
        print(f"  P_1  :\n{np.round(P1, 6)}")
        print(f"  E_1  :\n{np.round(E1, 6)}\n")