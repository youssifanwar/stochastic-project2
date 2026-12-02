"""
Project 2 - M7: Multi-Initialization Comparison (R7)
Trains the 2-state Baum-Welch HMM from two different initializations:
  - Strategy A: Domain-informed initialization (Light scheme)
  - Strategy B: Random Dirichlet initialization (seed=42)
Compares final log-likelihoods, iteration counts, and learned (P, E, pi)
(aligning state indices if Strategy B learns states in swapped order).

Accepts a `train_fn` from M6, or falls back to a local convergence loop
built on M5's `baum_welch_step` so this module runs standalone.
"""

import os
from typing import Callable
import numpy as np
import matplotlib.pyplot as plt

from m2_initialization import get_params, validate_observations, validate_params
from m5_baum_welch_step import baum_welch_step


def _fallback_train_baum_welch(
    obs: np.ndarray,
    P_init: np.ndarray,
    E_init: np.ndarray,
    pi_init: np.ndarray,
    tol: float = 1e-4,
    max_iter: int = 100,
) -> dict:
    """Fallback for M6: iterate M5's baum_welch_step until convergence."""
    P = np.asarray(P_init, dtype=np.float64).copy()
    E = np.asarray(E_init, dtype=np.float64).copy()
    pi = np.asarray(pi_init, dtype=np.float64).copy()

    history = []
    prev_ll = -np.inf

    for it in range(1, max_iter + 1):
        P, E, pi, ll = baum_welch_step(obs, P, E, pi)
        history.append(ll)
        if it > 1 and abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    return {
        "P": P,
        "E": E,
        "pi": pi,
        "log_likelihoods": history,
        "final_ll": history[-1],
        "n_iters": len(history),
    }


def align_states_by_bright_emission(
    P: np.ndarray, E: np.ndarray, pi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    In an N=2 HMM, Baum-Welch may converge to the same solution with states
    0 and 1 swapped (label switching). Align state 1 to be the state with
    higher P(Bright | state) = E[:, 2].
    Returns (P_aligned, E_aligned, pi_aligned, was_swapped).
    """
    if E[0, 2] > E[1, 2]:
        perm = [1, 0]
        return P[np.ix_(perm, perm)], E[perm, :], pi[perm], True
    return P, E, pi, False


def compare_initializations(
    obs: np.ndarray,
    train_fn: Callable = _fallback_train_baum_welch,
    seed_b: int = 42,
    tol: float = 1e-4,
    max_iter: int = 100,
) -> dict:
    """Run Baum-Welch from Strategy A and Strategy B and compare results."""
    obs = validate_observations(obs)

    pi_a0, P_a0, E_a0 = get_params("A", scheme="light")
    pi_b0, P_b0, E_b0 = get_params("B", seed=seed_b)

    res_a = train_fn(obs, P_a0, E_a0, pi_a0, tol=tol, max_iter=max_iter)
    res_b = train_fn(obs, P_b0, E_b0, pi_b0, tol=tol, max_iter=max_iter)

    # Validate learned parameters
    for name, res in [("Strategy A", res_a), ("Strategy B", res_b)]:
        checks = validate_params(res["pi"], res["P"], res["E"], name=name)
        if not all(ok for _, ok in checks):
            raise ValueError(f"{name} produced invalid parameters after training.")

    P_a, E_a, pi_a, swap_a = align_states_by_bright_emission(
        res_a["P"], res_a["E"], res_a["pi"]
    )
    P_b, E_b, pi_b, swap_b = align_states_by_bright_emission(
        res_b["P"], res_b["E"], res_b["pi"]
    )

    return {
        "A": {**res_a, "P_aligned": P_a, "E_aligned": E_a, "pi_aligned": pi_a, "swapped": swap_a},
        "B": {**res_b, "P_aligned": P_b, "E_aligned": E_b, "pi_aligned": pi_b, "swapped": swap_b},
        "ll_diff": abs(res_a["final_ll"] - res_b["final_ll"]),
        "P_max_diff": float(np.max(np.abs(P_a - P_b))),
        "E_max_diff": float(np.max(np.abs(E_a - E_b))),
    }


def plot_convergence_comparison(
    comp: dict,
    out_path: str = os.path.join("figures", "m7", "fig2_multi_init_convergence.png"),
) -> str:
    """Plot log-likelihood vs. iteration for Strategy A and Strategy B."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ll_a = comp["A"]["log_likelihoods"]
    ll_b = comp["B"]["log_likelihoods"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(range(1, len(ll_a) + 1), ll_a, marker="o", markersize=4, label="Strategy A (Domain-Informed)")
    ax.plot(range(1, len(ll_b) + 1), ll_b, marker="s", markersize=4, label="Strategy B (Random Dirichlet)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Log-Likelihood")
    ax.set_title("Project 2 (M7): Baum-Welch Convergence Across Two Initializations")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    obs_train = np.load("obs_train.npy")
    comp = compare_initializations(obs_train, seed_b=42, tol=1e-4, max_iter=100)

    for key, title in [("A", "Strategy A (Domain-Informed, Light)"), ("B", "Strategy B (Random Dirichlet, seed=42)")]:
        r = comp[key]
        print(f"=== {title} ===")
        print(f"  Iterations to converge : {r['n_iters']}")
        print(f"  Final log-likelihood   : {r['final_ll']:.6f}")
        print(f"  State permutation swap : {r['swapped']}")
        print(f"  Aligned pi             : {np.round(r['pi_aligned'], 6)}")
        print(f"  Aligned P              :\n{np.round(r['P_aligned'], 6)}")
        print(f"  Aligned E              :\n{np.round(r['E_aligned'], 6)}\n")

    print("=== Comparison Summary ===")
    print(f"  |LL_A - LL_B|          : {comp['ll_diff']:.6f}")
    print(f"  Max |P_A - P_B|        : {comp['P_max_diff']:.6f}")
    print(f"  Max |E_A - E_B|        : {comp['E_max_diff']:.6f}")

    fig_path = plot_convergence_comparison(comp)
    print(f"\nSaved figure to: {fig_path}")