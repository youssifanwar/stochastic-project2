"""
Project 2 - M7: Multi-Initialization Comparison & Random Restarts (R7)
Trains the 2-state Baum-Welch HMM from:
  - Strategy A: Domain-informed initialization (Light scheme)
  - Strategy B: Random Dirichlet initialization (single seed + 40-seed restart sweep)
Compares final log-likelihoods, iteration counts, state-alignment swaps, and
the empirical distribution of local optima across random restarts.
"""

from pathlib import Path
from typing import Callable, Iterable
import numpy as np
import matplotlib.pyplot as plt

from m2_initialization import get_params, validate_observations, validate_params
from m6_train import train_baum_welch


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
    train_fn: Callable = train_baum_welch,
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


def run_random_restarts(
    obs: np.ndarray,
    seeds: Iterable[int] = range(40),
    train_fn: Callable = train_baum_welch,
    tol: float = 1e-4,
    max_iter: int = 100,
) -> dict:
    """Run Strategy B across multiple random seeds to quantify local-optima frequency."""
    obs = validate_observations(obs)
    runs = []
    for seed in seeds:
        pi0, P0, E0 = get_params("B", seed=int(seed))
        res = train_fn(obs, P0, E0, pi0, tol=tol, max_iter=max_iter)
        _, _, _, swapped = align_states_by_bright_emission(res["P"], res["E"], res["pi"])
        runs.append({
            "seed": int(seed),
            "final_ll": float(res["final_ll"]),
            "n_iters": int(res["n_iters"]),
            "swapped": swapped,
        })
    best_ll = max(r["final_ll"] for r in runs)
    n_best = sum(1 for r in runs if abs(r["final_ll"] - best_ll) < 1e-2)
    return {"runs": runs, "best_ll": best_ll, "n_best": n_best, "n_total": len(runs)}


def plot_convergence_comparison(
    comp: dict,
    out_path: str = str(Path("figures") / "m7" / "fig2_multi_init_convergence.png"),
) -> str:
    """Plot log-likelihood vs. iteration for Strategy A and Strategy B."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ll_a = comp["A"]["log_likelihoods"]
    ll_b = comp["B"]["log_likelihoods"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(range(1, len(ll_a) + 1), ll_a, marker="o", markersize=4, label="Strategy A (Domain-Informed)")
    ax.plot(range(1, len(ll_b) + 1), ll_b, marker="s", markersize=4, label="Strategy B (Random Dirichlet, seed=42)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Log-Likelihood")
    ax.set_title("Project 2 (M7): Baum-Welch Convergence Across Two Initializations")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_restart_distribution(
    restarts: dict,
    ll_a: float,
    out_path: str = str(Path("figures") / "m7" / "fig3_restart_distribution.png"),
) -> str:
    """Plot final log-likelihood across random restarts vs. Strategy A."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    runs = restarts["runs"]
    seeds = [r["seed"] for r in runs]
    lls = [r["final_ll"] for r in runs]
    colors = ["#2b6cb0" if abs(v - restarts["best_ll"]) < 1e-2 else "#c05621" for v in lls]

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.scatter(seeds, lls, c=colors, s=36, zorder=3)
    ax.axhline(ll_a, color="#2f855a", ls="--", lw=1.2,
               label=f"Init A optimum ({ll_a:.2f}) — {restarts['n_best']}/{restarts['n_total']} restarts match")
    ax.set_xlabel("Random Dirichlet Seed (Strategy B)")
    ax.set_ylabel("Final Log-Likelihood")
    ax.set_title(f"Strategy B Across {restarts['n_total']} Random Restarts ({restarts['n_best']} Best Found, {restarts['n_total'] - restarts['n_best']} Local Optima)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="lower left", bbox_to_anchor=(0.02, 0.14))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


if __name__ == "__main__":
    obs_train = np.load("obs_train.npy")
    comp = compare_initializations(obs_train, seed_b=42, tol=1e-4, max_iter=100)
    restarts = run_random_restarts(obs_train, seeds=range(40), tol=1e-4, max_iter=100)
    print(f"40 restarts: {restarts['n_best']}/{restarts['n_total']} reached {restarts['best_ll']:.4f}")
    plot_convergence_comparison(comp)
    plot_restart_distribution(restarts, comp["A"]["final_ll"])
