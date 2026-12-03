"""
Project 2 - M6: Convergence Loop & Log-Likelihood Plot (R5, R6)
================================================================
Repeatedly applies M5's `baum_welch_step` (which uses M3's forward_scaled and
M4's backward_scaled) until the log-likelihood stops improving, checks that the
log-likelihood never decreases, plots the convergence curve, and interprets the
learned hidden states.

Public API (compatible with M7's `train_fn` hook):

    train_baum_welch(obs, P_init, E_init, pi_init, tol=1e-4, max_iter=100)
        -> dict with keys
           "P", "E", "pi"       learned parameters (after the last update)
           "log_likelihoods"    list, log P(obs | model) at the START of each
                                iteration, plus the final model's value at the
                                end (so len = n_iters + 1)
           "final_ll"           log-likelihood of the returned (P, E, pi)
           "n_iters"            number of Baum-Welch updates performed
           "converged"          True if |delta ll| < tol was reached
           "monotonic"          True if ll never decreased (beyond 1e-8)
           "stop_reason"        human-readable stopping explanation

Stopping criterion (R5): stop when |ll_k - ll_{k-1}| < tol (default 1e-4)
or after max_iter (default 100) iterations, whichever comes first.

Only numpy / matplotlib are used. No hmmlearn / pomegranate.
"""

import os

import numpy as np

from m3_forward import forward_scaled
from m4_backward import backward_scaled
from m5_baum_welch_step import baum_welch_step
from m2_initialization import (
    STATE_NAMES,
    get_params,
    validate_observations,
    validate_params,
)

MONOTONIC_TOL = 1e-8  # allowed floating-point slack when checking ll increases


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
def train_baum_welch(obs, P_init, E_init, pi_init, tol=1e-4, max_iter=100):
    """Run Baum-Welch until convergence. See module docstring for the output."""
    obs = validate_observations(obs, n_symbols=np.asarray(E_init).shape[1])
    P = np.array(P_init, dtype=np.float64)
    E = np.array(E_init, dtype=np.float64)
    pi = np.array(pi_init, dtype=np.float64)

    lls = []
    converged = False
    stop_reason = f"reached max_iter = {max_iter} without |delta ll| < {tol:g}"

    for it in range(1, max_iter + 1):
        # baum_welch_step returns log P(obs | OLD params) together with NEW params.
        P, E, pi, ll_old = baum_welch_step(
            obs, P, E, pi, forward_fn=forward_scaled, backward_fn=backward_scaled
        )
        lls.append(float(ll_old))
        if it > 1 and abs(lls[-1] - lls[-2]) < tol:
            converged = True
            stop_reason = (f"|delta ll| = {abs(lls[-1] - lls[-2]):.3e} < tol = {tol:g} "
                           f"after {it} iterations")
            break

    # lls[k] scores the parameters BEFORE update k+1. Score the final parameters
    # once more so the last entry is the log-likelihood of what we return.
    _, _, final_ll = forward_scaled(obs, P, E, pi)
    lls.append(float(final_ll))

    diffs = np.diff(lls)
    monotonic = bool(np.all(diffs >= -MONOTONIC_TOL))

    bad = [name for name, ok in validate_params(pi, P, E, "learned") if not ok]
    if bad:
        raise ValueError("Baum-Welch produced invalid parameters: " + "; ".join(bad))

    return {
        "P": P, "E": E, "pi": pi,
        "log_likelihoods": lls,
        "final_ll": float(final_ll),
        "n_iters": len(lls) - 1,
        "converged": converged,
        "monotonic": monotonic,
        "stop_reason": stop_reason,
    }


# --------------------------------------------------------------------------
# Monotonicity check, plot, interpretation
# --------------------------------------------------------------------------
def check_monotonic(log_likelihoods, tol=MONOTONIC_TOL):
    """Return (is_monotonic, worst_decrease). EM guarantees ll never decreases."""
    d = np.diff(np.asarray(log_likelihoods, dtype=float))
    worst = float(d.min()) if d.size else 0.0
    return bool(np.all(d >= -tol)), worst


def plot_convergence(result, out_path, title="Baum-Welch convergence"):
    """Plot log-likelihood vs. iteration number (iteration 0 = initial model)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ll = np.asarray(result["log_likelihoods"])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(range(len(ll)), ll, marker="o", ms=3, lw=1.2)
    axes[0].set_xlabel("Iteration (0 = initial parameters)")
    axes[0].set_ylabel("Log-likelihood  log P(obs | model)")
    axes[0].set_title(title)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].annotate(f"final = {ll[-1]:.2f}\n{result['n_iters']} iterations",
                     xy=(len(ll) - 1, ll[-1]), xytext=(0.55, 0.25),
                     textcoords="axes fraction", fontsize=9,
                     arrowprops=dict(arrowstyle="->", lw=0.8))

    # Per-iteration improvement on a log axis shows the stopping criterion working.
    delta = np.diff(ll)
    delta = np.where(delta > 0, delta, np.nan)
    axes[1].semilogy(range(1, len(ll)), delta, marker="s", ms=3, lw=1.2, color="darkorange")
    axes[1].axhline(1e-4, ls="--", color="gray", lw=0.8, label="tol = 1e-4")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Improvement  ll[k] - ll[k-1]")
    axes[1].set_title("Gain per iteration (log scale)")
    axes[1].grid(True, ls="--", alpha=0.4, which="both")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def identify_states(E, high_symbol=2):
    """Return (occupied_idx, unoccupied_idx): the state emitting the 'high'
    symbol (Bright light / High CO2) more often is called Occupied.
    Baum-Welch labels are arbitrary, so this must be decided from E, not from
    the state index."""
    occ = int(np.argmax(E[:, high_symbol]))
    return occ, 1 - occ


def posterior_agreement(obs, result, labels):
    """Evaluation ONLY (labels are never used in training): fraction of time steps
    where argmax of the posterior gamma, with the Occupied state chosen from E,
    equals the true Occupancy. Also returns the mean true occupancy inside each
    learned state, which shows what the state really captured."""
    P, E, pi = result["P"], result["E"], result["pi"]
    alpha, c, _ = forward_scaled(obs, P, E, pi)
    beta = backward_scaled(obs, P, E, c)
    gamma = alpha * beta / c[:, None]
    occ, emp = identify_states(E, high_symbol=E.shape[1] - 1)
    pred = (gamma.argmax(axis=1) == occ).astype(int)
    labels = np.asarray(labels).astype(int)
    per_state = {s: float(labels[gamma.argmax(axis=1) == s].mean())
                 if (gamma.argmax(axis=1) == s).any() else float("nan")
                 for s in (emp, occ)}
    return float((pred == labels).mean()), per_state


def describe_result(result, symbol_names, name="model"):
    """Print final P, E, pi and a plain-English interpretation."""
    P, E, pi = result["P"], result["E"], result["pi"]
    occ, emp = identify_states(E, high_symbol=len(symbol_names) - 1)
    fmt = lambda M: np.array2string(np.asarray(M), precision=4, suppress_small=True)

    print(f"\n===== {name} =====")
    print(f"iterations: {result['n_iters']}   final log-likelihood: {result['final_ll']:.4f}")
    print(f"stopping : {result['stop_reason']}")
    print(f"log-likelihood monotonic: {result['monotonic']}")
    print(f"pi =\n{fmt(pi)}\nP =\n{fmt(P)}\nE (columns = {list(symbol_names)}) =\n{fmt(E)}")
    print("\nInterpretation:")
    print(f"  Learned state {occ} -> {STATE_NAMES[1].upper()}  "
          f"(P({symbol_names[-1]}|state) = {E[occ, -1]:.3f})")
    print(f"  Learned state {emp} -> {STATE_NAMES[0].upper()}  "
          f"(P({symbol_names[-1]}|state) = {E[emp, -1]:.3f})")
    gap = abs(E[occ, -1] - E[emp, -1])
    if gap < 0.6:
        print(f"  WARNING: the two states differ in P({symbol_names[-1]}) by only {gap:.2f}; "
              "this is likely a local maximum and the Occupied/Unoccupied "
              "labelling is NOT reliable (see M7 discussion).")
    for s, label in ((emp, "Unoccupied"), (occ, "Occupied")):
        stay = P[s, s]
        print(f"  {label}: P(stay) = {stay:.4f} -> mean run length "
              f"~ {1.0 / (1.0 - stay):.1f} minutes")
    return occ, emp


# --------------------------------------------------------------------------
# Demo / report run
# --------------------------------------------------------------------------
def _co2_symbols(csv_path):
    """Official guide CO2 scheme with fixed thresholds (same as M4's demo)."""
    import pandas as pd
    df = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date")
    return np.digitize(df["CO2"].to_numpy(), [442.7, 484.6], right=True)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(here, "figures", "m6")

    runs = [
        # (name, observations, scheme for Strategy A, symbol names)
        ("Light scheme (M1's obs_train.npy)",
         np.load(os.path.join(here, "obs_train.npy")), "light",
         ["Dark", "Dim", "Bright"], "light"),
        ("CO2 scheme (official guide thresholds)",
         _co2_symbols(os.path.join(here, "datatraining.csv")), "co2",
         ["Low", "Medium", "High"], "co2"),
    ]

    for title, obs, scheme, symbols, tag in runs:
        for strat, kwargs in (("A", {"scheme": scheme}), ("B", {"seed": 42})):
            pi0, P0, E0 = get_params(strat, **kwargs)
            res = train_baum_welch(obs, P0, E0, pi0, tol=1e-4, max_iter=100)
            ok, worst = check_monotonic(res["log_likelihoods"])
            describe_result(res, symbols, f"{title} | Init {strat}")
            print(f"  worst single-iteration change: {worst:+.3e} (monotonic = {ok})")
            lab = np.load(os.path.join(here, "labels_train.npy"))
            acc, per = posterior_agreement(obs, res, lab)
            print(f"  [evaluation only] posterior-decoding accuracy vs true Occupancy: {acc:.3f}; "
                  f"true occupancy rate inside learned states: "
                  + ", ".join(f"state {k}: {v:.3f}" for k, v in per.items()))
            out = plot_convergence(
                res, os.path.join(fig_dir, f"fig_convergence_{tag}_init{strat}.png"),
                title=f"Baum-Welch convergence: {tag.upper()} symbols, Init {strat}")
            print(f"  figure saved: {os.path.relpath(out, here)}")
