"""
P2-M4: Backward Algorithm with Scaling (R4)
============================================
From-scratch scaled backward pass for the occupancy HMM (numpy only).

Implements ``backward_scaled(obs, P, E, c)`` exactly as specified in the
team guide, using the SAME scaling vector ``c`` produced by M3's
``forward_scaled`` (c[t] = 1 / alpha[t].sum()), so the scaled beta values
stay numerically stable on long sequences.

Conventions (must match M3):
    alpha_hat[t] = alpha_unscaled[t] * prod_{s=0..t}   c[s]
    beta_hat [t] = beta_unscaled [t] * prod_{s=t..T-1} c[s]

Useful identities (verified in test_m4_backward.py):
    sum_i alpha_hat[t, i] * beta_hat[t, i] == c[t]          for every t
    gamma[t] = alpha_hat[t] * beta_hat[t] / c[t]  sums to 1  for every t

Integration: M5's ``baum_welch_step`` accepts this function directly as
``backward_fn`` (same signature as M5's fallback), and M7 picks it up
through M5. No hmmlearn / pomegranate — standard Python + numpy
(+ pandas/matplotlib for the demo only).
"""

import numpy as np


def backward_scaled(obs, P, E, c):
    """Scaled backward algorithm (P2-M4).

    Parameters
    ----------
    obs : (T,) int array
        Observation symbols (0 .. M-1).
    P   : (N, N) float array
        State transition matrix, rows sum to 1.
    E   : (N, M) float array
        Emission matrix, E[i, k] = P(obs = k | state = i), rows sum to 1.
    c   : (T,) float array
        Scaling factors from M3's forward_scaled, c[t] = 1 / alpha[t].sum().

    Returns
    -------
    beta : (T, N) float array
        Scaled backward variables, beta_hat[t] as defined above.
    """
    obs = np.asarray(obs, dtype=int)
    P = np.asarray(P, dtype=float)
    E = np.asarray(E, dtype=float)
    c = np.asarray(c, dtype=float)

    T = len(obs)
    N = P.shape[0]
    beta = np.zeros((T, N))

    # 1. Initialize at the last step, scaled consistently with M3.
    beta[T - 1] = np.ones(N) * c[T - 1]

    # 2.-3. Loop backwards, multiplying by c[t] after each step.
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (E[:, obs[t + 1]] * beta[t + 1])
        beta[t] *= c[t]

    return beta


if __name__ == "__main__":
    # Demo on the real occupancy data: CO2 discretized into 3 symbols with
    # the guide's FIXED training thresholds (442.7 / 484.6 ppm), as M2's
    # README recommends. NOTE: M1's current obs_*.npy files are Light-based,
    # so the demo rebuilds the official CO2 sequence from datatraining.csv.
    import os
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from m2_initialization import get_params, validate_observations

    # forward_scaled is M3's deliverable; use it if it is merged, otherwise
    # borrow the identical test helper just to produce c (same pattern as
    # M5's fallback).
    try:
        from m3_forward import forward_scaled
        print("using M3's forward_scaled (m3_forward.py)")
    except ImportError:
        from test_m4_backward import forward_scaled
        print("m3_forward.py not found; using the test helper forward_scaled")

    here = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(here, "datatraining.csv"), parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # 0 = Low (CO2 <= 442.7), 1 = Medium (442.7 < CO2 <= 484.6), 2 = High.
    obs = np.digitize(df["CO2"].to_numpy(), [442.7, 484.6], right=True)
    validate_observations(obs)
    T = len(obs)
    print(f"datatraining.csv: T = {T} observations (CO2, guide thresholds "
          f"442.7 / 484.6 ppm), symbol counts: {np.bincount(obs)}")

    # Domain-informed initialization for the CO2 scheme (M2, Strategy A).
    pi, P, E = get_params("A", scheme="co2")

    alpha, c, log_lik = forward_scaled(obs, P, E, pi)
    beta = backward_scaled(obs, P, E, c)

    print(f"\nlog P(observations | model) = {log_lik:.4f}")
    print(f"beta range: [{beta.min():.6f}, {beta.max():.6f}]  (no underflow "
          f"over {T} steps)")

    # Identity checks: dot(alpha[t], beta[t]) == c[t]  and  gamma rows sum to 1.
    dots = np.sum(alpha * beta, axis=1)
    gamma = alpha * beta / c[:, None]
    print(f"max |alpha.beta - c|      = {np.max(np.abs(dots - c)):.3e}")
    print(f"max |gamma.sum - 1|       = {np.max(np.abs(gamma.sum(axis=1) - 1)):.3e}")

    # Why scaling matters: the UNSCALED backward pass underflows to exactly 0
    # on this long sequence, while the scaled one stays O(1).
    beta_u = np.zeros((T, 2))
    beta_u[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta_u[t] = P @ (E[:, obs[t + 1]] * beta_u[t + 1])
    nonzero = np.nonzero(beta_u[:, 0])[0]
    first_nonzero = int(nonzero[0]) if len(nonzero) else T
    print(f"unscaled beta is exactly 0 for the first {first_nonzero} of {T} "
          f"steps (only the last {T - first_nonzero} steps survive)")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    sl = slice(T - 400, T)  # last 400 minutes for readability
    axes[0].plot(np.arange(T)[sl], beta[sl, 0], lw=0.8, label="state 0 (Unoccupied)")
    axes[0].plot(np.arange(T)[sl], beta[sl, 1], lw=0.8, label="state 1 (Occupied)")
    axes[0].set_ylabel("scaled beta[t]")
    axes[0].set_title("P2-M4: scaled backward variables stay O(1) (last 400 steps)")
    axes[0].legend(loc="upper right")
    with np.errstate(divide="ignore"):
        log_beta_u = np.log10(beta_u[:, 0] + 1e-300)
    axes[1].plot(np.arange(T), log_beta_u, lw=0.6, color="darkred")
    axes[1].axhline(-308, ls="--", color="gray", lw=0.8,
                    label="double-precision floor (~1e-308)")
    axes[1].set_ylabel("log10 unscaled beta[t, 0]")
    axes[1].set_xlabel("t (minute of training sequence)")
    axes[1].set_title(f"without scaling, beta underflows to 0 for the first "
                      f"{first_nonzero} of {T} steps")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    out_dir = os.path.join(here, "figures", "m4")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "fig1_scaled_vs_unscaled_beta.png")
    fig.savefig(out, dpi=150)
    print(f"\nfigure saved: figures/m4/fig1_scaled_vs_unscaled_beta.png")
