"""M3 (R4) -- Forward algorithm with reciprocal scaling for a discrete HMM."""

from pathlib import Path

import numpy as np

from m2_initialization import get_params, validate_observations


def forward_scaled(obs, P, E, pi):
    """Return (alpha, c, log_likelihood) for one non-empty observation sequence.

    P is M2's transition matrix A, with shape (N, N). E is M2's emission
    matrix B, with shape (N, M). pi has shape (N,) and obs contains integer
    symbols in 0..M-1. All model distributions must sum to one within 1e-9.

    alpha has shape (T, N) and each row sums to one. c has shape (T,) and
    stores the reciprocal of each row's sum before scaling. log_likelihood
    is the scalar natural log of the sequence probability under the model.

    Raise ValueError for invalid inputs or if the forward mass is zero, as
    for an impossible observation prefix. Raise FloatingPointError if a
    positive forward mass requires a reciprocal outside the float64 range.
    """
    pi, P, E = (np.asarray(values) for values in (pi, P, E))
    if any(np.iscomplexobj(values) for values in (pi, P, E)):
        raise ValueError("pi, P and E must contain real probabilities")
    try:
        pi, P, E = (values.astype(np.float64, copy=False) for values in (pi, P, E))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("pi, P and E must contain real probabilities") from error

    if pi.ndim != 1 or pi.size == 0:
        raise ValueError("pi must have shape (N,) with N > 0")
    n_states = pi.size
    if P.shape != (n_states, n_states):
        raise ValueError(f"P must have shape ({n_states}, {n_states})")
    if E.ndim != 2 or E.shape[0] != n_states or E.shape[1] == 0:
        raise ValueError(f"E must have shape ({n_states}, M) with M > 0")

    for name, values in (("pi", pi), ("P", P), ("E", E)):
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"{name} must contain finite probabilities in [0, 1]")
        if not np.allclose(values.sum(axis=-1), 1.0, rtol=0.0, atol=1e-9):
            raise ValueError(f"{name} must sum to 1 along its last axis")

    obs = validate_observations(obs, n_symbols=E.shape[1])
    alpha = np.empty((obs.size, n_states), dtype=np.float64)
    c = np.empty(obs.size, dtype=np.float64)

    for t, symbol in enumerate(obs):
        if t == 0:
            # Start from pi and weight each state by its first emission.
            alpha[t] = pi * E[:, symbol]
        else:
            # Predict the next state, then weight it by the current emission.
            alpha[t] = (alpha[t - 1] @ P) * E[:, symbol]

        # Save the reciprocal so M4 can reuse the same scaling factors.
        mass = float(alpha[t].sum())
        if mass <= 0.0 or not np.isfinite(mass):
            raise ValueError(f"invalid forward mass at t={t}: expected positive finite mass, got {mass}")
        c[t] = 1.0 / mass
        if not np.isfinite(c[t]):
            raise FloatingPointError(f"reciprocal scaling factor exceeds float64 range at t={t}")
        alpha[t] *= c[t]

    log_likelihood = -np.sum(np.log(c))
    return alpha, c, log_likelihood


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    strategies = {
        "A (Light)": get_params("A", scheme="light"),
        "B (seed 42)": get_params("B", seed=42),
    }

    print("Initial-model Forward results")
    print("| Dataset | Strategy | T | alpha shape | c shape | First alpha row | "
          "Last alpha row | Log-likelihood | Max row-sum error | All finite |")
    print("|---|---|---:|---|---|---|---|---:|---:|---|")
    for dataset in ("train", "test1", "test2"):
        obs = np.load(here / f"obs_{dataset}.npy", allow_pickle=False)
        for strategy, (pi, A, B) in strategies.items():
            alpha, c, log_likelihood = forward_scaled(obs, A, B, pi)
            first = np.array2string(alpha[0], precision=8, separator=", ", floatmode="fixed")
            last = np.array2string(alpha[-1], precision=8, separator=", ", floatmode="fixed")
            row_error = np.max(np.abs(alpha.sum(axis=1) - 1.0))
            all_finite = all(np.isfinite(x).all() for x in (alpha, c, log_likelihood))
            print(f"| {dataset} | {strategy} | {obs.size} | {alpha.shape} | {c.shape} | "
                  f"{first} | {last} | {log_likelihood:.8f} | {row_error:.3e} | {all_finite} |")
