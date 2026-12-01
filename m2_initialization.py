"""
m2_initialization.py  --  Project 2 (HMM room occupancy) | M2: Model Design and
Parameter Initialization (R2, R3)

Defines the HMM structure and initializes the three fundamental parameters
    pi : (N,)    initial state distribution      pi[i]   = P(S_0 = i)
    A  : (N, N)  transition matrix               A[i,j]  = P(S_{t+1}=j | S_t=i)
    B  : (N, M)  emission matrix                 B[i,k]  = P(O_t=k     | S_t=i)
with N = 2 hidden states and M = 3 observation symbols.

Two strategies, always kept separate:
    Strategy A -- domain-informed   -> pi_A, A_A, B_A   (and *_co2 variants)
    Strategy B -- random Dirichlet  -> pi_B, A_B, B_B   (fixed seed)

Ground-truth occupancy labels are NEVER used here. Only Forward/Backward/
Baum-Welch/Viterbi belong to M3+; none of them are implemented in this file.

Typical use in M3 (the observation scheme must be chosen explicitly for
Strategy A, because B differs between schemes and the two are not interchangeable):
    from m2_initialization import get_params
    pi, A, B = get_params("A", scheme="light")  # domain-informed, matches M1's current obs_*.npy
    pi, A, B = get_params("A", scheme="co2")    # domain-informed, official guide symbols
    pi, A, B = get_params("B", seed=42)         # random Dirichlet (scheme-independent numbers)

Requires NumPy >= 1.17 (np.random.default_rng). Generator streams are not
guaranteed identical across NumPy versions; test_m2_initialization.py pins the
seed-42 values and m2_params.npz stores them, so a change would be detected.
"""

import os

import numpy as np

# --------------------------------------------------------------------------
# Model structure (fixed for the whole project)
# --------------------------------------------------------------------------
N_STATES = 2      # N
N_SYMBOLS = 3     # M
STATE_NAMES = {0: "Unoccupied", 1: "Occupied"}

# Observation meanings depend on the scheme. Dimensions (M = 3) are identical.
OBS_SCHEMES = {
    # What M1's existing obs_*.npy files currently contain.
    "light": {
        0: "Dark   (Light = 0)",
        1: "Dim    (0 < Light <= 300)",
        2: "Bright (Light > 300)",
    },
    # What the official guide specifies (M1 must regenerate obs_*.npy for this).
    "co2": {
        0: "Low    (CO2 <= 442.7 ppm)",
        1: "Medium (442.7 < CO2 <= 484.6 ppm)",
        2: "High   (CO2 > 484.6 ppm)",
    },
}
CURRENT_M1_SCHEME = "light"  # informational: what M1's obs_*.npy contain right now.
                             # Deliberately NOT a default: get_params("A") requires scheme=.
DEFAULT_SEED = 42          # fixed seed for Strategy B


# --------------------------------------------------------------------------
# Strategy A -- domain-informed initialization
# --------------------------------------------------------------------------
# A: occupancy persists. Data are sampled about once per minute, so staying in
#    the same state for the next sample is very likely.
#      P(Unoccupied -> Unoccupied) = 0.99  (mean stay ~ 1/0.01 = 100 samples)
#      P(Occupied   -> Occupied)   = 0.98  (mean stay ~ 1/0.02 =  50 samples)
#    Unoccupied is slightly stickier (nights, weekends, long absences);
#    occupied spells (meetings, work sessions) are shorter. Off-diagonals stay
#    strictly > 0 so Baum-Welch can still learn switching.
_A_DOMAIN = np.array([[0.99, 0.01],
                      [0.02, 0.98]])


def _stationary_distribution(A):
    """Stationary distribution of a 2-state (or any ergodic) chain: pi = pi A."""
    A = np.asarray(A, dtype=float)
    vals, vecs = np.linalg.eig(A.T)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
    v = np.abs(v)
    return v / v.sum()


# pi: we do not know the state at the first recording instant, and we must not
#     peek at labels. We therefore use the long-run (stationary) distribution of
#     A, i.e. the fraction of time the chain spends in each state:
#     pi = [0.02, 0.01] / 0.03 = [2/3, 1/3]  (room is empty more than occupied).
_PI_DOMAIN = _stationary_distribution(_A_DOMAIN)

# B (Light scheme): Light is informative but NOT a perfect occupancy indicator.
#   Unoccupied: mostly Dark, but daylight through windows or lights left on
#               give Dim/Bright sometimes.
#   Occupied:   mostly Bright (lights on), but Dim/Dark happen (blinds, one lamp,
#               someone working on a screen in low light).
_B_LIGHT = np.array([[0.75, 0.15, 0.10],     # state 0: Dark, Dim, Bright
                     [0.10, 0.20, 0.70]])    # state 1

# B (CO2 scheme, official guide): people exhale CO2, so occupied -> High is
#   likely; unoccupied -> Low likely. CO2 reacts slowly (ventilation lag), so
#   after people leave it stays elevated, and right after arrival it is still
#   low. Hence a sizeable Medium mass and non-negligible off-diagonal mass.
_B_CO2 = np.array([[0.60, 0.30, 0.10],       # state 0: Low, Medium, High
                   [0.10, 0.25, 0.65]])      # state 1

# Module-level names. pi_A / A_A / B_A are the Light-scheme set (the one that matches
# M1's current obs_*.npy); *_light are explicit aliases with identical values.
pi_A = _PI_DOMAIN.copy()
A_A = _A_DOMAIN.copy()
B_A = _B_LIGHT.copy()                 # Strategy A, Light symbols (M1's current files)

pi_A_light, A_A_light, B_A_light = pi_A.copy(), A_A.copy(), B_A.copy()

pi_A_co2 = _PI_DOMAIN.copy()
A_A_co2 = _A_DOMAIN.copy()
B_A_co2 = _B_CO2.copy()               # Strategy A, official CO2 symbols


# --------------------------------------------------------------------------
# Strategy B -- random initialization (Dirichlet, fixed seed)
# --------------------------------------------------------------------------
def random_params(seed=DEFAULT_SEED, n_states=N_STATES, n_symbols=N_SYMBOLS, alpha=1.0):
    """
    Random (pi, A, B). Every row is one draw from Dirichlet(alpha, ..., alpha),
    i.e. uniform over the probability simplex when alpha = 1, so each row is
    non-negative and sums to 1 by construction.

    A fresh Generator is created from `seed` on every call, so the result is
    reproducible and independent of import order or earlier random calls.
    Draw order: pi, then the rows of A, then the rows of B.

    The numbers do not depend on the observation scheme (same shapes);
    only the interpretation of the columns of B does.
    """
    rng = np.random.default_rng(seed)
    pi = rng.dirichlet(np.full(n_states, alpha))
    A = rng.dirichlet(np.full(n_states, alpha), size=n_states)
    B = rng.dirichlet(np.full(n_symbols, alpha), size=n_states)
    return pi, A, B


pi_B, A_B, B_B = random_params(DEFAULT_SEED)


# --------------------------------------------------------------------------
# Public accessor for M3 (returns fresh copies, so callers cannot corrupt
# the module-level constants)
# --------------------------------------------------------------------------
def get_params(strategy, scheme=None, seed=DEFAULT_SEED):
    """
    strategy : "A" (domain-informed) or "B" (random Dirichlet)
    scheme   : "light" (M1's current files) or "co2" (official guide).
               REQUIRED for strategy "A" (B differs per scheme). For strategy "B"
               the numbers do not depend on it (it is only checked if given).
    seed     : used by strategy "B" only
    returns  : (pi, A, B) as float64 arrays of shape (2,), (2,2), (2,3), as fresh
               copies so callers (e.g. Baum-Welch) cannot corrupt module constants.
    """
    strategy = str(strategy).upper()
    if scheme is not None and scheme not in OBS_SCHEMES:
        raise ValueError(f"scheme must be one of {list(OBS_SCHEMES)}, got {scheme!r}")
    if strategy == "A":
        if scheme is None:
            raise ValueError("Strategy A needs scheme='light' (M1's current obs files) "
                             "or scheme='co2' (official guide); the two B matrices differ.")
        B = _B_LIGHT if scheme == "light" else _B_CO2
        return _PI_DOMAIN.copy(), _A_DOMAIN.copy(), B.copy()
    if strategy == "B":
        return random_params(seed)
    raise ValueError("strategy must be 'A' or 'B'")


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def validate_params(pi, A, B, name="params", tol=1e-9):
    """Return list of (check, passed) tuples; does not raise."""
    pi, A, B = (np.asarray(x, dtype=float) for x in (pi, A, B))
    allp = np.concatenate([pi.ravel(), A.ravel(), B.ravel()])
    return [
        (f"{name}: pi shape == ({N_STATES},)", pi.shape == (N_STATES,)),
        (f"{name}: A  shape == ({N_STATES}, {N_STATES})", A.shape == (N_STATES, N_STATES)),
        (f"{name}: B  shape == ({N_STATES}, {N_SYMBOLS})", B.shape == (N_STATES, N_SYMBOLS)),
        (f"{name}: no negative probabilities", bool((allp >= 0).all())),
        (f"{name}: no probability > 1", bool((allp <= 1).all())),
        (f"{name}: sum(pi) == 1", bool(abs(pi.sum() - 1) < tol)),
        (f"{name}: every row of A sums to 1", bool(np.allclose(A.sum(axis=1), 1, atol=tol))),
        (f"{name}: every row of B sums to 1", bool(np.allclose(B.sum(axis=1), 1, atol=tol))),
        (f"{name}: all entries finite", bool(np.isfinite(allp).all())),
    ]


def assert_valid_params(pi, A, B, name="params"):
    """Raise ValueError listing every failed check (handy to call after re-estimation)."""
    bad = [c for c, ok in validate_params(pi, A, B, name) if not ok]
    if bad:
        raise ValueError("invalid HMM parameters: " + "; ".join(bad))


def validate_observations(obs, n_symbols=N_SYMBOLS, name="obs"):
    """
    Check an observation sequence (e.g. M1's obs_*.npy): 1-D, non-empty, integer
    dtype, values in {0, ..., M-1}. Returns the array. Raises ValueError otherwise.
    Does not touch labels and does not re-implement M1's discretization.
    """
    obs = np.asarray(obs)
    if obs.ndim != 1 or obs.size == 0:
        raise ValueError(f"{name}: expected non-empty 1-D array, got shape {obs.shape}")
    if not np.issubdtype(obs.dtype, np.integer):
        raise ValueError(f"{name}: expected integer symbols, got dtype {obs.dtype}")
    if obs.min() < 0 or obs.max() >= n_symbols:
        raise ValueError(f"{name}: symbols must lie in 0..{n_symbols - 1}, "
                         f"found range {obs.min()}..{obs.max()}")
    return obs


def save_params(path=None):
    """Save every parameter set under its project-wide name (for non-Python reuse).
    Default location is next to this module, not the current working directory."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m2_params.npz")
    np.savez(path, pi_A=pi_A, A_A=A_A, B_A=B_A,
             pi_A_co2=pi_A_co2, A_A_co2=A_A_co2, B_A_co2=B_A_co2,
             pi_B=pi_B, A_B=A_B, B_B=B_B, seed=DEFAULT_SEED)
    return path


def _fmt(M):
    return np.array2string(np.asarray(M), precision=4, suppress_small=True)


if __name__ == "__main__":
    print("HMM structure: N =", N_STATES, "states, M =", N_SYMBOLS, "symbols")
    print("States:", STATE_NAMES)
    for s, m in OBS_SCHEMES.items():
        print(f"Symbols [{s}]:", m)

    sets = {
        "Strategy A (domain, Light)": (pi_A, A_A, B_A),
        "Strategy A (domain, CO2)": (pi_A_co2, A_A_co2, B_A_co2),
        f"Strategy B (Dirichlet, seed={DEFAULT_SEED})": (pi_B, A_B, B_B),
    }
    for nm, (p, a, b) in sets.items():
        print(f"\n=== {nm} ===\npi =\n{_fmt(p)}\nA =\n{_fmt(a)}\nB =\n{_fmt(b)}")

    print("\n=== Validation ===")
    all_ok = True
    for nm, (p, a, b) in sets.items():
        for check, ok in validate_params(p, a, b, nm):
            all_ok &= ok
            print(("PASS  " if ok else "FAIL  ") + check)

    # Reproducibility of Strategy B
    r1, r2 = random_params(DEFAULT_SEED), random_params(DEFAULT_SEED)
    same = all(np.array_equal(x, y) for x, y in zip(r1, r2))
    same_mod = all(np.array_equal(x, y) for x, y in zip(r1, (pi_B, A_B, B_B)))
    diff = not all(np.array_equal(x, y) for x, y in zip(r1, random_params(DEFAULT_SEED + 1)))
    for check, ok in [("Strategy B: same seed -> identical (pi, A, B)", same),
                      ("Strategy B: module-level pi_B/A_B/B_B match seed draw", same_mod),
                      ("Strategy B: different seed -> different draw", diff)]:
        all_ok &= ok
        print(("PASS  " if ok else "FAIL  ") + check)

    # get_params returns copies
    p, _, _ = get_params("A", scheme="light"); p[0] = 0.0
    ok = bool(np.isclose(pi_A.sum(), 1.0)) and pi_A[0] > 0
    all_ok &= ok
    print(("PASS  " if ok else "FAIL  ") + "get_params returns copies (module constants intact)")

    # Strategy A cannot be requested without an explicit scheme
    try:
        get_params("A"); ok = False
    except ValueError:
        ok = True
    all_ok &= ok
    print(("PASS  " if ok else "FAIL  ") + "get_params('A') without scheme is rejected")

    print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
    print("Saved:", os.path.basename(save_params()))
