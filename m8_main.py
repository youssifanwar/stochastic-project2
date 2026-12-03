"""
P2-M8 main: Viterbi decoding + ground-truth evaluation on the team's Light-scheme
observations (M1) using the best model from M6/M7.

Put this file next to m1_obs.py outputs (obs_*.npy, labels_*.npy), m2..m7 .py
files and p2_m8_viterbi.py. If the team's m2-m6 modules are importable it uses
them (Init A and Init B, picks the higher final log-likelihood, as in M7);
otherwise it falls back to a small stand-in Baum-Welch so the file still runs.
"""
import numpy as np
from p2_m8_viterbi import (viterbi_log, evaluate_viterbi, align_states,
                           plot_decoding, confusion_matrix)

obs_train = np.load("obs_train.npy")
tests = [("datatest.csv", np.load("obs_test1.npy"), np.load("labels_test1.npy")),
         ("datatest2.csv", np.load("obs_test2.npy"), np.load("labels_test2.npy"))]


def standin_bw(obs, P, E, pi, tol=1e-4, max_iter=100):
    """Minimal scaled Baum-Welch (only used if M2-M6 are not importable)."""
    prev, lls = None, []
    for _ in range(max_iter):
        T, N = len(obs), len(pi)
        a = np.zeros((T, N)); c = np.zeros(T)
        a[0] = pi * E[:, obs[0]]; c[0] = 1 / a[0].sum(); a[0] *= c[0]
        for t in range(1, T):
            a[t] = (a[t-1] @ P) * E[:, obs[t]]; c[t] = 1 / a[t].sum(); a[t] *= c[t]
        b = np.zeros((T, N)); b[-1] = c[-1]
        for t in range(T-2, -1, -1):
            b[t] = (P @ (E[:, obs[t+1]] * b[t+1])) * c[t]
        ll = -np.log(c).sum(); lls.append(ll)
        g = a * b / c[:, None]; g /= g.sum(1, keepdims=True)
        xi = a[:-1, :, None] * P[None] * (E[:, obs[1:]].T * b[1:])[:, None, :]
        xi /= xi.sum((1, 2), keepdims=True)
        pi = g[0]; P = xi.sum(0) / g[:-1].sum(0)[:, None]
        E = np.stack([g[obs == k].sum(0) for k in range(E.shape[1])], 1) / g.sum(0)[:, None]
        if prev is not None and abs(ll - prev) < tol: break
        prev = ll
    return {"P": P, "E": E, "pi": pi, "final_ll": lls[-1], "n_iters": len(lls)}


def get_models():
    try:   # the team's real pipeline
        from m2_initialization import get_params
        from m6_train import train_baum_welch
        out = {}
        for name, kw in (("A", {"scheme": "light"}), ("B", {"seed": 42})):
            pi0, P0, E0 = get_params(name, **kw)
            out[name] = train_baum_welch(obs_train, P0, E0, pi0, tol=1e-4, max_iter=100)
        print("Using team modules m2/m6.")
        return out
    except ImportError as e:
        print(f"[fallback] team modules not found ({e}); using stand-in Baum-Welch.")
        rng = np.random.default_rng(42)
        P0 = np.array([[.9, .1], [.1, .9]]); pi0 = np.array([.5, .5])
        EA = np.array([[.5, .4, .1], [.1, .3, .6]])          # domain-informed
        EB = rng.dirichlet(np.ones(3), size=2)                # random
        PB = rng.dirichlet(np.ones(2), size=2)
        return {"A": standin_bw(obs_train, P0, EA, pi0),
                "B": standin_bw(obs_train, PB, EB, rng.dirichlet(np.ones(2)))}


models = get_models()
for k, r in models.items():
    print(f"Init {k}: final ll = {r['final_ll']:.3f}, iterations = {r['n_iters']}")
best = max(models, key=lambda k: models[k]["final_ll"])
P, E, pi = models[best]["P"], models[best]["E"], models[best]["pi"]
print(f"Best model = Init {best}\nP=\n{np.round(P,4)}\nE=\n{np.round(E,4)}\npi={np.round(pi,4)}")

# Label-free state alignment: Occupied = state emitting 'Bright' (symbol 2) most.
occ = int(np.argmax(E[:, 2])); mapping = [0, 0]; mapping[occ] = 1; mapping[1 - occ] = 0
print(f"Hidden state {occ} -> Occupied, state {1-occ} -> Unoccupied (from E, no labels used)")

for i, (name, obs, y) in enumerate(tests, 1):
    mapped, cm, _ = evaluate_viterbi(obs, y, P, E, pi, name, mapping=mapping)
    # sanity check: best possible permutation (uses labels, evaluation only)
    path, _ = viterbi_log(obs, P, E, pi)
    _, m_best = align_states(path, y, 2)
    print(f"  (check) best label permutation would be {m_best}")
    plot_decoding(y, mapped, f"{name}: true occupancy vs Viterbi", f"viterbi_test{i}.png")
