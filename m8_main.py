"""
P2-M8 main: Viterbi decoding + ground-truth evaluation on the team's Light-scheme
observations (M1) using the best model from M6/M7.
"""

import numpy as np

from m2_initialization import get_params
from m6_train import train_baum_welch
from m8_viterbi import (
    viterbi_log,
    evaluate_viterbi,
    align_states,
    plot_decoding,
)


def main():
    obs_train = np.load("obs_train.npy")
    tests = [
        ("datatest.csv", np.load("obs_test1.npy"), np.load("labels_test1.npy")),
        ("datatest2.csv", np.load("obs_test2.npy"), np.load("labels_test2.npy")),
    ]

    models = {}
    for name, kw in (("A", {"scheme": "light"}), ("B", {"seed": 42})):
        pi0, P0, E0 = get_params(name, **kw)
        models[name] = train_baum_welch(obs_train, P0, E0, pi0, tol=1e-4, max_iter=100)
        print(f"Init {name}: final ll = {models[name]['final_ll']:.3f}, iterations = {models[name]['n_iters']}")

    best = max(models, key=lambda k: models[k]["final_ll"])
    P, E, pi = models[best]["P"], models[best]["E"], models[best]["pi"]
    print(f"Best model = Init {best}\nP=\n{np.round(P, 4)}\nE=\n{np.round(E, 4)}\npi={np.round(pi, 4)}")

    occ = int(np.argmax(E[:, 2]))
    mapping = [0, 0]
    mapping[occ] = 1
    mapping[1 - occ] = 0
    print(f"Hidden state {occ} -> Occupied, state {1 - occ} -> Unoccupied (from E, no labels used)")

    for i, (name, obs, y) in enumerate(tests, 1):
        mapped, _, _ = evaluate_viterbi(obs, y, P, E, pi, name, mapping=mapping)
        path, _ = viterbi_log(obs, P, E, pi)
        _, m_best = align_states(path, y, 2)
        print(f"  (check) best label permutation would be {m_best}")
        plot_decoding(y, mapped, f"{name}: true occupancy vs Viterbi", f"viterbi_test{i}.png")


if __name__ == "__main__":
    main()
