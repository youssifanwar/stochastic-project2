"""
P2-M8: Viterbi decoding & ground-truth evaluation (from scratch).
Only numpy (+ matplotlib for the optional plot). Works with ANY dataset:
just pass in discretized observation arrays (ints 0..M-1), the learned
(P, E, pi) from M6/M7, and (optionally) the true hidden labels.
"""
import itertools
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------- Viterbi
def viterbi_log(obs, P, E, pi):
    """Most likely hidden-state path, computed in log-space with backpointers.

    obs : (T,) int array of observation symbols
    P   : (N,N) transition matrix, E : (N,M) emission matrix, pi : (N,)
    returns (path (T,) int array, best_log_prob float)
    """
    obs = np.asarray(obs, dtype=int)
    T, N = len(obs), P.shape[0]
    with np.errstate(divide="ignore"):          # allow log(0) = -inf
        logP, logE, logpi = np.log(P), np.log(E), np.log(pi)

    delta = np.full((T, N), -np.inf)            # best log-prob ending in state j at t
    psi = np.zeros((T, N), dtype=int)           # backpointers

    delta[0] = logpi + logE[:, obs[0]]
    for t in range(1, T):
        # scores[i, j] = delta[t-1, i] + log P[i, j]
        scores = delta[t - 1][:, None] + logP
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = scores[psi[t], np.arange(N)] + logE[:, obs[t]]

    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(T - 2, -1, -1):              # backtrack
        path[t] = psi[t + 1, path[t + 1]]
    return path, float(delta[-1].max())


# ------------------------------------------------------------- Evaluation
def confusion_matrix(y_true, y_pred, n_classes):
    """cm[i, j] = number of samples with true class i predicted as j."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return cm


def align_states(path, y_true, n_classes):
    """Hidden state IDs are arbitrary (label switching). Try every permutation
    of state IDs and keep the one that maximises accuracy against y_true.
    Returns (mapped_path, mapping) where mapping[hidden_id] = true_label."""
    best_acc, best_map = -1.0, None
    for perm in itertools.permutations(range(n_classes)):
        mapped = np.array(perm)[path]
        acc = np.mean(mapped == y_true)
        if acc > best_acc:
            best_acc, best_map = acc, perm
    return np.array(best_map)[path], list(best_map)


def metrics_binary(cm):
    """Accuracy / precision / recall / F1 treating class 1 as 'positive'."""
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    acc = (tp + tn) / cm.sum()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return acc, prec, rec, f1


def evaluate_viterbi(obs, y_true, P, E, pi, name="test set", mapping=None):
    """Decode, align, and report. Pass `mapping` (from the first test set) to
    reuse the same state->label alignment; otherwise it is found here."""
    y_true = np.asarray(y_true, dtype=int)
    n = P.shape[0]
    path, logp = viterbi_log(obs, P, E, pi)
    if mapping is None:
        mapped, mapping = align_states(path, y_true, n)
    else:
        mapped = np.array(mapping)[path]
    cm = confusion_matrix(y_true, mapped, n)
    print(f"\n=== Viterbi on {name} (T = {len(obs)}) ===")
    print(f"log P(best path, obs) = {logp:.2f}")
    print(f"state mapping (hidden id -> true label): {mapping}")
    print("Confusion matrix (rows = true, cols = predicted):")
    print(cm)
    if n == 2:
        acc, prec, rec, f1 = metrics_binary(cm)
        print(f"accuracy={acc:.4f} precision={prec:.4f} recall={rec:.4f} F1={f1:.4f}")
    else:
        print(f"accuracy={np.trace(cm) / cm.sum():.4f}")
    return mapped, cm, mapping


def plot_decoding(y_true, mapped, title, fname, max_points=1500):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = min(max_points, len(y_true))
    fig, ax = plt.subplots(2, 1, figsize=(10, 3.5), sharex=True)
    ax[0].step(range(k), y_true[:k], where="post"); ax[0].set_ylabel("True")
    ax[1].step(range(k), mapped[:k], where="post", color="C1"); ax[1].set_ylabel("Viterbi")
    ax[1].set_xlabel("time step"); fig.suptitle(title)
    Path(fname).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)


# ------------------------------------------------------------------ Demo
if __name__ == "__main__":
    # Self-test on synthetic data. Replace with your learned P, E, pi and
    # your own discretized obs_test / true labels.
    rng = np.random.default_rng(0)
    P = np.array([[0.95, 0.05], [0.10, 0.90]])
    E = np.array([[0.70, 0.25, 0.05], [0.05, 0.25, 0.70]])
    pi = np.array([0.8, 0.2])
    T = 3000
    z = np.zeros(T, dtype=int); o = np.zeros(T, dtype=int)
    z[0] = rng.choice(2, p=pi); o[0] = rng.choice(3, p=E[z[0]])
    for t in range(1, T):
        z[t] = rng.choice(2, p=P[z[t - 1]]); o[t] = rng.choice(3, p=E[z[t]])
    mapped, cm, m = evaluate_viterbi(o, z, P, E, pi, name="synthetic")
    plot_decoding(z, mapped, "Viterbi vs truth (synthetic)", "viterbi_demo.png")
