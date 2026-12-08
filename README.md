# Project 2: Learning HMM Parameters with Baum-Welch (Room Occupancy)

Discrete 2-state Hidden Markov Model trained from scratch with scaled Baum-Welch on the UCI Room Occupancy Detection dataset (`datatraining.csv`, `datatest.csv`, `datatest2.csv`), evaluated with Viterbi decoding.

## Structure
- `m1_obs.py`: Load CSVs and discretize `Light` (Lux) into `Dark` (0), `Dim` (1), `Bright` (2).
- `m2_initialization.py`: Strategy A (domain-informed) and Strategy B (random Dirichlet) initializations and validation.
- `m3_forward.py`, `m4_backward.py`: Scaled Forward and Backward algorithms.
- `m5_baum_welch_step.py`, `m6_train.py`: $\gamma$, $\xi$, EM re-estimation, and convergence loop.
- `m7_multi_init_comparison.py`: Strategy A vs. Strategy B comparison and 40-seed random restart sweep (`17/40` reach `-2011.6331`).
- `m8_viterbi.py`, `m8_main.py`: Log-space Viterbi decoding and test evaluation.
- `Project 2.ipynb`: Executive notebook running the full pipeline.
- `Project2_Report.pdf`: Written project report.

## Quick Run
```bash
python3 -m unittest discover -s . -p "test_m*.py"
python3 m8_main.py
```
