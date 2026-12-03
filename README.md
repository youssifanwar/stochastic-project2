# stochastic-project2

# M2: Model Design and Parameter Initialization (R2, R3)

Code: `m2_initialization.py` · Validation log: `m2_validation_output.txt` · Unit tests: `test_m2_initialization.py` (log: `m2_test_output.txt`) · Saved parameters: `m2_params.npz`

> Note: the official project guide document was not in the uploaded zip. The CO2 category definitions and the names π, A, B below come from the task description that quotes it. Please check the notation and any required variable names against the guide itself.

## 1. HMM structure and state definitions

The model is λ = (π, A, B) with **N = 2** hidden states:

| State | Meaning    |
| ----- | ---------- |
| 0     | Unoccupied |
| 1     | Occupied   |

## 2. Observation symbol definitions (M = 3)

| Symbol | Official guide (CO2)             | M1's current files (Light) |
| ------ | -------------------------------- | -------------------------- |
| 0      | Low: CO2 ≤ 442.7 ppm            | Dark: Light = 0            |
| 1      | Medium: 442.7 < CO2 ≤ 484.6 ppm | Dim: 0 < Light ≤ 300      |
| 2      | High: CO2 > 484.6 ppm            | Bright: Light > 300        |

The dimensions (N = 2, M = 3) are identical in both schemes. Only the meaning of the columns of B changes, and therefore the numbers in the domain-informed B.

## 3. The parameters π, A, B

- **π** (shape `(2,)`): π_i = P(S₀ = i).
- **A** (shape `(2, 2)`): A_ij = P(S_{t+1} = j | S_t = i). Rows are the current state and columns the next state.
- **B** (shape `(2, 3)`): B_ij = P(O_t = j | S_t = i). Rows are hidden states and columns are observation symbols.

Names are the same across the project: `pi`, `A`, `B`, with suffixes `_A` / `_B` for the strategy (and `_co2` for the CO2 variant of Strategy A).

## 4. Strategy A – domain-informed initialization

| Parameter         | Value            | Reasoning                                                                                                                                                                                                               |
| ----------------- | ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A                 | [[0.99, 0.01], [0.02, 0.98]]                 | Occupancy persists. At the roughly 1-minute sampling interval, the mean stay is about 100 samples when unoccupied and about 50 when occupied. Off-diagonals stay above 0 so Baum-Welch can still learn switching.       |
| π                | [0.6667, 0.3333] | The stationary distribution of A (π = πA). The starting state is unknown and labels must not be used, so the long-run fraction of time in each state is used.                                                         |
| B (Light)         | [[0.75, 0.15, 0.10], [0.10, 0.20, 0.70]]                 | Empty rooms are mostly dark, but daylight or lights left on make Dim/Bright possible. Occupied rooms are mostly bright, but blinds, a single lamp or screen-only work give Dim/Dark. Light is informative, not perfect. |
| B (CO2, official) | [[0.60, 0.30, 0.10], [0.10, 0.25, 0.65]]                 | Occupants raise CO2, so occupied → High and unoccupied → Low are most likely. CO2 lags because of ventilation, so Medium has real mass and the off-diagonal cells are non-negligible.                                 |

These values are assumptions, not estimates from data. They are only starting points for Baum-Welch.

Sanity check without labels: the symbol frequencies implied by π and B (πB) are [0.533, 0.167, 0.300] for Light, against observed train frequencies [0.634, 0.126, 0.240]. For CO2 the implied [0.433, 0.283, 0.283] compares with [0.334, 0.333, 0.333] on train. The match is only rough, and the test files differ more. This checks the overall plausibility of B, not its conditional rows (which cannot be checked without labels). The values were not tuned to these frequencies.

## 5. Strategy B – random initialization

`random_params(seed=42)` draws π and each row of A and B from `np.random.default_rng(seed).dirichlet(1, …, 1)`, which is uniform over the probability simplex. Rows are non-negative and sum to 1 by construction. A fresh generator is created per call, so results do not depend on import order. The draw order is π, then A, then B. For seed 42:

- π_B = [0.5072, 0.4928]
- A_B = [[0.8950, 0.1050], [0.0562, 0.9438]]
- B_B = [[0.3056, 0.6772, 0.0172], [0.4744, 0.0319, 0.4937]]

The random draw carries no state semantics. After Baum-Welch the learned state 0 and state 1 may be swapped relative to Unoccupied/Occupied (label switching). That has to be handled when comparing to labels, which is an M3 and later concern. No claim is made here about which strategy performs better. That needs evaluation.

## 6. Validation results

Run: `python m2_initialization.py` (full log in `m2_validation_output.txt`). All 32 checks in the log passed (27 structural checks across the three parameter sets, Strategy A (Light), Strategy A (CO2) and Strategy B, plus 5 reproducibility/API checks). In addition, `python test_m2_initialization.py` runs 14 unit tests, all passing (`m2_test_output.txt`).

- Shapes are (2,), (2,2), (2,3).
- There are no negative values and none above 1.
- Σπ = 1, and every row of A and B sums to 1.
- All entries are finite.
- Strategy B with the same seed gives identical output, and a different seed gives a different draw.
- `get_params` returns copies, so the module-level constants stay intact.

## 7. How M3 reuses the parameters

Put `m2_initialization.py` in the same folder, then:

```python
import numpy as np
from m2_initialization import get_params, N_STATES, N_SYMBOLS

obs = np.load("obs_train.npy")                 # M1 output (see section 8)
pi, A, B = get_params("A", scheme="light")     # domain-informed, Light symbols (M1's current files)
# pi, A, B = get_params("A", scheme="co2")     # domain-informed, official CO2 symbols
# pi, A, B = get_params("B", seed=42)          # random Dirichlet (numbers independent of scheme)
```

For Strategy A the `scheme` argument is required on purpose: B differs between schemes and silently pairing the wrong B with the wrong observation files would be an error. Alternatively `from m2_initialization import pi_A, A_A, B_A, pi_B, A_B, B_B` (plus `pi_A_co2`, `A_A_co2`, `B_A_co2`; `pi_A_light`, `A_A_light`, `B_A_light` are aliases of `pi_A`, `A_A`, `B_A`). `validate_observations(obs)` checks an M1 sequence (1-D, integer, values 0..2). Strategy B is a single seeded draw. For several random restarts, call `random_params(seed)` with different seeds. `get_params` returns fresh float64 copies, so Baum-Welch can update them without altering the originals. `validate_params(pi, A, B)` can be reused after each re-estimation step.

## M1 Dependencies and Required Notes

**What M1 completed.**

- `m1_obs.py` reads `datatraining.csv`, `datatest.csv` and `datatest2.csv`, and sorts each by `date`.
- It discretizes **Light** into 3 symbols (Dark / Dim / Bright), using the thresholds 0 and 300 for all three files.
- It saves `obs_{train,test1,test2}.npy` and the occupancy labels `labels_{train,test1,test2}.npy`.

I re-ran the thresholds on the CSVs and they reproduce M1's saved `obs_*.npy` exactly. Sorting is consistent, there are no missing values or duplicate timestamps, and the sampling interval is about 60 s.

**M1 files M2 uses.** None are modified. M2 uses only the observation dimension (M = 3) and the symbol meanings. M2 does **not** read `labels_*.npy`. Those are for evaluation only.

**Does the current representation satisfy the official requirements? No.** The guide defines observations from **CO2** (442.7 / 484.6 ppm). M1 used **Light**. Light-based sequences must not be described as CO2-based. Consequences:

1. The meaning of each symbol, and therefore B, differs (see section 4). M2 provides both versions.
2. Results from Light-based observations are not comparable to what the guide asks for. A correction by M1 is needed for the official deliverable, unless the instructor or team has explicitly approved Light as a substitute.
3. Symbol counts under each scheme differ a lot (computed from the CSVs, without labels):

| File  | Light symbols (0/1/2) | CO2 symbols with guide thresholds (0/1/2) |
| ----- | --------------------- | ----------------------------------------- |
| train | 5160 / 1029 / 1954    | 2718 / 2713 / 2712                        |
| test1 | 1615 / 24 / 1026      | 319 / 584 / 1762                          |
| test2 | 5997 / 1589 / 2166    | 0 / 0 / 9752                              |

4. **Warning for the CO2 version:** the guide's cut-offs 442.7 and 484.6 are essentially the 1/3 and 2/3 quantiles of the *training* CO2 (I get 442.67 and 484.50), so they split the training file into near-equal thirds. In `datatest2.csv` every CO2 reading is above 484.6, so the whole sequence becomes symbol 2 (High) and carries no information. Please ask the instructor or check the guide whether the thresholds are meant to be fixed from training, or whether something else is intended for the test sets. M2's parameters are unaffected, but the results of later milestones on `test2` will be.

**M1 history (from git).** M1's first commit (`82b9ee9`) generated CO2 observations with cut-offs `quantile(0.33)` and `quantile(0.67)` of the training file (442.5 and 487.0 ppm), not the guide's 442.7 / 484.6, so that version also differs slightly from the guide. The later commit (`6d04060`) replaced it with Light. In that earlier CO2 version `datatest2` was already almost entirely "High" (9720 of 9752), which may be why M1 switched, but that is my guess and M1 should confirm.

**Changes or confirmations required from M1.**

- Confirm whether the Light-based approach was intentional and approved.
- If not, add a CO2 version using the guide's exact cut-offs (not `quantile(0.33/0.67)`), for example (without removing the Light one):

```python
def make_symbols_co2(values):
    return np.digitize(values, [442.7, 484.6], right=True)   # 0=Low, 1=Medium, 2=High
```

  Save the results under distinct names (for example `obs_co2_train.npy`) so nothing is overwritten.

- Tell M3 which observation files and which `scheme` (`"light"` or `"co2"`) to use.
- M1's README is only a title line. It should document the observation scheme.

---


# M3: Forward Algorithm with Scaling (R4)

**Code:** `m3_forward.py` · **Unit tests:** `test_m3_forward.py` (14/14 passed)

## 1. Method

The Forward algorithm computes the probability of an observation sequence under a discrete HMM. After each observation, the scaled row `alpha[t]` gives the distribution of the current hidden state given the observations through time `t`. M3 reads M1's saved Light observations and uses `get_params` from M2 for the initial distribution and matrices. Here `P` is the transition matrix (`A` in the M2 section above) and `E` is the emission matrix (`B`).

`forward_scaled(obs, P, E, pi)` returns `(alpha, c, log_likelihood)`. For a sequence of length `T` with `N` hidden states, `alpha` has shape `(T, N)`, `c` has shape `(T,)`, and `log_likelihood` is a scalar.

1. Initialize the unnormalized first row: `u[0] = pi * E[:, obs[0]]`.
2. At later steps: `u[t] = (alpha[t - 1] @ P) * E[:, obs[t]]`.
3. At every step, save the reciprocal scale `c[t] = 1.0 / u[t].sum()` and normalize with `alpha[t] = u[t] * c[t]`.

The unscaled Forward values can underflow to zero as successive probabilities are multiplied. Normalizing each row keeps its sum at 1. The original sequence likelihood is the product of `1 / c[t]` across all steps, so the stable log-likelihood is `-np.sum(np.log(c))`.

## 2. Results on the M1 observations

The table shows initial-model log-likelihoods from the existing Light-based arrays. Each dataset was scored separately with fixed parameters.

| Dataset | Observations | Strategy A (Light) | Strategy B (seed 42) |
| ------- | -----------: | -----------------: | -------------------: |
| `obs_train.npy` | 8143 | -3990.545731 | -6167.645121 |
| `obs_test1.npy` | 2665 | -922.593071 | -2086.674135 |
| `obs_test2.npy` | 9752 | -5237.169351 | -7344.640698 |

All outputs were finite in all six runs, and the maximum deviation of any `alpha` row sum from 1 was `2.220e-16`. The 14 M3 tests cover a hand calculation, exhaustive state-path enumeration, an independent unscaled reference, long-sequence stability, invalid inputs, and integration with M1 and M2.

## 3. Reuse in M4 and M5

Pass the same `obs`, `P`, `E`, and M3 scaling vector to `backward_scaled(obs, P, E, c)`. M4's convention gives `sum(alpha[t] * beta[t]) == c[t]` within floating-point precision. M5 combines the Forward and Backward arrays to compute `gamma` and `xi` and re-estimate the HMM parameters. To use the published implementations together, pass `forward_fn=forward_scaled` and `backward_fn=backward_scaled` to `baum_welch_step`.

## How to run (from the repository root)

```bash
python -B m3_forward.py
python -B -m unittest -v test_m3_forward
```

---

# M4: Backward Algorithm with Scaling (R4)

**Code:** `m4_backward.py` · **Unit tests:** `test_m4_backward.py` (5/5 passed) · **Figure:** `figures/m4/fig1_scaled_vs_unscaled_beta.png`

## Files

| File                    | Purpose                                                                                                                                                               |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `m4_backward.py`      | Computes the scaled backward variables `beta` from scratch in NumPy, reusing M3's scaling vector `c`                                                              |
| `test_m4_backward.py` | 5 tests verifying `beta` against an unscaled brute-force backward pass, the two scaling identities, exact posterior match, and no underflow on a 5000-step sequence |

## 1. Method

`backward_scaled(obs, P, E, c)` implements the guide's scaled backward recursion, using the **same scaling vector `c`** returned by M3's `forward_scaled` (`c[t] = 1 / alpha[t].sum()`):

1. Initialize the last step: `beta[T-1] = np.ones(N) * c[T-1]`.
2. Loop backwards `t = T-2..0`: `beta[t] = P @ (E[:, obs[t+1]] * beta[t+1])`.
3. Rescale each step: `beta[t] *= c[t]`.

With M3's convention this gives `beta_hat[t] = beta_unscaled[t] * prod_{s=t..T-1} c[s]`, which pairs with the scaled forward pass so that M5's posteriors come out exactly:

- `alpha_hat[t] · beta_hat[t] == c[t]` for every `t`,
- `gamma[t] = alpha_hat[t] * beta_hat[t] / c[t]` sums to 1 for every `t`.

**Integration with M5/M7.** The signature `backward_scaled(obs, P, E, c) -> beta` is exactly what `baum_welch_step` expects as `backward_fn`, and identical to M5's internal fallback, so M5 and M7 pick it up unchanged once M3's `forward_scaled(obs, P, E, pi) -> (alpha, c, log_lik)` is merged (`m3_forward.py` is not in the repo yet; the demo falls back to the identical test helper, the same pattern M5 uses).

## 2. Results (demo on `datatraining.csv`, T = 8143)

CO2 discretized into 3 symbols with the guide's fixed training thresholds (442.7 / 484.6 ppm, `np.digitize(..., right=True)` — note M1's current `obs_*.npy` are Light-based, so the demo rebuilds the official CO2 sequence from the CSV), N = 2 hidden states, M2's Strategy A CO2 parameters (`get_params("A", scheme="co2")`):

| Check                             | Result                                                                 |
| --------------------------------- | ---------------------------------------------------------------------- |
| log P(observations \| model)      | -5953.9750                                                             |
| scaled beta range over 8143 steps | [0.019, 63.252] — no underflow                                        |
| max \|alpha·beta − c\|          | 3.1e-13                                                                |
| max \|gamma row sum − 1\|        | 4.1e-14                                                                |
| unscaled beta                     | exactly 0 for the first 7332 of 8143 steps (only the last 811 survive) |

## 3. Interpretation

Each recursion step multiplies by another emission probability (< 1), so the unscaled backward variables shrink exponentially and hit the double-precision floor within a few hundred steps of the end, becoming exactly 0 for 90% of the training sequence — useless for training. Reusing M3's scaling vector keeps beta O(1) while preserving the exact posteriors: dividing `alpha_hat * beta_hat` by `c[t]` recovers the true `P(state_t | observations)`, which is what M5 needs for the γ/ξ re-estimation step.

## How to run (from the repository root)

```bash
python test_m4_backward.py   # 5 checks: brute-force match, identities, no underflow
python m4_backward.py        # demo on datatraining.csv + saves the figure
```

![Scaled vs unscaled backward variables](figures/m4/fig1_scaled_vs_unscaled_beta.png)

# M5: γ, ξ Computation & Baum-Welch Re-estimation Step (R4)

**Code:** `m5_baum_welch_step.py` · **Unit tests:** `test_m5_baum_welch_step.py` (5/5 passed)

## Files

| File                           | Purpose                                                                                                                                                                                    |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `m5_baum_welch_step.py`      | Computes state posteriors `gamma`, transition posteriors `xi`, and one full EM parameter re-estimation step (`baum_welch_step`) from scratch in NumPy                                |
| `test_m5_baum_welch_step.py` | 5 unit tests (`unittest`) verifying `gamma`/`xi` consistency, scaling invariance, input immutability, and monotonic log-likelihood increase over 5 iterations for Strategies A and B |

## How to run (from the repository root)

```bash
python m5_baum_welch_step.py
python -m unittest test_m5_baum_welch_step -v
```

# M6: Convergence Loop & Log-Likelihood Plot (R5, R6)

**Code:** `m6_train.py` · **Unit tests:** `test_m6_train.py` (7/7 passed) · **Log:** `m6_output.txt` · **Figures:** `figures/m6/`

## Files

| File | Purpose |
| ---- | ------- |
| `m6_train.py` | `train_baum_welch(...)`: repeats M5's `baum_welch_step` until convergence, checks monotonicity, plots the convergence curve and interprets the learned states |
| `test_m6_train.py` | 7 unit tests: monotonic increase for Strategies A and B, improvement over the initial model, valid learned parameters, stopping rules, inputs not mutated, structure recovered on synthetic data, M7 interface |
| `figures/m6/fig_convergence_*.png` | Log-likelihood vs. iteration (left) and gain per iteration on a log scale (right) |

## 1. Method

`train_baum_welch(obs, P_init, E_init, pi_init, tol=1e-4, max_iter=100)` calls `baum_welch_step` from M5, with M3's `forward_scaled` and M4's `backward_scaled` as the forward and backward functions, so one iteration is one E-step plus M-step.

**Stopping criterion (R5):** stop when `|ll_k - ll_(k-1)| < 1e-4`, or after `max_iter = 100` iterations, whichever comes first. The result records which of the two happened (`converged`, `stop_reason`).

**Log-likelihood bookkeeping:** `baum_welch_step` returns the log-likelihood of the *old* parameters together with the *new* ones. After the last update, M6 scores the final parameters once more, so `log_likelihoods[-1]` and `final_ll` belong to the returned model. `log_likelihoods[0]` is the initial model (iteration 0), and `n_iters` is the number of updates.

**Monotonicity:** EM never decreases the likelihood. `check_monotonic` verifies this at every iteration, with 1e-8 slack for floating point. It held in every run.

**Return value (compatible with M7's `train_fn`):** dict with `P`, `E`, `pi`, `log_likelihoods`, `final_ll`, `n_iters`, `converged`, `monotonic`, `stop_reason`. M7 can use it directly:
`compare_initializations(obs, train_fn=train_baum_welch)`.

**Identifying the states:** Baum–Welch state numbers are arbitrary (label switching). `identify_states` calls the state with the higher probability of the top symbol (Bright light or High CO2) **Occupied**. If the two states differ by less than 0.6 in that probability, a warning is printed, because the naming is then unreliable.

## 2. Results on `datatraining.csv` (T = 8143, tol = 1e-4)

| Observations | Init | Iterations | Final log-likelihood | Monotonic |
| ------------ | ---- | ---------: | -------------------: | --------- |
| Light (M1's `obs_train.npy`) | A (domain) | 6 | -2011.63 | yes |
| Light | B (seed 42) | 7 | -4373.80 | yes |
| CO2 (guide thresholds 442.7 / 484.6) | A (domain) | 8 | -3902.15 | yes |
| CO2 | B (seed 42) | 17 | -5156.41 | yes |

Learned parameters, CO2 scheme, Init A:

- P = [[0.9991, 0.0009], [0.0018, 0.9982]]
- E (Low, Medium, High) = [[0.5009, 0.4987, 0.0004], [0.0000, 0.0027, 0.9973]]
- π ≈ [0, 1]

## 3. Interpretation of the learned states (R6)

- **State 0 = Unoccupied.** It emits Low or Medium CO2 and almost never High (P(High) ≈ 0.0004). With Light symbols it emits Dark with probability about 1.0.
- **State 1 = Occupied.** It emits High CO2 almost always (P(High) = 0.997). With Light symbols it emits Bright with probability 0.655 and Dim with 0.345.
- **Persistence:** both states are very sticky. In the CO2 run the mean stay is about 1105 minutes when Unoccupied and about 553 minutes when Occupied, which matches day/night and workday patterns.
- **Sanity check against the true labels** (evaluation only, never used in training; posterior decoding with the Occupied state chosen from E):

| Run | Accuracy | True occupancy inside learned state 0 / state 1 |
| --- | -------: | ----------------------------------------------- |
| CO2, Init A | 0.874 | 0.004 / 0.629 |
| Light, Init A | 0.846 | 0.000 / 0.580 |
| CO2, Init B | 0.554 | 0.007 / 0.321 |
| Light, Init B | 0.338 | 0.002 / 0.243 |

Init A learns a clean empty/occupied split. Init B converges to a worse local maximum, with lower likelihood and a weaker, less interpretable state split (the code prints a warning for it). This is the local-maximum behaviour M7 compares in R7.

## 4. Notes for the team

- **Light vs CO2:** M1's saved files discretize Light, but the guide specifies CO2. M6 was run on both. The final report should use one scheme consistently (see the M1 notes above).
- **Near-zero probabilities:** Baum–Welch drives π and some E entries to about 0. M8's log-space Viterbi must floor them, for example `np.log(x + 1e-300)`.
- **`datatest2.csv`:** every CO2 value is above 484.6, so the whole sequence becomes "High" (see the M1 notes above). M8's results on that file will be affected.

 
 ## 5. Convergence plots

**CO2 scheme (official guide thresholds)**

Init A (domain-informed):

![CO2, Init A convergence](figures/m6/fig_convergence_co2_initA.png)

Init B (random Dirichlet, seed 42):

![CO2, Init B convergence](figures/m6/fig_convergence_co2_initB.png)

**Light scheme (M1's current files)**

Init A (domain-informed):

![Light, Init A convergence](figures/m6/fig_convergence_light_initA.png)

Init B (random Dirichlet, seed 42):

![Light, Init B convergence](figures/m6/fig_convergence_light_initB.png)

In every plot the log-likelihood rises at every iteration and flattens at convergence. Init B starts lower, usually needs more iterations (17 vs 8 for CO2) and ends at a lower log-likelihood than Init A. This is the local-maximum behaviour discussed in section 3.

## How to run (from the repository root)

```bash
python m6_train.py                    # trains 4 runs, prints results, saves figures/m6/
python -m unittest test_m6_train -v   # 7 checks
```

![CO2, Init A convergence](figures/m6/fig_convergence_co2_initA.png)
