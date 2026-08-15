# Chapter 5 Near-Critical Reservoir Stationarity Replay

## Question

The previous state map showed that a quadratic empirical function

```text
epsilon -> z
```

can predict the one-latent reservoir coordinate well enough to replay the
near-critical pressure-active cloud target.

This note replaces that empirical map with a minimal stationarity equation:

```text
x = z - gamma z(1 - z),
```

where

```text
x = (epsilon - epsilon_min) / (epsilon_max - epsilon_min).
```

This can be read as the Euler-Lagrange equation of a simple reservoir free
energy with a weak nonlinear self-response.

## Implementation

Added:

```text
diagnose_chapter5_near_critical_reservoir_stationarity_replay(...)
```

The diagnostic:

1. starts from the one-latent pressure-active replay;
2. normalizes the near-critical distance to `x in [0, 1]`;
3. fits the single nonlinearity parameter `gamma`;
4. solves `x = z - gamma z(1-z)` by bisection;
5. replays `z -> a_N(z), k_N(z), omega_N(z)` through the Chapter 5
   coexistence phase-state ledger.

No SciPy dependency is introduced.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_reservoir_stationarity_replay.py
```

## Output

```text
chapter5_near_critical_reservoir_stationarity_replay
stationarity_model=x = z - gamma z(1-z)
gamma=0.00330691995246
control_min=0.002
control_max=0.02
max_latent_error=0.000342699466897
max_stationarity_residual=5.55111512313e-17
max_replayed_residual=2.72113215516e-07
within_tolerance=True

normalized_control  target_latent  predicted_latent  latent_error       stationarity_residual  replayed_pressure   replayed_mu       max_replayed
0                   0              0                 0                  0                      1.97028102278e-07  1.13189457807e-11 1.97028102278e-07
0.166666666667      0.167469674673 0.167126975206    0.000342699466897  0                     -6.35063344134e-08 1.35202121498e-07  1.35202121498e-07
0.444444444444      0.444918566345 0.445261265812    0.000342699466897 -5.55111512313e-17    -2.72113215516e-07 1.35217888442e-07  2.72113215516e-07
1                   1              1                 0                  0                      1.38591442322e-07  4.45510295322e-12 1.38591442322e-07
```

## Interpretation

The stationarity form keeps the full ledger residual below the same target
scale:

```text
max replay residual = 2.72e-7.
```

The fitted nonlinearity is small and positive:

```text
gamma = 0.0033069.
```

Because the equation is

```text
x = z - gamma z(1 - z),
```

positive `gamma` makes `z` slightly larger than the normalized thermodynamic
drive `x` inside the interval. This captures the observed mild sublinear
state-map curvature while keeping the endpoints fixed.

## Consequence

The near-critical Chapter 5 solvent/counterion/crowding target can now be
phrased as a reservoir stationarity condition, not only as a fitted trend:

```text
drive x(epsilon)
  -> reservoir stationarity x = z - gamma z(1-z)
  -> a_N(z), k_N(z), omega_N(z)
  -> F -> mu_l, Pi closure.
```

The next physical derivation should identify a microscopic reservoir free
energy whose stationarity derivative has this weak positive nonlinear
self-response and whose coefficient derivatives produce the already measured
`a_N`, `k_N`, and `omega_N` signs.
