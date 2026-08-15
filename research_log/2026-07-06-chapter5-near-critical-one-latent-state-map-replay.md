# Chapter 5 Near-Critical One-Latent State-Map Replay

## Question

The previous near-critical replay showed that the pressure-active cloud target
is effectively one-dimensional if the normalized molecular coefficient is used
as a latent coordinate:

```text
z = (k_N - min k_N) / (max k_N - min k_N).
```

That still leaves `z` as a fitted internal coordinate. This note tests whether
`z` can be predicted from the near-critical state itself.

## State Map

Use the distance from the `P_2` instability as the state control:

```text
epsilon = d_rho / d_rho_crit - 1.
```

Fit:

```text
z(epsilon) = z_0 + z_1 (epsilon - epsilon_bar)
           + z_2 (epsilon - epsilon_bar)^2.
```

Then replay:

```text
epsilon -> z(epsilon) -> a_N(z), k_N(z), omega_N(z)
```

through `chapter5_coexistence_phase_state(...)` and
`chapter5_in_coexistence_residual(...)`.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_one_latent_state_map_replay.py
```

## Output

```text
chapter5_near_critical_one_latent_state_map_replay
control_name=reduced_distance
control_origin=0.00925
latent_intercept=0.403434637616
latent_slope=55.5695737784
latent_curvature=-7.23057265681
max_latent_error=0.000336327834222
max_replayed_residual=2.83234051324e-07
within_tolerance=True

reduced_distance  target_latent  predicted_latent  latent_error       replayed_pressure   replayed_mu       max_replayed
0.002             0              0.000175170747026 0.000175170747026  2.09717702759e-07  6.91019437227e-08  2.09717702759e-07
0.005             0.167469674673 0.167133346839    0.000336327834222 -6.30447605232e-08 1.32688207088e-07  1.32688207088e-07
0.01              0.444918566345 0.445107750752    0.000189184406787 -2.83234051324e-07 7.46488382219e-08  2.83234051324e-07
0.02              1              0.999971972681    2.80273194965e-05  1.36561107311e-07  1.10625748562e-08  1.36561107311e-07
```

## Interpretation

The state map is good enough to preserve the near-critical cloud target:

```text
max latent-coordinate error = 3.36e-4
max ledger residual         = 2.83e-7
```

The fitted curvature is negative:

```text
d^2 z / d epsilon^2 < 0.
```

So in this window the reservoir coordinate grows with distance from the
`P_2` instability, but sublinearly. Combining with the previous one-latent
coefficient replay gives the mechanism target:

```text
epsilon increases
  -> z increases sublinearly
  -> k_N becomes less negative
  -> omega_N decreases slightly
  -> a_N stays nearly fixed.
```

## Consequence

The Chapter 5 near-critical closure has now been reduced to a predictive
state-map target rather than a free coefficient list. A microscopic solvent,
salt, counterion, or crowding model should produce a reservoir stationarity
equation whose solution has the same sign pattern and sublinear growth.
