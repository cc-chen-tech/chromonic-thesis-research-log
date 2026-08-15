# Chapter 5 Near-Critical Salt-Activity Map

## Question

The previous near-critical reservoir potential introduced an abstract latent
coordinate `z`. This note checks the smallest physical embedding:

```text
I(z) = I_min (I_max / I_min)^z,
z(I) = log(I / I_min) / log(I_max / I_min).
```

Here `I` is a salt activity scale. The calculation uses `I_min = 1` and
`I_max = 100` in arbitrary activity units.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_salt_activity_map.py
```

## Output

```text
chapter5_near_critical_salt_activity_map
map_name=log_salt_activity
salt_activity_min=1
salt_activity_max=100
max_reconstructed_latent_error=0
max_replayed_residual=2.72113215516e-07
within_tolerance=True

normalized_control  latent          salt_activity   reconstructed_latent  latent_error  replayed_pressure   replayed_mu       max_replayed
0                   0               1               0                     0             1.97028102278e-07  1.13189457807e-11  1.97028102278e-07
0.166666666667      0.167126975206  2.15900650283   0.167126975206        0            -6.35063344134e-08  1.35202121498e-07  1.35202121498e-07
0.444444444444      0.445261265812  7.77181638695   0.445261265812        0            -2.72113215516e-07  1.35217888442e-07  2.72113215516e-07
1                   1               100             1                     0             1.38591442322e-07  4.45510295322e-12  1.38591442322e-07
```

## Interpretation

The logarithmic salt-activity map exactly reconstructs the stationarity
coordinate `z` and therefore preserves the near-critical replay ledger:

```text
salt activity -> z -> a_N(z), k_N(z), omega_N(z) -> coexistence residual.
```

This does not prove that salt is the microscopic mechanism. It only gives a
finite, monotone physical coordinate that can host the already-derived
reservoir stationarity and pressure-active closure.

## Consequence

The near-critical Chapter 5 closure now has one explicit candidate control
axis:

```text
log salt activity
  -> stable reservoir coordinate z
  -> pressure-active nematic correction
  -> I-N coexistence residual below 3e-7.
```

The next theoretical step is to compare the required signs and slopes against
an actual screened-electrostatic, counterion-binding, or crowding free-energy
derivation. This map is a coordinate bridge, not yet a microscopic proof.
