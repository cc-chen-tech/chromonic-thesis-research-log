# Chapter 5 Landau-Seeded Two-Channel k_N Replay

## Question

The counterion-equivalent calculation showed that the logarithmic activity
slope is tiny and feasible, but the baseline `k_N` remains too large to be
explained by a pure release slope. The next mechanism target is therefore a
two-channel molecular response:

```text
k_N(a) = k_baseline + nu_eff log(a/a_min)
F_mech = k_N(a) sum_l l rho_l^N.
```

## Implementation

Added:

```text
Chapter5LandauSeededTwoChannelKNReplay
diagnose_chapter5_landau_seeded_two_channel_kN_replay(...)
scripts/check_chapter5_landau_seeded_two_channel_kN_replay.py
```

The replay splits `k_N(a)` into:

```text
baseline channel:  k_baseline sum_l l rho_l^N
release channel:   nu_eff log(a/a_min) sum_l l rho_l^N
```

and checks both channels through the low-order Chapter 5 coexistence residual.

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_two_channel_kN_replay.py
```

## Output

```text
chapter5_landau_seeded_two_channel_kN_replay
replay_kind=baseline_plus_counterion_release_kN_replay
baseline_nematic_linear_shift=3.49165894167e-06
effective_released_counterions_per_monomer=1.41149987654e-07
max_replayed_residual=2.69269051365e-11
max_pressure_residual=2.6645352591e-15
max_baseline_channel_pressure=1.69406589451e-21
max_release_channel_pressure=6.61744490042e-24

reduced_distance  activity       baseline_k_N       release_k_N        total_k_N          max_residual
0.002             1              3.49165894167e-06  0                  3.49165894167e-06  4.58741036694e-13
0.005             1.12465968548  3.49165894167e-06  1.65823694449e-08  3.50824131111e-06  2.69269051365e-11
0.01              1.96668435053  3.49165894167e-06  9.54666606218e-08  3.58712560229e-06  1.24250880851e-12
0.02              100            3.49165894167e-06  6.50019714896e-07  4.14167865656e-06  3.33750225807e-14
```

## Interpretation

The required response decomposes into a dominant baseline plus a small
counterion-release correction:

```text
k_baseline = 3.49165894167e-06
nu_eff     = 1.41149987654e-07 counterions / monomer
```

Both channels are pressure-neutral at the low-order `F -> mu_l, Pi` level.
The maximum replay residual remains `2.69e-11`, while the individual pressure
contributions of the baseline and release channels are below `1e-20`.

This is now a more honest mechanism statement:

```text
counterion release can explain the activity slope;
another molecular/standard-state channel must explain the baseline.
```

## Next Step

Promote this two-channel form to the full derivative-contribution ledger:

```text
baseline molecular channel
counterion-release molecular channel
  -> separate free-energy densities
  -> separate Delta mu_l
  -> separate pressure shifts
  -> parent-binodal / cloud-shadow replay
```

Then test whether the baseline can be assigned to solvent-dependent stacking,
crowding, or counterion-binding standard-state shifts.
