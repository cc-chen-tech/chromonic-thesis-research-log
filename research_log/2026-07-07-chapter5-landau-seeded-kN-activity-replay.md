# Chapter 5 Landau-Seeded k_N Activity Replay

## Question

The previous activity map rewrote the required near-critical length channel as

```text
k_N(a) = k_0 + s log(a/a_0).
```

The next question is whether this target can replace the bare low-order
`nematic_linear_shift` inside the Chapter 5 coexistence residual as a
free-energy-derived molecular term:

```text
F_mech = k_N(a) sum_l l rho_l^N
Delta mu_l^N = k_N(a) l.
```

This is still a minimal mechanism replay. It does not yet derive `k_N(a)` from
a Langmuir, counterion-release, or crowding partition function.

## Implementation

Added:

```text
Chapter5LandauSeededKNActivityReplay
diagnose_chapter5_landau_seeded_kN_activity_replay(...)
scripts/check_chapter5_landau_seeded_kN_activity_replay.py
```

The replay:

1. builds the Landau-seeded low-order branch;
2. maps required `k_N` values to log activity;
3. applies `Delta mu_l^N = k_N(a) l`;
4. reevaluates the low-order I-N residual with no bare
   `nematic_linear_shift`.

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_kN_activity_replay.py
```

## Output

```text
chapter5_landau_seeded_kN_activity_replay
replay_kind=molecular_free_energy_linear_length_replay
activity_name=salt_mM
baseline_nematic_linear_shift=3.49165894167e-06
activity_slope=1.41149987654e-07
max_replayed_residual=2.69269051365e-11
max_pressure_residual=2.6645352591e-15
max_global_molecule_residual=2.22044604925e-16
max_phase_fraction_residual=0

reduced_distance  activity       replayed_k_N       max_residual       pressure_residual  mu_gap
0.002             1              3.49165894167e-06  4.58741036694e-13 -2.6645352591e-15 4.58741036694e-13
0.005             1.12465968548  3.50824131111e-06  2.69269051365e-11  1.7763568394e-15 2.69269051365e-11
0.01              1.96668435053  3.58712560229e-06  1.24250880851e-12  8.881784197e-16 1.24250880851e-12
0.02              100            4.14167865656e-06  3.33750225807e-14  1.7763568394e-15 3.33750225807e-14
```

## Interpretation

At the low-order coexistence level, the activity-derived molecular free-energy
term exactly replaces the previous bare linear shift. It closes the branch with
maximum residual `2.69e-11`, while preserving pressure and global density to
roundoff.

This is meaningful because it changes the status of `k_N`:

```text
before: arbitrary nematic_linear_shift
now:    molecular free-energy response k_N(a) sum_l l rho_l^N
```

The remaining theory gap is microscopic. The target response is known:

```text
k_N(a) = 3.49165894167e-06
         + 1.41149987654e-07 log(a/1)
```

but the calculation still needs a physical partition function or reservoir
model that generates that baseline and logarithmic slope without adding
unwanted pressure or non-affine chemical-potential terms.

## Next Step

Derive candidate microscopic origins for `k_N(a)`, for example:

```text
counterion release per monomer
order-dependent Langmuir binding
screened crowding / effective diameter change
solvent-dependent stacking shift
```

and replay the resulting free-energy derivative through the full
`F -> mu_l, Pi` ledger, not only through the low-order residual.
