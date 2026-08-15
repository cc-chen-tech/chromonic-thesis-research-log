# Chapter 5 Landau-Seeded Activity Parent-Binodal Seed

## Question

The activity phase table records low-order I-N states, but a full parent-binodal
solver needs explicit parent distributions and residual checks:

```text
rho_l^parent = (1 - phi_N) rho_l^I + phi_N rho_l^N
mu_l^I = mu_l^N
Pi_I = Pi_N
```

The activity-dependent stacking response supplies the missing length channel:

```text
beta Delta J_eff,N(a) l.
```

## Implementation

Added:

```text
Chapter5LandauSeededActivityParentBinodalSeed
diagnose_chapter5_landau_seeded_activity_parent_binodal_seed(...)
scripts/check_chapter5_landau_seeded_activity_parent_binodal_seed.py
```

For each activity point, the diagnostic:

1. builds the parent length distribution from the two phase distributions;
2. evaluates the existing length-resolved parent-binodal residual;
3. reports the corrected common-tangent gap

```text
mu_l^I - mu_l^N - beta Delta J_eff,N(a) l.
```

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_parent_binodal_seed.py
```

## Output

```text
chapter5_landau_seeded_activity_parent_binodal_seed
seed_kind=activity_stacking_parent_binodal_seed
max_corrected_chemical_potential_residual=2.69269051365e-11
max_abs_pressure_residual=2.6645352591e-15
max_lever_rule_residual=0
max_global_molecule_residual=0

reduced_distance  activity       parent_molecule_density  corrected_mu_gap   pressure_residual    lever_rule_residual
0.002             1              2                        4.58741036694e-13  2.6645352591e-15   0
0.005             1.12465968548  2                        2.69269051365e-11  -1.7763568394e-15  0
0.01              1.96668435053  2                        1.24250880851e-12  -8.881784197e-16  0
0.02              100            2                        3.33750225807e-14  -1.7763568394e-15 0
```

## Interpretation

This is the first solver-ready parent-binodal seed for the Landau-seeded
activity mechanism:

```text
lever rule: exactly closed
global molecule density: exactly closed
pressure gap: floating-point zero
corrected length-resolved mu gap: <= 2.7e-11
```

It does not yet prove an interior binodal. The phase fraction is still fixed by
the low-order continuation, and the parent density is inherited from the target
`2.0` molecule-density slice. The value of this seed is that the next solver no
longer has to rediscover the correct length channel; it can start from a
parent distribution and phase distributions that already satisfy the
length-resolved lever rule and corrected common tangent.

## Next Step

Use these seeds as initial states for a full parent-binodal continuation where
the unknowns include:

```text
parent molecule density
phase fraction
rho_l^I
rho_l^N
nematic modal ODF coefficients
beta lambda_1^N
```

and the residual includes uncorrected microscopic free-energy terms rather than
a fitted `k_N` coefficient.
