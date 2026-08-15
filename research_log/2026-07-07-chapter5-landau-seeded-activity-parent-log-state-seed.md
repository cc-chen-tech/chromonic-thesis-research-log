# Chapter 5 Landau-Seeded Activity Parent Log-State Seed

## Question

The parent-binodal seed has phase distributions and corrected residuals, but a
full root solver needs an unconstrained state-vector layout. The intended fixed
ODF parent-binodal unknowns are:

```text
log rho_l^I
log rho_l^N
logit phi_N
```

with residual layout:

```text
corrected mu_l residuals
pressure residual
lever-rule residuals
```

## Implementation

Added:

```text
Chapter5LandauSeededActivityParentBinodalLogStateSeed
diagnose_chapter5_landau_seeded_activity_parent_binodal_log_state_seed(...)
scripts/check_chapter5_landau_seeded_activity_parent_log_state_seed.py
```

For `lmax = 12`, this produces a 25-dimensional state vector and a
25-dimensional residual vector:

```text
state    = [log rho_1^I ... log rho_12^I,
            log rho_1^N ... log rho_12^N,
            logit phi_N]

residual = [mu_1 ... mu_12,
            pressure,
            lever_1 ... lever_12]
```

where `mu_l` already includes the activity-dependent `J_eff,N(a)` correction.

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_parent_log_state_seed.py
```

## Output

```text
chapter5_landau_seeded_activity_parent_log_state_seed
seed_kind=activity_stacking_parent_binodal_log_state_seed
max_abs_residual=2.69269051365e-11
max_vector_reconstruction_error=0

reduced_distance  activity       state_size  residual_size  nematic_fraction  max_abs_residual
0.002             1              25          25             0.37              4.58741036694e-13
0.005             1.12465968548  25          25             0.37              2.69269051365e-11
0.01              1.96668435053  25          25             0.37              1.24250880851e-12
0.02              100            25          25             0.37              3.33750225807e-14
```

## Interpretation

The activity-controlled near-critical states are now in the same variable
layout required by a full fixed-ODF parent-binodal Newton solve. The residual is
already small because the current seed inherits the low-order construction:

```text
max residual = 2.69e-11.
```

This does not make the full binodal solved. It fixes the interface. The next
step is to let the root solver move away from the inherited low-order slice:
parent density, phase fraction, and length distributions should become
continuation variables rather than fixed outputs of the seed.

## Next Step

Use these log-state seeds in a continuation routine with activity as the
control parameter. The next acceptance test should verify that one Newton step
or continuation step preserves the residual layout while allowing:

```text
parent density to vary,
phase fraction to vary,
rho_l^I and rho_l^N to vary independently.
```
