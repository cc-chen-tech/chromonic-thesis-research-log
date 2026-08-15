# Chapter 5 Landau-Seeded Activity Parent Predictor

## Purpose

The previous activity continuation diagnostic computed secant tangents in the
unconstrained parent-binodal state

```text
[log rho_l^I, log rho_l^N, logit phi_N].
```

This note adds the next continuation interface: choose a target activity and
use the secant tangent to predict the parent-binodal state vector before a
future Newton correction.

This is still a predictor, not a corrected binodal root. Its role is to make
the next full residual evaluator concrete.

## Implementation

The new diagnostic is

```text
diagnose_chapter5_landau_seeded_activity_parent_log_state_prediction(...)
```

It takes an activity-continuation tangent, a target activity, and optionally an
interval index. It returns:

- the predicted 25-dimensional state vector for `lmax = 12`;
- the linearly predicted residual vector;
- reconstructed positive `rho_l^I` and `rho_l^N`;
- reconstructed `phi_N` from the logit;
- predicted fractionation and aggregate-density metadata;
- endpoint reconstruction errors for auditing.

The residual vector is only secant-interpolated. The true residual at the
predicted state still requires a parent-binodal residual evaluator that can
rebuild the phase free energies and corrected common-tangent equations at
arbitrary predicted densities.

## Reproducible Check

Command:

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_parent_predictor.py
```

Output:

```text
chapter5_landau_seeded_activity_parent_predictor
prediction_kind=activity_parent_log_state_secant_prediction
interval_index=1
activity_start=1.12465968548
target_activity=1.48722916967
activity_end=1.96668435053
interpolation_fraction=0.5
state_size=25
residual_size=25
length_count=12
predicted_nematic_fraction=0.37
predicted_fractionation_ratio=1.00000593014
predicted_aggregate_density=1.81249708923
min_predicted_isotropic_density=8.07467894774e-12
min_predicted_nematic_density=8.10257732561e-12
max_abs_predicted_residual=1.40823654109e-11
endpoint_state_error=0
endpoint_residual_error=3.23117426779e-27
```

## Interpretation

The midpoint predictor stays in the admissible variable domain: all phase
densities are positive, `phi_N = 0.37` remains interior, and the secant
residual scale stays near the seed residual scale. The endpoint reconstruction
error is zero for the state vector and floating-point zero for the residual
vector.

This is a useful continuation object because the remaining task can now be
stated as a specific corrector problem:

```text
Given predicted [log rho_l^I, log rho_l^N, logit phi_N],
evaluate [corrected mu_l, pressure, lever_l],
then Newton-correct the same 25 unknowns at fixed target activity.
```

That corrector is the next step toward an interior parent-binodal solve.
