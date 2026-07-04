# Coupled External Quadratic Log-Factor Scan

## Question

The post-hoc length-bias scan showed that a linear-in-length correction has the
right residual shape. A purely linear term, however, can be absorbed into
`lambda_1` in the length-distribution constraint and does not change the actual
length distribution. The next scaffold moves an external nonlinear correction
inside the coupled Chapter 5 fixed point:

```text
log_factor_l = log Z_l + q l^2
```

The quadratic term is not yet a calibrated physical model. It is a proxy for
nonlinear length-dependent solvent, crowding, electrostatic, or finite-density
effects.

## Implementation

`solve_chapter5_coupled_fixed_point` now accepts optional
`external_log_factors`. During every outer iteration it solves the length update
with:

```text
total_log_factor_l = orientational_log_Z_l + external_log_factor_l
```

The result records:

```text
orientational_log_factors
external_log_factors
total_log_factors
```

The old `log_factors` field remains as the total factors for backward
compatibility.

## Checks

The automated test verifies:

- external nonlinear log factors enter the fixed-point length update,
- total factors equal orientational plus external factors,
- a positive quadratic external factor shifts the converged average length.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_coupled_external_quadratic_log_factor.py
```

Output:

```text
coupled_external_quadratic_log_factor_scan
beta=1.000000 stacking_energy=1.400000 concentration=2.000000 lmax=5

quadratic_strength  converged  outer_iterations  nem_average_length  pressure_scale  constant_coeff  linear_coeff  projection_residual
0.000000  True  28  3.905767968335  1.366950842173  0.000000066196  1.807325596854  6.724958367954e-09
0.025000  True  28  4.002932341390  1.400956682421  0.000000064998  1.683238339751  7.010969582666e-09
0.050000  True  28  4.093495419890  1.432652184414  0.000000064802  1.559231632973  7.496268050744e-09

linear_coefficient_fit
intercept  slope  estimated_zero_quadratic_strength  max_fit_residual
1.807312171800  -4.961879277617  0.364239448540  2.685010822812e-05
```

## Interpretation

A nonlinear external log factor inside the coupled fixed point moves the linear
coexistence residual in the useful direction while also changing the nematic
average length. The local extrapolated zero is:

```text
q ~= 0.364
```

This is much more plausible as a control scaffold than changing scalar
concentration or scalar stacking energy alone. The next physical step is to
replace `q l^2` with a specific finite-density or solvent/crowding/electrostatic
term and check whether its sign and magnitude can be calibrated from literature
or experiment.
