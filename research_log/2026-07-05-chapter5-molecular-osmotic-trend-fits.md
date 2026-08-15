# Chapter 5 Molecular-Osmotic Trend Fits

## Question

The molecular-osmotic closure branch gives pointwise calibrated values of:

```text
k_N
q_N
omega_N
```

Those values close the reduced coexistence residual through the same
`F -> mu, Pi` interface, but pointwise calibration is not a theory. The next
question is whether the required values vary smoothly enough to become targets
for a physical solvent, counterion, crowding, or effective-stacking model.

## Diagnostic

For the current branch diagnostic, the fixed inputs are:

```text
rho_I = rho_N = 2
phi_N = 0.5
q_N = 0.004
control = fractionation_ratio
```

The fitted branch target uses a centered low-order trend:

```text
y = y0 + slope * (x - x0) + curvature * (x - x0)^2.
```

The center is:

```text
x0 = 1.00598420467.
```

The current fits are:

```text
target_linear_shift:
  intercept = 0.00319147587088
  slope = 1.48948481324
  curvature = 225.328711245
  max_fit_residual = 0.000254727461412

nematic_molecular_excess_coefficient:
  intercept = -0.00525024744762
  slope = 1.52432322467
  curvature = 224.51595191
  max_fit_residual = 0.00025694245965

nematic_osmotic_offset_free_energy_density:
  intercept = 0.00890780875519
  slope = -0.0735862084272
  curvature = 1.87499851149
  max_fit_residual = 0.00000473129380928
```

## Interpretation

The signs are the useful part:

```text
fractionation_ratio increases:
  required linear molecular shift increases
  required k_N increases
  required omega_N decreases
```

This says the missing physical mechanism cannot be a constant nematic
per-molecule excess. It must become less unfavorable, or more favorable, as the
nematic phase takes slightly longer aggregates. At the same time, the osmotic
offset target decreases along this branch.

The visible positive curvature in the first two fits is also important. A
strictly linear surrogate is only a local slope. A predictive theory should
explain both the slope sign and the curvature scale, or show that the curvature
is a finite-branch artifact that disappears under a better phase root.

## Boundary

This remains a target-compression step, not a solved binodal. The branch still
uses fixed equal aggregate densities and fixed nematic fraction. A physical
solution must derive `k_N`, `q_N`, and `omega_N` from state variables such as
salt concentration, screening length, solvent activity, crowder concentration,
or effective stacking energy, then solve the coexistence root without fitting
these functions point by point.
