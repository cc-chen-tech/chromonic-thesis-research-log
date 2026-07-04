# Length-Bias Scan of Low-Order Phase Residuals

## Question

The scalar concentration scan moved the linear phase residual in the wrong
direction. The scalar stacking-energy scan moved it in the right direction but
would require an implausibly large extrapolation if used alone.

The next scaffold asks whether an explicitly length-dependent correction has
the right shape. We test a post-hoc log-factor shift:

```text
log_factor_l -> log_factor_l + b l
```

In the reduced chemical potential

```text
mu_l = log(n_l) + beta J - log_factor_l
```

this shifts `mu_l` by `-b l`, so it should directly control the linear
projection coefficient.

## Method

At the baseline `J = 1.4`, `c = 2.0`:

```text
1. solve the coupled Chapter 5 nematic fixed point once,
2. apply several post-hoc length biases b to the nematic log factors,
3. pressure-match against the isotropic baseline,
4. project Delta mu_l^matched onto (1, l),
5. fit the linear coefficient against b.
```

This is a diagnostic scaffold. It does not yet specify whether the physical
source of `b` is solvent, crowding, electrostatics, Parsons-Lee finite-density
correction, or a two-phase lambda adjustment.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_phase_projection_by_length_bias.py
```

Output:

```text
length_bias_projection_scan
beta=1.000000 stacking_energy=1.400000 concentration=2.000000 lmax=5
nematic_converged=True outer_iterations=28

length_bias  pressure_scale  constant_coeff  linear_coeff  projection_residual
0.000000  1.366950842173  0.000000066196  1.807325596854  6.724958367954e-09
1.000000  1.366950842173  0.000000066196  0.807325596854  6.724956591597e-09
2.000000  1.366950842173  0.000000066196  -0.192674403146  6.724955481374e-09

linear_coefficient_fit
intercept  slope  estimated_zero_length_bias  max_fit_residual
1.807325596854  -1.000000000000  1.807325596854  3.330669073875e-16
```

## Interpretation

An explicit linear-in-length correction is exactly the missing residual shape in
the current reduced calculation. The fitted zero is at:

```text
b ~= 1.8073
```

This does not solve coexistence yet. It identifies the next required model
ingredient: a physical mechanism that contributes an effective length-dependent
term of this sign and scale. The two most natural next candidates are:

```text
1. a finite-density Parsons-Lee correction,
2. a solvent/crowding/electrostatic correction calibrated as log_factor_l.
```
