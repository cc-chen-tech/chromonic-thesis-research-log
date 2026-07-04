# Concentration Scan of Low-Order Phase Residuals

## Question

The pressure-matched phase residual is nearly linear in aggregate length:

```text
Delta mu_l^matched ~= a_0 + a_1 l
```

The next practical question is whether the nematic concentration parameter `c`
can move the linear coefficient `a_1` toward zero. If it can, `c` could be one
of the first variables in a finite-dimensional I-N root solve. If it cannot, the
solver needs another control direction.

## Method

For each tested concentration:

```text
1. solve the coupled Chapter 5 nematic fixed point,
2. compute pressure-matched residuals against the isotropic baseline,
3. project Delta mu_l^matched onto (1, l),
4. fit a_1(c) = intercept + slope * c.
```

This is a local control scan, not a coexistence calculation.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/scan_phase_projection_by_concentration.py
```

Output:

```text
concentration_projection_scan
beta=1.000000 stacking_energy=1.400000 lmax=5

concentration  converged       outer_iterations        average_length  pressure_scale  constant_coeff  linear_coeff    projection_residual
1.500000       True    31      3.525734210268  1.233945638112  0.000000041426  1.727252152812  6.917462824774e-09
2.000000       True    28      3.905767968335  1.366950842173  0.000000066196  1.807325596854  6.724958367954e-09
2.500000       True    27      4.117687747709  1.441119078289  0.000000107734  1.885179215731  9.268670275731e-09

linear_coefficient_fit
intercept       slope   estimated_zero_concentration       max_fit_residual
1.490731529294  0.157927062919  -9.439367146710        7.399417215175e-04
```

## Interpretation

Over this positive concentration range, increasing `c` increases the linear
chemical-potential mismatch. The affine extrapolated zero is at negative
concentration, so `c` alone is not a useful physical control for eliminating
the current linear residual.

The next scaffold should test a control that can plausibly shift the length
penalty in the opposite direction, such as an effective stacking-energy shift,
a length-dependent solvent/crowding correction, or a separate nematic
`lambda_1` adjustment.
