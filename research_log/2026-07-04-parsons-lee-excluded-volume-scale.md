# Parsons-Lee Excluded-Volume Scale Scan

## Question

The previous finite-density proxy mapped the Parsons-Lee excess scale
`G(phi) - 1` onto the diagnostic nonlinear length term:

```text
log_factor_l = (G(phi) - 1) l^2
```

That proxy nearly cancels the low-order phase residual. This note tests the
more literal first Parsons-Lee hook: multiply the Onsager excluded-volume
contribution itself by

```text
G(phi) = (1 - 3 phi / 4) / (1 - phi)^2
```

inside the ODF free energy, natural iteration, length-dependent ODF update, and
orientational partition factors.

## Implementation

The ODF routines now accept:

```text
excluded_volume_scale
```

with default value `1.0`. The scale is applied only to the excluded-volume
interaction strength, so it is equivalent to replacing `concentration` by
`concentration * excluded_volume_scale` in the current reduced Onsager model.
The coupled Chapter 5 solver forwards the same scale into both the
length-dependent ODF solve and the orientational `log Z_l` update.

## Command

```bash
PYTHONPATH=src python3 scripts/scan_parsons_lee_excluded_volume_scale.py
```

## Output

```text
parsons_lee_excluded_volume_scale_scan
baseline_concentration=2.000000 lmax=5

packing_fraction	excess_scale	parsons_lee_scale	converged	outer_iterations	nem_average_length	constant_coeff	linear_coeff	projection_residual
0.000000000000	0.000000000000	1.000000000000	True	28	3.905767968335	0.000000066196	1.807325596854	6.724958367954e-09
0.100000000000	0.141975308642	1.141975308642	True	28	4.038870741517	0.000000057543	1.852867998626	5.226000077130e-09
0.200000000000	0.328125000000	1.328125000000	True	27	4.165785182386	0.000000108773	1.907255148827	8.914346150135e-09

linear_coefficient_fit
intercept	slope	estimated_zero_excess_scale	max_fit_residual
1.808191839319	0.303920724416	-5.949550965274	1.526920655335e-03
```

## Interpretation

The literal multiplicative Parsons-Lee scale increases the linear residual over
the tested positive packing fractions:

```text
1.807325596854 -> 1.907255148827
```

The fitted zero excess scale is negative:

```text
G(phi) - 1 ~= -5.95
```

which is outside the physical Parsons-Lee range. This negative result is useful:
the successful finite-density proxy cannot be interpreted as just the standard
Parsons-Lee multiplicative excluded-volume correction. The next closure model
needs at least two distinct pieces:

```text
1. a true finite-density/excluded-volume scale for ODF ordering,
2. a separate nonlinear length-dependent correction to aggregate free energy.
```

The second piece is where solvent/crowding/electrostatic or finite-length
effects must enter if the model is to cancel the pressure-matched chemical
potential residual.
