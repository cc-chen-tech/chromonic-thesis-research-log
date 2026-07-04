# Gauge-Free Power-Law Aggregate Corrections

## Question

The successful `q l^2` correction contains constant, linear, and nonlinear
components on a finite length grid. The constant and linear pieces are
gauge-like in the current reduced length law: they can be absorbed into common
pressure normalization or the `lambda_1` mass constraint. This note tests only
the nonlinear curvature after removing the affine component.

## Implementation

Add a small aggregate-correction helper:

```text
affine_length_projection(lengths, values)
remove_affine_length_gauge(lengths, values)
power_law_length_log_factors(lengths, amplitude, exponent, remove_affine_gauge=True)
```

The scan applies gauge-free power-law log factors inside the coupled Chapter 5
fixed point:

```text
raw_l = amplitude * l^p
external_log_factor_l = raw_l - least_squares_projection(raw_l onto span{1,l})
```

## Command

```bash
PYTHONPATH=src python3 scripts/scan_gauge_free_power_law_corrections.py
```

## Output

```text
gauge_free_power_law_correction_scan
baseline_concentration=2.000000 lmax=5

exponent	amplitude	converged	outer_iterations	nem_average_length	log_factor_min	log_factor_max	constant_coeff	linear_coeff	projection_residual
1.500000	0.000000	True	28	3.905767968335	0.000000000000	0.000000000000	0.000000066196	1.807325596854	6.724958367954e-09
1.500000	0.050000	True	28	3.912782070007	-0.022241573214	0.023273332153	0.000000066320	1.804471495141	6.948922770533e-09
1.500000	0.100000	True	28	3.919486798385	-0.044483146428	0.046546664306	0.000000066454	1.801591252421	7.173325489163e-09
2.000000	0.000000	True	28	3.905767968335	0.000000000000	0.000000000000	0.000000066196	1.807325596854	6.724958367954e-09
2.000000	0.050000	True	28	3.936314754420	-0.100000000000	0.100000000000	0.000000066861	1.794067696878	7.641309363038e-09
2.000000	0.100000	True	28	3.960678928067	-0.200000000000	0.200000000000	0.000000067743	1.780253312420	8.808680007633e-09
3.000000	0.000000	True	28	3.905767968335	0.000000000000	0.000000000000	0.000000066196	1.807325596854	6.724958367954e-09
3.000000	0.050000	True	28	3.977572367601	-0.900000000000	0.960000000000	0.000000083643	1.664440186019	1.891719625391e-08
3.000000	0.100000	True	30	3.442188450065	-1.800000000000	1.920000000000	0.000000079547	1.533697331975	2.219973627149e-08

linear_coefficient_fits
exponent	intercept	slope	estimated_zero_amplitude	max_fit_residual
1.500000	1.807329953688	-0.057343444329	31.517638586657	8.713668696814e-06
2.000000	1.807418344268	-0.270722844336	6.676268301997	1.854948272930e-04
3.000000	1.805301837389	-2.736282648790	0.659764384424	4.047518930299e-03

best_zero_estimate_evaluation
exponent	amplitude	converged	nem_average_length	log_factor_min	log_factor_max	constant_coeff	linear_coeff	projection_residual
3.000000	0.659764384424	True	1.000000004855	-11.875758919631	12.667476180939	-2.764853788191	-1.107881375935e+00	8.420203860694e+00
```

## Interpretation

Removing affine gauge pieces makes the nonlinear correction much less potent:

```text
p = 1.5: estimated zero amplitude ~= 31.5
p = 2.0: estimated zero amplitude ~= 6.68
p = 3.0: estimated zero amplitude ~= 0.66
```

Only the cubic curvature has a plausible local slope, but direct evaluation at
the fitted zero is not viable. It collapses the aggregate distribution to
nearly monomeric length:

```text
average length ~= 1.000000004855
```

and worsens the reconstructed residual. This means the earlier raw `q l^2`
success relied partly on affine components and on a moderate, distribution-
shifting nonlinear component. A physical closure term should not be an
unconstrained high-curvature power law. The next target should combine:

```text
1. true Parsons-Lee excluded-volume scaling,
2. bounded nonlinear aggregate free-energy curvature,
3. solvent/crowding/electrostatic calibration constraints.
```
