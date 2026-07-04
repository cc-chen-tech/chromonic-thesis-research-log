# Combined Parsons-Lee Scale and Bounded Curvature Scan

## Question

Previous scans separated two candidate pieces:

```text
1. true Parsons-Lee excluded-volume scaling G(phi),
2. bounded gauge-free nonlinear aggregate curvature.
```

The true Parsons-Lee scale alone moved the residual in the wrong direction,
while bounded curvature alone reduced the residual but did not close it. This
note checks whether the two effects together improve the closure target.

## Command

```bash
PYTHONPATH=src python3 scripts/scan_combined_pl_bounded_correction.py
```

## Output

```text
combined_parsons_lee_bounded_correction_scan
baseline_concentration=2.000000 lmax=5 exponent=3.000000

packing_fraction	pl_scale	max_abs_log_factor	converged	outer_iterations	nem_average_length	log_factor_min	log_factor_max	constant_coeff	linear_coeff	projection_residual
0.000000000000	1.000000000000	0.000000000000	True	28	3.905767968335	0.000000000000	0.000000000000	0.000000066196	1.807325596854	6.724958367954e-09
0.000000000000	1.000000000000	1.000000000000	True	28	3.968161685818	-0.937500000000	1.000000000000	0.000000085405	1.658175791626	1.996556875383e-08
0.000000000000	1.000000000000	2.000000000000	True	31	3.363674905207	-1.875000000000	2.000000000000	0.000000057456	1.526972576207	1.305774954830e-08
0.100000000000	1.141975308642	0.000000000000	True	28	4.038870741517	0.000000000000	0.000000000000	0.000000057543	1.852867998626	5.226000077130e-09
0.100000000000	1.141975308642	1.000000000000	True	28	4.151694238322	-0.937500000000	1.000000000000	0.000000070212	1.700620948212	2.062210757714e-08
0.100000000000	1.141975308642	2.000000000000	True	29	3.703061867569	-1.875000000000	2.000000000000	0.000000081698	1.551383072668	5.274933378985e-08
0.200000000000	1.328125000000	0.000000000000	True	27	4.165785182386	0.000000000000	0.000000000000	0.000000108773	1.907255148827	8.914346150135e-09
0.200000000000	1.328125000000	1.000000000000	True	27	4.321666149797	-0.937500000000	1.000000000000	0.000000127715	1.750629020881	4.440114587112e-08
0.200000000000	1.328125000000	2.000000000000	True	28	4.007144842448	-1.875000000000	2.000000000000	0.000000120540	1.587423432022	1.211523272815e-07

best_linear_coefficient_row
packing_fraction	pl_scale	max_abs_log_factor	converged	nem_average_length	constant_coeff	linear_coeff	projection_residual
0.000000000000	1.000000000000	2.000000000000	True	3.363674905207	0.000000057456	1.526972576207	1.305774954830e-08
```

## Interpretation

The simple combination does not improve on bounded curvature alone. The best
linear coefficient in the scanned grid is still the no-Parsons-Lee row:

```text
phi = 0
max_abs_log_factor = 2
linear_coeff = 1.526972576207
```

Positive Parsons-Lee scaling increases the residual baseline and weakens the
bounded curvature improvement:

```text
cap = 2, phi = 0.0 -> linear_coeff = 1.526972576207
cap = 2, phi = 0.1 -> linear_coeff = 1.551383072668
cap = 2, phi = 0.2 -> linear_coeff = 1.587423432022
```

This narrows the remaining design space. A useful closure term cannot be a
simple superposition of positive excluded-volume scaling and a bounded
gauge-free power law. It must change the aggregate length free-energy shape in
a more calibrated way, most plausibly through solvent/crowding/electrostatic
or finite-length effects.
