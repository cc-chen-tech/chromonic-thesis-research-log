# Parsons-Lee Finite-Density Proxy Scan

## Question

The quadratic external log-factor scan found that a nonlinear length correction
can nearly cancel the low-order phase residual:

```text
log_factor_l = q l^2
q ~= 0.364239448540
```

This note gives that diagnostic correction a first finite-density
parameterization using the Parsons-Lee excess scale:

```text
G(phi) = (1 - 3 phi / 4) / (1 - phi)^2
log_factor_l = strength * (G(phi) - 1) * l^2
```

This is not yet the complete Parsons-Lee excluded-volume free energy. It is a
bridge from the successful `q l^2` control toward a finite-density term that
vanishes in the dilute limit.

## Command

```bash
PYTHONPATH=src python3 scripts/scan_parsons_lee_finite_density_log_factor.py
```

## Output

```text
parsons_lee_finite_density_log_factor_scan
strength=1.000000 lmax=5

packing_fraction	excess_scale	parsons_lee_scale	converged	outer_iterations	nem_average_length	constant_coeff	linear_coeff	projection_residual
0.000000000000	0.000000000000	1.000000000000	True	28	3.905767968335	0.000000066196	1.807325596854	6.724958367954e-09
0.019531552764	0.025000000000	1.025000000000	True	28	4.002932341391	0.000000064998	1.683238339749	7.010967806309e-09
0.038170233371	0.050000000000	1.049999999999	True	28	4.093495419886	0.000000064802	1.559231632978	7.496265386209e-09

linear_coefficient_fit
intercept	slope	estimated_zero_excess_scale	estimated_zero_packing_fraction	max_fit_residual
1.807312171798	-4.961879277519	0.364239448547	0.216387413871	2.685011115688e-05

zero_estimate_evaluation
packing_fraction	excess_scale	converged	nem_average_length	constant_coeff	linear_coeff	projection_residual
0.216387413871	0.364239448547	True	4.754344585655	0.000000295126	-8.355466785475e-04	9.451131193113e-08
```

## Interpretation

With unit strength and the current unnormalized `l^2` shape, the fitted
Parsons-Lee excess scale corresponds to:

```text
phi ~= 0.216387413871
G(phi) - 1 ~= 0.364239448547
```

The direct coupled solve at this packing fraction converges and reduces the
linear phase residual from:

```text
1.807325596854 -> -0.0008355466785475
```

This keeps the useful behavior of the quadratic diagnostic while attaching it
to a finite-density knob. The next step is to replace this proxy mapping with a
true Parsons-Lee-corrected excluded-volume contribution in the ODF/free-energy
calculation, then recheck whether the residual moves with the same sign and
scale.
