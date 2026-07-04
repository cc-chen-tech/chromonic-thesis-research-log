# Quadratic Log-Factor Zero Estimate Check

## Question

The coupled quadratic external log-factor scan estimated that the low-order
phase residual's linear coefficient crosses zero near:

```text
q ~= 0.364239448540
```

Because that value came from a local fit over small strengths
`q in {0, 0.025, 0.05}`, it must be checked by a fresh coupled Chapter 5
fixed-point solve at the estimated value.

## Command

```bash
PYTHONPATH=src python3 scripts/check_quadratic_log_factor_zero_estimate.py
```

## Output

```text
quadratic_log_factor_zero_estimate_check
scan_strength	converged	nem_average_length	linear_coeff
0.000000000000	True	3.905767968335	1.807325596854
0.025000000000	True	4.002932341390	1.683238339751
0.050000000000	True	4.093495419890	1.559231632973

fit
intercept	slope	estimated_zero_strength	max_fit_residual
1.807312171800	-4.961879277617	0.364239448540	2.685010822812e-05

zero_estimate_evaluation
strength	converged	nem_average_length	constant_coeff	linear_coeff	projection_residual
0.364239448540	True	4.754344585647	0.000000295126	-8.355466426649e-04	9.451131193069e-08
```

## Interpretation

The directly evaluated coupled fixed point converges at the fitted value and
reduces the linear residual from the baseline value:

```text
1.807325596854 -> -0.0008355466426649
```

The sign slightly overshoots zero, but the remaining error is small relative to
the baseline residual. This supports using a nonlinear, length-dependent
effective term as the next closure target. The current `q l^2` term is still a
diagnostic proxy; the next research step is to replace it with a finite-density,
solvent/crowding, or electrostatic correction whose magnitude can be calibrated
from literature or experiment.
