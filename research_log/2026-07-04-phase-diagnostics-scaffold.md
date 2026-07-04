# Phase Diagnostics Scaffold for I-N Coexistence

## Question

After closing the first single-phase Chapter 5 `n_l / f_l(mu) / H(mu) /
lambda_1` loop, the next unresolved thesis problem is I-N coexistence and
length fractionation. A full binodal solver needs residuals before it needs a
root finder.

This step builds the reduced diagnostics:

```text
mu_l = log(n_l) + beta J - log_factor_l
stationarity: mu_l + beta lambda_1 l = constant
Pi = sum_l n_l
```

Here `log_factor_l` is zero for the isotropic stack-only baseline and equals
`log Z_l` for the current nematic orientational-feedback model.

## Checks

The automated tests verify:

- a stack-only distribution satisfies the mass-constrained stationarity identity,
- a `log_factor_stack_distribution` only satisfies stationarity when the same
  external log factors are passed into the diagnostic,
- two identical phase diagnostics give zero chemical-potential and pressure
  residuals.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_phase_diagnostics.py
```

Output:

```text
reduced_phase_diagnostics
beta=1.000000 stacking_energy=1.400000 lmax=5

phase   lambda_1        average_length  osmotic_pressure        stationarity_residual
isotropic       0.071515578099  2.857284876555  349.982603486788        8.881784197001e-16
nematic_fixed_point     -1.736412966252 3.905389140959  256.056429694096        3.611702581452e-08

two_phase_raw_residual
max_delta_mu_l  delta_osmotic_pressure
8.727157101558  -93.926173792691

length  delta_mu_l
1       1.495442987010
2       3.303371527945
3       5.111300052175
4       6.919228576182
5       8.727157101558
```

## Interpretation

The single-phase stationarity checks are small, so each phase is internally
consistent under its current reduced free-energy terms. The two-phase residuals
are not small. That is expected: this is a diagnostic comparing two separately
chosen phases, not a coexistence solver.

The next step is to promote these residuals into a root problem over reduced
control variables, for example:

```text
unknowns: isotropic density, nematic density, phase fraction, possibly J or c
targets: selected chemical-potential equalities, osmotic-pressure equality,
         and global molecule conservation
```

This keeps the route aligned with the thesis's missing `n_iso,l` / `n_nem,l`
fractionation calculation without hiding the remaining thermodynamic work.
