# Chapter 6 Natural-Iteration Solver

## Question

The previous Chapter 6 bridge supplied only one damped update for the
length-dependent cylinder ODF ledger. To make the entropy closure usable in a
coexistence calculation, the update must be iterated to a fixed point and
checked against the existing length-dependent Onsager ODF solver.

## Fixed-Point System

The Chapter 6 variational derivative is

```text
E_l(mu) = log f_l(mu) + 2 D L_l sum_m rho_m L_m K[f_m](mu)
```

so the self-consistent ODFs satisfy

```text
f_l(mu) proportional to
    exp[-2 D L_l sum_m rho_m L_m K[f_m](mu)].
```

The implemented solver repeatedly applies this natural iteration with damping,
records the Chapter 6 free-energy density, records the maximum stationarity
residual, and stops when the maximum pointwise ODF update is below tolerance.

## Onsager Mapping

The same fixed point is obtained from the existing length-dependent Onsager
solver by using

```text
molecular_weights_l = L_l rho_l
concentration = sum_l L_l rho_l
excluded_volume_scale = D
```

This converts the Onsager field

```text
2 concentration excluded_volume_scale L_l
    sum_m molecular_weight_m K[f_m]
```

into the Chapter 6 field

```text
2 D L_l sum_m rho_m L_m K[f_m].
```

The regression test compares the converged distributions from both solvers.

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

For `lengths = (1, 2, 4)`, `rho = (0.45, 0.25, 0.1)`, and `D = 0.1`, the
solver gives

```text
converged=True
iterations=72
final_total=-1.59302183139
final_max_stationarity_residual=2.46693716566e-08
final_step_residual=8.12200995348e-09
```

The final free energy equals the common-ODF isotropic ledger for this
low-density/small-diameter example, so this scan is a solver closure rather
than evidence of a stable nematic branch.

## Boundary

The Chapter 6 arbitrary-orientation entropy now has a converged ODF closure and
a direct equivalence test against the Chapter 5-style Onsager ODF update. The
remaining problem is thermodynamic: insert the converged `f_l` into the
I-N coexistence/binodal residual and find the parameter range where the nematic
fixed point, if present, wins the free-energy comparison.
