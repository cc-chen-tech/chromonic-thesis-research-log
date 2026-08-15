# Chapter 6 Natural-Iteration Bridge

## Question

The variational derivative of the Chapter 6 length-dependent ODF ledger gives
the Euler field

```text
E_l(mu) = log f_l(mu) + 2 D L_l sum_m rho_m L_m K[f_m](mu)
```

The next step is to turn that derivative into the actual self-consistent ODF
update used by the Onsager theory.

## Natural Step

The implemented update is

```text
f_l,new(mu) proportional to exp[-excluded_field_l(mu)]

excluded_field_l(mu) =
    2 D L_l sum_m rho_m L_m K[f_m](mu)
```

with optional damping:

```text
f_l <- normalize((1 - alpha) f_l + alpha f_l,new)
```

This is the direct natural-iteration form of the Chapter 6 variational
condition and matches the field structure required by Chapter 5.

## Numerical Check

Command:

```bash
PYTHONPATH=src python3 scripts/scan_chapter6_polydisperse_orientation_entropy.py
```

For the prescribed length-dependent ODF example, one damped step with
`alpha = 0.25` gives

```text
before_total=-1.33761134736
after_total=-1.44398795999
before_max_stationarity_residual=6.09207465797
after_max_stationarity_residual=2.15275890207
```

So the update lowers the Chapter 6 free energy and moves the prescribed ODFs
toward the stationarity condition.

## Boundary

This is one natural-iteration step, not yet a converged solver or binodal. The
next step is to iterate this update to convergence, compare it against the
existing Chapter 5 length-dependent Onsager solver, and then use the converged
`f_l` in the coexistence residual.
