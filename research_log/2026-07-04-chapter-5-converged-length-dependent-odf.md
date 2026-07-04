# Chapter 5 Converged Length-Dependent ODF Iteration

## Question

The previous step added one length-dependent Onsager update:

```text
f_l,new(mu) proportional to exp[-2 c l H(mu)]
H(mu) = sum_l w_l K[f_l](mu)
```

This note records the first convergence loop for that length-dependent update.
It is still not the full coupled thesis solve because `lambda_1` and `n_l` are
held fixed from the Chapter 3 translation baseline.

## Solver

The solver repeats the length-dependent update and records:

```text
residual = max_l,mu |f_l,new(mu) - f_l(mu)|
S_l history
converged flag
iteration count
```

Each `f_l(mu)` is normalized independently at every step.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_odf_basics.py
```

Output:

```text
converged_length_dependent_iteration
converged  iterations  final_residual
True       132         9.179643711832e-09

length  final_S_l
1       0.451685657763
2       0.778149910484
3       0.891313536715
4       0.931634985163
5       0.950669606571
```

The fixed Chapter 3 translation length distribution produces a converged
length-dependent ODF state where longer aggregates are more aligned.

## Interpretation

This establishes the next numerical layer:

```text
fixed n_l -> molecular weights w_l -> converged f_l(mu)
```

The next unresolved piece is to stop treating `n_l` as fixed. The following
layer should update `lambda_1` and `n_l` using the orientational partition
factors from the converged `f_l(mu)` state.
