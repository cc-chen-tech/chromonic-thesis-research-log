# Chapter 5 Length-Dependent ODF Baseline

## Question

Chapter 5 does not only need a single orientation distribution function. The
Onsager formulation uses length-dependent ODFs:

```text
f_l(theta)
H(theta) = sum_l w_l K[f_l](theta)
f_l(theta) proportional to exp[-2 c l H(theta)]
```

where the length weights should come from the Chapter 3 aggregate distribution.
This note records the first executable bridge from the Chapter 3 length
distribution to the Chapter 5 ODF update.

## Implementation

For a finite Chapter 3 distribution, define molecular length weights:

```text
w_l = l n_l / sum_j j n_j
```

Then compute a shared field:

```text
H(mu) = sum_l w_l K[f_l](mu)
```

and one length-dependent natural-iteration update:

```text
f_l,new(mu) proportional to exp[-2 c l H(mu)]
```

Each row is normalized on the same `mu = cos(theta)` quadrature grid.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_odf_basics.py
```

Output for the Chapter 3 translation baseline with `lmax = 5`:

```text
length  molecular_weight  updated_S_l
1       0.006725174940    0.326992329684
2       0.041693740864    0.619563366485
3       0.125919009321    0.777968045582
4       0.283289467073    0.851269621664
5       0.542372607803    0.888732065561
```

The longer rods become more strongly aligned in this one-step baseline, which is
the expected qualitative direction for Onsager ordering.

## Interpretation

This is still not the full coupled `lambda_1` plus `H(theta)` solve. It adds the
missing data shape:

```text
Chapter 3 n_l -> molecular weights w_l -> length-dependent f_l(mu)
```

The next step is to wrap this update in a convergence loop and then couple the
result back to the aggregate length distribution.
