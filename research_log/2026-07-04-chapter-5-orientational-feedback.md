# Chapter 5 Orientational Feedback Into Lambda

## Question

The length-dependent ODF solver still held the Chapter 3 length distribution
fixed. The next coupling step is to feed the orientational partition factors
back into the finite-length `lambda_1` equation.

For a fixed field `H(mu)`, define:

```text
Z_l = integral exp[-2 c l H(mu)] dmu
log_factor_l = log Z_l
```

Then solve the modified stacking constraint:

```text
sum_l exp[log_factor_l - beta (J + lambda_1 l)] = 1
```

This creates the first executable bridge from converged `f_l(mu)` back to a new
length distribution.

## Checks

The automated tests verify:

- zero log factors exactly recover the Chapter 3 stack-only distribution,
- nonlinear length-dependent log factors shift the mean aggregate length,
- constant `H(mu)` gives the analytic `log Z_l = -2 c l H`.

## Result

Command:

```bash
PYTHONPATH=src python3 scripts/check_chapter5_odf_basics.py
```

Output:

```text
orientational_feedback_to_length_distribution
lambda_1        average_length   total_aggregates
-1.722846287983 3.909628431478   255.778782440952

length  log_Z_l          aggregate_count
1       -2.718149030475  23.312977909202
2       -4.541904338271  21.075288173503
3       -5.854839809836  31.753787003449
4       -6.959711645937  58.908562040546
5       -7.965002912533  120.728167314252
```

## Interpretation

This is not yet a fully coupled solver. It performs one feedback pass:

```text
fixed n_l -> solve f_l(mu) -> compute H(mu) -> compute log Z_l -> update lambda_1 and n_l
```

The next layer should iterate this outer loop until both the ODF residual and
the length-distribution change are small.
