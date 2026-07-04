# 2026-07-04 Chapter 3.3 Translation-and-Rotation Model

## Thesis Equations Used

Source: Chapter 3.3, especially equations 3.88 and the average-length equation
immediately below it.

With `k_B = 1`, define a temperature-independent reduced prefactor

```text
theta = V * (2 pi m / h^2)^(3/2)
        * (2 pi I_z / h^2)^(1/2)
        * (2 pi I'_x / h^2)
```

The full temperature-dependent prefactor is

```text
theta * beta^(-3)
```

The rotational asymmetry factor is

```text
gamma = I_z / I'_x
```

The Chapter 3.3 constraint is

```text
1 = theta * beta^(-3) * exp(-beta J)
    * [exp(-beta lambda_1)
       + gamma * sum_{l=2..Lmax} l^3 (l-1)^2 exp(-beta lambda_1 l)]
```

The aggregate-length weights are

```text
w_1 = exp(-beta lambda_1)
w_l = gamma * l^3 * (l-1)^2 * exp(-beta lambda_1 l), l >= 2
```

and the average length is

```text
<l> = sum_l l w_l / sum_l w_l
```

## Implementation Notes

- The solver uses bisection on the logarithm of the constraint residual.
- The `l = 1` and `l > 1` branches are kept explicit because the thesis gives
  them different rotational partition factors.
- Log-sum-exp is used for numerical stability.

## Checks Added

- total molecule conservation,
- nonnegative aggregate counts,
- Chapter 3.3 constraint satisfaction,
- average length increases with stacking energy,
- for the baseline test parameters, average length decreases as `gamma`
  increases because `lambda_1` shifts upward enough to suppress the tail.

## Observation

The `gamma` trend is subtle. At fixed `lambda_1`, increasing `gamma` would favor
longer aggregates by increasing the `l >= 2` weights. In the self-consistent
model, however, `lambda_1` changes to keep the normalization constraint fixed.
For the baseline parameters used here, that feedback dominates and the average
length decreases with increasing `gamma`.

## Next Step

Add a derivative identity check for Chapter 3:

```text
stacking only:        J           = - d(beta lambda)/d beta * <l>
translation:          J + 3T/2    = - d(beta lambda)/d beta * <l>
translation+rotation: J + 3T      = - d(beta lambda)/d beta * <l>
```

This will make the Layer 0 reproduction more than a distribution calculator and
will test the reduced-free-energy relation used later in the thesis.
