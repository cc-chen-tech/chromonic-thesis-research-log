# 2026-07-04 Chapter 3.2 Translation-Energy Model

## Thesis Equations Used

Source: Chapter 3.2, especially equations 3.64-3.68.

With `k_B = 1`, define the reduced translational phase-space prefactor

```text
theta = V * (2 pi m / h^2)^(3/2)
```

The full temperature-dependent prefactor is then

```text
theta * beta^(-3/2)
```

The Lagrange multiplier is determined by

```text
1 = theta * beta^(-3/2) * exp(-beta J)
    * sum_l l^(3/2) exp(-beta lambda_1 l)
```

The aggregate-length probability is proportional to

```text
p_l proportional to l^(3/2) exp(-beta lambda_1 l)
```

and the average aggregate length is

```text
<l> = sum_l l^(5/2) exp(-beta lambda_1 l)
      / sum_l l^(3/2) exp(-beta lambda_1 l)
```

## Implementation Notes

- The solver uses bisection on the logarithm of the constraint residual.
- Log-sum-exp is used to avoid overflow for large cutoffs or unfavorable
  brackets.
- The code keeps the same `IsotropicDistribution` return type as the
  stacking-only model.

## Checks Added

- total molecule conservation,
- nonnegative aggregate counts,
- Chapter 3.2 constraint satisfaction,
- average length increases with stacking energy,
- average length decreases as `theta` increases.

## Next Step

Add the Chapter 3.3 translation plus rotation-energy model, including the special
`l = 1` term and the `l > 1` rotational degeneracy factor.
