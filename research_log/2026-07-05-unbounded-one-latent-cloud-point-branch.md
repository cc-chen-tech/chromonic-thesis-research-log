# Unbounded One-Latent Cloud-Point Branch

## Question

The bounded one-latent cloud-point branch failed at the shallow and deep
endpoints because the fitted reservoir coordinate saturated at `z = 0` and
`z = 1`.

This check asks whether those endpoint failures are true cloud/shadow
coexistence failures or just artifacts of clipping the branch-fitted reservoir
coordinate to the original calibration interval.

The test keeps the same one-latent relation:

```text
k_N(z) = beta Delta J_eff,N(z)
omega_N(z) = a + b Delta J_eff,N(z)
```

but solves the cloud/shadow root with `z` as an unconstrained real coordinate.
The original `[0, 1]` interval is then interpreted as the calibration window,
not a hard mathematical bound.

## Result

```text
modal_branch_converged = True
bounded_branch_converged = False
unbounded_branch_converged = True
bounded_max_abs_residual = 5.47e-5
unbounded_max_abs_residual = 3.80e-11
```

```text
d_rho          bounded z     bounded residual  unbounded z   unbounded residual  <l>_N/<l>_I
4.56936668591  3.86e-11      1.66e-5           -0.00385306   4.74e-12            1.00270601
4.95014724307  0.165226386   2.05e-13          0.165226385   3.80e-11            1.00501771
5.33092780022  0.491018723   4.25e-13          0.491018723   1.24e-14            1.00721840
5.71170835738  1.0           5.47e-5           1.01312765    1.99e-11            1.00899469
```

## Interpretation

The endpoint failures are not failures of the reduced cloud/shadow equations.
They are range failures of the current branch-fitted reservoir coordinate.

Only a modest extrapolation is needed:

```text
shallow endpoint: z = -0.00385
deep endpoint:    z =  1.01313
```

The two interior points are unchanged relative to the bounded solve. The full
four-point branch keeps a monotone length-fractionation trend:

```text
<l>_N / <l>_I = 1.0027 -> 1.0090
```

## Boundary

This is still not a predictive physical reservoir model. It shows that a
physically derived solvent/counterion/crowding coordinate must either:

1. have an accessible range slightly wider than the branch-calibrated `[0, 1]`
   coordinate; or
2. use a nonlinear map whose finite physical interval covers the required
   effective extension in `Delta J_eff,N` and `omega_N`.

The next step is therefore not another numerical cutoff check. It is to replace
the linear extrapolated coordinate with a mechanistic reservoir map and test
whether that map continues the cloud line without unphysical clipping.
