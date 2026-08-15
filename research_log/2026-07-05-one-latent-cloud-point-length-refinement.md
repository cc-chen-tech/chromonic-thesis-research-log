# One-Latent Cloud-Point Length-Cutoff Refinement

## Question

The interior one-latent cloud points passed modal-cutoff and angular-grid
checks. The remaining numerical cutoff is aggregate-length truncation.

Compare:

```text
candidate lmax: 12
reference lmax: 14
angular grid: 32 Gauss-Legendre points
modal cutoff: P0...P8
```

The critical excluded-volume scale and branch window are defined from the
`lmax = 14` reference so both comparisons use the same physical control points.

Only branch points where both cloud roots converge and remain away from the
reservoir boundary are compared.

## Result

```text
candidate_branch_converged = True
reference_branch_converged = True
interior_point_count = 2
max_cloud_density_error = 8.00e-11
max_shadow_density_error = 7.99e-11
max_latent_coordinate_error = 4.08e-11
max_fractionation_ratio_error = 4.33e-14
```

```text
d_rho          cloud rho error  shadow rho error  z error    fractionation error  candidate residual  reference residual
4.95014724233  1.06e-11         1.05e-11          1.06e-12  4.33e-14             2.11e-13            2.11e-13
5.33092779943  8.00e-11         7.99e-11          4.08e-11  1.11e-14             4.97e-13            3.11e-13
```

## Interpretation

The one-latent cloud-point roots are essentially unchanged by increasing the
aggregate-length cutoff from `lmax = 12` to `lmax = 14` on the tested interior
window. Length truncation is therefore not the active numerical limitation for
the current reduced cloud-point mechanism.

The dominant numerical uncertainty remains angular quadrature: the previous
24-point versus 32-point comparison moved cloud/shadow densities at about
`7e-5` and the latent coordinate at about `1e-3`, while the fractionation ratio
was still stable below `4e-7`.

## Boundary

This check still covers only the two interior cloud points. The shallow and
deep endpoints remain reservoir-range failures, not length-cutoff failures.
The next theoretical step is to broaden or replace the one-latent reservoir
coupling so the cloud line can continue beyond the current calibrated
reservoir interval.
