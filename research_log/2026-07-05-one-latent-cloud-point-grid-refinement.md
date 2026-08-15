# One-Latent Cloud-Point Angular-Grid Refinement

## Question

The interior one-latent cloud points are stable under modal-cutoff refinement.
The next numerical check is angular quadrature sensitivity.

Compare:

```text
candidate grid: 24 Gauss-Legendre points
reference grid: 32 Gauss-Legendre points
modal cutoff: P0...P8
```

Only branch points where both roots are converged and away from the reservoir
boundary are compared.

## Result

```text
candidate_branch_converged = True
reference_branch_converged = True
interior_point_count = 2
max_cloud_density_error = 6.86e-5
max_shadow_density_error = 6.86e-5
max_latent_coordinate_error = 1.42e-3
max_fractionation_ratio_error = 3.90e-7
```

```text
d_rho          cloud rho error  shadow rho error  z error    fractionation error  candidate residual  reference residual
4.95014724307  6.40e-5          6.40e-5           1.36e-3   3.90e-7              2.91e-14            2.09e-13
5.33092780022  6.86e-5          6.86e-5           1.42e-3   7.23e-9              1.97e-13            5.92e-13
```

## Interpretation

The cloud-point residuals remain closed at `1e-13` scale on both grids. The
fractionation ratio is very stable under angular-grid refinement, with error
below `4e-7`.

The cloud/shadow aggregate densities and the latent coordinate are more
sensitive than the modal-cutoff comparison:

```text
rho_cloud error ~ 7e-5
z error ~ 1e-3
```

This is still controlled at the current reduced-theory level, but it means
future phase-diagram calculations should use at least the 32-point angular grid
or include an angular-grid error bar when quoting cloud density and reservoir
coordinate.

## Boundary

This check covers only the two interior cloud points. The endpoint failures
remain reservoir-range limitations. The next numerical check should be
aggregate-length cutoff sensitivity for the same interior cloud window.
