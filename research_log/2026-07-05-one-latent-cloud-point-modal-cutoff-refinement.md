# One-Latent Cloud-Point Modal-Cutoff Refinement

## Question

The one-latent cloud-point branch has an interior convergence window at the two
middle branch points. The next reliability check is whether those interior
cloud/shadow roots depend on the finite modal cutoff.

Compare:

```text
candidate: P0 + P2 + P4 + P6 + P8
reference: P0 + P2 + P4 + P6 + P8 + P10
```

using the same angular grid, length cutoff, and one-latent reservoir coupling.
Only branch points where both cloud roots converge away from the reservoir
boundary are compared.

## Result

```text
candidate_branch_converged = True
reference_branch_converged = True
interior_point_count = 2
max_cloud_density_error = 3.16e-9
max_shadow_density_error = 3.16e-9
max_latent_coordinate_error = 1.57e-8
max_fractionation_ratio_error = 1.21e-9
```

```text
d_rho          cloud rho error  shadow rho error  z error      fractionation error  candidate residual  reference residual
4.95014724307  3.16e-9          3.16e-9           1.57e-8     1.21e-9              2.01e-13            2.08e-13
5.33092780022  2.33e-11         2.29e-11          9.14e-11    5.05e-12             3.11e-13            2.86e-13
```

## Interpretation

The interior cloud-point window is stable under the tested modal-cutoff
refinement. Adding the `P10` mode changes the cloud/shadow aggregate densities
only at about `1e-9` and the fractionation ratio at about `1e-9`.

This supports treating the two interior cloud points as real reduced-theory
solutions of the current one-latent model, rather than artifacts of the
`P0...P8` truncation.

## Boundary

This does not solve the endpoint failures. The shallow and deep branch points
still hit the calibrated reservoir bounds. The next refinement checks should
target angular-grid and length-cutoff sensitivity inside the same interior
window, then a nonlinear or microscopic reservoir model for extending the
window.
