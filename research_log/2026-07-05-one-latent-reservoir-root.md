# One-Latent Reservoir Density/Fraction Root

## Question

The one-latent reservoir replay showed that a single latent coordinate can
couple the nematic effective-stacking shift and the osmotic offset while still
replaying the branch residual. The stronger test is to stop replaying a fixed
phase fraction and instead solve the density/fraction root directly.

Use unknowns:

```text
rho_I, rho_N, phi_N, z
```

with:

```text
Delta J_eff,N(z) = Delta J_min + z (Delta J_max - Delta J_min)
k_N(z) = beta Delta J_eff,N(z)
omega_N(z) = a + b Delta J_eff,N(z)
```

The residual is the same low-order coexistence vector:

```text
pressure equality
global molecule conservation
chemical-potential constant projection
chemical-potential linear projection
```

## Result

At the second tested modal branch point:

```text
d rho = 4.95014724307
total molecule density = 2.11326700985
q_N = 0.004
```

the root comparison is:

```text
quantity                                one-latent root       qN-only root
converged                               False                 False
boundary_hit                            True                  True
rho_I                                   2.00508145136         2.00214467341
rho_N                                   2.00508145136         1.99499878888
phi_N                                   3.65e-8               1.0
k_N                                    -0.00632385390        -0.00626856920
z                                       0.164057513602        NA
latent_boundary_hit                     False                 NA
omega_N                                 0.00902655366         NA
max_abs_residual                        6.718e-5              3.575e-3
pressure_residual                      -4.326e-6              1.786e-3
linear_residual                        -1.256e-5             -3.08e-12
```

## Interpretation

The one-latent reservoir root substantially improves the qN-only root: the
maximum residual drops from about `3.6e-3` to about `6.7e-5`, and the pressure
residual drops from about `1.8e-3` to about `4.3e-6`.

But it still does not produce a physical interior binodal. The solver moves the
nematic phase fraction to the opposite boundary from the qN-only root:

```text
qN-only:      phi_N -> 1
one-latent:  phi_N -> 0
```

The latent coordinate itself stays interior, so the failure is not caused by
running out of reservoir range. The remaining missing ingredient is a
phase-fraction/cloud-point selection mechanism or a reservoir free energy that
penalizes the boundary phase-fraction collapse.

## Boundary

This is not a solved coexistence theory. It is a sharper negative control:

```text
one latent reservoir coupling is enough to reduce the residual by orders of
magnitude, but not enough to select an interior phase fraction.
```

The next root should add either:

1. a cloud-point formulation where the incipient phase fraction is expected to
   approach a boundary and the correct variables are phase compositions, or
2. an explicit reservoir/crowding free-energy term whose stationarity equation
   for `z` is solved together with the coexistence equations.
