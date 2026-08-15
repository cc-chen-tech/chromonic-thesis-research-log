# One-Latent Isotropic-Cloud / Nematic-Shadow Root

## Question

The one-latent density/fraction root improved the residual but drove the phase
fraction to the boundary. That can mean the tested state is not an interior
binodal but a cloud/shadow limit.

The correct reduced root at an isotropic cloud point is therefore not:

```text
rho_I, rho_N, phi_N, z
```

but:

```text
rho_cloud,I, rho_shadow,N, z
```

with three coexistence equations:

```text
pressure equality
chemical-potential constant projection
chemical-potential linear projection
```

The parent total molecule density is then an output:

```text
rho_m,cloud = rho_cloud,I <l>_I
```

## Model

Use the same one-latent reservoir coupling:

```text
Delta J_eff,N(z) = Delta J_min + z (Delta J_max - Delta J_min)
k_N(z) = beta Delta J_eff,N(z)
omega_N(z) = a + b Delta J_eff,N(z)
```

with the direct modal branch supplying the isotropic cloud and nematic shadow
single-phase diagnostics.

## Result

At the second tested branch point:

```text
d rho = 4.95014724307
beta = 1
base stacking energy = 1.4
q_N = 0.004
```

the root converges in three Newton iterations:

```text
converged = True
latent_boundary_hit = False
max_abs_residual = 9.7007e-11
```

The cloud/shadow state is:

```text
rho_cloud,I = 2.00550634709
rho_shadow,N = 2.00550634709
rho_m,cloud = 2.11378202523
z = 0.165226396684
Delta J_eff,N = -0.006313090789
k_N = -0.006313090789
omega_N = 0.0090260519395
<l>_I = 1.05398919744
<l>_N = 1.05927781241
fractionation_ratio = 1.00501771268
```

Residuals:

```text
pressure_residual = 5.17e-12
chemical_potential_constant_residual = -1.25e-13
chemical_potential_linear_residual = 9.70e-11
```

## Interpretation

This resolves the immediate boundary failure of the density/fraction root: the
tested point is better interpreted as an isotropic-cloud / nematic-shadow root
than as an interior finite-phase-fraction binodal.

It also gives the first systematic length-fractionation output in the
one-latent reservoir model:

```text
<l>_N / <l>_I = 1.00501771268 > 1
```

The nematic shadow is slightly longer on average than the isotropic cloud,
consistent with the branch-level fractionation trend.

## Boundary

This is still a reduced cloud-point root, not a complete phase diagram. It
uses one selected branch point and a branch-derived latent reservoir coupling.

The next steps are:

1. continue this cloud/shadow root across branch points;
2. test angular-grid, modal-cutoff, and length-cutoff stability;
3. derive the reservoir coupling from a microscopic solvent/counterion/crowding
   free energy rather than fitting it from the branch.
