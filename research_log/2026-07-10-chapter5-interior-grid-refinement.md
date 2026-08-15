# Chapter 5 Interior-Binodal Angular Refinement

## Purpose

The finite-fraction Chapter 5 result was first obtained on a deliberately
small angular discretization. This check asks whether the phase fraction,
length distributions, and fractionation trend persist when both the polar
Gauss-Legendre grid and azimuthal Onsager-kernel quadrature are refined.

## Fixed Physical State

The refinement keeps fixed

```text
lengths = (1,2,3),
parent shape = (0.6,0.3,0.1),
parent total density = 1.58,
beta J = 0,
excluded-volume scale = 1.
```

The angular discretizations are

```text
(N_mu,N_phi) = (16,32), (24,64), (32,96).
```

Each refined solve starts from the preceding converged root so the diagnostic
tracks one physical branch rather than comparing unrelated Newton basins.

## Result

```text
(N_mu,N_phi)  v_N        <l>_N/<l>_I
(16,32)       0.0881510  1.5314475
(24,64)       0.0872553  1.5315681
(32,96)       0.0875500  1.5293870
```

The measured spreads are

```text
max v_N spread                 = 8.96e-4,
max mean-length-ratio spread   = 2.18e-3,
max isotropic-composition spread = 4.67e-4,
max nematic-composition spread   = 1.54e-3,
max lever-rule residual        = 1.11e-16.
```

At the finest grid,

```text
p_l^I = (0.63947113, 0.29450290, 0.06602597),
p_l^N = (0.23360937, 0.35102684, 0.41536379).
```

The longest retained aggregates remain strongly depleted in the isotropic
phase and enriched in the nematic phase. The angular refinement therefore
does not change the qualitative or quantitative fractionation conclusion at
the tested resolution.

## Reproduction

```text
PYTHONPATH=src:. python scripts/check_chapter5_interior_grid_refinement.py
```

The executable status is

```text
angular_grid_refinement_stable
check=passed
```

## Remaining Limitation

This closes the first angular-discretization audit, but not the length-cutoff
audit. The current parent has only three retained lengths. The next theory
step must define a parent law that is meaningful as `Lmax` changes, then
continue the same cloud/interior branch across `Lmax` rather than padding the
current three-bin vector arbitrarily.
