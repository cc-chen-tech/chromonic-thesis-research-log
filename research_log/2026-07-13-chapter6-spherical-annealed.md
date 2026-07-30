# Chapter 6 Full-Sphere Annealed Rigid Closure

## Question

Can the Chapter 5 annealed length distribution be joined to the Chapter 6
arbitrary-orientation spherocylinder free energy without imposing a maximum
aggregate length?

This stage answers that question for rigid aggregates on the full sphere. It
does not yet include internal WLC bending.

## Exact Infinite-Length Reduction

With normalized measure `dmu_0=dOmega/(4 pi)`, let `psi_n(u)` denote the number
density of apolar aggregates of length `n` and orientation `u`. Define

```text
N(u)=sum_n psi_n(u),       M(u)=sum_n n psi_n(u),
N=int N(u)dmu_0,           M=int M(u)dmu_0.
```

Only molecular density `M` is conserved. Variation of the ideal, stacking,
finite-spherocylinder second-virial, and optional Maier-Saupe terms gives

```text
psi_n(u)=a r(u)^n,
log a=-beta J-pi D^2 M-(4 pi D^3/3)N,
log r=-lambda-pi D^2 N-2D K[M]+U P[M].
```

All integer lengths are then summed pointwise:

```text
N(u)=a r/(1-r),
M(u)=a r/(1-r)^2,
K_2(u)=a r(1+r)/(1-r)^3.
```

On the discrete sphere, the tail condition is evaluated nodewise as
`max_u log r(u)<0`. There is no `Lmax`, fitted tail correction, or preassigned
mixture. A continuous-`S^2` tail proof still requires angular refinement or an
inter-node bound.

The code also requires the aggregate, molecular, and second-length geometric
moments to remain finite in floating point. This separates mathematical
normalizability from numerical representability near `r=1`.

## Thermodynamic Closure

The implementation solves the Euler equations in apolar `log r(u)` variables.
At fixed `M`, each iteration updates the angular shape and bisects one additive
shift to enforce aggregate mass action. Backtracking accepts only finite,
normalizable steps that do not increase the same free-energy functional.

At a stationary root,

```text
beta mu_m=-lambda,
beta Pi=N+f_hard+f_MS=-lambda M-beta f.
```

The virial and Legendre pressure forms are independently evaluated. For the
strong ordered check their discrepancy is `1.63e-10`, while the maximum Euler
residual is `8.27e-9`.

Two-phase residuals reject mixed parameter sets, different sphere quadratures,
reversed density ordering, and nonconstant angular fields mislabeled as
isotropic. A competing-root ledger is accepted only when it contains the
specific nematic root under evaluation.

The exact infinite sum was also reconstructed with explicit lengths through
`n=120`. The largest free-energy-term difference was `2.22e-16`; the direct
geometric-moment comparison through `n=400` differed by `1.78e-15`.

## Stationarity Versus Stability

An isotropic Euler root remains algebraically available in a strong ordering
field, so stationarity alone is insufficient. The competing-root calculation
uses isotropic, rotated uniaxial, and biaxial seeds, then tests five real
quadrupolar curvature directions. At `U=40` the isotropic root has minimum
tested curvature `-1.93`, while a strongly ordered stationary root has lower
free energy and order parameter `0.9988`.

The coarse strong-order sphere grid does not restore rotational degeneracy:
the sampled ordered free-energy spread is `0.185`. Therefore this result is
reported as a sampled stationary local minimum, not a global or continuum
minimum. For a smooth rotated biaxial field, rotation errors decrease from
`1.90e-6` to `3.77e-7` to `1.38e-7` under the tested angular refinement.

## Coexistence Diagnostic

For every warm-start ordered stationary sample, an isotropic density is solved
so that the monomer chemical potentials agree. The remaining coexistence
residual is

```text
R_Pi=Pi_I-Pi_N.
```

For the pure-hard rigid case `J=0`, `D=1`, `U=0`, the tracked nematic densities
were `(0.85, 0.75, 0.68, 0.65)`. The pressure residuals were:

| Sphere cutoff | Pressure residuals along decreasing density |
|---|---|
| `10 x 30` | `0.23246, 0.17876, 0.12332, 0.08836` |
| `12 x 36` | `0.23627, 0.18000, 0.12018, 0.08384` |
| `14 x 42` | `0.23877, 0.18055, 0.11798, 0.08074` |

The equal-chemical-potential error stayed below `3.76e-13`. All valid discrete
node tails remained normalizable. No adjacent pair brackets zero pressure
mismatch.

The defensible result is therefore:

> Four exact-infinite full-sphere rigid stationary samples at each tested
> angular cutoff show no pressure sign change over the tested density window.

Warm starts do not prove that the samples belong to one continuous stable
branch. This is not proof that no mathematical coexistence root exists. A
sample sequence may jump between roots, a branch may continue through a saddle
inaccessible to free-energy-decreasing iteration, a disconnected ordered branch
may exist, and the pressure values have not yet reached a continuum angular
limit.

## Relation To The WLC Mainline

Chapter 5 already shows that internal flexibility changes the annealed tail and
can support a finite axisymmetric coexistence solution. The present rigid
full-sphere result isolates the missing operation: replace the local rigid
factor `r(u)^n` by a full spherical-harmonic WLC transfer propagator while
retaining exact annealed length summation and the same pressure/chemical-
potential ledger.

That extension must satisfy two non-negotiable limits:

1. Its axisymmetric projection reproduces the existing Chapter 5 WLC solver.
2. As persistence length tends to infinity, it reproduces this full-sphere
   rigid geometric closure and its tail criterion.

Until those limits and angular/modal convergence pass, the work does not claim
a full Chapter 6 binodal or a proof that flexibility uniquely restores it.

## Reproduction

```bash
PYTHONPATH=src:. python scripts/check_chapter6_spherical_annealed.py
```

The checker verifies exact infinite populations, finite-length reconstruction,
stationary thermodynamics, rejection of an unstable isotropic root, smooth
rotation refinement, and the bounded no-pressure-sign-change result above.
