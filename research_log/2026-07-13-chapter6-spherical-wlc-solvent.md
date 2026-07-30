# Chapter 6 exact-length full-sphere WLC with explicit solvent

## Question

Can the finite-cutoff, axisymmetric explicit-solvent calculation be closed with
all aggregate lengths summed exactly and every apolar orientation retained?

## Closure

For contour unit `L0`, rod diameter `D`, and solvent diameter `Ds`, define

```text
b  = pi D^2 L0
c  = 2 pi D^3 / 3
g  = D L0^2
A  = pi (D + Ds)^2 L0 / 4
B  = pi (D + Ds)^3 / 6
Cs = 2 pi Ds^3 / 3.
```

The hard Helmholtz density is

```text
F_hard = b N M + c N^2
       + g M^2 sum_lm kappa_l s_lm^2
       + rho_s (A M + B N) + Cs rho_s^2.
```

Here `M` is molecular density, `N` aggregate density, and `s_lm` are the full
real-spherical-harmonic segment moments.  At fixed `M`, harmonic field `h`, and
reservoir chemical potential `mu_s^R`, the two scalar equations are

```text
0 = log rho_s + A M + B N + 2 Cs rho_s - mu_s^R
0 = log a + beta J + b M + 2 c N + B rho_s.
```

For every trial `lambda_eff`, the first equation is a strictly monotone scalar
root.  The second equation is then bracketed above the dominant WLC transfer
eigenvalue when a sufficient monotonicity bound holds.  Outside that regime, a
resolution-limited diagnostic scan locates reentrant roots and rejects detected
negative-slope roots, but it does not provide a global root certificate.
Production phase and coexistence solvers therefore reject that regime.  Two
three-root regression cases guard the diagnostic.  Consequently all integer aggregate lengths are summed by the
transfer resolvent; this implementation has no `Lmax` production control.

The physical monomer multiplier and semi-grand density are

```text
lambda = lambda_eff - b N - 2 g M kappa_0 - A rho_s
Omega  = F - mu_s^R rho_s.
```

At a closed stationary state the two independently evaluated pressures agree:

```text
Pi_leg = -Omega - lambda M
Pi_vir = N + rho_s + F_hard + F_MS.
```

## Stability and coexistence gates

The solver samples isotropic, three rotated uniaxial, two biaxial, and optional
continuation seeds.  Every trial in Newton, finite differences, and line search
re-eliminates solvent density and aggregate activity.

For each stationary root, the complete reduced Hessian is evaluated in all
nonconstant harmonic coordinates,

```text
H_red = -M (dm/dh)^T (dR_h/dh),
```

then symmetrized before diagonalization.  At `M=28`, degree 4, and the benchmark
controls, the isotropic stationary root has a negative minimum curvature (about
`-21`), whereas the sampled-preferred ordered root has no negative physical
curvature within tolerance.  Rotated ordered roots have the same scalar
thermodynamics and Hessian spectrum within finite-difference tolerance.  A
direct semi-grand directional second derivative independently reproduces the
response-Hessian curvature.

Coexistence is solved at one `mu_s^R` by eliminating the isotropic density at
equal physical monomer multiplier and then finding the fixed-sign residual

```text
R_Pi = Pi_I - Pi_N.
```

Only adjacent valid samples may bracket pressure.  Bisection continues from the
more strongly ordered high-density endpoint and enforces the complete
fixed-frame nonconstant harmonic vector.  This gate is conservative: a drifting
but physically equivalent global rotation may be rejected, while an inequivalent
branch switch cannot pass by sharing low-order invariants.  The final continuation root is reclassified against all sampled
competitors.

## Degree-4 benchmark

Controls:

```text
beta J = 0, L0 = 1, D = 0.05, Ds = 0.1,
lp = 10, U = 0, mu_s^R = -4.
```

| quantity | isotropic | nematic |
|---|---:|---:|
| molecular density | 21.33248128 | 23.51039982 |
| solvent density | 0.01247763 | 0.01201541 |
| mean aggregate length | 5.55221174 | 6.86530801 |
| tail exponent | -0.19858315 | -0.14324295 |
| second-rank order norm | 0 | 0.49587326 |

Additional diagnostics:

```text
mean-length ratio N/I       = 1.23649967
tail-enrichment exponent    = 0.05534020
monomer multiplier residual = -3.18e-13
pressure residual           = 1.13e-10
maximum signature step      = 0.05749
```

The old degree-16, finite-`Lmax` axisymmetric benchmark reported approximately
`M_I=21.27`, `M_N=23.65`, and order `0.515` after length refinement.  The new
degree-4 full-sphere result lies inside the documented finite-cutoff/modal
uncertainty but should not be identified with its last digits.

## Reservoir and modal evidence

The complete checker reran root competition, full Hessians, pressure bisection,
and final root reclassification for each entry below.

| degree | `mu_s^R` | `M_I` | `M_N` | `rho_s,I` | `rho_s,N` | `<n>_N/<n>_I` | `S_2` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | -6 | 21.332585 | 23.510362 | 0.0016887 | 0.0016262 | 1.236491 | 0.495868 |
| 4 | -4 | 21.332481 | 23.510400 | 0.0124776 | 0.0120154 | 1.236500 | 0.495873 |
| 4 | -2 | 21.331716 | 23.510683 | 0.0921684 | 0.0887536 | 1.236566 | 0.495914 |
| 8 | -4 | 21.273190 | 23.646574 | 0.0124908 | 0.0119873 | 1.258617 | 0.514666 |

All pressure residuals are below `1e-8`, multiplier residuals are below
`4e-13`, and all aggregate tails remain strictly negative.  The nematic phase
contains less solvent at each reservoir value and has a less negative aggregate
tail.  Thus long-chain enrichment and solvent exclusion have the same sign.

Across `mu_s^R=-6` to `-2`, solvent density changes by more than a factor of 50,
but the degree-4 binodal and fractionation ratio move only weakly.  For these
small hard-body cross coefficients, explicit spherical solvent is therefore a
controlled perturbation, not the source of the I-N transition or length
fractionation.

Increasing the full-sphere basis from degree 4 to degree 8 shifts the ordered
density, order, and mean-length ratio appreciably and recovers the refined
axisymmetric finite-cutoff benchmark to its quoted precision.  This is evidence
that exact length summation removed the `Lmax` ambiguity.  It is not a proof of
angular modal convergence: degree 12 or an independent angular representation
is still required for that stronger claim.

## Exact fractionation law

For either phase, the requested integer-length population is reconstructed as

```text
rho_n = a exp(log Q_n(h) - lambda_eff n).
```

At coexistence, lengths through `n=300` reconstruct both aggregate and molecular
moments to better than `1e-10`.  The nematic mean length is larger, and its less
negative tail gives exponentially increasing long-chain enrichment.  The
closed-parent solvent density follows the same phase-volume lever rule as the
molecular density at fixed reservoir chemical potential.

## Claim boundary

Within the globally certified monotone scalar-activity regime, this closes
explicit spherical solvent at second virial order for exact aggregate lengths
and a finite, full-`S^2` harmonic basis.  It does not yet
establish modal convergence, and it does not include salt, counterion-specific
forces, crowding, FMT corrections, or a chromonic material fit.  Those mechanisms
must not be inferred from the hard-sphere solvent partition found here.
