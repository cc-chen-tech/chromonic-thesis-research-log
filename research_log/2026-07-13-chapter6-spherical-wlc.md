# Chapter 6 Full-Sphere Annealed WLC Closure

## Problem Closed In This Stage

The previous Chapter 6 extension allowed arbitrary aggregate orientations but
treated every aggregate as internally rigid. Chapter 5 included WLC bending,
but only in an axisymmetric even-Legendre basis. This stage joins the two:

> a homogeneous annealed WLC fluid on full `S^2`, with every real apolar
> spherical-harmonic mode and every integer aggregate length included in one
> finite-modal spectral theory.

This is a homogeneous-phase closure. It is not yet a full-sphere I-N binodal.

## Real-Harmonic Transfer Operator

Use normalized measure `dmu_0=dOmega/(4 pi)` and real harmonics satisfying

```text
int Y_lm Y_l'm' dmu_0=delta_ll' delta_mm',
Y_00=1.
```

Every `m=-l,...,l` is retained for even `l<=L`. The WLC generator is

```text
A_ab=-l_a(l_a+1)/(2 l_p) delta_ab
     -sum_(c>0) h_c int Y_c Y_a Y_b dmu_0.
```

At `L=4` the basis contains 15 modes: one `l=0`, five `l=2`, and nine
`l=4`. On the `20 x 48` sphere rule, the measured errors are

```text
Gram error                  5.22e-15
antipodal error             7.77e-15
G_0-I error                 5.22e-15
```

The real `m=2` convention reproduces
`Y_22=sqrt(15)(x^2-y^2)/2`.

## Axisymmetric Limit

If all `m!=0` fields vanish, multiplication by an `m=0` field preserves each
`m` block. The constant initial state lies in the `m=0` block, so the full
sphere propagator must reduce to Chapter 5 exactly.

The largest difference among the `m=0` generator block, partition factors, and
segment harmonic coefficients is

```text
8.70e-14.
```

This is stronger than comparing one final order parameter: it checks the
transfer operator itself.

## Exact Infinite Aggregate-Length Sum

After diagonalizing `A`, define

```text
x_i=epsilon_i-lambda_e.
```

The exact geometric resolvent gives

```text
N=a sum_i p_i^2 exp(x_i)/(1-exp(x_i)),
M=a sum_i p_i^2 exp(x_i)/(1-exp(x_i))^2,
K_2=a sum_i p_i^2 exp(x_i)(1+exp(x_i))/(1-exp(x_i))^3.
```

All molecular harmonic moments follow from the divided difference of the first
geometric function. No production calculation enumerates chain lengths.

For a nonaxisymmetric `l=2+l=4` field, reconstruction with explicit lengths
`n=1,...,500` gives a maximum population/moment difference of

```text
3.33e-16.
```

The finite-modal tail is accepted only when
`max_i(epsilon_i-lambda_e)<0`. Mathematically negative tails whose first three
moments overflow floating point are reported as unrepresentable rather than
physical solutions.

The finite-length propagator also uses the exact stable divided difference

```text
exp[n(max(epsilon_i,epsilon_j)-epsilon_max)]
*{-expm1[-n|epsilon_i-epsilon_j|]}/|epsilon_i-epsilon_j|,
```

with its analytic diagonal limit. A regression at contour length `1e12` and
spectral gap `1e-12` closes to `2e-15` relative tolerance. This matters in the
same high-rigidity, long-chain regime where a gap-only near-degeneracy test can
produce percent-level errors.

## Unified Thermodynamic Ledger

For finite spherocylinders,

```text
b=pi D^2,
c=2 pi D^3/3,
g=D.
```

The aggregate activity and nonconstant field residuals are

```text
R_a=log a+beta J+bM+2cN,
R_h,lm=h_lm-2gM k_l s_lm+1_(l=2) U M s_lm/5.
```

The physical monomer multiplier is

```text
lambda=lambda_e-bN-2gM k_0.
```

The free energy contains, in one ledger,

```text
f_id+stack=N(log a-1+beta J)-lambda_e M-M sum h_lm s_lm,
f_hard=bNM+cN^2+gM^2 sum k_l s_lm^2,
f_MS=-U M^2 sum_(m=-2)^2 s_2m^2/10.
```

At a stationary root,

```text
Pi=N+f_hard+f_MS=-lambda M-f.
```

With `b=c=0`, `g=excluded_volume_scale`, the full-sphere `m=0` ledger agrees
with the Chapter 5 infinite WLC root within `5e-10`.

## Isotropic Spherocylinder Limit

An isotropic free-end WLC has `Q_n=1` for every persistence length, so its
length distribution must equal the rigid isotropic distribution. This holds
for `l_p=(0.5,7,1000)`:

```text
population/end-cap/ideal error       2.22e-16
analytic angular hard error          5.90e-16
```

The WLC harmonic ledger uses the analytic Onsager constant `k_0=pi/4`. The
rigid direction-grid evaluator uses a finite quadrature average. At `20 x 48`
their difference is `8.15e-5`; this is an angular cutoff error, not a WLC or
length-sum error. Independent direction-grid refinement gives

```text
12 x 36     2.90e-4
20 x 60     6.47e-5
28 x 84     2.39e-5
```

## Nonaxisymmetric Ordered Root

A rotated real-`l=2` seed at the numerical stress-test parameters
`M=0.5`, `D=0.05`, `J=0.4`, `l_p=10`, `U=40` converges to

```text
maximum Euler residual               9.55e-9
S_2                                  0.8014
nonaxisymmetric field norm           5.60
tail exponent                       -0.4948
pressure identity error             -1.89e-9
```

The large `U` value is a solver and symmetry test, not a material fit. Rotating
the initial director from the `z` axis to a generic direction changes the four
scalar diagnostics `(f,Pi,S_2,tail)` by at most `1.24e-11`. The root is a
stationary solution; no global-minimum claim is made.

## Controlled Rigid Limit

For one smooth nonaxisymmetric `l=2+l=4` field, compare the WLC resolvent to the
pointwise rigid geometric population. The maximum error in aggregate density
and the first six molecular harmonics is

| Harmonic cutoff | Persistence length | Error |
|---:|---:|---:|
| 2 | 5 | `9.13e-2` |
| 4 | 50 | `1.39e-2` |
| 6 | 5000 | `1.84e-4` |

The joint sequence converges toward the rigid population. It does not by
itself separate the `l_p->infinity`, `L->infinity`, and continuous-quadrature
limits. Those limits must be refined independently before a continuum theorem
or publication-level convergence claim.

## What This Changes In The Thesis Gap Map

The Chapter 6 arbitrary-orientation problem is no longer restricted to rigid
aggregates: its homogeneous WLC transfer equation, exact annealed length sum,
and unified Onsager/Maier-Saupe/spherocylinder free energy are now executable.

The remaining mainline tasks are:

1. classify competing full-sphere WLC stationary roots and their curvature;
2. continue isotropic and ordered states to an equal-chemical-potential,
   equal-pressure binodal;
3. perform independent `L`, sphere-quadrature, and persistence refinements;
4. only then add solvent/salt/counterion/crowding mechanisms from one derived
   free-energy contribution at a time.

## Reproduction

```bash
PYTHONPATH=src:. python scripts/check_chapter6_spherical_wlc.py
```

The checker reports basis normalization, axisymmetric projection, exact length
sum, isotropic spherocylinder limit, ordered stationarity, rotation covariance,
rigid-limit trend, angular cutoff, and pressure identity as separate gates.
