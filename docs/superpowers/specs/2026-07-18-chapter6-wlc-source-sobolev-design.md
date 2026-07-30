# Chapter 6 WLC Source Sobolev Design

## Objective

Replace the universal positivity tail in the Chapter 6 source-contraction
budget by a source-specific Sobolev tail for the projected WLC reference
source.  The result must exploit rotational diffusion, retain exact
infinite-length annealed sums, and keep every unresolved continuum claim
false.

## Reference semigroup

For the projected stationary field `h`, define

```text
B = Delta/(2 l_p) - h - lambda,
psi_t = exp(t B) 1.
```

Let the closed Barta/heat package provide

```text
H   >= ||h||_infinity,
tau > 0,
C   >= sup_(t>=0) exp(tau t) ||psi_t||_infinity.
```

Set

```text
V = H + |lambda|,
W = H - lambda.
```

The heat-semigroup gradient estimate on the unit sphere is

```text
||grad exp(t Delta/(2 l_p))||_(2->2)
  <= sqrt(l_p/(e t)).                                (1)
```

Duhamel's formula gives, for `0<t<=a`,

```text
||grad psi_t||_2
  <= 2 V sqrt(l_p t/e) exp(W t).                    (2)
```

For `t>=a`, apply the same estimate over the final interval of length `a` and
the spectral gap over the preceding interval:

```text
G_a = sqrt(l_p/(e a)) + 2 V sqrt(l_p a/e),
||grad psi_t||_2 <= G_a exp[-tau(t-a)].              (3)
```

The global envelope is

```text
||grad psi_t||_2 <= D exp(-tau t),
D = max(D_short, G_a exp(tau a)),                    (4)
```

where `D_short` is the exact maximum of the right side of (2), multiplied by
`exp(tau t)`, on `0<=t<=a`.

## Annealed source gradient

Let `z` be the recovered aggregate activity.  The ordinary segment marginal
of all integer aggregate lengths is

```text
m(u) = z sum_(n>=1) integral_0^n
       psi_s(u) psi_(n-s)(u) ds.                    (5)
```

With `r=exp(-tau)`, equations (4)-(5) imply

```text
||grad m||_2
  <= 2 z D C sum_(n>=1) n exp(-tau n)
  = 2 z D C r/(1-r)^2.                              (6)
```

For the normalized segment ODF `q=m/M`,

```text
||grad q||_2 <= 2 z D C r/[M(1-r)^2].               (7)
```

No finite length cutoff occurs in (6)-(7).

## Legendre tail theorem

In the orthonormal even basis

```text
phi_l(mu)=sqrt(2l+1) P_l(mu),
q=sum_l q_l phi_l,
```

the exact Sobolev identity is

```text
||grad q||_2^2 = sum_(even l>=2) l(l+1) q_l^2.      (8)
```

For omitted modes `l>L`, the interaction weights are

```text
a_l = 2 d M (-kappa_l).
```

The closed Onsager recurrence makes
`(-kappa_l)/[l(l+1)]` strictly decreasing over positive even degrees.
Therefore

```text
sum_(l>L) a_l q_l^2
 <= 2 d M (-kappa_(L+2))/[(L+2)(L+3)]
    ||grad q||_2^2.                                 (9)
```

Since `-kappa_l ~ l^-3`, the squared interaction-energy residual in (9) is
`O(L^-5)` and its norm is `O(L^-5/2)`.

## Corrected contraction budget

For a center contraction `q_0<1`, define

```text
Y_H1 = sqrt(right side of (9)),
R_E  = Y_H1/(1-q_0),
R_h  = E R_E,
R_generator = 2 R_h,                                (10)
```

where

```text
E^2 = 2 d M kappa_0 + u M.
```

Only `R_generator` may be compared with the continuum occupation radius.  A
positive finite low-block variation budget is a diagnostic target, not a
certificate, until a later package encloses the low derivative tensor and
its remainder outwardly.

## Production controls

Use

```text
beta J = 0.3
d      = 0.7
u      = 0.4
l_p    = 10
a      = 0.6
L      = 80, 120, 160, 200
Barta grid points = 5001
```

The checker must report `tau,C,D,||grad q||_2`, the first omitted Onsager
weight ratio, Sobolev residual, corrected field/multiplier/generator errors,
occupation radius, and the finite low-block variation target.

## Interfaces

Create `src/chromonic/chapter6_wlc_source_sobolev.py` with:

- `Chapter6WLCGradientEnvelope`;
- `Chapter6WLCSobolevSourceTail`;
- `Chapter6WLCSobolevContractionBudget`;
- `evaluate_chapter6_wlc_gradient_envelope(...)`;
- `chapter6_wlc_h1_interaction_ratio(...)`;
- `evaluate_chapter6_wlc_sobolev_source_tail(...)`;
- `evaluate_chapter6_wlc_sobolev_contraction_budget(...)`.

Create `scripts/check_chapter6_wlc_source_sobolev.py`,
`tests/test_chapter6_wlc_source_sobolev.py`, and
`research_log/2026-07-18-chapter6-wlc-source-sobolev.md`.

## Claim boundary

This package may establish the semigroup gradient envelope, exact annealed
geometric sum, Sobolev tail theorem, and corrected source-specific candidate
budget.  It must retain

```text
finite_low_block_certified=0
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The next theorem package must enclose the finite low-block derivative tensor
and the omitted tensor remainder over the selected invariant ball.
