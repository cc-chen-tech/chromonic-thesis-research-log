# Chapter 6 WLC source-contraction design

## Objective

Reduce the remaining axisymmetric source enclosure from a generic
Newton--Kantorovich problem to a positive susceptibility block estimate.  The
package must establish the exact block inequality and quantify the finite
low-block/high-tail budget without promoting a finite-difference Jacobian to a
continuum source proof.

## Fixed-density reduction

Write the finite stationary equations as

```text
F(h, lambda) = (F_h, F_M) = 0.
```

The mass derivative is strictly negative.  Eliminating `lambda` by the mass
constraint gives the reduced field Jacobian

```text
J_red = J_hh - J_hlambda J_Mh / J_Mlambda.          (1)
```

Let

```text
a_l = -2 d M kappa_l + (u M/5) 1_(l=2) > 0.        (2)
```

The reduced fixed-point response is `T'=I-J_red`.  Fixed-density covariance is
positive semidefinite, so

```text
B = diag(a)^(-1/2) T' diag(a)^(1/2)                 (3)
```

is self-adjoint and positive semidefinite in the exact theory.

## Low/high block theorem

Split the even harmonics at an even cutoff `L`.  For the positive block
operator

```text
B = [[B_LL, B_LH], [B_HL, B_HH]] >= 0,
```

Cauchy--Schwarz for positive forms gives

```text
||B_LH|| <= sqrt(||B_LL|| ||B_HH||),                (4)
||B|| <= ||B_LL|| + ||B_HH||.                       (5)
```

The continuum occupation theorem supplies `q_H >= ||B_HH||`.  The finite
low-block calculation supplies a center diagnostic `q_L`.  Therefore

```text
q_center <= q_L + q_H.                              (6)
```

Equation (5) is an exact continuum reduction.  The numerical `q_L` remains a
finite diagnostic until its derivative and floating-point remainders are
outwardly enclosed on a neighborhood.

## Tail residual and candidate radius

Positivity of the exact segment density gives the interaction-weighted tail
residual

```text
||R_H||_(a^-1)^2
 <= sum_(l>L) a_l (2l+1)
 = epsilon_L.                                      (7)
```

For `l>L>=2` the Maier--Saupe term vanishes, and `epsilon_L` is exactly the
existing stationary-field `L-infinity` tail sum.  If a uniform contraction
`q<1` were available on the ball, then

```text
||delta h||_(a^-1) <= sqrt(epsilon_L)/(1-q),
||delta h||_infinity <= epsilon_L/(1-q).            (8)
```

The second number is compared with the continuum occupation radius.  It is a
candidate invariant-ball budget, not yet a proof, because this package does
not enclose variation of `B_LL` over the ball.

Fix a working field radius `r=0.08`.  Re-evaluate the continuum high response
with total comparison error `epsilon_L+r`.  The invariance inequality

```text
epsilon_L/(1-q_L(r)-q_H(r)) <= r
```

is equivalent to the explicit next-proof target

```text
q_L(r) <= 1 - epsilon_L/r - q_H(r).                 (9)
```

Subtracting the finite center response gives the maximum low-block variation
that a later outward enclosure may spend.

## Production schedule

Continue the corrected ordered source through

```text
L = 60, 80, 100, 120.
```

At every cutoff use central Jacobian steps

```text
3e-6, 1e-6, 3e-7.
```

Report residual, mass slope, whitening symmetry defect, minimum response
eigenvalue, center low response, continuum high response, block sum, tail
residual, candidate field-error bound, and occupation radius.

## Interfaces

Create `src/chromonic/chapter6_wlc_source_contraction.py` with:

- `Chapter6FixedDensitySusceptibilityBlock`;
- `Chapter6SourceContractionBudget`;
- `Chapter6SourceContractionBallTarget`;
- `evaluate_chapter6_fixed_density_susceptibility_block(...)`;
- `evaluate_chapter6_source_contraction_budget(...)`;
- `evaluate_chapter6_source_contraction_ball_target(...)`.

Create `scripts/check_chapter6_wlc_source_contraction.py` with smoke `L=60`
and full `L=60,80,100,120` schedules.

Create `tests/test_chapter6_wlc_source_contraction.py` with Schur-complement,
whitening, positive-block, production-schedule, invalid-input, and injected
claim-boundary checks.

## Claim boundary

This package establishes:

- fixed-density covariance positivity;
- the exact positive-block inequalities (4)-(5);
- the exact tail residual conversion (7)-(8);
- a stable finite low-block diagnostic and a continuum high-block bound.

It must retain:

```text
finite_low_block_certified=0
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The next package must outwardly enclose the low-block variation over the
candidate ball.  If that closes, Banach contraction replaces the more general
`Y/Z1/Z2` Newton proof for this axisymmetric source.
