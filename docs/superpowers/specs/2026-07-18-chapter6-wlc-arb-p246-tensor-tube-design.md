# Chapter 6 WLC Arb P246 Tensor Tube Design

## Objective

Enclose the complete symmetric fixed-mass fourth-response tensor on the
three-dimensional interaction-energy subspace spanned by `P2`, `P4`, and
`P6`, uniformly over the physical Euclidean energy ball

```text
B_E = {x in R^3 : ||x||_2 <= r_E},
r_E = 0.012319963762320947.
```

The result must include all aggregate lengths and all mixed tensor entries.
Axis tubes, coordinate faces, and sampled directions are diagnostics only and
cannot promote the three-mode ball claim.

## Physical coordinates

Let

```text
D_j = -sqrt(w_j) G_j,  j in {2,4,6},
B(x,lambda) = B_source + sum_j x_j D_j - lambda(x) I.
```

The weights and Gaunt matrices must be rebuilt from the authoritative L60
source.  Arb row-norm bounds must mechanically verify each direction matrix
and every cell generator displacement.  No hard-coded interaction embedding
may replace this source binding.

The live direction-norm diagnostics are

```text
||D_2|| <= 1.9287297494689455,
||D_4|| <= 0.7388523781570242,
||D_6|| <= 0.49997246674861073.
```

These values may choose anisotropic cell widths, but only Arb enclosures may
enter a certificate.

## Why direct tensor reconstruction

The P2 segment package bounds one diagonal fourth derivative and then applies
the general polarization constant

```text
4^4 / 4! = 10.6666666667.
```

That proof is valid but loses most of the available budget through interval
wrapping and polarization.  A source-center feasibility calculation using 15
Arb directional jets instead gives

```text
P246 fourth-tensor Frobenius upper diagnostic = 0.774947545143485
radius charge                                 = 0.009547325673867313.
```

This diagnostic is not a whole-ball certificate.  It shows that reconstructing
the tensor components directly is materially sharper than applying a global
polarization factor to the widest P2 cell.

## Exact 15-direction frame

A symmetric fourth tensor in three dimensions has 15 independent components.
Use the integer directions

```text
(1,0,0), (0,1,0), (0,0,1),
(1,1,0), (1,-1,0), (1,2,0),
(1,0,1), (1,0,-1), (1,0,2),
(0,1,1), (0,1,-1), (0,1,2),
(1,1,1), (1,1,-1), (1,-1,1).
```

For each integer vector `v`, evaluate the normalized directional derivative

```text
q(v) = T[v/||v||, v/||v||, v/||v||, v/||v||]
```

and recover the unnormalized homogeneous polynomial value by

```text
P(v) = ||v||^4 q(v).
```

For multi-indices `alpha=(a,b,c)`, `a+b+c=4`, define

```text
A[v,alpha] = 4!/(a! b! c!) v_2^a v_4^b v_6^c.
```

The declared 15 by 15 matrix is nonsingular.  Its inverse contains exact
rational entries with denominators at most 24.  Store the inverse as integer
numerator/denominator pairs and test the exact identity `A_inverse A = I`.
Never invert this matrix in binary64 in the certificate path.

The component intervals are

```text
T_alpha = sum_v A_inverse[alpha,v] P(v).
```

If `U_alpha = sup |T_alpha|`, then the symmetric tensor satisfies

```text
||T||_op <= ||T||_F
         <= sqrt(sum_alpha [4!/(a!b!c!)] U_alpha^2).
```

All endpoint conversion, products, sums, and the final square root must be
rounded outward.

## Parameterized base cells

For a coordinate box `X=X2 x X4 x X6`, enclose

```text
F(X,lambda) = z sum_(n>=1) n Q_n(X,lambda) - rho,
chi(X,Lambda) = -partial_lambda F(X,Lambda) > 0.
```

With a point predictor `lambda_p`, require the parameterized interval-Newton
inclusion

```text
N(X,Lambda) = lambda_p + F(X,lambda_p)/chi(X,Lambda)
              subset interior(Lambda).
```

This proves one fixed-mass multiplier for every base point in `X`.  The Newton
graph enclosure becomes the order-zero multiplier ball for all 15 directional
jets.  For each normalized direction, recursively enclose `lambda_1` through
`lambda_4`, require every substituted mass coefficient to contain zero, and
include the analytic `n>200` tail.

The tail gap must be derived cell by cell from an Arb upper bound on

```text
||sum_j X_j D_j|| + sup_Lambda |lambda-lambda_source|.
```

The gap used in a cell must not be inferred from its midpoint or from the
smaller Newton image alone.

## Ball cover

Start from the bounding cube `[-r_E,r_E]^3`, but retain only boxes whose closed
hull intersects `B_E`.  A box intersects the ball exactly when

```text
sum_j min_{x in X_j} |x|^2 <= r_E^2.
```

The retained boxes cover the physical ball.  Their corners may lie outside the
ball; therefore every cell must use its full box generator displacement when
deriving the spectral gap.  Treating a box as `box intersect ball` while using
only the ball radius in interval arithmetic is invalid.

Use adaptive anisotropic refinement.  The initial resolution may inherit 32
P2 slabs and use much coarser P4/P6 widths, but no fixed mesh count is part of
the claim.  Refine a cell when Newton interiority, susceptibility, mass
residual, tensor width, or budget gates fail.

## Budget

Let `M4` be the maximum outward Frobenius upper bound over all retained cells.
The third-response tensor variation on the physical ball obeys

```text
Delta C_246 <= r_E M4.
```

Compare this charge with the `r_h=0.025` finite-response allowance

```text
A_finite = 28.3361150295,
```

which already excludes the analytic `n>200` length tail.  Do not substitute
the separate `r_h=0.07` diagnostic allowance `9.62615790651`; it belongs to a
different working ball and ledger.

## Architecture

1. Add a generic directional fixed-mass jet that constructs
   `sum_j u_j D_j` directly from live Gaunt matrices and weights in Arb.
   Preserve the existing P2 public API as a reduction wrapper.
2. Add an exact 15-direction reconstruction module with no source or claim
   knowledge.
3. Add a P246 center checker.  It certifies the directional frame, all-length
   jets, exact rational reconstruction, and center Frobenius bound.
4. Add P246 parameterized box cells and an adaptive physical-ball cover.
5. Add a source checker that ties every direction, radius, cell gap, and budget
   to the authoritative source.

Do not build a dense 35-block, 1085 by 1085 multivariate matrix exponential.
The 15 univariate order-four jets reuse the validated 155 by 155 block
primitive and avoid the cubic dense-matrix cost.

## Claim boundary

The staged flags are

```text
p246_center_tensor_enclosed
p246_ball_tensor_tube_enclosed
source_specific_p246_ball_certified
```

The center flag cannot imply either ball flag.  The generic ball tube receives
source bounds as assumptions and cannot promote the source-specific flag.  A
full checker may promote only `source_specific_p246_ball_certified` after live
source, cover, gap, and budget gates all pass.

Even a successful P246 ball proof must keep these flags false:

```text
finite_angular_interval_certified=0
finite_low_tensor_certified=0
finite_low_block_certified=0
low_projection_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The omitted `P8` through `L60` directions and the continuum angular tail need
separate analytic transfer bounds before any broader promotion.

## Required tests

- Exact rational frame identity and synthetic tensor round trip.
- Scalar analytic mixed-polynomial round trip with Arb intervals.
- P2 reduction encloses the committed P2 coefficients and response.
- Coordinate permutation relabels reconstructed components exactly.
- Center full checker closes only the center flag.
- Cell Newton image is strictly interior and susceptibility is positive.
- All 15 directional jets have four zero-containing mass residuals.
- Ball/cube intersection and cover tests include axes, faces, and corners.
- Failure gates reject stale source weights, unsafe cell gaps, uncovered ball
  regions, inward tensor arithmetic, budget overruns, and broader claims.
- Base Python imports and skips optional Arb operations; Flint executes the
  complete arithmetic tests.
