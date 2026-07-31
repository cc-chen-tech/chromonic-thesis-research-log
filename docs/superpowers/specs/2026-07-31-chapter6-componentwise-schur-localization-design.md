# Chapter 6 Componentwise Schur Localization Design

## Objective

Determine exactly what additional information is required to upgrade the
conditional scalar Schur correction from the `L60-L200` transport package to
the preselected asymmetric `P2468` coordinate box.

The current scalar data are

```text
a = low response bound
d = high response bound
b^2 <= a d
y = pure-high source residual
```

and imply a low correction radius

```text
r_L = b y / ((1-a)(1-d)-b^2).
```

They do not determine the direction or signs of the four low coordinates.
This package records that information boundary, derives the sharp cross
response target needed by the narrowest box coordinate, and tests whether
harmonic separation above a finite cutoff reaches that target.

## Alternatives

### A. Treat the scalar correction norm as a coordinatewise box bound

This is invalid for an asymmetric box.  A Euclidean norm bound implies
membership only in a symmetric coordinate cube containing the corresponding
ball.  It cannot prove that the `P2`, `P4`, or `P6` correction has the
preselected negative sign.

### B. Shrink a symmetric four-dimensional interval box

The direct `L200` interval evaluation at radius `0.00075` remains open and
produces a scalar Schur correction larger than the symmetric box radius.
Further blind subdivision would add computation without identifying the
missing theorem.

### C. Separate scalar necessity from source-specific harmonic transport

This is the selected approach.  First prove that scalar PSD data alone are
insufficient for an asymmetric box.  Then derive the exact cross-response
ceiling needed for the narrowest coordinate.  Finally split the high source
at a harmonic cutoff and use the existing high-resolvent theorem to test the
strictly exterior sector.  Any finite buffer or fixed-mass term not covered
by that theorem remains an explicit open budget.

## Scalar Information Theorem

For any unit vector `u` in the four-dimensional low space, define

```text
K_LL = a u u^T
K_LH = b u
K_HH = d.
```

When `b^2 <= a d`, this block response is positive semidefinite.  For a
pure-high residual `(0,y)`, the low correction is `r_L u`.  Therefore scalar
two-block data permit every low direction and every sign pattern.  They
certify only the closed Euclidean ball of radius `r_L`.

An asymmetric coordinate box is not certified from scalar data unless it
contains that complete ball.  In particular, a coordinate interval touching
zero on only one side cannot contain a positive-radius Euclidean ball.

## Sharp Cross Ceiling

Let `s > 0` be the maximum allowed low correction norm.  The condition

```text
b y / ((1-a)(1-d)-b^2) <= s
```

is equivalent to

```text
s b^2 + y b - s (1-a)(1-d) <= 0.
```

The largest admissible nonnegative cross response is

```text
b_max =
  (-y + sqrt(y^2 + 4 s^2 (1-a)(1-d))) / (2s).
```

For the current preselected `P2468` box, the narrowest magnitude is
`s=R/16=0.00028125`.  With the frozen `L200` scalar inputs, this gives
`b_max=0.02111100795120718`, while the generic PSD cross bound is
`sqrt(a d)=0.05535511829478831`.

## Harmonic Exterior Split

Pad the identical `P60` source field with zeros and form the conditional
projected-generator isolation at cutoff `L`.  The exterior source begins at
degree `2L+2`, so the exact Legendre triangle rule gives

```text
P_L V_high P_L = 0.
```

The high-row resolvent theorem then bounds the one-high mixed principal
second derivative.  Evaluate the smallest tested cutoff that satisfies

```text
principal_second_factor <= b_max.
```

The intended cutoff is `L=120`, with exterior degree `P242`.  `L=100/P202`
is retained as a negative control.  This is a targeted theorem gate, not a
new base-state grid.

The harmonic result controls only the principal-eigenvalue channel.  It does
not by itself include the fixed-molecular-mass envelope reduction, the full
annealed all-length aggregate, or any finite source sector below the exterior
cutoff.

## Claim Boundary

The checker may certify:

```text
scalar_psd_information_insufficient=1
sharp_cross_target_derived=1
principal_exterior_cross_target_met=1
```

It must keep the following false until an independent fixed-mass all-length
one-high response theorem and its source decomposition are supplied:

```text
componentwise_correction_localized
localized_transport_certified
finite_angular_transport_certified
uniform_l200_low_block
nonzero_p10_base
nonzero_p12_plus_base
continuum_source
continuum_coercivity
full_sphere
```

Smoke mode is structure-only and cannot claim authoritative evaluation.
Full mode must recompute the frozen source and conditional high-resolvent
data.  Any failure or broad-claim promotion exits nonzero.

## Verification

1. Unit tests construct adversarial PSD blocks in multiple low directions and
   verify that the correction direction is arbitrary.
2. Unit tests check the closed-form cross ceiling against the exact Schur
   inverse and reject invalid inputs.
3. Checker tests require `L100/P202` to miss the target and `L120/P242` to
   meet it.
4. Every broad physical or continuum flag is fail-closed.
5. Focused tests, the complete Chapter 6 regression, paper and claim-ledger
   checks, and `git diff --check` run on the frozen head before PR creation.
