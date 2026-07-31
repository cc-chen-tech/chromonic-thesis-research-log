# Chapter 6 fixed-mass one-high transport design

## Scope

Close one theorem gate left open by the frozen componentwise Schur package:
the fixed-molecular-mass, all-chain-length response with one unit exterior
`P242+` direction and one unit low `P2468` direction.

This package does not add a `P14` or `P16` base-state grid. It does not claim
component signs, a nonzero high-mode base, continuum coercivity, or
full-sphere stability.

## Exact identity

For

```text
F(f) = A(f, lambda(f)) + rho lambda(f),
```

the mass constraint `A_lambda = -rho` gives

```text
D_h D_v F = A_hv + A_h_lambda lambda_v.
```

Equivalently, after substituting the already constrained low path
`G(v) - lambda(v) I`, the one-high derivative is taken at fixed multiplier
and then differentiated once in the low direction. No derivative of
`lambda` containing the high direction occurs.

For the annealed transfer

```text
B = exp(G - lambda I),  R = (I - B)^(-1),
```

the all-length one-high response is

```text
R (D_h B) R.
```

Differentiating this expression once along the constrained low path gives the
required fixed-mass cross response.

## Why the generic contour bound is insufficient

At the frozen `L120/P242` cutoff, the principal mixed derivative bound is

```text
0.0185399661727937.
```

The sharp Schur magnitude ceiling is

```text
0.0211110079512079,
```

leaving only

```text
0.00257104177841422.
```

Using the existing generic Riesz projector bounds gives a projector/envelope
allowance near `0.1393`, so that route fails by more than a factor of fifty.
The failure is a localization loss, not evidence that the physical response
is large.

## Marked shell majorant

The source generator is banded by the retained `P60` source field. Split the
axisymmetric angular space into consecutive degree shells and retain a final
diffusion-dominated tail. For every shifted generator in the certified
source-adjacent low-mode neighborhood, construct a Metzler comparison matrix
`M` from:

1. certified spectral uppers on diagonal shells;
2. certified rectangular block-norm uppers off diagonal;
3. the low-mode operator-ball displacement and multiplier displacement;
4. the structured stationary-source angular tail;
5. the exact rotational-diffusion bound on the infinite final shell.

For a high direction normalized in multiplication-operator norm,

```text
V_h = -G_242 / sqrt(2 * 242 + 1),
```

the Legendre triangle rule makes the low-low block exactly zero. The same
selection zeros and unit block bounds hold for every operator-norm-one linear
combination supported on `P242+`; this is the norm convention already used by
the frozen principal-channel target. A block-norm matrix `H` retains the
remaining allowed shell transitions. The constrained low direction is bounded
by a block matrix `C` that includes the low generator direction and the
certified first multiplier derivative.

The block Dyson expansion implies that every endpoint path in the physical
semigroup is dominated term by term by the corresponding path in
`exp(M + t C + s H)`. Arb matrix-exponential jets and the exact resolvent
identity then enclose the infinite chain-length sum before absolute values
are taken.

## Certification target

The new checker may set a narrow flag

```text
fixed_mass_p242_cross_certified = true
```

only when all of the following are reproduced from authoritative inputs:

1. the source-adjacent low-mode cell is closed;
2. every finite shell spectral and block norm is enclosed;
3. the stationary-source angular tail is included;
4. the comparison spectral upper is negative;
5. the Arb order-one one-high jet is enclosed;
6. the resulting fixed-mass cross upper is below the sharp Schur ceiling.

The following broader flags remain false:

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

The package is therefore a fixed-mass cross-tensor theorem, not a complete
continuum source or phase-stability theorem.
