# Chapter 6 Small-Box Source Bridge Design

## Goal

Replace the failed radius-`0.0045` symmetric Cartesian enclosure by the
smaller symmetric low-coordinate box forced by the existing Schur magnitude
target, then isolate the exact finite-band cross-response condition that
remains before a continuum-source existence theorem can be attempted.

## Scope

This package is restricted to the authoritative axisymmetric annealed-WLC
source at fixed molecular density. It reuses:

- the degree-200 projected source and its continuum occupation residual;
- the direct fixed-mass P2468 box evaluator;
- the sharp scalar Schur magnitude theorem;
- the certified P242+ fixed-mass exterior cross bound from PR #33.

It does not add P14/P16 source coordinates, subdivide the 478-leaf P2468
cover, or start a new high-mode grid.

## Approaches Considered

### 1. Recompute the full radius-0.0045 symmetric box

Rejected. The existing calculation fails because Cartesian interval wrapping
makes the mass susceptibility contain zero. Repeating the same box at higher
precision does not address that information loss.

### 2. Use the global positive block majorant

Rejected. The existing marked comparison gives a low response of about
`33.97`, while the admissible response is below one. The failure is caused by
discarded fixed-mass and path correlations, not by insufficient sampling.

### 3. Localize to the Schur-forced small box

Selected. The scalar cross target limits each low coordinate to

```text
s = 0.0045 / 16 = 0.00028125.
```

The direct degree-200 interval calculation closes on
`[-s,s]^4`. Its low response is then used to recompute the sharp total cross
ceiling. Orthogonality of the finite P10-P240 sector and the P242+ exterior
sector converts the already certified exterior cross into a downward-rounded
finite-band target.

## Mathematical Contract

Let

```text
a = uniform fixed-mass P2468 response on [-s,s]^4,
d = high response on the working occupation ball,
y = projected high-sector source residual,
b = total low/high cross response.
```

For a pure high residual, the low Schur correction obeys

```text
r_L = b y / ((1-a)(1-d)-b^2).
```

The scalar target computes the largest `b_total` for which `r_L <= s`.
With orthogonal high sectors,

```text
b_total^2 = b_10_240^2 + b_242_plus^2.
```

Therefore the largest admissible finite-band response is

```text
b_10_240_max =
  sqrt_down(b_total^2 - b_242_plus^2).
```

The package closes only when the L200 small box and P242+ prerequisite are
authoritative and the subtraction remains positive.

## Outputs

The checker records:

- small-box radius and L200 spectral-gap lower bound;
- uniform L200 low-response upper bound on the small box;
- revised total cross ceiling;
- certified P242+ cross upper;
- derived P10-P240 cross target;
- center finite-difference P10-P200 cross diagnostic and diagnostic margin;
- explicit false flags for the unproved finite-band, continuum-source,
  coercivity, and full-sphere claims.

The center diagnostic is not an interval certificate and cannot set a theorem
flag.

## Failure Semantics

The checker fails closed if:

- the authoritative source or small L200 box does not close;
- the small-box response is not below the Schur admissibility threshold;
- the P242+ prerequisite is absent or exceeds the revised total target;
- outward/downward arithmetic identities do not replay;
- any broad claim flag is promoted.

## Testing

Unit tests cover:

- downward orthogonal remainder arithmetic;
- rejection when the exterior bound exhausts the total target;
- exact claim-boundary semantics;
- checker failure on a non-authoritative small box;
- checker failure when a broad claim is promoted.

The authoritative checker recomputes the small L200 box from the frozen source
and replays the PR #33 exterior theorem.

## Claim Boundary

Closed by this package:

```text
small symmetric L200 low box                   = 1
revised total Schur cross target               = 1
P242+ exterior cross prerequisite              = 1
finite P10-P240 cross target derived           = 1
```

Still open:

```text
finite P10-P240 cross certified                = 0
nonzero P10 base                               = 0
nonzero P12-or-higher base                     = 0
finite-angular to continuum source lift        = 0
continuum source                               = 0
continuum coercivity                           = 0
full-sphere orientation                        = 0
```
