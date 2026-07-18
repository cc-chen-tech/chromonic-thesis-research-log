# Chapter 6 Arb P2 segment tube

## Result

The complete fixed-mass P2 interaction-energy segment

```text
|t| <= 0.012319963762320947
```

is now covered by 32 parameterized interval-Newton cells.  Every cell encloses
one multiplier root for every coordinate in that cell, all four implicit
multiplier derivatives, and the corresponding all-length fourth response.

The authoritative result is

```text
cell count                         = 32
reference spectral gap             = 0.22471483679211543
whole-ball working spectral gap    = 0.17471483679211541
live interaction embedding         = 2.0292267479275656
Arb P2 direction-norm upper        = 1.92872974947
maximum coordinate-field shift     = 0.0237618806208
maximum multiplier-image shift     = 0.0172077626428
maximum multiplier-domain shift    = 0.0179989586689
maximum total generator shift      = 0.0417608392897
working field radius               = 0.025
minimum Newton interior margin     = 0.000789307718151
maximum Newton-image radius        = 0.000552791284463
minimum cell fourth upper bound    = 181.802843928
maximum cell fourth upper bound    = 188.658307195
polarization constant              = 10.6666666667
P2 segment tensor-variation charge = 24.7921440864
available finite outward allowance = 28.3361150295
remaining outward allowance        = 3.54397094310.
```

Thus the entire P2 segment, rather than only the center derivative, fits inside
the current outward budget.

## Parametric root proof

For a coordinate cell `T` and multiplier domain `X`, the code encloses

```text
F(T,lambda_p) = z sum_(n>=1) n Q_n(T,lambda_p) - rho
chi(T,X)      = z sum_(n>=1) n^2 Q_n(T,X) > 0
N(T,X)        = lambda_p + F(T,lambda_p)/chi(T,X).
```

Every cell requires

```text
N(T,X) subset interior(X).
```

This is a parameterized interval-Newton inclusion, so it proves a unique
fixed-mass multiplier for every `t in T`.  It is stronger than solving cell
midpoints and checking continuity afterward.

The energy radius is derived from the live interaction embedding and rounded
downward until its outward field image is at most `0.025`.  Independently, Arb
arithmetic bounds the actual tube direction `-sqrt(w_2) G_2` by
`1.92872974947`, below the live total embedding `2.0292267479275656`.  Its
coordinate displacement is therefore only `0.0237618806208`.  The largest
multiplier-domain displacement from the source is `0.0179989586689`, and their
outward sum is `0.0417608392897 < 0.05`, which justifies the complete-domain
degradation

```text
sigma = tau - 2 r_h.
```

The length-tail spectral envelope is therefore valid not only on the Newton
image but on every multiplier domain used to enclose the susceptibility.

## Derivative and response tube

Within each Newton graph enclosure, an auxiliary local coordinate produces
the implicit coefficients `lambda_1,...,lambda_4`.  The susceptibility remains
strictly positive and each substituted mass coefficient contains zero.

The Legendre-transformed fourth response is

```text
D4(T) = 4! [A_4(T) + rho lambda_4(T)] / rho.
```

The finite recurrence sums `n<=200`; analytic geometric moments cover every
`n>200`.  The tube takes the maximum Arb upper endpoint across all cells before
applying polarization and the full energy radius.

Arb row norms are maximized in Arb arithmetic, rather than through a binary64
sorting key.  Every certified Arb upper endpoint and positive product is then
rounded outward; the remaining allowance is rounded downward.  This prevents
one-ulp underestimates from entering the all-length tensor budget.

## Subdivision audit

Wide cells close the root theorem but suffer interval wrapping in the fourth
response.  Uniform refinement gives

| cells | maximum fourth upper | charge | verdict |
|---:|---:|---:|:---|
| 2 | 11641528.5469 | 1529847.57158 | budget open |
| 8 | 2723.99965286 | 357.968821460 | budget open |
| 16 | 589.215869427 | 77.4305937016 | budget open |
| 32 | 188.658307195 | 24.7921440864 | closed |

Only the 32-cell Arb cover is used for the claim.  The refinement table is a
wrapping diagnostic, not a replacement for the final interval proof.

## Claim boundary

Established:

```text
source_specific_p2_segment_certified=1
```

The generic tube result itself sets only `p2_segment_tube_enclosed=1`, because
it receives a spectral-gap scalar as an assumption.  The authoritative checker
promotes the source-specific flag only after independently tying that scalar to
the continuum occupation bound, deriving the energy radius from the live
interaction embedding, and verifying the full coordinate/multiplier domain
stays inside the two-radius generator envelope.  Smoke mode keeps the
source-specific flag false.

Still false:

```text
source_specific_p2_certified=0
finite_angular_interval_certified=0
finite_low_tensor_certified=0
finite_low_block_certified=0
low_projection_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The new flag certifies one complete P2 segment in the retained L60 source.  It
does not control arbitrary combinations of P2, P4, and P6, all 30 retained
directions, or the omitted high-angular block.

## Next step

Build a low-dimensional box tube for `P2,P4,P6`.  A direct Cartesian cover may
be too expensive, so first derive anisotropic radii and mixed derivative bounds
from the center tensor.  The final retained-block proof must then combine that
box with a separate analytic high-angular tail before promoting
`finite_low_tensor_certified`.
