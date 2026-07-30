# Chapter 5 WLC: exact 15-ray multihigh reduction

## Purpose

For four retained low coordinates `x=(P2,P4,P6,P8)` and one selected high
coordinate `h=P_l`, a general symmetric fourth-order tensor has

```text
binomial(5+4-1,4) = 70
```

independent components.  Recomputing all 70 diagonal rays for every high
degree would discard two already certified blocks:

```text
pure low quartic components = 35
exactly one high component  = 20
```

Only the 15 components with two, three, or four high slots remain unknown.
They can be reconstructed from exactly 15 new diagonal rays.

## Exact reduction

Write the full diagonal quartic as

```text
P(x,h) = L(x) + 4 h R(x) + h^2 Q(x) + h^3 B(x) + h^4 d,
```

where:

- `L` is the already reconstructed low quartic;
- `R(x)=T(h,x,x,x)` is the already reconstructed one-high cubic;
- `Q` is an unknown quadratic in the four low coordinates;
- `B` is an unknown low linear form;
- `d` is the pure-high component.

The required rays are:

```text
(0,0,0,0,1)                         one pure-high ray
(+/- e_i,1), i=1,...,4              eight signed axis/high rays
(e_i+e_j,1), 1<=i<j<=4              six pair/high rays
```

First obtain `d=P(0,1)`.  On each axis,

```text
Q_ii =
  [P(e_i,1)+P(-e_i,1)-2 L(e_i)-2 d]/2,

B_i =
  [P(e_i,1)-P(-e_i,1)-8 R(e_i)]/2.
```

The factor eight in the second equation is essential: the full diagonal
quartic contains `4 h R(x)`, and the cubic changes sign between `e_i` and
`-e_i`.

For every pair,

```text
Q_ij =
  P(e_i+e_j,1)
  - L(e_i+e_j)
  - 4 R(e_i+e_j)
  - d - Q_ii - Q_jj - B_i - B_j.
```

All arithmetic in the implementation is exact rational interval arithmetic.
A synthetic rational tensor test reconstructs all 15 point coefficients
exactly.  A second test restores the full symmetric multiplicity

```text
m_alpha = 4! / product_i alpha_i!
```

and verifies each two-, three-, and four-high Frobenius sector.

## Production interface

`run_chapter5_wlc_multihigh_directions_l400.py` uses the same locked,
runtime-signed checkpoint engine as the low quartic and one-high sweeps.  It
supports any even high degree at least 10 and assigns one checkpoint per
degree.  A production ray combines the four low Gaunt matrices with the
selected high matrix, evaluates the fixed-mass Arb jet on the normalized ray,
and rescales the fourth response outward by homogeneity.

The final replay refuses to reconstruct unless all three inputs are complete
and signature-consistent:

```text
35-direction low quartic,
20-direction one-high cubic for the same P_l,
15-direction multihigh sweep for the same P_l.
```

## Claim boundary

Closed:

- the algebraic 70-to-15 reduction;
- exact interval propagation through the subtraction formulas;
- symmetric Frobenius multiplicity restoration;
- a durable five-dimensional production workflow.

Open until production data complete:

```text
P12 two-/three-/four-high center sectors = false
P12+ summed multihigh sectors            = false
finite P2468 ball multihigh response      = false
continuum stationary source              = false
continuum angular error                   = false
```

This reduction lowers the number of additional expensive rays from 70 to 15;
it does not replace their Arb evaluation or promote a single high degree to
the entire infinite tail.
