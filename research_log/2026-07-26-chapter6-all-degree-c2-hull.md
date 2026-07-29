# Chapter 6 finite all-degree C2 hull

## Question

The fixed `P16/P18` C2 cover controls only one pair of high angular modes.
For the finite `L=60` axisymmetric model, the normalized multihigh theorem
instead requires one constant valid for every even high pair:

```text
||T(h_l,h_m,.,.)||_F <= C2 ||h_l|| ||h_m||,
C2 < 4440.119656846766.
```

Enumerating every pair on every P2468 cell would require 1431 pair tensors
per cell.  A generic operator-norm derivative theorem is already known to be
too coarse because it separates the fixed-mass Schur terms.

## Normalized finite hull

For degree `l`, the physical high generator insertion and its Hilbert weight
are

```text
D_l = -sqrt(2 d rho (-kappa_l)) G_l,
h_l^2 = 2 d rho (2l+1) (-kappa_l).
```

Therefore

```text
D_l / h_l = -G_l / sqrt(2l+1).
```

The new Arb hull encloses every entry of these normalized matrices for all
even degrees

```text
P16, P18, ..., P120.
```

The two high slots receive independent occurrences of this same interval
matrix.  The existing correlated evaluator then retains the complete direct,
two high-mass, susceptibility, and fixed-mass Schur combination.

For an `L=60` Legendre state basis, every Gaunt coefficient with `l>120`
vanishes because `l>i+j` for all basis degrees `i,j<=60`.  Thus `P122+`
contributes exactly zero to this finite model.

## Rigorous cell result

The checked depth-5 cell was

```text
P2  in [-0.012319963762320953, -0.010779968292030834]
P4  in [-0.006159981881160476, -0.003079990940580238]
P6  in [-0.006159981881160476,  0]
P8  in [ 0,                     0.006159981881160476]
```

At 128-bit Arb precision:

```text
explicit high degrees              = 53
unordered high pairs               = 1431
Gaunt selection limit              = P120
maximum hull entry radius          = 0.0870388461044058
fixed-slot normalized C2 upper     = 2.71518340676068
normalized C2 target               = 4440.11965684677
target margin factor               = 1635.29271937618
elapsed                            = 191.62 s
```

The base cell, correlated common paths, normalized high hull, two-high
quadratic tensor, and fixed-mass Schur reduction all closed.

## Interpretation

The result shows that the entrywise high-direction hull is not too coarse.
It gives a finite all-high-pair bound on one nontrivial P2468 cell while
preserving the Schur correlation that the generic absolute-value route lost.

The large margin also indicates that the fixed `P16/P18` near-threshold dense
values were numerical dependency inflation rather than a physical
high-degree enhancement.

## Claim boundary

Established:

- a rigorous Arb hull containing every normalized finite `L=60` high
  direction `P16...P120`;
- exact vanishing of the `P122+` finite-state Gaunt tail;
- one correlated P2468 cell with a uniform all-pair C2 upper below target.

Not established:

```text
complete 478-leaf all-degree C2 cover = 0
full P16+ multihigh sector            = 0
non-axisymmetric/full-sphere closure  = 0
L -> infinity angular limit           = 0
continuum source enclosed             = 0
continuum coercivity                   = 0
```

The next gate is a versioned 478-leaf replay using the normalized hull in
both high slots.
