# Chapter 6 WLC: finite all-degree C3/C4 at the ordered source

## Purpose

The finite all-degree C2 hull controls two high harmonic slots over one
P2468 cell.  The remaining source-point multihigh sectors contain three or
four high slots:

```text
C3: D_h D_k D_l D_u F,
C4: D_h D_k D_l D_m F.
```

This calculation closes both sectors simultaneously for every normalized
high direction from P16 through P120 in the finite L60 angular model.

## Finite all-degree hull

For each even degree `l`, define the normalized high insertion

```text
D_l = -G_l / sqrt(2 l + 1).
```

The L60 basis has no finite-state Gaunt entry above degree 120 by the
selection rule `l > i + j`.  An Arb entrywise hull `H` therefore contains
every nonzero normalized high insertion in this finite model.

For `k=3,4`, the symmetric Minkowski hull

```text
S_k = k sym(H)
```

contains every signed polarization sum

```text
epsilon_1 D_l1 + ... + epsilon_k D_lk.
```

The implementation checks this inclusion explicitly on test matrices and
records the finite Gaunt-support endpoint.

## Fixed-mass path

For every matrix direction in `S_k`, the checker solves the molecular-density
constraint order by order:

```text
rho(G(t), lambda(t)) = rho_target.
```

The returned generator blocks contain the Taylor coefficients of

```text
G(t) - lambda(t) I
```

through order four.  Every substituted mass residual contains zero, the
susceptibility interval stays positive, and the aggregate-length sum is
removed exactly through the finite-modal transfer resolvent.

## Polarization reduction

Let `T=D^4 F` at the ordered source and `P(x)=T(x,x,x,x)`.  The real
polarization identity gives

```text
T(h1,h2,h3,h4)
  = 1 / (2^4 4!) sum_epsilon
      product(epsilon_i) P(sum epsilon_i h_i).
```

Because one Arb jet encloses `P(x)` for every `x` in `S_4`, an absolute
diagonal bound `M4` yields

```text
|T(h1,h2,h3,h4)| <= M4 / 4!.
```

For C3, fix one low energy coordinate `e_a` in P2468 and define

```text
Q_a(x) = T(e_a,x,x,x).
```

The correlated one-marked-insertion identity evaluates `Q_a` without any
high derivative of the fixed-mass multiplier.  Three-linear polarization
then gives

```text
|T(e_a,h1,h2,h3)| <= M3,a / 3!.
```

The four low-coordinate bounds are combined by their Euclidean Frobenius
norm.  This avoids the severe dependency loss obtained by putting all four
low matrices into one entrywise interval hull.

## Authoritative result

The 128-bit Arb checker reports

```text
P2 component upper = 2.20440790384899
P4 component upper = 0.555100490431812
P6 component upper = 0.220915131366336
P8 component upper = 0.106167744018534

normalized C3 upper  = 2.28640019379070
normalized C3 target = 10910.7345998844
C3 margin factor     = 4772.01437854811

normalized C4 upper  = 17.4318135117716
normalized C4 target = 43782.2095960076
C4 margin factor     = 2511.62677746878

elapsed time = 94.42 s
```

Both normalized constants fit their full high-tail targets by more than three
orders of magnitude.

## Rejected coarse route

A preliminary enclosure placed all four low matrices and all high matrices
inside one entrywise direction box before fourth-order polarization.  It gave

```text
coarse normalized C3 upper = 1.0717e6,
C3 target                  = 1.0911e4.
```

Even a separate P2 box remained too broad.  These failures are dependency
inflation, not a physical C3 instability: the marked-low correlated identity
reduces the certified bound to 2.2864.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_high_direction_hull.py \
  tests/test_chapter6_wlc_arb_matrix_direction.py \
  tests/test_check_chapter6_wlc_all_degree_c34_center.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_all_degree_c34_center.py --mode full
```

## Claim boundary

Established:

- the complete finite L60/P120 high-degree support;
- every signed triple and quadruple of normalized high insertions;
- fixed-mass multiplier jets through fourth order;
- exact finite-modal infinite-aggregate-length sums;
- uniform source-point C3 and C4 constants below their high-tail targets.

Not established:

```text
P2468 base ball varied simultaneously = 0
full finite all-degree C2/C3/C4 ball   = 0
angular cutoff L -> infinity           = 0
non-axisymmetric full-sphere source    = 0
continuum source enclosed              = 0
continuum coercivity                    = 0
```

This closes the finite all-degree C3/C4 source obstruction.  The next bridge is
transport over the 478-cell P2468 ball, followed separately by the angular
continuum limit.
