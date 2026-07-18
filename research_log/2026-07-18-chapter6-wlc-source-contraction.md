# Chapter 6 WLC fixed-density source contraction

## Result

The positive fixed-density susceptibility reduction is valid, but the first
candidate-radius calculation was not.  It used the high-tail embedding for a
full field correction and omitted the fixed-mass multiplier shift.  Correcting
both terms closes the old `L120,r=0.08` target rather than opening it.

No promoted theorem is retracted: the package always kept every continuum
source and coercivity flag false.  The corrected result is a useful
obstruction theorem.  The universal positivity tail is too weak in the full
interaction norm, so the next proof must exploit source-specific WLC
regularity before attempting an outward low-block enclosure.

## Fixed-density susceptibility

For the finite field and mass residual

```text
F(h,lambda)=(F_h,F_M),
```

the mass slope is negative.  Implicit elimination of `lambda` gives

```text
J_red = J_hh - J_hlambda J_Mh/J_Mlambda.            (1)
```

Define the positive interaction weights

```text
a_l = -2 d M kappa_l + (u M/5) 1_(l=2).             (2)
```

The reduced fixed-point response becomes

```text
B_L = diag(a)^(-1/2)(I-J_red)diag(a)^(1/2).         (3)
```

The exact operator is self-adjoint and positive because the fixed-density
response is a covariance Schur complement.  At the corrected source, three
central-difference steps `3e-6,1e-6,3e-7` reproduce this structure with
symmetry defects below `7.1e-10` and nonnegative minimum eigenvalues.

## Positive block theorem

For a positive operator split into low and high harmonics,

```text
B = [[B_LL,B_LH],[B_HL,B_HH]] >= 0,
```

positive-form Cauchy--Schwarz gives

```text
||B_LH|| <= sqrt(||B_LL||||B_HH||),
||B|| <= ||B_LL||+||B_HH||.                         (4)
```

The continuum occupation theorem supplies the high-block term.  The finite
fixed-density calculation supplies the center low-block term.  The latter is
not yet an outward bound over a neighborhood.

## Refinement table

All rows use `beta J=0.3`, `d=0.7`, `u=0.4`, `l_p=10`, and fixed molecular
density `M=2.74598432547`.

The exact full interaction embedding is cutoff independent:

```text
E^2 = 2 d M kappa_0 + u M = 4.11776119450
E = 2.02922674793.                                  (5)
```

The production checker records the following corrected values.

| L | source tail | q_low | q_high | q_block | field error | total generator error | occupation radius | variation budget |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | 0.0625180907657 | 0.316943693013 | 0.113231490354 | 0.430175183366 | 0.890414189396 | 1.78082837879 | 0.111851692200 | -11.2171728176 |
| 80 | 0.0471746266537 | 0.316943694511 | 0.0492203521195 | 0.366164046630 | 0.695357180871 | 1.39071436174 | 0.138475227356 | -7.24220885825 |
| 100 | 0.0378787051986 | 0.316943691678 | 0.0256618049585 | 0.342605496637 | 0.600761471436 | 1.20152294287 | 0.150000000000 | -5.51327180125 |
| 120 | 0.0316434560740 | 0.316943692080 | 0.0150322567000 | 0.331975948780 | 0.540356568103 | 1.08071313621 | 0.150000000000 | -4.56694315536 |

The low response is cutoff-stable and the universal tail decreases, but the
corrected total generator error remains more than seven times the certified
occupation radius at `L120`.  Every working-ball variation budget is negative.

## Corrected norm budget

The interaction residual obeys

```text
||R_H||_(a^-1) <= sqrt(epsilon_L).                  (6)
```

For a full correction, however,

```text
||delta h||_infinity <= E ||delta h||_(a^-1),
|delta lambda| <= ||delta h||_infinity.             (7)
```

Consequently the continuum transfer theorem must receive

```text
||delta h||_infinity + |delta lambda|
 <= 2 E sqrt(epsilon_L)/(1-q).                     (8)
```

The old calculation effectively replaced the right side by
`epsilon_L/(1-q)`.  That omitted both the full embedding and multiplier.  With
the corrected formula, the universal source-tail route is obstructed through
the full production schedule.

The next target is therefore not the old low-block variation `0.1555`.
It is a source-specific WLC Sobolev estimate that converts semigroup gradient
decay into an `L^-5` interaction-energy residual.  Only after that sharper
residual is available should the low-block derivative be enclosed outwardly.

## Claim ledger

Established:

- exact fixed-density Schur reduction;
- positivity and self-adjoint interaction whitening;
- exact positive-block cross and operator bounds;
- exact full interaction embedding and multiplier comparison;
- a cutoff-stable finite center response;
- a fail-closed obstruction of the universal-tail invariant-ball route through
  `L=120`.

Not established:

```text
finite_low_block_certified=0
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

Finite-difference agreement is used only as a center diagnostic.  It is not an
outward derivative enclosure and therefore does not promote any continuum
claim.  The earlier `L120,r=0.08` target and `0.155515535173` variation budget
are superseded by the corrected audit above.

## Reproduction

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_source_contraction.py --mode full

PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_source_contraction.py \
  tests/test_chapter6_wlc_continuum_occupation.py \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter5_wlc_infinite.py
```
