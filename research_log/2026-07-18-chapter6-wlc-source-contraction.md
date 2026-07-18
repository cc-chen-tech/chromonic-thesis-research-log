# Chapter 6 WLC fixed-density source contraction

## Result

The remaining axisymmetric source enclosure has a stronger structure than a
generic Newton--Kantorovich system.  After eliminating the annealed mass
multiplier, the source derivative is a positive fixed-density susceptibility
in an interaction-weighted Hilbert space.  This gives an exact low/high block
bound and reduces the next proof to one outward low-block variation estimate.

The package does not certify the continuum source.  It proves the reduction,
computes the finite center block, inserts the already certified continuum high
block, and states the exact numerical inequality that remains.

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

| L | source tail | q_low(center) | q_high(center) | q_low+q_high | candidate field error | occupation radius |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 0.0625180907657 | 0.316943693013 | 0.320812417136 | 0.637756110149 | 0.172585632269 | 0.0493331909180 |
| 80 | 0.0471746266537 | 0.316943694511 | 0.104703643533 | 0.421647338044 | 0.0815672335529 | 0.0913009643555 |
| 100 | 0.0378787051986 | 0.316943691678 | 0.0464016852881 | 0.363345376966 | 0.0594964739565 | 0.117058753967 |
| 120 | 0.0316434560740 | 0.316943692080 | 0.0244769602852 | 0.341420652366 | 0.0480480540237 | 0.134478950500 |

The low response is cutoff-stable to about `3e-9`.  The high response and
universal source tail decrease monotonically.  At `L60` the center-based
candidate error exceeds the occupation radius.  From `L80` onward it lies
inside that radius; at `L120` the margin is almost a factor three.

This is not yet an invariant-ball theorem because the low response must be
bounded uniformly, not only at the center.

## Exact next target

Fix the working field ball

```text
r = 0.08.                                            (5)
```

At `L120`, re-evaluating the continuum occupation bound with total comparison
error `source_tail+r` gives

```text
q_H(r) = 0.131997571822.                             (6)
```

The invariance condition

```text
source_tail/[1-q_L(r)-q_H(r)] <= r                  (7)
```

is equivalent to

```text
q_L(r) <= 1-source_tail/r-q_H(r)
        = 0.472459227253.                            (8)
```

Since the center value is `0.316943692080`, the remaining outward variation
budget is

```text
sup_(||delta h||<=0.08)
  ||B_LL(h+delta h)-B_LL(h)||
  <= 0.155515535173.                                (9)
```

Equation (9) is now the single next proof target.  If it closes, equations
(4) and (7) give a Banach invariant ball and certify the exact low projection;
the general `Y/Z1/Z2` construction is unnecessary for this axisymmetric
source.  If (9) fails, the same constants feed directly into a radii-polynomial
Newton proof.

## Claim ledger

Established:

- exact fixed-density Schur reduction;
- positivity and self-adjoint interaction whitening;
- exact positive-block cross and operator bounds;
- exact conversion from interaction tail mass to the candidate field radius;
- a cutoff-stable finite center response and an open `L120`, `r=0.08` target.

Not established:

```text
finite_low_block_certified=0
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

Finite-difference agreement is used only to locate the target.  It is not an
outward derivative enclosure and therefore does not promote any continuum
claim.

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
