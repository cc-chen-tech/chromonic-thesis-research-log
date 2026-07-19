# Chapter 5 preconditioned continuum-source enclosure

## Why the original contraction target was too restrictive

At the real `L=400`, `l_p=10` coexistence source, the unpreconditioned
low/high source budget left only

```text
low-response variation allowance = 0.00284775006280.
```

The retained `P2,P4,P6,P8` finite tensor diagnostic instead charged

```text
finite tensor norm upper diagnostic = 0.841852992887
working energy radius               = 0.00683492926637
four-direction linear charge        = 0.00575400565907.
```

Thus that particular unpreconditioned proof budget does not close.  This is
not a physical negative mode and not a no-go theorem for continuum
coercivity.  The finite tensor is not an interval enclosure and omits source
directions above `P8`.

## Two-block Newton preconditioner

Write the fixed-mass positive response in low/high interaction-energy blocks
as

```text
B = [[B_LL, B_LH],
     [B_HL, B_HH]].
```

At the center source let

```text
||B_LL|| <= l < 1,
```

and precondition the low residual by

```text
A = (I-B_LL(center))^-1,
||A|| <= 1/(1-l).
```

The high residual is left unpreconditioned.  If on a proposed source ball

```text
||B_LL-B_LL(center)|| <= delta,
||B_HH|| <= h,
```

positivity of the fixed-mass covariance Schur complement gives

```text
||B_LH|| = ||B_HL|| <= sqrt((l+delta) h).
```

Consequently the derivative of the preconditioned fixed-point map is
majorized componentwise by

```text
M = [[||A|| delta, ||A|| sqrt((l+delta)h)],
     [sqrt((l+delta)h), h]].
```

For a preconditioned residual majorant `y=(||A|| y_L,y_H)` and a positive
radius vector `r=(r_L,r_H)`, the strict inequalities

```text
y + M r < r
```

prove that the low/high rectangle maps into itself.  The same inequalities
give a weighted max norm in which the map is contractive, hence the source is
unique inside that rectangle.  The rectangle must also lie inside the ball
on which `delta` and `h` were established.

The implementation evaluates these two-dimensional inequalities with
directed `Decimal` rounding.  It promotes the source only if five independent
input gates are true: center low block, low variation, high block, residual,
and positive-block structure.

## Baseline numerical scale

Using the current `L=400`, split-74 diagnostic values

```text
l      = 0.575527318053,
delta  = 0.006,
h      = 0.259685782195,
y_L    = 0,
y_H    = 0.00110684263358,
r_L    = 0.0030,
r_H    = 0.0032,
R_ball = 0.00683492926637,
```

the algebraic radii inequalities close:

```text
||A|| upper                     = 2.35586421113
cross-block upper              = 0.388605682481
weighted contraction upper     = 0.990670886171
low invariance slack lower     = 2.79873415e-5
high invariance slack lower    = 9.63458160e-5
rectangle Euclidean radius     = 0.00438634244
```

This is a conditional scale calculation, not yet the continuum source
certificate.  In production the center low block and the full low variation
still require rigorous enclosures.  In particular the four-direction finite
tensor cannot set `low_variation_certified=true`.

## Current claim boundary

Established:

- the exact two-block preconditioned radii theorem under certified inputs;
- positive-response Cauchy completion of the low/high cross block;
- directed-rounding evaluation of the two-dimensional inequalities;
- a fail-closed implementation and synthetic closure/nonclosure tests;
- numerical evidence that preconditioning removes the tiny raw-contraction
  bottleneck at the `L=400` scale.

Not established:

```text
center_low_block_certified=false
low_variation_certified=false
continuum_source_enclosed=false
continuum_coercivity=false
```

The next production step is a higher-cutoff source ball paired with a complete
low-variation enclosure.  Only then may the two input flags above be changed.

## Reproduction

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error \
  python3 -m pytest -q tests/test_chapter5_wlc_preconditioned_source.py
```
