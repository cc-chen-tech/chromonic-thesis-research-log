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

## Real `L=400` retained-cutoff scan

The authoritative continuation was rerun with warnings as errors and saved at

```text
source maximum degree = 400
nematic density       = 2.365513476625477
source residual       = 3.175534216499042e-12
Sobolev tail residual = 0.0011068426335804976
interaction embedding = 1.9276254511878403.
```

The same continuum occupation enclosure was rescaled to each retained cutoff
using the exact rational recurrence of the Onsager even eigenvalues.  This
does not truncate or otherwise modify the `L=400` stationary source.

At field radius `0.004` and retained degree 100, the high-sector response
bound is

```text
h_100 <= 0.0714522697811.
```

To measure the remaining low-variation target, assign the deliberately
conservative trial value

```text
delta_trial = 0.0964917743151.
```

This is about 2.5 times the four-direction center linear charge at the same
energy radius.  It is not yet a certified full-direction bound.  Even with
this trial charge, the directed two-block certificate closes for

```text
r_L = 0.001145,
r_H = 0.001570,
R   = 0.00207509192075,

weighted contraction upper = 0.935174784956,
low invariance slack lower  = 7.42249e-5,
high invariance slack lower = 1.00075e-4,
ball-radius slack lower     = 1.31918e-4.
```

The earlier version of this record described the same trial allowance as a
coefficient of roughly `46.5` multiplying the energy radius.  That
standalone reduction is incomplete at the ordered source because
`D3 F(0)` is nonzero.  The corrected Taylor requirement is

```text
R ||D3 F(0)|| + (R^2/2) sup ||D4 F|| < delta_trial.
```

The exact retained-low cubic reconstruction gives
`||D3 F(0)||_F <= 2.15062450208`, leaving a conditional uniform fourth-tensor
allowance of `42744.492477...`.  The derivation, interval implementation, and
remaining projection gap are recorded in
`2026-07-26-chapter5-wlc-cubic-variation-correction.md`.

For comparison, the same prospective scan at `L=240` found no invariant
rectangle through retained degree 80 because its Sobolev tail residual was
still `0.00392850056667`.  The source-tail refinement from 240 to 400 is
therefore essential, while blind continuation beyond 400 is not yet
justified.

## Source-specific Arb `P2` gate at `L=400`

The sensitive `P2` direction was then recomputed on the real `L=400` source,
not transferred from the earlier `L=200` calculation.  The rigorous runtime
used Python 3.11, NumPy 2.4.6, python-flint 0.9.0, 128-bit Arb arithmetic, and
`PYTHONWARNINGS=error`.

An adaptive length-cutoff audit found

```text
cutoff 40,60,80,100,120,140,160:
    lambda0 interval Newton image left its domain;
cutoff 180:
    fixed-mass Arb jet closed.
```

Thus `160 < n_max <= 180` is the actual cutoff threshold for this declared
interval-Newton domain.  At cutoff 180 the result is

```text
root residual                         = 3.03642272644e-12
maximum multiplier radius             = 0.0228342681075
normalized P2 fourth-response interval =
    [0.527696033940, 2.777058789507]
P2 diagonal variation charge           = 0.0614682907474
remaining trial allowance              = 0.0350234835677
```

The upper endpoint `2.77706` is below the conservative diagonal target
`4.359375`, so the dominant `P2` direction closes with room to spare.  This is
a rigorous source-specific one-direction result.  It does not establish that
every mixed direction through `P100` is bounded by `P2`, so the full low
variation and continuum source flags remain false.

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
P2_diagonal_variation_certified=true
full_low_variation_certified=false
continuum_source_enclosed=false
continuum_coercivity=false
```

The next production step is a higher-cutoff source ball paired with a complete
low-variation enclosure.  The `P2` diagonal gate now closes, so the immediate
target is no longer the dominant direction itself but the mixed-direction
completion through retained `P100`; only after that completion may the two
input flags above be changed.

The subsequent cutoff-180 Arb audit also closes the pure `P4`, `P6`, `P8`
axes and the leading finite-response mixture through `P8`; see the
[sampled low-direction record](2026-07-19-chapter5-wlc-arb-low-directions-l400.md).
This removes the known candidate directions as immediate obstructions, but it
does not complete the uniform sphere through retained `P100`, so the same two
input flags remain false.

## Reproduction

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error \
  python3 -m pytest -q \
  tests/test_chapter5_wlc_preconditioned_source.py \
  tests/test_check_chapter5_wlc_arb_p2_l400.py

PYTHONPATH=src PYTHONWARNINGS=error \
  /path/to/python-with-flint \
  scripts/check_chapter5_wlc_arb_p2_l400.py --mode full
```
