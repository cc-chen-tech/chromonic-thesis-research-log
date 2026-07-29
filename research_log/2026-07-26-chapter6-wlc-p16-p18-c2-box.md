# Chapter 6 WLC: P16/P18 C2 on a source-adjacent P2468 cell

## Fixed-mass two-high identity

Let `A` be the fixed-multiplier all-length aggregate functional and let
`lambda` enforce fixed molecular mass.  For two high directions `h,k`, exact
scalar multiplier elimination gives

```text
F_hk = A_hk - A_hlambda A_klambda / A_lambdalambda.   (1)
```

Equation (1) is a Schur complement.  It removes the need to solve separate
high-mode multiplier jets.

Along each checked P2468 common path, the new Arb kernel evaluates

```text
A_hk, A_hlambda, A_klambda, A_lambdalambda
```

as Taylor series through common order two.  For every pair of insertions, both
noncommuting orders are placed inside the same all-length resolvent before
absolute values are taken.  The quotient in (1) is then formed by validated
Arb scalar-series inversion.

## Validation

Two independent kernel tests pass:

1. In a one-dimensional angular space, fixed mass removes the only generator
   direction.  The two-high response encloses zero with radius below `1e-25`.
2. For noncommuting two-dimensional directions, swapping `h,k` gives
   overlapping Arb intervals while the response remains nonzero.

The ten P2468 low-pair components are reconstructed by an exact rational
symmetric-quadratic frame.  A separate crossing-zero test prevents the known
python-flint `abs(interval)` Frobenius failure.

## Authoritative source-adjacent result

The checked low-mode cell has

```text
spectral gap lower                    = 0.199941992450430
generator displacement upper         = 0.0147728442606198
```

For P16/P18, the 128-bit Arb calculation reports

```text
low-pair direction count              = 10
fixed-slot low-pair Frobenius upper   = 69.4317619557390
normalized C2 upper                   = 2737.17194254382
normalized C2 target                  = 4440.11965684677
target margin factor                  = 1.62215591495516
elapsed time                          = 238.72 s
```

Thus the complete source-adjacent P16/P18 C2 block closes.

## Interpretation

At the source center,

```text
C2(16,18) <= 0.00296183766768577.
```

The interval base cell raises the rigorous upper bound by roughly six orders
of magnitude.  This is not a measured physical growth of that size; it is the
cost of enclosing all base points, multiplier correlations, and tensor
reconstruction in one interval cell.

The result has two consequences:

1. the fixed-mass Schur route remains quantitatively viable on a finite base
   box;
2. the full P2468 transport is genuinely the tight C2 problem and cannot be
   inferred from source-center values.

The depth-5 cover has much narrower adaptive leaves than a single coarse box,
so the next calculation should evaluate this same tensor on those leaves.

## Performance reduction

The current reference implementation performs, per low direction:

```text
four Schur terms x two insertion orders = eight lifted resolvents.
```

It is correct but too expensive for 478 leaves.  Before the full batch, the
four labels `(h,k,lambda)` should be combined into one block lift so all
ordered second-insertion paths are extracted from a shared exponential and
resolvent.  The scalar Schur reconstruction remains unchanged.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_arb_symmetric_quadratic.py \
  tests/test_chapter6_wlc_arb_correlated_response.py \
  tests/test_chapter6_wlc_arb_p2468_correlated_box.py \
  tests/test_check_chapter6_wlc_p16_p18_c2_box.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p16_p18_c2_box.py --mode full
```

## Claim boundary

Established:

- the exact fixed-mass two-high Schur identity;
- an Arb ordered-two-insertion all-length kernel;
- exact ten-component P2468 quadratic reconstruction;
- the P16/P18 C2 bound on one source-adjacent cell.

Not established:

```text
complete 478-leaf P2468 C2 cover       = 0
all high-degree pairs enclosed         = 0
uniform all-degree C2 enclosed         = 0
full P16+ multihigh sector enclosed    = 0
continuum source enclosed              = 0
continuum coercivity                    = 0
```

This closes the first finite base cell, not the complete P2468 ball.
