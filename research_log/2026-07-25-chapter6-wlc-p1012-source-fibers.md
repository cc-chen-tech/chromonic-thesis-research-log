# Chapter 6 exact P10 and P12 source-axis fibers

## Result

The exact all-length fixed-mass fourth tensor has now been enclosed on the two
complete source-axis segments

```text
(P2,P4,P6,P8,P10,P12) = (0,0,0,0,t,0),
(P2,P4,P6,P8,P10,P12) = (0,0,0,0,0,t),
```

with

```text
-0.012319963762320953 <= t <= 0.012319963762320953.
```

Each segment was split into two interval-Newton cells.  At every base point,
all 126 independent directional fourth derivatives in the six-dimensional
frame were recomputed with Arb intervals, the fixed-mass multiplier, and the
exact infinite aggregate-length sum.

The authoritative run reports

```text
P10 maximum total Frobenius upper = 2932.16623010905
P10 maximum mixed Frobenius upper = 1697.94758622565
P10 minimum spectral gap          = 0.205476278646543

P12 maximum total Frobenius upper = 1120.10269829760
P12 maximum mixed Frobenius upper = 637.357090101047
P12 minimum spectral gap          = 0.206127441306190

mixed fourth-tensor target        = 2701.73608171408
P10 target margin factor          = 1.59117755084522
P12 target margin factor          = 4.23896764259066
elapsed time                      = 839.151553 s
```

Both complete source-axis fibers therefore close.

## Interpretation

The source-center P10/P12 mixed norm was only

```text
0.0405496263920872.
```

The interval fibers show that the response can grow substantially over the
physical-radius segment even though the center tensor is small.  P12 retains
a factor-4.24 margin, whereas P10 retains only a factor-1.59 margin.  The next
finite-low obstruction is therefore specifically the correlated variation of
P10 with a nonzero P2468 base field, not a source singularity and not a
one-dimensional P10 failure.

## Exact finite-dimensional machinery

This result required two reusable extensions:

1. The homogeneous multiplier Taylor reconstruction now supports exact modal
   dimensions through six.
2. A dimension-independent source-fiber evaluator accepts an exact symmetric
   fourth frame and an explicit `fiber_axis`.

The older four-dimensional P2468 fiber implementation is unchanged.  Tests
cover the six-dimensional rational Taylor reconstruction, selected-axis
Frobenius decomposition, modal dimension validation, and claim-boundary
gates.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_arb_multiplier_taylor.py \
  tests/test_chapter6_wlc_arb_modal_fiber.py \
  tests/test_check_chapter6_wlc_arb_p1012_source_fibers.py \
  tests/test_check_chapter6_wlc_arb_p24681012_infinite_center.py \
  tests/test_check_chapter6_wlc_arb_p2468_fiber.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_arb_p1012_source_fibers.py --mode full
```

The focused suite reports `20 passed`.  The authoritative checker reports
`check=passed`.

## Claim boundary

Established:

- the exact P2--P12 source tensor;
- the complete P10 source-axis segment;
- the complete P12 source-axis segment;
- exact removal of the aggregate-length cutoff on both fibers.

Not established:

```text
p24681012_ball_tensor_enclosed=0
finite_low_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The union of two coordinate fibers is not a six-dimensional ball or even the
two-dimensional P10/P12 disk.  The next step is a correlated P10 enclosure
over the certified P2468 base cells, with P12 treated afterward using its
larger margin.
