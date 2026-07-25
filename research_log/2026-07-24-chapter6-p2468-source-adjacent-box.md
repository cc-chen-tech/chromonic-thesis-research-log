# Chapter 6 source-adjacent P2468 interval box

## Result in one sentence

A genuine four-dimensional interval box with simultaneous nonzero
`P2`, `P4`, `P6`, and `P8` coordinates is enclosed for the annealed-WLC
source problem, including all aggregate lengths through a finite Arb sum plus
a strict analytic positive tail; this is one local box and is not yet a
certificate for the full four-dimensional physical ball.

## Why this step is needed

The earlier `P246` result enclosed a three-dimensional low-mode ball. The
subsequent `P8` result enclosed only the one-dimensional fiber on which
`P2=P4=P6=0`. Neither result controlled mixed fourth derivatives when all four
coordinates vary simultaneously.

The present checker evaluates the source-adjacent coordinate box

```text
P2 in [-r/16, 0],
P4 in [-r/2, 0],
P6 in [-r, 0],
P8 in [-r/2, r/2],

r = 0.012319963762320953.
```

The box has nonempty interior in all four coordinates and therefore exercises
the mixed `P246-P8` response rather than a coordinate fiber.

## Exact finite-dimensional algebra

The fourth-order symmetric tensor in four variables has 35 independent
components. The new exact rational frame contains:

- the existing 15 `P246` directions embedded at `P8=0`;
- 20 additional directions with nonzero `P8` coordinate;
- an exact rational inverse for all 35 fourth-order monomials.

The first 15 directions are preserved exactly, so the new frame is compatible
with the previously checked `P246` reconstruction.

The fixed-mass multiplier is reconstructed through fourth order as a
four-variable Taylor polynomial. Its affine term is used as the interval
predictor, and all quadratic through quartic terms enter the interval
remainder. Each of the 35 source rays then solves its own scalar interval
Newton problem before tensor reconstruction.

## Infinite aggregate-length control

An initial attempt used the exact infinite-length matrix resolvent directly
over the whole interval box. It did not close the interval Newton step:

```text
lambda domain radius approximately 0.0151,
lambda Newton image radius approximately 0.0318,
residual radius approximately 0.219.
```

This is an interval wrapping failure, not evidence that the physical root is
absent.

The successful certificate instead uses:

```text
finite Arb sum over n <= 200
  + strict analytic positive tail over every n > 200.
```

Thus no physical maximum chain length is imposed. The implementation
deliberately leaves `infinite_length_sum_certified=false` because the exact
matrix-resolvent route is not the one used; the separate
`aggregate_length_tail_enclosed=true` flag records the all-length proof.

## Authoritative enclosure

At 128-bit Arb precision the full checker reports:

```text
direction_count=35
spectral_gap_lower=0.199941992450430
total_frobenius_upper=938.260017520123
pure_p246_frobenius_upper=647.279636891256
mixed_p8_frobenius_upper=679.235549822581
mixed_fourth_tensor_target=2701.73608171408
mixed_target_margin_factor=3.97761289499612
p2468_box_cell_enclosed=1
mixed_p8_box_tensor_enclosed=1
elapsed_seconds=244.55
```

The mixed sector therefore remains below its target by a factor of about
`3.98` on this nonzero four-dimensional box.

## Reproduction

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_arb_p2468_box.py --mode smoke

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_arb_p2468_box.py --mode full

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_arb_symmetric_tensor.py \
  tests/test_chapter6_wlc_arb_multiplier_taylor.py \
  tests/test_check_chapter6_wlc_arb_p2468_box.py
```

## Claim boundary

Established:

- exact 35-direction rational reconstruction for a four-variable symmetric
  fourth tensor;
- complete four-variable multiplier Taylor reconstruction through order four;
- interval Newton closure for one source-adjacent box with all four low
  coordinates varying;
- strict control of every aggregate length through a finite Arb prefix and an
  analytic positive tail;
- an enclosed mixed `P246-P8` fourth-tensor norm below the current target.

Not established:

- coverage of the full physical `P2468` ball;
- a finite-low-mode tensor certificate over that full ball;
- the `P10` through `P60` mixed response;
- the continuous angular high-mode source bound or continuous coercivity;
- a full Chapter 6 arbitrary-orientation theorem.

The next required step is an adaptive cover combining the existing 120
`P246` cells with certified `P8` subdivisions. The full-ball flag remains
false until every such cell is enclosed.
