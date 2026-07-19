# Chapter 5 L400 sampled low-direction Arb certificates

## Question

The real `L=400`, `l_p=10` preconditioned source budget tolerates a uniform
diagonal fourth-response bound below

```text
4.359375
```

on the declared working ball. The previous Arb result closed only the
whitened `P2` axis. This record checks the next three pure axes and the
dominant four-mode mixture suggested by the finite response matrix.

## Common strict runtime

All directions use the same reconstructed `L=400` coexistence source,
cutoff-180 analytic length tail, 128-bit Arb arithmetic, fixed molecular
mass, and `PYTHONWARNINGS=error`. The mixed direction is the normalized
energy-coordinate vector

```text
(-0.87672544, -0.44118986, -0.18168075, -0.06079575)
```

in the `(P2,P4,P6,P8)` basis.

## Results

```text
direction   normalized fourth interval        absolute upper   charge
P2          [ 0.52769603,  2.77705879]          2.77705879      0.06146829
P4          [-0.08481214,  0.00225831]          0.08481214      0.00187726
P6          [-0.00965703,  0.00194531]          0.00965703      0.00021375
P8          [-0.00198144,  0.00220586]          0.00220586      0.00004883
MIXED_TOP4  [-0.68172735,  2.46144915]          2.46144915      0.05448249
```

Every absolute upper bound is below `4.359375`, and every polarized charge is
below the declared low-variation allowance `0.0964917743151`. For intervals
that cross zero, the charge uses `max(abs(lower),abs(upper))`; using only the
right endpoint would understate the `P4` and `P6` bounds.

During the `P8` audit, python-flint represented the absolute value of a ball
containing zero by a symmetric ball whose displayed lower endpoint was
slightly negative. The tail code had incorrectly rejected that
representation as a negative mathematical norm. The row-sum norm is now
replaced by its outward upper endpoint ball. A regression test reproduces
the former failure, and the relevant strict suite passes after the fix.

## Exact claim boundary

Established:

- rigorous all-length fixed-mass diagonal certificates for `P2`, `P4`, `P6`,
  `P8`, and the stated dominant four-mode mixture;
- a shared-source fail-closed checker that rejects a missing direction;
- the absolute-interval budget identity and direct-script execution path.

Not established:

```text
all_sampled_directions_positive=true
full_low_tensor_certified=false
continuum_source_enclosed=false
continuum_coercivity=false
```

Five sampled directions do not cover the unit sphere through retained
`P100`. These results rule out the immediate candidate directions as the
source-budget obstruction, but a uniform mixed-direction enclosure or a
certified negative direction is still required.

## Reproduction

```bash
PYTHONPATH=src PYTHONWARNINGS=error \
  /path/to/python-with-flint \
  scripts/check_chapter5_wlc_arb_low_directions_l400.py --mode smoke

PYTHONPATH=src PYTHONWARNINGS=error \
  /path/to/python-with-flint \
  scripts/check_chapter5_wlc_arb_low_directions_l400.py --mode full
```
