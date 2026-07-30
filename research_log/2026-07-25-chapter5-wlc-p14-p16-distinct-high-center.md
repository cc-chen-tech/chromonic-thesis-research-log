# Chapter 5 WLC: exact-in-length P14/P16 distinct-high center sector

## Question

The separate repeated-P14 and repeated-P16 calculations do not determine the
fourth-response coefficients in which both angular degrees occur.  This record
closes exactly that missing source-center sector:

```text
low variables = P2,P4,P6,P8
first high variable = P14
second high variable = P16
maximum angular degree = 400
aggregate-length sum = exact over every n >= 1
source = authoritative Chapter 5 l_p=10 nematic endpoint
```

It does not address other distinct degree pairs or move away from the source
center.

## Reconstruction

A symmetric quartic polynomial in the six displayed variables has 126
monomial coefficients.  The matched pure-low, one-high, repeated-P14, and
repeated-P16 ledgers already determine 105 coefficients.  The remaining 21
coefficients contain positive powers of both P14 and P16.

The production runner evaluates 21 integer directions and inverts the locked
21-by-21 rational design exactly.  Each directional value is an Arb enclosure
of the fixed-mass fourth derivative, with the annealed aggregate-length sum
performed through the exact resolvent.  Symmetric-slot multiplicity is restored
when the coefficient intervals are converted to a Frobenius bound.

## Production result

Every direction and every prerequisite jet has `jet_closed=true`.  The replay
gives

```text
completed directions                         = 21 / 21
distinct-high Frobenius upper                 = 0.00105655403034674
(P14^1,P16^1) sector upper                    = 0.00105419253489078
(P14^1,P16^2) sector upper                    = 0.0000379210156266068
(P14^1,P16^3) sector upper                    = 0.00000136399628780231
(P14^2,P16^1) sector upper                    = 0.0000594240377261132
(P14^2,P16^2) sector upper                    = 0.00000246691498253418
(P14^3,P16^1) sector upper                    = 0.00000271156435466575
locked finite-center target                   = 46.5
distinct P14/P16 center sector certified      = true
```

The negative values seen on several individual quartic rays are not negative
Hessian eigenvalues.  The certified statement is the absolute tensor-sector
upper bound reconstructed from all rays.

## Reproduction

The durable production runner is

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  .venv-rigorous/bin/python \
  scripts/run_chapter5_wlc_distinct_high_directions_l400.py \
  --max-new-directions 1
```

When the checkpoint is complete this performs a read-only replay and tensor
reconstruction.  The independent authoritative gate is

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. \
  .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_p14_p16_distinct_center.py --mode full
```

The checker reopens the mixed checkpoint and all low, one-high, and same-high
prerequisite checkpoints, verifies their source signatures and every
`jet_closed` flag, reconstructs the distinct tensor, and rechecks the locked
target.

## Claim boundary

Closed:

- the exact-in-length finite-L400 P14/P16 distinct-high fourth-response sector
  at the single authoritative source center;
- all six multiplicity sectors containing both high degrees;
- directed coefficient and Frobenius reconstruction from the locked ledgers.

Still open:

- P14 paired with P18 and every other distinct high-degree pair;
- tensors with three distinct high degrees;
- a uniform comparison over all high degrees;
- transport of these high-mode sectors over the full P2/P4/P6/P8 ball;
- enclosure of a continuum stationary source;
- continuum angular coercivity.

Accordingly the production status remains

```text
uniform_all_degree_comparison=false
full_p2468_ball_enclosed=false
continuum_source_enclosed=false
continuum_coercivity=false
```
