# Chapter 6 exact all-length P2468 source tensor

## Purpose

The high-mode generator embedding proves that P8 and higher perturbations stay
inside the uniform angular analytic domain.  It does not bound the mixed
fixed-mass fourth response.  The first nontrivial test is therefore the full
symmetric fourth tensor on

```text
span(P2,P4,P6,P8).
```

This note encloses that source-center tensor with Arb and removes the aggregate
length cutoff exactly.

## Minimal four-dimensional frame

A symmetric fourth tensor in dimension `d` has

```text
binomial(d+3,4)
```

independent components.  For `d=4` this is 35.  The new generic frame builder:

1. enumerates the fourth multi-indices exactly;
2. selects 35 low-height integer directions by exact rational rank;
3. inverts the 35 by 35 evaluation matrix over `Fraction`;
4. verifies that inverse times evaluation matrix is exactly the identity.

Synthetic Arb tests reconstruct sparse tensors carrying pure and mixed
four-dimensional components.  Hence no floating-point inversion enters the
physical reconstruction.

## Exact infinite-length directional jets

For every frame direction, the fixed-mass jet uses

```text
sum_(n>=1) M(t)^n = M(t) [I-M(t)]^-1,
sum_(n>=1) n M(t)^n = M(t) [I-M(t)]^-2.
```

The complete coefficient algebra through order four is evaluated with Arb.
The scalar mass multiplier is solved coefficient by coefficient, and every
substituted mass residual contains zero.  There is no maximum aggregate
length in this calculation.

## Authoritative result

The full checker recomputed the L60 source and all 35 directions at 128-bit
precision:

```text
direction count                    = 35
total P2468 Frobenius upper        = 0.778356390405686
pure P246 Frobenius upper          = 0.774947293785845
mixed components containing P8    = 0.0727692403379716
mixed fourth-response target       = 2701.73608171408
target / source mixed norm         = 37127.446557997
susceptibility lower bound         = 21.1366125436
elapsed                            = 130.90 s
```

The sector norms are formed directly from the reconstructed Arb components
with the exact symmetric multiplicities

```text
4! / (alpha_1! alpha_2! alpha_3! alpha_4!).
```

The total norm is consistent with the orthogonal pure/mixed decomposition.

## High diagonal probes

Independent exact-all-length probes also show rapid diagonal decay:

| degree | absolute fourth response upper |
|---:|---:|
| 8 | 2.13056918813e-4 |
| 10 | 1.60346601595e-5 |
| 12 | 6.10909613128e-6 |
| 20 | 3.47874091918e-8 |
| 40 | 3.26065653961e-11 |
| 60 | 2.26055571139e-13 |

This is source evidence for angular smoothing, not yet a uniform tail theorem.

## Reproduction

```bash
PYTHONPATH=src:. PYTHONWARNINGS=ignore \
  /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_arb_p2468_infinite_center.py --mode full

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_arb_symmetric_tensor.py \
  tests/test_check_chapter6_wlc_arb_p2468_infinite_center.py
```

## Claim boundary

Established:

```text
exact_frame_certified=1
infinite_length_sum_certified=1
p2468_center_tensor_enclosed=1
mixed_p8_center_tensor_enclosed=1
```

Not established:

```text
p2468_ball_tensor_tube_enclosed=0
mixed_p8_ball_tensor_certified=0
finite_low_tensor_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The 37,000-fold source margin indicates that a coarse P8 interval may be
enough.  The next step is to generalize the parameterized Arb box from three
to four energy coordinates and enclose the mixed P8 sector throughout the
physical ball.
