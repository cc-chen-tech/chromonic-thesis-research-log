# Chapter 6 WLC: exact P16 multihigh source-center sectors

## Purpose

The complete one-high `P16+` theorem does not control fourth-tensor
components containing two, three, or four high harmonic arguments.  Before
building an infinite-dimensional majorant for those sectors, this calculation
measures their signed fixed-mass size at the authoritative ordered source.

The exact five-dimensional interaction-energy frame is

```text
(P2, P4, P6, P8, P16).
```

Its 70 directions reconstruct every component of the symmetric fourth tensor.
Each direction is evaluated with 128-bit Arb arithmetic, the exact
infinite-aggregate-length sum, and the implicit fixed-mass multiplier jet.
Thus high-direction derivatives of the chemical-potential multiplier are
included rather than discarded.

## Orthogonal sector decomposition

For a multi-index

```text
alpha=(alpha_2,alpha_4,alpha_6,alpha_8,alpha_16),
sum alpha_i=4,
```

the tensor is separated by the exact value of `alpha_16`.  Each Frobenius sum
uses the symmetric multiplicity

```text
4! / product_i alpha_i!.
```

The authoritative calculation reports

```text
total Frobenius upper                 = 0.778357506768283
pure P2468 Frobenius upper            = 0.778356392408649
all P16-containing components        = 0.00131709495894645
exactly one P16 argument              = 0.00130120952975208
exactly two P16 arguments             = 0.000203667386423581
exactly three P16 arguments           = 0.0000106002416191257
exactly four P16 arguments            = 0.000000348065412965395
mixed fourth target                   = 2701.73608171408
largest multihigh target margin       = 13265433.0629799
susceptibility lower                  > 0
elapsed time                          = 372.95 s.
```

The hierarchy is monotone at this source:

```text
one-high > two-high > three-high > four-high.
```

In particular, the largest genuinely multihigh block is about seven orders of
magnitude below the available scalar target.  This rules out a source-center
multihigh singularity for P16.

## Interpretation

This result identifies the next constructive proof route.  The remaining
problem is not the signed source magnitude; it is a uniform and summable
enclosure over:

1. every pair, triple, and quadruple of high Legendre degrees;
2. the physical P2468 base ball;
3. the L120/P122 projection boundary.

The exact Onsager weights have a square-summable high tail.  A successful
multihigh theorem should therefore retain the correlated fixed-mass response
and attach two, three, or four normalized high-block insertions before taking
the orthogonal degree sum.  The very large source margin makes that route
quantitatively plausible.  A generic independent principal/transverse
absolute bound remains excluded by the earlier no-go calculation.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p16_multihigh_center.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p16_multihigh_center.py --mode full
```

The full checker reports

```text
every_multihigh_center_sector_enclosed = 1
check = passed.
```

## Claim boundary

Established:

- the complete signed P2468+P16 source-center fourth tensor;
- exact fixed-mass multiplier derivatives in every reconstructed direction;
- separate one-, two-, three-, and four-P16 Frobenius sectors;
- exact removal of the aggregate-length cutoff.

Not established:

```text
P2468+P16 physical ball tensor enclosed = 0
cross-degree P_l/P_m multihigh sum       = 0
full P16+ multihigh sector enclosed      = 0
continuum source enclosed                = 0
continuum coercivity                      = 0
```

The source-center hierarchy is evidence for the normalized multihigh envelope;
it is not itself the continuum theorem.
