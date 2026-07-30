# Chapter 5 exact-in-length repeated-P16 center sectors

## Result

The complete source-center tensor sectors containing a repeated energy-
normalized `P16` coordinate have been reconstructed at the authoritative
`L=400` Chapter 5 source. Every aggregate length is summed by the exact
finite-angular resolvent.

The result closes all one-, two-, three-, and four-P16 sectors at the center.
It does not compare distinct high degrees or transport the tensor over the
finite `P2,P4,P6,P8` ball.

## Production inputs

The exact symmetric fourth tensor on

```text
(P2,P4,P6,P8,P16)
```

uses three independently checkpointed designs:

```text
35 pure-low quartic directions      exact in aggregate length
20 one-high P16 cubic directions    finite-tail Arb enclosure
15 two-to-four-high P16 directions  exact in aggregate length.
```

All 20 one-high jets and all 15 multihigh jets closed under
`PYTHONWARNINGS=error`. The one-high reconstruction gives

```text
one-high P16 Frobenius upper = 0.00367768487935781.
```

## Multihigh result

Exact rational subtraction and symmetric-slot restoration give

| P16 multiplicity | sector Frobenius upper |
|---:|---:|
| 2 | 0.000414397650222796 |
| 3 | 0.0000123789561252980 |
| 4 | 0.000000423230872144320 |

Normalizing by

```text
sqrt(binomial(4,k)) q_16^(k/2)
```

gives

| `k` | repeated-P16 constant | P12+ single-degree target |
|---:|---:|---:|
| 2 | 0.00482968661342957 | 46.0138848889076 |
| 3 | 0.000944104280318916 | 87.7385228092767 |
| 4 | 0.000344930759084586 | 273.197110008985 |

Every repeated-degree target closes by several orders of magnitude. Together
with the matched P12 and P14 calculations, this is constructive evidence that
the generic multihigh Cauchy failure is caused by cancellation loss. Three
isolated repeated degrees are not a uniform all-degree theorem.

## Claim boundary

Closed:

```text
P16 one-high center sector              = true
P16 repeated-degree k=2 center sector   = true
P16 repeated-degree k=3 center sector   = true
P16 repeated-degree k=4 center sector   = true
exact aggregate-length multihigh sum    = true
```

Open:

```text
uniform all-degree normalized comparison = false
distinct high-degree pairs/triples        = false
transport over the P2468 ball             = false
continuum stationary source               = false
continuum coercivity                       = false
```

## Reproduction

Production checkpoints:

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv-rigorous/bin/python \
  scripts/run_chapter5_wlc_one_high_p10_directions_l400.py \
  --high-degree 16

PYTHONWARNINGS=error PYTHONPATH=src .venv-rigorous/bin/python \
  scripts/run_chapter5_wlc_multihigh_directions_l400.py \
  --high-degree 16 --exact-infinite-length
```

Compact deterministic replay:

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_p16_center_sectors.py --mode full
```
