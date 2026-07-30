# Chapter 5 exact-in-length repeated-P14 center sectors

## Result

The complete source-center tensor sectors containing a repeated energy-
normalized `P14` coordinate have been reconstructed at the authoritative
`L=400` Chapter 5 source.  Every aggregate length is summed by the exact
finite-angular resolvent.

The result closes all one-, two-, three-, and four-P14 sectors at the center.
It does not yet compare distinct high degrees or transport the tensor over
the finite `P2,P4,P6,P8` ball.

## Production inputs

The exact symmetric fourth tensor on

```text
(P2,P4,P6,P8,P14)
```

uses three independently checkpointed designs:

```text
35 pure-low quartic directions      exact in aggregate length
20 one-high P14 cubic directions    finite-tail Arb enclosure
15 two-to-four-high P14 directions  exact in aggregate length.
```

All 20 one-high jets and all 15 multihigh jets closed under
`PYTHONWARNINGS=error`.  The one-high sector reconstruction gives

```text
one-high P14 Frobenius upper = 0.00695408455778177.
```

## Multihigh result

Exact rational subtraction and symmetric-slot restoration give

| P14 multiplicity | sector Frobenius upper |
|---:|---:|
| 2 | 0.000840882112808791 |
| 3 | 0.0000476705739795376 |
| 4 | 0.00000165464440903433 |

Normalizing by

```text
sqrt(binomial(4,k)) q_14^(k/2)
```

gives

| `k` | repeated-P14 constant | P12+ single-degree target |
|---:|---:|---:|
| 2 | 0.00755083268535275 | 46.0138848889076 |
| 3 | 0.00245880123403609 | 87.7385228092767 |
| 4 | 0.000800525908532563 | 273.197110008985 |

Every repeated-degree target closes by several orders of magnitude.

The very small values also confirm that the generic dimension-free Cauchy
no-go is a limitation of that proof architecture, not evidence of a large
source-center P14 response.

## Claim boundary

Closed:

```text
P14 one-high center sector              = true
P14 repeated-degree k=2 center sector   = true
P14 repeated-degree k=3 center sector   = true
P14 repeated-degree k=4 center sector   = true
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
  --high-degree 14

PYTHONWARNINGS=error PYTHONPATH=src .venv-rigorous/bin/python \
  scripts/run_chapter5_wlc_multihigh_directions_l400.py \
  --high-degree 14 --exact-infinite-length
```

Compact deterministic replay:

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_p14_center_sectors.py --mode full
```
