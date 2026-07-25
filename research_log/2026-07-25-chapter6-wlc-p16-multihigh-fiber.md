# Chapter 6 WLC: complete physical P16 source fiber

## Purpose

The exact P2468+P16 source-center tensor showed that repeated P16 arguments
are small at one point.  This calculation promotes that diagnostic to the
complete physical P16 coordinate interval

```text
P16 coordinate in [-r,r],
r = 0.012319963762321
```

while the P2468 base coordinates remain at the ordered source.

## Rigorous fiber construction

The physical interval is covered by two closed cells.  In each cell the
checker:

1. inserts the complete P16 interval into the generator;
2. encloses the fixed-mass multiplier by interval Newton;
3. proves positive all-length susceptibility;
4. retains a positive angular spectral gap;
5. reconstructs all 70 components of the symmetric fourth tensor;
6. removes the aggregate-length cutoff exactly;
7. separates the tensor by the number of P16 arguments.

The minimum cell spectral gap is

```text
0.206910263169854.
```

## Authoritative result

The 128-bit Arb run reports the maximum over both cells:

```text
all P16-containing components = 147.263055736645
exactly one P16 argument       = 138.623110065882
exactly two P16 arguments      =  48.8678832047825
exactly three P16 arguments    =   9.05378236065791
exactly four P16 arguments     =   4.44126630583242e-7
mixed fourth target            = 2701.73608171408
multihigh target margin        =   55.2865379986353
elapsed time                   =  927.35 s.
```

The physical P16 excursion amplifies the two-high and three-high sectors
substantially relative to the source center, but neither approaches the
available target.  The four-high sector remains negligible.

## Normalized constants

For P16 the certified generator square bound is

```text
h_16^2 = 0.0284638324869089.
```

Dividing the `k`-high sector by

```text
sqrt(binomial(4,k)) h_16^k
```

gives P16-specific fixed-slot constants:

| `k` | P16 fiber constant | full-tail target | target / constant |
|---:|---:|---:|---:|
| 2 | 700.897526224400 | 4440.11965684676 | 6.33491 |
| 3 | 942.670665125986 | 10910.7345998844 | 11.5743 |
| 4 | 0.000548176060222495 | 43782.2095960076 | 7.98689e7 |

Thus P16 itself fits all three normalized targets on its complete physical
fiber.  The tightest remaining channel is the two-high sector.

## Interpretation

This is the first uniform result beyond one-high order.  It shows that the
implicit fixed-mass multiplier and nonlinear P16 displacement do not create a
multihigh blow-up on the physical interval.

The next comparison should prioritize `C2`: it has the smallest normalized
margin and controls pairs of distinct high degrees.  `C3` and `C4` have much
larger margins.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p16_multihigh_center.py \
  tests/test_check_chapter6_wlc_p16_multihigh_fiber.py \
  tests/test_chapter6_wlc_multihigh_envelope.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p16_multihigh_fiber.py --mode full
```

## Claim boundary

Established:

- the complete physical P16 source-fiber cover;
- interval-Newton fixed-mass closure in every cell;
- all one-, two-, three-, and four-P16 fourth-tensor sectors;
- P16-specific normalized constants below all three full-tail targets.

Not established:

```text
P2468 base ball varied simultaneously   = 0
distinct P_l/P_m high pairs enclosed    = 0
uniform all-degree C2/C3/C4 enclosed    = 0
full P16+ multihigh sector enclosed     = 0
continuum source enclosed               = 0
continuum coercivity                     = 0
```

This is a genuine one-axis uniform theorem, not yet the full continuum lift.
