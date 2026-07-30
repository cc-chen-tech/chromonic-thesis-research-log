# Chapter 5 WLC: authoritative P12 multihigh production tensor

## Result

The source-specific `l_p=10`, retained-`P100`, aggregate-`L400` fourth
response is now complete at the source center in the five-dimensional frame

```text
(P2, P4, P6, P8, P12).
```

The new production sweep evaluated the 15 directions that remain after
consuming the already closed 35-direction pure-low tensor and 20-direction
one-high tensor.  Every fixed-mass multiplier jet and every correlated
all-length Arb response closed under `PYTHONWARNINGS=error`.

A fresh signature-checked replay gives

```text
completed directions                  = 15/15
exactly two P12 arguments, Frobenius  = 16.2557923596
exactly three P12 arguments, Frobenius=  0.786699349008
exactly four P12 arguments, Frobenius =  0.000523140690348
declared single-sector target         = 46.5
every P12 center multihigh sector     = closed
```

The tightest source-center channel is the two-high sector:

```text
46.5 / 16.2557923596 = 2.86052.
```

This sector is therefore not numerically negligible, unlike the repeated
four-high entry, but it still has a strict positive source-center budget.

## Exact reduction

For low coordinates `x=(P2,P4,P6,P8)` and high coordinate `h=P12`, write

```text
P(x,h) = L(x) + 4 h R(x) + h^2 Q(x) + h^3 B(x) + h^4 d.
```

The completed low quartic `L` and one-high cubic `R` determine 55 of the 70
symmetric fourth-tensor components.  The 15 production rays reconstruct:

- ten coefficients of the two-high quadratic `Q`;
- four coefficients of the three-high linear form `B`;
- the pure four-high coefficient `d`.

All subtraction and symmetric multiplicity restoration uses exact rational
interval arithmetic.  The reported Frobenius bounds include the complete
number of symmetric high-slot placements.

## Representative intervals

```text
D_P12^4 F
  in [-0.000507225766341, 0.000523140690348]

D_(P2+P4+P12)^4 F
  in [-4.24127391726, 7.30471081473]

D_(P6+P8+P12)^4 F
  in [-0.101429660885, 0.106321661362].
```

The wide mixed directional intervals are retained in full.  The exact
15-ray subtraction, rather than midpoint fitting, produces the final sector
upper bounds.

## Claim boundary

Closed:

- all 70 source-center tensor components in the
  `(P2,P4,P6,P8,P12)` frame;
- the complete two-, three-, and four-`P12` Frobenius sectors;
- strict source-center budget positivity for every P12 multiplicity.

Still open:

```text
P12 response over the finite P2468 ball    = false
mixed distinct P_l/P_m high sectors        = false
uniform all-degree P12+ comparison         = false
complete P12+ Hilbert-space sum            = false
continuum stationary source                = false
continuum angular error                     = false
```

A repeated-`P12` tensor is not an all-degree theorem.  In particular, the
two-high result does not yet enclose pairs with distinct degrees or prove a
uniform normalized response constant for every even `l,m>=12`.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/run_chapter5_wlc_multihigh_directions_l400.py \
  --high-degree 12 --direction-index 0
```

The completed checkpoint is replayed read-only and rejected if its source,
design, or runtime signature differs.
