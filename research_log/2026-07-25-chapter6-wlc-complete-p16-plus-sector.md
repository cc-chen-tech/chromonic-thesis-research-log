# Chapter 6 WLC: complete one-high P16+ sector

## Purpose

The previous exterior theorem summed every even high harmonic `P16`, `P18`,
and higher after the stationary-source path entered the `P122+` angular
shell.  It did not include the signed response retained inside the L120
projection.  This calculation closes that remaining finite piece and combines
the two matching projections.

## Finite L120 calculation

For an L120 source projection, the Gaunt triangle rule gives

```text
P_l x span(P0,...,P120) -> span(P0,...,P120) = 0
for l > 240.
```

The finite task is therefore exactly the 113 even modes `P16` through `P240`.
One 128-bit Arb source-adjacent L120 cell is reused for every mode.  Their
embedded one-high fourth-tensor Frobenius bounds are summed in quadrature
because distinct Legendre degrees are orthogonal in the interaction-energy
coordinates.

The authoritative checker reports

```text
degree minimum                              = 16
degree maximum                              = 240
degree count                                = 113
finite L120 P16--P240 Frobenius upper       = 0.710224476485390
mixed fourth target                         = 2701.73608171408
finite target margin factor                 = 3804.05938004822
every finite mode enclosed                  = 1
finite L120 tail vanishes above P240        = 1.
```

Representative values decrease from

```text
P16  = 0.569387323783862
P30  = 0.0433360502236247
P60  = 0.00375668764435224
P120 = 0.000217243511511200
P140 = 3.59071974014015e-10.
```

The later `1e-12` values are at the interval-enclosure floor and are not used
to fit an asymptotic law.

## Matched complete P16+ bound

The independently certified exterior result is

```text
P16+ P122+ exterior Frobenius upper = 2234.73195468110.
```

For each high degree write the complete response as `F_l + E_l`, where `F_l`
is the finite L120 response and `E_l` is the matching P122+ exterior response.
Minkowski in the orthogonal high-degree direct sum gives

```text
sqrt(sum_l ||F_l + E_l||_F^2)
  <= sqrt(sum_l ||F_l||_F^2)
   + sqrt(sum_l ||E_l||_F^2).
```

With outward rounding, the final ledger is

```text
finite L120 P16--P240 upper          =    0.710224476485390
P122+ exterior P16+ upper            = 2234.73195468110
complete one-high P16+ upper         = 2235.442179157586
mixed fourth target                  = 2701.73608171408
target margin factor                 =    1.20859135025009
complete one-high P16+ certified     =    1.
```

This closes the previously missing infinite degree sum.  Finite flexibility
and the exact Onsager inverse-cube interaction tail make the complete
one-high high-harmonic response summable.

## Reproduction

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p16_p240_l120_projection_batch.py --mode full

PYTHONPATH=src:. python \
  scripts/check_chapter6_wlc_complete_p16_plus_ledger.py
```

The first command is the authoritative Arb calculation.  The second command
replays the two independently certified constants and their outward
Minkowski combination.

## Claim boundary

Established:

- every signed finite L120 one-high mode from P16 through P240;
- exact vanishing of the finite L120 projection above P240;
- the independently certified infinite P122+ exterior P16+ envelope;
- the complete one-high P16+ sector after matching projection boundaries.

Not established:

```text
two-or-more-high fourth-tensor sectors = 0
full P2468 ball enclosed               = 0
continuum source enclosed              = 0
continuum coercivity                    = 0
```

The next continuum lift must control the fourth-tensor sectors carrying two,
three, or four high harmonic arguments.  The one-high theorem cannot be
promoted to those sectors by symmetry alone.
