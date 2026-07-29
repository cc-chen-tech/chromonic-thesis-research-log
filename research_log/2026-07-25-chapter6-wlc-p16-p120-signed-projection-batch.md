# Chapter 6 WLC: signed P16--P120 projection batch

## Purpose

The corrected projection audit separates three objects:

```text
signed L60 projection,
paths through P62--P120,
paths that visit P122 and higher.
```

The previous absolute departure bound showed that merging the last two objects
before preserving signs is rigorous but unusably large.  This note closes the
first object for every even high harmonic from P16 through P120.

## Shared-cell calculation

The authoritative P2468 source-adjacent cell is evaluated once.  Its 20
correlated common-direction coefficient families are then reused for each high
direction.  For degrees above P60, the multiplication matrix is generated in
an extended P120 Legendre basis and restricted back to the L60 signed cell.

For each even degree `l`, the checker encloses the complete exactly-one-`P_l`
fourth-tensor sector over the four-dimensional P2468 base.  Different `l`
coordinates are orthogonal in interaction-energy space, so their embedded
Frobenius bounds combine in quadrature:

```text
B_[16,120]
  <= sqrt(sum_(l=16,18,...,120) B_l^2).                (1)
```

The square root and final sum are rounded outward.

## Authoritative result

The 128-bit Arb batch reports

```text
degree minimum                         = 16
degree maximum                         = 120
degree count                           = 53
P16--P120 finite-projection upper      = 0.715723328980909
mixed fourth target                    = 2701.73608171408
finite-projection margin factor        = 3774.83305673574
every mode enclosed                    = 1
projection exterior enclosed           = 0
elapsed time                           = 1631.55 s.
```

Representative degree-resolved bounds are

| degree | embedded fourth Frobenius upper |
|---:|---:|
| 16 | 0.573771241940983 |
| 18 | 0.317241950333712 |
| 20 | 0.199812099685232 |
| 30 | 0.0436914393120149 |
| 40 | 0.0157323407045876 |
| 60 | 0.00253921990734735 |
| 70 | 1.14002793870400e-5 |
| 80 | 3.31059717528445e-9 |
| 100 | 1.51408793729951e-12 |
| 120 | 1.26096038841070e-12 |

The final values approach the Arb enclosure floor; no asymptotic decay law is
inferred from that plateau.

Combining equation (1) in quadrature with the separately enclosed L60 P10,
P12, and P14 sectors gives

```text
P10--P120 signed L60 projection upper = 9.365971810200898
target margin factor                  = 288.462973887184.
```

This identifies the remaining obstruction sharply: it is not the signed high
response inside L60.  It is the response carried by paths that leave L60.

## Claim boundary

Established:

- one shared source-adjacent P2468 cell for all 53 high-mode evaluations;
- signed finite-projection one-high tensors for every even P16--P120 mode;
- an outward orthogonal Frobenius sum over those modes;
- a separate outward P10--P120 signed L60 projection ledger.

Not established:

```text
P62--P120 departure paths enclosed sharply = 0
matched L120 plus P122+ certificate         = 0
full P2468 ball enclosed                    = 0
continuum source enclosed                   = 0
continuum coercivity                        = 0
```

The next constructive step is a signed L120 source-adjacent cell.  Only after
that cell closes can the existing P122+ marked tail be added with matching
projection boundaries.
