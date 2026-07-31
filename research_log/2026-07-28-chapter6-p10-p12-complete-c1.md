# Chapter 6 complete P10+P12 exactly-one-high response

> **Provenance correction (2026-07-31).** The numerical 478/478 replay below
> combines L60 P2468 leaf cells with P10/P12 responses evaluated from the last
> L120 projection-refinement root. The response artifacts do not record that
> exact source state. The combined value is therefore a mixed-source
> diagnostic, not a C1 certificate; the corresponding theorem flag is now
> fail closed.

## Question

Can the exactly-one-high angular response omitted from a P2468 low-mode
description be enclosed on every certified source leaf, including P10 and the
entire P12+ insertion tail, without promoting the result to a nonzero-high-base
or continuum theorem?

This is a robustness condition for the Chapter 5 ordered branch. It tests
whether that branch can look stable only because higher angular variations
were omitted. It does not determine coexistence chemical potentials,
pressures, or a binodal.

## Exact source-key closure

The P10 support-hull builder consumed seven disjoint resumable inputs:

```text
main shards 0,1,2,3                     = 96 + 96 + 96 + 95
mod-15 shard indices 4,9,14             = 32 + 32 + 31
total exact source keys                 = 478
failed records                          = 0
duplicate records                       = 0
foreign records                         = 0
missing records                         = 0
```

The builder validates every row against the authoritative P2468 depth-5
source task, rejects duplicate, failed, altered, missing, or foreign rows, and
writes records in authoritative source order.

The immutable P10 artifact is:

```text
data/processed/chapter6-p10-support-hull/
  chapter6_p10_support_hull_cover_v1.jsonl.gz
```

Its deterministic hashes are:

```text
raw SHA256  = 4b3e3e9a108a7ee83bc173dcfc44642c13fb28376bf3c47462b58debed630147
gzip SHA256 = 452a2a41f80edf58c11c039bab8caf04cca9af5a0f15355098150e571213e93b
```

## P10 replay

Zero-recomputation full replay reported:

```text
source leaves                           = 478
enclosed leaves                         = 478
failed leaves                           = 0
maximum finite P10 upper                = 1235.07611319858
maximum exterior P10 upper              =   48.914993616311
maximum complete P10 upper              = 1277.51922929737
maximum-complete leaf                   = 4.0.0.0
mixed fourth-tensor target              = 2701.73608171408
minimum target margin factor            =    2.114830070464
```

## P10+P12 C1 combination

P10 and P12+ insertion degrees are orthogonal. On each exact source leaf the
joint C1 checker therefore combines their complete bounds by an outward-rounded
Euclidean norm, rather than by adding separately maximized values.

```text
source leaves                           = 478
enclosed leaves                         = 478
failed leaves                           = 0
maximum complete P10 upper              = 1277.51922929737
maximum complete P12+ upper             = 1696.7310545579
maximum joint C1 upper                  = 2098.76995175086
maximum joint-C1 leaf                   = 3.0.1.0
mixed fourth-tensor target              = 2701.73608171408
minimum target margin factor            =    1.28729500794511
minimum projected spectral gap          =    0.176772956602084
```

Thus the certified axisymmetric P2468 low-mode ball is not destabilized by the
complete exactly-one-high P10/P12+ response at zero high-mode base coordinate.
This closes one necessary robustness condition for the Chapter 5 branch.

## Claim boundary

Established:

- authoritative 478-leaf P10 support-hull artifact and replay;
- authoritative 478-leaf P12+ one-high artifact and replay;
- exact-key, leafwise P10+P12 orthogonal C1 enclosure.

Not established:

```text
nonzero P10 base coordinate             = 0
nonzero P12-or-higher base coordinate   = 0
continuum source enclosed               = 0
continuum coercivity                    = 0
full-sphere arbitrary orientation       = 0
coexistence chemical potentials         = 0
coexistence pressure equality           = 0
phase diagram or global phase selection = 0
```

The result is a stability auxiliary line for Chapter 5, not a substitute for
the coexistence calculation. Further Chapter 6 work must connect this
certificate to a continuous source theorem or to a measurable change in
chemical potential, pressure, or the phase diagram.
