# Chapter 6 small-box source bridge

## Question

The L200 symmetric low-mode ball of energy radius `0.0045` did not close:
Cartesian interval evaluation allowed the susceptibility denominator to
contain zero. The componentwise Schur analysis nevertheless showed that a
smaller correction box would be sufficient if its low response and the
remaining finite high-mode cross response could be controlled.

This package asks two bounded questions:

1. Does the L200 response close on the Schur-forced symmetric coordinate box?
2. After removing the already certified P242+ exterior sector, what exact
   cross target remains for P10-P240?

It does not claim that the source correction enters the box, nor does it close
the P10-P240 transport problem.

## Certified small box

The low coordinate radius is fixed before evaluation at

```text
s = 0.0045 / 16 = 0.00028125.
```

The full checker solves the L60 source, refines the identical source at L200,
and evaluates the four-dimensional symmetric box

```text
[-s,s]^4
```

with multiplier radius `0.04`. The authoritative interval calculation gives

```text
small-box spectral gap lower     = 0.183619173844949
small-box low response upper     = 0.712663379440343
small-box response certified     = 1.
```

The high-sector response uses the same slice neighborhood as the P2468 Schur
calculation. Its field radius is not the larger Sobolev audit radius `0.14`;
it is derived from the low energy radius:

```text
field error = 2 * interaction embedding * 0.0045
            = 0.01826304073134809.
```

This gives

```text
high response upper              = 0.00437167343111419
high residual upper              = 0.00396112993373436.
```

The checker has a regression test for this energy-to-field conversion. Using
the larger Sobolev audit neighborhood would incorrectly tighten the cross
target and fail the center diagnostic.

## Revised cross target

The componentwise Schur target with four separately bounded low coordinates
is

```text
total cross ceiling              = 0.0202832089118559.
```

The independent fixed-mass all-length P242+ theorem gives

```text
P242+ exterior cross upper       = 0.00708784626637902.
```

Legendre sectors are orthogonal, so the remaining finite P10-P240 target is
computed with downward-rounded binary64 arithmetic from

```text
b_finite = sqrt(b_total^2 - b_exterior^2)
         = 0.0190044994426627.
```

This is a derived necessary target, not a certificate that the finite band
satisfies it.

## Center diagnostic

The L200 fixed-density susceptibility block was differentiated at three
preselected steps. The P10-P200 cross operator norms are

```text
h=3e-6: 0.01789877295305308
h=1e-6: 0.01789877289836934
h=3e-7: 0.017898773195105994.
```

The maximum diagnostic lies below the finite-band target by

```text
0.0190044994426627 - 0.017898773195106
    = 0.0011057262475567.
```

This is evidence that the remaining theorem is quantitatively plausible. It
is not a finite-band certificate because:

1. it is evaluated only at the center;
2. it reaches P200 rather than P240;
3. finite differences are diagnostics, not outward interval enclosures;
4. no proof yet transports the correction into the certified small box.

## Authoritative result

The full checker returns

```text
authoritative_source_evaluated=1
small_box_spectral_gap_lower=0.183619173844949
small_box_low_response_upper=0.712663379440343
small_box_response_certified=1
total_cross_ceiling=0.0202832089118559
exterior_cross_upper=0.00708784626637902
finite_band_cross_target=0.0190044994426627
center_p10_p200_cross_diagnostic=0.017898773195106
center_p10_p200_diagnostic_margin=0.0011057262475567
finite_band_cross_certified=0
localized_transport_certified=0
nonzero_p10_base=0
nonzero_p12_plus_base=0
continuum_source=0
continuum_coercivity=0
full_sphere=0
```

## Claim boundary

Closed:

```text
L200 symmetric small-box response                    = 1
slice-neighborhood high response                     = 1
P242+ fixed-mass all-length exterior cross           = 1
orthogonal finite-band target derivation              = 1
center P10-P200 diagnostic below target               = 1
```

Open:

```text
uniform P10-P240 finite-band cross                    = 0
localized correction transport into the small box     = 0
nonzero P10 base                                       = 0
nonzero P12+ base                                      = 0
continuum source                                       = 0
continuum coercivity                                   = 0
full-sphere orientation                                = 0
coexistence or phase selection                         = 0
```

The correct bounded statement is:

> At the axisymmetric zero-high-base source, the L200 low response is
> certified on the symmetric coordinate box of radius `0.00028125`. Combined
> with the certified P242+ exterior cross theorem, this leaves the explicit
> finite P10-P240 target `0.0190045`. The P10-P200 center diagnostic is below
> that target, but uniform finite-band transport, a continuum source, and
> coercivity remain open.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_small_box_source_bridge.py --mode full
```

## Paper artifact audit

The minimal-paper deterministic check reports pre-existing drift in

```text
data/fractionation.csv
data/rigid-scaling.csv
figures/figure2-fractionation.svg
figures/figure3-rigid-scaling.svg
```

The identical command on a detached clean checkout of the parent
`ee00017a079fe0a6a58801a721879e53a1c78759` reports the same four mismatches.
They are therefore not introduced by this Chapter 6 package. The fast paper
contract and local-link tests pass; the Chapter 5 generated artifacts are
left unchanged for their owning workstream.
