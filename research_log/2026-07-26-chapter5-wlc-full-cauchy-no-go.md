# Chapter 5 complete P18+ Cauchy-family no-go

## Result

The sharp source gap and harmonic localization certify the `P18+` principal
and projector channels, but they do not rescue the inherited dimension-free
Cauchy estimate for the transverse channel.  A directed interval calculation
now excludes every analytic fraction for that complete `P18+` Cauchy family.

This is a no-go for the present absolute-bound architecture.  It is not a
negative physical mode and it is not a continuum stability theorem.

## Continuous radius domain

For analytic fraction `a`, the inherited transverse estimate uses

```text
eta(a)   = 2a/(1-2a)
gamma(a) = Delta [1-eta(a)^2-2a].
```

The estimate is admissible only while `gamma(a)>0`.  Multiplying by the
positive denominator `(1-2a)^2` shows that this is equivalent to

```text
1 - 6a + 8a^2 - 8a^3 > 0.
```

Its positive endpoint is approximately `0.2150798545`.  The certified
partition covers `[0,0.216]`, so it contains the entire admissible domain.

For derivative order `k=1,...,4`, the Cauchy prefactor

```text
[1/(1-2a)] [k/(a Delta)]^k h_H h^(k-1)
```

decreases on `0<a<1/4`.  Meanwhile `gamma(a)` decreases, so the geometric
chain-length moments increase.  On every interval `[a_i,a_(i+1)]`, the
right-endpoint prefactor times the left-endpoint moment is therefore a lower
bound for the absolute-value evaluator throughout that interval.

All exponentials and arithmetic in this finite reduction use 100-digit
directed rounding.

## Baseline P18+ certificate

The inputs are the authoritative sharp values

```text
uniform physical-ball gap = 1.126748413242548
P18+ interaction embedding = 0.5202653107688694
full interaction embedding = 1.927625579144212
reduced multiplier lower = 0.370015032931700
rho_N = 2.365513476625477.
```

The calculation deliberately sets all reduced-multiplier derivative charges
to zero.  Thus it tests only the fourth transverse endpoint and gives the
current architecture an additional advantage.

With 256 intervals,

```text
minimizing enclosure          = [0.185625, 0.18646875]
transverse fourth lower       = 335057.767127588
available fourth budget       =  42744.4924770529
strict excess                 = 292313.274650535.
```

The gap is almost an order of magnitude, so the conclusion is not controlled
by the partition resolution.

## Claim boundary

Closed:

```text
complete positive-decay radius domain covered = true
interval monotonicity reduction               = true
directed-rounding finite certificate           = true
current complete P18+ Cauchy family excluded   = true
```

Open:

```text
P18+ physical high sector certified            = false
P18+ transverse fixed-mass channel certified   = false
finite P10,P12,P14,P16 modes certified         = false
continuum stationary source enclosed           = false
continuum coercivity                            = false
```

The next admissible proof route must use additional WLC structure, such as
degree-dependent heat-semigroup smoothing or a correlated response identity.
Further tuning of the single Cauchy fraction cannot close this channel.

## Reproduction

Quick deterministic replay:

```bash
PYTHONPATH=src PYTHONWARNINGS=error .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_full_cauchy_no_go.py --mode smoke
```

Authoritative reconstruction of the sharp gap and embeddings:

```bash
PYTHONPATH=src PYTHONWARNINGS=error .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_full_cauchy_no_go.py --mode full
```
