# Chapter 6 WLC: first cross-degree C2 source-center enclosure

## Purpose

The multihigh reduction leaves the normalized two-high comparison

```text
||T(h_l,h_m,.,.)||_F <= C2 h_l h_m,
C2 < 4440.11965684676.
```

The P16 fiber controls repeated P16 arguments, but it does not test a pair of
distinct high Legendre degrees.  This calculation encloses the first such
pair, P16/P18, at the authoritative ordered source.

## Correlated mixed-jet construction

The first high derivative is taken in the P16 direction by the exact
all-length correlated resolvent identity.  The common cubic frame is

```text
(P2, P4, P6, P8, P18).
```

Its 35 exact directions carry the fixed-mass multiplier Taylor coefficients
through third order.  Consequently the P18 multiplier response is retained;
it is not frozen or bounded independently.

After reconstructing the cubic tensor, only components containing exactly one
P18 argument and two P2468 arguments are selected.  There are ten such low
pairs.  Their fixed-slot Frobenius multiplicity is

```text
2! / product_i alpha_i!,
```

not the complete fourth-tensor multiplicity.  This is exactly the norm needed
by the normalized C2 theorem.

## Authoritative result

The 128-bit Arb run reports

```text
spectral gap lower                    = 0.224714836792115
selected low-pair components          = 10
fixed-slot low-pair Frobenius upper   = 7.51306867858586e-5
h16^2                                 = 0.0284638324869089
h18^2                                 = 0.0226057457503355
normalized C2(16,18) upper            = 0.00296183766768577
normalized C2 target                  = 4440.11965684677
target margin                         = 1499109.72680554
elapsed time                          = 279.68 s
```

Every common multiplier jet, correlated resolvent jet, and exact
infinite-length sum is enclosed.

## Independent multiplicity audit

The earlier complete P2468+P16 tensor gives

```text
exactly-two-P16 Frobenius upper = 0.000203667386423581.
```

For two identical distinguished high slots, the corresponding fixed-slot
low-pair norm is

```text
0.000203667386423581 / sqrt(6)
  = 8.31468623306699e-5.
```

Dividing by `h16^2` gives

```text
C2(16,16) <= 0.0029211407974984.
```

This agrees closely with the independently reconstructed P16/P18 value.  The
agreement audits both the fixed-slot permutation factor and the mixed-jet
normalization.

## Interpretation

Distinct adjacent high degrees do not create a source-center C2 enhancement.
Both the repeated and cross-degree normalized responses are about `0.003`,
roughly six orders of magnitude below the admissible constant.

The large P16 physical-fiber value is therefore not a source-center
cross-degree effect.  It is caused by nonlinear displacement of the base
state across the physical modal interval.  The next proof should separate:

1. a source-center all-degree C2 comparison, where the margin is enormous;
2. transport of that comparison over the physical P2468 base ball.

This separation is sharper than applying the P16 fiber maximum uniformly to
every high-degree pair.

## Verification

```bash
PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python -m pytest -q \
  tests/test_chapter6_wlc_multihigh_envelope.py \
  tests/test_check_chapter6_wlc_p16_p18_c2_center.py

PYTHONPATH=src:. /tmp/chromonic-arb-venv312/bin/python \
  scripts/check_chapter6_wlc_p16_p18_c2_center.py --mode full
```

## Claim boundary

Established:

- the exact source-center P16/P18 fixed-slot C2 block;
- all fixed-mass multiplier derivatives required by the mixed response;
- exact removal of the aggregate-length cutoff;
- an independent agreement check against the repeated-P16 tensor.

Not established:

```text
all high-degree pairs enclosed           = 0
physical P2468 base ball enclosed        = 0
uniform all-degree C2 enclosed           = 0
full P16+ multihigh sector enclosed      = 0
continuum source enclosed                = 0
continuum coercivity                      = 0
```

This is the first rigorous cross-degree C2 point, not yet the uniform
all-degree theorem.
