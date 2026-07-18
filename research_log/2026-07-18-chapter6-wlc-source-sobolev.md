# Chapter 6 source-specific WLC Sobolev tail

## Result

The universal positivity tail was the wrong norm budget for the projected WLC
source.  Rotational diffusion gives additional regularity: the all-length
annealed segment marginal has a finite rotational `H1` norm.  Combining that
bound with the exact Onsager spectrum changes the squared interaction tail
from the universal `O(L^-1)` scale to `O(L^-5)`.

This sharper source residual removes the obstruction found by the corrected
source-contraction audit.  At `L120` the total field-plus-multiplier candidate
error lies inside the certified occupation radius.  At `L160` the fixed
`r=0.07` finite low-block variation target becomes positive.

This package does not certify the continuum source.  The low susceptibility is
still evaluated only at the center, so its variation over the ball remains to
be enclosed outwardly.

## Semigroup gradient theorem

For

```text
B = Delta/(2 l_p) - h - lambda,
psi_t = exp(tB) 1,
```

the heat gradient estimate and Duhamel formula give

```text
||grad psi_t||_2 <= D exp(-tau t).                  (1)
```

The production reference uses `a=0.6` and the already closed Barta/heat
constants.  Its values are

```text
tau = 0.224714836792
C   = 4.94519603618
D   = 22.4036712523
```

For recovered aggregate activity `z` and molecular density `M`, the exact sum
over every integer length is

```text
||grad q||_2
 <= 2 z D C exp(-tau) / [M(1-exp(-tau))^2]
 = 1178.84318046.                                  (2)
```

No aggregate-length cutoff or fitted tail exponent enters (2).

## Interaction tail theorem

For normalized even-Legendre coefficients `q_l`,

```text
sum_(l>L) 2 d M (-kappa_l) q_l^2
 <= [2 d M (-kappa_(L+2))/((L+2)(L+3))]
    ||grad q||_2^2.                                 (3)
```

The exact closed-form recurrence shows that
`(-kappa_l)/[l(l+1)]` decreases strictly over positive even `l`.  Since
`-kappa_l~l^-3`, the right side of (3) is `O(L^-5)`.

## Authoritative refinement

All rows use `beta J=0.3`, `d=0.7`, `u=0.4`, `l_p=10`, Barta grid `5001`, and
working field radius `r=0.07`.

| L | tau | normalized H1 bound | Sobolev residual | q block | total generator error | occupation radius | low variation budget | subordinate | finite target |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 | 0.224714836792 | 1178.84318046 | 0.0373946948375 | 0.366164046630 | 0.239438342339 | 0.138475227356 | -1.45748774629 | 0 | 0 |
| 120 | 0.224714836792 | 1178.84318046 | 0.0139175640411 | 0.331975948780 | 0.0845535221871 | 0.150000000000 | -0.0430655152318 | 1 | 0 |
| 160 | 0.224714836792 | 1178.84318046 | 0.00686681264465 | 0.323383096365 | 0.0411882109851 | 0.150000000000 | 0.345773256870 | 1 | 1 |
| 200 | 0.224714836792 | 1178.84318046 | 0.00396112993373 | 0.320271193973 | 0.0236506993444 | 0.150000000000 | 0.496802721287 | 1 | 1 |

The residual decreases without fitting an exponent, while the exact
first-omitted interaction ratio multiplied by `(L+2)^5` stays within the
analytic recurrence envelope.  The fixed-source semigroup constants are
cutoff-stable to the displayed precision.

## Claim ledger

Established:

- global projected-reference WLC semigroup gradient envelope;
- exact annealed all-length gradient sum;
- exact even-Legendre `H1` identity and first-omitted Onsager ratio;
- source-specific `O(L^-5)` squared interaction tail;
- corrected field, multiplier, and total-generator candidate budgets;
- entry into the occupation radius from `L120` and a positive finite target
  from `L160`.

Not established:

```text
finite_low_block_certified=0
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The next proof must bound the derivative of the low fixed-density
susceptibility throughout the selected ball, including its omitted-mode and
floating-point remainders.  A center finite-difference tensor alone is not
enough.

## Reproduction

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_source_sobolev.py --mode full

PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_source_sobolev.py \
  tests/test_chapter6_wlc_source_contraction.py \
  tests/test_chapter6_wlc_continuum_occupation.py \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter5_wlc_infinite.py
```
