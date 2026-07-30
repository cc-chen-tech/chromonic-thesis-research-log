# Chapter 6 fixed-mass low-response tensor

## Result

The `L60` fixed-density susceptibility has a stable finite derivative tensor in
the interaction-energy coordinates.  Its norm is small compared with the
positive `L160,r=0.07` Sobolev variation budget:

```text
finite tensor norm upper diagnostic = 0.397446972896
working energy radius               = 0.0344958985345
linear response variation           = 0.0137102904499
available low-response variation    = 0.345773256870
outward remainder allowance         = 0.332062966420
allowed tensor variation on ball    = 9.62615790651
```

This is substantial progress toward the missing low-block enclosure.  The
remaining outward tensor bound can be coarse by an order of magnitude and
still close the `L160` target.

It is not yet a certificate.  The tensor uses central finite differences at a
finite modal cutoff.  Step agreement and small high-direction slices do not
bound truncation, floating-point, omitted-direction, or ball-variation
remainders.

## Fixed-mass construction

For every interaction coordinate perturbation

```text
delta h = A^(1/2) delta x,
```

the scalar multiplier is re-solved so that the molecular mass residual is
below `1e-12`.  The response is then formed by the same Schur complement and
interaction whitening used in the source-contraction theorem.  Thus the
computed tensor differentiates the fixed-mass response, not the fixed-
multiplier response.

For matrix slices

```text
C_k = partial B/partial x_k,
```

the finite Cauchy estimate is

```text
||sum_k x_k C_k||_2
 <= ||x||_2 [sum_k ||C_k||_2^2]^(1/2).              (1)
```

## Full finite diagnostic

Production uses all 30 even directions through `L60`, tensor steps
`3e-4,1e-4,3e-5`, and response-Jacobian steps `3e-6,1e-6`.

The first twelve slice operator norms at the smallest tensor step are

| degree | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| norm | 0.367526002 | 0.143902995 | 0.0441167595 | 0.00709815551 | 0.0102619572 | 0.00692534141 | 0.00348345849 | 0.00156565125 | 0.000689946289 | 0.000319093331 | 0.000166256453 | 0.000100278716 |

The remaining slices are below `6.1e-5` except for finite-difference noise at
the `1.7e-5` scale.  This observed decay is not used as a tail theorem.

Global diagnostics are

```text
tensor Frobenius norm          = 0.397934445735
slice Cauchy bound             = 0.397427458082
step-spread allowance          = 9.75740614029e-6
upper finite diagnostic        = 0.397446972896
maximum mass residual          = 9.97508332786e-13
maximum permutation defect     = 3.69896276324e-5
```

## Exact next target

The low-response variation budget decomposes as

```text
V_allow = R_E ||C(0)|| + R_E sup_ball ||C(x)-C(0)||
          + numerical/modal transfer errors.        (2)
```

After charging the finite center tensor, equation (2) permits

```text
sup_ball ||C(x)-C(0)||
 + transferred numerical/modal errors / R_E
 <= 9.62615790651.                                  (3)
```

The next proof should attack (3) with an analytic semigroup derivative bound
or a validated finite-dimensional Taylor model plus a separate continuum
tail.  It must not replace the right side by finite-difference step spread.

## Claim ledger

Established:

- fixed-mass multiplier closure at every tensor probe;
- finite Schur-reduced, interaction-whitened response tensor;
- finite matrix inequality (1);
- stable 30-direction center diagnostic;
- positive `L160` remainder target and explicit allowance (3).

Not established:

```text
finite_low_tensor_certified=0
finite_low_block_certified=0
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

## Reproduction

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_low_tensor.py --mode full

PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_low_tensor.py \
  tests/test_chapter6_wlc_source_sobolev.py \
  tests/test_chapter6_wlc_source_contraction.py
```
