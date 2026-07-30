# Chapter 5 baseline WLC Sobolev source refinement

## Result

The baseline `beta=1`, `J=0`, `d=1`, `U=0`, `l_p=10` source has passed the
finite-target part of the WLC heat-semigroup/Sobolev refinement at angular
cutoff `L=200`.  This is a quantitative bridge to a continuum stationary
source proof, not that proof itself.

The authoritative schedule is

| L | residual | H1 tail | candidate error | occupation radius | variation budget | target |
|---:|---:|---:|---:|---:|---:|:---:|
| 80 | 3.18304e-12 | 0.0582021 | 0.363887 | 0.0788097 | -3.42763 | no |
| 120 | 3.17610e-12 | 0.0216617 | 0.107342 | 0.104498 | -0.939272 | no |
| 160 | 3.17497e-12 | 0.0106877 | 0.0503373 | 0.117760 | -0.227591 | no |
| 200 | 3.17366e-12 | 0.00616520 | 0.0285253 | 0.125857 | 0.0565651 | yes |

No fitted tail exponent is used.  The source residual follows the exact
Onsager recurrence together with the WLC heat-semigroup `H1` envelope.

## Three L200 inequalities

The fixed working field radius is

```text
r = 0.04.
```

At `L=200`, all three finite-target inequalities hold:

```text
candidate field correction = 0.0285252876439 < r,
2 r                        = 0.08 < 0.125857067255,
low-response variation budget = 0.0565651218211 > 0.
```

The second inequality places the working ball inside the exact-reference
occupation radius.  The third shows that an outward low-susceptibility
variation charge smaller than `0.0565651218211` would preserve the contraction
target.

The reference spectral decay rate and normalized gradient envelope are

```text
tau                 = 0.159328176330,
normalized H1 bound = 1653.93979308.
```

The cutoff refinement decreases the energy residual and candidate correction
monotonically while increasing the occupation radius.  The first positive
target in the declared schedule occurs at `L=200`.

## What remains open

The low fixed-density susceptibility is still evaluated at the center of the
working ball.  The positive number `0.0565651` is available budget, not an
already enclosed derivative.  A continuum source theorem still requires an
outward bound on the low-block variation throughout the ball, including:

- finite-length and angular truncation remainders;
- the activity multiplier eliminated at fixed mass;
- floating-point input enclosures;
- all low directions, not only the diagonal `P2` path.

The checker consequently reports

```text
finite_low_block_certified=false
low_projection_certified=false
continuum_source_enclosed=false
continuum_coercivity=false
```

The existing Arb fixed-mass `P2` jet provides one diagonal fourth-response
component, but it is not a polarization-complete tensor enclosure for the
entire baseline low block.  It cannot by itself consume the remaining
`0.0565651` budget.

## Reproduction

Quick deterministic ledger check:

```bash
PYTHONWARNINGS=error PYTHONPATH=src python3 \
  scripts/check_chapter5_wlc_source_sobolev.py --mode smoke
```

Fresh continuation and all bounds:

```bash
PYTHONWARNINGS=error PYTHONPATH=src python3 \
  scripts/check_chapter5_wlc_source_sobolev.py --mode full
```

Checker behavior:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest -q \
  tests/test_check_chapter5_wlc_source_sobolev.py
```
