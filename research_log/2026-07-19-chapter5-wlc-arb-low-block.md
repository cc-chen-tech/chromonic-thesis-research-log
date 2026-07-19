# Chapter 5 Arb low-block diagnostic

## Result

The baseline `L=200` fixed-mass `P2` path has a rigorous Arb fourth-response
enclosure, but the generic one-direction polarization route is too coarse to
certify the complete low susceptibility tensor.

The 128-bit, length-cutoff-200 result is

```text
normalized fourth response = [1.57573780417, 1.72901701368]
working energy radius       = 0.0207509192075
P2 diagonal charge          = 0.0358786923594
available variation budget  = 0.05656512 approximately
generic polarization charge = 0.382706051834
```

Thus the enclosed diagonal direction fits:

```text
0.0358786923594 < 0.05656512.
```

However, multiplying that one-direction diagonal bound by the generic
four-linear polarization constant

```text
4^4/4! = 10.6666666667
```

gives a charge almost seven times the available budget.  This is a rigorous
no-go for the present generic-polarization proof route, not a negative
physical mode and not evidence that the exact mixed tensor is that large.

## Why the result does not certify the tensor

The Arb jet encloses the fixed-mass response along one whitened `P2`
direction, including the activity multiplier and the all-length tail.  A
uniform low-block derivative bound would require either:

- the diagonal fourth response to be enclosed uniformly over every unit
  low-mode direction before applying polarization; or
- a direct interval enclosure of the mixed fourth-response tensor and its
  operator norm.

The current calculation supplies neither.  Applying a polarization constant
to one selected direction is deliberately not promoted to a tensor theorem.

## Low/high split audit

The possibility of shrinking the finite low block was also tested at the
same `L=200` source.  For a split after degree `L0`, modes through `L0` use the
finite center response and the complement uses the exact first-omitted
Onsager/occupation bound.

| L0 | dimension | center low | base high | candidate error | variation | target |
|---:|---:|---:|---:|---:|---:|:---:|
| 80 | 40 | 0.575527 | 0.116158 | 0.0385457 | -0.919941 | no |
| 120 | 60 | 0.575527 | 0.0354755 | 0.0305509 | -0.192488 | no |
| 160 | 80 | 0.575527 | 0.0151967 | 0.0290371 | -0.00964986 | no |
| 200 | 100 | 0.575527 | 0.00785276 | 0.0285253 | 0.0565651 | yes |

At the present source cutoff and field radius, no materially smaller retained
block has a positive ball-variation target.  This rules out replacing the
100-dimensional problem by a few hand-picked modes without changing another
part of the proof budget.

## Next analytic route

The useful next variable is the projected-source cutoff, not an arbitrary
extra model parameter.  Raising that cutoff decreases the exact Sobolev
source residual and hence permits a smaller Newton ball.  A smaller ball
reduces the mixed-tensor variation charge and can also permit a lower finite
split.  The next checker should therefore jointly optimize:

```text
source cutoff, retained low split, Newton radius,
```

while keeping the exact occupation and Onsager complement bounds.  Only then
is a block-structured mixed Arb tensor calculation computationally justified.

## Claim boundary

Established:

```text
arb_fixed_mass_p2_jet_closed=true
p2_diagonal_enclosed=true
p2_diagonal_budget_positive=true
generic_polarization_budget_positive=false
```

Not established:

```text
finite_low_tensor_certified=false
finite_low_block_certified=false
continuum_source_enclosed=false
continuum_coercivity=false
```

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src python3 \
  scripts/check_chapter5_wlc_arb_low_block.py --mode smoke

PYTHONWARNINGS=error PYTHONPATH=src python3.11 \
  scripts/check_chapter5_wlc_arb_low_block.py --mode full

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest -q \
  tests/test_check_chapter5_wlc_arb_low_block.py
```

Full mode requires the `rigorous` optional dependency (`python-flint`).
