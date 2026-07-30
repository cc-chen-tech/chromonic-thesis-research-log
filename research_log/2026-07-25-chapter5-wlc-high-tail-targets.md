# Chapter 5 P12-and-higher response targets

## Reduction

After treating the retained `P2,P4,P6,P8` ball and the separate one-`P10`
sector, the remaining high interaction-energy coordinates begin at `P12`.
For one normalized high coordinate of degree `l`, multiplication by the
whitened WLC field has squared norm bounded by

```text
2 rho_N (2l+1) (-kappa_l).
```

The exact Onsager recurrence plus its analytic inverse-cube remainder gives

```text
Q = sum_(even l>=12) ||D_l||^2
  <= 0.412561242164231
```

at the Chapter 5 L400 source density
`rho_N=2.365513476625477`.

If a fixed-slot fourth response with `k` high arguments obeys

```text
||T(h_l1,...,h_lk,.,...)||_F
  <= C_k product_j ||h_lj||,
```

then orthogonality and the symmetric tensor slots imply

```text
||T_k||_F <= sqrt(binomial(4,k)) C_k Q^(k/2).
```

The current preconditioned-source trial allowance corresponds to a fourth
response coefficient budget

```text
0.0964917743151 / 0.00207509192075 = 46.5.
```

## Source-specific ceilings

Applying the complete budget to each sector separately gives the following
necessary ceilings:

| high multiplicity | sector factor | maximum normalized response constant |
|---:|---:|---:|
| 1 | 1.28461860824796 | 36.1975139558499 |
| 2 | 1.01056453095117 | 46.0138848889076 |
| 3 | 0.529983848726063 | 87.7385228092767 |
| 4 | 0.170206778536093 | 273.197110008985 |

These are deliberately generous per-sector ceilings: a final combined proof
must allocate one common budget among the retained-low, one-high, and
multihigh contributions.  They nevertheless turn the infinite P12+ problem
into four explicit normalized comparison tasks.

## Fail-closed certificate consumer

`evaluate_chapter5_wlc_factorized_high_sector(...)` now applies the exact
orthogonal sum only after receiving both

```text
normalized_fixed_slot_response_constant = C_k
normalized_comparison_enclosed           = true.
```

It reports the outward-rounded total

```text
sqrt(binomial(4,k)) C_k Q^(k/2)
```

and closes only if that number lies below the declared sector budget.  A
single-degree, source-center or floating-point diagnostic must pass
`normalized_comparison_enclosed=false`; even a numerically tiny value then
remains an open certificate.  This makes the missing theorem executable
without promoting the ongoing P12 production sweep to an all-degree claim.

## Claim boundary

Closed:

- the exact Onsager weighted square-tail enclosure;
- the Hilbert-space product sum for each high multiplicity;
- the four source-specific scalar targets.

Open:

```text
P12+ one-high normalized comparison enclosed = false
P12+ multihigh comparisons enclosed           = false
finite P2468 ball certified                   = false
continuum source enclosed                     = false
```

The target reduction is not a response estimate.  A future proof must produce
constants below a jointly allocated version of the displayed ceilings.

## Reproduction

```bash
PYTHONPATH=src PYTHONWARNINGS=error \
  python scripts/check_chapter5_wlc_high_tail_targets.py

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error \
  python -m pytest -q tests/test_chapter5_wlc_high_tail_targets.py
```
