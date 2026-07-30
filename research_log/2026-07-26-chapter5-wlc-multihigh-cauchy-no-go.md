# Chapter 5 normalized multihigh Cauchy audit

## Result

The continuous-radius interval method has been applied to the sectors with
two, three, and four high harmonic arguments.  With the Chapter 5 high-degree
Onsager square sum and the complete fourth-response budget, the current
generic dimension-free Cauchy route is rigorously excluded for two and three
high arguments.  It is not excluded for four high arguments.

No physical multihigh sector is certified by this audit.

## Chapter 5 normalized targets

For even degrees `l>=16`, the complete energy-normalized generator square sum
is

```text
Q <= 0.305704587744022.
```

If a fixed-slot `k`-high response obeyed

```text
||T(h_l1,...,h_lk,.,...)|| <= C_k product_j h_lj,
```

orthogonality would give the complete sector bound

```text
sqrt(binomial(4,k)) C_k Q^(k/2).
```

Assigning the complete Chapter 5 fourth-response budget
`42744.4924770529` to each sector separately gives the deliberately generous
targets

| high multiplicity | maximum normalized constant |
|---:|---:|
| 2 | 57082.4471731977 |
| 3 | 126443.711386578 |
| 4 | 457379.033384966 |

No budget is reserved for the other sectors in this test, so exclusion is
conservative with respect to budget allocation.

## Continuous-radius lower bounds

After division by the product of the high-direction norms, the generic
fourth endpoint retains only `h_full^(4-k)`.  The same 256-cell directed
partition over the complete positive-decay analytic-radius domain gives

| `k` | uniform normalized lower | target ratio | route excluded |
|---:|---:|---:|:---:|
| 2 | 334096.664244380 | 5.85287913867 | yes |
| 3 | 173320.310676052 | 1.37073096618 | yes |
| 4 | 89913.8881281081 | 0.196585067450 | no |

Thus radius tuning cannot close the current generic `k=2` or `k=3` route.
The calculation fails closed for `k=4`: a lower bound below its allowed
target cannot prove either success or failure.

## Claim boundary

Closed:

```text
P16+ Onsager square sum                 = true
normalized target reduction            = true
k=2 generic Cauchy route excluded       = true
k=3 generic Cauchy route excluded       = true
```

Open:

```text
k=4 generic Cauchy route excluded       = false
any physical multihigh sector certified = false
full P2468 ball enclosed                = false
continuum stationary source enclosed    = false
continuum coercivity                     = false
```

The constructive route remains a correlated, degree-resolved fixed-mass
comparison.  In particular, the exact P16 source fiber already suggests that
the physical multihigh response can be much smaller than the generic Cauchy
majorant.

## Reproduction

```bash
PYTHONPATH=src PYTHONWARNINGS=error .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_multihigh_cauchy_no_go.py --mode smoke

PYTHONPATH=src PYTHONWARNINGS=error .venv-rigorous/bin/python \
  scripts/check_chapter5_wlc_multihigh_cauchy_no_go.py --mode full
```
