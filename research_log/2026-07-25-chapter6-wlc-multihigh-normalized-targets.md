# Chapter 6 WLC: normalized targets for every multihigh sector

## Reduction theorem

Let the interaction-energy high basis be indexed by even Legendre degrees
`l>=16`.  Write `h_l` for the generator norm of one normalized high
coordinate, and let

```text
Q >= sum_(even l>=16) h_l^2.
```

The certified Onsager tail gives

```text
Q = 0.248412029829757.
```

Suppose the fixed-slot fourth response carrying `k` high arguments satisfies
the factorized bound

```text
||T(h_l1,...,h_lk,.,...)||_F
  <= C_k product_(j=1)^k h_lj.                       (1)
```

There are `binomial(4,k)` positions for the high arguments in the symmetric
fourth tensor.  Summing the ordered high Legendre indices in the orthogonal
Hilbert basis gives

```text
||T_k||_F^2
 <= binomial(4,k) C_k^2
    sum_(l1,...,lk) product_j h_lj^2
 =  binomial(4,k) C_k^2 Q^k.
```

Therefore

```text
||T_k||_F <= sqrt(binomial(4,k)) C_k Q^(k/2).        (2)
```

Equation (2) turns each infinite cross-degree sum into one normalized scalar
comparison constant.

## Quantitative targets

Using the mixed fourth target

```text
B_target = 2701.73608171408,
```

the maximum admissible fixed-slot constants are:

| high multiplicity `k` | sector factor | required `C_k` upper |
|---:|---:|---:|
| 2 | 0.608482719051939 | 4440.11965684676 |
| 3 | 0.247621831232400 | 10910.7345998844 |
| 4 | 0.0617085365641401 | 43782.2095960076 |

The powers of the square-summable Onsager tail make the three-high and
four-high targets progressively less restrictive.

## Relation to the P16 center tensor

The exact source-center P16 result gives

```text
two-high   = 2.03667386423581e-4
three-high = 1.06002416191257e-5
four-high  = 3.48065412965395e-7.
```

Those numbers do not by themselves provide the uniform constants `C_k` in
equation (1), but their very large margins show that the target constants
above are not tuned to a source-center cancellation at machine precision.

## Claim boundary

Established:

- the exact Hilbert-space factorization of every `k=2,3,4` high-degree sum;
- outward numerical factors and admissible normalized constants;
- a fail-closed evaluator for any future certified `C_k`.

Still required:

```text
uniform normalized C2 comparison enclosed = 0
uniform normalized C3 comparison enclosed = 0
uniform normalized C4 comparison enclosed = 0
full P16+ multihigh sector enclosed        = 0
continuum source enclosed                  = 0
continuum coercivity                        = 0
```

The remaining infinite-dimensional task is now finite: construct three
correlated fixed-mass comparison constants below the displayed thresholds.
