# Chapter 6 WLC stationary-source tail and conditional generator theorem

## Question

The finite-flexibility Harnack theorem proves that the exact positive
second-moment marginal is bounded at every finite persistence length, but its
source-independent constant is far too large for the continuum stability
estimate.  The remaining question is therefore source specific:

> Can the actual stationary WLC field be separated into a rigorously small
> harmonic tail and a finite low block whose transfer generator remains
> isolated under an explicit source error?

This package proves the high-field tail without reference to a numerical
source and proves a conditional transfer-generator enclosure around any
supplied projected source.  It also measures the missing low-mode and Newton
budgets on the authoritative ordered branch.  It does not certify those two
missing budgets.

## Unconditional stationary-source tail

Use normalized axisymmetric harmonics

```text
Y_l(mu) = sqrt(2l+1) P_l(mu),
integral_0^1 Y_l Y_j dmu = delta_lj.                 (1)
```

For a positive normalized segment ODF `p`,

```text
p_l = integral_0^1 Y_l(mu) p(mu) dmu,
|p_l| <= sqrt(2l+1).                                 (2)
```

Above degree two the stationary unified Onsager/Maier-Saupe equation has no
Maier-Saupe contribution and gives exactly

```text
h_l = 2 d M kappa_l p_l,  l=4,6,8,... .              (3)
```

For an even cutoff `L`, positivity therefore implies

```text
||Q_L h||_infinity
 <= 2 d M sum_(l even>L) |kappa_l| (2l+1),           (4)

||Q_L h||_2
 <= 2 d M [sum_(l even>L) kappa_l^2 (2l+1)]^(1/2).  (5)
```

The exact even Onsager spectrum obeys

```text
|kappa_l| <= l^-3.                                   (6)
```

After exact summation through `T=2N`, elementary integral remainders give

```text
sum_(l even>T) (2l+1)/l^3
 <= 1/(2N) + 1/(16N^2),                              (7)

sum_(l even>T) (2l+1)/l^6
 <= 1/(64N^4) + 1/(320N^5).                          (8)
```

Equations (4)-(8) are an unconditional continuum theorem: every exact
finite-density axisymmetric stationary source has explicit finite `L∞` and
`L2` harmonic tails.  No finite Galerkin source, reconstructed positivity, or
fitted constant enters this statement.

## Projected transfer generator

For a supplied finite field

```text
h_L = sum_(2<=l<=L, l even) h_l Y_l,                 (9)
```

define

```text
A_L = Delta/(2 l_p) - h_L.                           (10)
```

Splitting the full even axisymmetric space at degree `L` gives

```text
A_L = [[A_PP, B*], [B, A_QQ]].                       (11)
```

Multiplication by a degree-`L` field maps `P_L` only through degree `2L`, so
the cross block is computed exactly in a degree-`2L` Gaunt basis.  The high
block satisfies

```text
A_QQ <= alpha_L I,
alpha_L = -(L+2)(L+3)/(2 l_p) + ||h_L||_infinity,   (12)
```

with the finite coefficient bound

```text
||h_L||_infinity
 <= sum_(2<=l<=L) |h_l| sqrt(2l+1).                  (13)
```

Let `lambda_1>lambda_2` be the two largest eigenvalues of `A_PP`,
`b=||B||`, and `phi_1` the normalized top eigenvector.  Then

```text
beta_L = max(lambda_2, alpha_L) + b,                 (14)

r_L = ||B phi_1||,                                   (15)
```

and, whenever `g_L=lambda_1-beta_L>0`, the Temple enclosure is

```text
lambda_1
 <= gamma_1(A_L)
 <= lambda_1 + r_L^2/g_L.                            (16)
```

## Conditional exact-source tube

Let `eta_L` be a certified `L∞` error between the exact low projection and
the supplied field, and let the unconditional tail from (4) be
`epsilon_L`.  The complete multiplication-operator uncertainty is

```text
delta_L = eta_L + epsilon_L.                         (17)
```

Weyl perturbation gives

```text
gap_exact >= g_L - 2 delta_L.                        (18)
```

The admissible low-mode radius preserving isolation is therefore

```text
eta_gap = max(0, g_L/2 - epsilon_L).                  (19)
```

For the supplied annealed multiplier `lambda_eff`, the aggregate-length sum
is normalizable if

```text
lambda_1 + r_L^2/g_L + delta_L - lambda_eff < 0,     (20)
```

which allows the low-mode radius

```text
eta_tail
 = max(0, lambda_eff-lambda_1-r_L^2/g_L-epsilon_L).  (21)
```

Equations (18)-(21) are rigorous conditional statements.  The production
table sets `eta_L=0` only to measure the available tube.  It does not prove
that the exact low projection lies in that tube.

## Finite Newton and marginal diagnostics

At fixed molecular density, zero-pad the finite root into larger bases while
keeping its multiplier fixed.  The centered finite Jacobian reports

```text
||J_L^-1||_2,
cond_2(J_L),
||J_L^-1||_2 ||R_lift||_2.                           (22)
```

The second-length-moment marginal is reconstructed exactly within the finite
basis.  Its coefficient absolute-sum bound is

```text
P_2^(L),poly
 <= sum_(l<=L) |q_l| sqrt(2l+1).                     (23)
```

The corresponding observed high-sector contraction diagnostic is

```text
c_L^obs
 = 2 d M_2 P_2^(L),poly |kappa_(L+2)|.              (24)
```

Equation (22) is not a Newton-Kantorovich radius because no Jacobian
Lipschitz enclosure is supplied.  Equation (23) bounds only the finite
polynomial, not the exact positive marginal.  Consequently (24) is an
observed finite contraction, not a continuum theorem.

## Production refinement

The checker regenerated the authoritative `L=12` ordered coexistence source,
held its molecular density fixed, and continued the ordered root through
`L=16,20`.  The controls were

```text
beta J = 0.3,
d = 0.7,
u = 0.4,
l_p = 10,
M = 2.74598432547.
```

Every row used lifts `L+4,L+8,L+16`.  The source-tail exact spectrum was
summed through degree 2000 and enclosed beyond it by (7)-(8).

| `L` | `M2` | `lambda_eff` | source `L∞` tail | source `L2` tail | projected gap `g_L` | Temple correction | conditional exact gap at `eta=0` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 21.1365546901 | 1.89497193704 | 0.285356577531 | 0.0105330677809 | 0.640533340863 | 1.20324512265e-5 | 0.0698201858012 |
| 16 | 21.1366124476 | 1.89497821200 | 0.219949477145 | 0.00627152845550 | 0.641220341099 | 2.26841538352e-8 | 0.201321386809 |
| 20 | 21.1366125435 | 1.89497822225 | 0.178955040303 | 0.00415611731772 | 0.641568107675 | 3.46237239213e-11 | 0.283658027069 |

The conditional normalizability and finite diagnostic budgets are

| `L` | tail exponent upper at `eta=0` | `eta_gap` | `eta_tail` | `||J^-1||2` | final lift residual | finite polynomial cap | observed contraction | universal Harnack contraction |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0.0304621060820 | 0.0349100929006 | 0 | 5.00706483612 | 1.59566502518e-5 | 15.6225702185 | 0.153188421310 | 3.53369213634e11 |
| 16 | -0.0349562928383 | 0.100660693405 | 0.0349562928383 | 5.00880540871 | 4.30662011190e-7 | 15.7311957573 | 0.0739803157580 | 1.69476583362e11 |
| 20 | -0.0759507511466 | 0.141829013534 | 0.0759507511466 | 5.00881450696 | 1.05739766512e-8 | 15.7380637155 | 0.0410576951122 | 9.40152967160e10 |

The exact stationary-field tail decreases monotonically over this schedule,
while the projected gap remains near `0.641`.  Hence the conditional tube
widens with refinement.  The supplied multiplier does not survive the
unconditional high tail at `L=12`, but it acquires a positive admissible
low-mode radius at `L=16` and widens further at `L=20`.

The lift residual decreases by roughly three orders of magnitude from L12 to
L20, while the finite Jacobian inverse norm remains near five.  This is strong
finite evidence that the branch is approaching a consistent source.  It is
not a validated Newton theorem.

The observed high-sector contraction is already below one at L12 and falls
to about `0.041` at L20.  In contrast, the source-independent Harnack
contraction remains above `9e10`.  The exact continuum conclusion therefore
requires a sharp source-specific marginal enclosure; the universal cap
cannot supply it.

## Claim ledger

Established unconditionally:

- positivity and stationarity imply the explicit source-tail bounds
  (4)-(8) for every finite `M` and `d`;
- the source tail tends to zero as the even cutoff tends to infinity.

Established conditionally on a supplied low projected field:

- the infinite projected-field transfer generator has the block and Temple
  enclosure (12)-(16);
- any certified low-mode error below `eta_gap` preserves a positive exact
  spectral gap;
- any certified low-mode error below `eta_tail` preserves the supplied
  multiplier's aggregate-length normalizability.

Established as finite diagnostics:

- the fixed-density ordered roots close at `L=12,16,20`;
- the final lift defect falls from `1.60e-5` to `1.06e-8`;
- the finite polynomial high sector is contractive at every tested cutoff;
- the conditional gap is positive from L12 and the conditional
  normalizability radius is positive from L16.

Not established:

```text
low_projection_certified=0
source_specific_p2_certified=0
newton_lipschitz_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

In particular, no finite residual, decreasing sequence, or finite polynomial
cap is promoted to a continuum certificate.

## Next proof package

The present results identify three concrete constants that the next package
must supply:

1. a validated low-projection error smaller than `eta_gap`, and preferably
   smaller than `eta_tail`;
2. a source-specific exact marginal cap below the printed contraction
   threshold;
3. a Jacobian Lipschitz enclosure turning (22) into a radii-polynomial or
   Newton-Kantorovich proof.

The natural next step is a weighted analytic or Sobolev ball around the L20
source.  The unconditional coefficient tail (4)-(8) supplies its high-mode
part; interval arithmetic on the finite low block must supply the first and
third constants, while semigroup comparison localized around that ball must
supply the second.  Only after all three close can the current axisymmetric
Chapter 6 source be called continuum enclosed or coercive.

## Reproduction

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_source_tail.py --mode full

PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter6_wlc_harnack_cap.py \
  tests/test_chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter5_wlc_infinite.py
```
