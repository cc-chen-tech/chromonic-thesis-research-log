# Chapter 6 shifted-activity occupation comparison

## Question

The stationary-source tail theorem gives an exact `L-infinity` tube around a
projected field, but the universal Harnack marginal cap is about ten orders of
magnitude too large for high-sector contraction.  The missing physical input
is the annealed length distribution: a uniform-in-length Harnack bound treats
arbitrarily long chains as if they all carried full weight.

This note keeps the annealed weights exactly and asks:

> Can a field-error tube be absorbed into an adverse activity shift, reducing
> the exact marginal cap to one source-local weighted-resolvent problem?

The answer is yes.  The resulting comparison is exact.  Its finite projected
evaluation exhibits a sharp contraction crossing between source degrees 20
and 40 and a wide conditional radius at degree 60.  A continuum enclosure of
the projected reference resolvent is still required before this becomes a
certified source-specific `P_2` bound.

## Exact path theorem

For a WLC path `U_s` of integer contour length `n`, define

```text
W_h[U] = exp[- integral_0^n h(U_s) ds].              (1)
```

At activity multiplier `lambda`, the raw second-moment occupation density is
defined weakly by

```text
integral Q_2[h,lambda](u) phi(u) du
 = z sum_(n>=1) n exp(-n lambda)
     integral_0^n E[phi(U_s) W_h[U]] ds,             (2)

z = exp(-beta J).                                    (3)
```

The outside factor `n` and the contour integral together give chain weight
`n^2` when `phi=1`.

Suppose the exact and reference fields satisfy

```text
||h-h_L||_infinity <= delta.                         (4)
```

Then every path obeys

```text
W_h[U] <= exp(n delta) W_(h_L)[U].                   (5)
```

Every term in (2) is a positive measure, so the error factor is absorbed into
the annealed activity:

```text
Q_2[h,lambda](u)
 <= Q_2[h_L,lambda-delta](u)                         (6)
```

pointwise whenever the shifted reference sum is normalizable.

For the exact stationary phase,

```text
M_2 = sum_n rho_n n^2 >= sum_n rho_n n = M.          (7)
```

Therefore the normalized exact second-moment marginal satisfies

```text
P_2 = ||Q_2[h,lambda]/M_2||_infinity
 <= ||Q_2[h_L,lambda-delta]||_infinity / M.          (8)
```

Equations (6)-(8) are the shifted-activity occupation theorem.  Unlike the
universal Harnack theorem, they retain the exact geometric suppression of long
chains.  They are independent of any finite polynomial reconstruction.

## Source and low-mode radii

At source degree `L`, the unconditional stationary-field theorem supplies

```text
epsilon_L = ||Q_L h||_infinity.                      (9)
```

If `eta_L` is a certified error in the low projection, the comparison uses

```text
delta_L = epsilon_L + eta_L.                        (10)
```

Let `gamma_L` be the dominant eigenvalue of the continuum transfer generator
with finite reference field `h_L`.  The shifted reference sum is normalizable
when

```text
tau_shift
 = lambda_eff - delta_L - gamma_L > 0.               (11)
```

Write the exact continuum right-hand side of (8) as `C_L(delta_L)`.  The high
interaction sector is contractive when

```text
c_L(delta_L)
 = 2 d M_2 C_L(delta_L) |kappa_(L+2)| < 1.           (12)
```

Equivalently, the cap must lie below

```text
C_L^star
 = 1/[2 d M_2 |kappa_(L+2)|].                       (13)
```

The conditional occupation radius is

```text
eta_occ
 = sup {eta>=0:
          tau_shift>0 and c_L(epsilon_L+eta)<1}.      (14)
```

It must later be intersected with the projected-generator radii:

```text
eta_combined = min(eta_occ, eta_gap, eta_tail).      (15)
```

The present finite calculation evaluates (14)-(15) diagnostically.  It does
not certify `eta_L`.

## Geometric transfer evaluation

For the projected reference field and a finite transfer degree `N`, set

```text
x_i = gamma_i-(lambda_eff-delta) < 0,                (16)

m(x) = exp(x)/(1-exp(x))^2,
s(x) = exp(x)(1+exp(x))/(1-exp(x))^3.                (17)
```

The exact infinite-length divided-mass matrix in this finite transfer space is

```text
R_ij = [m(x_i)-m(x_j)]/(x_i-x_j), i != j,
R_ii = s(x_i).                                       (18)
```

For boundary projections `a_i`, eigenvectors `U`, and Gaunt tensors `T_c`,

```text
q_c
 = z sum_ij a_i a_j R_ij (U^T T_c U)_ij.            (19)
```

The raw occupation polynomial is

```text
Q_2^(N)(mu) = sum_(c<=N) q_c Y_c(mu).                (20)
```

Tests independently sum all chain lengths through `n=300` at two multiplier
shifts and reproduce every coefficient in (19).  The activity prefactor is
recovered from the authoritative root's aggregate density and unscaled
spectral count; it is not hard-coded in the evaluator.

## Production crossing

The checker regenerated the fixed-density ordered source and continued it
through degrees

```text
12, 16, 20, 24, 32, 40, 48, 60.
```

The declared production rows are `L=20,40,60`, with controls

```text
beta J = 0.3,
d = 0.7,
u = 0.4,
l_p = 10,
M = 2.74598432547.
```

For each source degree, the transfer calculation used
`N=L,L+20,L+40,L+60`.

| source `L` | `epsilon_L` | shifted margin at `eta=0` | finest finite cap | threshold `C_L^star` | finite contraction | transfer relative spread |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.178955040303 | 0.0759507511811 | 4963.48101953 | 383.315811384 | 12.9488032377 | 2.6114125942e-5 |
| 40 | 0.0926574675218 | 0.162248323962 | 489.692956477 | 2591.14720196 | 0.188986930617 | 3.17260951656e-11 |
| 60 | 0.0625180907657 | 0.192387700718 | 289.760571884 | 8245.94245015 | 0.0351397761548 | 1.46097459948e-10 |

The individual transfer caps were

| source `L` | transfer degrees | finite caps |
|---:|:---|:---|
| 20 | 20, 40, 60, 80 | 4963.35140256, 4963.48101981, 4963.48101968, 4963.48101953 |
| 40 | 40, 60, 80, 100 | 489.692956482, 489.692956473, 489.692956461, 489.692956477 |
| 60 | 60, 80, 100, 120 | 289.760571924, 289.760571917, 289.760571926, 289.760571884 |

Thus the positivity-only source tail is too large at L20, but L40 already
crosses into finite projected contraction.  At L60 the finite contraction is
about `0.035`, leaving a factor of about 28 before the threshold.

## Conditional radius table

Monotone bisection used the finest transfer degree and stopped with bracket
width at most `1e-7`.

| `L` | finite `eta_occ` lower | upper bracket | `eta_gap` | `eta_tail` | `eta_combined` |
|---:|---:|---:|---:|---:|---:|
| 20 | 0 | 0 | 0.141829013534 | 0.0759507511466 | 0 |
| 40 | 0.0681790811343 | 0.0681791585003 | 0.228374595141 | 0.162248323962 | 0.0681790811343 |
| 60 | 0.128146908768 | 0.128147000506 | 0.258563272836 | 0.192387700718 | 0.128146908768 |

At L40 the bracket contractions are `0.9999990906` and `1.0000015928`; at
L60 they are `0.9999962351` and `1.0000005604`.  The occupation comparison,
not the generator isolation, is the active finite bottleneck at both
contractive source degrees.

## Meaning of the result

The new mechanism is not merely that a larger basis gives a smaller error.
It is the combination of three exact scalings:

1. positivity makes the stationary field tail `epsilon_L` decrease with `L`;
2. the shifted activity preserves the actual annealed suppression of long
   chains;
3. the Onsager high-sector threshold grows rapidly because
   `|kappa_(L+2)|` decays as `L^-3`.

These effects force a finite projected crossing.  The source-independent
Harnack estimate misses it because it removes the length weights before
bounding angular concentration.

The computational architecture follows the standard computer-assisted
spectral split between a finite approximate problem and analytic infinite
tails, as in the recent spectral Newton-Kantorovich framework of Cadiot,
Lessard, and Nave (`doi:10.1137/23M1607507`).  The repository has now built the
finite side and an exact comparison reduction.  It has not yet supplied the
analytic transfer tail required by that framework.

## Claim ledger

Established analytically:

- the pathwise comparison (5);
- the raw occupation inequality (6);
- the normalized exact marginal reduction (8);
- the normalizability and contraction radius definitions (11)-(15).

Established as finite projected evidence:

- independent length-sum reproduction of (18)-(19);
- authoritative fixed-density source continuation through L60;
- a finite contraction crossing between L20 and L40;
- positive conditional finite radii at L40 and L60;
- transfer-cutoff stability over the declared four-degree schedules.

Not established:

```text
low_projection_certified=0
reference_transfer_enclosed=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

In particular, transfer-cutoff agreement, however small, is not an outward
bound on the omitted continuum transfer sector.

## Next proof target

The marginal problem is now reduced to two quantitative tasks:

1. enclose the continuum projected-reference occupation cap at L60 by less
   than the factor-28 finite margin;
2. certify the exact low source projection inside the resulting radius,
   currently about `0.128` before transfer-tail allowance.

The next package should use a weighted Legendre/Sobolev tail for the finite
reference generator and an approximate inverse for the low source block.  A
matrix-function derivative bound can use the bivariate functional calculus of
Crouzeix and Kressner (`arXiv:2007.09784`), while the high diffusion diagonal
supplies the spectral tail.  Only after the projected transfer cap and low
source error are outwardly enclosed may `source_specific_p2_certified` or
`continuum_source_enclosed` change value.

## Reproduction

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_shifted_occupation.py --mode full

PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter5_wlc_infinite.py
```
