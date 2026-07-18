# Chapter 6 WLC marginal-smoothing design

## Objective

Exploit finite-persistence WLC path structure, rather than only compactness or
an `L^infinity` covariance bound, to obtain a faster high-angular-sector bound
for the Chapter 6 response-normalized Hessian.  The result must explain the
physical regularization mechanism, reconstruct its source quantity directly
from the annealed transfer spectrum, and fail closed wherever a finite
Galerkin source is not yet a continuum enclosure.

This package does not certify continuum coercivity by itself.  It isolates the
remaining gap after proving that the interaction high tail can fall below the
observed finite physical margin at the production cutoff.

## Alternatives

### A. Abstract elliptic-resolvent domination

Combine the spectral gap of

```text
A_h = lambda - Delta/(2 l_p) + h
```

with its quadratic-form lower bound to dominate the susceptibility by a
shifted Laplace resolvent.  This can yield an `L^-5` interaction tail, but it
requires a cutoff-uniform comparison constant between the annealed,
fixed-density response and that resolvent.  The finite matrices show ample
margin but do not prove that constant.  This route is deferred.

### B. Second-length-moment angular marginal

Use pathwise Cauchy-Schwarz to dominate the response by multiplication with a
positive, normalized angular marginal `p_2`.  This gives an explicit `L^-3`
operator-max tail and makes the rigid-limit singularity visible through
`||p_2||_infinity`.  This route is selected because its continuum inequality
is exact and its only new source constant has a direct physical meaning.

### C. Full Newton-Kantorovich source and quotient enclosure

Enclose the stationary WLC source, its angular marginal, the low physical
block, and the rotational quotient simultaneously.  This is the eventual
route to unconditional continuum coercivity, but it is too large to hide
inside a tail-estimate package.  The present interfaces must expose exactly
the constants that such a later enclosure has to certify.

## Second-moment-weighted marginal

Let `rho_n` be the annealed number density of chains with integer contour
length `n`.  For a chain path `U_s`, define the segment occupation observable

```text
A_g(n) = integral_0^n g(U_s) ds.
```

The second chain-length moment is

```text
M_2 = sum_(n>=1) rho_n n^2.
```

Define `p_2` through the weak identity

```text
M_2 integral p_2(u) phi(u) du
 = sum_(n>=1) rho_n n
     integral_0^n E[phi(U_s)] ds.                  (1)
```

For the exact continuum WLC semigroup, positivity gives

```text
p_2(u) >= 0,
integral p_2(u) du = 1.                            (2)
```

Finite persistence length makes this occupation marginal smooth for every
normalizable source.  Its supremum

```text
P_2 = ||p_2||_infinity                             (3)
```

measures the strongest angular concentration after chains are weighted by
`n^2`.  It is therefore more sensitive to long-chain orientational
amplification than the ordinary segment ODF.

## Covariance domination

Pathwise Cauchy-Schwarz gives

```text
A_g(n)^2
 <= n integral_0^n g(U_s)^2 ds.                   (4)
```

The grand susceptibility is the positive sum of the left-hand side.  Fixing
molecular density is a scalar covariance Schur complement, so it can only
decrease the quadratic form.  Equations (1)-(4) therefore imply

```text
0 <= <g,Sg>
   <= M_2 integral p_2(u) g(u)^2 du
   <= M_2 P_2 ||g||_2^2.                           (5)
```

Unlike the preceding `M_2 ||g||_infinity^2` estimate, equation (5) is an
`L^2` operator bound.  It removes the harmonic addition-theorem sum that
caused the previous tail to decay only as `L^-1`.

## Ordered-phase interaction tail

In the positive Birman-Schwinger representation,

```text
D = (-W)^(1/2) S (-W)^(1/2) >= 0,
W = 2 d M K - (u M/5) Pi_2.
```

The Maier-Saupe projector is supported only at degree two.  If `Q_L` projects
onto even degrees above an even cutoff `L>=2`, equations (5) and the diagonal
Onsager spectrum give

```text
||Q_L D Q_L||
 <= 2 d M M_2 P_2
      max_(even l>L) (-kappa_l).                   (6)
```

The exact even Onsager magnitudes decrease with degree, so the maximum is at
`l=L+2`.  The established inverse-cube envelope yields

```text
||Q_L D Q_L||
 <= delta_L,
delta_L = 2 d M M_2 P_2 / (L+2)^3.                (7)
```

Equation (7) is the selected ordered-phase theorem.  It is a genuine
continuum statement when `M`, `M_2`, and `P_2` are continuum-certified.  Using
their finite-source values is diagnostic only.

## Transfer-spectrum reconstruction

Let

```text
x_i = gamma_i - lambda < 0,
c(x) = exp(x)/(1-exp(x)),
m(x) = exp(x)/(1-exp(x))^2,
s(x) = exp(x)(1+exp(x))/(1-exp(x))^3.
```

The existing molecular harmonic densities use the divided difference of
`c`.  Multiplying each chain contribution by one additional factor of `n`
replaces it by the divided difference of `m`:

```text
R_ij = (m(x_i)-m(x_j))/(x_i-x_j),  i != j,
R_ii = s(x_i).                                      (8)
```

For boundary projections `a_i`, transfer eigenvectors `U`, harmonic
multiplication tensors `T_c`, and activity amplitude `z`, the weighted modes
are

```text
q_c = z sum_ij a_i a_j R_ij (U^T T_c U)_ij.         (9)
```

The constant mode must reconstruct `q_0=M_2`.  The finite harmonic diagnostic
is

```text
p_2^(L)(u) = sum_c (q_c/M_2) Y_c(u).                (10)
```

Equation (10) need not be nonnegative at low Galerkin order because the
truncated multiplication/semigroup representation is not positivity
preserving pointwise.  Negative quadrature values must be reported, never
clipped.  Consequently `max p_2^(L)` is an observed finite-source cap, not a
certified upper bound for the exact `P_2`.

## Exact isotropic baseline

For an isotropic WLC and a normalized harmonic of degree `l>0`, set

```text
omega_l = l(l+1)/(2 l_p).
```

The fixed-density and grand responses agree in a nonconstant harmonic.  The
exact susceptibility eigenvalue is

```text
S_l = 2 sum_(n>=1) rho_n
        [n/omega_l - (1-exp(-omega_l n))/omega_l^2]
    <= 2 M/omega_l
     = 4 M l_p/[l(l+1)].                            (11)
```

Combining (11) with `-kappa_l<=l^-3` gives the exact analytic baseline

```text
||Q_L D_iso Q_L||
 <= 8 d M^2 l_p / [(L+2)^4 (L+3)].                 (12)
```

This `L^-5` isotropic rate verifies that WLC diffusion supplies stronger
smoothing before orientational localization develops.  It is not substituted
for the ordered-phase bound.

## Production interpretation

Fresh authoritative sources at `L=4,8,12` must report:

- constant-mode reconstruction and normalization errors;
- minimum and maximum of `p_2^(L)` on the source quadrature;
- exact-spectrum and inverse-cube forms of equation (6)-(7);
- observed finite physical margin and tail-to-margin ratio;
- whether the finite harmonic marginal is pointwise nonnegative;
- all continuum source, marginal-cap, low-block, and quotient flags.

The exploratory production values for the inverse-cube bound are:

| L | min p2^(L) | max p2^(L) | tail / finite margin |
|---:|---:|---:|---:|
| 4 | -0.291662287187 | 7.23262104165 | 2.35601526828 |
| 8 | -0.124654050350 | 13.5128906726 | 1.57021326898 |
| 12 | -0.00832051836725 | 14.9482469709 | 0.648021589143 |

Thus the interaction high tail becomes smaller than the observed finite
margin at `L=12`, while pointwise positivity and source convergence remain
unproved.  The checker must print both facts.

## Software interfaces

Create `src/chromonic/chapter6_wlc_marginal_smoothing.py` with:

- a pure ordered-tail theorem evaluator consuming `L`, `M`, `d`, `M_2`, and
  `P_2`;
- a pure isotropic susceptibility/tail evaluator consuming `L`, `M`, `d`, and
  `l_p`;
- a finite transfer-spectrum reconstruction of equations (8)-(10);
- a finite-source diagnostic consuming a closed Fredholm factorization.

Create `scripts/check_chapter6_wlc_marginal_smoothing.py` with smoke `L=4` and
full `L=4,8,12` schedules.  It must fail on malformed or nonstationary sources,
moment/normalization reconstruction failures, nonfinite outputs, formula
mismatches, missing schedule rows, or any attempt to promote finite inputs to
continuum certification.  Pointwise finite-Galerkin negativity is a reported
diagnostic, not a checker failure.

Create `tests/test_chapter6_wlc_marginal_smoothing.py` with independent
finite-length sums, synthetic theorem checks, isotropic direct-sum checks,
invalid-source tests, and injected checker-gate tests.

## Claim boundary

Established by this package:

- the continuum covariance domination (5);
- the ordered-phase `L^-3` interaction-tail theorem (6)-(7);
- the exact isotropic susceptibility and `L^-5` tail bound (11)-(12);
- the transfer-spectrum formula for the finite second-moment marginal;
- whether the finite-source high-tail number lies below the finite margin.

Not established by this package:

- a continuum enclosure of the stationary ordered source;
- a certified continuum upper bound on `P_2`;
- pointwise positivity of a finite harmonic reconstruction;
- a continuum enclosure of the low physical block;
- a cutoff-uniform Goldstone quotient;
- unconditional continuum coercivity;
- uniformity as `l_p` tends to infinity.

The physical conclusion is therefore precise: finite WLC diffusion supplies
an explicit local occupation smoothing mechanism strong enough to make the
observed high interaction tail sub-margin at degree 12, but the exact source
and quotient still require independent enclosure.  In the rigid limit the
loss of a uniform `P_2` cap is the identified route by which singular angular
amplification can return.
