# Chapter 6 shifted-activity occupation bound design

## Objective

Convert the unknown exact second-moment angular cap into a source-local,
explicit comparison problem.  For an exact stationary field `h` lying in an
`L-infinity` tube around a supplied projected field `h_L`, absorb the complete
field error into an adverse shift of the annealed activity multiplier.  This
must produce:

1. an exact Feynman-Kac comparison theorem for the raw second-moment
   occupation density;
2. a finite projected transfer calculation at the shifted multiplier;
3. an explicit low-mode error radius preserving high-sector contraction;
4. a fail-closed distinction between the exact comparison theorem, finite
   projected evidence, and the still-missing continuum transfer-tail
   enclosure.

The package must test whether increasing the stationary source cutoff from
`L=20` to `L=60` creates a genuine contraction window.  It must not infer a
continuum result from agreement of finite transfer cutoffs.

## Alternatives

### A. Full interval Newton on the spectral eigendecomposition

Enclose the finite source, all transfer eigenpairs, the marginal, and the
infinite tail in one interval computation.  This would be decisive but is not
selected now: the current residual is built from binary64 eigendecompositions
and has neither an analytic Jacobian nor a directed-rounding matrix-function
backend.

### B. Source-local Harnack kernel

Replace the free heat kernel by the heat kernel of the numerical projected
field.  Exploratory evaluation shows that the global kernel ratio remains too
large because it controls arbitrary chain lengths and arbitrary endpoint
data.  The approach discards the decisive annealed length weights and is
rejected.

### C. Shifted-activity occupation comparison

Compare path weights before normalizing and retain the complete annealed
length sum.  The field uncertainty becomes a scalar multiplier shift, and the
reference occupation density is evaluated by the same exact geometric
transfer formulas already used in Chapter 5.  This is selected because it
uses the physical length distribution and yields a monotone scalar error
radius.

The later continuum proof should combine this reduction with a validated
spectral-tail/Newton construction.  Recent computer-assisted spectral work
uses precisely this split between a finite approximate inverse and analytic
infinite tails; see Cadiot, Lessard, and Nave,
`doi:10.1137/23M1607507`.  Matrix-function derivative norm bounds can later
use the bivariate functional-calculus estimates of Crouzeix and Kressner,
`arXiv:2007.09784`.  Neither external result is treated as a completed WLC
enclosure in this package.

## Exact path comparison

For a chain of integer contour length `n`, let `W_h[U]` be its WLC path weight
in field `h`:

```text
W_h[U] = exp[- integral_0^n h(U_s) ds].              (1)
```

At activity multiplier `lambda`, define the raw second-moment occupation
density weakly by

```text
integral Q_2[h,lambda](u) phi(u) du
 = z sum_(n>=1) n exp(-n lambda)
     integral_0^n E[phi(U_s) W_h[U]] ds,             (2)

z = exp(-beta J).                                    (3)
```

If

```text
||h-h_L||_infinity <= delta,                         (4)
```

then pathwise

```text
W_h[U] <= exp(n delta) W_(h_L)[U].                   (5)
```

Every summand in (2) is positive, hence

```text
Q_2[h,lambda](u)
 <= Q_2[h_L,lambda-delta](u)                         (6)
```

pointwise whenever the shifted reference sum is normalizable.

For the exact stationary annealed phase,

```text
M_2 = sum_n rho_n n^2 >= sum_n rho_n n = M.          (7)
```

The normalized exact second-moment marginal therefore satisfies

```text
P_2 = ||Q_2[h,lambda]/M_2||_infinity
 <= ||Q_2[h_L,lambda-delta]||_infinity / M.          (8)
```

Equations (6)-(8) are exact.  They require no finite modal positivity and no
material fit.

## Stationary source tube

At source cutoff `L`, the preceding theorem supplies the unconditional high
field tail

```text
epsilon_L = ||Q_L h||_infinity.                      (9)
```

If `eta_L` bounds the error in the low projection, then

```text
delta_L = epsilon_L + eta_L.                        (10)
```

For the supplied projected generator with dominant eigenvalue `gamma_L`, the
shifted reference sum is normalizable when

```text
tau_shift
 = lambda_eff - delta_L - gamma_L > 0.               (11)
```

Let the right-hand side of (8), evaluated for the continuum projected
generator, be `C_L(delta_L)`.  Positivity makes this function monotone in
`delta_L`.  The high interaction sector is contractive if

```text
c_L(delta_L)
 = 2 d M_2 C_L(delta_L) |kappa_(L+2)| < 1.           (12)
```

Define the conditional occupation radius

```text
eta_occ
 = sup {eta>=0:
          tau_shift>0 and c_L(epsilon_L+eta)<1}.      (13)
```

The final low-mode radius available from this package is the minimum of
`eta_occ` and the previously derived generator isolation and supplied-
multiplier radii.  It remains conditional until the low source projection is
certified.

## Finite projected transfer formula

For a finite transfer basis, let

```text
B = A_(h_L) - (lambda_eff-delta) I,
x_i = gamma_i-(lambda_eff-delta) < 0,                (14)

m(x) = exp(x)/(1-exp(x))^2,
s(x) = exp(x)(1+exp(x))/(1-exp(x))^3.                (15)
```

The divided-mass matrix is

```text
R_ij = [m(x_i)-m(x_j)]/(x_i-x_j), i != j,
R_ii = s(x_i).                                       (16)
```

For boundary projections `a_i`, eigenvectors `U`, and Gaunt tensors `T_c`,
the raw occupation modes are

```text
q_c
 = z sum_ij a_i a_j R_ij (U^T T_c U)_ij.            (17)
```

The finite polynomial is

```text
Q_2^(N)(mu) = sum_(c<=N) q_c Y_c(mu).                (18)
```

The implementation must reproduce (17) by an independent finite-length sum,
retain the raw constant mode, and report the polynomial maximum without
clipping.  Transfer cutoffs

```text
N = L, L+20, L+40, L+60                              (19)
```

measure convergence but do not enclose the omitted continuum transfer tail.

## Production schedule

Continue the authoritative fixed-density ordered source through

```text
L = 20, 40, 60                                      (20)
```

using intermediate continuation degrees where needed.  For each row:

1. compute `epsilon_L` from the unconditional source-tail theorem;
2. set `eta_L=0` and evaluate (14)-(18) over (19);
3. compute the finite contraction ratio in (12);
4. bisect the finite projected `eta_occ` using monotonicity;
5. combine it with `eta_gap` and `eta_tail` from the projected-generator
   theorem;
6. leave all continuum promotion flags false.

Exploratory values show the required crossing:

```text
L=20: epsilon_L approximately 0.179,
      finite shifted cap approximately 4963,
      contraction threshold approximately 383;

L=60: epsilon_L approximately 0.0625,
      finite shifted cap approximately 290,
      contraction threshold approximately 8246,
      finite eta_occ approximately 0.12.
```

The checker must fail if the `L=20` row is reported contractive, the `L=60`
row is reported noncontractive, monotonicity fails, any formula identity is
corrupted, or any continuum flag is promoted.

## Software interfaces

Create `src/chromonic/chapter6_wlc_shifted_occupation.py` with:

- `Chapter6ShiftedOccupationComparison` for (4)-(13);
- `Chapter6ProjectedShiftedOccupation` for (14)-(18);
- `evaluate_chapter6_projected_shifted_occupation(root, field_error_bound,
  transfer_maximum_degree, diagnostic_grid_points=20001)`;
- `evaluate_chapter6_shifted_occupation_radius(...)` for the monotone finite
  radius diagnostic.

Create `scripts/check_chapter6_wlc_shifted_occupation.py` with smoke `L=60`
and full `L=20,40,60` schedules.

Create `tests/test_chapter6_wlc_shifted_occupation.py` with direct length sums,
shift monotonicity, normalizability rejection, threshold identities, radius
bisection, transfer refinement, production gates, and injected claim-boundary
failures.

## Claim boundary

The package may claim:

1. the exact shifted-activity comparison theorem (6)-(8);
2. an explicit conditional occupation/contraction radius (13);
3. finite projected evidence that the contraction window is absent at L20
   and present with a wide margin at L60;
4. reduction of the source-specific marginal problem to a projected transfer
   tail enclosure plus a low-source enclosure.

It must not claim:

- that the exact low source projection lies within `eta_occ`;
- that transfer-cutoff agreement is a continuum occupation enclosure;
- a certified source-specific exact `P_2` cap;
- a Newton-Kantorovich source radius;
- continuum source enclosure, continuum coercivity, or completion of Chapter
  6.
