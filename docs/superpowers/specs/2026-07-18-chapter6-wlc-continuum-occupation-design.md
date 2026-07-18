# Chapter 6 continuum WLC occupation design

## Objective

Replace finite transfer-cutoff agreement by a direct continuum upper bound on
the shifted reference occupation density.  The result must certify the L60
high-sector contraction without assuming that the finite transfer polynomial
encloses the omitted angular modes.

The package addresses only the projected reference field.  It leaves the
unknown low projection of the exact nonlinear source for the subsequent
Newton-Kantorovich package.

## Alternatives

### A. Finite-section matrix-function perturbation

Enclose the difference between the infinite divided-mass operator and its
finite Galerkin matrix using block Schur complements and a Fréchet derivative
bound.  This follows the standard finite-plus-tail architecture, but it still
requires outward eigenvector, matrix-function, and polynomial reconstruction
bounds.  It is unnecessarily indirect for the present contraction margin.

### B. Global Feynman-Kac potential bound

Use only

```text
psi_t <= exp[t sup(-h_L-lambda_shift)].
```

For the L60 source the exponent is positive, approximately `0.718`, so the
annealed length sum diverges.  This reproduces the failure of the old
source-independent Harnack route and is rejected.

### C. Barta spectral bound plus heat-semigroup smoothing

Bound the continuum principal transfer eigenvalue with a positive analytic
trial function, then combine the certified spectral decay with short-time
rotational heat-kernel smoothing.  This gives a fully continuum occupation
bound and preserves the exact annealed length sum.  Selected.

Projection-based spectral bounds use the inverse first-omitted eigenvalue as
the natural Galerkin constant; this agrees with the role of the
`l(l+1)` rotational-diffusion diagonal here.  The recent spectral-Galerkin
lower-bound framework of Liu (`arXiv:2607.04247`) makes this projection-gap
principle explicit.  The later nonlinear source proof will follow the
finite-approximate-inverse plus analytic-tail Newton architecture of Cadiot,
Lessard, and Nave (`arXiv:2302.12877`).

## Continuum generator

For the finite reference field

```text
h_L(mu) = sum_(2<=l<=L, even) h_l sqrt(2l+1) P_l(mu),
```

define

```text
A_L = Delta_S2/(2 l_p) - h_L,
B_L = A_L - lambda_shift,
lambda_shift = lambda_eff - delta.                  (1)
```

The shifted-activity theorem requires the raw second-moment occupation of
`B_L`.

## Barta principal-eigenvalue enclosure

Choose the positive regular trial function

```text
phi_a(mu) = exp(a mu^2),   a>0.                     (2)
```

For an axisymmetric function,

```text
Delta_S2 f = (1-mu^2) f'' - 2 mu f',
```

so

```text
(A_L phi_a)/phi_a
 = [2a + (4a^2-6a)mu^2 - 4a^2 mu^4]/(2 l_p)
   - h_L(mu)
 = g_a(mu).                                         (3)
```

Barta's inequality gives

```text
gamma_L = sup spectrum(A_L) <= sup_(0<=mu<=1) g_a(mu).
                                                               (4)
```

On a uniform grid with spacing `Delta mu`,

```text
sup g_a
 <= max_grid g_a + (Delta mu/2) ||g_a'||_infinity.  (5)
```

Use

```text
||h_L'||_infinity
 <= sum_l |h_l| sqrt(2l+1) l(l+1)/2,                (6)
```

and the explicit derivative of the quartic in (3).  Grid values and bounds
are evaluated with 50-digit `Decimal` arithmetic from the exact binary64
source coefficients.  The production controls are

```text
a = 4.5,
grid points = 20001.
```

Exploratory L60 values are

```text
max_grid g_a       = 1.66708069357,
Lipschitz allowance = 0.000795672975,
gamma_upper         = 1.66787636665.
```

## Heat-semigroup envelope

Let

```text
tau = lambda_shift - gamma_upper > 0,               (7)
W   = H_L - lambda_shift,
H_L = sum_l |h_l| sqrt(2l+1).                       (8)
```

The global Feynman-Kac estimate gives

```text
||exp(t B_L) 1||_infinity <= exp(Wt).                (9)
```

For a smoothing time `a_s>0`, semigroup domination and (7) give, for
`t>=a_s`,

```text
||exp(t B_L) 1||_infinity
 <= exp(W a_s) sqrt(K(a_s)) exp[-tau(t-a_s)],       (10)

K(a_s)
 = sum_(l>=0, even) (2l+1)
     exp[-a_s l(l+1)/l_p].                          (11)
```

The heat trace is summed through an even terminal degree `T`.  With
`c=a_s/l_p`, its omitted even tail is bounded by the larger all-degree tail

```text
R_T
 <= [2(T+1)+1 + 1/c]
      exp[-c(T+1)(T+2)].                            (12)
```

Use `a_s=0.6` and `T=80` in production.

Define

```text
S = exp(W a_s) sqrt(K),
C = S exp(tau a_s),
t_star = log(C)/(W+tau),                            (13)

b(t) = min(exp(Wt), C exp(-tau t)).                 (14)
```

Then `||exp(tB_L)1||_infinity <= b(t)`.

## Exact annealed occupation sum

The continuum raw occupation density is

```text
Q_2(u)
 = z sum_(n>=1) n integral_0^n
     psi_s(u) psi_(n-s)(u) ds,

psi_t = exp(tB_L)1,
z = exp(-beta J).                                   (15)
```

Equations (14)-(15) imply

```text
||Q_2||_infinity
 <= z sum_(n>=1) n I_n,
I_n = integral_0^n b(s)b(n-s) ds.                  (16)
```

For `n>=N=ceil(2t_star)`,

```text
I_n = exp(-tau n) [A + C^2 n],                     (17)

A = 2C(C-1)/(W+tau) - 2C^2 t_star.                 (18)
```

The finitely many `n<N` integrals are evaluated exactly by splitting at
`t_star` and `n-t_star`.  The remaining infinite sum uses the closed
geometric moments

```text
S_1(N,r) = sum_(n>=N) n r^n,
S_2(N,r) = sum_(n>=N) n^2 r^n,
r = exp(-tau).                                      (19)
```

No chain-length or angular transfer cutoff remains in (16)-(19).

## Production and radius

At corrected L60 and `delta=epsilon_60`, exploratory values are

```text
lambda_shift = 1.83246013150,
tau          = 0.16458376485,
W            = 0.71824413407,
K(0.6)       = 8.50202320771,
t_star       = 1.81219,
N            = 4,
raw cap      = 6957.45,
P2 cap       = 2533.68,
contraction  = 0.3073.
```

The continuum cap must be divided by the exact molecular-density lower bound
`M`, as in the shifted-activity theorem.  A monotone bisection in an
additional low-mode field error `eta` defines the conditional continuum
radius where the bound remains below the Onsager threshold.

## Software interfaces

Create `src/chromonic/chapter6_wlc_continuum_occupation.py` with:

- `Chapter6BartaEigenvalueBound`;
- `Chapter6HeatTraceBound`;
- `Chapter6ContinuumOccupationBound`;
- `Chapter6ContinuumOccupationRadius`;
- `evaluate_chapter6_barta_eigenvalue_bound(...)`;
- `evaluate_chapter6_heat_trace_bound(...)`;
- `evaluate_chapter6_continuum_occupation_bound(...)`;
- `evaluate_chapter6_continuum_occupation_radius(...)`.

Create `scripts/check_chapter6_wlc_continuum_occupation.py` with a smoke/full
L60 schedule over Barta grids `5001,10001,20001` and smoothing times
`0.4,0.5,0.6,0.8`.

Create `tests/test_chapter6_wlc_continuum_occupation.py` with independent
trial-function identities, heat-tail inequalities, direct finite-length
convolution checks, geometric-tail identities, monotonic field-error tests,
production gates, and injected claim failures.

## Claim boundary

This package may set:

```text
reference_transfer_enclosed=1
```

when the Barta, heat-trace, and exact annealed-sum gates all close and the
continuum contraction is below one.

It must retain:

```text
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The continuum cap is conditional on the exact low source projection lying
inside the reported radius.
