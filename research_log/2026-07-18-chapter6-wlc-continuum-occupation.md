# Chapter 6 continuum WLC occupation theorem

## Question

The shifted-activity comparison reduced the exact second-moment marginal to a
reference-field occupation problem.  The remaining defect was that the
reference cap was evaluated in finite transfer bases.  Agreement between
cutoffs 60 and 120 was strong numerical evidence, but not an upper bound on
the omitted continuum modes.

This note replaces that evidence by a direct continuous-angular-space bound.
No transfer cutoff and no chain-length cutoff appear in the final cap.

## Reference generator

For the corrected L60 projected field,

```text
h_L(mu)
 = sum_(2<=l<=L, even) h_l sqrt(2l+1) P_l(mu),       (1)

A_L = Delta_S2/(2 l_p) - h_L,
B_L = A_L - lambda_shift,
lambda_shift = lambda_eff - delta.                  (2)
```

At the base conditional point,

```text
delta = epsilon_60 = 0.0625180907657.
```

## Barta continuum spectral bound

Choose

```text
phi_a(mu) = exp(a mu^2),   a=4.5.                  (3)
```

The axisymmetric spherical Laplacian gives

```text
(A_L phi_a)/phi_a
 = [2a + (4a^2-6a)mu^2 - 4a^2 mu^4]/(2 l_p)
   - h_L(mu)
 = g_a(mu).                                         (4)
```

Since `phi_a` is strictly positive and regular at both endpoints, Barta's
inequality implies

```text
sup spectrum(A_L) <= sup_(0<=mu<=1) g_a(mu).        (5)
```

For a uniform grid with spacing `Delta mu`,

```text
sup g_a
 <= max_grid g_a + (Delta mu/2) ||g_a'||_infinity, (6)

||h_L'||_infinity
 <= sum_l |h_l| sqrt(2l+1) l(l+1)/2.               (7)
```

Every grid value is evaluated by the Legendre three-term recurrence with 50
decimal digits.  A decimal arithmetic allowance is added before the final
upper bound is converted to binary64 with `nextafter(+infinity)`.

| grid points | Barta eigenvalue upper bound |
|---:|---:|
| 5001 | `1.67026338547` |
| 10001 | `1.66867203952` |
| 20001 | `1.66787636654` |

At 20001 points,

```text
sample maximum       = 1.66708069357,
Lipschitz allowance  = 0.000795672975,
gamma_upper          = 1.66787636654.
```

The shifted multiplier and certified spectral decay are

```text
lambda_shift = 1.83246013150,
tau = lambda_shift-gamma_upper
    = 0.164583764953 > 0.                            (8)
```

## Heat-semigroup smoothing

Define the coefficient bound

```text
H_L = sum_l |h_l| sqrt(2l+1),
W = H_L-lambda_shift = 0.718244133634.              (9)
```

The global potential estimate grows like `exp(Wt)` and cannot by itself sum
all chain lengths.  Combine it with the spectral decay (8).  At smoothing time
`a_s`,

```text
||exp(tB_L)1||_infinity
 <= exp(Wt),                                        (10)

||exp(tB_L)1||_infinity
 <= exp(Wa_s) sqrt(K(a_s)) exp[-tau(t-a_s)],
 t>=a_s,                                            (11)

K(a_s)
 = sum_(l>=0, even) (2l+1)
     exp[-a_s l(l+1)/l_p].                          (12)
```

The heat trace is summed through even degree `T=80`.  With
`c=a_s/l_p`, the omitted even tail is bounded by

```text
R_T
 <= [2(T+1)+1+1/c] exp[-c(T+1)(T+2)].               (13)
```

The production value is

```text
a_s = 0.6,
K(a_s) <= 8.50202320771.
```

The refinement schedule is:

| smoothing time | heat-trace bound | continuum contraction |
|---:|---:|---:|
| 0.4 | `12.6680102618` | `0.320395574976` |
| 0.5 | `10.1683494085` | `0.307943639953` |
| 0.6 | `8.50202320771` | `0.307263670693` |
| 0.8 | `6.41937480557` | `0.328272096434` |

Every declared smoothing time is contractive.  The nonmonotone contraction is
expected: longer smoothing improves the heat trace but increases the
short-time potential prefactor.

## All-length occupation sum

Set

```text
S = exp(Wa_s) sqrt(K),
C = S exp(tau a_s),
t_star = log(C)/(W+tau),                            (14)

b(t) = min(exp(Wt), C exp(-tau t)).                 (15)
```

For production,

```text
S      = 4.48661517993,
C      = 4.95228367639,
t_star = 1.81218652188,
N      = ceil(2 t_star) = 4.
```

The raw second-moment occupation satisfies

```text
||Q_2||_infinity
 <= z sum_(n>=1) n I_n,

I_n = integral_0^n b(s)b(n-s) ds,
z = exp(-beta J).                                   (16)
```

The three finite convolutions are

```text
I_1 = 2.05082906559,
I_2 = 8.28777316456,
I_3 = 18.0789759000.
```

For every `n>=4`,

```text
I_n = exp(-tau n) [A+C^2 n],                       (17)

A = 2C(C-1)/(W+tau)-2C^2 t_star
  = -44.5469476949.                                 (18)
```

The infinite remainder is evaluated exactly from

```text
sum_(n>=N) n exp(-tau n)
  = 32.7154571911,

sum_(n>=N) n^2 exp(-tau n)
  = 439.389370909.                                  (19)
```

Thus

```text
finite n=1..3 contribution = 53.9784625515,
infinite n>=4 contribution = 6903.46310932,
raw continuum cap          = 6957.44157187.
```

No omitted chain-length tail remains.

## Continuum contraction

The shifted-activity theorem divides the raw cap by the exact molecular
density lower bound:

```text
M = 2.74598432547,

P2_exact <= 6957.44157187/M
         <= 2533.67854556.                          (20)
```

The L60 Onsager high-sector threshold is

```text
C_60^star = 8245.94245015.
```

Therefore

```text
c_60^continuum
 <= 2533.67854556/8245.94245015
 <= 0.307263670693 < 1.                             (21)
```

For comparison, the finite transfer N120 cap was `289.760571883`.  The
continuum theorem is deliberately much more conservative, but it remains
below threshold by a factor of about 3.25.

## Conditional low-source radius

Increasing the unknown low-field error `eta` lowers `lambda_shift`, reduces
`tau`, and increases the occupation bound monotonically.  Bisection gives

```text
eta_continuum in
[0.0516115379333, 0.0516115951538],

lower contraction = 0.999999306200,
upper contraction = 1.00000088183.
```

This is the error budget available to the low-source Newton proof.  It is not
itself evidence that the exact low projection lies in the ball.

## Claim ledger

Closed:

```text
barta_continuum_spectrum=1
heat_semigroup_smoothing=1
all_length_annealed_sum=1
reference_transfer_enclosed=1
```

Still open:

```text
low_projection_certified=0
source_specific_p2_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

The result is a continuum theorem for the shifted reference field.  Promoting
the source-specific cap requires a Newton-Kantorovich enclosure proving that
the exact nonlinear source has low-field error below `0.0516115`.

## Next proof target

The corrected finite source has a small residual and its old finite inverse
diagnostic suggests a tail correction scale near `0.00255`, well inside the
new continuum radius.  That comparison is encouraging but not yet a theorem.

The next package must construct:

1. a finite low-block approximate inverse for field modes and the multiplier;
2. an analytic high-block inverse from rotational diffusion and the
   contractive occupation derivative;
3. explicit Newton bounds `Y`, `Z_1`, and `Z_2(r)`;
4. a radius polynomial closing below `0.0516115`.

Only then may `low_projection_certified`,
`source_specific_p2_certified`, and `continuum_source_enclosed` change to
one.

## Reproduction

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_continuum_occupation.py --mode full

PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_continuum_occupation.py \
  tests/test_chapter6_wlc_spectrum_rebaseline.py \
  tests/test_chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter5_wlc_infinite.py
```

## Method references

- X. Liu, *Guaranteed Lower Eigenvalue Bounds for Spectral Galerkin Methods
  with Application to Schrodinger Operators*, `arXiv:2607.04247`.
- M. Cadiot, J.-P. Lessard, and J.-C. Nave, *Rigorous Computation of Solutions
  of Semilinear PDEs on Unbounded Domains via Spectral Methods*,
  `arXiv:2302.12877`.
