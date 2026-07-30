# Chapter 6 compact-response terminal theorem

## Question

The degree-4/8/12 complete full-sphere Hessians and the degree-16/20 terminal
continuation show two apparently conflicting trends:

```text
raw terminal curvature H_L -> 0,
response-normalized curvature K_L -> M_N > 0.
```

The question is whether the first trend signals a physical high-harmonic
instability or is forced by the compact orientational response of a
finite-persistence wormlike chain.

## Setting and hypotheses

Let

```text
X = L^2_apolar(S^2)
```

and fix one stationary ordered axisymmetric phase at molecular density `M`.
The result below assumes:

1. fixed finite persistence length `0 < l_p < infinity`;
2. a bounded stationary orientational field on the sphere;
3. a normalizable annealed aggregate tail with finite second response moment;
4. fixed molecular density while the scalar aggregate activity is eliminated;
5. the second-virial full-sphere Onsager residual used in
   `chapter6_spherical_wlc.py`.

The rigid limit violates the uniform ellipticity used below. Consequently the
limits `l_p -> infinity` and `L -> infinity` are not interchanged.

## Lemma 1: finite-length WLC response is compact

For fixed field `h`, write the contour generator as

```text
A_h = (2 l_p)^(-1) Delta_(S^2) + V_h,
```

where `V_h` is bounded multiplication in the repository sign convention.
Because `S^2` is compact, `A_h` has compact resolvent and its heat semigroup
`exp(t A_h)` is compact for every `t>0`.

The derivative of a length-`l` propagator in a field direction `v` is the
Duhamel integral

```text
D exp(l A_h)[v]
  = integral_0^l exp((l-s) A_h) V_v exp(s A_h) ds.       (1)
```

After integrating the two contour locations that enter the segment-density
response, equation (1) has an integral kernel built from positive-time heat
kernels. Its only diagonal short-time singularity is the square-integrable
logarithmic Green
kernel singularity on the two-sphere. The resulting self-adjoint covariance
operator `S_l=-D_h m_l` is compact on `X`. Equivalently, it is a norm limit of
the same contour integral with endpoint strips removed; every truncated
integral is compact by the semigroup property, while the endpoint-strip norm
tends to zero by the elliptic heat-kernel estimate.

The length dependence has the uniform estimate needed for annealing. Let
`p_(l,s)(u)` be the normalized one-segment marginal at contour location `s`.
For integer `l>=1`, bounded `V_h`, heat-kernel positivity, and ground-state
bounds on the compact sphere give

```text
sup_(l>=1, 0<=s<=l, u in S^2) p_(l,s)(u) <= C_h.       (1a)
```

For `||v||_2=1`, the response quadratic form is the covariance of the chain
occupation observable. Cauchy-Schwarz and equation (1a) imply

```text
<v,S_l v>
 <= E_h[(integral_0^l v(U_s) ds)^2]
 <= l integral_0^l E_h[|v(U_s)|^2] ds
 <= C_h l^2.                                           (1b)
```

Since `S_l` is positive self-adjoint,

```text
||S_l||_(X->X) <= C_h l^2.                             (1c)
```

The compactness here is stronger than merely observing small coefficients in
a finite harmonic basis.

## Lemma 2: annealing and activity elimination preserve compactness

Before activity elimination the aggregate response is a weighted series

```text
S_fixed-lambda = sum_(l>=1) w_l S_l.                    (2)
```

For the exact all-integer-length population, a negative tail exponent gives a
geometric large-`l` bound and therefore

```text
sum_(l>=1) |w_l| l^2 < infinity.                       (2a)
```

Combining equations (1c) and (2a),

```text
sum_(l>=1) |w_l| ||S_l||
 <= C_h sum_(l>=1) |w_l| l^2 < infinity.               (2b)
```

Therefore equation (2) converges in operator norm and is compact.

Holding molecular density fixed makes the eliminated activity respond as one
scalar functional of the field. The unconstrained thermodynamic Hessian in
`(h,lambda)` has a self-adjoint block form

```text
[ A    u ]
[ u*   c ],                                            (2c)
```

where `c` is nonzero because molecular density is strictly monotone in
activity. Eliminating `lambda` at fixed density gives the Schur complement

```text
S = A - u c^(-1) u*.                                   (2d)
```

Maxwell symmetry supplies the adjoint pair `u,u*`, so equation (2d) is
self-adjoint. Its correction is rank one; hence the activity-eliminated
susceptibility

```text
S = -D_h m |_M
```

remains compact and self-adjoint.

## Corollary: terminal susceptibility vanishes

The normalized real terminal harmonics `Y_LL` form an orthonormal sequence
and hence converge weakly to zero in `X`. A compact operator maps a weakly
null bounded sequence to a strongly null sequence. Thus

```text
s_L = <Y_LL, S Y_LL> -> 0.                              (3)
```

In the repository field convention,

```text
a_L = D h m_LL = -s_L,
```

so `a_L -> 0`. This proves raw response closure along the terminal sequence;
it does not determine the sign of every finite- or infinite-dimensional
curvature direction.

## Lemma 3: exact Onsager terminal spectrum

The half-range eigenvalue used by both the Chapter 5 and Chapter 6 solvers is

```text
kappa_l = (1/2) integral_(-1)^1 sqrt(1-x^2) P_l(x) dx.  (4)
```

Odd degrees vanish. For `l=2n>=2`, Rodrigues' formula followed by repeated
integration by parts and the beta integral gives

```text
kappa_(2n)
 = -pi (2n)! (2n-2)!
   / [2^(4n+1) (n!)^2 (n-1)! (n+1)!].                  (5)
```

Writing `q_n=-kappa_(2n)/pi` immediately gives

```text
q_1 = 1/32,
q_n/q_(n-1) = (2n-3)(2n-1) / [4n(n+1)].                (6)
```

For the asymptotic, equation (5) can be rearranged as

```text
q_n = C(2n,n) C(2n-2,n-1)
      / [2^(4n+1) n(n+1)].                             (7)
```

Using the central-binomial asymptotic in equation (7),

```text
kappa_(2n) = -1/(8 n^3) [1 + O(n^-1)]
            = -(2n)^(-3) [1 + O(n^-1)].                (8)
```

Therefore

```text
-l^3 kappa_l -> 1                                      (9)
```

through the even degrees. The equality of the first two scaled values,
`-2^3 kappa_2=-4^3 kappa_4=pi/4`, is exact; strict increase starts only after
that initial plateau.

## Lemma 4: exact terminal factorization

For terminal degree `L>2`, the Maier-Saupe contribution is absent. The
repository residual is exactly

```text
R_LL = h_LL - 2 d M kappa_L m_LL,                      (10)
```

where `d` is `angular_excluded_scale`. Differentiating the fixed-density,
activity-eliminated residual in its one-dimensional signed terminal block
gives

```text
b_L = D h R_LL = 1 - 2 d M kappa_L a_L.                (11)
```

The reduced Hessian convention in the code is

```text
H_L = -M a_L b_L.                                      (12)
```

Since the susceptibility metric in this block is `s_L=-a_L`, its generalized
curvature is

```text
K_L = H_L/s_L = M b_L.                                 (13)
```

Equations (11)--(13) are identities, not asymptotic fits.

## Theorem: compact-response terminal limit

Under hypotheses 1--5, along the even signed terminal sequence,

```text
a_L -> 0,
b_L -> 1,
H_L -> 0,
K_L/M -> 1.                                            (14)
```

**Proof.** Equation (3) gives `a_L=-s_L -> 0`. Equation (8) gives
`kappa_L -> 0`; hence the correction in equation (11) tends to zero and
`b_L -> 1`. Equations (12) and (13) then give the remaining two limits. QED.

The theorem has an immediate negative consequence: a strictly positive
uniform raw field-coordinate Hessian gap is impossible at fixed finite
persistence length. This is a coordinate-response fact, not evidence of a
physical terminal instability.

## Executable certificate

`src/chromonic/chapter6_terminal_theorem.py` evaluates equation (5) with
log-gamma arithmetic and checks equations (11)--(13) against freshly computed
terminal responses. The exact spectrum agrees with the repository's legacy
polynomial-moment evaluator through degree 20 with maximum absolute mismatch

```text
6.913e-12.
```

The mismatch is dominated by cancellation in the legacy degree-20 polynomial
conversion, whose largest monomial coefficient is approximately `1.51e6`.
The factorial recurrence (6) is the stable high-degree representation.

The production degree-4 smoke source gives

```text
M_N                  = 2.26104368911
kappa_4              = -0.0122718463031
a_4                  = -0.0869182926072
b_4                  = 0.996623567408
H_4                  = 0.195862499984
K_4/M_N              = 0.996623567408
factorization error  = 1.11e-16
```

The degree-400 exact spectrum gives

```text
-2^3 kappa_2         = 0.785398163397
-400^3 kappa_400     = 0.996272554246
final-quarter max |1 + L^3 kappa_L| = 0.004927377967
```

The existing fresh degree-4/8/12/16/20 continuation remains the finite-modal
test of the theorem's mechanism. It is not used as the proof of compactness.

The dedicated full checker gives:

| L | M_N | kappa_L | a_L | b_L=K_L/M_N | H_L | factorization error |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.261043689 | -0.0122718463 | -0.0869182926 | 0.9966235674 | 0.1958625000 | 1.11e-16 |
| 8 | 2.727351577 | -0.0016777915 | -0.0099321620 | 0.9999363716 | 0.0270867740 | 0.00 |
| 12 | 2.745984325 | -0.0005190667 | -0.0047929982 | 0.9999904356 | 0.0131613721 | 3.33e-16 |
| 16 | 2.746041505 | -0.0002243641 | -0.0028027893 | 0.9999975824 | 0.0076965572 | 2.22e-15 |
| 20 | 2.746041583 | -0.0001166651 | -0.0018205860 | 0.9999991834 | 0.0049994007 | 4.86e-14 |

Every source closes its phase, pressure, normalizable-tail, terminal-sign,
and exact-factorization gates. The last normalized ratio is within `1e-3` of
one and is closer to one than the degree-4 value.

## What is now established

Analytically, under the explicit fixed-finite-persistence hypotheses:

1. the activity-eliminated WLC susceptibility is compact;
2. the Onsager terminal eigenvalue is exact and decays as `-L^-3`;
3. raw terminal curvature must close;
4. response-normalized terminal curvature tends to molecular density.

Computationally:

1. the exact identities reproduce the authoritative WLC residual convention;
2. the finite-modal full generalized spectra are positive through degree 12;
3. the signed terminal curvatures remain positive through degree 20.

## What remains open

- Positivity or coercivity of the complete infinite-dimensional
  response-normalized Hessian is not proved.
- Degrees 16 and 20 do not have complete dense generalized spectra.
- The rigid limit is singular and needs a separate joint-limit analysis.
- The second-virial arbitrary-orientation closure is not an exact
  finite-density lattice count with all higher exclusion correlations.
- Biaxial, spatially modulated, solvent/salt-coupled, and material-specific
  phases are outside this theorem.

## Reproduction

```bash
python -m pytest -q \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter6_spherical_wlc_generalized_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
PYTHONPATH=src python scripts/check_chapter6_terminal_theorem.py --mode smoke
PYTHONPATH=src python scripts/check_chapter6_terminal_theorem.py --mode full
```

The full checker must retain the explicit boundary

```text
complete_continuum_coercivity=OPEN/NOT PROVED
```

even when every finite-modal terminal gate passes.
