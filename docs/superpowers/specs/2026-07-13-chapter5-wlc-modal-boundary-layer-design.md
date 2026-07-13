# Chapter 5 WLC uniform modal boundary-layer design

## Goal

Resolve the leading axisymmetric heat-kernel angular-resolution question for
the high-rigidity exact-length annealed WLC binodal: determine how the
even-Legendre cutoff grows with persistence length and provide a quantitative
squared-L2 truncation certificate.

## Analytic structure

The verified polar harmonic approximation gives

```text
alpha = sqrt(c l_p),
1 - S_2 = 3/(2 alpha),
sigma_theta = alpha^(-1/2).
```

At leading order the segment ODF near either nematic pole is

```text
f(theta) proportional to alpha exp(-alpha theta^2).
```

This is the small-angle form of a spherical heat kernel at time

```text
t = 1/(4 alpha).
```

Its axisymmetric harmonic moments are therefore

```text
S_l = exp[-l(l+1)/(4 alpha)]                 (even l).
```

The squared-L2 weight of coefficient `l` in the normalized even-Legendre basis
is `(2l+1) S_l^2`.  Define the omitted squared-L2 fraction after degree `L` by

```text
E_L(alpha) = sum_(even l>L) (2l+1) exp[-l(l+1)/(2 alpha)]
             -------------------------------------------------- .
             sum_(even l>=0) (2l+1) exp[-l(l+1)/(2 alpha)]
```

The leading integral approximation to this squared-L2 fraction is

```text
E_L(alpha) ~ exp[-L^2/(2 alpha)].
```

Thus a prescribed omitted squared-L2 fraction tolerance `eta` requires

```text
L_req ~ sqrt[2 alpha log(1/eta)].
```

Along the already derived coexistence boundary layer,

```text
alpha ~ A_alpha l_p^(4/5),
```

so

```text
L_req ~ sqrt[2 A_alpha log(1/eta)] l_p^(2/5).   (1)
```

Equation (1) is the missing analytic reason fixed modal cutoff and rigid limit
do not commute.

The metric is deliberately squared-L2: `E_L <= 1e-6` implies a relative L2
error no larger than `sqrt(E_L) <= 1e-3`.  Conversely, to target a relative L2
error `delta`, set `eta=delta^2`; equation (1) becomes

```text
L_req ~ sqrt[4 A_alpha log(1/delta)] l_p^(2/5).
```

For the positive weights
`w_l=(2l+1) exp[-l(l+1)/(2 alpha)]`, the adjacent-even ratio is

```text
w_(l+2)/w_l = ((2l+5)/(2l+1)) exp[-(4l+6)/(2 alpha)].
```

The derivative of its logarithm, treating `l` continuously, is
`2/(2l+5)-2/(2l+1)-2/alpha < 0`.  The ratios therefore decrease with `l`.
Once the current ratio is below one, every later ratio is no larger, so the
unaccumulated weight is bounded by the geometric remainder `w_l r_l/(1-r_l)`.

## Numerical certificate

Create `src/chromonic/chapter5_wlc_modal_boundary_layer.py` with immutable
states for:

- the heat-kernel boundary layer at one persistence length;
- the exact finite-sum omitted squared-L2 fraction at one cutoff;
- the minimal even degree satisfying a squared-L2 fraction tolerance;
- comparison of a prescribed continuation schedule with the analytic minimum.

The finite sum must be evaluated from positive terms.  Summation extends until
the geometric remainder is negligible relative to both the accumulated
squared-L2 weight and the requested summation tolerance.  Minimality is
certified by checking that `L_req` passes and `L_req-2` fails.

The implementation consumes the existing rigid-binodal localization amplitude;
it must not fit a new prefactor to the numerical cutoff schedule.

## Existing schedule test

Use the independently generated exact-infinite continuation schedule from
`tests/test_chapter5_wlc_infinite_fractionation.py::infinite_rigid_refinement`:

```text
l_p:       10  20  30  50  70 100 150 200 300
degree:    20  24  28  40  42  44  56  58  62
```

At squared-L2 fraction tolerance `eta=1e-6`, every prescribed degree must be
at least the analytic minimal degree.  This schedule claim is only for that
squared-L2 fraction tolerance.  The ratio `degree/L_req` should approach one
at the high-rigidity endpoint without being used as a fitted gate.

## Verification gates

1. `S_0=1` and the `l=2` expansion reproduces `1-S_2=3/(2alpha)`.
2. Exact omitted squared-L2 fractions are positive and strictly decrease with
   even cutoff.
3. The required degree is even, passes the squared-L2 fraction tolerance, and
   the previous even degree fails it.
4. Continuous asymptotic degree divided by `l_p^(2/5)` is constant.
5. Required degrees strictly increase over a sufficiently separated
   persistence schedule.
6. All existing exact-infinite prescribed cutoffs cover the `1e-6` squared-L2
   fraction heat-kernel requirement.
7. Invalid persistence, tolerance, cutoff, and asymptotic controls fail loudly.

## Claim boundary

Passing these gates derives and verifies the leading axisymmetric heat-kernel
angular cutoff law for the high-rigidity WLC boundary layer.  It does not
provide a rigorous nonlinear binodal error bound, prove the heat-kernel
remainder at all persistence lengths, or establish full-S2 non-axisymmetric
modal convergence.  The prescribed numerical schedule remains an independent
observable-convergence calculation, not input fitted by this theory.
