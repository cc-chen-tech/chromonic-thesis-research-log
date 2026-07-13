# Chapter 5 WLC uniform modal boundary-layer design

## Goal

Close the remaining high-rigidity angular-resolution question for the
exact-length annealed WLC binodal: determine how the even-Legendre cutoff must
grow with persistence length and provide a quantitative truncation certificate.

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

The squared coefficient norm in the normalized even-Legendre basis is
`(2l+1) S_l^2`.  Define the relative omitted ODF norm after degree `L` by

```text
E_L(alpha) = sum_(even l>L) (2l+1) exp[-l(l+1)/(2 alpha)]
             -------------------------------------------------- .
             sum_(even l>=0) (2l+1) exp[-l(l+1)/(2 alpha)]
```

The leading integral tail is

```text
E_L(alpha) ~ exp[-L^2/(2 alpha)].
```

Thus a prescribed relative ODF tolerance `epsilon` requires

```text
L_req ~ sqrt[2 alpha log(1/epsilon)].
```

Along the already derived coexistence boundary layer,

```text
alpha ~ A_alpha l_p^(4/5),
```

so

```text
L_req ~ sqrt[2 A_alpha log(1/epsilon)] l_p^(2/5).   (1)
```

Equation (1) is the missing analytic reason fixed modal cutoff and rigid limit
do not commute.

## Numerical certificate

Create `src/chromonic/chapter5_wlc_modal_boundary_layer.py` with immutable
states for:

- the heat-kernel boundary layer at one persistence length;
- the exact finite-sum relative modal tail at one cutoff;
- the minimal even degree satisfying a requested tolerance;
- comparison of a prescribed continuation schedule with the analytic minimum.

The finite sum must be evaluated from positive terms.  Summation extends until
the next term is negligible relative to both the accumulated norm and the
requested tolerance.  Minimality is certified by checking that `L_req` passes
and `L_req-2` fails.

The implementation consumes the existing rigid-binodal localization amplitude;
it must not fit a new prefactor to the numerical cutoff schedule.

## Existing schedule test

Use the independently generated exact-infinite continuation schedule

```text
l_p:       10  20  30  50  70 100 150 200 300
degree:    20  24  28  40  42  44  56  58  62
```

At `epsilon=1e-6`, every prescribed degree must be at least the analytic
minimal degree.  The ratio `degree/L_req` should approach one at the high-
rigidity endpoint without being used as a fitted gate.

## Verification gates

1. `S_0=1` and the `l=2` expansion reproduces `1-S_2=3/(2alpha)`.
2. Exact relative tails are positive and strictly decrease with even cutoff.
3. The required degree is even, passes the tolerance, and the previous even
   degree fails it.
4. Continuous asymptotic degree divided by `l_p^(2/5)` is constant.
5. Required degrees strictly increase over a sufficiently separated
   persistence schedule.
6. All existing exact-infinite prescribed cutoffs cover the `1e-6` heat-kernel
   requirement.
7. Invalid persistence, tolerance, cutoff, and asymptotic controls fail loudly.

## Claim boundary

Passing these gates derives and verifies the leading uniform angular cutoff
law for the high-rigidity axisymmetric WLC boundary layer.  It does not provide
a rigorous nonlinear binodal error bound, prove the heat-kernel remainder at
all persistence lengths, or establish full-S2 non-axisymmetric modal
convergence.  The prescribed numerical schedule remains an independent
observable-convergence calculation, not input fitted by this theory.
