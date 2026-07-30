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

The finite sum must be evaluated from positive terms with a genuine outward
interval, not a nominal binary64 or `math.fsum` result. The input binary64
`alpha` and tolerance are converted exactly to `Decimal`. At 60 decimal digits,
directed contexts enclose every division, multiplication, and addition;
correctly rounded `Decimal.exp` values are widened by one Decimal ulp on each
side. Decimal's wide exponent range retains the prior log-space behavior for
extreme `alpha`, while float and log fields remain display projections only.

For accumulated omitted numerator `[N_lo,N_hi]`, accumulated denominator
`[D_lo,D_hi]`, and geometric remainder upper bound `R_hi`, the exact infinite
fraction is enclosed by

```text
E_lo = N_lo / (D_hi + R_hi),
E_hi = min(1, (N_hi + R_hi) / D_lo).
```

Summation extends until `R_hi` is below both the exact binary64 summation
tolerance and that tolerance times `D_lo`. A cutoff passes only when
`E_hi <= eta`; it fails only when `E_lo > eta`. If finite work or interval
precision cannot separate the interval from `eta`, the result is unresolved
rather than a pass. Minimality is certified by checking that `L_req` passes and
`L_req-2` fails under those respective upper/lower comparisons.

The implementation consumes the existing rigid-binodal localization amplitude;
it must not fit a new prefactor to the numerical cutoff schedule.

## Existing schedule test

Use the independently generated exact-infinite continuation schedule defined by
`CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE` in the logical
`chapter5_wlc_infinite_rigid` source. The provenance fixture, checker, and
focused modal tests import or derive their final degrees from that one constant:

```text
l_p:       10  20  30  50  70 100 150 200 300
degree:    20  24  28  40  42  44  56  58  62
```

At squared-L2 fraction tolerance `eta=1e-6`, every prescribed degree must be
at least the analytic minimal degree.  This schedule claim is only for that
squared-L2 fraction tolerance.  The ratio `degree/L_req` should approach one
at the high-rigidity endpoint without being used as a fitted gate.

Each schedule point has one of three statuses: `covered` when its certified
upper fraction passes, `uncovered` when its certified lower fraction fails, or
`unresolved` when summation work or interval separation is insufficient.
Comparison aggregates and checker exit diagnostics keep `unresolved` points out
of the physical `uncovered` set.

## Verification gates

1. `S_0=1`, several exact even-`l` coefficients match the spectrum, their
   squared coefficients reproduce `(2l+1)S_l^2`, and the `l=2` expansion gives
   `1-S_2=3/(2alpha)`.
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
8. Independent 80-digit direct-spectrum oracles lie inside the certified
   intervals at ordinary schedule points and reject the binary64 false-pass at
   `alpha=1e6`, `L=2000`, `eta=0.13492966076915275`.
9. Controlled physical noncoverage and numerical work exhaustion produce
   distinct checker rows, aggregates, diagnostics, and nonzero exits.

## Claim boundary

Passing these gates derives the leading axisymmetric heat-kernel angular cutoff
law and rigorously encloses the discrete spectral fraction within that model at
the stated binary64 inputs. It does not bound the difference between the true
WLC ODF and the leading heat kernel, provide a nonlinear binodal error bound,
prove the heat-kernel approximation remainder at all persistence lengths, or
establish full-S2 non-axisymmetric modal convergence. The prescribed numerical
schedule remains an independent observable-convergence calculation, not input
fitted by this theory.
