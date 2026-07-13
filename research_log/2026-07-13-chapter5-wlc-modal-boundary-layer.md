# Chapter 5 WLC modal boundary-layer law

**Date:** 2026-07-13
**Final-review repair:** 2026-07-14
**Scope:** leading axisymmetric, even-Legendre heat-kernel boundary layer of
the high-rigidity exact-length annealed WLC binodal. This is an angular
resolution result, not a convergence proof for the full coexistence problem.

## Result

Let `alpha` be the polar localization parameter. The rigid-binodal asymptote
already established in `chapter5_wlc_rigid_asymptotics` gives

```text
alpha = A_alpha l_p^(4/5).
```

For a target omitted **squared-L2 fraction** `eta`, the leading modal
requirement is

```text
L_req ~ sqrt(2 A_alpha log(1 / eta)) l_p^(2/5).
```

The implementation independently certifies the exact discrete minimal *even*
degree for the leading heat-kernel spectrum using outward interval arithmetic.
It also shows that every member of the nine-point, exact-infinite continuation
schedule has a certified upper fraction below `eta = 1e-6`. The schedule is a
benchmark only: no cutoff-law parameter is fitted to it.

## Boundary-layer derivation

The verified polar harmonic approximation gives

```text
1 - S_2 = 3 / (2 alpha),
sigma_theta = alpha^(-1/2),
f(theta) proportional to alpha exp(-alpha theta^2).
```

The last expression is the small-polar-angle form of the spherical heat
kernel at time `t = 1 / (4 alpha)`. Therefore its axisymmetric even-Legendre
coefficient is

```text
S_l = exp[-l(l + 1) / (4 alpha)],  l = 0, 2, 4, ... .
```

In particular, `S_0 = 1`, and expanding `S_2 = exp[-3/(2 alpha)]` at large
`alpha` recovers `1 - S_2 = 3/(2 alpha) + O(alpha^-2)`. The fixed rigid
asymptote supplies `A_alpha`; the modal calculation introduces no further
fitted constant.

## Squared-L2 metric and continuous law

In the normalized even-Legendre basis, the squared-L2 weight is

```text
w_l = (2l + 1) S_l^2
    = (2l + 1) exp[-l(l + 1) / (2 alpha)].
```

After keeping degrees through an even cutoff `L`, the omitted squared-L2
fraction is

```text
E_L(alpha) = sum_(even l > L) w_l / sum_(even l >= 0) w_l.
```

This quantity is a squared norm fraction, not a relative L2 norm. Thus
`E_L <= eta` implies relative L2 error at most `sqrt(eta)`. The leading
integral tail is

```text
E_L(alpha) ~ exp[-L^2/(2 alpha)],
L_req ~ sqrt(2 alpha log(1/eta)).
```

Substitution of `alpha = A_alpha l_p^(4/5)` yields the `2/5` law above. For a
relative L2 error target `delta`, set `eta = delta^2`; equivalently,

```text
L_req ~ sqrt(4 A_alpha log(1/delta)) l_p^(2/5).
```

For example, the certified `eta = 1e-6` schedule corresponds to a relative
L2 error bound of `1e-3` within this leading axisymmetric heat-kernel metric.

## Exact discrete tail certificate

The code converts the input binary64 `alpha` exactly to `Decimal` and accumulates
positive discrete weights in independent 60-digit lower and upper contexts.
Every algebraic operation is directed outward. `Decimal.exp` is correctly
rounded to nearest and then widened by one Decimal ulp on each side. Decimal's
wide exponent range preserves finite logarithmic diagnostics for extreme
`alpha`; binary64 weight and log fields are display projections only and never
decide a certificate. For adjacent even degrees,

```text
w_(l+2) / w_l = ((2l + 5)/(2l + 1)) exp[-(4l + 6)/(2 alpha)].
```

Treating `l` continuously, the derivative of its logarithm is

```text
2/(2l + 5) - 2/(2l + 1) - 2/alpha < 0.
```

Hence these ratios decrease with degree. Once the interval upper bound for the
current ratio `r_l` is less than one, all later exact ratios are no larger, and
the unaccumulated positive weight has the outward upper bound

```text
w_l r_l / (1 - r_l).
```

For finite omitted sum `[N_lo,N_hi]`, finite total `[D_lo,D_hi]`, and remainder
upper bound `R_hi`, the infinite fraction lies in

```text
[N_lo/(D_hi+R_hi), min(1,(N_hi+R_hi)/D_lo)].
```

Accumulation stops only when `R_hi` is below both the exact binary64 absolute
summation tolerance and that tolerance times `D_lo`. A pass compares only the
certified upper bound; a fail compares only the certified lower bound. If work
is exhausted or the 60-digit interval overlaps the threshold, the computation
is unresolved and cannot pass or appear as physical noncoverage.

Minimality is discrete and certified rather than obtained by rounding the
continuous formula: the reported even `L_req` has a Decimal upper bound at most
the exact Decimal value of the input binary64 `eta`, while `L_req - 2` has a
Decimal lower bound strictly above it.

The final-review regression is

```text
alpha=1e6, L=2000, eta=0.13492966076915275
80-digit direct fraction =
0.13492966076915889603770782717489690199426966673191305038361973592833242776259669
exact Decimal value of the eta float =
0.134929660769152748311938694314449094235897064208984375
```

The direct fraction is larger by
`6.1477257691328604478077583726025229286753836197359e-15`. The former nominal
binary64 recursion returned `L=2000`; the outward certificate rejects that
false-pass and reports the minimal even degree `L=2002`.

## Independent schedule comparison

The prescribed degree pairs now have one authoritative definition,
`CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE`, in
`chapter5_wlc_infinite_rigid.py`. The independently generated exact-infinite
refinement fixture imports that schedule and asserts its own
`modal_cutoff_converged` condition. The analytic checker and focused tests derive
only the final degrees
`(20, 24, 28, 40, 42, 44, 56, 58, 62)` at
`l_p = (10, 20, 30, 50, 70, 100, 150, 200, 300)`.

Fresh full-checker output at `eta = 1e-6` was:

```text
lp required_degree prescribed_degree safety_ratio achieved_certified_upper_squared_l2_fraction achieved_log_certified_upper_squared_l2_fraction status
10 14 20 1.42857142857 1.09387422475e-12 -27.5412953868 covered
20 20 24 1.2 2.8654767984e-10 -21.9731161718 covered
30 24 28 1.16666666667 6.53905948959e-10 -21.1480575837 covered
50 28 40 1.42857142857 9.56270201311e-13 -27.6757358844 covered
70 34 42 1.23529411765 8.57653473545e-11 -23.179406068 covered
100 38 44 1.15789473684 5.44405594504e-09 -19.0287414758 covered
150 46 56 1.21739130435 2.97462919052e-10 -21.9357315406 covered
200 50 58 1.16 8.00460357472e-09 -18.6432490139 covered
300 60 62 1.03333333333 2.18287281861e-07 -15.337453835 covered
check=passed: full squared_l2_fraction schedule covered
```

The high-rigidity endpoint is close to the analytic minimum, with safety
ratio `62/60 = 1.03333333333`; this is an observation from an independent
schedule, not a fitting condition. Coverage is asserted only for the stated
leading-axisymmetric `eta = 1e-6` squared-L2 fraction.

Schedule status is tri-state. `covered` means the certified upper bound is at
most `eta`; `uncovered` means the certified lower bound is above `eta`;
`unresolved` means numerical work or interval separation is insufficient. The
controlled degree-12 fixture exits 1 with `uncovered=10`. The degree-1000,
100-term work-limit fixture exits 1 with `unresolved=10` and no `uncovered`
entry.

## Noncommuting limits

At fixed degree, `alpha` diverges as `l_p^(4/5)`, so the resolved fraction
vanishes in the high-rigidity limit and the leading tail fraction tends to
one. At fixed `l_p`, increasing `L` instead drives the tail fraction to zero.
Accordingly, for this heat-kernel boundary layer,

```text
lim_(l_p -> infinity) lim_(L -> infinity) E_L = 0,
lim_(L -> infinity) lim_(l_p -> infinity) E_L = 1.
```

Fixed modal cutoff and the rigid limit therefore do not commute. The growing
`l_p^(2/5)` cutoff is the leading resolution condition that keeps the
axisymmetric heat-kernel truncation tolerance fixed along the boundary layer.

## Verification

Commands executed from the repository root:

```text
python -m py_compile src/chromonic/chapter5_wlc_modal_boundary_layer.py tests/test_chapter5_wlc_modal_boundary_layer.py scripts/check_chapter5_wlc_modal_boundary_layer.py src/chromonic/chapter5_wlc_infinite_rigid.py tests/test_chapter5_wlc_infinite_fractionation.py
exit 0

PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py
51 passed in 8.21s

PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc_modal_boundary_layer.py tests/test_chapter5_wlc_rigid_asymptotics.py tests/test_chapter5_wlc_infinite_rigid.py tests/test_chapter5_wlc_infinite_fractionation.py
73 passed in 153.21s (0:02:33)

PYTHONPATH=src:. python scripts/check_chapter5_wlc_modal_boundary_layer.py --mode smoke
mode=smoke squared_l2_fraction_tolerance=1e-06
smoke_required_degree=38
full_schedule=SKIPPED/NOT RUN
check=passed: smoke validation only

PYTHONPATH=src:. python scripts/check_chapter5_wlc_modal_boundary_layer.py --mode full
exit 0; full nine-row covered table reproduced above

PYTHONPATH=src:. python -c 'from scripts.check_chapter5_wlc_modal_boundary_layer import main; raise SystemExit(main(["--mode", "full"], schedule=((10.0, 12),)))'
exit 1; row status=uncovered; check=failed: uncovered=10

PYTHONPATH=src:. python -c 'from scripts.check_chapter5_wlc_modal_boundary_layer import main; raise SystemExit(main(["--mode", "full"], schedule=((10.0, 1000),), maximum_terms=100))'
exit 1; row status=unresolved; check=failed: unresolved=10

git diff --check -- docs/superpowers/specs/2026-07-13-chapter5-wlc-modal-boundary-layer-design.md docs/superpowers/plans/2026-07-13-chapter5-wlc-modal-boundary-layer.md research_log/2026-07-13-chapter5-wlc-modal-boundary-layer.md
exit 0

git diff --cached --name-only
docs/superpowers/plans/2026-07-13-chapter5-wlc-modal-boundary-layer.md
docs/superpowers/specs/2026-07-13-chapter5-wlc-modal-boundary-layer-design.md
research_log/2026-07-13-chapter5-wlc-modal-boundary-layer.md

git diff --cached --check
exit 0
```

## Final scientific review repair

The final review identified one Critical numerical defect: nominal recursive
binary64 log sums did not enclose roundoff and could false-pass an upper
certificate. It also required tri-state schedule semantics, exact-spectrum and
high-precision oracle tests, one authoritative benchmark schedule, corrected
checker wording, and explicit squared-L2 `eta=1e-6` (`delta=1e-3`) language.
This repair implements and verifies each item; the exact command evidence is
recorded below and in `.superpowers/sdd/final-fix-report.md`.

## Claim boundary and next step

The result derives the leading axisymmetric even-Legendre heat-kernel
boundary-layer truncation law, rigorously encloses its discrete spectral
fractions for the stated binary64 inputs, and certifies the stated nine-point
schedule coverage within that leading model. It does **not** prove a bound
between the true WLC ODF and the heat-kernel approximation, a nonlinear binodal
convergence theorem, convergence of physical observables, or full-`S2`
convergence including non-axisymmetric modes.

The next defensible theoretical step is a uniform comparison between the true
high-rigidity WLC ODF and this heat-kernel boundary layer, with a controlled
remainder. Only after propagating that angular error through a stable
nonlinear coexistence map can this modal certificate be promoted to a binodal
or observable convergence statement; full-`S2` control additionally requires
the non-axisymmetric sectors.
