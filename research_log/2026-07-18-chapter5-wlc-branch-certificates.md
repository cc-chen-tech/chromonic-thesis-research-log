# Chapter 5 WLC Local-Branch and Bounded-Domain Certificates

Date: 2026-07-18

## Question and claim boundary

The finite-amplitude common-tangent reduction identifies the nonlinear
coexistence equations, but does not by itself prove that a coexistence root is
unique or that the tracked branch is the only ordered branch.  This record
separates three increasingly strong questions:

1. Is each retained numerical coexistence point a simple root?
2. Do certified local neighborhoods cover every `l_p` in `[10,300]`?
3. Are all roots in the declared solver-coordinate box enumerated, after
   applying the stated post-solve order/tail filter, so that a bounded
   convex-hull comparison is complete?

The answer obtained here is: yes as numerical pointwise evidence for question
1; not certified for questions 2 and 3.  The negative conclusions are
fail-closed results, not missing success markers.

## Full square coexistence residual

At even angular cutoff `L`, define

```text
x=(rho_I,rho_N,w_2,w_4,...,w_L,lambda_eff,N).
```

The residual `G(x,l_p)` contains, in order,

```text
R_2,R_4,...,R_L, R_mass,
lambda_phys,I-lambda_phys,N, Pi_I-Pi_N.
```

This is square: every retained nematic field mode is restored, rather than
hidden inside the constrained-amplitude reduction.  Aggregate length is still
summed to infinity with the spectral geometric resolvent.  A trial point is in
the theorem domain only when both phase tails have negative exponents.

At an exact normalizable root `(x_*,l_p*)`, if

```text
J_x = partial_x G(x_*,l_p*)
```

is invertible, the implicit-function theorem supplies a unique smooth local
branch.  Differentiating the residual gives the branch tangent

```text
d x/d log(l_p) = -J_x^(-1) partial_(log l_p) G.       (1)
```

Equation (1) is an exact conditional finite-modal statement.  The present
code evaluates `J_x` with centered differences at two step sizes, compares the
two matrices, computes its singular values, and solves (1).  This is strong
numerical nondegeneracy evidence, but it is not an interval enclosure of the
exact Jacobian.

## Pointwise results

The production checker rebuilt the adaptive high-rigidity continuation under
`PYTHONWARNINGS=error`.  Its final-cutoff results are:

| `l_p` | degree | max residual | `sigma_min(J_x)` | condition | Jacobian step error | angular error | isotropic gap | nematic gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 1.16e-6 | 3.502e-2 | 338 | 2.60e-9 | 1.30e-4 | 0.698 | 0.370 |
| 20 | 24 | 4.02e-6 | 4.060e-2 | 482 | 5.75e-9 | 1.18e-4 | 0.755 | 0.293 |
| 30 | 28 | 8.14e-6 | 4.266e-2 | 654 | 9.71e-9 | 6.05e-5 | 0.782 | 0.247 |
| 50 | 40 | 1.33e-5 | 4.132e-2 | 1081 | 1.94e-8 | 5.57e-5 | 0.811 | 0.194 |
| 70 | 42 | 9.35e-6 | 3.785e-2 | 1620 | 3.09e-8 | 5.46e-5 | 0.829 | 0.165 |
| 100 | 44 | 5.82e-6 | 3.279e-2 | 2619 | 5.13e-8 | 5.35e-5 | 0.846 | 0.138 |
| 150 | 56 | 1.10e-5 | 2.661e-2 | 4726 | 9.07e-8 | 5.49e-5 | 0.865 | 0.113 |
| 200 | 58 | 6.24e-6 | 2.248e-2 | 7322 | 1.36e-7 | 5.38e-5 | 0.877 | 0.0979 |
| 300 | 62 | 1.14e-5 | 1.740e-2 | 13802 | 2.38e-7 | 2.49e-5 | 0.894 | 0.0800 |

All nine numerical matrices are nonsingular by the declared thresholds, and
no sampled point is a detected fold or repeated root.  The increasing
condition number is physically and numerically important: it says that the
branch becomes more sensitive as the rigid limit is approached, even though
the retained endpoints remain pointwise regular.

## Why geometric overlap is not a local-uniqueness certificate

The sampled `log(l_p)` centers can be surrounded by chosen overlapping
intervals; the minimum geometric overlap is `0.04055` and there is no gap in
the drawing.  But the implicit-function theorem only asserts the existence of
some neighborhood.  It does not say that an arbitrarily chosen radius lies in
that neighborhood.  A quantitative certificate would need verified bounds on
`J_x^{-1}` and on Jacobian variation throughout each interval.

Those radius bounds are not present.  Therefore the atlas reports

```text
geometric_coverage_complete=true
neighborhood_radii_certified=false
coverage_complete=false
```

and makes no claim of uniqueness at every `l_p` between samples.

## Bounded-domain enumeration and convex hull

The numerical root search uses the coordinate box

```text
1 <= rho_I <= 2.2,
2 <= rho_N <= 3.5,
-3 <= w_2 <= -0.05,
-1 <= w_4,...,w_L <= 1,
0.05 <= lambda_eff <= 5.
```

The observable conditions `0.3 <= S_N < 0.999` and `tau >= 0.02` are applied
after a candidate has been found.  Thus the coordinate search box is not the
same object as the observable filter, and neither is advertised as a complete
parameterization of all physical states.

The branch-enumeration engine uses damped multistart Newton solves to locate
candidate roots.  Its optional lower/upper callbacks and Krawczyk-style cell
calculation are implemented with ordinary NumPy binary64 arithmetic, not
directed outward rounding.  They are therefore diagnostics only and are
forbidden from setting `interval_enclosed` or `coverage_complete`.  Synthetic
tests demonstrate that the search retains separate numerical candidates for
the synthetic roots at `-4e-7` and `+4e-7`, rejects a repeated root, and
leaves both the distinct-branch count and the global claim unavailable.

For the production WLC residual, perturbed seeds at `l_p=10` produce four
post-filtered candidate hits near the tracked solution.  This is useful search
evidence, but neither the raw hit count nor any tolerance-based clustering is
a branch count.  The float64 subdivision cannot issue a rigorous compact-box
verdict:

```text
bounded_status=interval_extension_unavailable
bounded_global_uniqueness=false
convex_hull_status=convex_hull_coverage_incomplete
```

It would be logically invalid to apply a convex hull only to the roots found by
multistart and call the minimum global, because an unfound disconnected root
could lie in an unresolved box.  Moreover, even exhaustive root-box coverage
would not justify comparing scalar potentials only at approximate root
centers.  A thermodynamic certificate also needs potential enclosures on each
root box and the appropriate common-control convex-envelope comparison.  The
convex-hull object therefore records center-value ordering as a diagnostic but
does not issue a positive global-minimum verdict.

## Result

Established:

- the exact conditional implicit-function statement for the full finite-modal
  coexistence residual;
- reproducible numerical pointwise nondegeneracy at all nine retained
  endpoints;
- synthetic fail-closed coverage for folds, repeated roots, disconnected
  simple branches, unresolved boxes, and incomplete convex hulls;
- the numerical candidates recovered by bounded multistart in the declared
  solver-coordinate box and then retained by the observable post-filter,
  without interpreting candidate count as branch count.

Not established:

- quantitative local-neighborhood radii;
- uniqueness for every `l_p` in `[10,300]`;
- exhaustive enumeration in the solver-coordinate box;
- exclusion of disconnected nematic branches;
- a complete bounded convex-hull theorem;
- any uniqueness claim outside the declared coordinate box and post-solve
  observable filter.

The missing step is not more random initial guesses.  It is a rigorous
interval extension, or an equivalent analytic enclosure, for the WLC spectral
residual and its full Jacobian.

## Reproduction

```bash
PYTHONWARNINGS=error PYTHONPATH=src:. python3 \
  scripts/check_chapter5_wlc_branch_certificates.py

python3 -m pytest -q tests/test_chapter5_wlc_branch_certificates.py
```

The source interfaces are in
`src/chromonic/chapter5_wlc_branch_certificates.py`.  The paper builder parses
the complete pointwise table and requires both the positive pointwise markers
and the negative fail-closed global markers.  The checker derives the emitted
coordinate-box and observable-filter marker values from the arrays and filter
object used by the search.  The builder then parses those markers once,
rejects duplicate keys, validates their expected production values, and writes
the generated metadata from that same parsed map.
