# Chapter 5 annealed WLC spectral-population remainder design

## Objective

Derive and evaluate the finite-modal error made when the exact annealed WLC
segment ODF is replaced by the dominant generator eigenstate.  This isolates
the length-distribution contribution to the true-WLC/heat-kernel comparison
before any assumption is made about the shape of the dominant eigenstate.

The result must provide:

1. an exact dominant/excited spectral decomposition of every retained ODF
   coefficient;
2. the analytic triangle upper bound together with an explicitly reported
   binary64 numerical-error budget for its evaluation;
3. stable two-state population kernels and their high-rigidity powers;
4. evidence on the existing exact-infinite rigid continuation branch.

## Why this subproblem comes first

The total comparison has the triangle decomposition

```text
||f_annealed - f_heat||
  <= ||f_annealed - f_dominant|| + ||f_dominant - f_heat||.
```

The first term is determined exactly by the annealed spectral population that
is already used by the Chapter 5 infinite-length solver.  The second term
requires a separate Rayleigh-residual or nonlinear boundary-layer analysis.
Solving the population term first avoids treating a Gaussian heat kernel as a
premise when it may only reproduce the width exponent.

## Approaches considered

### A. Direct moment comparison

Fit an effective localization parameter to `S_2` and compare higher moments.
This is inexpensive but circular for `S_2`, gives no upper bound, and cannot
separate finite-chain population effects from dominant-state shape effects.

### B. Harmonic Rayleigh residual first

Project a pole-curvature Gaussian trial state, evaluate its generator residual,
and use a Temple/Davis-Kahan gap bound.  This is the correct next method for the
dominant-state shape term, but it does not control the total annealed ODF.

### C. Exact annealed spectral decomposition

Decompose the existing exact length sum into dominant-excited cross,
excited-diagonal, and excited-excited cross blocks.  This gives an exact
finite-modal identity and exposes a new population kernel scaling law without
fitting.  This is the selected first stage.

## Exact finite-modal identity

Let the symmetric WLC generator have eigenpairs `(gamma_i, v_i)`, ordered so
that `d` is the dominant index.  Define

```text
p_i = (v_i)_0,
x_i = gamma_i - lambda_eff < 0,
T_k = basis.gaunt_tensors[k],
G_ij^(k) = (V^T T_k V)_ij.
```

For aggregate lengths `n >= m`, define

```text
C_m(x) = sum_(n=m)^infinity exp(n x)
       = exp(m x) / (1 - exp(x)),

M_m(x) = d C_m(x) / dx,

D_m(x,y) = (C_m(x) - C_m(y)) / (x - y),  x != y,
D_m(x,x) = M_m(x).
```

The exact molecular mode density, with the common stacking prefactor removed,
is

```text
N_k = sum_ij p_i p_j D_m(x_i,x_j) G_ij^(k).
```

Because `T_0 = I`, the molecular-density denominator is

```text
M = N_0 = sum_i p_i^2 M_m(x_i),
```

and the exact normalized ODF coefficient is `c_k = N_k / M`.

The dominant-state ODF coefficient is

```text
c_k^(d) = G_dd^(k).
```

Writing excited indices as `a,b`, the exact remainder is

```text
c - c^(d) = (B_cross + B_diag + B_excited_cross) / M,

B_cross = 2 p_d sum_a p_a D_m(x_d,x_a) G_da,

B_diag = sum_a p_a^2 M_m(x_a) (G_aa - G_dd),

B_excited_cross = 2 sum_(a<b) p_a p_b D_m(x_a,x_b) G_ab.
```

This form is invariant under individual eigenvector sign flips.  In exact
arithmetic it also makes the `P_0` remainder zero because off-diagonal identity
matrix elements vanish and every diagonal identity matrix element equals one.
The numerical implementation must report, rather than hide, quadrature and
roundoff defects in that identity.

## One shared spectral-kernel implementation

The existing infinite-length solver and the new diagnostic must not maintain
separate implementations of `C_m`, `M_m`, or `D_m`.  The current private
helpers in `chapter5_wlc_infinite.py` will be promoted to a documented public
spectral-kernel API and reused by both call paths.

For a divided difference, the shared near-coincident rule is

```text
|x-y| <= sqrt(eps) * max(min(|x|,|y|), tiny).
```

Away from this set, evaluate the quotient.  On the near set, evaluate
`M_m((x+y)/2)`, matching the derivative limit without subtracting nearly equal
counts.  The diagnostic must expose the maximum reconstruction defect created
by this finite-precision rule.

Dominant and excited spectral tolerances are separate:

```text
gap_tol(a,b) = 64 eps * max(1, |a|, |b|).
```

If the top-two even-sector gap is at most this tolerance, the dominant state is
unresolved and no dominant-state remainder is returned.  Excited-state gaps
use the same scale rule only for the basis-sensitivity warning.  With fewer
than two excited states, `minimum_excited_spacing` is unavailable and the
near-degeneracy warning is false.

## Retained-mode norm bound

For any selected coefficient-vector norm, exact arithmetic gives

```text
||c - c^(d)|| <= B / M,

B = 2 |p_d| sum_a |p_a D_da| ||G_da||
  + sum_a p_a^2 M_a ||G_aa - G_dd||
  + 2 sum_(a<b) |p_a p_b D_ab| ||G_ab||.
```

The implementation will use the Euclidean norm over retained normalized
Legendre coefficients.  It must report the numerically reconstructed
remainder, the binary64 evaluation of the analytic triangle bound, and a
separate numerical-error budget.  It must also report

```text
||T_0-I||_2,
|c_0-1|,
||c_reconstructed-c_population||_2,
```

and require

```text
remainder_norm <= triangle_bound + triangle_allowance.
```

Let

```text
n_state = number of retained generator eigenstates,
n_mode = number of retained normalized Legendre ODF coefficients.
```

Use three separate scale-aware binary64 closure allowances:

```text
T0_budget = 256 eps * max(1, n_state^3)
          * max(1, ||T_0||_2),

coefficient_budget = 256 eps * max(1, n_mode*n_state^2)
                   * max(1, ||c||_2, ||c_reconstructed||_2, ||c_d||_2),

triangle_allowance = 256 eps * max(1, n_mode*n_state^2)
                   * max(1, ||c||_2, ||c_d||_2, triangle_bound).
```

Require `||T_0-I||_2 <= T0_budget`.  Require both `|c_0-1|` and the
reconstruction defect to be at most `coefficient_budget`.  Apply only
`triangle_allowance` to the triangle inequality.  A large triangle bound must
not loosen the quadrature identity or reconstruction checks.

These quantities are numerical closure allowances, not interval certificates
or rigorous forward-error bounds.  Any failed check is an error.  The research
claim must call the block formula and triangle inequality exact analytic
identities, while calling their implementation a verified binary64 evaluation.
A certified floating-point upper bound would require a separate
directed-rounding implementation.

The bound is finite-modal: growing-cutoff uniformity still requires control of
the projection/Gaunt factors and modal tails.

Near-degenerate excited eigenvalues do not change the total exact identity,
but can make individual block coordinates basis-sensitive.  The diagnostic
must therefore report the minimum excited-state spacing and return an explicit
`near_degenerate_excited_subspace` warning when it falls below a scale-aware
tolerance.  No sharp claim may rely on a basis-sensitive split in that state.

## Stable two-state kernels

For `m=1`, let the dominant exponent be `x_0=-tau` and the first excited
exponent be `x_1=-(tau+g)`, where `tau>0` is the annealed tail gap and `g>0` is
the actual top-two generator spacing.

The normalized dominant-excited kernel is

```text
R_01 = D_1(x_0,x_1) / M_1(x_0)
     = (1-exp(-tau)) (1-exp(-g))
       / [g (1-exp(-(tau+g)))].
```

The first excited diagonal kernel is

```text
R_11 = M_1(x_1) / M_1(x_0)
     = exp(-g)
       [(1-exp(-tau)) / (1-exp(-(tau+g)))]^2.
```

Both formulas must use `expm1`-based evaluations.  Direct subtraction of
nearly equal exponentials is not acceptable.

## High-rigidity law

The verified rigid asymptote gives

```text
tau ~ A_tau l_p^(-1/2).
```

In the repository's apolar half-range `even_legendre_wlc_basis`, the field
curvature gives a harmonic zero-point displacement
`A_omega l_p^(-1/5)`.  The top-two even-sector radial-oscillator spacing is
twice that quantity:

```text
g_even = gamma[-1] - gamma[-2] ~ A_g l_p^(-1/5),
A_omega = sqrt(A_curvature) = A_loc,
A_g = 2 A_omega.
```

The existing `Chapter5WLCHarmonicLocalization.spectral_gap` is the zero-point
displacement, not this top-two spacing.  The new API must use distinct names.

Conditional on the verified rigid tail law and this harmonic even-sector gap
law,

```text
R_01 ~ (A_tau / A_g) l_p^(-3/10),
R_11 ~ (A_tau / A_g)^2 l_p^(-3/5).
```

For the baseline `(beta,J,d)=(1,0,1)`, the analytic amplitudes are expected to
be approximately

```text
A_tau = 1.2651316096,
A_loc = A_omega = 1.3744641205,
A_g = 2.7489282410,
A_tau/A_g = 0.4602272226,
(A_tau/A_g)^2 = 0.2118090965.
```

These are conditional analytic scalar population-kernel powers.  Unit tests
can prove their algebra and amplitudes once the two input laws are supplied;
they cannot prove convergence of the actual generator spacing.  Effective
powers from modal-converged continuation endpoints are numerical evidence for
the input gap law, not a proof of it.

The kernel powers are not automatically sharp powers for every fixed Legendre
observable.  In the harmonic fixed-mode limit,
the relevant Gaunt differences add an `alpha^(-1) ~ l_p^(-4/5)` factor, giving
the faster conditional powers `l_p^(-11/10)` and `l_p^(-7/5)`.  Boundary-layer
resolving norms may retain the slower kernel powers.

## Components

### `src/chromonic/chapter5_wlc_infinite.py`

Promotes the spectral count, mass, and divided-difference helpers to one public
API used by both the existing exact population evaluator and the new remainder
diagnostic.  Existing solver behavior must remain unchanged.  Adjacent tests in
`tests/test_chapter5_wlc_infinite.py` cover quotient, coincident, and
near-coincident branches.

### `src/chromonic/chapter5_wlc_population_remainder.py`

Owns:

- stable scalar population-kernel functions;
- asymptotic amplitudes and powers;
- exact finite-modal block decomposition;
- reconstruction, quadrature-identity, and `P_0` closure diagnostics;
- retained-mode Euclidean remainder, analytic triangle-bound evaluation, and
  numerical-error budget;
- sign-invariance and near-degeneracy status.

It consumes existing `Chapter5WLCPropagatorState` and
`Chapter5WLCSpectralPopulation` objects and does not modify the solver.

### `tests/test_chapter5_wlc_population_remainder.py`

Must independently test:

- reconstruction of every retained mode within `coefficient_budget`;
- reported `T_0-I`, `P_0`, and reconstruction defects;
- triangle bound plus `triangle_allowance` greater than or equal to the
  measured remainder;
- eigenvector-sign invariance;
- shared `C_m/M_m/D_m` behavior in quotient and near-coincident regimes;
- stable scalar kernels against high-precision direct sums;
- algebra and amplitudes of the conditional `-3/10` and `-3/5` laws;
- effective powers from modal-converged continuation endpoints, labeled as
  numerical evidence;
- invalid and nonnormalizable spectra;
- near-degenerate warning semantics.

### `scripts/check_chapter5_wlc_population_remainder.py`

Smoke mode verifies a small real propagator and states that the full rigid
continuation was not run.  Full mode reuses the authoritative rigid schedule,
evaluates final-modal endpoints, and prints the population remainder, triangle
bound, `tau`, top-two spacing, `R_01`, and `R_11`.  Skipped work must never be
reported as passed.

### Research record

`research_log/2026-07-14-chapter5-wlc-population-remainder.md` records the
identity, proof, kernel law, full table, review findings, and claim boundary.

## Error handling and statuses

- All exponents must be finite and strictly negative.
- The dominant even-sector eigenvalue must be unique within the specified
  `gap_tol` rule.
- The molecular normalization must be finite and positive.
- Reconstruction, `P_0`, or quadrature-identity failure above its applicable
  allowance is an error, not a warning.
- A near-degenerate excited subspace retains the exact total reconstruction but
  marks basis-sensitive block interpretations as unresolved.
- Independent booleans preserve source-root convergence, tail normalizability,
  physical I-to-N crossing, modal convergence, and excited-subspace
  degeneracy.  The authoritative continuation `source_status` is retained
  verbatim for diagnosis.
- A summary checker status uses the strict precedence `not_run`,
  `not_converged`, `near_degenerate`, `closed`.  Here `closed` requires root,
  tail, physical-crossing, and modal conditions all to pass with no
  excited-subspace warning; a failed physical crossing therefore cannot be
  summarized as closed.

## Claim boundary

This stage proves an exact analytic identity and triangle inequality for the
finite-modal annealed spectral-population correction, then verifies their
binary64 evaluation against explicit numerical budgets.  Conditional on the
rigid tail and harmonic even-sector gap laws, it derives the no-fit scalar
kernel powers `-3/10` and `-3/5`.

It does not prove:

- convergence of the dominant WLC eigenstate to a Gaussian or heat kernel;
- a modal-tail bound for the true WLC ODF;
- uniformity as the angular cutoff grows;
- stability of the nonlinear phase or coexistence root;
- convergence of binodal observables;
- odd-`L` axisymmetric sectors, non-axisymmetric sectors, or full-`S2`
  convergence.

The next stage applies a pole-curvature Rayleigh residual and the actual
top-two generator spacing to the dominant-state shape term.  If that residual
does not decrease, the correct next theory is a universal non-Gaussian
boundary-layer eigenproblem rather than a stronger Gaussian claim.
