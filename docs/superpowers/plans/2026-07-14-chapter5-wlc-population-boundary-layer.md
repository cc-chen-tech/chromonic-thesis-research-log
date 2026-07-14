# Chapter 5 WLC Population Boundary-Layer Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Derive and validate the universal harmonic population profile that
explains absolute-L2 growth together with relative and weak convergence in the
annealed WLC rigid limit.

**Architecture:** Add one analytic module that owns the universal Laguerre
profile and conditional powers, then add a separate endpoint diagnostic that
consumes the existing exact population decomposition and dominant-shape
result. A checker reuses the authoritative exact-infinite rigid continuation;
no phase equation or solver is modified.

**Tech Stack:** Python 3.11, NumPy, pytest, existing Chapter 5 WLC rigid
asymptote, population remainder, dominant-shape, and exact-infinite
continuation APIs.

## Global Constraints

- Do not modify WLC phase, free-energy, coexistence, or continuation equations.
- Do not touch the pre-existing dirty residual, ODF, Chapter 6, or unified-free-
  energy files.
- Use the radial two-dimensional harmonic basis and minimum chain length one.
- Keep analytic powers separate from endpoint effective powers.
- Call only the Decimal heat tail directedly certified; LAPACK-derived endpoint
  quantities remain binary64-budgeted evidence.
- Fail closed on nonfinite data, unresolved gaps, mismatched modes, nonclosed
  source diagnostics, or failed universal identities.
- Do not claim uniform nonlinear-binodal convergence, absolute-L2 convergence,
  Chapter 6 closure, or material fitting.
- Use TDD and commit only task-owned files.

---

### Task 1: Universal Laguerre profile and conditional law

**Files:**
- Create: `src/chromonic/chapter5_wlc_population_boundary_layer.py`
- Create: `tests/test_chapter5_wlc_population_boundary_layer.py`

**Interfaces:**
- Produces:

  ```python
  chapter5_wlc_population_boundary_profile(x: object) -> np.ndarray

  evaluate_chapter5_wlc_population_boundary_universal(
      quadrature_points: int = 800,
      quadrature_upper: float = 80.0,
  ) -> Chapter5WLCPopulationBoundaryUniversal

  derive_chapter5_wlc_population_boundary_law(
      asymptote: Chapter5WLCRigidBinodalAsymptote,
  ) -> Chapter5WLCPopulationBoundaryLaw
  ```

- [x] Write failing tests for `R(0)=-4 log(2)`, finite nonnegative vector
  inputs, read-only outputs, and rejection of negative/nonfinite inputs.
- [x] Run the missing-module test and record RED.
- [x] Implement the scaled profile without SciPy. For `z=x/2<=40`, sum

  ```text
  R(x)=4 exp(-x)[-log(2)+sum_(k>=1) z^k/(k k!)].
  ```

  Update terms by

  ```python
  term *= z * k / (k + 1) ** 2
  ```

  until the scaled term is below `8 eps` or 512 terms. For `z>40`, use the
  positive scaled asymptotic expansion

  ```text
  exp(-x) Ei(z)
   =exp(-z)/z sum_(k>=0) k!/z^k
  ```

  truncated before its least term, and retain the exponentially small
  `-exp(-x)(EulerGamma+log x)` contribution. Reject unresolved evaluation.
- [x] Write failing tests comparing the closed profile at `x=(0,0.1,1,4,12)`
  with independent 400-term Laguerre sums using the three-term Laguerre
  recurrence.
- [x] Implement frozen `Chapter5WLCPopulationBoundaryUniversal` with
  `profile_l2_integral`, `relative_l2_amplitude`, `mass_moment`,
  `second_moment`, quadrature controls, budgets, and status.
- [x] Write failing tests for deterministic Gauss-Legendre quadrature on
  `[0,80]`:

  ```text
  (1/2) integral R dx = 0,
  (1/2) integral x R dx = 2,
  C_BL=sqrt[(1/2) integral R^2 dx]
      =1.05595863720... .
  ```

  Compare against an independent split quadrature on `[0,8]`, `[8,32]`, and
  `[32,80]`; use separate identity and amplitude budgets.
- [x] Implement frozen `Chapter5WLCPopulationBoundaryLaw`. From the supplied
  rigid asymptote compute

  ```text
  epsilon_amplitude=A_tau/(2 A_loc),
  absolute_l2_amplitude=C_BL epsilon_amplitude sqrt(A_loc),
  relative_l2_amplitude=C_BL epsilon_amplitude,
  fixed_mode_amplitude(ell)
   =-sqrt(2ell+1)ell(ell+1)epsilon_amplitude/(2A_loc).
  ```

  Store powers `1/10`, `-3/10`, `-11/10`, and the piecewise Sobolev law
  `1/10-(2/5)s` for `s<3`, `-11/10` with a square-root logarithm at `s=3`,
  and `-11/10` for `s>3`; label them conditional harmonic laws.
- [x] Test the baseline amplitudes independently from
  `solve_chapter5_wlc_rigid_binodal_asymptote(1,0,1)`, including P2, and reject
  malformed asymptotes or invalid Sobolev orders/degrees.
- [x] Run focused tests, `py_compile`, and `git diff --check`.
- [x] Commit `feat: derive WLC population boundary profile`.

### Task 2: Exact endpoint topology diagnostic

**Files:**
- Modify: `src/chromonic/chapter5_wlc_population_boundary_layer.py`
- Modify: `tests/test_chapter5_wlc_population_boundary_layer.py`

**Interfaces:**
- Consumes: `Chapter5WLCPopulationRemainder`,
  `Chapter5WLCDominantShapeBound`, and
  `Chapter5WLCPopulationBoundaryUniversal`.
- Produces:

  ```python
  evaluate_chapter5_wlc_population_boundary_endpoint(
      remainder: Chapter5WLCPopulationRemainder,
      dominant_shape: Chapter5WLCDominantShapeBound,
      universal: Chapter5WLCPopulationBoundaryUniversal,
  ) -> Chapter5WLCPopulationBoundaryEndpoint
  ```

- [x] Write failing tests on one real finite WLC source requiring identical
  source degree/state counts, closed source statuses, and a positive resolved
  `tail_gap/top_two_even_spacing`.
- [x] Implement direct endpoint quantities:

  ```text
  epsilon=tau/g,
  R01=chapter5_wlc_population_kernel_r01(tau,g),
  absolute_l2=||remainder||_2,
  dominant_l2=||c_d||_2,
  population_l2=||c_population||_2,
  relative_dominant_l2=absolute_l2/dominant_l2,
  relative_population_l2=absolute_l2/population_l2.
  ```

  Report relative norms of all three exact blocks separately.
- [x] Write failing independent tests for coefficient-space

  ```text
  ||r||_(H^-s)
   =sqrt(sum_l r_l^2/[1+l(l+1)]^s)
  ```

  at `s=1/2` and `s=1`, plus exact P2/P4/P6 remainder coefficients.
- [x] Implement and test the no-fit profile comparisons

  ```text
  predicted_cross_relative=C_BL R01,
  cross_profile_ratio
   =(||cross||/||c_d||)/(C_BL R01),

  fixed_P2_profile_ratio
   =cross_P2/
    [-3 sqrt(5) R01/alpha_var].
  ```

  These are validation ratios, not fit controls.
- [x] Add binary64 budgets for direct norms and ratios, read-only degree and
  fixed-mode arrays, and fail-closed tests for dimension/status/nonfinite/zero-
  denominator cases.
- [x] Verify sign flips of eigensystem source states do not change endpoint
  observables by rebuilding the exact remainder from the flipped source.
- [x] Run focused tests plus `tests/test_chapter5_wlc_population_remainder.py`
  and `tests/test_chapter5_wlc_dominant_shape.py`.
- [x] Commit `feat: diagnose WLC population norm split`.

### Task 3: Authoritative nine-endpoint checker

**Files:**
- Create: `scripts/check_chapter5_wlc_population_boundary_layer.py`
- Modify: `tests/test_chapter5_wlc_population_boundary_layer.py`

**Interfaces:**
- Produces a testable

  ```python
  main(
      argv,
      refinement_evaluator,
      remainder_evaluator,
      endpoint_evaluator,
      shape_evaluator,
      asymptote_evaluator,
      universal_evaluator,
  ) -> int
  ```

- [x] Write failing injected tests for truthful smoke output, identity use of
  `CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE`, exact nine-row full output,
  truncated returned schedule, each endpoint's own propagator/population,
  source-status precedence, local status failures, and nonzero exits.
- [x] Implement smoke mode with one small real propagator/population and print
  `full_continuation=SKIPPED/NOT RUN`, `status=not_run`, and no endpoint claim.
- [x] Implement full mode by reusing the same finite seed and exact-infinite
  continuation controls as the existing rigid/population checkers. Import the
  schedule constant; do not copy it.
- [x] For every final endpoint print:

  ```text
  lp L alpha tau g epsilon R01 absolute_l2 dominant_l2
  relative_dominant_l2 relative_population_l2 cross_relative
  diagonal_relative excited_cross_relative Hm05 Hm1 P2 P4 P6
  predicted_cross_relative cross_profile_ratio fixed_P2_profile_ratio
  root_converged tail_normalizable physical_crossing modal_converged
  source_status population_status shape_status local_status status
  ```

- [x] Require exact schedule, nine endpoints, all source/local statuses, finite
  diagnostics, final absolute L2 larger than initial, final relative/Hm1/P2/P4/
  P6 magnitudes smaller than initial, and final
  `abs(cross_profile_ratio-1)<0.10`. Do not require rowwise monotonicity or fit
  any correction.
- [x] Print endpoint powers for absolute, relative, cross-relative, `H^-1`, and
  fixed P2 only as `numerical_endpoint_evidence`; print analytic powers
  separately from the conditional law.
- [x] Run injected tests, real smoke, and real full checker. Record the complete
  table and all controlled failure outputs.
- [x] Run focused tests plus adjacent rigid, population, dominant-shape, and
  infinite-fractionation tests.
- [x] Commit `research: validate WLC population norm split`.

### Task 4: Main theorem record, review, and final verification

**Files:**
- Create: `research_log/2026-07-14-chapter5-wlc-population-boundary-layer.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-population-boundary-layer.md`

**Interfaces:**
- Consumes the exact derivation and full checker evidence from Tasks 1-3.
- Produces the reviewer-facing theorem statement and updated Chapter 5 claim
  boundary.

- [x] Document the radial harmonic eigenbasis, resolvent expansion, closed
  profile, moment identities, universal L2 amplitude, topology threshold, and
  absolute-L2 cutoff-path nonuniformity statement.
- [x] Record the full nine-endpoint table and separate analytic powers from
  numerical effective powers.
- [x] Integrate the result into the Chapter 5 line:

  ```text
  threshold -> enrichment -> finite-l_p normalizability
  -> singular rigid limit -> dominant heat neighborhood
  -> annealed population weak/relative convergence but absolute-L2 singularity.
  ```

- [x] State explicitly that the result is conditional on harmonic spectral/
  profile convergence and dominated ladder remainders. It does not close a
  uniform nonlinear-binodal error theorem or Chapter 6.
- [x] Run `py_compile`, all new tests, population-remainder tests, dominant-
  shape tests, modal-boundary tests, rigid-asymptotic tests, infinite-rigid and
  fractionation tests, smoke/full checker, and `git diff --check`.
- [x] Request independent review of the Laguerre normalization, resolvent
  ratios, factor two in `R(x)`, moment signs, `C_BL`, L2 and Sobolev powers,
  cutoff-path wording, checker provenance, and claim boundary.
- [x] Fix every Critical and Important finding and rerun affected tests.
- [x] Mark checkboxes complete only after evidence exists.
- [x] Commit `research: close WLC population boundary-layer split`.
