# Chapter 5 WLC population remainder implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose the exact annealed WLC segment ODF into its dominant
generator eigenstate and finite-chain excited-state remainder, then derive and
verify the conditional `l_p^(-3/10)` and `l_p^(-3/5)` population-kernel laws.

**Architecture:** Promote the exact-length spectral kernels to one shared API,
then add a separate diagnostic module that consumes existing propagator and
spectral-population states without changing the solver.  The module reports an
exact analytic block identity, its verified binary64 closure diagnostics, a
retained-mode triangle bound with a separate numerical allowance, and stable
two-state kernel asymptotics.  A checker applies the diagnostic to the existing
high-rigidity continuation.

**Tech Stack:** Python 3.9+, NumPy, pytest, existing Chapter 5 WLC modal and
exact-infinite APIs.

## Global Constraints

- Do not modify the dirty Chapter 5 residual/ODF files listed in the worktree.
- Do not alter the physical WLC phase or coexistence equations in this stage.
- Use the existing apolar half-range even-Legendre basis only.
- Keep the analytic identity distinct from its binary64 verification budgets.
- Do not describe a binary64 triangle-bound evaluation as an interval
  certificate.
- Use the actual top-two even-sector spacing, never the existing harmonic
  zero-point field named `spectral_gap`.
- Treat `-3/10` and `-3/5` as conditional kernel laws; endpoint effective
  powers are numerical evidence.
- Preserve source root, tail, crossing, modal, and status diagnostics.
- Keep dominant-state shape, nonlinear-binodal, and full-`S2` claims out of
  scope.
- Use TDD and commit only task-owned files.

---

### Task 1: One shared spectral-kernel API

**Files:**
- Modify: `src/chromonic/chapter5_wlc_infinite.py`
- Modify: `tests/test_chapter5_wlc_infinite.py`

- [ ] Write failing tests for public count, mass, second-moment, and divided-
  difference APIs in quotient, coincident, and near-coincident regimes.
- [ ] Require the explicit near-gap rule
  `sqrt(eps)*max(min(abs(x),abs(y)),tiny)` and midpoint mass limit.
- [ ] Run the focused tests and observe the missing-public-API RED failure.
- [ ] Promote the existing private helpers to documented public functions and
  make `evaluate_chapter5_wlc_spectral_population` use them.
- [ ] Preserve all existing explicit-length and `P0` closure behavior.
- [ ] Run `tests/test_chapter5_wlc_infinite.py` and `py_compile`.
- [ ] Commit `refactor: share WLC spectral kernels`.

### Task 2: Exact dominant/excited block decomposition

**Files:**
- Create: `src/chromonic/chapter5_wlc_population_remainder.py`
- Create: `tests/test_chapter5_wlc_population_remainder.py`

- [ ] Write failing tests using a real finite WLC propagator and exact spectral
  population for reconstruction of every retained ODF coefficient.
- [ ] Test the analytic `P0` cancellation through reported `T0-I`, `c0-1`, and
  reconstructed-`P0` defects.
- [ ] Test all three blocks separately: dominant-excited cross,
  excited-diagonal, and excited-excited cross.
- [ ] Test invariance under independent eigenvector sign flips.
- [ ] Add invalid type, nonnormalizable exponent, unresolved dominant-gap, and
  fewer-than-two-excited-state cases.
- [ ] Run focused tests and observe RED due to the absent module.
- [ ] Implement immutable diagnostic states and the exact block identity using
  the shared Task 1 kernels.
- [ ] Report tail gap, top-two even spacing, minimum excited spacing, source
  modal dimensions, dominant coefficients, all blocks, reconstruction defects,
  and low-level status.
- [ ] Run focused tests and commit
  `feat: decompose WLC population remainder`.

### Task 3: Numerical closure budgets and retained-mode bound

**Files:**
- Modify: `src/chromonic/chapter5_wlc_population_remainder.py`
- Modify: `tests/test_chapter5_wlc_population_remainder.py`

- [ ] Write failing tests for the Euclidean remainder norm, analytic triangle-
  bound evaluation, `T0_budget`, `coefficient_budget`, and
  `triangle_allowance`.
- [ ] Assert `remainder_norm <= triangle_bound + triangle_allowance` on real
  propagators and independently recomputed block vectors.
- [ ] Assert `T0-I` uses only `T0_budget`; a large triangle bound must not loosen
  quadrature or reconstruction acceptance.
- [ ] Add scale-aware dominant and excited spacing tests, including a synthetic
  near-degenerate excited-subspace warning and summary-status precedence.
- [ ] Implement the three independent budgets exactly as specified in the
  design.
- [ ] Preserve exact total reconstruction when only the excited split is marked
  basis-sensitive.
- [ ] Run focused tests and commit `feat: bound WLC population remainder`.

### Task 4: Stable population kernels and conditional rigid law

**Files:**
- Modify: `src/chromonic/chapter5_wlc_population_remainder.py`
- Modify: `tests/test_chapter5_wlc_population_remainder.py`
- Modify: `tests/test_chapter5_wlc_rigid_asymptotics.py`

- [ ] Write failing high-precision oracle tests for the stable `m=1`
  dominant-excited and excited-diagonal kernel ratios at small `tau` and `g`.
- [ ] Implement `expm1` formulas with validated positive controls.
- [ ] Derive `A_omega=sqrt(A_curvature)=A_loc`,
  `A_g=2*A_omega`, and the two no-fit kernel amplitudes from the existing rigid
  asymptote.
- [ ] Unit-test the conditional algebra and baseline constants without claiming
  that constructed powers prove the actual generator limit.
- [ ] Add helpers that compute effective kernel powers from actual endpoint
  `tau` and even-sector spacing; label them numerical evidence.
- [ ] Verify stable limiting ratios and commit
  `feat: derive WLC population kernel scaling`.

### Task 5: High-rigidity continuation evidence and checker

**Files:**
- Create: `scripts/check_chapter5_wlc_population_remainder.py`
- Modify: `tests/test_chapter5_wlc_population_remainder.py`
- Modify: `tests/test_chapter5_wlc_infinite_fractionation.py`
- Modify: `scripts/check_chapter5_wlc_infinite_rigid_limit.py`

- [ ] Replace the remaining checker-local rigid schedule copy with
  `CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE`.
- [ ] Write failing checker tests for truthful smoke output, full-table output,
  wrong-direction/not-converged precedence, near-degenerate status, and
  nonzero failure exits.
- [ ] Add a testable checker `main` with injected refinement/evaluator inputs;
  do not add test-only CLI flags.
- [ ] Smoke mode must print `full_continuation=SKIPPED/NOT RUN` and must not
  claim endpoint evidence passed.
- [ ] Full mode must reuse the authoritative schedule and print final-modal
  `tau`, `g_even`, exact kernel ratios, conditional leading ratios, population
  remainder norm, triangle bound, numerical allowance, and status.
- [ ] Preserve source root, tail, physical crossing, modal convergence, and
  source status as independent columns/booleans.
- [ ] Run the full checker, record the deterministic table, and fail nonzero on
  any non-closed endpoint.
- [ ] Run focused plus adjacent infinite-rigid tests and commit
  `research: validate WLC population remainder`.

### Task 6: Research record, independent review, and final verification

**Files:**
- Create: `research_log/2026-07-14-chapter5-wlc-population-remainder.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-population-remainder.md`

- [ ] Document the exact identity, block proof, numerical closure allowances,
  stable two-state kernels, conditional powers, full endpoint table, and fixed-
  mode versus boundary-layer-resolving claim distinction.
- [ ] State explicitly that this closes only the annealed population term in
  `||f_annealed-f_heat||`.
- [ ] Run `py_compile`, focused tests, `tests/test_chapter5_wlc_infinite.py`,
  rigid-asymptotic tests, infinite-rigid/fractionation tests, smoke/full checker,
  and `git diff --check`.
- [ ] Request independent review of factors of two, divided differences,
  normalization, numerical-budget separation, gap semantics, effective powers,
  checker provenance, and claim wording.
- [ ] Fix every Critical and Important finding and rerun affected tests.
- [ ] Mark plan checkboxes complete only after evidence exists.
- [ ] Commit `research: close WLC population remainder law`.
