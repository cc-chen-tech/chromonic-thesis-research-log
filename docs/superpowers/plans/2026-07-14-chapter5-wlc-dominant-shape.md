# Chapter 5 WLC Dominant-Shape Bound Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and validate a finite-dimensional a posteriori spectral upper
bound for the dominant WLC ODF versus the heat-kernel boundary layer.

**Architecture:** Add one diagnostic module that consumes an existing WLC
propagator without changing the phase solver. It constructs a no-fit
variational harmonic amplitude, bounds its principal angle to the dominant
generator state, propagates the angle through all exactly representable ODF
modes through `2L`, and adds the existing directed heat-tail certificate. A
separate checker evaluates the result on the authoritative exact-infinite
rigid continuation.

**Tech Stack:** Python 3.11, NumPy, pytest, existing Chapter 5 WLC generator,
rigid asymptote, modal-tail certificate, and exact-infinite continuation APIs.

## Global Constraints

- Do not modify the WLC phase, coexistence, or physical free-energy equations.
- Do not touch the dirty residual/ODF files unrelated to this stage.
- Use the apolar half-range even-Legendre basis only.
- Analyze density modes through exactly `2L`, not only the generator cutoff.
- Determine the harmonic width from the generator Rayleigh quotient; do not
  fit the dominant eigenvector, `S2`, or endpoint data.
- Use the rigid asymptotic width only to define the fixed search bracket
  `[alpha_asym/4,4 alpha_asym]`.
- Keep exact inequalities, binary64 allowances, and the Decimal heat-tail
  certificate semantically separate.
- Use the actual top-two even-sector eigenvalue gap.
- Preserve source root, tail, crossing, modal, schedule, and status provenance.
- Do not claim uniform `l_p -> infinity` convergence or closure of the
  annealed population term.
- Use TDD and commit only task-owned files.

---

### Task 1: Variational harmonic trial and spectral angle bounds

**Files:**
- Create: `src/chromonic/chapter5_wlc_dominant_shape.py`
- Create: `tests/test_chapter5_wlc_dominant_shape.py`

**Interfaces:**
- Consumes: `Chapter5WLCPropagatorState` and one positive
  `predicted_localization_parameter`.
- Produces: `Chapter5WLCHarmonicTrial` and
  `evaluate_chapter5_wlc_harmonic_trial(...)`.

- [x] Write failing validation and projection tests for
  `_project_harmonic_amplitude`. Require a positive finite width, a source
  generator with matching dimensions, a unit returned coefficient vector,
  and deterministic sign convention `q[0]>=0`.
- [x] Run the focused missing-module tests and record RED.
- [x] Implement the projected amplitude exactly as

  ```python
  theta = np.arccos(basis.grid.nodes)
  values = np.exp(-0.5 * alpha * theta**2)
  coefficients = basis.basis_values @ (basis.grid.weights * values)
  coefficients /= np.linalg.norm(coefficients)
  ```

  Store returned arrays as read-only copies.
- [x] Write failing tests for a deterministic 96-iteration golden-section
  maximization in `log(alpha)` over
  `[log(alpha_asym/4),log(4 alpha_asym)]`. Verify against a dense independent
  scan, require a strict interior optimum, and assert the final bracket width
  decreases.
- [x] Implement `_maximize_harmonic_rayleigh` without SciPy. The score is

  ```python
  q = _project_harmonic_amplitude(...)
  rayleigh = float(q @ (generator @ q))
  ```

  A boundary optimum or nonfinite score must fail closed.
- [x] Write synthetic diagonal-generator tests for both exact angle
  inequalities:

  ```text
  sin(theta) <= ||Aq-rq||/(r-lambda_1),
  sin(theta)^2 <= (lambda_d-r)/(lambda_d-lambda_1).
  ```

  Include a two-state fixture where the defect bound is exact and a multistate
  fixture where it is strict. Verify the Temple ordering
  `defect_bound<=residual_bound`; do not search for a residual-sharper case,
  which is impossible under `r>lambda_1` when `lambda_d` is known.
- [x] Implement independent binary64 budgets:

  ```text
  normalization_budget
    =256 eps max(1,n^2),

  spectral_budget
    =256 eps max(1,n^3)
     max(1,||A||_2,|r|,|lambda_d|,|lambda_1|,epsilon).
  ```

  Inflate residual and Rayleigh-defect numerators, deflate positive spectral
  denominators, use the Rayleigh-defect bound for ODF propagation, and retain
  the residual bound as an independent audit. Reject an unresolved gap,
  `r<=lambda_1` after allowance, a Temple-ordering inconsistency beyond the
  budget, or a defect angle upper bound not below one.
- [x] On a real WLC propagator, verify the actual sign-invariant principal
  angle is below both reported bounds but is not used to select `alpha`.
- [x] Run focused tests and `py_compile`.
- [x] Commit `feat: bound WLC dominant spectral angle`.

### Task 2: Exact `2L` ODF propagation and heat-tail bound

**Files:**
- Modify: `src/chromonic/chapter5_wlc_dominant_shape.py`
- Modify: `tests/test_chapter5_wlc_dominant_shape.py`

**Interfaces:**
- Consumes: `Chapter5WLCHarmonicTrial` from Task 1 and
  `evaluate_chapter5_wlc_modal_squared_l2_fraction`.
- Produces: `Chapter5WLCDominantShapeBound` and
  `evaluate_chapter5_wlc_dominant_shape_bound(...)`.

- [x] Write failing tests that require an analysis basis through exactly
  `2L` and Gaunt tensors restricted as

  ```python
  tensors = analysis_basis.gaunt_tensors[:, :n_state, :n_state]
  ```

  Use at least `max(source_quadrature_points,2L+1)` analysis quadrature points.
- [x] Verify on random normalized amplitudes that `P0=1`, coefficients through
  `2L` agree with independent direct quadrature, and a separately evaluated
  coefficient at `2L+2` is zero to its numerical budget.
- [x] Write failing tests for the global and tangent maps:

  ```python
  B = tensors.reshape(n_output, n_state * n_state)
  C = np.einsum("i,kij->kj", q, tensors)
  P = np.eye(n_state) - np.outer(q, q)
  B_norm = np.linalg.svd(B, compute_uv=False)[0]
  C_norm = np.linalg.svd(C @ P, compute_uv=False)[0]
  ```

  Compare both norms with independent random-direction lower probes.
- [x] Write a synthetic rotated-eigenvector test for the exact ODF inequality

  ```text
  E_odf
   =2 C_norm s + (||c(q)||+B_norm)s^2,
  ```

  and the coarser `sqrt(2) B_norm s` inequality. Require the tangent bound to
  be no larger than the global bound on the real reproduction fixtures.
- [x] Implement `Chapter5WLCDominantShapeBound` with source dimensions,
  `2L` dimensions, all trial/spectral fields, both map norms, trial/dominant/
  heat coefficient vectors, represented mismatches, independent allowances,
  and low-level status.
- [x] Implement the heat vector

  ```python
  heat = np.sqrt(2*degrees+1) * np.exp(
      -degrees*(degrees+1)/(4*alpha)
  )
  ```

  and call the existing Decimal modal-tail evaluator at cutoff `2L` and the
  same `alpha`.
- [x] Convert the certified upper squared-L2 tail fraction to a relative-norm
  upper bound with a ceiling-rounded Decimal square root. Never use the
  squared fraction itself as a norm.
- [x] Implement the conservative full relative bound

  ```text
  relative_shape_bound
   =(E_odf_upper+||c(q)-h||)/||h||
    +sqrt(eta_tail_upper).
  ```

  Also report the direct represented validation error and the conservative
  direct-plus-tail validation upper value. Neither may determine the bound.
- [x] Add independent allowances:

  ```text
  operator_budget
    =256 eps max(1,n_output*n_state^2)
     max(1,B_norm,C_norm),

  coefficient_budget
    =256 eps max(1,n_output*n_state^2)
     max(1,||c_q||,||c_d||,||h||,B_norm,C_norm).
  ```

  Inflate evaluated map norms and mismatch numerators. A large ODF bound must
  not loosen trial normalization or `P0` acceptance.
- [x] Add fail-closed tests for nonfinite tensors/SVD outputs, failed heat-tail
  convergence, `P0` defects, a direct validation error above the evaluated
  bound, and shape/source dimension mismatches.
- [x] Run focused tests plus
  `tests/test_chapter5_wlc_modal_boundary_layer.py` and `py_compile`.
- [x] Commit `feat: propagate WLC dominant shape bound`.

### Task 3: Authoritative rigid-continuation checker

**Files:**
- Create: `scripts/check_chapter5_wlc_dominant_shape.py`
- Modify: `tests/test_chapter5_wlc_dominant_shape.py`

**Interfaces:**
- Consumes: `CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE`, the existing
  authoritative refinement evaluator, and Task 2's shape evaluator.
- Produces: a testable `main(argv, refinement_evaluator,
  shape_evaluator, asymptote_evaluator)`.

- [x] Write failing injected checker tests for truthful smoke output, exact
  nine-row full output, authoritative schedule object use, rejection of a
  truncated returned schedule, endpoint-specific propagators, source-gate
  precedence, unresolved local status, and nonzero failure exits.
- [x] Implement smoke mode on one small real propagator. It must print
  `full_continuation=SKIPPED/NOT RUN`, `status=not_run`, and make no endpoint
  evidence claim.
- [x] Implement full mode by reusing the same finite seed and exact-infinite
  continuation controls as the population checker. Do not copy the schedule.
- [x] Print for every final endpoint:

  ```text
  lp L analysis_L alpha_asym alpha_var alpha_ratio rayleigh residual
  top_gap residual_angle_bound defect_angle_bound selected_angle_bound
  tangent_map_norm global_map_norm trial_heat_relative_error
  heat_tail_relative_upper relative_shape_bound direct_validation_upper
  root_converged tail_normalizable physical_crossing modal_converged
  source_status local_status status
  ```
- [x] Require exact schedule equality, nine final endpoints, all source gates,
  local `closed` status, finite bounds, `relative_shape_bound<0.2`, and direct
  validation no larger than the bound plus its allowance. Do not require an
  endpoint-fitted power or strict row-by-row monotonicity.
- [x] Print endpoint effective powers only as labeled numerical evidence for
  `alpha_var`, `relative_shape_bound`, and direct validation error.
- [x] Run checker fixture tests, then smoke and full checker. Record the full
  deterministic table and nonzero controlled-failure outputs.
- [x] Run focused plus adjacent rigid/population tests.
- [x] Commit `research: validate WLC dominant shape bound`.

### Task 4: Theorem record, review, and final verification

**Files:**
- Create: `research_log/2026-07-14-chapter5-wlc-dominant-shape.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-dominant-shape.md`

**Interfaces:**
- Consumes: exact identities and full checker evidence from Tasks 1-3.
- Produces: the reviewer-facing theorem statement and explicit next open term.

- [x] Document the variational construction, both spectral angle proofs, the
  tangent-map ODF proof, binary64 allowance semantics, Decimal heat tail, and
  full endpoint table.
- [x] State explicitly that this closes a finite-modal a posteriori bound for
  `||f_dominant-f_heat||` only. It does not prove the population term vanishes,
  uniform rigid convergence, or nonlinear-binodal stability.
- [x] Integrate the result into the Chapter 5 theorem line:

  ```text
  threshold -> enrichment -> finite-l_p normalizability
  -> singular rigid limit -> quantitative dominant-shape neighborhood.
  ```
- [x] Run `py_compile`, the complete dominant-shape tests, modal-boundary-layer
  tests, population-remainder tests, rigid-asymptotic tests,
  infinite-rigid/fractionation tests, smoke/full checker, and
  `git diff --check`.
- [x] Request independent review of the factor-of-two conventions, Rayleigh
  bounds, spectral-gap semantics, `2L` product support, tangent-map inequality,
  SVD/budget inflation, Decimal square root, checker provenance, and claim
  wording.
- [x] Fix every Critical and Important finding and rerun affected tests.
- [x] Mark plan checkboxes complete only after evidence exists.
- [x] Commit `research: close WLC dominant shape bound`.
