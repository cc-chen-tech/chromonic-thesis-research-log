# Chapter 5 WLC Population Resolvent Bound Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the annealed population calculation's termwise dominated-ladder assumption by an exact finite-modal reduced-resolvent bound and certify it on the authoritative nine-point rigid continuation.

**Architecture:** Build the normalized annealed segment-density matrix `W` in the actual self-consistent generator eigenbasis. A single reduced-resolvent constant `kappa_R` controls the dominant-excited block at first order in `epsilon=tau/g` and all remaining population blocks at second order. Propagate the matrix bound through the Gaunt coefficient map without claiming uniform all-mode convergence.

**Tech Stack:** Python 3.11, NumPy, pytest, existing Chapter 5 WLC spectral population and continuation APIs.

## Global Constraints

- Use only the axisymmetric annealed WLC-Onsager baseline; add no physical mechanism or fitted parameter.
- Consume the existing exact-in-length spectral population and authoritative rigid schedule.
- Use fail-closed binary64 budgets and label them as non-interval calculations.
- Do not gate monotonicity, an endpoint power, or convergence to `pi^2/6`.
- Do not stage or revert unrelated dirty workspace files.

---

### Task 1: Exact reduced-resolvent population certificate

**Files:**
- Create: `src/chromonic/chapter5_wlc_population_resolvent.py`
- Create: `tests/test_chapter5_wlc_population_resolvent.py`

**Interfaces:**
- Consumes: `Chapter5WLCPropagatorState`, `Chapter5WLCSpectralPopulation`,
  `spectral_geometric_moments`,
  `spectral_geometric_divided_difference`, and
  `evaluate_chapter5_wlc_population_remainder`.
- Produces:

  ```python
  def evaluate_chapter5_wlc_population_resolvent_bound(
      propagator: Chapter5WLCPropagatorState,
      spectral_population: Chapter5WLCSpectralPopulation,
      lambda_effective: float,
  ) -> Chapter5WLCPopulationResolventBound
  ```

  `Chapter5WLCPopulationResolventBound` is the frozen result object whose exact
  fields are enumerated in the first implementation checklist item below.

- [ ] Write failing tests for the scalar inequalities on a geometric grid:

  ```text
  D(tau,tau+Delta)/M(tau) <= tau/Delta,
  D(a,b) <= 1/(a b),
  1/M(tau) <= exp(tau)tau^2.
  ```

  Use independent direct formulas in the tests, including equal and unequal
  arguments and values from `1e-6` through `20`.
- [ ] Run the missing-module test and record RED.
- [ ] Implement frozen result fields for source dimensions, `tau`, `g`,
  `epsilon`, `p_d^2`, `kappa_R`, the harmonic constant, exact and bounded
  block norms, total matrix norm/bound, coefficient norm/bound, budgets, and
  status.
- [ ] Validate type, shape, finite-value, eigenvalue-order, normalizability,
  dominant-gap, and nonzero-dominant-projection preconditions.
- [ ] Construct

  ```python
  W = projections[:, None] * projections[None, :] * divided / normalization
  P = np.zeros_like(W)
  P[dominant, dominant] = 1.0
  ```

  and split `W-P` into cross, excited, and dominant-normalization blocks.
- [ ] Compute

  ```text
  kappa_R=(g^2/p_d^2)sum_(i<d)p_i^2/Delta_i^2,
  cross_bound=sqrt(2)epsilon sqrt(kappa_R),
  second_bound=exp(tau)epsilon^2 kappa_R,
  total_bound=sqrt(cross_bound^2+2 second_bound^2).
  ```

- [ ] Form the transformed Gaunt coefficient map, its `Frobenius -> l2`
  spectral norm, direct coefficient remainder, and propagated coefficient
  bound.
- [ ] Add independent direct-matrix tests on one real finite propagator. Require
  all three block inequalities, Frobenius orthogonality, trace closure, total
  bound, coefficient-map bound, read-only arrays, and frozen dataclass behavior.
- [ ] Verify eigensystem sign flips leave every returned scalar and coefficient
  observable invariant.
- [ ] Run focused tests, `py_compile`, and `git diff --check`.
- [ ] Commit `feat: bound WLC population reduced resolvent`.

### Task 2: Provenance and exact-reconstruction hardening

**Files:**
- Modify: `src/chromonic/chapter5_wlc_population_resolvent.py`
- Modify: `tests/test_chapter5_wlc_population_resolvent.py`

**Interfaces:**
- Consumes the Task 1 evaluator and existing exact population remainder.
- Produces fail-closed source and reconstruction status used by the checker.

- [ ] Write failing tests for mismatched eigensystem dimensions, non-ascending
  eigenvalues, nonfinite Gaunt tensors, nonnegative shifted exponent, unresolved
  top gap, zero dominant projection, malformed spectral coefficient dimensions,
  and nonfinite population values.
- [ ] Require the existing population remainder evaluator to return `closed`.
  Reconstruct every population coefficient from `W` and require agreement with
  both the spectral population and exact remainder decomposition.
- [ ] Use separate binary64 allowances for trace, matrix reconstruction,
  coefficient reconstruction, and analytic inequality comparisons. No bound may
  loosen an unrelated identity gate.
- [ ] Add injected tests that perturb each direct block norm above its analytic
  bound and prove the status fails closed.
- [ ] Run the focused tests plus
  `tests/test_chapter5_wlc_population_remainder.py` and
  `tests/test_chapter5_wlc_population_boundary_layer.py`.
- [ ] Commit `fix: harden WLC population resolvent provenance`.

### Task 3: Authoritative nine-endpoint checker

**Files:**
- Create: `scripts/check_chapter5_wlc_population_resolvent.py`
- Modify: `tests/test_chapter5_wlc_population_resolvent.py`

**Interfaces:**
- Consumes `CHAPTER5_WLC_INFINITE_RIGID_REFINEMENT_SCHEDULE` and the exact
  authoritative refinement evaluator from the population-remainder checker.
- Produces truthful smoke/full CLI evidence.

- [ ] Write failing injected checker tests for:
  - smoke output containing `full_continuation=SKIPPED/NOT RUN`;
  - exact schedule identity and nine final endpoints;
  - each endpoint's own propagator, population, and multiplier;
  - source-status precedence;
  - local inequality/reconstruction failure;
  - nonzero exit on truncated schedule or any failed endpoint.
- [ ] Implement smoke mode with one small real propagator and no continuation
  claim.
- [ ] Implement full mode using the imported schedule constant. Print:

  ```text
  lp L tau g epsilon p_d2 kappa_R harmonic_ratio
  cross_norm cross_bound excited_norm second_bound
  dominant_defect total_matrix_norm total_matrix_bound
  coefficient_norm coefficient_bound trace_defect reconstruction_defect
  root_converged tail_normalizable physical_crossing modal_converged
  source_status remainder_status local_status status
  ```

- [ ] Require exact schedule/count, closed source and local status, finite
  diagnostics, and every direct norm/reconstruction gate. Do not require
  monotonic `kappa_R`, proximity to `pi^2/6`, or an endpoint exponent.
- [ ] Run injected tests, real smoke, and real full checker. Record the complete
  nine-row table.
- [ ] Run focused and adjacent population/shape/rigid tests.
- [ ] Commit `research: validate WLC population resolvent bound`.

### Task 4: Theorem record, independent review, and claim audit

**Files:**
- Create: `research_log/2026-07-14-chapter5-wlc-population-resolvent-bound.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-main-theorem-package.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-population-resolvent-bound.md`

**Interfaces:**
- Consumes the exact proof and full checker evidence.
- Produces the reviewer-facing theorem and the next honest Chapter 5 gap.

- [ ] Document the exact `W` operator, reduced resolvent, scalar inequalities,
  block proof, observable propagation, and harmonic value `pi^2/6`.
- [ ] Record all nine endpoint certificates. State explicitly that
  `kappa_R=1.9253 -> 3.3818` does not prove the harmonic limit or uniform
  boundedness.
- [ ] Update the main theorem package: the population summability step is now an
  exact conditional resolvent theorem; uniform `l_p -> infinity` control of
  `kappa_R` remains open.
- [ ] Request independent review of inequalities (1)-(3), all factor-two and
  normalization factors, Frobenius orthogonality, `kappa_R`, harmonic constant,
  coefficient-map propagation, checker provenance, and claim boundary.
- [ ] Fix every Critical and Important finding and rerun affected tests.
- [ ] Run `py_compile`, focused tests, population remainder/boundary tests,
  dominant-shape tests, infinite rigid/fractionation tests, smoke/full checker,
  and `git diff --check`.
- [ ] Mark checkboxes complete only after evidence exists.
- [ ] Commit `research: close WLC population resolvent theorem`.
