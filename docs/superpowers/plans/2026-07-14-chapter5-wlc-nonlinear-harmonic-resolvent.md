# Chapter 5 Nonlinear-WLC / Harmonic Resolvent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify whether variational dominant-state matching transfers the source-driven reduced resolvent from the harmonic baseline to the nonlinear WLC generator.

**Architecture:** Construct the normalized reduced-resolvent vector for each generator in their common even-Legendre coefficient space, then compare norms, cosine, and vector gap. Reuse the authoritative nonlinear endpoints and matched harmonic generator without fitting a new parameter.

**Tech Stack:** Python 3.11, NumPy, pytest, existing Chapter 5 refinement, dominant-shape, harmonic-Galerkin, and population-resolvent APIs.

## Global Constraints

- Add no physical mechanism or fitted parameter.
- Use `alpha_var` selected by the existing variational harmonic trial.
- Compare identical degree and quadrature provenance.
- Gate identities and provenance, not monotonicity or endpoint exponents.
- Print `asymptotic_nonconvergence=OPEN/NOT PROVED` in full evidence.
- Do not stage or revert unrelated dirty workspace files.

---

### Task 1: Exact finite-pair source-resolvent certificate

**Files:**
- Create: `src/chromonic/chapter5_wlc_nonlinear_harmonic_resolvent.py`
- Create: `tests/test_chapter5_wlc_nonlinear_harmonic_resolvent.py`

**Interfaces:**
- Produces `evaluate_chapter5_wlc_source_resolvent_vector(eigenvalues, eigenvectors)` and
  `compare_chapter5_wlc_nonlinear_harmonic_resolvent(propagator, harmonic, alpha_var)`.

- [x] Write RED tests for direct eigenpair construction, `||u||^2=kappa_R`,
  sign invariance, and scalar-shift invariance.
- [x] Implement frozen vector and paired-certificate dataclasses with read-only
  arrays, separate identity/provenance budgets, and evidence labels.
- [x] Require finite ascending eigensystems, orthonormal vectors, positive top
  gap, nonzero dominant source projection, and identical paired dimensions.
- [x] Recompute nonlinear `kappa_R` against the existing population-resolvent
  evaluator and harmonic `kappa_R` against the harmonic certificate.
- [x] Gate the vector-gap polarization identity and cosine bounds.
- [x] Add injected nonfinite, malformed, relabeled-alpha, and overflow tests.
- [x] Run focused tests, `py_compile`, `git diff --check`, and commit
  `feat: compare nonlinear WLC harmonic resolvents`.

### Task 2: Authoritative nine-endpoint checker

**Files:**
- Create: `scripts/check_chapter5_wlc_nonlinear_harmonic_resolvent.py`
- Modify: `tests/test_chapter5_wlc_nonlinear_harmonic_resolvent.py`

- [ ] Write RED injected tests for truthful smoke, exact schedule, each
  endpoint's own propagator, exact `alpha_var`, truncated/reordered rows, and
  local certificate failure.
- [ ] Reuse the authoritative refinement and asymptotic localization amplitude;
  evaluate the existing variational harmonic trial at every final endpoint.
- [ ] Print `lp L alpha_var C kappa_WLC kappa_harm vector_gap relative_gap cosine`
  plus source/local statuses.
- [ ] Gate only exact provenance, finite identities, source closure, and all
  nine paired certificates.
- [ ] Run real smoke/full checkers and adjacent WLC tests; commit
  `research: validate nonlinear WLC harmonic resolvent gap`.

### Task 3: Physical theorem record and independent review

**Files:**
- Create: `research_log/2026-07-14-chapter5-wlc-nonlinear-harmonic-resolvent.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-main-theorem-package.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-harmonic-galerkin-resolvent.md`
- Modify: this plan.

- [ ] Record all nine rows and the exact vector identity.
- [ ] State the finite logical conclusion: dominant-shape matching is
  insufficient for excited-resolvent transfer on the validated branch.
- [ ] Keep asymptotic nonconvergence and divergence claims open.
- [ ] Request independent review of vector normalization, sign invariance,
  matched-alpha provenance, checker closure, and claim boundary.
- [ ] Fix all Critical/Important findings and rerun focused/adjacent/full gates.
- [ ] Commit `research: close nonlinear WLC harmonic resolvent comparison`.
