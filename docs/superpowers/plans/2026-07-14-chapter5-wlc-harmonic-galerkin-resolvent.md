# Chapter 5 WLC Harmonic-Galerkin Resolvent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine the finite even-Legendre Galerkin behavior of the harmonic WLC reduced-resolvent constant without transferring the result to the nonlinear WLC generator.

**Architecture:** Construct the projected spherical harmonic generator from the existing half-range even-Legendre basis, diagonalize it, and evaluate the same `kappa_R` used by the population theorem. Keep the exact radial continuum value, finite-matrix certificates, numerical path evidence, and nonlinear comparison gap as separate statuses.

**Tech Stack:** Python 3.11, NumPy, SciPy special functions only if already available, pytest, existing Chapter 5 WLC basis APIs.

## Global Constraints

- Use no fitted physical parameter and add no interaction mechanism.
- `A_(alpha,L)=diag[-l(l+1)/2]-(alpha^2/2)T_L` with `T_L=<phi_i|theta^2|phi_j>`.
- Use deterministic Gauss-Legendre quadrature and compare two prescribed orders.
- Do not require monotonic `kappa_R` or claim fixed finite scans prove a limit.
- Label `pi^2/6` only as the exact continuum radial harmonic result.
- Do not stage or revert unrelated dirty workspace files.

---

### Task 1: Exact finite harmonic-Galerkin certificate

**Files:**
- Create: `src/chromonic/chapter5_wlc_harmonic_galerkin_resolvent.py`
- Create: `tests/test_chapter5_wlc_harmonic_galerkin_resolvent.py`

**Interfaces:**
- Consumes: `even_legendre_wlc_basis(maximum_degree, quadrature_points)`.
- Produces:

  ```python
  evaluate_chapter5_wlc_harmonic_galerkin_resolvent(
      localization_parameter: float,
      maximum_degree: int,
      quadrature_points: int = 256,
  ) -> Chapter5WLCHarmonicGalerkinResolvent
  ```

- [x] Write RED tests for the exact continuum function returning
  `np.pi**2/6` with evidence label `continuum_harmonic_theorem`, and for the
  missing finite evaluator.
- [x] Write independent tests that project `theta^2` with a separate
  higher-order Gauss-Legendre calculation and compare the complete matrix.
- [x] Implement frozen result fields for `alpha`, `L`, source dimensions,
  generator, eigensystem, `g`, `p_d^2`, `kappa_R`, harmonic ratio, Parseval
  defect, symmetry defect, eigenpair residual, budgets, and status.
- [x] Build `T_L` from the existing basis values and quadrature weights,
  symmetrize the generator, call `np.linalg.eigh`, and compute

  ```text
  kappa_R=(g^2/p_d^2)sum_(i<d)p_i^2/(gamma_d-gamma_i)^2.
  ```

- [x] Require positive finite `alpha`, nonnegative even `L>=2`, integer
  quadrature order exceeding the basis dimension, positive top gap, nonzero
  dominant source projection, finite arrays, and closed matrix identities.
- [x] Test direct summation, source Parseval, eigenvector-sign invariance,
  read-only arrays, frozen result behavior, and invalid controls.
- [x] Run the focused tests, `py_compile`, and `git diff --check`.
- [x] Commit `feat: certify WLC harmonic Galerkin resolvent`.

### Task 2: Quadrature refinement and fail-closed evidence status

**Files:**
- Modify: `src/chromonic/chapter5_wlc_harmonic_galerkin_resolvent.py`
- Modify: `tests/test_chapter5_wlc_harmonic_galerkin_resolvent.py`

**Interfaces:**
- Produces:

  ```python
  compare_chapter5_wlc_harmonic_galerkin_quadrature(
      localization_parameter: float,
      maximum_degree: int,
      lower_quadrature_points: int,
      upper_quadrature_points: int,
      tolerance: float,
  ) -> Chapter5WLCHarmonicGalerkinQuadratureComparison
  ```

  and `chapter5_wlc_harmonic_galerkin_evidence_status(result) -> str`.

- [x] Write RED tests where a deliberately low quadrature order is unresolved
  and a sufficiently refined pair closes at an explicit absolute tolerance.
- [x] Implement a frozen comparison carrying matrix, gap, projection, and
  `kappa_R` differences; require every difference finite and below its own
  tolerance rather than one aggregate residual.
- [x] Write injected RED tests that alter stored bounds, arrays, dimensions,
  source status, and finite entries whose norms overflow.
- [x] Implement evidence rechecking that recomputes all derived identities and
  fails closed on nonfinite intermediate norms or tolerances.
- [x] Run focused tests plus population-resolvent tests and commit
  `fix: harden harmonic Galerkin resolvent evidence`.

### Task 3: Cutoff-path evaluator and truthful checker

**Files:**
- Modify: `src/chromonic/chapter5_wlc_harmonic_galerkin_resolvent.py`
- Create: `scripts/check_chapter5_wlc_harmonic_galerkin_resolvent.py`
- Modify: `tests/test_chapter5_wlc_harmonic_galerkin_resolvent.py`

**Interfaces:**
- Produces a path evaluator with

  ```python
  L(alpha,C)=2*ceil(C*sqrt(alpha)/2)
  ```

  and immutable rows labeled `finite_galerkin_certificate` or `path_evidence`.

- [x] Write RED tests for exact even-degree rounding, deterministic row order,
  fixed-`C` and growing-`C` path labels, and truthful smoke output containing
  `full_path_scan=SKIPPED/NOT RUN`.
- [x] Implement a modest authoritative grid chosen before seeing results:
  `alpha=(10,20,40,80,160,320)` and fixed `C=(2,3,4,6)`, plus
  `C(alpha)=sqrt(log(alpha))`.
- [x] Print `alpha C L g/(2alpha) p_d2 kappa_R harmonic_ratio` and quadrature
  status. Gate only source identities, quadrature refinement, exact row count,
  and finite certificates.
- [x] Add injected tests for truncated grids, reordered rows, failed local
  status, and false continuum-limit labels.
- [x] Run real smoke and full scans. Record whether fixed paths separate or
  coalesce without fitting an exponent or declaring convergence.
- [x] Commit `research: validate harmonic Galerkin resolvent paths`.

### Task 4: Theorem/evidence record and independent audit

**Files:**
- Create: `research_log/2026-07-14-chapter5-wlc-harmonic-galerkin-resolvent.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-population-resolvent-bound.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-main-theorem-package.md`
- Modify: this plan.

**Interfaces:**
- Consumes the continuum proof, finite certificates, and path table.
- Produces the next honest lemma for transfer to the nonlinear WLC generator.

- [ ] Document the exact radial proof, spherical Galerkin definition,
  quadrature semantics, full path table, and evidence labels.
- [ ] State explicitly whether the data support fixed-`C` path dependence and
  whether `C->infinity` appears necessary, without upgrading evidence to proof.
- [ ] Request read-only independent review of generator signs and factors,
  source normalization, `kappa_R`, quadrature provenance, path schedule, and
  claim boundary.
- [ ] Fix all Critical and Important findings, rerun affected tests, full path
  checker, `py_compile`, and `git diff --check`.
- [ ] Commit `research: close WLC harmonic Galerkin resolvent baseline`.
