# Chapter 5 Seven-Gate Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:subagent-driven-development` (recommended) or
> `superpowers:executing-plans` to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the seven declared gates for the fixed axisymmetric,
annealed-length Chapter 5 WLC--Onsager isotropic--nematic binodal without
promoting numerical evidence into a theorem.

**Architecture:** Keep aggregate length exact through the existing spectral
resolvent. Add a fixed-parent view as an exact block reduction of the existing
endpoint continuation. Upgrade angular and local-uniqueness evidence in two
stages: first deterministic finite-modal bounds, then Arb/interval enclosures
with fail-closed coverage.

**Tech Stack:** Python 3.11, NumPy 2.0.2, pytest, python-flint/Arb, Markdown,
CSV, deterministic SVG generation.

## Global Constraints

- The scientific model is homogeneous, apolar, axisymmetric WLC--Onsager with
  annealed aggregate length and only isotropic/nematic coexistence.
- The baseline controls remain `beta=1`, `J=0`, `d=1`, and `U=0`.
- Salt, solvent, counterions, crowding, fitted phase offsets, and
  phase-selective tail penalties remain outside this Chapter 5 closure.
- Aggregate length is summed over every integer `n>=1`; no finite `n_max`
  result may be called the production binodal.
- Parent control contributes one conserved molecular-density equation.
  Aggregate lengths are not treated as quenched independent species.
- Every production checker runs under `PYTHONWARNINGS=error` and fails closed
  when a required interval enclosure is absent.
- A finite-modal convergence table is not a continuum angular theorem.
- Pointwise nonsingular numerical Jacobians are not interval-Newton existence
  or uniqueness certificates.
- The PR remains draft until all seven gates and the latest full suite pass.

---

### Task 1: Standalone model-boundary contract

**Files:**
- Create: `paper/chapter5-minimal/model-boundary.md`
- Create: `tests/test_chapter5_model_boundary.py`
- Modify: `paper/chapter5-minimal/README.md`
- Modify: `paper/chapter5-minimal/claim-ledger.md`

**Interfaces:**
- Consumes: the fixed-model statements in manuscript section 2.
- Produces: one independently readable model-scope artifact with explicit
  included/excluded physics, controls, conserved quantities, phases, and claim
  limits.

- [ ] Write a failing test requiring the exact baseline controls, annealed
  length, isotropic/nematic binodal target, homogeneous axisymmetry, and every
  excluded mechanism.
- [ ] Run `pytest -q tests/test_chapter5_model_boundary.py` and verify the
  missing-file failure.
- [ ] Add the one-page model-boundary document and link it from the README and
  claim ledger.
- [ ] Re-run the focused test and `git diff --check`.
- [ ] Commit as `docs(chapter5): freeze seven-gate model boundary`.

### Task 2: Fixed-parent branch object

**Files:**
- Create: `src/chromonic/chapter5_wlc_parent_branch.py`
- Create: `tests/test_chapter5_wlc_parent_branch.py`
- Modify: `scripts/check_chapter5_wlc_infinite_fractionation.py`

**Interfaces:**
- Consumes:
  `evaluate_chapter5_wlc_infinite_parent_residual(root, rho_0, phi_N)` and
  `Chapter5WLCInfiniteRigidRefinement`.
- Produces:
  `Chapter5WLCInfiniteParentBranchPoint`,
  `Chapter5WLCInfiniteParentBranch`, and
  `evaluate_chapter5_wlc_infinite_parent_branch(...)`.

- [ ] Write failing tests for a fixed `rho_0=2.0` branch, one final angular
  point per persistence length, exact lever reconstruction, phase fractions
  strictly inside `(0,1)`, positive tail gaps, physical pressure crossings,
  and rejection when the parent leaves any tie line.
- [ ] Run the focused tests and verify the missing-interface failure.
- [ ] Implement the minimal branch evaluator as an exact Schur reduction of
  the endpoint roots; do not re-solve or fit endpoints with the parent.
- [ ] Extend the authoritative fractionation checker with the fixed-parent
  table and `parent_branch_closed=true`.
- [ ] Re-run focused tests under warnings-as-errors.
- [ ] Commit as `feat(chapter5): close fixed-parent binodal branch`.

### Task 3: Deterministic parent-branch artifact

**Files:**
- Create: `paper/chapter5-minimal/data/parent-branch.csv`
- Modify: `scripts/build_chapter5_minimal_paper.py`
- Modify: `tests/test_chapter5_minimal_paper.py`
- Modify: `paper/chapter5-minimal/manuscript.md`
- Modify: `paper/chapter5-minimal/README.md`
- Modify: `paper/chapter5-minimal/claim-ledger.md`

**Interfaces:**
- Consumes: the fixed-parent table printed by the fractionation checker.
- Produces: deterministic CSV columns for `l_p`, final angular degree,
  `rho_0`, `rho_I`, `rho_N`, `phi_I`, `phi_N`, order, mean lengths, tail gaps,
  internal residual, multiplier residual, pressure residual, lever residual,
  unified residual, modal error, and transition direction.

- [ ] Write failing parser, schema, deterministic-build, and claim-boundary
  tests.
- [ ] Run the focused builder tests and verify RED.
- [ ] Implement parser and artifact generation without a second continuation.
- [ ] Regenerate artifacts and run `build_chapter5_minimal_paper.py --check`.
- [ ] Commit as `paper(chapter5): publish fixed-parent branch evidence`.

### Task 4: Rigorous angular truncation bound at the baseline point

**Files:**
- Create: `src/chromonic/chapter5_wlc_angular_error_certificate.py`
- Create: `tests/test_chapter5_wlc_angular_error_certificate.py`
- Create: `scripts/check_chapter5_wlc_angular_error_certificate.py`
- Create: `research_log/2026-07-25-chapter5-wlc-angular-error-certificate.md`

**Interfaces:**
- Consumes: the exact even-Legendre Onsager spectrum, axisymmetric WLC heat
  smoothing, paired modal roots, the complete axisymmetric coexistence
  Jacobian, and Arb finite-block arithmetic.
- Produces: `Chapter5WLCAngularErrorCertificate` with independent stationary
  source-tail, Jacobian-tail, root-displacement, and observable-error
  enclosures for the axisymmetric binodal.

- [ ] Write synthetic positive and fail-closed tests for missing enclosures.
- [ ] Prove or refute the declared baseline a-posteriori contraction/radii
  inequality in the even-Legendre tail; a reproducible loss of invertibility
  is an acceptable terminal result.
- [ ] Run the authoritative checker under warnings-as-errors.
- [ ] Record only the certified conclusion and commit.

### Task 5: Interval Newton at `l_p=10`

**Files:**
- Create: `src/chromonic/chapter5_wlc_interval_root.py`
- Create: `tests/test_chapter5_wlc_interval_root.py`
- Create: `scripts/check_chapter5_wlc_interval_root.py`
- Create: `research_log/2026-07-25-chapter5-wlc-interval-root.md`

**Interfaces:**
- Consumes: the full square coexistence residual and the certified finite
  angular basis from Task 4.
- Produces: an Arb interval box, Krawczyk/interval-Newton inclusion flag,
  uniqueness radius, residual enclosure, Jacobian inverse bound, and tail-gap
  lower bound.

- [ ] Write synthetic simple-root, repeated-root, and unresolved-box tests.
- [ ] Add Arb interval extensions for spectral population, phase residual,
  multiplier equality, and pressure equality.
- [ ] Certify one baseline root or fail closed with an explicit missing
  enclosure.
- [ ] Commit the checker, record, and claim-ledger boundary.

### Task 6: Certified local atlas on `10<=l_p<=300`

**Files:**
- Modify: `src/chromonic/chapter5_wlc_branch_certificates.py`
- Modify: `tests/test_chapter5_wlc_branch_certificates.py`
- Modify: `scripts/check_chapter5_wlc_branch_certificates.py`
- Modify: `research_log/2026-07-18-chapter5-wlc-branch-certificates.md`

**Interfaces:**
- Consumes: Task 5 interval root and parameter-Jacobian enclosures.
- Produces: overlapping quantitative IFT neighborhoods with no unexplained
  gaps, or an explicit certified stopping point.

- [ ] Write tests requiring verified radii rather than chosen geometric
  half-widths.
- [ ] Adaptively subdivide `log(l_p)` and certify every overlap.
- [ ] Record the first uncovered interval and fail closed if coverage cannot
  be completed.
- [ ] Commit the certified atlas result.

### Task 7: Low-to-middle theorem and release audit

**Files:**
- Modify: `paper/chapter5-minimal/manuscript.md`
- Modify: `paper/chapter5-minimal/claim-ledger.md`
- Modify: `paper/chapter5-minimal/README.md`
- Modify: `scripts/build_chapter5_minimal_paper.py`

**Interfaces:**
- Consumes: Tasks 1--6.
- Produces: the strongest theorem supported by the certified interval and
  angular domains, with parent branch, fractionation, and error bounds.

- [ ] State the exact certified persistence interval and angular scope.
- [ ] Preserve explicit exclusions for disconnected branches, spatially
  modulated phases, and material calibration unless independently certified.
- [ ] Run all authoritative checkers and deterministic artifact generation.
- [ ] Run the latest complete `pytest -q` under `PYTHONWARNINGS=error`.
- [ ] Perform a requirement-by-requirement audit of all seven gates.
- [ ] Update the draft PR and mark it ready only if every required flag is
  positive and the worktree is clean.
