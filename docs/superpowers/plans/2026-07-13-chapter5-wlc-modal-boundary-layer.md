# Chapter 5 WLC uniform modal boundary-layer implementation plan

**Goal:** Derive and verify the `L_req proportional to l_p^(2/5)` angular
cutoff law for the exact-length high-rigidity WLC binodal.

**Architecture:** Add a small analytic module that composes the verified rigid
localization amplitude with the spherical heat-kernel spectrum.  It computes
positive-term modal tails and a minimal even-degree certificate, then compares
that prediction with the existing exact-infinite continuation schedule.

**Tech stack:** Python 3.9+, standard-library Decimal, NumPy, pytest, existing
`chapter5_wlc_rigid_asymptotics` APIs.

## Constraints

- Do not modify dirty Chapter 5 residual/ODF files.
- Introduce no fitted cutoff prefactor.
- Keep exact finite-sum tails separate from their integral asymptote.
- Require minimality (`L` passes and `L-2` fails), not just a passing cutoff.
- Preserve the claim boundary between axisymmetric heat-kernel resolution and
  full-S2 convergence.
- Use TDD and commit only owned files.

### Task 1: Heat-kernel spectrum and exact tail

**Files:**
- Create: `src/chromonic/chapter5_wlc_modal_boundary_layer.py`
- Create: `tests/test_chapter5_wlc_modal_boundary_layer.py`

- [x] Write failing tests for `S_0`, the `S_2` order-defect expansion, positive
  exact tails, and strict tail decrease.
- [x] Implement validated boundary-layer state and heat-kernel coefficients.
- [x] Implement positive-term total and omitted norm sums with explicit
  convergence diagnostics.
- [x] Add invalid-control and extreme-alpha tests.
- [x] Run focused tests and commit `feat: derive WLC modal boundary layer`.

### Task 2: Minimal degree and asymptotic law

**Files:**
- Modify: `src/chromonic/chapter5_wlc_modal_boundary_layer.py`
- Modify: `tests/test_chapter5_wlc_modal_boundary_layer.py`

- [x] Write failing minimal-degree tests requiring an even passing degree and a
  failing previous degree.
- [x] Implement exact degree search and the continuous leading formula.
- [x] Prove numerically that the continuous degree divided by `l_p^(2/5)` is
  constant at fixed tolerance.
- [x] Test strict required-degree growth and the analytic prefactor from the
  existing rigid asymptote.
- [x] Commit `feat: certify WLC modal cutoff scaling`.

### Task 3: Existing continuation coverage

**Files:**
- Modify: `src/chromonic/chapter5_wlc_modal_boundary_layer.py`
- Modify: `tests/test_chapter5_wlc_modal_boundary_layer.py`
- Create: `scripts/check_chapter5_wlc_modal_boundary_layer.py`

- [x] Write a failing schedule-coverage test for the exact-infinite final modal
  degrees at `l_p=10..300`, squared-L2 `eta=1e-6` (`delta=1e-3`).
- [x] Implement schedule comparison with per-point required degree, safety
  ratio, achieved tail, and `covered`/`uncovered`/`unresolved` status.
- [x] Add a smoke/full checker whose skipped work is never reported as passed.
- [x] Run the full checker and record the analytic/numerical table.
- [x] Commit `research: validate WLC modal cutoff law`.

### Task 4: Research record and independent review

**Files:**
- Create: `research_log/2026-07-13-chapter5-wlc-modal-boundary-layer.md`
- Modify: `docs/superpowers/plans/2026-07-13-chapter5-wlc-modal-boundary-layer.md`

- [x] Document the heat-kernel derivation, exact tail, `2/5` law, schedule
  comparison, and noncommuting-limit interpretation.
- [x] Run `py_compile`, focused tests, adjacent rigid-asymptotic tests, checker,
  and `git diff --check`.
- [x] Request independent review of coefficient normalization, tail sum,
  minimality, scaling exponent, schedule independence, and claim wording.
- [x] Fix all critical/important findings.
- [x] Mark all checkboxes complete and commit
  `research: close WLC modal boundary-layer law`.
