# Chapter 6 Schur Source Slaving Implementation Plan

**Goal:** Convert the projected high-mode source residual into a quantitative
two-block Schur correction, and state exactly which ballwise low-mode response
bound is still needed before the Chapter 6 continuum source can be enclosed.

**Architecture:** Add a pure positive-block theorem module with no WLC solver
dependency. A bounded checker consumes the already audited Chapter 6 Sobolev
source constants, compares the Schur correction with the older one-block
estimate, and derives the largest admissible uniform low-block response on the
existing working ball. The checker remains fail-closed for every continuum,
nonzero-high-base, full-sphere, and coercivity claim.

**Tech Stack:** Python 3.12, NumPy, pytest, existing Chapter 6 source-Sobolev
checker constants.

## Constraints

- Base on frozen PR #24 head
  `327ab1e15a97f886ad61a7901f300f5020a6293d`.
- Do not modify PR #24 or any P2468/P10/P12 certificate artifact.
- Do not start P14/P16 or any new angular grid.
- Do not treat center response values as uniform ball bounds.
- Keep `nonzero_p10_base`, `nonzero_p12_plus_base`, `continuum_source`,
  `continuum_coercivity`, and `full_sphere` false.

### Task 1: Red tests for the Schur theorem

- [x] Add exact two-block inverse and pure-high-residual tests.
- [x] Add PSD cross-bound and working-radius threshold tests.
- [x] Add invalid scalar, singular margin, and claim-promotion tests.
- [x] Confirm the tests fail because the theorem module is absent.

### Task 2: Implement the pure theorem module

- [x] Validate all scalar inputs fail-closed.
- [x] Compute the positive-block spectral radius and Schur determinant.
- [x] Compute the minimal componentwise invariant correction.
- [x] Derive the PSD working-ball low-block ceiling analytically.
- [x] Keep broad physical claims false in the result ledger.
- [x] Rerun focused theorem tests.

### Task 3: Add the bounded source-slaving checker

- [x] Add smoke constants and a full path through the existing Sobolev row.
- [x] Report center Schur improvement and the uniform low-block target.
- [x] Reject center diagnostics presented as a ballwise certificate.
- [x] Reject every broad-claim promotion.
- [x] Rerun focused checker tests.

### Task 4: Freeze and verify

- [x] Add a research log with theorem, numerical values, and claim boundary.
- [x] Run focused tests, related Chapter 6 regressions, checker replay, and
  `git diff --check`.
- [ ] Commit and push the isolated branch.
- [ ] Open one bounded draft PR stacked on frozen PR #24.
