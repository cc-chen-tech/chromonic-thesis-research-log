# Chapter 6 WLC Arb P2 Segment Tube Plan

**Goal:** Enclose the fixed-mass fourth response on the complete P2 energy
segment and charge its supremum against the outward tensor budget.

## Tasks

- [x] Add a parameter-cell result with coordinate, multiplier-domain, Newton,
  susceptibility, derivative-residual, fourth-response, and claim gates.
- [x] Implement `N(T,X)` with finite Arb recurrence and all-length tails.
- [x] Recursively enclose `lambda_1,...,lambda_4` over each cell.
- [x] Enclose the Legendre-transformed fourth response over each cell.
- [x] Cover `[-r_E,r_E]` by adjacent cells with no gaps.
- [x] Require every Newton image to be strictly interior and every mass
  derivative residual to contain zero.
- [x] Compare the maximum polarized charge with `28.3361150295`.
- [x] Add scalar, single-cell, full-tube, failure-gate, checker, and claim-boundary
  tests.
- [x] Run Flint/base/adjacent validation and record the exact tube result.
- [x] Commit and push exact files only.
