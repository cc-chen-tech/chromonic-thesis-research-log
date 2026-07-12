# Chapter 6 WLC Mean-Field Branch Stability Plan

**Goal:** Classify the subcritical mean-field amplitude roots and close their
leading chemical-potential and tail asymptotics.

## Task 1: Local stability

- [x] Add failing tests for pressure slope and inverse compressibility.
- [x] Implement root-resolved branch diagnostics.
- [x] Verify stable lower, unstable upper, and marginal double roots.

## Task 2: Root-dependent tail

- [x] Add failing tests for `A(R)`, `M(R)`, `B(R)`, order, and tail balances.
- [x] Implement finite-persistence branch scaling.
- [x] Derive and verify the physical monomer chemical-potential coefficient.

## Task 3: Nonlinear comparison

- [x] Extend the full WLC checker with branch labels and chemical potentials.
- [x] Compare subcritical finite roots to the stable asymptotic branch.
- [x] Keep the supercritical branch-loss result separate from local stability.

## Task 4: Evidence

- [ ] Write the research ledger and update the mean-field claim boundary.
- [ ] Run focused, adjacent, and full tests plus ownership audit.
- [ ] Commit only owned files.
