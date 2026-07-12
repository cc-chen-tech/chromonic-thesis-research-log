# Chapter 6 WLC-Solvent Rigid Asymptotics Plan

**Goal:** Derive and verify the high-persistence limit of the explicit-solvent
WLC binodal, separating universal exponents from solvent-renormalized
prefactors.

**Constraints:** Keep `U=0`; do not fit exponents to the existing finite grid;
do not modify or stage unrelated Chapter 5 residual or untracked unified-free-
energy files.

## Task 1: Isotropic limiting root

- [ ] Add failing tests for equations (1)-(4) and physical-domain validation.
- [ ] Implement a damped three-variable root in a new asymptotic module.
- [ ] Verify the independent virial pressure identity.

## Task 2: Nematic prefactors and correction hierarchy

- [ ] Add failing tests for equations (5)-(14).
- [ ] Implement the solvent-renormalized rigid-boundary-layer prefactors.
- [ ] Verify mass, pressure, solvent-expulsion, and correction-power balances.
- [ ] Record fixed `U>0` as an asymptotically relevant perturbation.

## Task 3: Nonlinear-binodal comparison

- [ ] Build a reproduction script using existing Chapter 6 WLC-solvent roots.
- [ ] Compare scaled observables with derived constants without regression.
- [ ] Distinguish preasymptotic disagreement from failed thermodynamic roots.

## Task 4: Evidence and delivery

- [ ] Write the research ledger with equations, generated values, and claim
  boundaries.
- [ ] Run focused, adjacent, and full verification plus ownership audit.
- [ ] Commit only files owned by this plan.
