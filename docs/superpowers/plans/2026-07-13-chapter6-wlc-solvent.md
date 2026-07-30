# Chapter 6 Explicit-Solvent WLC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and solve a finite-persistence, explicit-solvent WLC Helmholtz theory that bridges the Chapter 5 tail regularization and Chapter 6 hard-body solvent partitioning.

**Architecture:** A new module combines the tracked WLC matrix propagator with the tracked spherocylinder/hard-sphere geometry.  One common WLC segment field closes each phase; all chemical potentials, pressure, coexistence, and tail diagnostics come from the same Helmholtz ledger.

**Tech Stack:** Python 3, NumPy, pytest, `chapter5_wlc`, `chapter6_spherocylinder`.

## Global Constraints

- Do not modify or stage the untracked `chapter6_entropy.py`, `unified_free_energy.py`, or their tests.
- Do not add osmotic offsets, `k_N`, target-matching coefficients, or fitted molecular channels.
- Keep thin-tube end corrections explicitly separate from the controlled segmentwise angular term.
- Tail normalizability and finite nonlinear convergence are separate gates.
- Commit only files owned by this plan.

---

### Task 1: WLC-Solvent Single-Phase Closure

**Files:**
- Create: `src/chromonic/chapter6_wlc_solvent.py`
- Create: `tests/test_chapter6_wlc_solvent.py`

**Interfaces:**
- Produces `Chapter6WLCSolventPhaseState`, `Chapter6WLCSolventPhaseResidual`, `Chapter6WLCSolventPhaseRoot`, `evaluate_chapter6_wlc_solvent_phase_residual(...)`, and `solve_chapter6_wlc_solvent_phase(...)`.

- [x] Write failing tests for positive normalized segment ODFs, equation (1), molecular mass, aggregate count, and solvent chemical-potential closure.
- [x] Verify import failure.
- [x] Implement mass action (2), physical multiplier (3), solvent equation (4), and damped Newton.
- [x] Verify the isotropic zero-field root and an ordered finite-persistence root.
- [x] Verify fixed-field `l_p -> infinity` convergence to rigid Boltzmann ODFs.
- [x] Run focused plus Chapter 5 WLC and rigid Chapter 6 tests.
- [x] Commit with `feat: solve explicit-solvent WLC phases`.

### Task 2: Helmholtz Ledger, Derivatives, and Tail

**Files:**
- Modify: `src/chromonic/chapter6_wlc_solvent.py`
- Modify: `tests/test_chapter6_wlc_solvent.py`

**Interfaces:**
- Produces `Chapter6WLCSolventFreeEnergyState`, `Chapter6WLCSolventThermodynamicState`, `Chapter6WLCSolventTailDiagnostic`, `evaluate_chapter6_wlc_solvent_free_energy(...)`, `evaluate_chapter6_wlc_solvent_thermodynamics(...)`, and `diagnose_chapter6_wlc_solvent_tail(...)`.

- [x] Write failing component-identity and tail tests for equations (5)-(8).
- [x] Implement the on-shell WLC Helmholtz ledger and signed quadratic components.
- [x] Implement aggregate and solvent chemical potentials plus both pressure identities.
- [x] Compare aggregate derivatives after fixed-composition field re-minimization and solvent finite differences.
- [x] Verify `tau=mu_eff+zeta_max` independently from long-length partition slopes.
- [x] Run focused and adjacent thermodynamic tests.
- [x] Commit with `feat: add explicit-solvent WLC thermodynamics`.

### Task 3: I-N Coexistence and Lever Rules

**Files:**
- Modify: `src/chromonic/chapter6_wlc_solvent.py`
- Modify: `tests/test_chapter6_wlc_solvent.py`

- [x] Add isotropic multiplier-elimination and ordered-branch pressure residual.
- [x] Solve equation (9) with branch-preserving continuation.
- [x] Verify monomer, solvent, pressure, and both parent lever rules.
- [x] Require finite-persistence normalizable I and N tails.
- [x] Commit with `feat: solve explicit-solvent WLC coexistence`.

### Task 4: Refinement and Research Ledger

**Files:**
- Modify: `src/chromonic/chapter6_wlc_solvent.py`
- Modify: `tests/test_chapter6_wlc_solvent.py`
- Create: `scripts/check_chapter6_wlc_solvent_binodal.py`
- Create: `research_log/2026-07-13-chapter6-wlc-solvent-binodal.md`
- Modify: `docs/superpowers/plans/2026-07-13-chapter6-wlc-solvent.md`

- [x] Continue across solvent reservoir, persistence, modal cutoff, and length cutoff.
- [x] Report phase residual, thermodynamic residuals, tail exponent, terminal mass, solvent partitioning, order, and mean lengths.
- [x] Separate finite-root, tail, length, and modal verdicts.
- [x] Run checker, focused tests, full suite, and ownership audit.
- [x] Record exact evidence and complete the plan.

## Final Claim Gate

The allowed conclusion is a homogeneous uniaxial explicit-solvent WLC
second-virial closure with verified thermodynamics and normalizable refined
coexistence.  Finite-packing, electrostatic, biaxial, and microscopic-parameter
claims remain outside scope.
