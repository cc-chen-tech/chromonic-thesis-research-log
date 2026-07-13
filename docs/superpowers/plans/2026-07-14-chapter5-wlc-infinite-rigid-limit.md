# Chapter 5 Exact-Infinite WLC Rigid-Limit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Validate the singular high-persistence WLC binodal powers using exact aggregate-length closure and independently refined angular modes.

**Architecture:** Add a focused continuation/diagnostic module above the existing exact-infinite coexistence solver. Re-solve each persistence/modal point, compare paired modal endpoints, and evaluate effective powers against the already derived boundary-layer theory without fitting exponents or prefactors.

**Tech Stack:** Python, NumPy, pytest, existing exact-infinite WLC solver and rigid asymptotic formulas.

## Global Constraints

- Baseline controls are exactly `U=0`, `beta=1`, `J=0`, `d=1` in the reproduction.
- No aggregate-length cutoff is permitted in the new API.
- No fitted exponent, prefactor, pressure, or multiplier correction.
- Every modal point must re-solve phase and coexistence equations.
- Select the low-density isotropic-to-nematic crossing.
- Do not modify unrelated dirty residual, ODF, or linear-stability files.

---

### Task 1: Exact-infinite persistence/modal continuation

**Files:**
- Create: `src/chromonic/chapter5_wlc_infinite_rigid.py`
- Create: `tests/test_chapter5_wlc_infinite_rigid.py`

**Interfaces:**
- Consumes: `solve_chapter5_wlc_infinite_coexistence`, `even_legendre_wlc_basis`, and a raw initial coexistence seed.
- Produces: `Chapter5WLCInfiniteRigidPoint`, `Chapter5WLCInfiniteRigidRefinement`, and `continue_chapter5_wlc_infinite_rigid_refinement(...)`.

- [x] Write failing tests for an increasing persistence schedule with two nondecreasing even modal degrees per target.
- [x] Require every point to close phase/coexistence residuals, preserve both negative tails, and report the physical I-to-N crossing.
- [x] Add invalid-schedule tests for decreasing persistence, decreasing/odd modal degree, missing modal pairs, and a nonzero mean-field strength.
- [x] Implement field prolongation by coefficient preservation and zero padding, then re-solve every scheduled point.
- [x] Compute each target's largest paired relative change across `rho_I,rho_N,<n>_N,delta,1-S_N` and set `modal_cutoff_converged` only when every change is below the requested threshold.
- [x] Run focused tests and commit the continuation layer.

### Task 2: Effective powers and asymptotic diagnostics

**Files:**
- Modify: `src/chromonic/chapter5_wlc_infinite_rigid.py`
- Modify: `tests/test_chapter5_wlc_infinite_rigid.py`

**Interfaces:**
- Consumes: a converged `Chapter5WLCInfiniteRigidRefinement`.
- Produces: `Chapter5WLCInfiniteRigidEffectivePowers` and `evaluate_chapter5_wlc_infinite_rigid_effective_powers(...)`.

- [x] Write failing tests for the exact logarithmic effective-power definition on the `(30,100)` and `(100,300)` windows.
- [x] Record density, mean-length, tail-gap, and order-defect powers plus their deviations from `(1/5,1/2,-1/2,-4/5)`.
- [x] Record the four scaled combinations and `delta<n>_N` at each final-modal endpoint.
- [x] Require high-window bounds from design equation (5) and monotone improvement of the first three exponent deviations.
- [x] Keep `delta<n>_N` and all prefactor mismatches diagnostic-only; classify nonapproach as `prefactors_preasymptotic` rather than fitting a correction.
- [x] Run focused and adjacent rigid-asymptotic tests; commit the diagnostics.

### Task 3: Reproduction and research record

**Files:**
- Create: `scripts/check_chapter5_wlc_infinite_rigid_limit.py`
- Create: `research_log/2026-07-14-chapter5-wlc-infinite-rigid-limit.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-infinite-rigid-limit.md`

**Interfaces:**
- Consumes: continuation and effective-power APIs.
- Produces: one reproducible endpoint/modal/power table and a bounded physical conclusion.

- [x] Generate the complete design schedule through `l_p=300` from a finite `l_p=10` seed, then use only exact-infinite roots in the analysis.
- [x] Print every modal pair, modal error, scaled combination, asymptotic prediction, and both power windows.
- [x] Write the derivation, evidence, prefactor discrepancy, pointwise/nonuniform regularization conclusion, and claim boundary.
- [x] Run the reproduction and focused/adjacent tests.

### Task 4: Review, full verification, and commit

**Files:**
- Modify only owned files from Tasks 1-3 if review finds issues.

- [x] Obtain independent review of continuation seed independence, modal-pair gate, effective powers, and claim boundaries.
- [x] Run `PYTHONPATH=src:. pytest -q` and distinguish unrelated dirty-worktree failures.
- [x] Run `git diff --check`, compile the new module/script, audit staged paths against the owned file list, and commit only owned files.
