# Chapter 6 WLC Low Tensor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the finite fixed-mass low-response derivative tensor and quantify the remaining outward proof allowance at the `L160,r=0.07` Sobolev target.

**Architecture:** A focused module perturbs interaction-energy coordinates, solves the scalar mass constraint at every perturbation, reuses the existing Schur-reduced susceptibility evaluator, and differentiates the symmetric whitened response. A checker evaluates all `L60` directions and composes the finite tensor norm with the already closed `L160` Sobolev target without promoting any continuum claim.

**Tech Stack:** Python 3.9+, NumPy, pytest, existing infinite-WLC, source-contraction, and source-Sobolev modules.

## Global Constraints

- Keep molecular density fixed at every tensor perturbation.
- Use interaction-energy coordinates, not raw field coefficients.
- Do not infer an outward bound from finite-difference step agreement.
- Keep all tensor, source, projection, and coercivity promotion flags false.
- Preserve unrelated dirty and untracked files.
- Commit only this package and push without opening a PR.

---

### Task 1: Test fixed-mass tensor identities

**Files:**
- Create: `tests/test_chapter6_wlc_low_tensor.py`

- [x] **Step 1: Add a failing reduced-direction test for mass residual, tensor shape, slice norm inequality, and permutation diagnostics.**
- [x] **Step 2: Add invalid-step, invalid-direction-count, and foreign-source tests.**
- [x] **Step 3: Run the focused test and verify module-import failure.**

### Task 2: Implement finite response tensor

**Files:**
- Create: `src/chromonic/chapter6_wlc_low_tensor.py`
- Test: `tests/test_chapter6_wlc_low_tensor.py`

- [x] **Step 1: Implement monotone scalar mass bisection at perturbed fields.**
- [x] **Step 2: Re-evaluate Schur-reduced whitened responses at fixed mass.**
- [x] **Step 3: Differentiate all selected energy-coordinate directions and record step schedules.**
- [x] **Step 4: Compute slice operator norms, Frobenius norms, Cauchy slice bound, permutation defect, and false claim flags.**
- [x] **Step 5: Run focused tests to green.**

### Task 3: Implement remainder target

**Files:**
- Modify: `src/chromonic/chapter6_wlc_low_tensor.py`
- Modify: `tests/test_chapter6_wlc_low_tensor.py`

- [x] **Step 1: Add a failing test for equation (3).**
- [x] **Step 2: Implement energy-radius, linear variation, and outward remainder allowance fields.**
- [x] **Step 3: Require every promotion flag to remain false and run focused tests.**

### Task 4: Add full diagnostic checker

**Files:**
- Create: `scripts/check_chapter6_wlc_low_tensor.py`
- Modify: `tests/test_chapter6_wlc_low_tensor.py`

- [x] **Step 1: Add a smoke checker over the first four directions.**
- [x] **Step 2: Evaluate all `L60` directions with three tensor steps.**
- [x] **Step 3: Compose with the authoritative `L160,r=0.07` Sobolev row and gate a positive remainder allowance.**
- [x] **Step 4: Reject every injected claim promotion.**

### Task 5: Record and verify

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-low-tensor.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-low-tensor.md`

- [x] **Step 1: Record slice norms, tensor norms, step spread, mass residual, and remainder target.**
- [x] **Step 2: Run focused and adjacent tests.**
- [x] **Step 3: Stage only package files, commit, and push.**
