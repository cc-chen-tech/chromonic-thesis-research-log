# Chapter 5 Rigid-Limit WLC Fractionation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Derive and verify the singular high-persistence scaling of annealed-WLC length fractionation.

**Architecture:** A small analytic module composes the existing rigid-binodal asymptote with the exact tail-ratio law.  A reproduction script independently regenerates the degree-28 length-continuation endpoints and compares their trends with the asymptotic predictions.

**Tech Stack:** Python 3, NumPy, pytest, existing rigid-asymptotic, WLC refinement, and finite-fractionation modules.

## Global Constraints

- Do not fit exponents or prefactors to the three finite-persistence endpoints.
- Require absolute tail normalizability separately from relative enrichment.
- Preserve the modal-cutoff convergence blocker.
- Commit only files owned by this plan.

---

### Task 1: Analytic Rigid-Fractionation Scaling

**Files:**
- Create: `src/chromonic/chapter5_wlc_rigid_fractionation.py`
- Create: `tests/test_chapter5_wlc_rigid_fractionation.py`

- [ ] Write failing tests for equations (1)-(5).
- [ ] Verify import failure.
- [ ] Implement `Chapter5WLCRigidFractionationScaling` and its evaluator.
- [ ] Verify exact powers, logarithmic coefficient, positivity, and vanishing crossover-to-mean ratio.
- [ ] Run adjacent rigid-asymptotic and fractionation tests.
- [ ] Commit with `feat: derive rigid-limit WLC fractionation scaling`.

### Task 2: Finite-Persistence Reproduction

**Files:**
- Create: `scripts/check_chapter5_wlc_rigid_fractionation.py`
- Create: `research_log/2026-07-13-chapter5-wlc-rigid-fractionation.md`
- Modify: `docs/superpowers/plans/2026-07-13-chapter5-wlc-rigid-fractionation.md`

- [ ] Regenerate degree-28 endpoints through `Lmax=20,40,80,160` continuation.
- [ ] Evaluate exact finite-amplitude fractionation at each `Lmax=160` endpoint.
- [ ] Compare mean ratios, tail exponents, and crossover classes with the asymptotic laws.
- [ ] Record the derivation, generated values, and claim boundary.
- [ ] Run checker and focused tests.
- [ ] Commit reproduction evidence.
- [ ] Record full-suite evidence and complete the plan.

## Final Claim Gate

The allowed conclusion is equations (1)-(5) plus finite-persistence trend
agreement.  A uniform error bound and infinite-modal convergence remain open.
