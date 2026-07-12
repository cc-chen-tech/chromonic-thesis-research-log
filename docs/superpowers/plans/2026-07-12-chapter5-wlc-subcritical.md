# Chapter 5 WLC Subcritical-Bifurcation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Derive and verify the exact quadratic amplitude equation that fixes the direction of the annealed-WLC `P2` branch.

**Architecture:** A focused module evaluates the third ordered WLC integral, the infinite geometric cubic residual coefficient, and the gain derivative at the analytic spinodal. Exact propagator and full-residual derivatives are independent checks.

**Tech Stack:** Python 3, NumPy, pytest, existing WLC propagator, residual, and bifurcation modules.

## Global Constraints

- Do not identify the isotropic spinodal with the binodal.
- Do not infer a weak coexistence law when the cubic invariant is nonzero.
- Use exact geometric sums and Gaunt coefficients, not fitted derivatives.
- Commit only owned files.

---

### Task 1: Cubic WLC Partition and Residual Coefficient

**Files:**
- Create: `src/chromonic/chapter5_wlc_subcritical.py`
- Create: `tests/test_chapter5_wlc_subcritical.py`

**Interfaces:**
- Produces `wlc_third_order_time_integral`, `Chapter5WLCSubcriticalState`, and `evaluate_chapter5_wlc_subcritical_spinodal`.

- [ ] Write tests for `T_111`, the exact third partition derivative, and the full residual second derivative.
- [ ] Run tests and verify import failure.
- [ ] Implement equations (1)-(5), including analytic `dg/drho`.
- [ ] Run focused and adjacent tests.
- [ ] Commit with `feat: derive WLC subcritical amplitude law`.

---

### Task 2: Reproduction Script and Research Ledger

**Files:**
- Create: `scripts/check_chapter5_wlc_subcritical.py`
- Create: `research_log/2026-07-12-chapter5-wlc-subcritical.md`

- [ ] Print `rho_c`, `B`, `g'`, field slope, order slope, and derivative errors for `l_p=3,10,30,100`.
- [ ] Require `B>0`, `g'>0`, negative prolate field below the spinodal, and derivative errors below their test gates.
- [ ] Record the subcriticality proof and explain why generic weak coexistence is unavailable.
- [ ] Run the checker and commit with `research: prove WLC subcritical bifurcation`.

---

### Task 3: Full Regression and Ownership Audit

**Files:**
- Modify: `docs/superpowers/plans/2026-07-12-chapter5-wlc-subcritical.md`

- [ ] Run `PYTHONPATH=src:. pytest -q -W error::RuntimeWarning`.
- [ ] Verify the known residual failure is outside `main...HEAD` ownership.
- [ ] Mark all steps complete and commit the plan evidence.

## Final Claim Gate

The allowed conclusion is that the generic prolate WLC branch is subcritical
because its exact cubic invariant is nonzero.  This rules out a controlled
weak-spinodal binodal but does not replace the finite-amplitude coexistence
solver.
