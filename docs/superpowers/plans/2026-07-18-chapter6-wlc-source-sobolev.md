# Chapter 6 WLC Source Sobolev Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and validate the source-specific WLC gradient and `L^-5` interaction-tail theorem used by the corrected Chapter 6 contraction budget.

**Architecture:** A focused source module consumes the already closed Barta/heat occupation object, derives one global semigroup gradient envelope, sums every annealed aggregate length analytically, and converts the normalized `H1` bound into an interaction-energy tail. A fail-closed checker evaluates the authoritative ordered branch through `L=200` without promoting the low projection or continuum source.

**Tech Stack:** Python 3.9+, NumPy, pytest, existing Chapter 5 infinite-WLC and Chapter 6 occupation/source-contraction modules.

## Global Constraints

- Use only the authoritative corrected ordered branch and existing physical controls.
- Do not add interval or scientific-computing dependencies.
- Do not replace the analytic geometric sum by a length cutoff.
- Do not treat finite-difference low-block derivatives as outward bounds.
- Keep every source/coercivity promotion flag false.
- Preserve unrelated dirty and untracked files.
- Commit only this package and push the branch without opening a PR.

---

### Task 1: Add failing gradient-envelope tests

**Files:**
- Create: `tests/test_chapter6_wlc_source_sobolev.py`

**Interfaces:**
- Consumes: authoritative `L60` root and its zero-shift continuum occupation bound.
- Produces: executable formulas for `V,W,G_a,D,z,r` and normalized source-gradient bounds.

- [x] **Step 1: Test equations (1)-(7) at `a=0.6`, including the exact geometric identity `sum n r^n=r/(1-r)^2`.**
- [x] **Step 2: Test source identity, zero-shift occupation, positive smoothing time, and closed-reference validation.**
- [x] **Step 3: Run the focused test and verify failure because `chapter6_wlc_source_sobolev` is absent.**

### Task 2: Implement the gradient envelope

**Files:**
- Create: `src/chromonic/chapter6_wlc_source_sobolev.py`
- Test: `tests/test_chapter6_wlc_source_sobolev.py`

**Interfaces:**
- Produces: `evaluate_chapter6_wlc_gradient_envelope(root, reference_occupation, smoothing_time=0.6)` returning `Chapter6WLCGradientEnvelope`.

- [x] **Step 1: Add scalar validators and immutable result fields.**
- [x] **Step 2: Compute the exact short-time maximizer and equations (3)-(4).**
- [x] **Step 3: Recover `z,C,tau`, evaluate equations (6)-(7), and keep diagnostics finite and positive.**
- [x] **Step 4: Run focused tests to green.**

### Task 3: Implement the Sobolev interaction tail

**Files:**
- Modify: `src/chromonic/chapter6_wlc_source_sobolev.py`
- Modify: `tests/test_chapter6_wlc_source_sobolev.py`

**Interfaces:**
- Produces: `chapter6_wlc_h1_interaction_ratio(maximum_degree, molecular_density, angular_excluded_scale)` and `evaluate_chapter6_wlc_sobolev_source_tail(envelope, maximum_degree, angular_excluded_scale)`.

- [x] **Step 1: Add a failing recurrence test for strict decrease of `(-kappa_l)/[l(l+1)]`.**
- [x] **Step 2: Add a failing production test for equations (8)-(9), `L^-5` squared-tail scaling, and immutable false promotion flags.**
- [x] **Step 3: Implement the first-omitted ratio and Sobolev residual formulas.**
- [x] **Step 4: Run focused tests to green.**

### Task 4: Add the corrected candidate budget

**Files:**
- Modify: `src/chromonic/chapter6_wlc_source_sobolev.py`
- Modify: `tests/test_chapter6_wlc_source_sobolev.py`

**Interfaces:**
- Consumes: one Sobolev tail, finite center susceptibility, continuum center occupation, and occupation radius.
- Produces: `evaluate_chapter6_wlc_sobolev_contraction_budget(...)` returning `Chapter6WLCSobolevContractionBudget` with equation (10).

- [x] **Step 1: Add failing identity tests for energy, field, multiplier, and total-generator errors.**
- [x] **Step 2: Require source/cutoff/control identity across every input.**
- [x] **Step 3: Implement the corrected budget and retain all promotion flags as false.**
- [x] **Step 4: Run focused tests to green.**

### Task 5: Add the authoritative refinement checker

**Files:**
- Create: `scripts/check_chapter6_wlc_source_sobolev.py`
- Modify: `tests/test_chapter6_wlc_source_sobolev.py`

**Interfaces:**
- Consumes: corrected roots at `L=80,120,160,200` and all source-Sobolev evaluators.
- Produces: smoke/full fail-closed rows, monotone residual gates, and finite low-block target diagnostics.

- [x] **Step 1: Add a failing smoke-checker test and claim-promotion injection.**
- [x] **Step 2: Reuse the authoritative continuation without changing density or physical controls.**
- [x] **Step 3: Gate semigroup identities, `L^-5` ratio decay, corrected candidate errors, and false claim flags.**
- [x] **Step 4: Run smoke/full checkers and focused tests to green.**

### Task 6: Record and verify the package

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-source-sobolev.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-source-sobolev.md`

**Interfaces:**
- Consumes: full checker output and adjacent regression output.
- Produces: derivation, authoritative table, claim ledger, and the exact outward tensor remainder target.

- [x] **Step 1: Record the full `L=80,120,160,200` table without fitted exponents.**
- [x] **Step 2: Run focused and adjacent Chapter 5/6 tests.**
- [x] **Step 3: Verify every continuum promotion flag remains false.**
- [x] **Step 4: Stage only package files, commit, and push the branch.**
