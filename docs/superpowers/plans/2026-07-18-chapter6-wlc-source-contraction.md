# Chapter 6 WLC Source Contraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and validate the positive fixed-density susceptibility block reduction that turns the Chapter 6 low-source enclosure into a local contraction-ball problem.

**Architecture:** A focused source module eliminates the mass multiplier by a Schur complement, whitens the reduced response with the attractive interaction weights, and combines its finite low-block diagnostic with the already certified continuum high-block occupation cap. A fail-closed checker continues the authoritative ordered root through `L=120` and preserves every unresolved continuum claim as false.

**Tech Stack:** Python 3.9+, NumPy, pytest, existing Chapter 5 infinite-WLC and Chapter 6 continuum-occupation modules.

## Global Constraints

- Use the corrected stable Onsager spectrum already present on the branch.
- Do not add interval or scientific-computing dependencies.
- Do not promote finite-difference stability to an outward continuum certificate.
- Preserve unrelated dirty and untracked files.
- Commit only the files listed in this plan and push the branch without opening a PR.

---

### Task 1: Specify the reduced susceptibility interfaces

**Files:**
- Create: `docs/superpowers/specs/2026-07-18-chapter6-wlc-source-contraction-design.md`
- Create: `docs/superpowers/plans/2026-07-18-chapter6-wlc-source-contraction.md`

**Interfaces:**
- Consumes: continuum occupation and source-tail theorem interfaces.
- Produces: exact formulas, production controls, and claim boundaries used by all later tasks.

- [x] **Step 1: Record the fixed-density Schur complement and interaction whitening.**
- [x] **Step 2: Record the positive block theorem and tail-residual conversion.**
- [x] **Step 3: Fix the `L=60,80,100,120` production schedule and false claim flags.**

### Task 2: Add failing source-contraction tests

**Files:**
- Create: `tests/test_chapter6_wlc_source_contraction.py`

**Interfaces:**
- Consumes: the source-module API declared in the design.
- Produces: executable requirements for Schur reduction, whitening, block bounds, production diagnostics, and claim boundaries.

- [x] **Step 1: Write pure algebra tests for the Schur complement and positive block bound.**
- [x] **Step 2: Write production tests for the corrected `L60` source.**
- [x] **Step 3: Run the focused test and verify that it fails because the source module is absent.**

### Task 3: Implement the finite low-block reduction

**Files:**
- Create: `src/chromonic/chapter6_wlc_source_contraction.py`
- Test: `tests/test_chapter6_wlc_source_contraction.py`

**Interfaces:**
- Consumes: `Chapter5WLCInfinitePhaseRoot` and physical interaction controls.
- Produces: `Chapter6FixedDensitySusceptibilityBlock` and `evaluate_chapter6_fixed_density_susceptibility_block(...)`.

- [x] **Step 1: Validate root, controls, and central-difference schedule.**
- [x] **Step 2: Build every full Jacobian, eliminate the mass multiplier, and whiten the fixed-point response.**
- [x] **Step 3: Record step stability, symmetry, positivity, and a conservative finite center norm.**
- [x] **Step 4: Run the focused tests to green.**

### Task 4: Implement the low/high contraction budget

**Files:**
- Modify: `src/chromonic/chapter6_wlc_source_contraction.py`
- Test: `tests/test_chapter6_wlc_source_contraction.py`

**Interfaces:**
- Consumes: a finite low block, a continuum occupation bound/radius, and an exact source-tail bound at the same cutoff.
- Produces: `Chapter6SourceContractionBudget` and `evaluate_chapter6_source_contraction_budget(...)`.

- [x] **Step 1: Verify source identity and cutoff consistency across all inputs.**
- [x] **Step 2: Compute the positive-block cross bound and total center contraction.**
- [x] **Step 3: Compute the interaction-energy residual and candidate field-error radius.**
- [x] **Step 4: Keep all source and coercivity promotion flags false.**
- [x] **Step 5: Run the focused tests to green.**

### Task 5: Add the authoritative refinement checker

**Files:**
- Create: `scripts/check_chapter6_wlc_source_contraction.py`
- Modify: `tests/test_chapter6_wlc_source_contraction.py`

**Interfaces:**
- Consumes: corrected `L60` root, continuation solver, source contraction evaluators.
- Produces: smoke/full rows and fail-closed gates for `L=60,80,100,120`.

- [x] **Step 1: Continue the root without changing density or physical controls.**
- [x] **Step 2: Evaluate Barta/heat occupation bounds and radii at each cutoff.**
- [x] **Step 3: Gate formulas, monotone refinement trends, center contraction, and claim boundaries.**
- [x] **Step 4: Add injected row failures and run checker tests to green.**

### Task 6: Record and verify the theorem package

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-source-contraction.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-source-contraction.md`

**Interfaces:**
- Consumes: full checker output and adjacent regression results.
- Produces: derivation, numeric table, claim ledger, and next exact proof target.

- [x] **Step 1: Run the full checker and record the authoritative table.**
- [x] **Step 2: Run focused and adjacent Chapter 5/6 tests.**
- [x] **Step 3: Document why the positive contraction route supersedes generic Newton at this stage.**
- [x] **Step 4: Mark every completed plan checkbox, stage only package files, commit, and push.**

### Correction audit: full-field norm and multiplier

- [x] **Step 1: Add a regression for the full refinement schedule.**
- [x] **Step 2: Replace the high-tail embedding by the exact full interaction embedding.**
- [x] **Step 3: Include the fixed-mass multiplier shift in the occupation comparison.**
- [x] **Step 4: Require the production schedule to preserve the corrected universal-tail obstruction and every false promotion flag.**
- [x] **Step 5: Re-run adjacent tests, commit the correction package, and push the branch.**
