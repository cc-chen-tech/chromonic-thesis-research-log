# Chapter 6 L60-L200 Low-Tensor Transport Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify, or fail closed with a reproducible deficit, the fixed-mass `P2468` low-response transport from the finite `L60` source calculation to the same source represented in the larger axisymmetric angular space.

**Architecture:** A three-block marked semigroup majorant encloses every path that leaves the `P0-P60` projection. Existing immutable `P2468` cell data supply neighborhood and multiplier bounds; an all-length marked aggregate/mass jet plus the fixed-mass Schur majorant converts the departure contribution into `C2/C3/C4` charges that are composed with the frozen slice-response theorem.

**Tech Stack:** Python 3.12, NumPy, python-flint/Arb, pytest, existing Chapter 6 block-jet, projection-exterior, multiplier-Schur, and artifact APIs.

## Global Constraints

- Keep PR #30 and SHA `863fba8f6c072d6d5c88586aea54f55902471be6` unchanged.
- Reuse the existing 478-leaf/depth-5 artifacts by immutable replay; do not start a new high-mode grid.
- Use exact source or bounds keys and reject duplicate, failed, foreign, or missing records.
- Keep `nonzero_p10_base`, `nonzero_p12_plus_base`, `continuum_source`, `continuum_coercivity`, and `full_sphere` false.
- Do not set `uniform_l200_low_block` unless every outward transport and final-budget gate closes.
- Preserve all unrelated worktrees, checkpoints, processes, and untracked files.

---

### Task 1: Artifact and source identity audit

**Files:**
- Create: `tests/test_chapter6_wlc_l60_l200_low_tensor_transport.py`
- Create: `src/chromonic/chapter6_wlc_l60_l200_low_tensor_transport.py`

**Interfaces:**
- Consumes: the depth-5 artifact row, authoritative `L60` root, and refined `L200` root.
- Produces: `Chapter6WLCL60L200SourceIdentity` and `evaluate_chapter6_wlc_l60_l200_source_identity(...)`.

- [x] **Step 1: Write failing tests for exact density, multiplier, low-field identity, zero `P62+` field tail, and source mismatch rejection.**
- [x] **Step 2: Implement immutable source-identity diagnostics with explicit tolerances and false broad-claim flags.**
- [x] **Step 3: Test depth-5 SHA, certificate ID, unique-key count, failed-record count, and retained-leaf count.**
- [x] **Step 4: Run the focused tests and commit the identity/audit unit.**

### Task 2: Low-direction three-block envelope

**Files:**
- Modify: `src/chromonic/chapter6_wlc_l60_l200_low_tensor_transport.py`
- Modify: `tests/test_chapter6_wlc_l60_l200_low_tensor_transport.py`

**Interfaces:**
- Produces: `Chapter6WLCLowDirectionBlockEnvelope` and `evaluate_chapter6_wlc_low_direction_block_envelope(...)`.

- [x] **Step 1: Write failing tests that sampled normalized `P2468` direction blocks lie below the Cauchy-Frobenius envelope.**
- [x] **Step 2: Build outward `E0/E1/E2` base and direction block matrices with Arb rectangular norm bounds.**
- [x] **Step 3: Include cell generator/multiplier displacement and depth-5 multiplier derivative coefficients without erasing source bandwidth.**
- [x] **Step 4: Reject nondecaying comparison matrices, insufficient audit degree, nonfinite entries, and injected under-bounds.**
- [x] **Step 5: Run focused and projection-exterior tests, then commit.**

### Task 3: Marked fixed-mass departure transport

**Files:**
- Modify: `src/chromonic/chapter6_wlc_l60_l200_low_tensor_transport.py`
- Modify: `tests/test_chapter6_wlc_l60_l200_low_tensor_transport.py`

**Interfaces:**
- Consumes: `evaluate_chapter6_arb_marked_departure_aggregate_mass_jet`, `evaluate_chapter6_base_multiplier_shift_bracket`, and `evaluate_chapter6_fixed_mass_multiplier_schur_majorant`.
- Produces: `Chapter6WLCLowTensorDepartureBudget` and `evaluate_chapter6_wlc_low_tensor_departure_budget(...)`.

- [x] **Step 1: Write fail-closed assessment tests before exposing any transport claim.**
- [x] **Step 2: Evaluate the all-length marked departure jet through order four.**
- [x] **Step 3: Stop at the first decisive obstruction: the projected normalized `C2` upper alone exceeds the full low-response ceiling.**
- [x] **Step 4: Record the marked route as non-closing without promoting `C2`, `C3`, or `C4` transport.**
- [x] **Step 5: Run focused, marked-tail, and correlated-box tests, then commit.**

### Task 4: Authoritative transport checker

**Files:**
- Create: `scripts/check_chapter6_wlc_l60_l200_low_tensor_transport.py`
- Modify: `tests/test_chapter6_wlc_l60_l200_low_tensor_transport.py`

**Interfaces:**
- Produces smoke and full rows with the source identity, artifact hashes, block spectral margins, departure charges, direct `L200` center diagnostic, transported Taylor bound, and final Schur budget.

- [x] **Step 1: Add a smoke row that is structurally valid but explicitly non-authoritative.**
- [x] **Step 2: Replay the immutable depth-5 and enriched 478-leaf artifacts and evaluate the outward marked-departure obstruction.**
- [x] **Step 3: Recompute the direct `L200` quadratic tensor uniformly on a preselected source-localized test box.**
- [x] **Step 4: Compose the localized uniform `L200` low bound with the frozen slice-response scalar theorem.**
- [x] **Step 5: Attempt one symmetric box containing the full radius-`0.0045` ball, record its first failed gate, and keep `uniform_l200_low_block=0`.**
- [x] **Step 6: Add claim-promotion injection tests and run the authoritative checker.**

### Task 5: Research record and clean-head verification

**Files:**
- Create: `research_log/2026-07-31-chapter6-l60-l200-low-tensor-transport.md`
- Modify: `research_log/chapter6-claim-boundary.md` if present.
- Modify: this plan.

**Interfaces:**
- Produces a bounded theorem statement or a reproducible non-closing budget with the next mathematical lemma stated explicitly.

- [ ] **Step 1: Record the source-identity fact, block decomposition, exact commands, all numerical charges, and claim boundary.**
- [ ] **Step 2: Run focused tests, all relevant authoritative checkers, complete Chapter 6 regression, paper contract, claim-ledger audit, and `git diff --check`.**
- [ ] **Step 3: Freeze the tested SHA and repeat the checker from a clean checkout.**
- [ ] **Step 4: Request independent review of factors, normalization, artifact provenance, fail-closed flags, and PR scope.**
- [ ] **Step 5: Fix every critical/important finding, rerun affected gates, commit, push, and open one bounded draft PR only if reproducible.**

### Integration replay correction

- [x] Separate the tracked enriched gzip replay certificate from writable
  resumable checkpoints.
- [x] Bind the immutable replay to its compressed SHA-256 and recheck all leaf
  ids, coordinate bounds, angular degrees, and C3/C4 targets against the
  current run configuration.
- [x] Add real gzip read and append regression tests; gzip append must remain a
  valid concatenated gzip stream.
- [ ] Re-run the full checker at the frozen repair SHA in a clean worktree and
  verify that `git status --short` remains empty.
