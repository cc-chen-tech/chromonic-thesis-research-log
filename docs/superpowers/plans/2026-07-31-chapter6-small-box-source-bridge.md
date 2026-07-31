# Chapter 6 Small-Box Source Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the Schur-forced L200 symmetric low box and derive the exact finite P10-P240 cross-response target left after the certified P242+ exterior contribution.

**Architecture:** A pure algebra module owns outward/downward target arithmetic and fail-closed claim semantics. A checker recomputes the authoritative L200 small box, replays the frozen P242+ certificate, evaluates the existing center diagnostic, and constructs one auditable row without promoting the remaining finite-band or continuum claims.

**Tech Stack:** Python 3.12, NumPy, python-flint/Arb, pytest, existing Chapter 6 checker infrastructure.

## Global Constraints

- Base all work on frozen SHA `ee00017a079fe0a6a58801a721879e53a1c78759`.
- Do not modify PR #32 or PR #33.
- Do not launch P14/P16 or a new 478-leaf/high-mode grid.
- Keep `finite_band_cross_certified`, `nonzero_p10_base`, `nonzero_p12_plus_base`, `continuum_source`, `continuum_coercivity`, and `full_sphere` false.
- Treat finite-difference center responses as diagnostics only.

---

### Task 1: Pure Small-Box Bridge Algebra

**Files:**
- Create: `src/chromonic/chapter6_wlc_small_box_source_bridge.py`
- Test: `tests/test_chapter6_wlc_small_box_source_bridge.py`

**Interfaces:**
- Consumes: scalar low/high response bounds, high residual, low-coordinate radius, exterior cross certificate, and optional center diagnostic.
- Produces: `Chapter6WLCSmallBoxSourceBridge` and `evaluate_chapter6_wlc_small_box_source_bridge(...)`.

- [x] **Step 1: Write failing tests for target arithmetic and claim boundaries**

Test the authoritative-scale values, exterior-exhaustion rejection, diagnostic-only semantics, and every broad false flag.

- [x] **Step 2: Run the unit test and verify import failure**

Run:

```bash
PYTHONPATH=src:. .venv/bin/python -m pytest -q \
  tests/test_chapter6_wlc_small_box_source_bridge.py
```

Expected: fail because the module does not exist.

- [x] **Step 3: Implement the minimal algebra module**

Use `evaluate_chapter6_componentwise_schur_target` for the total ceiling and
100-digit `Decimal` arithmetic with downward binary64 conversion for
`sqrt(b_total^2-b_exterior^2)`.

- [x] **Step 4: Run the unit test**

Expected: all Task 1 tests pass.

- [x] **Step 5: Commit**

```bash
git add src/chromonic/chapter6_wlc_small_box_source_bridge.py \
  tests/test_chapter6_wlc_small_box_source_bridge.py
git commit -m "theory: derive small-box finite-band cross target"
```

### Task 2: Authoritative Checker

**Files:**
- Create: `scripts/check_chapter6_wlc_small_box_source_bridge.py`
- Test: `tests/test_check_chapter6_wlc_small_box_source_bridge.py`

**Interfaces:**
- Consumes: `_evaluate_l200_box`, `_quadratic_upper`, the PR #33 full-row evaluator, and the degree-200 fixed-density susceptibility diagnostic.
- Produces: one authoritative row and a fail-closed CLI checker.

- [x] **Step 1: Write checker tests with injected rows**

Cover the passing boundary row, non-authoritative input, failed small box,
exhausted exterior target, and promoted continuum flags.

- [x] **Step 2: Run checker tests and verify import failure**

Run:

```bash
PYTHONPATH=src:. .venv/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_small_box_source_bridge.py
```

Expected: fail because the checker does not exist.

- [x] **Step 3: Implement smoke and full evaluators**

The full evaluator must:

1. reconstruct the L60 and L200 source context;
2. evaluate `[-0.0045/16,0.0045/16]^4`;
3. reconstruct the L200 low quadratic Frobenius upper;
4. replay the full PR #33 P242+ checker row;
5. compute the center P10-P200 finite-difference diagnostic over all three
   Jacobian steps;
6. pass only theorem inputs to the algebra module.

- [x] **Step 4: Run checker tests and smoke CLI**

Expected: tests pass and smoke exits zero while all broad flags remain zero.

- [x] **Step 5: Run the authoritative checker**

Run:

```bash
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_small_box_source_bridge.py --mode full
```

Expected: small box closed, finite-band target positive, center diagnostic
below the target, and `finite_band_cross_certified=0`.

- [x] **Step 6: Commit**

```bash
git add scripts/check_chapter6_wlc_small_box_source_bridge.py \
  tests/test_check_chapter6_wlc_small_box_source_bridge.py
git commit -m "check: certify Chapter 6 small-box source bridge"
```

### Task 3: Research Log and Claim Ledger

**Files:**
- Create: `research_log/2026-07-31-chapter6-small-box-source-bridge.md`
- Modify: `papers/chapter5-wlc-minimal/claim-ledger.json`
- Modify: `papers/chapter5-wlc-minimal/manuscript.md`

**Interfaces:**
- Consumes: authoritative checker output.
- Produces: one bounded supporting claim and an explicit remaining finite-band theorem target.

- [x] **Step 1: Record the theorem and the non-theorem diagnostic**

State the small-box closure, revised cross target, finite-band remainder, and
all false broad flags. Do not call the center finite-difference value a
certificate.

- [x] **Step 2: Add one supporting claim to the ledger and manuscript**

Keep it in the Chapter 6 auxiliary-stability section. Do not change Chapter 5
coexistence claims.

- [x] **Step 3: Run claim-boundary and paper tests**

Run the relevant Chapter 6 and minimal-paper tests plus deterministic artifact
audit. Record pre-existing Chapter 5 artifact drift without modifying those
files.

- [x] **Step 4: Commit**

```bash
git add research_log/2026-07-31-chapter6-small-box-source-bridge.md \
  papers/chapter5-wlc-minimal/claim-ledger.json \
  papers/chapter5-wlc-minimal/manuscript.md
git commit -m "docs: record small-box source bridge boundary"
```

### Task 4: Clean-Head Verification and PR Decision

**Files:**
- Verify only.

**Interfaces:**
- Consumes: frozen feature SHA.
- Produces: clean-checkout test/checker evidence and a draft PR only if every bounded gate passes.

- [x] **Step 1: Run focused tests and all affected authoritative checkers**

- [x] **Step 2: Run the complete Chapter 6 regression**

- [x] **Step 3: Run paper/ledger build and `git diff --check`**

- [ ] **Step 4: Re-run from a detached clean checkout at the frozen SHA**

- [ ] **Step 5: Push and open a draft PR**

The PR body must state that the finite P10-P240 cross and continuum source
remain open.
