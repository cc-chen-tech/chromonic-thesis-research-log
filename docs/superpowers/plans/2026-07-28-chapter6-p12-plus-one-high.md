# Chapter 6 P12+ One-High Sector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the complete axisymmetric P12+ exactly-one-high fourth-response sector over all 478 P2468 leaves.

**Architecture:** Reuse one correlated Arb cell per leaf, evaluate the matched P12--P120 band degree by degree, and close the P122+ insertion-degree tail analytically with a normalized marked-path majorant and the Onsager square tail. Combine the disjoint degree sets in the interaction-energy Hilbert norm and keep every broader theorem flag false.

**Tech Stack:** Python 3.12, NumPy, pytest, python-flint 0.9.0, existing Arb checkpoint and P2468 artifact APIs.

## Global Constraints

- Base the work only on frozen commit `3a51cd2d917a999f74133c19fbdff15577a9fe14`.
- Do not modify PR #12, #13, #14, or #15.
- Do not change the physical P2468 radius or mixed fourth-response target.
- Smoke results are framework tests, not authoritative physics.
- Keep continuum source, continuum coercivity, nonzero-high-base, and full-sphere flags false.

---

### Task 1: Generalize the matched-degree domain

**Files:**
- Modify: `scripts/check_chapter6_wlc_p10_p14_matched_l120_p122.py`
- Modify: `tests/test_check_chapter6_wlc_p10_p14_matched_l120_p122.py`

**Interfaces:**
- Consumes: `check_chapter6_wlc_p10_correlated_box.CHAPTER6_DIRECT_HIGH_DEGREES`
- Produces: `_validated_matched_high_degrees(values) -> tuple[int, ...]`

- [ ] **Step 1: Write a failing test**

Add a test requiring `(12, 16, 120)` to validate and requiring odd,
duplicated, unsorted, or out-of-domain degrees to fail.

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_p14_matched_l120_p122.py
```

Expected: the new P120 validation assertion fails because the helper accepts
only P10/P12/P14.

- [ ] **Step 3: Implement the minimal validator change**

Validate against `correlated_checker.CHAPTER6_DIRECT_HIGH_DEGREES`. Do not
change the public default tuple `(10,12,14)` or its checker output.

- [ ] **Step 4: Run the focused test and verify GREEN**

Expected: all tests in the file pass.

### Task 2: Add the orthogonal one-high ledger

**Files:**
- Create: `src/chromonic/chapter6_wlc_one_high_envelope.py`
- Create: `tests/test_chapter6_wlc_one_high_envelope.py`

**Interfaces:**
- Produces: `evaluate_chapter6_p12_plus_one_high_sector(...)`
- Returns: a frozen result carrying finite-band norm, degree-tail norm,
  complete norm, target margin, closure flags, and false broader claims.

- [ ] **Step 1: Write failing tests**

Cover exact P12--P120 degree validation, outward
`sqrt(sum B_l^2 + B_tail^2)`, rejection of missing P120, rejection of a false
tail certificate, and rejection when the complete norm exceeds the target.

- [ ] **Step 2: Run the tests and verify RED**

Expected: import failure for the missing module.

- [ ] **Step 3: Implement the minimal ledger**

Use `math.fsum`, `math.nextafter`, and `math.sqrt`. Do not use a triangle sum
between disjoint degree sectors.

- [ ] **Step 4: Run the tests and verify GREEN**

Expected: the new ledger tests pass.

### Task 3: Add the single-leaf checker

**Files:**
- Create: `scripts/check_chapter6_wlc_p12_plus_one_high_cell.py`
- Create: `tests/test_check_chapter6_wlc_p12_plus_one_high_cell.py`
- Modify: `scripts/check_chapter6_wlc_p16_plus_exterior_envelope.py`

**Interfaces:**
- Produces: `_evaluate_leaf(root, context, bounds)`
- Reuses: `_evaluate_context_hull_batch`, `_evaluate_matched_cell_result`,
  normalized high block matrix, and `evaluate_chapter6_high_degree_exterior_envelope`

- [ ] **Step 1: Write a failing smoke test**

Require exact finite degree endpoints 12 and 120, tail minimum 122, complete
sector closure, and false broader claims.

- [ ] **Step 2: Run the test and verify RED**

Expected: import failure for the missing checker.

- [ ] **Step 3: Extract a context-level normalized marker helper**

Refactor the existing P16+ exterior checker so the source-adjacent CLI calls
the same helper used by the new leaf checker. Preserve existing outputs.

- [ ] **Step 4: Implement the leaf evaluator and smoke row**

Evaluate the Arb cell once and pass the exact matched finite-band and analytic
tail values into the ledger.

- [ ] **Step 5: Run the new and existing tests**

Expected: the new cell tests and all P16+ exterior regressions pass.

### Task 4: Add the resumable 478-leaf cover

**Files:**
- Create: `scripts/check_chapter6_wlc_p12_plus_one_high_cover.py`
- Create: `tests/test_check_chapter6_wlc_p12_plus_one_high_cover.py`

**Interfaces:**
- Produces: deterministic shard selection, checkpoint replay, full cover row,
  and CLI.
- Certificate ID: `chapter6-p12-plus-one-high-cover-l120-p122-v1`

- [ ] **Step 1: Write failing cover tests**

Require a 478-leaf smoke row, closed P12+ sector, deterministic shard
partition, checkpoint certificate filtering, and broad-claim rejection.

- [ ] **Step 2: Run the tests and verify RED**

Expected: import failure for the missing cover.

- [ ] **Step 3: Implement the cover**

Follow the P10 leafwise checkpoint pattern. Store one record per bounds key
and never treat a stale certificate as a valid leaf.

- [ ] **Step 4: Run focused regressions**

Run the new tests plus the P10 leafwise, matched, exterior-envelope, and
high-degree-envelope tests.

### Task 5: Run a rigorous pilot and freeze the next decision

**Files:**
- Create after a successful pilot:
  `research_log/2026-07-28-chapter6-p12-plus-one-high-pilot.md`

**Interfaces:**
- Consumes: one exact depth-5 leaf and Python 3.12 with python-flint 0.9.0.
- Produces: a quantitative decision on whether the 478-leaf cover is viable.

- [ ] **Step 1: Run one authoritative leaf**

Use leaf `4.0.0.0` first because it maximizes several existing finite
response constants.

- [ ] **Step 2: Audit the degree-resolved budget**

Record the largest matched finite-band degree, finite-band orthogonal norm,
analytic P122+ insertion-degree tail, complete norm, and target margin.

- [ ] **Step 3: Decide without changing the theorem**

If the pilot closes, shard the 478 leaves. If it fails, keep the checker
fail-closed and use the degree-resolved output to choose a mathematically
structured refinement. Do not shrink the physical domain.

- [ ] **Step 4: Verify and commit**

Run focused tests, `git diff --check`, and fixed-SHA smoke checkers. Commit
only the coherent pilot package; do not open a PR until the authoritative
claim has a complete reproducible unit.

