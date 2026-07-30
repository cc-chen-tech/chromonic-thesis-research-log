# Chapter 6 Finite All-Degree C2 Hull Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify one Arb high-direction hull containing every normalized even `P16...P120` insertion in the finite `L=60` Chapter 6 model, then test whether its two independent high slots close the normalized C2 budget.

**Architecture:** A dedicated hull module owns degree validation, binary64 enclosure, normalization, entrywise union, and the finite Gaunt selection tail. A separate checker consumes the hull and the existing correlated fixed-mass two-high evaluator; the current P16/P18 cover remains unchanged until the hull passes source and difficult-cell gates.

**Tech Stack:** Python 3.12, python-flint Arb matrices, NumPy, pytest, existing Chapter 6 WLC/Legendre helpers.

## Global Constraints

- The finite state basis is `L=60`; the explicit high range is every even degree `16...120`.
- The normalized direction is exactly `-G_l/sqrt(2l+1)`.
- Degrees above `120` are zero only by the finite Legendre Gaunt selection rule.
- The two hull occurrences represent independent high slots.
- Do not promote non-axisymmetric, `L -> infinity`, continuum source, or continuum coercivity flags.

---

### Task 1: Normalized High-Direction Hull

**Files:**
- Create: `src/chromonic/chapter6_wlc_high_direction_hull.py`
- Create: `tests/test_chapter6_wlc_high_direction_hull.py`

**Interfaces:**
- Consumes: binary64 symmetric Gaunt matrices, matching even degrees, and `basis_maximum_degree`.
- Produces: `evaluate_chapter6_arb_normalized_high_direction_hull(...) -> Chapter6ArbNormalizedHighDirectionHull`.

- [ ] **Step 1: Write failing containment and validation tests**

```python
result = evaluate_chapter6_arb_normalized_high_direction_hull(
    high_gaunt_matrices=(g16, g18),
    high_degrees=(16, 18),
    basis_maximum_degree=9,
    precision_bits=128,
)
assert result.closed
assert result.gaunt_selection_tail_zero
assert result.normalized_direction_ball[0, 0].contains(
    -g16[0, 0] / math.sqrt(33.0)
)
```

Also require incomplete even sequences, nonsymmetric matrices, and
`max(high_degrees) != 2*basis_maximum_degree` to raise.

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
.venv/bin/python -m pytest -q tests/test_chapter6_wlc_high_direction_hull.py
```

Expected: collection fails because the module does not exist.

- [ ] **Step 3: Implement the minimal rigorous hull**

Validate the exact degree tuple:

```python
expected = tuple(range(minimum_degree, 2 * basis_maximum_degree + 1, 2))
if degrees != expected:
    raise ValueError("high_degrees must exhaust the finite Gaunt support")
```

For each degree, enclose the matrix with `_arb_matrix_from_binary64`, divide
by `chapter6_enclose_binary64(2 * degree + 1).sqrt()`, negate, and combine
entries with `arb.union`.  Require symmetry and expose
`gaunt_selection_tail_zero=True`, `continuum_source_enclosed=False`, and
`continuum_coercivity=False`.

- [ ] **Step 4: Run focused tests and commit**

```bash
.venv/bin/python -m pytest -q tests/test_chapter6_wlc_high_direction_hull.py
git add src/chromonic/chapter6_wlc_high_direction_hull.py tests/test_chapter6_wlc_high_direction_hull.py
git commit -m "feat: enclose Chapter 6 normalized high hull"
```

### Task 2: Source and Difficult-Cell Hull Checker

**Files:**
- Create: `scripts/check_chapter6_wlc_all_degree_c2_hull.py`
- Create: `tests/test_check_chapter6_wlc_all_degree_c2_hull.py`
- Create: `research_log/2026-07-26-chapter6-all-degree-c2-hull.md`

**Interfaces:**
- Consumes: `Chapter6ArbNormalizedHighDirectionHull`, the authoritative `L=60` root, P2468 correlated common block families, and normalized C2 target `4440.119656846766`.
- Produces: a fail-closed source/cell row with hull range, selection-tail, Schur closure, normalized upper, and claim-boundary flags.

- [ ] **Step 1: Write failing smoke/checker tests**

```python
row = checker._evaluate_smoke_row()
assert checker._failed_gate(row, expected_full=False) is None
assert row.high_degrees == tuple(range(16, 121, 2))
assert row.gaunt_selection_tail_zero
assert row.normalized_c2_upper < row.normalized_c2_target
assert not row.continuum_source_enclosed
```

- [ ] **Step 2: Run tests and verify RED**

```bash
.venv/bin/python -m pytest -q tests/test_check_chapter6_wlc_all_degree_c2_hull.py
```

Expected: collection fails because the checker does not exist.

- [ ] **Step 3: Implement source and one-cell evaluation**

Build the hull from all restricted Gaunt matrices `P16...P120`, then call:

```python
tensor = evaluate_chapter6_arb_p2468_correlated_two_high_cell(
    cell,
    first_high_direction_ball=hull.normalized_direction_ball,
    second_high_direction_ball=hull.normalized_direction_ball,
)
```

Compare `tensor.fixed_slot_low_pair_frobenius_upper` directly to the
normalized target.  Require hull closure, exact selection tail, correlated
common paths, Schur tensor closure, and unchanged continuum flags.

- [ ] **Step 4: Run source and difficult-cell gates**

```bash
.venv/bin/python -m pytest -q tests/test_check_chapter6_wlc_all_degree_c2_hull.py
PYTHONPATH=src:. .venv/bin/python scripts/check_chapter6_wlc_all_degree_c2_hull.py --mode full
```

Record exact values, elapsed times, and the finite claim boundary in the
research log.

- [ ] **Step 5: Commit**

```bash
git add scripts/check_chapter6_wlc_all_degree_c2_hull.py tests/test_check_chapter6_wlc_all_degree_c2_hull.py research_log/2026-07-26-chapter6-all-degree-c2-hull.md
git commit -m "research: test Chapter 6 all-degree C2 hull"
```

### Task 3: Full Finite-Ball Replay

**Files:**
- Create or modify only after Task 2 closes: `scripts/check_chapter6_wlc_all_degree_c2_cover.py`
- Create or modify only after Task 2 closes: `tests/test_check_chapter6_wlc_all_degree_c2_cover.py`

**Interfaces:**
- Consumes: the 478 verified depth-5 P2468 leaves and the normalized high hull.
- Produces: a versioned resumable checkpoint and finite all-degree C2 cover row.

- [ ] **Step 1: Write failing checkpoint and claim-boundary tests**

Require a unique certificate ID, backend/hull metadata, exact 478-source-leaf
replay, adaptive refinement on failed cells only, and all continuum flags
false.

- [ ] **Step 2: Implement by adapting the existing P16/P18 cover**

Replace only the two fixed high directions with the normalized hull.  Preserve
the existing worker, checkpoint, replay, ball-intersection, and refinement
logic.

- [ ] **Step 3: Run focused tests**

```bash
.venv/bin/python -m pytest -q \
  tests/test_chapter6_wlc_high_direction_hull.py \
  tests/test_check_chapter6_wlc_all_degree_c2_hull.py \
  tests/test_check_chapter6_wlc_all_degree_c2_cover.py
```

- [ ] **Step 4: Commit, push, and start remote replay**

```bash
git add scripts/check_chapter6_wlc_all_degree_c2_cover.py tests/test_check_chapter6_wlc_all_degree_c2_cover.py
git commit -m "feat: cover Chapter 6 finite all-degree C2"
git push origin HEAD:feat/chapter6-p2468-ball
```

Start the remote two-worker replay only after the source and difficult-cell
numerical gates are strict.  Do not claim the finite all-degree theorem until
checkpoint replay has no missing or failed leaves.
