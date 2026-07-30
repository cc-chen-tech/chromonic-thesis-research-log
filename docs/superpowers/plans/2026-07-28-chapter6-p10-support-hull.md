# Chapter 6 P10 Support-Hull Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify a sharper P10 exactly-one-high bound on leaf `4.0.0.0`
using six deterministic support-class hulls.

**Architecture:** Preserve the legacy two-hull evaluator and add one generic
grouped-hull core plus a six-group entry point. A focused checker combines the
new finite P10 value with the existing matched P122+ exterior value on the
same certified P2468 leaf.

**Tech Stack:** Python 3.12, NumPy, python-flint/Arb at 128 bits, pytest.

## Global Constraints

- Do not change the physical P2468 radius or mixed fourth-response target.
- Do not use fitted degree decay or data-dependent clustering.
- Keep nonzero-P10-base, continuum source, continuum coercivity, and
  full-sphere claims false.
- Do not modify any frozen PR head.

---

### Task 1: Six-Group Structural Partition

**Files:**
- Modify: `scripts/check_chapter6_wlc_p10_correlated_box.py`
- Test: `tests/test_check_chapter6_wlc_p10_correlated_box.py`

**Interfaces:**
- Produces:
  `_p2468_cubic_support_direction_groups(frame) -> tuple[tuple[int, ...], ...]`
- Each returned group has one fixed `(P8 activity, support count)` pair.

- [ ] **Step 1: Write the failing partition test**

```python
def test_cubic_support_groups_partition_activity_and_support_count():
    frame = chapter6_p2468_anchored_cubic_frame()
    groups = checker._p2468_cubic_support_direction_groups(frame)
    assert tuple(len(group) for group in groups) == (3, 6, 1, 1, 6, 3)
    assert sorted(index for group in groups for index in group) == list(
        range(frame.component_count)
    )
```

The test must also assert the exact activity/support signature of every
member and that the legacy helper still returns `(10, 10)`.

- [ ] **Step 2: Run the partition test and observe the missing symbol**

Run:

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_correlated_box.py::test_cubic_support_groups_partition_activity_and_support_count
```

Expected: FAIL because
`_p2468_cubic_support_direction_groups` does not exist.

- [ ] **Step 3: Implement the exact structural partition**

Use the ordered signatures

```python
(
    (False, 1),
    (False, 2),
    (False, 3),
    (True, 1),
    (True, 2),
    (True, 3),
)
```

where activity is `direction[-1] != 0` and support count is the number of
nonzero coordinates. Validate nonempty, disjoint, exhaustive coverage.

- [ ] **Step 4: Run the focused and legacy partition tests**

Run:

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_correlated_box.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/check_chapter6_wlc_p10_correlated_box.py \
  tests/test_check_chapter6_wlc_p10_correlated_box.py
git commit -m "feat: partition Chapter 6 cubic paths by support"
```

### Task 2: Generic Grouped-Hull Evaluator

**Files:**
- Modify: `scripts/check_chapter6_wlc_p10_correlated_box.py`
- Test: `tests/test_check_chapter6_wlc_p10_correlated_box.py`

**Interfaces:**
- Produces:
  `_evaluate_context_grouped_hull_batch(root, context, high_degrees,
  coordinate_bounds, direction_groups)`
- Preserves:
  `_evaluate_context_hull_batch(...)` as the legacy two-group wrapper.
- Adds:
  `_evaluate_context_support_hull_batch(...)` as the six-group wrapper.

- [ ] **Step 1: Write a failing forwarding test**

Monkeypatch `_evaluate_context_grouped_hull_batch`, call both wrappers, and
assert that the legacy wrapper forwards the `(10,10)` partition while the new
wrapper forwards `(3,6,1,1,6,3)`.

- [ ] **Step 2: Run the forwarding test and verify failure**

Run:

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_correlated_box.py::test_hull_wrappers_forward_their_exact_partitions
```

Expected: FAIL because the generic and support-hull functions do not exist.

- [ ] **Step 3: Extract the generic grouped evaluator**

Move the existing hull construction and Arb jet loop into the generic
function. Validate that `direction_groups` contains nonempty integer groups
which partition `range(frame.component_count)` exactly once. Keep row fields,
rounding, and claim flags unchanged.

- [ ] **Step 4: Run correlated-box and P10 leafwise regressions**

Run:

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_correlated_box.py \
  tests/test_check_chapter6_wlc_p10_leafwise_cover.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/check_chapter6_wlc_p10_correlated_box.py \
  tests/test_check_chapter6_wlc_p10_correlated_box.py
git commit -m "refactor: support exact Chapter 6 hull partitions"
```

### Task 3: Fail-Closed Support-Hull Cell Checker

**Files:**
- Create: `scripts/check_chapter6_wlc_p10_support_hull_cell.py`
- Create: `tests/test_check_chapter6_wlc_p10_support_hull_cell.py`

**Interfaces:**
- Produces:
  `Chapter6WLCP10SupportHullCellRow`
- Produces:
  `_evaluate_full_row(leaf_id="4.0.0.0")`
- CLI:
  `python scripts/check_chapter6_wlc_p10_support_hull_cell.py --mode full
  --leaf-id 4.0.0.0`

- [ ] **Step 1: Write failing smoke and claim-boundary tests**

The smoke row must close only the P10 support-hull leaf budget. Replacing any
of `nonzero_p10_base_enclosed`, `complete_p10_plus_c1_enclosed`,
`continuum_source_enclosed`, `continuum_coercivity`, or
`full_sphere_enclosed` by true must make `_failed_gate` return
`"claim_boundary"`.

- [ ] **Step 2: Run the new test and observe import failure**

Run:

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_support_hull_cell.py
```

Expected: FAIL because the checker module does not exist.

- [ ] **Step 3: Implement the checker**

The full row must:

1. load the verified 478-leaf source artifact;
2. select exactly one requested leaf;
3. evaluate the six-group finite P10 row;
4. evaluate the unchanged matched P122+ exterior on the same cell;
5. combine finite and exterior with outward Minkowski addition;
6. require the complete P10 bound below `2139.09435551056`.

The checker must report both the ordinary mixed target and the sharper
P10-only acceptance ceiling.

- [ ] **Step 4: Run smoke, focused tests, and regressions**

Run:

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_support_hull_cell.py \
  tests/test_check_chapter6_wlc_p10_correlated_box.py \
  tests/test_check_chapter6_wlc_p10_leafwise_cover.py

PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python \
  scripts/check_chapter6_wlc_p10_support_hull_cell.py --mode smoke
```

Expected: all tests PASS and smoke exits zero.

- [ ] **Step 5: Commit**

```bash
git add scripts/check_chapter6_wlc_p10_support_hull_cell.py \
  tests/test_check_chapter6_wlc_p10_support_hull_cell.py
git commit -m "feat: add Chapter 6 P10 support-hull pilot"
```

### Task 4: Authoritative Pilot and Decision Gate

**Files:**
- Create only after a passing pilot:
  `research_log/2026-07-28-chapter6-p10-support-hull-pilot.md`

**Interfaces:**
- Consumes the fixed SHA produced by Task 3.
- Produces a recorded pass/fail decision for a later 478-leaf cover.

- [ ] **Step 1: Run the fixed-SHA pilot**

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python \
  scripts/check_chapter6_wlc_p10_support_hull_cell.py \
  --mode full --leaf-id 4.0.0.0
```

- [ ] **Step 2: Apply the strict decision gate**

Proceed only if all are true:

```text
support groups                      = 6
support hull P10 sector enclosed    = 1
complete P10 upper                  < 2139.09435551056
complete P10+ C1 pilot upper        < 2701.73608171408
broader claim flags                 = 0
```

If the numerical bound misses, record the open result and do not add a cover.

- [ ] **Step 3: Write the research log**

Record the fixed SHA, Python and python-flint versions, command, complete
output, runtime, mathematical interpretation, and exact claim boundary.

- [ ] **Step 4: Run fixed-head verification**

```bash
PYTHONPATH=src:. /tmp/chapter6-pr15-verify.acfcyR/bin/python -m pytest -q \
  tests/test_check_chapter6_wlc_p10_support_hull_cell.py \
  tests/test_check_chapter6_wlc_p10_correlated_box.py \
  tests/test_check_chapter6_wlc_p10_leafwise_cover.py
git diff --check
```

- [ ] **Step 5: Commit the pilot result**

```bash
git add research_log/2026-07-28-chapter6-p10-support-hull-pilot.md
git commit -m "research: verify Chapter 6 P10 support hull"
```
