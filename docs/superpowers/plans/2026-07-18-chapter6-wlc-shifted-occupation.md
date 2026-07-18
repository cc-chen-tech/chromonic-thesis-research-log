# Chapter 6 Shifted Occupation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Derive and evaluate the shifted-activity second-moment occupation bound that converts a stationary-field error tube into an explicit conditional high-sector contraction radius.

**Architecture:** A focused source module evaluates raw shifted occupation modes from the exact geometric transfer formulas and solves the monotone finite contraction radius.  A separate checker owns authoritative L20/L40/L60 continuation and fail-closed claim boundaries.  The exact path comparison is kept separate from finite transfer-cutoff evidence.

**Tech Stack:** Python 3.9, NumPy, pytest, existing even-Legendre WLC transfer and Chapter 6 source-tail modules.

## Global Constraints

- Preserve the existing dirty worktree and stage only files named by each task.
- Use the authoritative fixed-density ordered source and controls `beta J=0.3`, `d=0.7`, `u=0.4`, `l_p=10`.
- Never infer a continuum occupation cap from finite transfer-cutoff agreement.
- Keep `low_projection_certified`, `reference_transfer_enclosed`, `source_specific_p2_certified`, `continuum_source_enclosed`, and `continuum_coercivity` false.
- Do not create a pull request; push the existing branch as the deliverable.

---

### Task 1: Shifted Occupation Formula

**Files:**
- Create: `src/chromonic/chapter6_wlc_shifted_occupation.py`
- Create: `tests/test_chapter6_wlc_shifted_occupation.py`

**Interfaces:**
- Consumes: `Chapter5WLCInfinitePhaseRoot` and `even_legendre_wlc_basis`.
- Produces: `Chapter6ProjectedShiftedOccupation`.
- Produces: `evaluate_chapter6_projected_shifted_occupation(root, field_error_bound, transfer_maximum_degree, diagnostic_grid_points=20001)`.

- [ ] **Step 1: Write failing direct-sum and validation tests**

Construct the authoritative L20 root.  Independently sum chain lengths through
`n=300` at zero field error and reproduce every raw occupation mode.  Require
the shifted spectral margin, constant raw second moment, polynomial extrema,
`cap=maximum/M`, and read-only arrays.  Reject negative errors, odd or too-small
transfer degrees, malformed roots, nonnormalizable shifts, and invalid grids.

- [ ] **Step 2: Run the focused tests and observe RED**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_shifted_occupation.py -k projected_shifted
```

Require collection failure because the source module is absent.

- [ ] **Step 3: Implement the exact finite projected formula**

Embed the root field by zero padding, rebuild the transfer generator at the
requested degree, set `lambda_shift=lambda_eff-field_error_bound`, and evaluate
the divided-mass formula

```text
R_ij=(m_i-m_j)/(x_i-x_j),
R_ii=s_i.
```

Reconstruct the raw polynomial on `[0,1]`, retain negative diagnostics without
clipping, and set only `comparison_theorem_closed` and
`finite_projected_algebra_closed` true when their identities close.

- [ ] **Step 4: Run focused tests and commit**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_shifted_occupation.py
git add src/chromonic/chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_shifted_occupation.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-shifted-occupation.md
git commit -m "feat: derive Chapter 6 shifted occupation bound"
```

---

### Task 2: Conditional Occupation Radius

**Files:**
- Modify: `src/chromonic/chapter6_wlc_shifted_occupation.py`
- Modify: `tests/test_chapter6_wlc_shifted_occupation.py`

**Interfaces:**
- Produces: `Chapter6ShiftedOccupationRadius`.
- Produces: `evaluate_chapter6_shifted_occupation_radius(root, source_tail_linf_bound, angular_excluded_scale, transfer_maximum_degree, maximum_low_mode_error, radius_tolerance=1e-8)`.

- [ ] **Step 1: Write failing monotonicity and radius tests**

Require increasing field error to decrease the shifted spectral margin and
increase the finite cap and contraction.  Check the exact contraction
threshold

```text
1/[2 d M2 |kappa_(L+2)|]
```

and independently bisect the largest low-mode error whose finite contraction
is below one.  Require a zero radius when the base row is noncontractive.

- [ ] **Step 2: Run the radius tests and observe RED**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_shifted_occupation.py -k radius
```

Require missing-API failures.

- [ ] **Step 3: Implement fail-closed bisection**

Evaluate the base point first.  Restrict the search by the supplied maximum
error and the shifted normalizability margin.  Use monotone bisection until the
bracket width is at most `radius_tolerance`.  Store both bracket endpoints,
their contractions, the occupation radius lower bound, and all continuum flags
as false.

- [ ] **Step 4: Run tests and commit**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_shifted_occupation.py
git add src/chromonic/chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_shifted_occupation.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-shifted-occupation.md
git commit -m "feat: compute Chapter 6 occupation radius"
```

---

### Task 3: Authoritative Refinement Checker

**Files:**
- Create: `scripts/check_chapter6_wlc_shifted_occupation.py`
- Modify: `tests/test_chapter6_wlc_shifted_occupation.py`

**Interfaces:**
- Produces: `Chapter6WLCShiftedOccupationRow`.
- Produces: smoke `L=60` and full `L=20,40,60` checker schedules.

- [ ] **Step 1: Write failing checker tests**

Build a formula-consistent synthetic row and inject failures in source-tail
identity, shifted-margin identity, cap identity, contraction threshold,
monotonic transfer schedule, radius bracket, generator-radius minimum, expected
L20/L60 crossing, root provenance, and every claim-boundary flag.

- [ ] **Step 2: Run checker tests and observe RED**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_shifted_occupation.py -k checker
```

Require import failure because the checker is absent.

- [ ] **Step 3: Implement authoritative L20/L40/L60 continuation**

Regenerate L12 and continue through `16,20,24,32,40,48,60`, retaining only
the declared production rows.  At each row evaluate transfer degrees
`L,L+20,L+40,L+60`, the positivity source tail, projected-generator radii, and
the shifted occupation radius with maximum low error equal to the smaller of
the generator radii.

- [ ] **Step 4: Implement crossing and claim gates**

Require L20 finite projected contraction above one, L40 and L60 below one,
strictly positive L60 finite occupation radius, finite transfer schedule
stability, and all five continuum flags false.  Print the unresolved projected
transfer-tail enclosure separately.

- [ ] **Step 5: Run smoke/full checker and tests, then commit**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_shifted_occupation.py --mode smoke
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_shifted_occupation.py --mode full
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_shifted_occupation.py
git add scripts/check_chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_shifted_occupation.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-shifted-occupation.md
git commit -m "test: gate Chapter 6 shifted occupation radius"
```

---

### Task 4: Theorem Record and Push

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-shifted-occupation.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-shifted-occupation.md`

**Interfaces:**
- Consumes: full checker rows and focused/adjacent tests.
- Produces: exact comparison theorem, L20/L40/L60 crossing table, conditional radius table, and next-proof routing.

- [ ] **Step 1: Record equations and production evidence**

State equations (1)-(20), separate exact comparison from finite projected
evidence, and record the source-tail/cap/threshold/radius crossing.  Route the
next package to a continuum projected-transfer tail plus low-source enclosure.

- [ ] **Step 2: Run adjacent regressions**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter5_wlc_infinite.py
```

- [ ] **Step 3: Commit the theorem record**

```bash
git add docs/superpowers/plans/2026-07-18-chapter6-wlc-shifted-occupation.md \
  research_log/2026-07-18-chapter6-wlc-shifted-occupation.md
git commit -m "docs: record Chapter 6 shifted occupation theorem"
```

- [ ] **Step 4: Push and verify**

```bash
git push origin feat/chapter5-annealed-coexistence
```

Verify the final local and remote SHAs match, no PR exists, all package paths
are clean, and only unrelated pre-existing paths remain dirty.
