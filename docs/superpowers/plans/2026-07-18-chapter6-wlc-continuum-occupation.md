# Chapter 6 Continuum WLC Occupation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the shifted L60 reference occupation and high-sector contraction directly in continuous angular space, without a transfer cutoff.

**Architecture:** A positive Barta trial function encloses the continuum principal generator eigenvalue.  A separately tested rotational heat-trace bound supplies short-time `L2 -> Linfinity` smoothing, and an exact piecewise-exponential convolution sums all annealed chain lengths.  A fail-closed checker owns production grids, smoothing schedules, the continuum radius, and claim promotion.

**Tech Stack:** Python 3.9, `decimal.Decimal` at 50 digits, NumPy, pytest, existing corrected L60 annealed WLC source.

## Global Constraints

- Preserve the dirty worktree and stage only files named by each task.
- Use corrected L60 source controls `beta J=0.3`, `d=0.7`, `u=0.4`, `l_p=10`.
- Use Barta trial parameter `a=4.5`, production grid `20001`, smoothing time `0.6`, and heat terminal degree `80`.
- Evaluate scalar transcendental bounds with at least 50 decimal digits and convert upper bounds outward with `math.nextafter(..., math.inf)`.
- Sum every chain length analytically; do not introduce a chain-length cutoff.
- Set `reference_transfer_enclosed=True` only when every analytic gate closes and the continuum contraction is below one.
- Keep `low_projection_certified`, `source_specific_p2_certified`, `continuum_source_enclosed`, and `continuum_coercivity` false.
- Do not create a pull request; push the existing branch as the deliverable.

---

### Task 1: Barta and Heat-Trace Enclosures

**Files:**
- Create: `src/chromonic/chapter6_wlc_continuum_occupation.py`
- Create: `tests/test_chapter6_wlc_continuum_occupation.py`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-continuum-occupation.md`

**Interfaces:**
- Produces: `Chapter6BartaEigenvalueBound`.
- Produces: `Chapter6HeatTraceBound`.
- Produces: `evaluate_chapter6_barta_eigenvalue_bound(root, trial_parameter=4.5, grid_points=20001, decimal_precision=50)`.
- Produces: `evaluate_chapter6_heat_trace_bound(persistence_length, smoothing_time, terminal_degree=80, decimal_precision=50)`.

- [x] **Step 1: Write failing Barta and heat-trace tests**

Use the corrected authoritative L60 root.  Independently evaluate equation
(3) of the design on the declared grid, verify the Legendre derivative bound,
and require

```text
sample maximum < eigenvalue upper bound < lambda_eff-source_tail.
```

For the heat trace, directly sum even degrees through 400 and require that the
result lies below `partial_sum + remainder_bound`.  Test monotonic decrease
with smoothing time, read-only arrays, and rejection of booleans, nonpositive
controls, even-degree violations, and precision below 30.

- [x] **Step 2: Run focused tests and observe RED**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_continuum_occupation.py -k "barta or heat_trace"
```

Collection must fail because the continuum module is absent.

- [x] **Step 3: Implement Decimal Barta grid enclosure**

Evaluate Legendre polynomials by the stable three-term recurrence at exact
decimal grid nodes.  Build `h_L`, the quartic trial quotient, the field and
trial derivative bounds, the half-grid Lipschitz allowance, and an explicit
`10^(-precision+10)` arithmetic allowance.  Convert only final stored values
to outward-inflated binary64.

- [x] **Step 4: Implement the analytic heat-trace tail**

Sum equation (11) through the supplied even terminal degree and add equation
(12).  Store the partial sum and remainder separately, and require both
positive and finite before closing the bound.

- [x] **Step 5: Run tests and commit**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_continuum_occupation.py
git add src/chromonic/chapter6_wlc_continuum_occupation.py \
  tests/test_chapter6_wlc_continuum_occupation.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-continuum-occupation.md
git commit -m "feat: enclose Chapter 6 continuum transfer spectrum"
```

---

### Task 2: Exact Annealed Occupation and Radius

**Files:**
- Modify: `src/chromonic/chapter6_wlc_continuum_occupation.py`
- Modify: `tests/test_chapter6_wlc_continuum_occupation.py`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-continuum-occupation.md`

**Interfaces:**
- Produces: `Chapter6ContinuumOccupationBound`.
- Produces: `Chapter6ContinuumOccupationRadius`.
- Produces: `evaluate_chapter6_continuum_occupation_bound(root, field_error_bound, angular_excluded_scale, trial_parameter=4.5, barta_grid_points=20001, smoothing_time=0.6, heat_terminal_degree=80, decimal_precision=50)`.
- Produces: `evaluate_chapter6_continuum_occupation_radius(root, source_tail_linf_bound, angular_excluded_scale, maximum_low_mode_error, radius_tolerance=1e-7, ...)`.

- [ ] **Step 1: Write failing convolution, infinite-sum, and radius tests**

Independently integrate `b(s)b(n-s)` by 256-point Gauss-Legendre quadrature
for every finite term `n<N`.  Compare the geometric `S1,S2` tail against a
direct sum through `n=1000`.  Require field-error monotonicity, positive
spectral decay, a continuum L60 contraction below one, and a positive radius
whose lower contraction is below one and upper contraction is at least one.

- [ ] **Step 2: Run the new tests and observe RED**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_continuum_occupation.py -k "convolution or occupation or radius"
```

Require missing-interface failures.

- [ ] **Step 3: Implement exact piecewise convolution and geometric tail**

Split each finite integral at `t_star` and `n-t_star`; integrate the
resulting exponentials in closed form.  For `n>=ceil(2t_star)`, use equations
(17)-(19).  Store finite terms, finite contribution, infinite contribution,
raw cap, normalized P2 cap, threshold, and contraction.

- [ ] **Step 4: Implement monotone continuum radius bisection**

Reuse the field-independent Barta and heat bounds across bisection.  Restrict
the search below the Barta normalizability pole and the supplied maximum low
error.  Return a zero radius if the base point is noncontractive; otherwise
store both bracket endpoints and contractions with width at most the supplied
tolerance.

- [ ] **Step 5: Run tests and commit**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_continuum_occupation.py
git add src/chromonic/chapter6_wlc_continuum_occupation.py \
  tests/test_chapter6_wlc_continuum_occupation.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-continuum-occupation.md
git commit -m "feat: sum Chapter 6 continuum WLC occupation"
```

---

### Task 3: Authoritative Continuum Checker

**Files:**
- Create: `scripts/check_chapter6_wlc_continuum_occupation.py`
- Modify: `tests/test_chapter6_wlc_continuum_occupation.py`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-continuum-occupation.md`

**Interfaces:**
- Produces: `Chapter6WLCContinuumOccupationRow`.
- Produces: smoke production row and full Barta-grid/smoothing schedule.

- [ ] **Step 1: Write failing checker tests**

Construct a formula-consistent synthetic row and inject failures in Barta
monotonicity, positive decay, heat-trace ordering, convolution identity,
geometric-tail identity, cap normalization, contraction threshold, radius
bracket, corrected-root provenance, and every claim flag.  Require the checker
to fail at the first named gate.

- [ ] **Step 2: Run checker tests and observe RED**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_continuum_occupation.py -k checker
```

Collection must fail because the checker is absent.

- [ ] **Step 3: Implement smoke/full schedules**

Smoke evaluates the production L60 row.  Full evaluates Barta grids
`5001,10001,20001` at smoothing time `0.6` and smoothing times
`0.4,0.5,0.6,0.8` at grid `20001`.  Require decreasing Barta upper bounds
with grid refinement, every heat trace closed, production contraction below
`0.5`, and a strictly positive continuum low-error radius.

- [ ] **Step 4: Implement claim gates and run production checks**

Require `reference_transfer_enclosed=True`, the other four flags false, and
print the finite shifted cap only as a diagnostic comparison.  Run:

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_continuum_occupation.py --mode smoke
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_continuum_occupation.py --mode full
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_continuum_occupation.py
```

- [ ] **Step 5: Commit the checker**

```bash
git add scripts/check_chapter6_wlc_continuum_occupation.py \
  tests/test_chapter6_wlc_continuum_occupation.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-continuum-occupation.md
git commit -m "test: certify Chapter 6 continuum occupation cap"
```

---

### Task 4: Theorem Record and Push

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-continuum-occupation.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-continuum-occupation.md`

**Interfaces:**
- Consumes: full checker and adjacent regression outputs.
- Produces: continuum theorem, production table, conditional radius, and low-source Newton routing.

- [ ] **Step 1: Record equations and production evidence**

State equations (1)-(19), the Barta and heat-tail assumptions, grid/smoothing
refinement tables, continuum cap and contraction, radius bracket, and exact
claim boundary.  Explain why this replaces finite transfer-cutoff agreement
as the reference cap proof.

- [ ] **Step 2: Run adjacent regressions**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_continuum_occupation.py \
  tests/test_chapter6_wlc_spectrum_rebaseline.py \
  tests/test_chapter6_wlc_shifted_occupation.py \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter5_wlc_infinite.py
```

- [ ] **Step 3: Commit the theorem record**

```bash
git add research_log/2026-07-18-chapter6-wlc-continuum-occupation.md \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-continuum-occupation.md
git commit -m "docs: record Chapter 6 continuum occupation theorem"
```

- [ ] **Step 4: Push and verify**

```bash
git push origin feat/chapter5-annealed-coexistence
```

Verify final local and remote SHAs match, no pull request exists, package paths
are clean, and only unrelated pre-existing paths remain dirty.
