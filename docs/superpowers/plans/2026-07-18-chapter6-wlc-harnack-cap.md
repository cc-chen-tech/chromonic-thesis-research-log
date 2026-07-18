# Chapter 6 WLC Harnack Cap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove and verify a source-independent finite-flexibility cap on the exact Chapter 6 second-moment WLC angular marginal, then quantify its production sharpness and rigid-limit loss of control.

**Architecture:** A focused pure module separates a global apolar heat-kernel enclosure, the stationary field-oscillation theorem, and the semigroup Harnack cap. A checker combines these pure results with authoritative `L=4,8,12` marginal-smoothing rows without promoting any finite source to a continuum certificate.

**Tech Stack:** Python 3, NumPy, pytest, existing `chapter6_wlc_marginal_smoothing` theorem and production source checker.

## Global Constraints

- Do not assume the extremum locations of the `RP^2` heat kernel.
- Enclose the entire `x in [0,1]` interval using a derivative cover and analytic spectral tail.
- Use `B=M(2d+3u/2)`; do not fit field oscillation from the finite source.
- Call finite candidate-time minimization a best tested bound, not a continuous optimum.
- A finite but large Harnack cap closes the regularization theorem and does not close continuum coercivity.
- Keep source, low-block, quotient, and continuum-coercivity flags false.
- Preserve unrelated dirty worktree files and stage only paths named in this plan.

---

### Task 1: Global Apolar Heat-Kernel Enclosure

**Files:**
- Create: `src/chromonic/chapter6_wlc_harnack_cap.py`
- Create: `tests/test_chapter6_wlc_harnack_cap.py`

**Interfaces:**
- Produces: `Chapter6ApolarHeatKernelEnclosure`.
- Produces: `chapter6_apolar_heat_kernel_enclosure(contour_time, persistence_length, terminal_degree=40, grid_points=65537)`.

- [x] **Step 1: Write failing heat-kernel tests**

Test a moderate diffusion time and independently construct

```python
coefficients[degrees] = (
    (2 * degrees + 1)
    * np.exp(-a * degrees * (degrees + 1))
)
direct = np.polynomial.legendre.legval(dense_grid, coefficients)
assert result.lower_bound <= np.min(direct)
assert result.upper_bound >= np.max(direct)
assert result.ratio_upper_bound >= np.max(direct) / np.min(direct)
assert result.closed
```

Also require the exact derivative sum, analytic tail formula, positive lower
bound, and immutable sampled values.  Reject booleans, nonpositive times and
persistence lengths, odd or too-small terminal degrees, too-small grid
counts, and cutoffs that violate `a(2N+1)^2>=2`.

- [x] **Step 2: Run the heat-kernel tests and observe RED**

Run:

```bash
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_harnack_cap.py -k heat_kernel
```

Expected: collection fails because `chapter6_wlc_harnack_cap` does not exist.

- [x] **Step 3: Implement the interval enclosure**

Build the even coefficient vector through `N`, evaluate it on the uniform
cover with `np.polynomial.legendre.legval`, and compute

```python
tail = np.exp(-a * N * (N + 1.0)) / a
derivative = np.sum(
    coefficients[degrees] * degrees * (degrees + 1.0) / 2.0
)
cover = derivative / (2.0 * (grid_points - 1))
allowance = 4096.0 * eps * max(1.0, sum_abs, sampled_abs_max)
lower = sampled_min - cover - tail - allowance
upper = sampled_max + cover + tail + allowance
ratio = upper / lower
```

Close only when the monotone-tail condition holds and all values are finite,
ordered, and strictly positive where required.

- [x] **Step 4: Run Task 1 tests and commit**

Run the same focused command and require all selected tests to pass.  Then:

```bash
git add src/chromonic/chapter6_wlc_harnack_cap.py \
  tests/test_chapter6_wlc_harnack_cap.py
git commit -m "feat: enclose Chapter 6 apolar heat kernel"
```

---

### Task 2: Field Oscillation and Harnack Marginal Cap

**Files:**
- Modify: `src/chromonic/chapter6_wlc_harnack_cap.py`
- Modify: `tests/test_chapter6_wlc_harnack_cap.py`

**Interfaces:**
- Produces: `Chapter6SelfConsistentFieldOscillationBound`.
- Produces: `chapter6_self_consistent_field_oscillation_bound(molecular_density, angular_excluded_scale, maier_saupe_strength)`.
- Produces: `Chapter6WLCHarnackMarginalCap`.
- Produces: `chapter6_wlc_harnack_marginal_cap(field_oscillation_bound, contour_time, persistence_length, terminal_degree=40, grid_points=65537)`.

- [x] **Step 1: Write failing field-bound tests**

Require

```python
result = chapter6_self_consistent_field_oscillation_bound(2.75, 0.7, 0.4)
assert result.onsager_contribution == pytest.approx(2 * 0.7 * 2.75)
assert result.maier_saupe_contribution == pytest.approx(1.5 * 0.4 * 2.75)
assert result.oscillation_upper_bound == pytest.approx(5.5)
assert result.closed
```

Allow zero Maier-Saupe strength and reject invalid scalar domains.

- [x] **Step 2: Run the field tests and observe RED**

Run:

```bash
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_harnack_cap.py -k field_oscillation
```

Expected: fail because the field-bound API is absent.

- [x] **Step 3: Implement the exact range bound**

Return the two nonnegative contributions and their sum using
`M(2d+3u/2)`.  Record the kernel ranges `[0,1]` and `[-1/2,1]` in the result
type so checker formula validation does not rely on duplicated literals.

- [x] **Step 4: Write failing Harnack identity tests**

Require

```python
cap = chapter6_wlc_harnack_marginal_cap(field, 1.5, 10.0)
expected_log_ratio = 1.5 * field.oscillation_upper_bound + np.log(
    cap.heat_kernel.ratio_upper_bound
)
assert cap.log_semigroup_ratio_bound == pytest.approx(expected_log_ratio)
assert cap.log_marginal_density_cap == pytest.approx(2 * expected_log_ratio)
assert cap.marginal_density_cap == pytest.approx(np.exp(2 * expected_log_ratio))
assert cap.finite_flexibility_regularized
```

Reject malformed field objects and any nonfinite or overflowed cap.

- [x] **Step 5: Run the Harnack tests and observe RED**

Run the focused `-k harnack` test selection and require a missing-API failure.

- [x] **Step 6: Implement the semigroup cap and run Task 2 tests**

Compose the field and heat-kernel results, evaluate the logarithmic identities
first, and exponentiate only after checking against `log(float_max)`.  Require
all Chapter 6 Harnack tests to pass.

- [x] **Step 7: Commit Task 2**

```bash
git add src/chromonic/chapter6_wlc_harnack_cap.py \
  tests/test_chapter6_wlc_harnack_cap.py
git commit -m "feat: derive Chapter 6 WLC Harnack cap"
```

---

### Task 3: Finite Mixing-Time Schedule and Rigid Trend

**Files:**
- Modify: `src/chromonic/chapter6_wlc_harnack_cap.py`
- Modify: `tests/test_chapter6_wlc_harnack_cap.py`

**Interfaces:**
- Produces: `Chapter6WLCHarnackSchedule`.
- Produces: `evaluate_chapter6_wlc_harnack_schedule(field_oscillation_bound, persistence_length, contour_times, terminal_degree=40, grid_points=65537)`.

- [x] **Step 1: Write failing schedule tests**

Use candidate times `(1.5, 1.75, 2.0)` and require one result per candidate,
the minimum finite cap to be selected by exact index, read-only candidate
arrays, and status `chapter6_wlc_harnack_schedule_closed`.  Reject empty,
duplicated, unsorted, nonfinite, or nonpositive schedules.

- [x] **Step 2: Run the schedule tests and observe RED**

Run the focused `-k schedule` selection and require a missing-API failure.

- [x] **Step 3: Implement schedule selection**

Evaluate every declared candidate independently, require every candidate to
close, select `argmin(log_marginal_density_cap)`, and retain the full tuple of
immutable result objects.

- [x] **Step 4: Write and run a rigid-trend test**

At fixed field bound and candidate schedule, compare `l_p=(2,5,10)` and
require the best tested cap to increase strictly.  This is a tested trend on
the declared schedule, not a proof of global monotonicity.

- [x] **Step 5: Run all module tests and commit**

```bash
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_harnack_cap.py
git add src/chromonic/chapter6_wlc_harnack_cap.py \
  tests/test_chapter6_wlc_harnack_cap.py
git commit -m "feat: optimize Chapter 6 Harnack schedule"
```

---

### Task 4: Production Checker

**Files:**
- Create: `scripts/check_chapter6_wlc_harnack_cap.py`
- Modify: `tests/test_chapter6_wlc_harnack_cap.py`

**Interfaces:**
- Consumes: authoritative marginal rows from `check_chapter6_wlc_marginal_smoothing`.
- Produces: `Chapter6WLCHarnackCapRow`.
- Produces: fail-closed CLI with `--mode smoke|full`.

- [x] **Step 1: Write failing production-row and checker tests**

Require one smoke row and three full rows.  For every row independently
recompute `B_univ`, the selected Harnack cap, and the ordered tail using
`chapter6_ordered_marginal_tail_bound`.  Inject replacements that corrupt the
field formula, heat-kernel lower bound, cap identity, schedule index,
tail-to-margin ratio, finite-flexibility flag, and continuum flags; each must
return nonzero with a named first failed gate.

- [x] **Step 2: Run checker tests and observe RED**

Run the checker-focused tests and require import failure because the checker
does not exist.

- [x] **Step 3: Implement the checker**

Use fixed production controls `d=0.7`, `u=0.4`, `l_p=10`, terminal degree
`40`, grid points `65537`, and candidate times `1.20,1.25,...,2.20`.
For each authoritative row report the universal cap, observed-cap ratio,
universal ordered tail, and universal tail-to-finite-margin ratio.  Require
all theorem formulas to close while keeping source, low-block, quotient, and
continuum-coercivity flags false.

- [x] **Step 4: Run smoke checker and tests**

```bash
PYTHONPATH=src /usr/bin/python3 scripts/check_chapter6_wlc_harnack_cap.py \
  --mode smoke
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_harnack_cap.py
```

Require both commands to exit zero.

- [x] **Step 5: Commit Task 4**

```bash
git add scripts/check_chapter6_wlc_harnack_cap.py \
  tests/test_chapter6_wlc_harnack_cap.py
git commit -m "test: gate Chapter 6 WLC Harnack cap"
```

---

### Task 5: Theorem Log and Final Verification

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-harnack-cap.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-harnack-cap.md`

**Interfaces:**
- Consumes: full checker output and all package tests.
- Produces: reviewer-facing theorem statement, production table, and next-gap routing.

- [x] **Step 1: Run the full production checker**

```bash
PYTHONPATH=src /usr/bin/python3 scripts/check_chapter6_wlc_harnack_cap.py \
  --mode full
```

Record exact `L=4,8,12` values and the rigid-trend verdict.

- [x] **Step 2: Write the theorem log**

State equations (1)-(17), explain why the proof avoids an `RP^2` monotonicity
assumption, report the production cap and insufficiency for coercivity, and
route the next package to a posteriori stationary-source plus low-block and
Goldstone-quotient enclosure.

- [x] **Step 3: Run package and adjacent regression tests**

```bash
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_harnack_cap.py \
  tests/test_chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter6_continuum_fredholm.py
```

Require zero failures.

- [x] **Step 4: Mark the implementation and theorem log complete and commit**

After Steps 1-3 are verified, commit the implementation record:

```bash
git add docs/superpowers/specs/2026-07-18-chapter6-wlc-harnack-cap-design.md \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-harnack-cap.md \
  research_log/2026-07-18-chapter6-wlc-harnack-cap.md
git commit -m "docs: record Chapter 6 WLC Harnack theorem"
```

- [ ] **Step 5: Push the deliverable branch**

```bash
git push origin feat/chapter5-annealed-coexistence
```

Do not create a pull request.  Verify local and remote branch SHAs match and
that only unrelated pre-existing paths remain dirty.
