# Chapter 6 Interaction-Weighted Tail Bound Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Derive and execute an explicit interaction-weighted angular-tail bound for the Chapter 6 WLC Fredholm operator, then determine fail-closed whether that universal bound transfers the finite physical margin to the continuum.

**Architecture:** A pure theorem module evaluates the exact Onsager weighted tail, the annealed second-moment envelope, and the positive-block completion inequality. A diagnostic layer consumes the existing Fredholm factorization without promoting its finite source to a continuum certificate. A dedicated checker binds fresh degree-4/8/12 sources to the theorem and preserves an explicit open verdict when low-block, source, and quotient enclosures are absent.

**Tech Stack:** Python 3, NumPy, pytest, existing `chapter6_terminal_theorem` and `chapter6_continuum_fredholm` APIs.

## Global Constraints

- Use only exact factorial recurrence and analytic series remainders; no fitted tail exponent in angular degree.
- Treat finite-source chain moments and tail exponents as diagnostic unless independently enclosed.
- Never set a continuum-certification flag from a finite Galerkin source.
- Keep `continuum_coercivity=OPEN/LOW-BLOCK AND SOURCE ENCLOSURE NOT SUPPLIED` in production output unless a later package supplies those enclosures.
- Preserve all unrelated dirty worktree files and stage only paths listed below.

---

### Task 1: Exact Onsager Tail and Annealed Moment Envelope

**Files:**
- Create: `src/chromonic/chapter6_interaction_tail.py`
- Create: `tests/test_chapter6_interaction_tail.py`

**Interfaces:**
- Consumes: `chapter6_onsager_even_eigenvalue_closed_form(degree)`.
- Produces: `Chapter6OnsagerWeightedTailBound`, `chapter6_onsager_weighted_tail_bound(maximum_degree, terminal_degree=4096)`.
- Produces: `Chapter6AnnealedSecondMomentBound`, `chapter6_annealed_second_moment_bound(molecular_density, tail_exponent)`.

- [x] **Step 1: Write failing exact-tail tests**

Add tests that independently sum the closed-form spectrum and require:

```python
tail = chapter6_onsager_weighted_tail_bound(12, terminal_degree=400)
direct = sum(
    (2 * degree + 1)
    * -chapter6_onsager_even_eigenvalue_closed_form(degree)
    for degree in range(14, 402, 2)
)
assert tail.partial_weighted_tail == pytest.approx(direct, rel=2e-14)
assert direct < tail.recurrence_tail_upper_bound
assert tail.recurrence_tail_upper_bound <= tail.universal_tail_upper_bound
assert tail.universal_tail_upper_bound == pytest.approx(1 / 12 + 1 / 576)
assert tail.closed
```

For every even degree `4..200`, require `0 < -kappa_l <= l**-3`.  Reject booleans, odd degrees, `maximum_degree<2`, and terminal degrees not even and strictly above the cutoff.

- [x] **Step 2: Run the exact-tail subset and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_chapter6_interaction_tail.py -k onsager
```

Expected: collection fails because `chromonic.chapter6_interaction_tail` does not exist.

- [x] **Step 3: Implement the exact weighted-tail enclosure**

Use:

```python
degrees = np.arange(maximum_degree + 2, terminal_degree + 1, 2)
eigenvalues = np.array([
    chapter6_onsager_even_eigenvalue_closed_form(int(degree))
    for degree in degrees
])
weighted_terms = (2.0 * degrees + 1.0) * (-eigenvalues)
partial = float(np.sum(weighted_terms))
remainder = 1.0 / terminal_degree + 1.0 / (4.0 * terminal_degree**2)
recurrence_upper = partial + remainder
universal_upper = (
    1.0 / maximum_degree + 1.0 / (4.0 * maximum_degree**2)
)
```

Freeze all arrays.  `closed` requires positive terms, positive remainder,
`partial < recurrence_upper`, and `recurrence_upper <= universal_upper` within
a binary64 allowance derived from the sum length and scale.

- [x] **Step 4: Write failing annealed-moment tests**

Use a positive three-component geometric mixture:

```python
ratios = np.array([0.2, 0.5, 0.8])
weights = np.array([0.3, 0.4, 0.7])
molecular = np.sum(weights * ratios / (1.0 - ratios) ** 2)
second = np.sum(
    weights * ratios * (1.0 + ratios) / (1.0 - ratios) ** 3
)
bound = chapter6_annealed_second_moment_bound(
    molecular,
    np.log(np.max(ratios)),
)
assert second <= bound.second_length_moment_upper_bound
```

Also require the returned ratio to equal `exp(tail_exponent)` and reject
nonpositive/nonfinite density, booleans, nonnegative/NaN/infinite tail
exponents, and any nonfinite derived bound.

- [x] **Step 5: Implement the annealed second-moment envelope**

Compute exactly:

```python
ratio = math.exp(tail_exponent)
second_upper = molecular_density * (1.0 + ratio) / (1.0 - ratio)
```

Return only finite positive values with status
`chapter6_annealed_second_moment_bound_closed`.

- [x] **Step 6: Run Task 1 tests and commit**

```bash
/usr/bin/python3 -m pytest -q tests/test_chapter6_interaction_tail.py
git add src/chromonic/chapter6_interaction_tail.py \
  tests/test_chapter6_interaction_tail.py
git commit -m "feat: derive Chapter 6 interaction tail bound"
```

Expected: all Task 1 tests pass.

### Task 2: Positive Block Completion and Finite-Source Diagnostic

**Files:**
- Modify: `src/chromonic/chapter6_interaction_tail.py`
- Modify: `tests/test_chapter6_interaction_tail.py`

**Interfaces:**
- Consumes: a closed `Chapter6FredholmFactorization`.
- Produces: `Chapter6PositiveBlockCompletion`, `evaluate_chapter6_positive_block_completion(molecular_density, low_sector_upper_bound, high_sector_upper_bound)`.
- Produces: `Chapter6InteractionTailDiagnostic`, `evaluate_chapter6_interaction_tail_diagnostic(factorization, terminal_degree=4096)`.

- [x] **Step 1: Write failing positive-block tests**

Construct synthetic positive blocks from `X.T @ X`, split them into low/high
sectors, and require the direct maximum eigenvalue to obey:

```python
completion = evaluate_chapter6_positive_block_completion(
    molecular_density=2.5,
    low_sector_upper_bound=0.3,
    high_sector_upper_bound=0.2,
)
assert completion.total_spectral_upper_bound == pytest.approx(0.5)
assert completion.lower_curvature_ratio == pytest.approx(0.5)
assert completion.lower_curvature == pytest.approx(1.25)
assert completion.algebraically_coercive
```

At a sum equal to or above one, require `algebraically_coercive=False` without
clamping the negative lower bound.  Reject booleans, nonpositive density,
negative sector bounds, and nonfinite inputs.

- [x] **Step 2: Run the block subset and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_chapter6_interaction_tail.py -k block
```

Expected: import fails because the block API is absent.

- [x] **Step 3: Implement equation (11)**

Compute:

```python
total = low_sector_upper_bound + high_sector_upper_bound
lower_ratio = 1.0 - total
lower_curvature = molecular_density * lower_ratio
algebraically_coercive = lower_ratio > 0.0
```

The result name and status must say `algebraically`, not `continuum`, because
the function does not validate source provenance or the rotational quotient.

- [x] **Step 4: Write failing production-diagnostic tests**

Build the authoritative degree-4 Fredholm factorization and require:

```python
result = evaluate_chapter6_interaction_tail_diagnostic(factorization, 400)
assert result.observed_second_length_moment > 0.0
assert (
    result.observed_second_length_moment
    <= result.annealed_moment_bound.second_length_moment_upper_bound
)
assert result.observed_moment_tail_bound > 0.0
assert result.scalar_envelope_tail_bound >= result.observed_moment_tail_bound
assert result.finite_physical_margin == pytest.approx(
    factorization.finite_physical_ratio
)
assert not result.low_block_continuum_certified
assert not result.source_continuum_certified
assert not result.quotient_continuum_certified
assert not result.continuum_coercive
```

Replace the source tail exponent by zero, the observed second moment by a value
above its analytic envelope, and the factorization by an open source; each
case must raise a specific `ValueError`.

- [x] **Step 5: Implement the finite-source diagnostic**

Read `M`, `d`, `M_2`, `tail_exponent`, and `L` from the embedded authoritative
state.  Compute:

```python
interaction_scale = 2.0 * d * M
observed_tail = interaction_scale * M_2 * tail.recurrence_tail_upper_bound
envelope_tail = (
    interaction_scale
    * moment_bound.second_length_moment_upper_bound
    * tail.recurrence_tail_upper_bound
)
margin = factorization.finite_physical_ratio
```

Solve the positive root of
`prefactor*(1/L + 1/(4L**2)) < margin`, round upward to the next even degree,
and verify the strict inequality after rounding.  Set all continuum flags and
`continuum_coercive` to false unconditionally.  Status is
`chapter6_interaction_tail_finite_source_diagnostic`.

- [x] **Step 6: Run Task 2 and adjacent theorem tests, then commit**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_interaction_tail.py \
  tests/test_chapter6_continuum_fredholm.py \
  tests/test_chapter6_terminal_theorem.py
git add src/chromonic/chapter6_interaction_tail.py \
  tests/test_chapter6_interaction_tail.py
git commit -m "feat: add Chapter 6 tail completion diagnostic"
```

Expected: all selected tests pass; existing theorem APIs remain unchanged.

### Task 3: Fail-Closed Checker and Theorem Log

**Files:**
- Create: `scripts/check_chapter6_interaction_tail.py`
- Modify: `tests/test_chapter6_interaction_tail.py`
- Create: `research_log/2026-07-18-chapter6-interaction-weighted-tail-bound.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-interaction-weighted-tail-bound.md`

**Interfaces:**
- Produces: `main(argv=None, row_evaluator=...) -> int`.
- Smoke schedule: degree 4.
- Full schedule: degrees 4, 8, 12.

- [x] **Step 1: Write failing checker tests**

Use injected rows to require exact smoke/full schedules and first-failed gates:

```text
row_finite
phase_closed
factorization_closed
tail_closed
moment_envelope
finite_physical_margin
finite_source_only
```

Successful output must include both:

```text
universal_tail_verdict=INSUFFICIENT_AT_TESTED_CUTOFF
continuum_coercivity=OPEN/LOW-BLOCK AND SOURCE ENCLOSURE NOT SUPPLIED
```

An authoritative-source exception must return one with
`first_failed_gate=authoritative_source`.

- [x] **Step 2: Run checker tests and observe RED**

```bash
/usr/bin/python3 -m pytest -q tests/test_chapter6_interaction_tail.py -k checker
```

Expected: collection fails because the checker module is absent.

- [x] **Step 3: Implement the production checker**

Reuse the fresh source schedule and continuation field from
`check_chapter6_continuum_fredholm.py`.  Each row records `L`, `M`, observed and
bounded `M_2`, recurrence and universal weighted tails, observed/envelope
interaction bounds, finite margin, bound-to-margin ratios, first possible even
cutoff, all source closure booleans, and all false continuum-certification
booleans.  Fail before printing success if any row violates a gate.

- [x] **Step 4: Write the theorem and evidence log**

Derive equations (1)--(11), including the nonzero-spectrum equivalence,
covariance Schur-complement domination, geometric moment envelope,
addition-theorem tail, central-binomial `l^-3` bound, and positive-block
completion.  Include the fresh degree-4/8/12 table and state why the universal
bound cannot yet certify continuum coercivity.

- [x] **Step 5: Run final production and regression verification**

```bash
PYTHONPATH=src /usr/bin/python3 scripts/check_chapter6_interaction_tail.py --mode smoke
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_interaction_tail.py \
  tests/test_chapter6_continuum_fredholm.py \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter6_spherical_wlc_generalized_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
PYTHONPATH=src /usr/bin/python3 scripts/check_chapter6_interaction_tail.py --mode full
```

Expected: every command exits zero, while the production checker retains the
explicit open continuum verdict.

- [x] **Step 6: Request independent review and close findings**

Review the Birman-Schwinger factorization, covariance order after activity
elimination, spherical-harmonic normalization, exact series remainder,
positive-block inequality, source provenance, and all claim boundaries.
Address every Critical and Important finding with a RED/GREEN test cycle and
rerun Step 5.

- [x] **Step 7: Commit and push**

```bash
git add scripts/check_chapter6_interaction_tail.py \
  tests/test_chapter6_interaction_tail.py \
  research_log/2026-07-18-chapter6-interaction-weighted-tail-bound.md \
  docs/superpowers/plans/2026-07-18-chapter6-interaction-weighted-tail-bound.md
git commit -m "research: bound Chapter 6 interaction-weighted tail"
git push origin feat/chapter5-annealed-coexistence
```

Verify local and remote branch SHAs match.  Do not create a pull request.
