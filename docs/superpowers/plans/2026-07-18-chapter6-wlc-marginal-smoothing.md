# Chapter 6 WLC Marginal Smoothing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and verify the second-length-moment WLC marginal theorem that improves the ordered Chapter 6 interaction tail to `L^-3`, together with the exact isotropic `L^-5` baseline and a fail-closed degree-4/8/12 production diagnostic.

**Architecture:** A focused theorem module separates pure scalar tail bounds from finite transfer-spectrum reconstruction and from diagnostics tied to a Fredholm source.  A checker regenerates authoritative phase sources and reports both the finite high-tail verdict and all still-open continuum enclosures.  Tests independently verify the geometric divided difference, isotropic path integral, theorem constants, and checker gates.

**Tech Stack:** Python 3, NumPy, pytest, existing `chapter6_spherical_wlc`, `chapter6_terminal_theorem`, `chapter6_continuum_fredholm`, and Chapter 6 source checkers.

## Global Constraints

- Use the exact Onsager eigenvalue at the first unresolved even degree and the established inverse-cube envelope; do not fit angular decay.
- Keep the ordered `p_2` bound and the isotropic WLC bound separate.
- Never clip negative values of a finite harmonic marginal.
- Never promote a finite Galerkin maximum of `p_2` to a continuum-certified cap.
- Keep source, marginal-cap, low-block, quotient, and continuum-coercivity flags false unless independently enclosed by a later package.
- Treat pointwise finite-Galerkin negativity as a reported diagnostic, not as a production-check failure.
- Preserve all unrelated dirty worktree files and stage only paths named in this plan.

---

### Task 1: Pure Ordered and Isotropic Tail Theorems

**Files:**
- Create: `src/chromonic/chapter6_wlc_marginal_smoothing.py`
- Create: `tests/test_chapter6_wlc_marginal_smoothing.py`

**Interfaces:**
- Consumes: `chapter6_onsager_even_eigenvalue_closed_form(degree)`.
- Produces: `Chapter6OrderedMarginalTailBound`.
- Produces: `chapter6_ordered_marginal_tail_bound(maximum_degree, molecular_density, angular_excluded_scale, second_length_moment, density_cap)`.
- Produces: `Chapter6IsotropicWLCTailBound`.
- Produces: `chapter6_isotropic_wlc_tail_bound(maximum_degree, molecular_density, angular_excluded_scale, persistence_length)`.

- [x] **Step 1: Write failing ordered-tail tests**

Add tests that import the absent module and require:

```python
result = chapter6_ordered_marginal_tail_bound(
    maximum_degree=12,
    molecular_density=2.0,
    angular_excluded_scale=0.7,
    second_length_moment=9.0,
    density_cap=3.0,
)
degree = 14
exact = (
    2.0 * 0.7 * 2.0 * 9.0 * 3.0
    * -chapter6_onsager_even_eigenvalue_closed_form(degree)
)
inverse_cube = 2.0 * 0.7 * 2.0 * 9.0 * 3.0 / degree**3
assert result.next_even_degree == degree
assert result.exact_spectrum_tail_bound == pytest.approx(exact)
assert result.inverse_cube_tail_bound == pytest.approx(inverse_cube)
assert result.exact_spectrum_tail_bound <= result.inverse_cube_tail_bound
assert result.closed
```

Reject booleans, odd or sub-minimal cutoffs, nonpositive/nonfinite `M`, `d`,
`M_2`, and `P_2`.  Require all returned arrays or scalars to be finite and
the status to be `chapter6_ordered_marginal_tail_bound_closed`.

- [x] **Step 2: Run ordered-tail tests and observe RED**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py -k ordered
```

Expected: collection fails because
`chromonic.chapter6_wlc_marginal_smoothing` does not exist.

- [x] **Step 3: Implement the ordered-tail theorem**

Create immutable result types and validate scalars without accepting booleans.
Compute:

```python
next_degree = maximum_degree + 2
magnitude = -chapter6_onsager_even_eigenvalue_closed_form(next_degree)
prefactor = (
    2.0
    * angular_excluded_scale
    * molecular_density
    * second_length_moment
    * density_cap
)
exact_tail = prefactor * magnitude
inverse_cube_tail = prefactor / next_degree**3
```

Set `closed` only when `0 < magnitude <= next_degree**-3` within a binary64
allowance and both bounds are finite, positive, and ordered.

- [x] **Step 4: Write failing isotropic-tail tests**

Require:

```python
result = chapter6_isotropic_wlc_tail_bound(
    maximum_degree=8,
    molecular_density=1.7,
    angular_excluded_scale=0.7,
    persistence_length=10.0,
)
degree = 10
omega = degree * (degree + 1.0) / 20.0
susceptibility = 2.0 * 1.7 / omega
exact = (
    2.0 * 0.7 * 1.7
    * -chapter6_onsager_even_eigenvalue_closed_form(degree)
    * susceptibility
)
inverse_cube = 8.0 * 0.7 * 1.7**2 * 10.0 / (
    degree**4 * (degree + 1.0)
)
assert result.diffusion_rate == pytest.approx(omega)
assert result.susceptibility_upper_bound == pytest.approx(susceptibility)
assert result.exact_spectrum_tail_bound == pytest.approx(exact)
assert result.inverse_cube_tail_bound == pytest.approx(inverse_cube)
assert result.closed
```

Independently choose positive finite chain densities `rho_n` and verify

```python
direct = 2.0 * np.sum(
    rho * (lengths / omega - (1.0 - np.exp(-omega * lengths)) / omega**2)
)
assert direct <= result.susceptibility_upper_bound
```

where `molecular_density=np.sum(rho*lengths)`.  Reject the same invalid degree
and scalar domains as the ordered theorem.

- [x] **Step 5: Run isotropic tests and observe RED**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py -k isotropic
```

Expected: imports succeed after Step 3, but fail because the isotropic API is
absent.

- [x] **Step 6: Implement the isotropic theorem and run Task 1 tests**

Use:

```python
omega = next_degree * (next_degree + 1.0) / (2.0 * persistence_length)
susceptibility_upper = 2.0 * molecular_density / omega
exact_tail = (
    2.0
    * angular_excluded_scale
    * molecular_density
    * onsager_magnitude
    * susceptibility_upper
)
inverse_cube_tail = (
    8.0
    * angular_excluded_scale
    * molecular_density**2
    * persistence_length
    / (next_degree**4 * (next_degree + 1.0))
)
```

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py
```

Expected: all current tests pass.

- [x] **Step 7: Commit Task 1**

```bash
git add src/chromonic/chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter6_wlc_marginal_smoothing.py
git commit -m "feat: derive Chapter 6 WLC smoothing tails"
```

---

### Task 2: Transfer-Spectrum Second-Moment Marginal

**Files:**
- Modify: `src/chromonic/chapter6_wlc_marginal_smoothing.py`
- Modify: `tests/test_chapter6_wlc_marginal_smoothing.py`

**Interfaces:**
- Consumes: `Chapter6SphericalWLCPopulation`.
- Produces: `Chapter6SecondMomentMarginal`.
- Produces: `evaluate_chapter6_second_moment_marginal(population, reconstruction_tolerance=5e-10)`.

- [x] **Step 1: Write a failing independent finite-length reconstruction test**

Build a degree-two full-sphere basis with an axisymmetric nonzero field, then
evaluate a normalizable population.  Independently compute the truncated
sum through `n=160`:

```python
for n in range(1, 161):
    exponential = np.exp(n * exponents)
    gaps = exponents[:, None] - exponents[None, :]
    divided = np.empty_like(gaps)
    np.divide(
        exponential[:, None] - exponential[None, :],
        gaps,
        out=divided,
        where=gaps != 0.0,
    )
    divided[gaps == 0.0] = n * exponential[gaps.diagonal() == 0.0]
    direct += n * amplitude * np.einsum(
        "i,j,ij,cij->c",
        projections,
        projections,
        divided,
        transformed_gaunt,
    )
```

Use explicit diagonal indexing in the actual test rather than relying on the
illustrative boolean assignment above.  Require the infinite divided-mass
result to agree with the truncated direct sum to `2e-11` relative tolerance.

- [x] **Step 2: Run the reconstruction test and observe RED**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py \
  -k second_moment_marginal_matches_direct_length_sum
```

Expected: fail because `evaluate_chapter6_second_moment_marginal` is absent.

- [x] **Step 3: Implement the divided-mass reconstruction**

For `x=gamma-lambda`, compute:

```python
ratio = np.exp(x)
denominator = -np.expm1(x)
mass = ratio / denominator**2
second = ratio * (1.0 + ratio) / denominator**3
gap = x[:, None] - x[None, :]
near = np.abs(gap) <= np.sqrt(eps) * np.maximum(
    np.minimum(np.abs(x[:, None]), np.abs(x[None, :])),
    tiny,
)
divided_mass = (mass[:, None] - mass[None, :]) / gap
divided_mass[near] = second(0.5 * (x_i + x_j))[near]
```

Transform every Gaunt tensor through the transfer eigenvectors and evaluate
equation (9).  Normalize by `population.second_length_moment`, reconstruct on
the source quadrature, and return read-only arrays.  Record rather than clip
the minimum density.

- [x] **Step 4: Write failing normalization and validation tests**

Require:

```python
result = evaluate_chapter6_second_moment_marginal(population)
assert result.weighted_harmonic_densities[0] == pytest.approx(
    population.second_length_moment,
    rel=5e-12,
)
assert result.normalized_harmonic_coefficients[0] == pytest.approx(1.0)
assert np.dot(
    result.quadrature_values,
    population.propagator.basis.quadrature.weights,
) == pytest.approx(1.0, abs=5e-12)
assert result.observed_density_cap == pytest.approx(
    np.max(result.quadrature_values)
)
assert result.algebraically_closed
assert not result.spectral_exponents.flags.writeable
assert not result.weighted_harmonic_densities.flags.writeable
assert not result.quadrature_values.flags.writeable
```

Replace the population second moment with a mismatched value and require a
`RuntimeError`.  Reject wrong input types, nonpositive/nonfinite tolerance,
nonnegative tail exponents, and nonfinite embedded arrays.

- [x] **Step 5: Implement validation and run Task 2 tests**

Set `algebraically_closed` from finite reconstruction, normalization, and
array-finiteness tolerances only.  Set `pointwise_nonnegative` separately
using a binary64-scaled zero allowance.  Use statuses
`chapter6_second_moment_marginal_reconstructed` and
`chapter6_second_moment_marginal_reconstruction_failed`.

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py
```

Expected: all Task 1-2 tests pass.

- [x] **Step 6: Commit Task 2**

```bash
git add src/chromonic/chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter6_wlc_marginal_smoothing.py
git commit -m "feat: reconstruct Chapter 6 WLC weighted marginal"
```

---

### Task 3: Fredholm Diagnostic and Fail-Closed Production Checker

**Files:**
- Modify: `src/chromonic/chapter6_wlc_marginal_smoothing.py`
- Create: `scripts/check_chapter6_wlc_marginal_smoothing.py`
- Modify: `tests/test_chapter6_wlc_marginal_smoothing.py`

**Interfaces:**
- Consumes: a closed `Chapter6FredholmFactorization`.
- Produces: `Chapter6MarginalSmoothingDiagnostic`.
- Produces: `evaluate_chapter6_marginal_smoothing_diagnostic(factorization)`.
- Produces: checker `main(argv=None, row_evaluator=...) -> int`.

- [x] **Step 1: Write a failing degree-four diagnostic test**

Regenerate the authoritative degree-four source, factor it, and require:

```python
result = evaluate_chapter6_marginal_smoothing_diagnostic(factorization)
assert result.marginal.algebraically_closed
assert result.ordered_tail.closed
assert result.isotropic_baseline.closed
assert result.finite_physical_margin == pytest.approx(
    factorization.finite_physical_ratio
)
assert result.inverse_cube_bound_to_margin > 1.0
assert not result.finite_tail_submargin
assert not result.source_continuum_certified
assert not result.marginal_cap_continuum_certified
assert not result.low_block_continuum_certified
assert not result.quotient_continuum_certified
assert not result.continuum_coercive
```

Replace the factorization with an open source and require `ValueError`.  Replace
the embedded phase by a nonstationary residual, a nonnormalizable population,
and a density mismatch; each must fail before producing a diagnostic.

- [x] **Step 2: Run the diagnostic subset and observe RED**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py -k diagnostic
```

Expected: fail because the diagnostic API is absent.

- [x] **Step 3: Implement the finite-source diagnostic**

Extract the phase from
`factorization.source.source.reduced_hessian.source`.  Require stationarity,
closed pressure identity, a negative tail exponent, matching positive density,
and a closed Fredholm factorization.  Evaluate the marginal and both pure
tail theorems.  Compute:

```python
exact_ratio = ordered.exact_spectrum_tail_bound / finite_margin
inverse_cube_ratio = ordered.inverse_cube_tail_bound / finite_margin
finite_tail_submargin = inverse_cube_ratio < 1.0
```

Set all five continuum flags false unconditionally.  Return status
`chapter6_marginal_smoothing_finite_source_diagnostic`.

- [x] **Step 4: Write failing checker schedule and gate tests**

Define a row dataclass containing source scalars, marginal errors/extrema,
both ordered bounds, isotropic bound, finite margin and ratios, finite
positivity/submargin flags, and all continuum flags.  Inject rows to require:

```python
assert checker.main(["--mode", "smoke"], row_evaluator=fake) == 0
assert called_degrees == [4]
assert checker.main(["--mode", "full"], row_evaluator=fake) == 0
assert called_degrees == [4, 8, 12]
```

Independently mutate each of these gates and require exit code one with the
matching `first_failed_gate`: row finiteness, expected degree, phase/factor
closure, marginal reconstruction, exact formula, inverse-cube formula,
isotropic formula, ratio identity, finite-source boundary, and schedule.
Pointwise negativity must not fail the row.

- [x] **Step 5: Run checker tests and observe RED**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py -k checker
```

Expected: import fails because the checker does not exist.

- [x] **Step 6: Implement the production checker**

Reuse the existing Chapter 6 generalized-stability refinement schedule and
the authoritative axial source solver.  Continue the prior axial field into
the next cutoff.  Rebuild axisymmetric stability, generalized stability, and
Fredholm factorization before evaluating the new diagnostic.  Print one row
per cutoff and final lines exactly separating:

```text
finite_interaction_high_tail=INSUFFICIENT_AT_L4_L8/SUBMARGIN_AT_L12
finite_marginal_positivity=NOT_CLOSED_AT_TESTED_CUTOFFS
continuum_coercivity=OPEN/SOURCE MARGINAL-CAP LOW-BLOCK AND QUOTIENT ENCLOSURES NOT SUPPLIED
```

The smoke run must say that complete refinement was skipped.  Catch numerical
source errors, print `first_failed_gate=authoritative_source`, and return one.

- [x] **Step 7: Run Task 3 tests and smoke checker**

Run:

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py
PYTHONPATH=src:. /usr/bin/python3 \
  scripts/check_chapter6_wlc_marginal_smoothing.py --mode smoke
```

Expected: tests pass; smoke checker passes one `L=4` row and preserves the open
continuum verdict.

- [x] **Step 8: Commit Task 3**

```bash
git add src/chromonic/chapter6_wlc_marginal_smoothing.py \
  scripts/check_chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter6_wlc_marginal_smoothing.py
git commit -m "feat: gate Chapter 6 WLC marginal smoothing"
```

---

### Task 4: Theorem Log, Full Production Evidence, and Regression Gate

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-marginal-smoothing.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-marginal-smoothing.md`

**Interfaces:**
- Consumes: full checker output and all theorem APIs from Tasks 1-3.
- Produces: a reviewer-facing derivation, production table, and exact claim boundary.

- [x] **Step 1: Run the full production checker**

```bash
PYTHONPATH=src:. /usr/bin/python3 \
  scripts/check_chapter6_wlc_marginal_smoothing.py --mode full
```

Expected: three authoritative rows close; constant-mode and normalization
errors are within tolerance; finite pointwise positivity remains open;
inverse-cube tail ratios are above one at `L=4,8` and below one at `L=12`;
continuum coercivity remains explicitly open.

- [x] **Step 2: Write the theorem log from fresh output**

Derive equations (1)-(12) from the design without copying exploratory numbers.
Record the fresh `L=4,8,12` table, explain the finite-harmonic negative ringing,
and state the exact boundary:

```text
the finite-persistence occupation marginal supplies an L^-3 ordered high-tail
mechanism, but the finite p2 maximum is not a continuum cap and therefore does
not certify continuum coercivity.
```

Also record the isotropic `L^-5` theorem and identify loss of a uniform `P_2`
cap as the rigid-limit singular mechanism.

- [x] **Step 3: Run related regression suites**

```bash
/usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter6_interaction_tail.py \
  tests/test_chapter6_continuum_fredholm.py \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter6_spherical_wlc_generalized_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
```

Expected: all selected tests pass.  Existing macOS Accelerate warnings may be
reported but must not be suppressed by production code.

- [x] **Step 4: Self-review formulas and claim flags**

Verify directly in the diff:

- the divided difference uses `mass` off diagonal and `second` on diagonal;
- the pathwise weight is one additional factor of chain length;
- the ordered bound uses an operator maximum at `L+2`, not a degree sum;
- the isotropic factors are `2`, `4`, and `8` as in equations (11)-(12);
- no finite positivity defect is clipped;
- no finite-source flag implies continuum certification;
- no unrelated dirty path is staged.

- [x] **Step 5: Mark plan checkboxes complete and commit documentation**

```bash
git add research_log/2026-07-18-chapter6-wlc-marginal-smoothing.md \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-marginal-smoothing.md
git commit -m "docs: record Chapter 6 WLC smoothing theorem"
```

- [ ] **Step 6: Verify exact package and push the branch**

```bash
git diff --check HEAD~4..HEAD
git status --short
git log -4 --oneline
git push origin feat/chapter5-annealed-coexistence
git rev-parse HEAD
git rev-parse origin/feat/chapter5-annealed-coexistence
```

Expected: local and remote SHAs match.  Unrelated pre-existing dirty files may
remain, but none are part of the staged or committed package.  Do not create a
pull request; the branch itself is the deliverable.
