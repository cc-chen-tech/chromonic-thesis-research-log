# Chapter 6 WLC Projected-Source Tail Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove explicit continuum tails for the exact axisymmetric WLC source and quantify the low-mode error radius required to promote the production projected source to an isolated, normalizable continuum transfer generator.

**Architecture:** A pure theorem module separates unconditional stationary-field tails, conditional projected-generator isolation, and finite source-lift diagnostics. A production checker refines the fixed-density axisymmetric source at `L=12,16,20` while keeping every unavailable continuum-source and sharp-marginal flag false.

**Tech Stack:** Python 3, NumPy, pytest, existing Chapter 5 infinite-length WLC phase solver, Chapter 6 Onsager spectrum, Harnack cap, and authoritative source checker.

## Global Constraints

- Use exact Onsager eigenvalues through a declared summation terminal and analytic even-tail remainders beyond it.
- Use the normalized axisymmetric basis `sqrt(2l+1) P_l`.
- Compute the projected-field cross block exactly in a degree-`2L` Gaunt basis.
- Treat the low-mode field radius and activity-multiplier radius as uncertified production inputs.
- Never promote a finite polynomial `p_2` cap to a continuum marginal cap.
- Never set continuum source, exact normalizability, or continuum coercivity true.
- Preserve unrelated dirty worktree files and stage only paths named here.

---

### Task 1: Exact Axisymmetric Source Tail

**Files:**
- Create: `src/chromonic/chapter6_wlc_source_tail.py`
- Create: `tests/test_chapter6_wlc_source_tail.py`

**Interfaces:**
- Produces: `Chapter6AxisymmetricSourceTailBound`.
- Produces: `chapter6_axisymmetric_source_tail_bound(maximum_degree, molecular_density, angular_excluded_scale, summation_terminal_degree=2000)`.

- [x] **Step 1: Write failing source-tail tests**

Independently sum exact eigenvalues from `L+2` through `T`, add the analytic
remainders, and require exact equality with the returned coefficient, `L^2`,
and `L^infinity` bounds.  Require the first omitted coefficient bound

```python
2 * d * M * abs(kappa(L+2)) * np.sqrt(2*(L+2)+1)
```

and reject booleans, odd cutoffs, nonpositive `M,d`, odd or insufficient
terminal degrees, and nonfinite inputs.

- [x] **Step 2: Run source-tail tests and observe RED**

```bash
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_source_tail.py -k source_tail
```

Expected: collection fails because the module does not exist.

- [x] **Step 3: Implement equations (4)-(8)**

Use `chapter6_onsager_even_eigenvalue_closed_form` for the finite sum and the
closed even-tail integrals from the design.  Return immutable degree and
eigenvalue arrays and close only when exact sums are below their inverse-cube
envelopes within binary64 allowance.

- [x] **Step 4: Run Task 1 tests and commit**

```bash
git add src/chromonic/chapter6_wlc_source_tail.py \
  tests/test_chapter6_wlc_source_tail.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-source-tail.md
git commit -m "feat: derive Chapter 6 stationary source tails"
```

---

### Task 2: Conditional Projected-Generator Isolation

**Files:**
- Modify: `src/chromonic/chapter6_wlc_source_tail.py`
- Modify: `tests/test_chapter6_wlc_source_tail.py`

**Interfaces:**
- Produces: `Chapter6ProjectedGeneratorIsolation`.
- Produces: `evaluate_chapter6_projected_generator_isolation(maximum_degree, field_coefficients, molecular_density, angular_excluded_scale, persistence_length, lambda_effective, low_mode_error_bound=0.0, summation_terminal_degree=2000)`.

- [x] **Step 1: Write failing zero-field block tests**

For a degree-20 zero projected field, independently require the low generator
eigenvalues, zero cross block, zero Ritz residual and Temple correction, the
high diffusion bound, and equations (18)-(21).  Verify that the result remains
conditional even when its gap and supplied-multiplier tail margin are positive.

- [x] **Step 2: Run generator tests and observe RED**

Run `-k projected_generator` and require a missing-API failure.

- [x] **Step 3: Implement the block and Temple enclosure**

Build degree-`L` and degree-`2L` axisymmetric bases.  Compute `A_PP`, the exact
cross block `B`, coefficient `L^infinity` bound, `alpha`, `beta`, Ritz residual,
Temple correction, total potential uncertainty, conditional gap, exponent
upper bound, and admissible low-mode radii.  Reject a nonpositive finite
isolation gap instead of dividing by it.

- [x] **Step 4: Write malformed-field and uncertainty tests**

Reject wrong field shape, nonfinite values, negative uncertainty, invalid
persistence or multiplier, and source-tail controls that do not match the
projected degree.  Require increasing low-mode uncertainty to decrease both
conditional margins exactly one-for-one or two-for-one as specified.

- [x] **Step 5: Run Task 2 tests and commit**

```bash
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_source_tail.py
git add src/chromonic/chapter6_wlc_source_tail.py \
  tests/test_chapter6_wlc_source_tail.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-source-tail.md
git commit -m "feat: enclose Chapter 6 projected transfer generator"
```

---

### Task 3: Finite Marginal and Source-Lift Diagnostic

**Files:**
- Modify: `src/chromonic/chapter6_wlc_source_tail.py`
- Modify: `tests/test_chapter6_wlc_source_tail.py`

**Interfaces:**
- Produces: `Chapter6AxisymmetricSecondMomentMarginal`.
- Produces: `evaluate_chapter6_axisymmetric_second_moment_marginal(root)`.
- Produces: `Chapter6WLCSourceLiftDiagnostic`.
- Produces: `evaluate_chapter6_wlc_source_lift_diagnostic(root, lift_degrees, beta_stacking_energy, angular_excluded_scale, maier_saupe_strength, jacobian_step=1e-6)`.

- [x] **Step 1: Write failing marginal reconstruction tests**

On a converged finite root, independently reconstruct the divided-mass
formula.  Require the constant mode to recover `M_2`, the finite polynomial
cap to equal `sum(abs(q_l)*sqrt(2l+1))`, and the endpoint value to equal
`sum(q_l*sqrt(2l+1))`.  Record, never clip, a negative finite-polynomial
minimum.

- [x] **Step 2: Run marginal tests and observe RED**

Run `-k second_moment_marginal` and require a missing-API failure.

- [x] **Step 3: Implement the axisymmetric finite marginal**

Reuse the stable geometric divided-mass formulas, transform all Gaunt tensors,
and evaluate the polynomial on a declared dense diagnostic grid.  Keep the
coefficient absolute-sum cap separate from sampled extrema.

- [x] **Step 4: Write failing lift/Jacobian tests**

Require strictly increasing even lift degrees, centered finite Jacobian
identity, singular values, inverse norm, condition number, low/high/mass
residual decomposition, finite Newton indicator, observed polynomial-cap
contraction, and universal Harnack contraction.  Require all continuum flags
to remain false.

- [x] **Step 5: Implement the source-lift diagnostic**

Pad the base field with zeros in each lifted basis and evaluate the exact
length-summed residual at fixed density and multiplier.  Build the centered
base Jacobian.  Combine the finite marginal with the exact next Onsager
eigenvalue and the Harnack schedule without changing any claim flags.

- [x] **Step 6: Run Task 3 tests and commit**

```bash
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_source_tail.py
git add src/chromonic/chapter6_wlc_source_tail.py \
  tests/test_chapter6_wlc_source_tail.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-source-tail.md
git commit -m "feat: diagnose Chapter 6 source lift budget"
```

---

### Task 4: Production Refinement Checker

**Files:**
- Create: `scripts/check_chapter6_wlc_source_tail.py`
- Modify: `tests/test_chapter6_wlc_source_tail.py`

**Interfaces:**
- Produces: `Chapter6WLCSourceTailRow`.
- Produces: smoke `L=12` and full `L=12,16,20` CLI schedules.

- [x] **Step 1: Write failing checker-gate tests**

Build a formula-consistent synthetic row and inject failures in the tail
identity, Temple identity, conditional gap, admissible radii, Jacobian inverse,
lift residual decomposition, finite marginal cap, high contraction, ordered
branch, refinement degree, and every claim-boundary flag.

- [x] **Step 2: Run checker tests and observe RED**

Run `-k checker` and require import failure because the checker is absent.

- [x] **Step 3: Implement authoritative refinement**

Regenerate the authoritative `L=12` source, then solve fixed-density ordered
sources at `L=16,20` by zero-padding the previous field.  Evaluate the source
tail, conditional generator, and lift diagnostic with lift degrees
`L+4,L+8,L+16`.  Require ordered roots, normalizable finite spectra, and all
formula gates to close.

- [x] **Step 4: Implement fail-closed verdicts**

Print whether the unconditional source tail closes, whether the conditional
gap and supplied-multiplier margin are positive, whether the observed versus
universal high contraction is below one, and the exact remaining flags:

```text
low_projection_certified=0
source_specific_p2_certified=0
newton_lipschitz_certified=0
continuum_source_enclosed=0
continuum_coercivity=0
```

- [x] **Step 5: Run smoke checker and tests, then commit**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_source_tail.py --mode smoke
PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_source_tail.py
git add scripts/check_chapter6_wlc_source_tail.py \
  tests/test_chapter6_wlc_source_tail.py \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-source-tail.md
git commit -m "test: gate Chapter 6 projected source tail"
```

---

### Task 5: Theorem Log, Verification, and Push

**Files:**
- Create: `research_log/2026-07-18-chapter6-wlc-source-tail.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-wlc-source-tail.md`

**Interfaces:**
- Consumes: full checker output and package tests.
- Produces: exact theorem statement, production radius table, and next-proof routing.

- [x] **Step 1: Run the full production checker**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 \
  scripts/check_chapter6_wlc_source_tail.py --mode full
```

Record all `L=12,16,20` values and verdicts.

- [x] **Step 2: Write the theorem log**

State equations (1)-(24), distinguish unconditional, conditional, and finite
diagnostic claims, and route the next package to a certified low projection,
source-specific marginal cap below the printed contraction threshold, and
Jacobian Lipschitz enclosure.

- [x] **Step 3: Run adjacent regression tests**

```bash
PYTHONWARNINGS=ignore PYTHONPATH=src /usr/bin/python3 -m pytest -q \
  tests/test_chapter6_wlc_source_tail.py \
  tests/test_chapter6_wlc_harnack_cap.py \
  tests/test_chapter6_wlc_marginal_smoothing.py \
  tests/test_chapter5_wlc_infinite.py
```

- [x] **Step 4: Commit the theorem record**

```bash
git add docs/superpowers/specs/2026-07-18-chapter6-wlc-source-tail-design.md \
  docs/superpowers/plans/2026-07-18-chapter6-wlc-source-tail.md \
  research_log/2026-07-18-chapter6-wlc-source-tail.md
git commit -m "docs: record Chapter 6 projected source theorem"
```

- [ ] **Step 5: Push and verify the branch**

```bash
git push origin feat/chapter5-annealed-coexistence
```

Do not create a pull request.  Verify local and remote SHAs match and only
unrelated pre-existing paths remain dirty.
