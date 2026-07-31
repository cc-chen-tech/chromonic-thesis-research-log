# Chapter 6 Componentwise Schur Localization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove the scalar Schur information boundary, derive the sharp cross-response ceiling for the current `P2468` box, and authoritatively test the conditional `L120/P242` principal-channel localization without promoting fixed-mass or continuum claims.

**Architecture:** A small pure-Python theorem module owns the scalar algebra and adversarial PSD construction. A separate checker consumes the frozen `L200` scalar inputs plus the existing projected-generator, high-resolvent, and harmonic-localization theorems. Tests enforce the negative `L100` control, positive conditional `L120` result, and fail-closed claim boundary.

**Tech Stack:** Python 3.12, NumPy, pytest, python-flint through the existing Chapter 6 environment, existing WLC high-resolvent and harmonic-localization modules.

## Global Constraints

- Work only on `research/chapter6-componentwise-schur-localization`, based on frozen SHA `ae8ba15b6700e5a5aa81977278bab0f09a3fba67`.
- Do not modify PR #31 or its branch.
- Do not start P14, P16, or any broad high-mode grid.
- Full mode recomputes source-dependent values; smoke mode is structure-only.
- Keep `componentwise_correction_localized`, `localized_transport_certified`, `finite_angular_transport_certified`, `uniform_l200_low_block`, `nonzero_p10_base`, `nonzero_p12_plus_base`, `continuum_source`, `continuum_coercivity`, and `full_sphere` false.
- Use outward rounding for reported theorem thresholds.

---

### Task 1: Scalar Information Boundary and Sharp Cross Ceiling

**Files:**
- Create: `src/chromonic/chapter6_wlc_componentwise_schur.py`
- Create: `tests/test_chapter6_wlc_componentwise_schur.py`

**Interfaces:**
- Produces: `evaluate_chapter6_componentwise_schur_target(...) -> Chapter6WLCComponentwiseSchurTarget`.
- Produces: `chapter6_adversarial_psd_schur_block(...) -> tuple[np.ndarray, np.ndarray]`.
- The result exposes the generic PSD cross, exact cross ceiling, scalar low-correction radius, full-ball containment flag, information-insufficiency flag, and all broad claim flags.

- [ ] **Step 1: Write failing algebra tests**

```python
def test_cross_ceiling_is_exact_boundary() -> None:
    result = evaluate_chapter6_componentwise_schur_target(
        low_response_bound=0.700919034715969,
        high_response_bound=0.00437167343111419,
        high_residual_bound=0.0039611299337343588,
        permitted_low_correction=0.0045 / 16.0,
    )
    boundary = evaluate_chapter6_wlc_schur_slaving_bound(
        low_response_bound=result.low_response_bound,
        high_response_bound=result.high_response_bound,
        cross_response_bound=result.maximum_componentwise_cross_response,
        low_residual_bound=0.0,
        high_residual_bound=result.high_residual_bound,
    )
    assert boundary.low_correction_bound == pytest.approx(
        result.permitted_low_correction,
        rel=2e-14,
    )
    assert result.maximum_componentwise_cross_response == pytest.approx(
        0.02111100795120718,
    )
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```bash
PYTHONPATH=src:. .venv/bin/pytest \
  tests/test_chapter6_wlc_componentwise_schur.py -q
```

Expected: collection fails because `chapter6_wlc_componentwise_schur` does not exist.

- [ ] **Step 3: Implement the minimal scalar theorem**

Validate finite scalar inputs, compute

```python
generic_cross = sqrt(a * d)
delta = (1.0 - a) * (1.0 - d) - generic_cross**2
r_low = generic_cross * y / delta
b_max = (-y + sqrt(y*y + 4*s*s*(1-a)*(1-d))) / (2*s)
```

with `Decimal` ceiling/floor conversion matching the existing Schur module.
Construct the adversarial block

```python
K = [[a*u*u.T, b*u], [b*u.T, d]]
y_vector = [0, 0, 0, 0, y]
```

and verify its smallest eigenvalue is nonnegative within an arithmetic
allowance.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run:

```bash
PYTHONPATH=src:. .venv/bin/pytest \
  tests/test_chapter6_wlc_componentwise_schur.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit the scalar theorem**

```bash
git add src/chromonic/chapter6_wlc_componentwise_schur.py \
  tests/test_chapter6_wlc_componentwise_schur.py
git commit -m "theory: derive sharp componentwise Schur target"
```

### Task 2: Conditional Harmonic Exterior Checker

**Files:**
- Create: `scripts/check_chapter6_wlc_componentwise_schur_localization.py`
- Create: `tests/test_check_chapter6_wlc_componentwise_schur_localization.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: `evaluate_chapter6_componentwise_schur_target`.
- Consumes: `evaluate_chapter6_projected_generator_isolation`.
- Consumes: `evaluate_chapter6_wlc_high_resolvent_bound`.
- Consumes: `evaluate_chapter6_harmonic_localized_principal_second_derivative`.
- Produces: `Chapter6WLCComponentwiseSchurLocalizationRow`.
- Produces: `_evaluate_full_row()`, `_evaluate_smoke_row()`, `_failed_gate(...)`, and CLI `main(...)`.

- [ ] **Step 1: Write failing checker tests**

```python
def test_smoke_records_conditional_boundary() -> None:
    row = checker._evaluate_smoke_row()
    assert checker._failed_gate(row, expected_full=False) is None
    assert row.l100_principal_cross_bound > row.maximum_cross_response
    assert row.l120_principal_cross_bound < row.maximum_cross_response
    assert row.principal_exterior_cross_target_met
    assert not row.fixed_mass_tensor_certified
    assert not row.componentwise_correction_localized
```

Add parametrized tests that replace each broad claim flag with `True` and
expect `_failed_gate` to return `"claim_boundary"`.

- [ ] **Step 2: Run checker tests and verify RED**

Run:

```bash
PYTHONPATH=src:. .venv/bin/pytest \
  tests/test_check_chapter6_wlc_componentwise_schur_localization.py -q
```

Expected: collection fails because the checker module does not exist.

- [ ] **Step 3: Implement the checker**

Use the frozen scalar inputs:

```python
working_radius = 0.0045
low_response = 0.700919034715969
high_response = 0.00437167343111419
high_residual = 0.0039611299337343588
```

For each cutoff in `(100, 120)`, pad the authoritative `P60` source field
with zeros, recompute projected isolation and the high resolvent, and evaluate
the one-high principal second derivative at `2*L+2`.  The full row passes only
when `L100` misses and `L120` meets the sharp target, while every fixed-mass,
transport, and continuum flag remains false.

- [ ] **Step 4: Register smoke checker**

Add only the structure-only smoke command to the existing Chapter 6 checker
list in `pyproject.toml`.  The smoke row must carry
`authoritative_source_evaluated=False`.

- [ ] **Step 5: Run focused tests and both checker modes**

Run:

```bash
PYTHONPATH=src:. .venv/bin/pytest \
  tests/test_chapter6_wlc_componentwise_schur.py \
  tests/test_check_chapter6_wlc_componentwise_schur_localization.py -q
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_componentwise_schur_localization.py --mode smoke
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_componentwise_schur_localization.py --mode full
```

Expected: tests and both checkers exit zero; full output reports the negative
`L100` control, positive conditional `L120` result, and all broad flags zero.

- [ ] **Step 6: Commit the checker**

```bash
git add scripts/check_chapter6_wlc_componentwise_schur_localization.py \
  tests/test_check_chapter6_wlc_componentwise_schur_localization.py \
  pyproject.toml
git commit -m "theory: audit conditional P242 Schur localization"
```

### Task 3: Claim Ledger and Clean-Head Verification

**Files:**
- Create: `research_log/2026-07-31-chapter6-componentwise-schur-localization.md`
- Modify: the existing Chapter 6 theorem ledger selected by exact checker-name search.
- Modify: the deterministic paper source only if it already lists PR #31's transport boundary.

**Interfaces:**
- Consumes: authoritative checker output from Task 2.
- Produces: a human-readable proof boundary naming the fixed-mass all-length one-high response as the next gate.

- [ ] **Step 1: Write the research record**

Record the exact frozen base, scalar inputs, `b_max`, L100 and L120 factors,
the adversarial PSD theorem, and the non-promoted claim flags.  State that
the principal-channel result is necessary but not sufficient for
componentwise fixed-mass transport.

- [ ] **Step 2: Update the theorem ledger fail-closed**

Add the checker and these declarations:

```text
scalar_psd_information_insufficient=true
sharp_cross_target_derived=true
principal_exterior_cross_target_met=true
fixed_mass_tensor_certified=false
componentwise_correction_localized=false
continuum_source=false
continuum_coercivity=false
full_sphere=false
```

- [ ] **Step 3: Run focused and complete verification**

Run:

```bash
PYTHONPATH=src:. .venv/bin/pytest \
  tests/test_chapter6_wlc_componentwise_schur.py \
  tests/test_check_chapter6_wlc_componentwise_schur_localization.py -q
PYTHONPATH=src:. .venv/bin/pytest tests -q
PYTHONPATH=src:. .venv/bin/python \
  scripts/check_chapter6_wlc_componentwise_schur_localization.py --mode full
git diff --check
```

Also run the existing paper-fast and claim-ledger commands found in
`pyproject.toml`; record any pre-existing unrelated deterministic artifact
mismatches separately.

- [ ] **Step 4: Commit documentation**

```bash
git add research_log/2026-07-31-chapter6-componentwise-schur-localization.md \
  docs pyproject.toml
git commit -m "docs: record componentwise Schur theorem boundary"
```

- [ ] **Step 5: Freeze and verify the exact head**

Create a clean detached checkout at the resulting SHA, rerun the focused
tests, full checker, complete Chapter 6 regression, paper-fast checks, claim
ledger, and `git diff --check`.  Keep the branch draft-only unless all
declared checks pass.
