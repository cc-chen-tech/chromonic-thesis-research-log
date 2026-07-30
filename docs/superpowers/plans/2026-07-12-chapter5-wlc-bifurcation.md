# Chapter 5 Annealed WLC Bifurcation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Derive, implement, and independently verify the analytic isotropic-to-nematic spinodal of the annealed Chapter 5 WLC model.

**Architecture:** A new theory-only module evaluates the exact zero-field WLC susceptibility, finite-cutoff modal gains, infinite-support geometric sums, and controlled asymptotic limits.  It imports the existing Legendre basis and nonlinear residual only for authoritative normalization and Jacobian checks; no production solver is modified.

**Tech Stack:** Python 3, NumPy, pytest, existing `chromonic.chapter5_wlc` and `chromonic.odf` spectral conventions.

## Global Constraints

- Work only in the homogeneous, apolar, uniaxial even-Legendre WLC model.
- Do not add salt, counterions, crowding, Maier-Saupe terms, fitted offsets, or fitted exponents.
- Keep finite-cutoff and infinite-support statements separate.
- Use analytic Onsager eigenvalues; angular quadrature is validation only.
- A spinodal is not a binodal and must never be labeled coexistence.
- Stage and commit only files owned by this plan.

---

### Task 1: Exact Single-Chain Angular Susceptibility

**Files:**
- Create: `src/chromonic/chapter5_wlc_bifurcation.py`
- Create: `tests/test_chapter5_wlc_bifurcation.py`

**Interfaces:**
- Consumes: positive contour lengths, positive even angular degree, and positive persistence length.
- Produces: `wlc_single_chain_susceptibility(lengths, angular_degree, persistence_length) -> np.ndarray`.

- [x] **Step 1: Write rigid, flexible, and validation tests**

```python
def test_single_chain_susceptibility_has_controlled_limits():
    lengths = np.array([1.0, 3.0, 10.0])
    rigid = wlc_single_chain_susceptibility(lengths, 2, 1e10)
    flexible = wlc_single_chain_susceptibility(
        np.array([10.0, 100.0, 1000.0]), 2, 3.0
    )
    assert np.allclose(rigid, lengths, rtol=2e-8)
    assert flexible[-1] == pytest.approx(2.0, rel=2e-3)


def test_single_chain_susceptibility_matches_partition_second_derivative():
    basis = even_legendre_wlc_basis(8, 128)
    lengths = np.array([1.0, 3.0, 7.0])
    step = 2e-4
    plus = evaluate_chapter5_wlc_propagator(
        basis, lengths, np.array([step, 0.0, 0.0, 0.0]), 5.0
    )
    zero = evaluate_chapter5_wlc_propagator(
        basis, lengths, np.zeros(4), 5.0
    )
    minus = evaluate_chapter5_wlc_propagator(
        basis, lengths, np.array([-step, 0.0, 0.0, 0.0]), 5.0
    )
    second = (
        plus.log_partition_factors
        - 2.0 * zero.log_partition_factors
        + minus.log_partition_factors
    ) / step**2
    expected = lengths * wlc_single_chain_susceptibility(lengths, 2, 5.0)
    assert np.allclose(second, expected, rtol=2e-5, atol=2e-8)
```

- [x] **Step 2: Run tests and verify RED**

Run:

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_bifurcation.py \
  -W error::RuntimeWarning
```

Expected: import failure because the new module does not exist.

- [x] **Step 3: Implement the stable closed form**

Use

```text
x = L(L+1) l/(2 l_p),
chi_l = 2l(x-1+exp(-x))/x^2.
```

For `|x|<1e-3`, evaluate

```text
chi_l/l = 1-x/3+x^2/12-x^3/60+x^4/360.
```

Validate all arrays and scalars before evaluation.

- [x] **Step 4: Run Task 1 tests and commit**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_bifurcation.py \
  -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc_bifurcation.py
git diff --cached --check
git commit -m "feat: derive WLC single-chain susceptibility"
```

---

### Task 2: Finite-Cutoff Annealed Modal Spectrum

**Files:**
- Modify: `src/chromonic/chapter5_wlc_bifurcation.py`
- Modify: `tests/test_chapter5_wlc_bifurcation.py`

**Interfaces:**
- Consumes: fixed molecular density, finite length cutoff, thermodynamic controls, and retained even degrees.
- Produces: `Chapter5WLCBifurcationState` and `evaluate_chapter5_wlc_bifurcation(...)`.

- [x] **Step 1: Add modal-spectrum tests**

```python
def test_finite_bifurcation_gain_matches_full_residual_jacobian():
    basis = even_legendre_wlc_basis(8, 128)
    state = evaluate_chapter5_wlc_bifurcation(
        molecular_density=2.0,
        length_cutoff=80,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        angular_degrees=tuple(int(x) for x in basis.degrees[1:]),
    )
    step = 1e-6
    numerical = []
    for index in range(4):
        plus = np.zeros(4)
        minus = np.zeros(4)
        plus[index] = step
        minus[index] = -step
        r_plus = evaluate_chapter5_wlc_phase_residual(
            basis, np.arange(1, 81, dtype=float), 2.0, plus,
            state.lambda_effective, 1.0, 0.0, 1.0, 10.0
        )
        r_minus = evaluate_chapter5_wlc_phase_residual(
            basis, np.arange(1, 81, dtype=float), 2.0, minus,
            state.lambda_effective, 1.0, 0.0, 1.0, 10.0
        )
        numerical.append(
            (r_plus.field_residuals-r_minus.field_residuals)/(2.0*step)
        )
        assert abs(
            (r_plus.relative_mass_residual-r_minus.relative_mass_residual)
            /(2.0*step)
        ) < 2e-8
    jacobian = np.column_stack(numerical)
    assert np.allclose(
        jacobian, np.diag(state.modal_residual_eigenvalues), atol=2e-8
    )


def test_p2_is_the_leading_finite_wlc_mode():
    state = evaluate_chapter5_wlc_bifurcation(
        2.0, 80, 1.0, 0.0, 1.0, 10.0, (2, 4, 6, 8)
    )
    assert state.leading_degree == 2
    assert state.modal_gains[0] == pytest.approx(max(state.modal_gains))
```

- [x] **Step 2: Run the new tests and verify RED**

Expected: missing dataclass and evaluator.

- [x] **Step 3: Implement finite geometric mass balance and modal gains**

Solve `sum_l l exp(-beta J) r^l=rho` by bisection in `log r`.  Then compute

```text
g_L = -2 d sum_l l rho_l chi_l(a_L) kappa_L,
lambda_eff = -log r,
residual eigenvalue = 1-g_L.
```

Return the full ordered arrays and identify the largest gain.

- [x] **Step 4: Run tests and commit**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc.py -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc_bifurcation.py
git diff --cached --check
git commit -m "feat: derive annealed WLC modal instability"
```

---

### Task 3: Infinite-Support Spinodal

**Files:**
- Modify: `src/chromonic/chapter5_wlc_bifurcation.py`
- Modify: `tests/test_chapter5_wlc_bifurcation.py`

**Interfaces:**
- Produces: `Chapter5WLCSpinodal`, `chapter5_wlc_infinite_susceptibility`, and `solve_chapter5_wlc_infinite_spinodal`.

- [x] **Step 1: Test geometric sum and cutoff convergence**

```python
def test_infinite_susceptibility_matches_direct_geometric_sum():
    ratio = 0.72
    lp = 8.0
    lengths = np.arange(1, 800, dtype=float)
    weights = lengths * ratio**lengths
    direct = np.dot(
        weights, wlc_single_chain_susceptibility(lengths, 2, lp)
    ) / np.sum(weights)
    analytic = chapter5_wlc_infinite_susceptibility(ratio, 2, lp)
    assert analytic == pytest.approx(direct, rel=2e-12)


def test_finite_spinodal_converges_to_infinite_support():
    infinite = solve_chapter5_wlc_infinite_spinodal(
        1.0, 0.0, 1.0, 10.0
    )
    finite = solve_chapter5_wlc_finite_spinodal(
        240, 1.0, 0.0, 1.0, 10.0
    )
    assert finite.molecular_density == pytest.approx(
        infinite.molecular_density, rel=2e-8
    )
```

- [x] **Step 2: Verify RED**

Expected: missing infinite susceptibility and spinodal solvers.

- [x] **Step 3: Implement equation (2) and bracketed scalar roots**

Use extended precision and `expm1` for

```text
chi_bar = 2/a [1-(1-r)(1-exp(-a))/(a(1-r exp(-a)))]
```

and solve `(d pi/16) rho chi_bar-1=0` with a monotone positive-density
bisection.  The finite solver uses the Task 2 evaluator and the same gain-zero
criterion.

- [x] **Step 4: Run tests and commit**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_bifurcation.py \
  -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc_bifurcation.py
git diff --cached --check
git commit -m "feat: solve the annealed WLC spinodal"
```

---

### Task 4: Rigid and High-Stiffness Asymptotics

**Files:**
- Modify: `src/chromonic/chapter5_wlc_bifurcation.py`
- Modify: `tests/test_chapter5_wlc_bifurcation.py`

**Interfaces:**
- Produces: `chapter5_wlc_rigid_spinodal` and `chapter5_wlc_high_stiffness_spinodal`.

- [x] **Step 1: Add exact-limit and error-order tests**

```python
def test_rigid_spinodal_satisfies_closed_moment_equation():
    rigid = chapter5_wlc_rigid_spinodal(1.0, 0.0, 1.0)
    lhs = (
        np.pi * rigid.molecular_density
        * np.sqrt(1.0+4.0*rigid.molecular_density) / 16.0
    )
    assert lhs == pytest.approx(1.0, abs=2e-12)


def test_high_stiffness_formula_has_second_order_remainder():
    rigid = chapter5_wlc_rigid_spinodal(1.0, 0.0, 1.0)
    errors = []
    for lp in (2000.0, 4000.0):
        exact = solve_chapter5_wlc_infinite_spinodal(1.0, 0.0, 1.0, lp)
        asymptotic = chapter5_wlc_high_stiffness_spinodal(
            1.0, 0.0, 1.0, lp
        )
        errors.append(abs(exact.molecular_density-asymptotic))
    assert errors[0]/errors[1] == pytest.approx(4.0, rel=0.08)
    assert rigid.mean_length > 1.0
```

- [x] **Step 2: Verify RED**

Expected: missing rigid and asymptotic functions.

- [x] **Step 3: Implement equations (4)-(6)**

Solve the rigid scalar equation and return

```text
rho_asym = rho_0 [1+(2m_0-1)/l_p].
```

Also expose the long-chain flexible limiting density `24/(pi d l_p)` as a
pure formula used by the checker and tests.

- [x] **Step 4: Run tests and commit**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc.py -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc_bifurcation.py
git diff --cached --check
git commit -m "feat: derive stiff WLC spinodal asymptotics"
```

---

### Task 5: Reproduction Script and Research Ledger

**Files:**
- Create: `scripts/check_chapter5_wlc_bifurcation.py`
- Create: `research_log/2026-07-12-chapter5-wlc-bifurcation.md`

**Interfaces:**
- The script prints only generated analytic/numerical comparisons and exits nonzero if an identity fails.
- The research log states the derivation, results, and spinodal/binodal boundary.

- [x] **Step 1: Implement the checker**

Print:

```text
lp rho_spinodal ratio mean_length chi_bar P2_gain
rho_high_stiffness relative_asymptotic_error leading_degree
```

for `l_p=(3,5,10,30,100,300,1000,3000)`, `beta=1`, `J=0`, and `d=1`.
Also print:

```text
finite Lmax=20,40,80,160 convergence at l_p=3,10,100
full-residual Jacobian maximum diagonal error
full-residual Jacobian maximum off-diagonal error
mass-field derivative maximum
high-stiffness scaled remainder
check=passed
```

- [x] **Step 2: Run focused and adjacent tests**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc.py -W error::RuntimeWarning
```

- [x] **Step 3: Run the checker**

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter5_wlc_bifurcation.py
```

Expected final line: `check=passed`.

- [x] **Step 4: Write the research log**

Include the exact response integral, modal criterion, geometric closed form,
rigid and long-chain limits, generated table, Jacobian errors, and the explicit
statement that this is an isotropic spinodal rather than the I-N binodal.

- [x] **Step 5: Commit the reproduction artifacts**

```bash
git add scripts/check_chapter5_wlc_bifurcation.py \
  research_log/2026-07-12-chapter5-wlc-bifurcation.md
git diff --cached --check
git commit -m "research: verify annealed WLC bifurcation law"
```

---

### Task 6: Regression and Ownership Audit

**Files:**
- Modify: `docs/superpowers/plans/2026-07-12-chapter5-wlc-bifurcation.md`

**Interfaces:**
- Produces final verification evidence without absorbing unrelated dirty-tree changes.

- [x] **Step 1: Run the complete suite**

```bash
PYTHONPATH=src:. pytest -q -W error::RuntimeWarning
```

The previously known unrelated failure is
`tests/test_chapter5_residual.py:4989`, where a pre-existing prototype lacks
`restart_adjacent_interval_parent_homotopy_constrained_predictor_history`.

- [x] **Step 2: Verify ownership and formatting**

```bash
git diff main...HEAD -- \
  src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
git diff --check
git status --short
```

- [x] **Step 3: Mark this plan complete and commit only this plan file**

```bash
git add docs/superpowers/plans/2026-07-12-chapter5-wlc-bifurcation.md
git diff --cached --check
git commit -m "docs: complete annealed WLC bifurcation plan"
```

## Final Claim Gate

The strongest allowed statement after all tasks pass is:

> The annealed WLC Chapter 5 isotropic spinodal is an exact scalar moment
> condition in the homogeneous uniaxial second-virial model.  Finite tangent
> persistence replaces the rigid `l` response by a susceptibility that
> saturates at `2 l_p/3`, yielding a controlled high-stiffness correction and
> removing unbounded long-chain amplification at linear order.

Do not claim that the first-order binodal, nonlinear amplitude equation, or
coexistence fractionation law has been derived in this stage.

## Execution Evidence

Completed on 2026-07-12:

```text
focused WLC bifurcation plus adjacent WLC tests: 38 passed in 35.88s
analytic reproduction script: check=passed
full repository suite: 462 passed, 1 failed in 738.19s
```

The sole full-suite failure is the pre-existing
`tests/test_chapter5_residual.py:4989` missing-attribute assertion named above.
`git diff main...HEAD` is empty for both that test and its production module,
so it is outside this plan's ownership.
