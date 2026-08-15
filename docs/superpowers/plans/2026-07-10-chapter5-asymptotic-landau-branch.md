# Chapter 5 Asymptotic Landau Branch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compute the Chapter 5 fixed-amplitude branch in coordinates that remain regular as the P2 amplitude tends to zero, so the quadratic Landau coefficient is inferred from the physical critical branch rather than a spurious nearby root.

**Architecture:** Keep the existing finite modal residual as the authoritative equation. Add a separate asymptotic branch diagnostic that writes the state relative to the exact isotropic solution at each reduced density, `x = x_iso(epsilon) + A e2 + A^2 y`, and solves for the bounded variables `y` and `eta = epsilon / A` from `R / A^2 = 0`. Fit `eta(A) = b1 + b2 A + ...` and require its intercept to agree with the derivative-tensor value of `b1`.

**Tech Stack:** Python, NumPy, pytest, existing `chromonic.chapter5_residual` modal residual and `chromonic.odf` angular grid.

## Global Constraints

- Use the definition-consistent Chapter 5 residual already implemented in `src/chromonic/chapter5_residual.py`.
- Keep the old finite-window diagnostic available as historical evidence; do not silently reinterpret its `b2 = -6.20` fit as asymptotic truth.
- A converged residual alone is insufficient: the selected branch must also satisfy `epsilon -> 0` and `epsilon / A -> b1` as `A -> 0`.
- Add no new numerical dependency beyond NumPy.

---

### Task 1: Regularized Fixed-Amplitude Branch

**Files:**
- Modify: `tests/test_chapter5_residual.py`
- Modify: `src/chromonic/chapter5_residual.py`

**Interfaces:**
- Consumes: `diagnose_chapter5_landau_derivative_tensor(...)`, `diagnose_chapter5_p2_isotropic_branch(...)`, and `evaluate_chapter5_modal_residual(...)`.
- Produces: `diagnose_chapter5_landau_asymptotic_branch(...) -> Chapter5LandauAsymptoticBranchDiagnostic`.

- [ ] **Step 1: Write the failing branch-selection test**

```python
def test_chapter5_landau_asymptotic_branch_stays_on_critical_branch():
    diagnostic = diagnose_chapter5_landau_asymptotic_branch(
        grid=axisymmetric_grid(num_points=56),
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        fixed_amplitudes=(5e-5, 1e-4, 2e-4, 4e-4),
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    assert diagnostic.converged
    assert diagnostic.max_abs_scaled_residual < 1e-6
    assert np.all(np.diff(diagnostic.reduced_distances) > 0.0)
    assert np.max(np.abs(
        diagnostic.reduced_slopes - diagnostic.derivative_linear_coefficient
    )) < 0.1
    assert abs(diagnostic.fitted_linear_coefficient
               - diagnostic.derivative_linear_coefficient) < 0.05
```

- [ ] **Step 2: Run the test and verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k asymptotic_branch`

Expected: FAIL because `diagnose_chapter5_landau_asymptotic_branch` does not exist.

- [ ] **Step 3: Implement the scaled Lyapunov-Schmidt coordinates**

For each amplitude `A`, solve the bounded unknown vector `(y_stable, eta)` using:

```python
epsilon = A * eta
x_iso = exact_isotropic_state(epsilon)
x = x_iso + A * critical_direction + A * A * y
scaled_residual = full_residual(x, epsilon) / (A * A)
```

Use the derivative-tensor stable slaving vector and `b1` as the initial guess. Retain damped Newton and expose both scaled and physical residual norms.

- [ ] **Step 4: Run the targeted test and verify GREEN**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k asymptotic_branch`

Expected: PASS with all four points on the branch satisfying `epsilon / A -> b1`.

- [ ] **Step 5: Commit the independently testable branch solver**

```bash
git add tests/test_chapter5_residual.py src/chromonic/chapter5_residual.py
git commit -m "fix: regularize chapter5 asymptotic landau branch"
```

### Task 2: Window Stability and Reproducible Evidence

**Files:**
- Modify: `tests/test_chapter5_residual.py`
- Create: `scripts/check_chapter5_landau_asymptotic_branch.py`
- Create: `research_log/2026-07-10-chapter5-landau-asymptotic-branch.md`
- Modify: `docs/open-problems.md`

**Interfaces:**
- Consumes: `Chapter5LandauAsymptoticBranchDiagnostic` from Task 1.
- Produces: a reproducible comparison between the old raw-coordinate branch and the regularized critical branch, including the fitted `b1`, `b2`, residuals, and window sensitivity.

- [ ] **Step 1: Write a failing fit-stability test**

```python
def test_chapter5_landau_asymptotic_b2_is_window_stable():
    common = dict(
        grid=axisymmetric_grid(num_points=56),
        beta=1.0,
        stacking_energy=1.4,
        lmax=12,
        max_degree=6,
        azimuth_points=192,
        tolerance=1e-10,
    )
    small = diagnose_chapter5_landau_asymptotic_branch(
        fixed_amplitudes=(5e-5, 1e-4, 2e-4, 4e-4), **common
    )
    larger = diagnose_chapter5_landau_asymptotic_branch(
        fixed_amplitudes=(1e-4, 2e-4, 4e-4, 8e-4), **common
    )
    assert abs(small.fitted_quadratic_coefficient
               - larger.fitted_quadratic_coefficient) < 1.0
```

- [ ] **Step 2: Run the test and verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k asymptotic_b2_is_window_stable`

Expected: FAIL until the diagnostic exposes the asymptotic fit and the selected windows are numerically resolved.

- [ ] **Step 3: Fit the regular quantity `eta(A)`**

Fit both `eta = b1_fit + b2 A` and the derivative-anchored relation `eta - b1 = b2 A + b3 A^2`. Report the coefficient disagreement instead of selecting whichever fit happens to match the prior `-6.20` value.

- [ ] **Step 4: Add the check script and research interpretation**

The script must print the amplitudes, `epsilon`, `eta`, physical/scaled residuals, derivative `b1`, fitted `b1`, fitted `b2`, anchored `b2`, and a branch-selection status. The research log must explicitly state whether the old finite-window target survives the regularized limit.

- [ ] **Step 5: Run focused regression verification**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_residual.py -k "landau_derivative_tensor or landau_reduced_branch or asymptotic_branch or b2_refinement_scan"`

Expected: all selected tests PASS without warnings.

- [ ] **Step 6: Commit the evidence layer**

```bash
git add tests/test_chapter5_residual.py scripts/check_chapter5_landau_asymptotic_branch.py research_log/2026-07-10-chapter5-landau-asymptotic-branch.md docs/open-problems.md
git commit -m "docs: audit chapter5 asymptotic landau coefficient"
```
