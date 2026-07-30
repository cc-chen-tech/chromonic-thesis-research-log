# Chapter 5 Even-Legendre WLC Onsager Closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the annealed Chapter 5 `(H(theta), lambda_1)` equations and I-N coexistence with a finite-persistence WLC propagator and the full axisymmetric Onsager kernel.

**Architecture:** Add an independent `chapter5_wlc.py` module. It represents the WLC generator in an orthonormal even-Legendre basis, obtains each length's segment ODF from a stable matrix-exponential Frechet derivative, solves the modal Onsager field plus annealed mass constraint, and reuses the exact isotropic branch for multiplier-eliminated coexistence. The rigid annealed and Gaussian semiflexible modules remain immutable reference implementations.

**Tech Stack:** Python 3, NumPy symmetric eigendecomposition, existing `chromonic.odf` Gauss-Legendre utilities and analytic Onsager eigenvalues, existing `chromonic.chapter5_annealed` isotropic evaluator, pytest.

## Global Constraints

- Use the half-range apolar normalization `mu in [0,1]` and `integral f dmu = 1`.
- Use `phi_n(mu)=sqrt(4n+1) P_(2n)(mu)` and retain only even degrees.
- Solve only nonconstant field modes; use `lambda_eff=lambda_phys+w_0`, with `w_0=2 d rho_mol pi/4`.
- Generate segment ODF coefficients from `-(1/l) partial log Q_bar_l / partial w_k`; do not introduce an ODF ansatz.
- Use shifted symmetric eigendecomposition for every partition factor and Frechet derivative; do not exponentiate an unshifted long-contour eigenvalue.
- Use the analytic `onsager_legendre_eigenvalue` for production kernel actions; direct angular quadrature is a validation path.
- Compute free energy, chemical potentials, pressure, and tail from one WLC saddle ledger; no pressure offset, `k_N`, or fitted tail penalty is allowed.
- A finite root is not an infinite-length solution unless `tau_WLC<0`, terminal weight vanishes, and length and modal refinements converge.
- Baseline maximum degrees are `12,16,20`; baseline length cutoffs are `20,40,80,160`.
- Keep `chapter5_annealed.py`, `chapter5_semiflexible.py`, `chapter5_binodal.py`, and their tests unchanged.
- Use `PYTHONPATH=src:.` and `-W error::RuntimeWarning` for every verification gate.
- Do not stage the pre-existing modified `docs/open-problems.md` or other unrelated working-tree files.

---

### Task 1: Even-Legendre Basis, Gaunt Tensor, and Onsager Spectrum

**Files:**
- Create: `src/chromonic/chapter5_wlc.py`
- Create: `tests/test_chapter5_wlc.py`

**Interfaces:**
- Produce immutable `Chapter5WLCBasis` with `maximum_degree`, `degrees`, `grid`, `basis_values`, `gaunt_tensors`, and `onsager_eigenvalues`.
- Produce `even_legendre_wlc_basis(maximum_degree: int, quadrature_points: int) -> Chapter5WLCBasis`.
- Consume `AngularGrid`, `axisymmetric_grid`, and `onsager_legendre_eigenvalue` from `chromonic.odf`.

- [ ] **Step 1: Write failing basis and Gaunt tests**

Create `tests/test_chapter5_wlc.py` with:

```python
import numpy as np
import pytest

from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.odf import (
    integrate,
    onsager_kernel_matrix,
    onsager_legendre_eigenvalue,
)


def test_even_legendre_wlc_basis_is_orthonormal_and_even():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)
    gram = (basis.basis_values * basis.grid.weights) @ basis.basis_values.T

    assert basis.degrees.tolist() == [0, 2, 4, 6, 8]
    assert np.allclose(gram, np.eye(5), rtol=0.0, atol=2e-13)
    assert np.allclose(basis.basis_values[0], 1.0)


def test_wlc_gaunt_tensor_matches_direct_triple_products():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)

    assert np.allclose(basis.gaunt_tensors, basis.gaunt_tensors.swapaxes(1, 2))
    assert np.allclose(basis.gaunt_tensors[0], np.eye(5), atol=2e-13)
    for k, i, j in [(1, 1, 0), (2, 1, 1), (3, 2, 1), (4, 4, 4)]:
        direct = integrate(
            basis.grid,
            basis.basis_values[k]
            * basis.basis_values[i]
            * basis.basis_values[j],
        )
        assert basis.gaunt_tensors[k, i, j] == pytest.approx(
            direct,
            abs=2e-13,
        )


def test_analytic_onsager_modes_match_direct_kernel_action():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=96)
    kernel = onsager_kernel_matrix(basis.grid, azimuth_points=384)
    for index, degree in enumerate(basis.degrees):
        field = kernel @ basis.basis_values[index]
        projected = integrate(
            basis.grid,
            basis.basis_values[index] * field,
        )
        assert basis.onsager_eigenvalues[index] == pytest.approx(
            onsager_legendre_eigenvalue(int(degree)),
            abs=1e-15,
        )
        assert projected == pytest.approx(
            basis.onsager_eigenvalues[index],
            rel=2e-3,
            abs=2e-5,
        )
```

- [ ] **Step 2: Run the tests and verify the missing-module failure**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py -W error::RuntimeWarning
```

Expected: collection fails with `ModuleNotFoundError: No module named 'chromonic.chapter5_wlc'`.

- [ ] **Step 3: Implement the basis and exact Gaunt tensor**

Create `src/chromonic/chapter5_wlc.py` with the dataclass and implementation below. Use NumPy's Legendre evaluator so no SciPy dependency is introduced.

```python
"""Even-Legendre wormlike-chain closure for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.odf import (
    AngularGrid,
    axisymmetric_grid,
    onsager_legendre_eigenvalue,
)


@dataclass(frozen=True)
class Chapter5WLCBasis:
    maximum_degree: int
    degrees: np.ndarray
    grid: AngularGrid
    basis_values: np.ndarray
    gaunt_tensors: np.ndarray
    onsager_eigenvalues: np.ndarray


def even_legendre_wlc_basis(
    maximum_degree: int,
    quadrature_points: int,
) -> Chapter5WLCBasis:
    if maximum_degree < 0 or maximum_degree % 2 != 0:
        raise ValueError("maximum_degree must be a nonnegative even integer")
    if quadrature_points < 2:
        raise ValueError("quadrature_points must be at least 2")
    degrees = np.arange(0, maximum_degree + 1, 2, dtype=int)
    grid = axisymmetric_grid(quadrature_points)
    basis_values = np.empty((len(degrees), len(grid.nodes)), dtype=float)
    for index, degree in enumerate(degrees):
        coefficients = np.zeros(degree + 1, dtype=float)
        coefficients[degree] = 1.0
        basis_values[index] = np.sqrt(2.0 * degree + 1.0) * (
            np.polynomial.legendre.legval(grid.nodes, coefficients)
        )
    gaunt = np.einsum(
        "kx,ix,jx,x->kij",
        basis_values,
        basis_values,
        basis_values,
        grid.weights,
        optimize=True,
    )
    eigenvalues = np.array(
        [onsager_legendre_eigenvalue(int(degree)) for degree in degrees],
        dtype=float,
    )
    return Chapter5WLCBasis(
        maximum_degree=maximum_degree,
        degrees=degrees,
        grid=grid,
        basis_values=basis_values,
        gaunt_tensors=gaunt,
        onsager_eigenvalues=eigenvalues,
    )
```

- [ ] **Step 4: Run Task 1 tests**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py -W error::RuntimeWarning
```

Expected: `3 passed`.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/chromonic/chapter5_wlc.py tests/test_chapter5_wlc.py
git diff --cached --check
git commit -m "feat: add even-Legendre WLC basis"
```

---

### Task 2: Stable WLC Propagator and Frechet Segment ODF

**Files:**
- Modify: `src/chromonic/chapter5_wlc.py`
- Modify: `tests/test_chapter5_wlc.py`

**Interfaces:**
- Produce immutable `Chapter5WLCPropagatorState` with generator/eigensystem, `log_partition_factors`, `segment_odf_coefficients`, and `dominant_eigenvalue`.
- Produce `evaluate_chapter5_wlc_propagator(basis, lengths, field_coefficients, persistence_length) -> Chapter5WLCPropagatorState`.
- `field_coefficients` contains modes `w_1` through `w_M`; the constant coefficient is absent.

- [ ] **Step 1: Write failing isotropic and derivative tests**

Append:

```python
from chromonic.chapter5_wlc import evaluate_chapter5_wlc_propagator


def test_zero_field_wlc_propagator_has_unit_partition_and_uniform_segments():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)
    lengths = np.array([1.0, 3.0, 10.0, 80.0])
    state = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=np.zeros(4),
        persistence_length=5.0,
    )

    assert np.allclose(state.log_partition_factors, 0.0, atol=2e-14)
    assert np.allclose(state.segment_odf_coefficients[:, 0], 1.0, atol=2e-13)
    assert np.allclose(state.segment_odf_coefficients[:, 1:], 0.0, atol=2e-13)
    assert state.dominant_eigenvalue == pytest.approx(0.0, abs=2e-14)


def test_frechet_segment_modes_equal_partition_derivatives():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=80)
    lengths = np.array([1.0, 2.0, 7.0, 30.0])
    field = np.array([-1.1, 0.18, -0.04, 0.01])
    state = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=lengths,
        field_coefficients=field,
        persistence_length=6.0,
    )

    for mode in range(len(field)):
        step = 2e-6 * max(1.0, abs(field[mode]))
        plus_field = field.copy()
        minus_field = field.copy()
        plus_field[mode] += step
        minus_field[mode] -= step
        plus = evaluate_chapter5_wlc_propagator(
            basis, lengths, plus_field, 6.0
        )
        minus = evaluate_chapter5_wlc_propagator(
            basis, lengths, minus_field, 6.0
        )
        derivative = (
            plus.log_partition_factors - minus.log_partition_factors
        ) / (2.0 * step)
        expected = -lengths * state.segment_odf_coefficients[:, mode + 1]
        assert np.allclose(derivative, expected, rtol=2e-6, atol=2e-8)


def test_long_contour_partition_slope_is_dominant_eigenvalue():
    basis = even_legendre_wlc_basis(maximum_degree=10, quadrature_points=80)
    state = evaluate_chapter5_wlc_propagator(
        basis=basis,
        lengths=np.array([200.0, 400.0]),
        field_coefficients=np.array([-1.2, 0.2, -0.05, 0.01, -0.002]),
        persistence_length=8.0,
    )
    slope = (
        state.log_partition_factors[1] - state.log_partition_factors[0]
    ) / 200.0

    assert slope == pytest.approx(state.dominant_eigenvalue, rel=2e-8)
```

- [ ] **Step 2: Run the tests and verify the missing-symbol failure**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py -k "propagator or frechet or contour" -W error::RuntimeWarning
```

Expected: import fails because `evaluate_chapter5_wlc_propagator` is absent.

- [ ] **Step 3: Implement shifted eigendecomposition and divided differences**

Add the following dataclass and helpers. The near-degenerate branch is required; direct division by a small eigenvalue gap is not acceptable.

```python
@dataclass(frozen=True)
class Chapter5WLCPropagatorState:
    basis: Chapter5WLCBasis
    lengths: np.ndarray
    field_coefficients: np.ndarray
    persistence_length: float
    generator: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    log_partition_factors: np.ndarray
    segment_odf_coefficients: np.ndarray
    dominant_eigenvalue: float


def _shifted_divided_difference(
    eigenvalues: np.ndarray,
    contour_length: float,
    dominant: float,
) -> np.ndarray:
    shifted = np.exp(contour_length * (eigenvalues - dominant))
    gaps = eigenvalues[:, None] - eigenvalues[None, :]
    scale = np.maximum(
        1.0,
        np.maximum(np.abs(eigenvalues[:, None]), np.abs(eigenvalues[None, :])),
    )
    near = np.abs(gaps) <= 1e-11 * scale
    result = np.empty_like(gaps)
    numerator = shifted[:, None] - shifted[None, :]
    np.divide(numerator, gaps, out=result, where=~near)
    midpoint = 0.5 * (eigenvalues[:, None] + eigenvalues[None, :])
    result[near] = (
        contour_length
        * np.exp(contour_length * (midpoint[near] - dominant))
    )
    return result
```

Implement `evaluate_chapter5_wlc_propagator` with these exact operations:

```text
degrees = basis.degrees
diffusion = -degrees*(degrees+1)/(2*persistence_length)
generator = diag(diffusion) - einsum("k,kij->ij", field, gaunt[1:])
eigenvalues,eigenvectors = eigh(generator)
projection = eigenvectors.T @ e0
dominant = eigenvalues[-1]

for every l:
    shifted_exp = exp(l*(eigenvalues-dominant))
    scaled_Q = dot(projection**2, shifted_exp)
    log_Q = l*dominant + log(scaled_Q)
    for every mode k including k=0:
        B = eigenvectors.T @ (-gaunt[k]) @ eigenvectors
        dQ_scaled = projection @ ((D*B) @ projection)
        f_lk = -(dQ_scaled/scaled_Q)/l
```

Validate shapes, strictly increasing positive lengths, positive finite `l_p`, and finite field values before constructing the generator. Force `segment_odf_coefficients[:,0]` to pass through the same derivative calculation; do not assign it by hand.

- [ ] **Step 4: Add rigid-limit partition and ODF tests**

Append:

```python
def test_wlc_propagator_approaches_rigid_orientation_integrals():
    basis = even_legendre_wlc_basis(maximum_degree=20, quadrature_points=160)
    lengths = np.array([1.0, 2.0, 4.0])
    field = np.zeros(10)
    field[0] = -1.0
    field[1] = 0.12
    state = evaluate_chapter5_wlc_propagator(
        basis, lengths, field, persistence_length=1e9
    )
    potential = field @ basis.basis_values[1:]

    for row, length in enumerate(lengths):
        weights = np.exp(-length * potential)
        partition = integrate(basis.grid, weights)
        distribution = weights / partition
        direct_modes = (
            basis.basis_values * basis.grid.weights
        ) @ distribution
        assert state.log_partition_factors[row] == pytest.approx(
            np.log(partition), rel=2e-5, abs=2e-7
        )
        assert np.allclose(
            state.segment_odf_coefficients[row, :8],
            direct_modes[:8],
            rtol=2e-4,
            atol=2e-5,
        )
```

- [ ] **Step 5: Run and commit Task 2**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc.py tests/test_chapter5_wlc.py
git diff --cached --check
git commit -m "feat: add WLC propagator and segment ODF"
```

---

### Task 3: Fixed-Density WLC Field, Annealed Mass Action, and Spectral Tail

**Files:**
- Modify: `src/chromonic/chapter5_wlc.py`
- Modify: `tests/test_chapter5_wlc.py`

**Interfaces:**
- Produce shared `Chapter5WLCThermodynamicState`, plus `Chapter5WLCPhaseResidual`, `Chapter5WLCPhaseRoot`, and `Chapter5WLCTailDiagnostic`.
- Produce `evaluate_chapter5_wlc_phase_residual`, `solve_chapter5_wlc_phase`, and `diagnose_chapter5_wlc_tail` with the exact arguments shown in the tests below.
- The unknown field vector has `M` nonconstant modes followed by scalar `lambda_eff`.

- [ ] **Step 1: Write the exact isotropic residual test**

```python
from chromonic.chapter5_annealed import (
    evaluate_chapter5_annealed_isotropic_state,
)
from chromonic.chapter5_wlc import (
    diagnose_chapter5_wlc_tail,
    evaluate_chapter5_wlc_phase_residual,
    solve_chapter5_wlc_phase,
)


def test_wlc_phase_residual_closes_on_exact_annealed_isotropic_state():
    basis = even_legendre_wlc_basis(maximum_degree=8, quadrature_points=64)
    isotropic = evaluate_chapter5_annealed_isotropic_state(
        grid=basis.grid,
        molecular_density=0.8,
        length_cutoff=8,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )
    residual = evaluate_chapter5_wlc_phase_residual(
        basis=basis,
        lengths=np.arange(1, 9, dtype=float),
        molecular_density=0.8,
        field_coefficients=np.zeros(4),
        lambda_effective=-np.log(isotropic.geometric_ratio),
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        persistence_length=5.0,
    )

    assert residual.max_abs_residual < 2e-12
    assert np.allclose(
        residual.state.aggregate_densities,
        isotropic.functional.aggregate_densities,
        rtol=2e-12,
    )
    assert residual.physical_lambda == pytest.approx(
        isotropic.beta_lambda_1,
        abs=2e-12,
    )
```

- [ ] **Step 2: Run and verify the residual-symbol failure**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py -k exact_annealed_isotropic -W error::RuntimeWarning
```

Expected: import fails because the phase residual API is absent.

- [ ] **Step 3: Implement phase residual and log-safe mass action**

`Chapter5WLCThermodynamicState` must include:

```text
basis, propagator, molecular_density,
aggregate_densities, aggregate_density, mean_length,
segment_odf_coefficients, total_segment_odf_coefficients,
field_coefficients, constant_field,
order_parameters, total_order_parameter,
terminal_molecular_weight.
```

`Chapter5WLCPhaseResidual` contains:

```text
state, lambda_effective, physical_lambda,
field_residuals, relative_mass_residual, residual_vector,
max_abs_residual.
```

Evaluation order is fixed:

```text
w0 = 2*d*rho_mol*pi/4
propagator = evaluate_chapter5_wlc_propagator(
    basis, lengths, field_coefficients, persistence_length
)
log_rho_l = -beta*J - lambda_eff*l + log_Q_bar_l
shift = max(log_rho_l)
rho_l = exp(log_rho_l-shift)*exp(shift), after a safe-range check
c_l = l*rho_l
F_lk = propagator.segment_odf_coefficients
F_k = sum_l c_l F_lk / sum_l c_l
R_field,k = w_k - 2*d*rho_mol*kappa_(2k)*F_k, k>=1
R_mass = (sum_l c_l-rho_mol)/rho_mol
lambda_phys = lambda_eff-w0
```

Reject candidates when `shift` or the excluded quadratic scale would overflow. Do not clip logs into a finite residual.

- [ ] **Step 4: Write and implement the ordered phase root**

Add this failing test first:

```python
def test_wlc_phase_solver_finds_ordered_rigid_monodisperse_state():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field_coefficients=np.array([-1.6, 0.15, -0.03, 0.008, 0.0, 0.0]),
        initial_lambda_effective=1.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=1e8,
        tolerance=1e-9,
        max_iterations=60,
        finite_difference_step=1e-5,
    )

    assert root.converged
    assert root.result.max_abs_residual < 1e-8
    assert root.result.state.total_order_parameter > 0.5
    assert root.status == "wlc_phase_converged"
```

Implement the same damped finite-difference Newton pattern used in
the code below so phase and fixed-composition roots share one tested numerical
mechanism:

```python
def _solve_wlc_damped_newton(
    initial_vector: np.ndarray,
    evaluate,
    tolerance: float,
    max_iterations: int,
    finite_difference_step: float,
):
    vector = np.asarray(initial_vector, dtype=float).copy()
    current = evaluate(vector)
    residual_history = [current.max_abs_residual]
    step_history = []
    for _ in range(max_iterations):
        if current.max_abs_residual < tolerance:
            break
        base = current.residual_vector
        jacobian = np.empty((base.size, vector.size), dtype=float)
        for index in range(vector.size):
            step = finite_difference_step * max(1.0, abs(vector[index]))
            shifted = vector.copy()
            shifted[index] += step
            try:
                shifted_residual = evaluate(shifted).residual_vector
                jacobian[:, index] = (shifted_residual - base) / step
            except ValueError:
                shifted[index] = vector[index] - step
                shifted_residual = evaluate(shifted).residual_vector
                jacobian[:, index] = (base - shifted_residual) / step
        delta = np.linalg.lstsq(jacobian, -base, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(20):
            candidate_vector = vector + damping * delta
            try:
                candidate = evaluate(candidate_vector)
            except ValueError:
                damping *= 0.5
                continue
            if candidate.max_abs_residual < current.max_abs_residual:
                vector = candidate_vector
                current = candidate
                accepted = True
                break
            damping *= 0.5
        step_history.append(float(damping * np.linalg.norm(delta)))
        residual_history.append(current.max_abs_residual)
        if not accepted:
            break
    return vector, current, tuple(residual_history), tuple(step_history)
```

The public phase solver wraps this result and distinguishes
`wlc_phase_converged`, `wlc_ordered_branch_lost`, and
`wlc_phase_not_converged` from the residual and total order parameter.

- [ ] **Step 5: Write and implement the spectral tail diagnostic**

```python
def test_wlc_tail_is_exact_dominant_eigenvalue_exponent():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.arange(1, 5, dtype=float),
        molecular_density=4.0,
        initial_field_coefficients=np.array([-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        tolerance=1e-9,
        max_iterations=60,
        finite_difference_step=1e-5,
    )
    tail = diagnose_chapter5_wlc_tail(root)
    expected = (
        -root.result.lambda_effective
        + root.result.state.propagator.dominant_eigenvalue
    )

    assert tail.tail_exponent == pytest.approx(expected, abs=1e-13)
    assert tail.normalizable == bool(expected < 0.0)
    assert tail.terminal_molecular_weight == pytest.approx(
        root.result.state.terminal_molecular_weight
    )
```

The tail dataclass stores `dominant_eigenvalue`, `tail_exponent`,
`terminal_molecular_weight`, `normalizable`, and `status`.

- [ ] **Step 6: Run and commit Task 3**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc.py tests/test_chapter5_wlc.py
git diff --cached --check
git commit -m "feat: solve annealed WLC phase equations"
```

---

### Task 4: WLC Free-Energy Ledger and Limiting-Case Proofs

**Files:**
- Modify: `src/chromonic/chapter5_wlc.py`
- Modify: `tests/test_chapter5_wlc.py`

**Interfaces:**
- Produce `Chapter5WLCFreeEnergyState` and `evaluate_chapter5_wlc_free_energy(state, beta, stacking_energy, excluded_volume_scale)` where `state` is `Chapter5WLCThermodynamicState`.
- Produce `Chapter5WLCCompositionResidual`, `Chapter5WLCCompositionRoot`, and `solve_chapter5_wlc_fixed_composition` solely for derivative verification and later Chapter 6 reuse.

`Chapter5WLCCompositionResidual` contains `state`, `field_residuals`,
`residual_vector`, and `max_abs_residual`. `Chapter5WLCCompositionRoot`
contains `result`, residual/step histories, iteration count, `converged`, and
`status`. Its exact function signature is:

```text
solve_chapter5_wlc_fixed_composition(
    basis, lengths, aggregate_densities,
    initial_field_coefficients,
    persistence_length, excluded_volume_scale,
    tolerance=1e-9, max_iterations=50,
    finite_difference_step=1e-5
)
```

- [ ] **Step 1: Write pressure and chemical-potential ledger tests**

```python
from chromonic.chapter5_wlc import (
    evaluate_chapter5_wlc_free_energy,
    solve_chapter5_wlc_fixed_composition,
)


def test_wlc_pressure_is_legendre_transform_of_one_free_energy():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field_coefficients=np.array([-1.6, 0.15, -0.03, 0.008, 0.0, 0.0]),
        initial_lambda_effective=1.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=1e8,
        tolerance=1e-9,
        max_iterations=60,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        state=root.result.state,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
    )

    assert ledger.osmotic_pressure == pytest.approx(
        np.dot(
            root.result.state.aggregate_densities,
            ledger.aggregate_chemical_potentials,
        ) - ledger.free_energy_density,
        rel=2e-12,
    )
```

The ledger implementation must use:

```text
E_ex = d*rho_mol^2*sum_k kappa_(2k)*F_k^2
log_Q_phys,l = log_Q_bar,l-w0*l
f = sum rho_l*(log rho_l-1+beta*J-log_Q_phys,l)-E_ex
mu_l = log rho_l+beta*J-log_Q_phys,l
Pi = sum rho_l+E_ex
```

- [ ] **Step 2: Add fixed-composition field minimization and derivative test**

`solve_chapter5_wlc_fixed_composition` takes fixed positive `lengths` and
`aggregate_densities`, solves only the `M` field equations, and returns the
same propagator/ODF/field data needed by the ledger. It uses the field from the
unperturbed state as the finite-difference seed.

Append:

```python
def test_wlc_chemical_potentials_are_reminimized_density_derivatives():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    lengths = np.array([1.0])
    densities = np.array([5.34])
    composition = solve_chapter5_wlc_fixed_composition(
        basis=basis,
        lengths=lengths,
        aggregate_densities=densities,
        initial_field_coefficients=np.array([-1.6, 0.15, -0.03, 0.008, 0.0, 0.0]),
        persistence_length=1e8,
        excluded_volume_scale=1.0,
        tolerance=1e-10,
        max_iterations=60,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        composition.result.state, 1.0, 0.0, 1.0
    )
    step = 2e-5
    plus = solve_chapter5_wlc_fixed_composition(
        basis, lengths, densities + step,
        composition.result.state.field_coefficients, 1e8, 1.0,
        tolerance=1e-10, max_iterations=60,
    )
    minus = solve_chapter5_wlc_fixed_composition(
        basis, lengths, densities - step,
        composition.result.state.field_coefficients, 1e8, 1.0,
        tolerance=1e-10, max_iterations=60,
    )
    plus_f = evaluate_chapter5_wlc_free_energy(plus.result.state, 1.0, 0.0, 1.0)
    minus_f = evaluate_chapter5_wlc_free_energy(minus.result.state, 1.0, 0.0, 1.0)
    numerical = (plus_f.free_energy_density-minus_f.free_energy_density)/(2*step)

    assert numerical == pytest.approx(
        ledger.aggregate_chemical_potentials[0],
        rel=3e-4,
    )
```

- [ ] **Step 3: Verify the isotropic and rigid reference limits**

Append these complete tests:

```python
from chromonic.chapter5_annealed import solve_chapter5_annealed_phase_state
from chromonic.odf import legendre_p2


def test_wlc_free_energy_recovers_exact_annealed_isotropic_ledger():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    reference = evaluate_chapter5_annealed_isotropic_state(
        grid=basis.grid,
        molecular_density=0.8,
        length_cutoff=8,
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        azimuth_points=192,
    )
    residual = evaluate_chapter5_wlc_phase_residual(
        basis=basis,
        lengths=np.arange(1, 9, dtype=float),
        molecular_density=0.8,
        field_coefficients=np.zeros(6),
        lambda_effective=-np.log(reference.geometric_ratio),
        beta=1.0,
        stacking_energy=0.7,
        excluded_volume_scale=0.2,
        persistence_length=5.0,
    )
    ledger = evaluate_chapter5_wlc_free_energy(
        residual.state, 1.0, 0.7, 0.2
    )

    assert ledger.free_energy_density == pytest.approx(
        reference.functional.free_energy_density,
        rel=3e-4,
    )
    assert ledger.osmotic_pressure == pytest.approx(
        reference.functional.osmotic_pressure,
        rel=3e-4,
    )


def test_wlc_phase_approaches_rigid_annealed_order_and_pressure():
    basis = even_legendre_wlc_basis(maximum_degree=20, quadrature_points=160)
    wlc = solve_chapter5_wlc_phase(
        basis=basis,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field_coefficients=np.array(
            [-1.8, 0.2, -0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ),
        initial_lambda_effective=1.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=1e8,
        tolerance=1e-9,
        max_iterations=60,
    )
    rigid = solve_chapter5_annealed_phase_state(
        grid=basis.grid,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field=np.pi / 4.0 - 0.5 * legendre_p2(basis.grid.nodes),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        tolerance=2e-7,
        max_iterations=40,
        finite_difference_step=2e-5,
        azimuth_points=192,
    )
    wlc_ledger = evaluate_chapter5_wlc_free_energy(
        wlc.result.state, 1.0, 0.0, 1.0
    )

    assert wlc.converged and rigid.converged
    assert wlc.result.state.total_order_parameter == pytest.approx(
        rigid.result.functional.order_parameters[0],
        abs=2e-3,
    )
    assert wlc_ledger.osmotic_pressure == pytest.approx(
        rigid.result.functional.osmotic_pressure,
        abs=2e-3,
    )
```

The `2e-3` rigid tolerances measure joint persistence/modal approximation,
not nonlinear residual tolerance.

- [ ] **Step 4: Run and commit Task 4**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py tests/test_chapter5_annealed.py -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc.py tests/test_chapter5_wlc.py
git diff --cached --check
git commit -m "feat: add derivative-consistent WLC free energy"
```

---

### Task 5: Branch-Preserving WLC I-N Coexistence and Fractionation

**Files:**
- Modify: `src/chromonic/chapter5_wlc.py`
- Modify: `tests/test_chapter5_wlc.py`

**Interfaces:**
- Produce `Chapter5WLCCoexistenceResidual`, `Chapter5WLCCoexistenceRoot`, `evaluate_chapter5_wlc_coexistence_point`, `solve_chapter5_wlc_coexistence`, and `chapter5_wlc_nematic_fraction` with the exact calls below.
- Reuse only `evaluate_chapter5_annealed_isotropic_state`; solve isotropic multiplier equality with a log-safe finite geometric sum as in `chapter5_semiflexible.py`.

- [ ] **Step 1: Write multiplier-elimination test**

```python
from chromonic.chapter5_wlc import (
    chapter5_wlc_nematic_fraction,
    evaluate_chapter5_wlc_coexistence_point,
    solve_chapter5_wlc_coexistence,
)


def test_wlc_coexistence_point_eliminates_physical_multiplier():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    point = evaluate_chapter5_wlc_coexistence_point(
        basis=basis,
        lengths=np.arange(1, 4, dtype=float),
        nematic_molecular_density=4.3,
        initial_isotropic_molecular_density=3.1,
        initial_field_coefficients=np.array([-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        phase_max_iterations=60,
        finite_difference_step=1e-5,
        azimuth_points=96,
    )

    assert point.nematic.converged
    assert abs(point.multiplier_residual) < 1e-10
    assert np.isfinite(point.pressure_residual)
```

- [ ] **Step 2: Implement the coexistence point**

At each nematic density:

```text
solve WLC phase;
target lambda_phys = lambda_eff-w0;
bisect rho_I until exact isotropic beta_lambda_1 equals target;
evaluate both pressures;
return [multiplier residual, pressure residual] and WLC tail diagnostic.
```

The isotropic bracket function must evaluate `lambda_I(rho)` from a log-sum-exp
finite geometric series and instantiate the full isotropic state only at the
final root, preventing long-cutoff underflow.

- [ ] **Step 3: Write and implement the finite-persistence coexistence root**

```python
def test_wlc_coexistence_closes_ordered_fractionating_root():
    basis = even_legendre_wlc_basis(maximum_degree=12, quadrature_points=96)
    root = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.arange(1, 4, dtype=float),
        initial_isotropic_molecular_density=3.1,
        initial_nematic_molecular_density=4.3,
        initial_field_coefficients=np.array([-1.5, 0.15, -0.03, 0.006, 0.0, 0.0]),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=1e-6,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
        azimuth_points=96,
    )

    assert root.converged
    assert root.result.isotropic_molecular_density < root.result.nematic_molecular_density
    assert abs(root.result.multiplier_residual) < 1e-6
    assert abs(root.result.pressure_residual) < 1e-6
    assert root.result.nematic.result.state.total_order_parameter > 0.1
    isotropic_mean = (
        root.result.isotropic_molecular_density
        / root.result.isotropic.functional.aggregate_density
    )
    assert root.result.nematic.result.state.mean_length > isotropic_mean
```

Implement geometric scanning and log-density bisection exactly as in the
Gaussian branch-preserving solver: inherit the nearest ordered endpoint's field
and multiplier, reject a branch-lost point, and retain the best pressure
residual. `converged` means the finite thermodynamic root closed; status reports
tail failure separately.

- [ ] **Step 4: Add rigid monodisperse coexistence benchmark and lever rule**

```python
def test_wlc_rigid_monodisperse_binodal_matches_annealed_reference():
    basis = even_legendre_wlc_basis(maximum_degree=20, quadrature_points=160)
    root = solve_chapter5_wlc_coexistence(
        basis=basis,
        lengths=np.array([1.0]),
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        initial_field_coefficients=np.array(
            [-1.8, 0.2, -0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ),
        initial_lambda_effective=2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=1e8,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=1e-5,
        azimuth_points=160,
    )

    assert root.converged
    assert root.result.isotropic_molecular_density == pytest.approx(4.1884, rel=3e-3)
    assert root.result.nematic_molecular_density == pytest.approx(5.3361, rel=3e-3)
    midpoint = 0.5 * (
        root.result.isotropic_molecular_density
        + root.result.nematic_molecular_density
    )
    assert chapter5_wlc_nematic_fraction(root, midpoint) == pytest.approx(0.5)
```

- [ ] **Step 5: Run and commit Task 5**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py tests/test_chapter5_annealed.py -W error::RuntimeWarning
git add src/chromonic/chapter5_wlc.py tests/test_chapter5_wlc.py
git diff --cached --check
git commit -m "feat: solve WLC Onsager coexistence"
```

---

### Task 6: Length/Modal Refinement and Reproducible WLC Verdict

**Files:**
- Modify: `src/chromonic/chapter5_wlc.py`
- Modify: `tests/test_chapter5_wlc.py`
- Create: `scripts/check_chapter5_wlc_onsager.py`
- Create: `research_log/2026-07-11-chapter5-wlc-onsager.md`

**Interfaces:**
- Produce `Chapter5WLCRefinementPoint`, `Chapter5WLCRefinementScan`, and `scan_chapter5_wlc_refinement` with the exact call below.
- A point stores persistence length, modal cutoff, length cutoff, coexistence root, phase means, terminal weight, `tau_WLC`, and all convergence residuals.

- [ ] **Step 1: Write a reduced two-axis continuation test**

```python
from chromonic.chapter5_wlc import scan_chapter5_wlc_refinement


def test_wlc_refinement_preserves_requested_mode_and_length_order():
    scan = scan_chapter5_wlc_refinement(
        persistence_lengths=(10.0,),
        maximum_degrees=(4, 6),
        length_cutoffs=(2, 3),
        quadrature_points=64,
        azimuth_points=64,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=3.2,
        initial_nematic_molecular_density=4.3,
        phase_tolerance=1e-7,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
        finite_difference_step=2e-5,
    )

    assert [point.maximum_degree for point in scan.points] == [4, 4, 6, 6]
    assert [point.length_cutoff for point in scan.points] == [2, 3, 2, 3]
    assert all(point.root.converged for point in scan.points)
```

- [ ] **Step 2: Implement continuation and classification**

Continuation rules are exact:

```text
increase Lmax: extrapolate log rho_l only for reporting seeds, retain field
               and lambda from the previous WLC root, then re-solve;
increase degree: zero-pad higher field modes, retain lower modes and lambda,
                 then re-solve every requested Lmax;
increase l_p: use the same-degree/same-length previous branch as seed and
              re-solve.
```

The final status order is:

```text
wlc_coexistence_not_converged
wlc_tail_non_normalizable
wlc_length_cutoff_not_converged
wlc_modal_cutoff_not_converged
wlc_binodal_converged
```

Use `1e-4` terminal weight and `1e-3` relative changes in both coexistence
densities and both mean lengths. Modal convergence compares the last two
maximum degrees at the largest common length cutoff.

- [ ] **Step 3: Create the full reproduction script**

`scripts/check_chapter5_wlc_onsager.py` must run:

```text
l_p = 3,5,10,30,100
maximum degree = 12,16,20
Lmax = 20,40,80,160
```

It prints one row with:

```text
lp degree Lmax rho_I rho_N mean_I mean_N S_N
zeta_max tau_WLC terminal_weight
phase_residual multiplier_residual pressure_residual
root_status
```

It exits nonzero only when a finite-cutoff thermodynamic root fails. A
non-normalizable or non-refined physical result is printed with `check=passed`
and its bounded status.

- [ ] **Step 4: Run focused, reproduction, and regression gates**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py -W error::RuntimeWarning
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py tests/test_chapter5_semiflexible.py tests/test_chapter5_binodal.py -W error::RuntimeWarning
PYTHONPATH=src:. python -W error scripts/check_chapter5_wlc_onsager.py
```

If the full 60-point scan exceeds the ordinary test runtime, keep it only in
the reproduction script; pytest retains the deterministic reduced scan.

- [ ] **Step 5: Write the research log from generated output**

The log must contain the equations actually implemented, derivative and limit
checks, the generated persistence/mode/length table, residual maxima, exact
tail verdict, length fractionation, and a requirement-by-requirement claim
boundary. It must explicitly state whether WLC changes the Gaussian-marginal
branches and whether the rigid singularity remains recovered.

- [ ] **Step 6: Run the full suite and classify unrelated failures**

```bash
PYTHONPATH=src:. pytest -q -W error::RuntimeWarning
```

For the currently known failure, run:

```bash
git diff main...HEAD -- \
  src/chromonic/chapter5_residual.py \
  tests/test_chapter5_residual.py
```

It remains unrelated unless this feature modifies either path. For any new
failure, run the same command with the exact path printed by pytest before
attributing it to this feature.

- [ ] **Step 7: Commit only WLC-owned artifacts**

```bash
git add \
  src/chromonic/chapter5_wlc.py \
  tests/test_chapter5_wlc.py \
  scripts/check_chapter5_wlc_onsager.py \
  research_log/2026-07-11-chapter5-wlc-onsager.md
git diff --cached --check
git commit -m "feat: diagnose WLC Onsager Chapter 5 binodal"
```

## Final Claim Gate

Report the strongest condition actually supported:

```text
Finite WLC phase root:
    field and molecular-mass residuals close.

Finite WLC binodal:
    phase roots plus physical multiplier and pressure equality close.

Normalizable WLC binodal:
    finite binodal plus tau_WLC < 0.

Length-converged WLC binodal:
    normalizable binodal plus terminal-weight and Lmax gates.

Modal-and-length-converged axisymmetric WLC solution:
    length-converged binodal plus even-Legendre refinement gate.
```

Only the final condition closes the uniform axisymmetric WLC version of
Chapter 5. It still does not claim full Chapter 6 `Y_lm`, unified Maier-Saupe,
or solvent/salt mechanism closure.
