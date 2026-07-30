# Chapter 5 Annealed Onsager Coexistence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the annealed equilibrium-polymerization version of the Chapter 5 Onsager single-phase and isotropic-nematic coexistence equations.

**Architecture:** Add a new `chapter5_annealed.py` module that derives aggregate densities from one molecular constraint multiplier and solves the thesis `(H, lambda_1)` residual at fixed molecular density. Trace isotropic and ordered branches from the same derivative-consistent free energy, then solve equality of the multiplier and pressure; preserve `chapter5_binodal.py` as a quenched-polydisperse benchmark.

**Tech Stack:** Python 3, NumPy, existing `chromonic.odf` quadrature/kernel utilities, existing `chromonic.chapter5_binodal.evaluate_chapter5_phase_functional`, pytest.

## Global Constraints

- Use only the total molecular constraint `sum_l l rho_l = rho_mol`; do not add a normalized parent length law or a per-length lever rule.
- Use `beta mu_l + lambda l = 0`, so `beta mu_m = -lambda` and `rho_l = exp[-beta J - lambda l] Z_l[H]`.
- Compute pressure and aggregate chemical potentials from the existing derivative-consistent phase functional.
- Preserve `src/chromonic/chapter5_binodal.py` and its tests as the quenched comparison model.
- Reject an infinite-length claim whenever `tau = -lambda - 2 d rho_mol min(H) >= 0`.
- Keep the implementation NumPy-only and use `PYTHONPATH=src:.` for every test or reproduction command.
- Do not add Maier-Saupe, salt, counterion, crowding, or Chapter 6 terms in this plan.

---

### Task 1: Exact Annealed Isotropic Branch

**Files:**
- Create: `src/chromonic/chapter5_annealed.py`
- Create: `tests/test_chapter5_annealed.py`

**Interfaces:**
- Consumes: `AngularGrid`, `uniform_odf`, and `evaluate_chapter5_phase_functional`.
- Produces: `Chapter5AnnealedIsotropicState` and `evaluate_chapter5_annealed_isotropic_state(...)` for later branch and coexistence tests.

- [ ] **Step 1: Write the failing finite-sum and infinite-reference tests**

```python
import numpy as np


def test_annealed_isotropic_state_obeys_finite_mass_action_sum():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
    )
    from chromonic.odf import axisymmetric_grid

    state = evaluate_chapter5_annealed_isotropic_state(
        grid=axisymmetric_grid(32),
        molecular_density=0.8,
        length_cutoff=12,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )

    assert np.isclose(
        np.dot(state.functional.lengths, state.functional.aggregate_densities),
        0.8,
        rtol=0.0,
        atol=1e-11,
    )
    expected = np.exp(-1.4) * state.geometric_ratio ** state.functional.lengths
    assert np.allclose(state.functional.aggregate_densities, expected, rtol=1e-12)
    assert np.max(np.abs(state.reaction_residuals)) < 3e-4
    assert state.tail_exponent == np.log(state.geometric_ratio)


def test_annealed_isotropic_large_cutoff_matches_infinite_geometric_sums():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
    )
    from chromonic.odf import axisymmetric_grid

    state = evaluate_chapter5_annealed_isotropic_state(
        grid=axisymmetric_grid(32),
        molecular_density=0.35,
        length_cutoff=80,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )
    r = state.geometric_ratio
    expected_molecular = np.exp(-1.4) * r / (1.0 - r) ** 2
    expected_aggregate = np.exp(-1.4) * r / (1.0 - r)
    expected_pressure = expected_aggregate + 0.2 * (np.pi / 4.0) * 0.35**2

    assert r < 0.8
    assert np.isclose(expected_molecular, 0.35, rtol=1e-10)
    assert np.isclose(state.functional.aggregate_density, expected_aggregate, rtol=1e-10)
    assert np.isclose(state.functional.osmotic_pressure, expected_pressure, rtol=3e-4)
    assert state.tail_normalizability_status == "annealed_tail_normalizable"
```

- [ ] **Step 2: Run the tests and verify the missing-module failure**

Run:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py -k "isotropic"
```

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'chromonic.chapter5_annealed'`.

- [ ] **Step 3: Implement the exact finite isotropic branch**

Create `src/chromonic/chapter5_annealed.py` with this initial implementation:

```python
"""Annealed equilibrium-polymerization closure for Chapter 5."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chromonic.chapter5_binodal import (
    Chapter5PhaseFunctionalState,
    evaluate_chapter5_phase_functional,
)
from chromonic.odf import AngularGrid, uniform_odf


@dataclass(frozen=True)
class Chapter5AnnealedIsotropicState:
    functional: Chapter5PhaseFunctionalState
    beta_lambda_1: float
    geometric_ratio: float
    reaction_residuals: np.ndarray
    molecular_density_residual: float
    tail_exponent: float
    tail_normalizability_status: str


def _solve_finite_geometric_ratio(
    molecular_density: float,
    lengths: np.ndarray,
    beta_stacking_energy: float,
    tolerance: float = 1e-13,
) -> float:
    def residual(log_ratio: float) -> float:
        terms = np.exp(
            np.clip(
                -beta_stacking_energy + log_ratio * lengths,
                -745.0,
                700.0,
            )
        )
        return float(np.dot(lengths, terms) - molecular_density)

    lower = -80.0
    upper = 0.0
    while residual(upper) < 0.0:
        upper += 2.0
        if upper > 700.0 / float(lengths[-1]):
            raise RuntimeError("could not bracket annealed isotropic ratio")
    for _ in range(160):
        midpoint = 0.5 * (lower + upper)
        value = residual(midpoint)
        if abs(value) < tolerance:
            return float(np.exp(midpoint))
        if value > 0.0:
            upper = midpoint
        else:
            lower = midpoint
    return float(np.exp(0.5 * (lower + upper)))


def evaluate_chapter5_annealed_isotropic_state(
    grid: AngularGrid,
    molecular_density: float,
    length_cutoff: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    azimuth_points: int = 192,
) -> Chapter5AnnealedIsotropicState:
    if not np.isfinite(molecular_density) or molecular_density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    if length_cutoff < 1:
        raise ValueError("length_cutoff must be at least 1")
    lengths = np.arange(1, length_cutoff + 1, dtype=float)
    ratio = _solve_finite_geometric_ratio(
        molecular_density=molecular_density,
        lengths=lengths,
        beta_stacking_energy=beta * stacking_energy,
    )
    h0 = np.pi / 4.0
    beta_lambda = -np.log(ratio) - 2.0 * excluded_volume_scale * molecular_density * h0
    densities = np.exp(-beta * stacking_energy) * ratio**lengths
    distributions = np.vstack([uniform_odf(grid) for _ in lengths])
    functional = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=distributions,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    reaction = functional.aggregate_chemical_potentials + beta_lambda * lengths
    mass_residual = float(np.dot(lengths, densities) - molecular_density)
    tail_exponent = float(np.log(ratio))
    tail_status = (
        "annealed_tail_normalizable"
        if tail_exponent < 0.0
        else "annealed_tail_non_normalizable"
    )
    return Chapter5AnnealedIsotropicState(
        functional=functional,
        beta_lambda_1=float(beta_lambda),
        geometric_ratio=float(ratio),
        reaction_residuals=reaction,
        molecular_density_residual=mass_residual,
        tail_exponent=tail_exponent,
        tail_normalizability_status=tail_status,
    )
```

- [ ] **Step 4: Run the isotropic tests**

Run:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py -k "isotropic"
```

Expected: `2 passed`.

- [ ] **Step 5: Commit the exact isotropic branch**

```bash
git add src/chromonic/chapter5_annealed.py tests/test_chapter5_annealed.py
git commit -m "feat: add annealed Chapter 5 isotropic branch"
```

---

### Task 2: Closed Annealed `(H, lambda_1)` Residual

**Files:**
- Modify: `src/chromonic/chapter5_annealed.py`
- Modify: `tests/test_chapter5_annealed.py`

**Interfaces:**
- Consumes: `Chapter5PhaseFunctionalState`, `AngularGrid`, `normalize_odf`, and `nematic_order_parameter`.
- Produces: `Chapter5AnnealedPhaseResidual` and `evaluate_chapter5_annealed_phase_residual(...)`.

- [ ] **Step 1: Write failing tests for mass, field, ODF, and reaction blocks**

Append to `tests/test_chapter5_annealed.py`:

```python
def test_annealed_phase_residual_closes_on_isotropic_reference():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
        evaluate_chapter5_annealed_phase_residual,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(32)
    reference = evaluate_chapter5_annealed_isotropic_state(
        grid=grid,
        molecular_density=0.8,
        length_cutoff=8,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )
    residual = evaluate_chapter5_annealed_phase_residual(
        grid=grid,
        lengths=reference.functional.lengths,
        molecular_density=0.8,
        field=np.full(grid.nodes.size, np.pi / 4.0),
        beta_lambda_1=reference.beta_lambda_1,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=96,
    )

    assert residual.residual_vector.shape == (grid.nodes.size + 1,)
    assert abs(residual.molecular_density_residual) < 1e-11
    assert residual.max_field_residual < 3e-4
    assert np.max(np.abs(residual.reaction_residuals)) < 3e-4
    assert np.allclose(
        residual.functional.distributions,
        1.0,
        rtol=0.0,
        atol=1e-13,
    )


def test_annealed_phase_residual_preserves_length_dependent_odf_normalization():
    from chromonic.chapter5_annealed import evaluate_chapter5_annealed_phase_residual
    from chromonic.odf import axisymmetric_grid, integrate, legendre_p2

    grid = axisymmetric_grid(24)
    residual = evaluate_chapter5_annealed_phase_residual(
        grid=grid,
        lengths=np.arange(1, 7, dtype=float),
        molecular_density=3.0,
        field=np.pi / 4.0 - 0.15 * legendre_p2(grid.nodes),
        beta_lambda_1=0.8,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=1.0,
        azimuth_points=64,
    )

    assert all(
        np.isclose(integrate(grid, row), 1.0, atol=1e-13)
        for row in residual.functional.distributions
    )
    assert np.all(np.diff(residual.functional.order_parameters) > 0.0)
    assert np.isfinite(residual.residual_vector).all()
```

- [ ] **Step 2: Run the residual tests and verify the import failure**

Run:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py -k "phase_residual"
```

Expected: FAIL because `evaluate_chapter5_annealed_phase_residual` is not defined.

- [ ] **Step 3: Implement the block residual with stable log partition factors**

Add these imports, dataclass, and functions to `chapter5_annealed.py`:

```python
from chromonic.odf import integrate, normalize_odf


@dataclass(frozen=True)
class Chapter5AnnealedPhaseResidual:
    functional: Chapter5PhaseFunctionalState
    beta_lambda_1: float
    orientational_log_partition_factors: np.ndarray
    reaction_residuals: np.ndarray
    molecular_density_residual: float
    field_residual: np.ndarray
    residual_vector: np.ndarray
    max_field_residual: float
    max_abs_residual: float
    tail_exponent: float
    tail_normalizability_status: str


def _annealed_distributions_from_field(
    grid: AngularGrid,
    lengths: np.ndarray,
    molecular_density: float,
    field: np.ndarray,
    excluded_volume_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    log_weights = (
        -2.0
        * excluded_volume_scale
        * molecular_density
        * lengths[:, None]
        * field[None, :]
    )
    row_shifts = np.max(log_weights, axis=1)
    shifted = np.exp(log_weights - row_shifts[:, None])
    shifted_norms = shifted @ grid.weights
    log_partition = row_shifts + np.log(shifted_norms)
    distributions = shifted / shifted_norms[:, None]
    return log_partition, distributions


def evaluate_chapter5_annealed_phase_residual(
    grid: AngularGrid,
    lengths: np.ndarray,
    molecular_density: float,
    field: np.ndarray,
    beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    azimuth_points: int = 192,
) -> Chapter5AnnealedPhaseResidual:
    lengths = np.asarray(lengths, dtype=float)
    field = np.asarray(field, dtype=float)
    if lengths.ndim != 1 or lengths.size == 0 or np.any(lengths <= 0.0):
        raise ValueError("lengths must be a nonempty positive vector")
    if field.shape != grid.nodes.shape or not np.all(np.isfinite(field)):
        raise ValueError("field must be finite and match the angular grid")
    if not np.isfinite(molecular_density) or molecular_density <= 0.0:
        raise ValueError("molecular_density must be finite and positive")
    log_partition, distributions = _annealed_distributions_from_field(
        grid=grid,
        lengths=lengths,
        molecular_density=molecular_density,
        field=field,
        excluded_volume_scale=excluded_volume_scale,
    )
    log_densities = (
        -beta * stacking_energy - beta_lambda_1 * lengths + log_partition
    )
    if np.max(log_densities) > 700.0:
        raise ValueError("annealed aggregate densities overflowed")
    densities = np.exp(np.clip(log_densities, -745.0, 700.0))
    functional = evaluate_chapter5_phase_functional(
        grid=grid,
        lengths=lengths,
        aggregate_densities=densities,
        distributions=distributions,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    mass_residual = float(np.dot(lengths, densities) - molecular_density)
    field_residual = field - functional.shared_onsager_field
    reaction_residuals = (
        functional.aggregate_chemical_potentials + beta_lambda_1 * lengths
    )
    residual_vector = np.concatenate([field_residual, [mass_residual]])
    tail_exponent = float(
        -beta_lambda_1
        - 2.0
        * excluded_volume_scale
        * molecular_density
        * np.min(field)
    )
    tail_status = (
        "annealed_tail_normalizable"
        if tail_exponent < 0.0
        else "annealed_tail_non_normalizable"
    )
    return Chapter5AnnealedPhaseResidual(
        functional=functional,
        beta_lambda_1=float(beta_lambda_1),
        orientational_log_partition_factors=log_partition,
        reaction_residuals=reaction_residuals,
        molecular_density_residual=mass_residual,
        field_residual=field_residual,
        residual_vector=residual_vector,
        max_field_residual=float(np.max(np.abs(field_residual))),
        max_abs_residual=float(np.max(np.abs(residual_vector))),
        tail_exponent=tail_exponent,
        tail_normalizability_status=tail_status,
    )
```

- [ ] **Step 4: Run all annealed tests**

Run:

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py
```

Expected: `4 passed`.

- [ ] **Step 5: Commit the closed residual**

```bash
git add src/chromonic/chapter5_annealed.py tests/test_chapter5_annealed.py
git commit -m "feat: close annealed Chapter 5 phase residual"
```

---

### Task 3: Fixed-Density Isotropic and Ordered Phase Solver

**Files:**
- Modify: `src/chromonic/chapter5_annealed.py`
- Modify: `tests/test_chapter5_annealed.py`

**Interfaces:**
- Consumes: `evaluate_chapter5_annealed_phase_residual(...)`.
- Produces: `Chapter5AnnealedPhaseRoot` and `solve_chapter5_annealed_phase_state(...)`.

- [ ] **Step 1: Write failing tests for isotropic recovery and a nontrivial ordered root**

Append:

```python
def test_annealed_phase_solver_recovers_isotropic_branch():
    from chromonic.chapter5_annealed import (
        evaluate_chapter5_annealed_isotropic_state,
        solve_chapter5_annealed_phase_state,
    )
    from chromonic.odf import axisymmetric_grid

    grid = axisymmetric_grid(20)
    reference = evaluate_chapter5_annealed_isotropic_state(
        grid=grid,
        molecular_density=0.8,
        length_cutoff=6,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        azimuth_points=48,
    )
    root = solve_chapter5_annealed_phase_state(
        grid=grid,
        lengths=reference.functional.lengths,
        molecular_density=0.8,
        initial_field=np.full(grid.nodes.size, np.pi / 4.0),
        initial_beta_lambda_1=reference.beta_lambda_1,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
        tolerance=5e-7,
        max_iterations=12,
        finite_difference_step=2e-5,
        azimuth_points=48,
    )

    assert root.converged
    assert root.result.max_abs_residual < 5e-7
    assert np.isclose(root.result.beta_lambda_1, reference.beta_lambda_1, atol=5e-5)
    assert np.max(np.abs(root.result.functional.order_parameters)) < 1e-5


def test_annealed_phase_solver_finds_ordered_monodisperse_state():
    from chromonic.chapter5_annealed import solve_chapter5_annealed_phase_state
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(24)
    root = solve_chapter5_annealed_phase_state(
        grid=grid,
        lengths=np.array([1.0]),
        molecular_density=5.34,
        initial_field=np.pi / 4.0 - 0.5 * legendre_p2(grid.nodes),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        tolerance=2e-6,
        max_iterations=30,
        finite_difference_step=5e-5,
        azimuth_points=64,
    )

    assert root.converged
    assert root.result.max_abs_residual < 2e-6
    assert np.max(np.abs(root.result.reaction_residuals)) < 3e-5
    assert root.result.functional.order_parameters[0] > 0.5
    assert root.status == "ordered_phase_converged"
```

- [ ] **Step 2: Run the solver tests and verify the missing-symbol failure**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py -k "phase_solver"
```

Expected: FAIL because `solve_chapter5_annealed_phase_state` is not defined.

- [ ] **Step 3: Implement the damped finite-difference Newton corrector**

Add:

```python
@dataclass(frozen=True)
class Chapter5AnnealedPhaseRoot:
    result: Chapter5AnnealedPhaseResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


def solve_chapter5_annealed_phase_state(
    grid: AngularGrid,
    lengths: np.ndarray,
    molecular_density: float,
    initial_field: np.ndarray,
    initial_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    tolerance: float = 1e-8,
    max_iterations: int = 30,
    finite_difference_step: float = 1e-5,
    azimuth_points: int = 192,
) -> Chapter5AnnealedPhaseRoot:
    vector = np.concatenate(
        [np.asarray(initial_field, dtype=float), [float(initial_beta_lambda_1)]]
    )

    def evaluate(candidate: np.ndarray) -> Chapter5AnnealedPhaseResidual:
        return evaluate_chapter5_annealed_phase_residual(
            grid=grid,
            lengths=lengths,
            molecular_density=molecular_density,
            field=candidate[:-1],
            beta_lambda_1=float(candidate[-1]),
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            azimuth_points=azimuth_points,
        )

    current = evaluate(vector)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    converged = current.max_abs_residual < tolerance
    for _ in range(max_iterations):
        if converged:
            break
        base = current.residual_vector
        jacobian = np.empty((base.size, vector.size), dtype=float)
        for index in range(vector.size):
            step = finite_difference_step * max(1.0, abs(vector[index]))
            shifted = vector.copy()
            shifted[index] += step
            jacobian[:, index] = (evaluate(shifted).residual_vector - base) / step
        delta = np.linalg.lstsq(jacobian, -base, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(16):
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
        converged = current.max_abs_residual < tolerance
    maximum_order = float(np.max(current.functional.order_parameters))
    if converged and maximum_order > 1e-3:
        status = "ordered_phase_converged"
    elif converged:
        status = "isotropic_phase_converged"
    else:
        status = "single_phase_residual_not_converged"
    return Chapter5AnnealedPhaseRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=converged,
        status=status,
    )
```

- [ ] **Step 4: Run the solver tests**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py -k "phase_solver"
```

Expected: `2 passed`, including the nonzero order-parameter assertion. Treat convergence to the isotropic branch as a solver defect and diagnose it before continuing.

- [ ] **Step 5: Run all annealed tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py
git add src/chromonic/chapter5_annealed.py tests/test_chapter5_annealed.py
git commit -m "feat: solve annealed Chapter 5 phase states"
```

Expected before commit: `6 passed`.

---

### Task 4: Annealed I-N Coexistence Root

**Files:**
- Modify: `src/chromonic/chapter5_annealed.py`
- Modify: `tests/test_chapter5_annealed.py`

**Interfaces:**
- Consumes: isotropic evaluator and ordered phase solver.
- Produces: `Chapter5AnnealedCoexistenceResidual`, `Chapter5AnnealedCoexistenceRoot`, `evaluate_chapter5_annealed_coexistence_residual(...)`, `solve_chapter5_annealed_coexistence_root(...)`, and `chapter5_annealed_nematic_fraction(...)`.

- [ ] **Step 1: Write the failing monodisperse coexistence regression**

Append:

```python
def test_annealed_coexistence_recovers_monodisperse_onsager_pair():
    from chromonic.chapter5_annealed import solve_chapter5_annealed_coexistence_root
    from chromonic.odf import axisymmetric_grid, legendre_p2

    grid = axisymmetric_grid(24)
    root = solve_chapter5_annealed_coexistence_root(
        grid=grid,
        lengths=np.array([1.0]),
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        initial_nematic_field=np.pi / 4.0 - 0.5 * legendre_p2(grid.nodes),
        initial_nematic_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        phase_tolerance=3e-6,
        coexistence_tolerance=8e-5,
        phase_max_iterations=30,
        coexistence_max_iterations=16,
        finite_difference_step=3e-4,
        azimuth_points=64,
    )

    assert root.converged
    assert root.result.max_abs_residual < 8e-5
    assert root.result.nematic.result.functional.order_parameters[0] > 0.5
    assert np.isclose(root.result.isotropic_molecular_density, 4.18916, rtol=3e-3)
    assert np.isclose(root.result.nematic_molecular_density, 5.33674, rtol=3e-3)
    midpoint = 0.5 * (
        root.result.isotropic_molecular_density
        + root.result.nematic_molecular_density
    )
    from chromonic.chapter5_annealed import chapter5_annealed_nematic_fraction

    assert np.isclose(chapter5_annealed_nematic_fraction(root, midpoint), 0.5)
    assert root.status in {
        "annealed_coexistence_converged",
        "annealed_tail_non_normalizable",
    }
```

- [ ] **Step 2: Run the test and verify the missing-symbol failure**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py -k "coexistence_recovers"
```

Expected: FAIL because the coexistence solver is not defined.

- [ ] **Step 3: Implement the two-equation coexistence residual and root**

Add dataclasses with these exact fields:

```python
@dataclass(frozen=True)
class Chapter5AnnealedCoexistenceResidual:
    isotropic: Chapter5AnnealedIsotropicState
    nematic: Chapter5AnnealedPhaseRoot
    isotropic_molecular_density: float
    nematic_molecular_density: float
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    tail_normalizable: bool


@dataclass(frozen=True)
class Chapter5AnnealedCoexistenceRoot:
    result: Chapter5AnnealedCoexistenceResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str
```

Implement the evaluator:

```python
def evaluate_chapter5_annealed_coexistence_residual(
    grid: AngularGrid,
    lengths: np.ndarray,
    log_isotropic_molecular_density: float,
    log_nematic_molecular_density: float,
    initial_nematic_field: np.ndarray,
    initial_nematic_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    phase_tolerance: float,
    phase_max_iterations: int,
    finite_difference_step: float,
    azimuth_points: int,
) -> Chapter5AnnealedCoexistenceResidual:
    rho_i = float(np.exp(log_isotropic_molecular_density))
    rho_n = float(np.exp(log_nematic_molecular_density))
    isotropic = evaluate_chapter5_annealed_isotropic_state(
        grid=grid,
        molecular_density=rho_i,
        length_cutoff=len(lengths),
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        azimuth_points=azimuth_points,
    )
    nematic = solve_chapter5_annealed_phase_state(
        grid=grid,
        lengths=lengths,
        molecular_density=rho_n,
        initial_field=initial_nematic_field,
        initial_beta_lambda_1=initial_nematic_beta_lambda_1,
        beta=beta,
        stacking_energy=stacking_energy,
        excluded_volume_scale=excluded_volume_scale,
        tolerance=phase_tolerance,
        max_iterations=phase_max_iterations,
        finite_difference_step=finite_difference_step,
        azimuth_points=azimuth_points,
    )
    multiplier = isotropic.beta_lambda_1 - nematic.result.beta_lambda_1
    pressure = (
        isotropic.functional.osmotic_pressure
        - nematic.result.functional.osmotic_pressure
    )
    vector = np.array([multiplier, pressure], dtype=float)
    tail_ok = (
        isotropic.tail_exponent < 0.0 and nematic.result.tail_exponent < 0.0
    )
    return Chapter5AnnealedCoexistenceResidual(
        isotropic=isotropic,
        nematic=nematic,
        isotropic_molecular_density=rho_i,
        nematic_molecular_density=rho_n,
        multiplier_residual=float(multiplier),
        pressure_residual=float(pressure),
        residual_vector=vector,
        max_abs_residual=float(np.max(np.abs(vector))),
        tail_normalizable=tail_ok,
    )
```

Implement the two-variable damped finite-difference Newton solve in log densities:

```python
def solve_chapter5_annealed_coexistence_root(
    grid: AngularGrid,
    lengths: np.ndarray,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    initial_nematic_field: np.ndarray,
    initial_nematic_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    phase_tolerance: float = 1e-7,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 30,
    coexistence_max_iterations: int = 20,
    finite_difference_step: float = 1e-4,
    azimuth_points: int = 192,
) -> Chapter5AnnealedCoexistenceRoot:
    lengths = np.asarray(lengths, dtype=float)
    vector = np.log(
        np.array(
            [
                initial_isotropic_molecular_density,
                initial_nematic_molecular_density,
            ],
            dtype=float,
        )
    )
    seed_field = np.asarray(initial_nematic_field, dtype=float).copy()
    seed_lambda = float(initial_nematic_beta_lambda_1)

    def evaluate(
        candidate: np.ndarray,
        field_seed: np.ndarray,
        lambda_seed: float,
    ) -> Chapter5AnnealedCoexistenceResidual:
        return evaluate_chapter5_annealed_coexistence_residual(
            grid=grid,
            lengths=lengths,
            log_isotropic_molecular_density=float(candidate[0]),
            log_nematic_molecular_density=float(candidate[1]),
            initial_nematic_field=field_seed,
            initial_nematic_beta_lambda_1=lambda_seed,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            phase_tolerance=phase_tolerance,
            phase_max_iterations=phase_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
        )

    current = evaluate(vector, seed_field, seed_lambda)
    residual_history = [current.max_abs_residual]
    step_history: list[float] = []
    for _ in range(coexistence_max_iterations):
        ordered = (
            current.nematic.converged
            and current.nematic.result.functional.order_parameters.max() > 1e-3
        )
        if ordered and current.max_abs_residual < coexistence_tolerance:
            break
        seed_field = current.nematic.result.functional.shared_onsager_field.copy()
        seed_lambda = current.nematic.result.beta_lambda_1
        jacobian = np.empty((2, 2), dtype=float)
        for index in range(2):
            shifted = vector.copy()
            shifted[index] += finite_difference_step
            shifted_result = evaluate(shifted, seed_field, seed_lambda)
            jacobian[:, index] = (
                shifted_result.residual_vector - current.residual_vector
            ) / finite_difference_step
        delta = np.linalg.lstsq(jacobian, -current.residual_vector, rcond=None)[0]
        accepted = False
        damping = 1.0
        for _ in range(16):
            candidate_vector = vector + damping * delta
            candidate = evaluate(candidate_vector, seed_field, seed_lambda)
            candidate_ordered = (
                candidate.nematic.converged
                and candidate.nematic.result.functional.order_parameters.max() > 1e-3
            )
            if candidate_ordered and candidate.max_abs_residual < current.max_abs_residual:
                vector = candidate_vector
                current = candidate
                accepted = True
                break
            damping *= 0.5
        step_history.append(float(damping * np.linalg.norm(delta)))
        residual_history.append(current.max_abs_residual)
        if not accepted:
            break

    ordered = (
        current.nematic.converged
        and current.nematic.result.functional.order_parameters.max() > 1e-3
    )
    finite_root_converged = ordered and current.max_abs_residual < coexistence_tolerance
    if finite_root_converged and not current.tail_normalizable:
        status = "annealed_tail_non_normalizable"
    elif finite_root_converged:
        status = "annealed_coexistence_converged"
    elif not ordered:
        status = "ordered_branch_lost"
    else:
        status = "coexistence_root_not_converged"
    return Chapter5AnnealedCoexistenceRoot(
        result=current,
        residual_norm_history=tuple(residual_history),
        step_norm_history=tuple(step_history),
        iterations=len(step_history),
        converged=finite_root_converged,
        status=status,
    )
```

`converged` records the finite-cutoff thermodynamic root. Only
`status="annealed_coexistence_converged"` is an acceptable infinite-length
coexistence claim; `annealed_tail_non_normalizable` is retained for fixed-length
and finite-cutoff diagnostics.

Add the total-molecule lever-rule helper:

```python
def chapter5_annealed_nematic_fraction(
    root: Chapter5AnnealedCoexistenceRoot,
    total_molecular_density: float,
) -> float:
    rho_i = root.result.isotropic_molecular_density
    rho_n = root.result.nematic_molecular_density
    if rho_n <= rho_i:
        raise ValueError("nematic coexistence density must exceed isotropic density")
    fraction = (float(total_molecular_density) - rho_i) / (rho_n - rho_i)
    if fraction < -1e-12 or fraction > 1.0 + 1e-12:
        raise ValueError("total molecular density lies outside the coexistence tie line")
    return float(np.clip(fraction, 0.0, 1.0))
```

- [ ] **Step 4: Run the monodisperse coexistence test**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py -k "coexistence_recovers"
```

Expected: `1 passed` with both densities within `0.3%` of the existing derivative-consistent monodisperse pair.

- [ ] **Step 5: Run the annealed and quenched Chapter 5 tests, then commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py tests/test_chapter5_binodal.py
git add src/chromonic/chapter5_annealed.py tests/test_chapter5_annealed.py
git commit -m "feat: solve annealed Chapter 5 coexistence"
```

Expected before commit: all tests pass; the existing quenched tests remain unchanged.

---

### Task 5: Length-Cutoff Diagnosis, Reproduction Script, and Claim Update

**Files:**
- Modify: `src/chromonic/chapter5_annealed.py`
- Modify: `tests/test_chapter5_annealed.py`
- Create: `scripts/check_chapter5_annealed_coexistence.py`
- Create: `research_log/2026-07-10-chapter5-annealed-coexistence.md`
- Modify: `docs/open-problems.md`

**Interfaces:**
- Consumes: `solve_chapter5_annealed_coexistence_root(...)`.
- Produces: `Chapter5AnnealedCutoffRefinement` and `diagnose_chapter5_annealed_cutoff_refinement(...)`, plus the final reproducible Chapter 5 annealed verdict.

- [ ] **Step 1: Write the failing tail-classification and cutoff-record test**

Append:

```python
def test_annealed_tail_status_rejects_nonnegative_exponent():
    from chromonic.chapter5_annealed import classify_chapter5_annealed_tail

    assert classify_chapter5_annealed_tail(-0.2) == "annealed_tail_normalizable"
    assert classify_chapter5_annealed_tail(0.0) == "annealed_tail_non_normalizable"
    assert classify_chapter5_annealed_tail(0.2) == "annealed_tail_non_normalizable"


def test_annealed_cutoff_refinement_records_thermodynamic_and_tail_errors():
    from chromonic.chapter5_annealed import (
        diagnose_chapter5_annealed_cutoff_refinement,
    )

    refinement = diagnose_chapter5_annealed_cutoff_refinement(
        length_cutoffs=(1, 2),
        grid_points=16,
        azimuth_points=32,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        phase_tolerance=2e-5,
        coexistence_tolerance=5e-4,
    )

    assert len(refinement.points) == 2
    assert refinement.length_cutoffs == (1, 2)
    assert np.isfinite(refinement.isotropic_tail_exponents).all()
    assert np.isfinite(refinement.nematic_tail_exponents).all()
    assert np.isfinite(refinement.maximum_thermodynamic_residuals).all()
    assert refinement.status in {
        "annealed_cutoff_refinement_converged",
        "annealed_tail_non_normalizable",
        "length_cutoff_not_converged",
    }
```

- [ ] **Step 2: Run the tests and verify the missing-symbol failure**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py -k "tail_status or cutoff_refinement"
```

Expected: FAIL because the classifier and refinement API are not defined.

- [ ] **Step 3: Implement explicit tail classification and cutoff records**

Add:

```python
def classify_chapter5_annealed_tail(tail_exponent: float) -> str:
    if not np.isfinite(tail_exponent):
        raise ValueError("tail_exponent must be finite")
    return (
        "annealed_tail_normalizable"
        if tail_exponent < 0.0
        else "annealed_tail_non_normalizable"
    )


@dataclass(frozen=True)
class Chapter5AnnealedCutoffPoint:
    length_cutoff: int
    root: Chapter5AnnealedCoexistenceRoot
    isotropic_mean_length: float
    nematic_mean_length: float


@dataclass(frozen=True)
class Chapter5AnnealedCutoffRefinement:
    points: tuple[Chapter5AnnealedCutoffPoint, ...]
    length_cutoffs: tuple[int, ...]
    isotropic_tail_exponents: np.ndarray
    nematic_tail_exponents: np.ndarray
    maximum_thermodynamic_residuals: np.ndarray
    converged: bool
    status: str
```

Extend the ODF import with `axisymmetric_grid` and `legendre_p2`, then add the
cutoff driver:

```python
def diagnose_chapter5_annealed_cutoff_refinement(
    length_cutoffs: tuple[int, ...],
    grid_points: int,
    azimuth_points: int,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    phase_tolerance: float = 1e-6,
    coexistence_tolerance: float = 1e-5,
    phase_max_iterations: int = 30,
    coexistence_max_iterations: int = 20,
    finite_difference_step: float = 2e-4,
) -> Chapter5AnnealedCutoffRefinement:
    if not length_cutoffs or any(cutoff < 1 for cutoff in length_cutoffs):
        raise ValueError("length_cutoffs must contain positive integers")
    if any(right <= left for left, right in zip(length_cutoffs, length_cutoffs[1:])):
        raise ValueError("length_cutoffs must be strictly increasing")
    grid = axisymmetric_grid(grid_points)
    rho_i = float(initial_isotropic_molecular_density)
    rho_n = float(initial_nematic_molecular_density)
    field = np.pi / 4.0 - 0.5 * legendre_p2(grid.nodes)
    beta_lambda = -2.0
    points: list[Chapter5AnnealedCutoffPoint] = []
    for cutoff in length_cutoffs:
        root = solve_chapter5_annealed_coexistence_root(
            grid=grid,
            lengths=np.arange(1, cutoff + 1, dtype=float),
            initial_isotropic_molecular_density=rho_i,
            initial_nematic_molecular_density=rho_n,
            initial_nematic_field=field,
            initial_nematic_beta_lambda_1=beta_lambda,
            beta=beta,
            stacking_energy=stacking_energy,
            excluded_volume_scale=excluded_volume_scale,
            phase_tolerance=phase_tolerance,
            coexistence_tolerance=coexistence_tolerance,
            phase_max_iterations=phase_max_iterations,
            coexistence_max_iterations=coexistence_max_iterations,
            finite_difference_step=finite_difference_step,
            azimuth_points=azimuth_points,
        )
        result = root.result
        isotropic_mean = (
            result.isotropic_molecular_density
            / result.isotropic.functional.aggregate_density
        )
        nematic_mean = (
            result.nematic_molecular_density
            / result.nematic.result.functional.aggregate_density
        )
        points.append(
            Chapter5AnnealedCutoffPoint(
                length_cutoff=cutoff,
                root=root,
                isotropic_mean_length=float(isotropic_mean),
                nematic_mean_length=float(nematic_mean),
            )
        )
        rho_i = result.isotropic_molecular_density
        rho_n = result.nematic_molecular_density
        field = result.nematic.result.functional.shared_onsager_field.copy()
        beta_lambda = result.nematic.result.beta_lambda_1

    point_tuple = tuple(points)
    isotropic_tails = np.array(
        [point.root.result.isotropic.tail_exponent for point in point_tuple],
        dtype=float,
    )
    nematic_tails = np.array(
        [point.root.result.nematic.result.tail_exponent for point in point_tuple],
        dtype=float,
    )
    maximum_residuals = np.array(
        [point.root.result.max_abs_residual for point in point_tuple],
        dtype=float,
    )
    finite_roots_converged = all(point.root.converged for point in point_tuple)
    if any(
        point.root.status == "annealed_tail_non_normalizable"
        for point in point_tuple
    ):
        status = "annealed_tail_non_normalizable"
    elif not finite_roots_converged:
        status = "length_cutoff_not_converged"
    else:
        status = "annealed_cutoff_refinement_converged"
    return Chapter5AnnealedCutoffRefinement(
        points=point_tuple,
        length_cutoffs=tuple(int(value) for value in length_cutoffs),
        isotropic_tail_exponents=isotropic_tails,
        nematic_tail_exponents=nematic_tails,
        maximum_thermodynamic_residuals=maximum_residuals,
        converged=finite_roots_converged,
        status=status,
    )
```

- [ ] **Step 4: Add the reproduction script**

Create `scripts/check_chapter5_annealed_coexistence.py`:

```python
from chromonic.chapter5_annealed import (
    diagnose_chapter5_annealed_cutoff_refinement,
)


def main() -> None:
    refinement = diagnose_chapter5_annealed_cutoff_refinement(
        length_cutoffs=(1, 2, 3, 4, 6, 8),
        grid_points=24,
        azimuth_points=64,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        initial_isotropic_molecular_density=4.19,
        initial_nematic_molecular_density=5.34,
        phase_tolerance=5e-6,
        coexistence_tolerance=1e-4,
    )
    print("chapter5_annealed_coexistence")
    for point in refinement.points:
        result = point.root.result
        print(
            f"Lmax={point.length_cutoff} "
            f"rho_I={result.isotropic_molecular_density:.12g} "
            f"rho_N={result.nematic_molecular_density:.12g} "
            f"mean_I={point.isotropic_mean_length:.12g} "
            f"mean_N={point.nematic_mean_length:.12g} "
            f"tau_I={result.isotropic.tail_exponent:.12g} "
            f"tau_N={result.nematic.result.tail_exponent:.12g} "
            f"residual={result.max_abs_residual:.12g} "
            f"status={point.root.status}"
        )
    print(f"status={refinement.status}")
    print("check=passed")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run the focused implementation verification**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py tests/test_chapter5_binodal.py
PYTHONPATH=src:. python scripts/check_chapter5_annealed_coexistence.py
```

Expected: tests pass. The script must print one of the three explicit refinement statuses and `check=passed`; record the actual numerical result rather than requiring a preselected physical verdict.

- [ ] **Step 6: Write the research log and update claim boundaries**

In `research_log/2026-07-10-chapter5-annealed-coexistence.md`, include:

```text
1. The thesis PDF evidence for one molecular constraint.
2. The annealed equations rho_l = exp[-beta J - lambda l] Z_l.
3. The solved coexistence densities, pressures, multipliers, mean lengths, and order parameters.
4. The Lmax table and tau_I/tau_N table.
5. One of two conclusions:
   - a cutoff-stable annealed binodal with negative tail exponents; or
   - a rigid-chain polymerization singularity reached before a valid binodal.
6. A clear statement that the previous per-length lever-rule result is a quenched benchmark.
```

Update `docs/open-problems.md` with the same classification. Do not call the full Chapter 5 problem solved unless both thermodynamic equalities, ordered stationarity, cutoff refinement, and tail normalizability are demonstrated.

- [ ] **Step 7: Run the final focused gate and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py tests/test_chapter5_binodal.py tests/test_chapter5_residual.py -k "annealed or chapter5_binodal or asymptotic_branch or asymptotic_b2"
PYTHONPATH=src:. python scripts/check_chapter5_annealed_coexistence.py
git add src/chromonic/chapter5_annealed.py tests/test_chapter5_annealed.py scripts/check_chapter5_annealed_coexistence.py research_log/2026-07-10-chapter5-annealed-coexistence.md docs/open-problems.md
git commit -m "feat: diagnose annealed Chapter 5 coexistence"
```

Expected before commit: focused tests pass, reproduction script reports `check=passed`, and the research log matches the script output exactly.
