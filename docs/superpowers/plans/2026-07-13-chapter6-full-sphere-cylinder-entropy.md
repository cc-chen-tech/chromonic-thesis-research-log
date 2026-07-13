# Chapter 6 Full-Sphere Cylinder Entropy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and verify a full-`S^2`, apolar rigid-spherocylinder entropy functional that connects the thesis aligned-cell formula to Onsager theory and combines excluded volume with rotationally invariant Maier-Saupe attraction.

**Architecture:** Add one independent tracked module whose normalized full-sphere quadrature represents general ODFs directly. Build the thesis virial bridge first, then the full-sphere kernels and free-energy ledger, and finally the analytic Euler derivative and a backtracked fixed-point solver. Reuse only the validated finite-spherocylinder geometry from `chapter6_spherocylinder.py`; do not modify the large untracked axisymmetric Chapter 6 draft.

**Tech Stack:** Python 3.9+, NumPy, pytest, existing `chromonic.chapter6_spherocylinder` geometry.

## Global Constraints

- Use `dmu_0=dOmega/(4pi)` so the isotropic ODF is exactly one.
- Require even azimuth count and exact antipodal node pairing.
- Reject non-apolar ODFs; do not silently symmetrize them.
- Evaluate the Onsager kernel in target blocks rather than storing a persistent dense sphere kernel.
- Keep the implementation homogeneous and second-virial; do not add FMT, Parsons-Lee, salt, counterion, crowding, or fitted parameters.
- Do not edit or stage `src/chromonic/chapter6_entropy.py` or `tests/test_chapter6_entropy.py`, which are untracked pre-existing work.

---

### Task 1: Thesis Aligned-Cell Virial Bridge

**Files:**
- Create: `src/chromonic/chapter6_spherical_entropy.py`
- Create: `tests/test_chapter6_spherical_entropy.py`

**Interfaces:**
- Produces: `Chapter6AlignedCellVirialBridge`
- Produces: `chapter6_aligned_cell_virial_bridge(cylinder_count: float, placement_cells: float, excluded_cells: float) -> Chapter6AlignedCellVirialBridge`

- [ ] **Step 1: Write failing tests for the exact cell formula and cubic remainder**

```python
def test_aligned_cell_bridge_has_predicted_cubic_remainder():
    ratios = []
    for placement in (2e5, 4e5):
        bridge = chapter6_aligned_cell_virial_bridge(20.0, placement, 7.0)
        ratios.append(bridge.cubic_remainder_ratio)
    assert ratios[0] == pytest.approx(1.0, rel=5e-4)
    assert abs(ratios[1] - 1.0) < abs(ratios[0] - 1.0)


def test_aligned_cell_bridge_rejects_overlap_boundary():
    with pytest.raises(ValueError, match="remaining placement"):
        chapter6_aligned_cell_virial_bridge(10.0, 50.0, 5.0)
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py -k aligned_cell`

Expected: collection fails because `chromonic.chapter6_spherical_entropy` does not exist.

- [ ] **Step 3: Implement the exact and virial-expanded ledgers**

```python
@dataclass(frozen=True)
class Chapter6AlignedCellVirialBridge:
    cylinder_count: float
    placement_cells: float
    excluded_cells: float
    occupied_fraction: float
    exact_free_energy_over_kbt: float
    ideal_free_energy_over_kbt: float
    second_virial_free_energy_over_kbt: float
    cubic_remainder: float
    predicted_cubic_remainder: float
    cubic_remainder_ratio: float


def chapter6_aligned_cell_virial_bridge(
    cylinder_count: float,
    placement_cells: float,
    excluded_cells: float,
) -> Chapter6AlignedCellVirialBridge:
    n = _positive(cylinder_count, "cylinder_count")
    m = _positive(placement_cells, "placement_cells")
    g = _positive(excluded_cells, "excluded_cells")
    x = n * g / m
    if x >= 1.0:
        raise ValueError("remaining placement fraction must be positive")
    exact = n * np.log(n / m) + (m - n * g) * np.log1p(-x) / g
    ideal = n * (np.log(n / m) - 1.0)
    second = ideal + n * n * g / (2.0 * m)
    cubic = n**3 * g**2 / (6.0 * m**2)
    return Chapter6AlignedCellVirialBridge(
        cylinder_count=n,
        placement_cells=m,
        excluded_cells=g,
        occupied_fraction=x,
        exact_free_energy_over_kbt=float(exact),
        ideal_free_energy_over_kbt=float(ideal),
        second_virial_free_energy_over_kbt=float(second),
        cubic_remainder=float(exact - second),
        predicted_cubic_remainder=float(cubic),
        cubic_remainder_ratio=float((exact - second) / cubic),
    )
```

- [ ] **Step 4: Run tests and verify GREEN**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py -k aligned_cell`

Expected: both aligned-cell tests pass.

- [ ] **Step 5: Commit the virial bridge**

```bash
git add src/chromonic/chapter6_spherical_entropy.py tests/test_chapter6_spherical_entropy.py
git commit -m "feat: derive Chapter 6 cell virial bridge"
```

### Task 2: Full-Sphere Quadrature and Rotational Kernels

**Files:**
- Modify: `src/chromonic/chapter6_spherical_entropy.py`
- Modify: `tests/test_chapter6_spherical_entropy.py`

**Interfaces:**
- Consumes: validation helpers from Task 1.
- Produces: `Chapter6SphereQuadrature`
- Produces: `chapter6_full_sphere_quadrature(polar_points: int, azimuth_points: int) -> Chapter6SphereQuadrature`
- Produces: `chapter6_spherical_onsager_actions(quadrature, distributions, block_size=128) -> np.ndarray`
- Produces: `chapter6_spherical_orientation_tensors(quadrature, distributions) -> np.ndarray`
- Produces: `chapter6_spherical_p2_pair_averages(orientation_tensors) -> np.ndarray`

- [ ] **Step 1: Write failing quadrature, isotropic-kernel, and `Y_22` tests**

```python
def test_full_sphere_quadrature_has_exact_antipodal_map():
    sphere = chapter6_full_sphere_quadrature(18, 36)
    assert np.sum(sphere.weights) == pytest.approx(1.0, abs=2e-15)
    assert np.max(np.abs(np.linalg.norm(sphere.directions, axis=1) - 1.0)) < 2e-15
    assert np.array_equal(
        sphere.antipodal_indices[sphere.antipodal_indices],
        np.arange(len(sphere.weights)),
    )
    assert np.max(
        np.abs(sphere.directions[sphere.antipodal_indices] + sphere.directions)
    ) < 2e-15


def test_nonaxisymmetric_y22_has_exact_kernel_eigenvalues():
    sphere = chapter6_full_sphere_quadrature(28, 72)
    x, y, _ = sphere.directions.T
    y22 = 0.5 * np.sqrt(15.0) * (x * x - y * y)
    action = chapter6_spherical_onsager_actions(sphere, y22[None, :])[0]
    projection = np.dot(sphere.weights, y22 * action)
    tensors = chapter6_spherical_orientation_tensors(sphere, y22[None, :])
    assert np.dot(sphere.weights, y22 * y22) == pytest.approx(1.0, abs=2e-13)
    assert projection == pytest.approx(-np.pi / 32.0, abs=2e-5)
    assert chapter6_spherical_p2_pair_averages(tensors)[0, 0] == pytest.approx(
        1.0 / 5.0, abs=2e-13
    )
```

- [ ] **Step 2: Run the kernel tests and verify RED**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py -k 'quadrature or y22'`

Expected: failures for missing full-sphere interfaces.

- [ ] **Step 3: Implement the tensor-product sphere and blocked kernel action**

```python
@dataclass(frozen=True)
class Chapter6SphereQuadrature:
    polar_nodes: np.ndarray
    azimuths: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    antipodal_indices: np.ndarray


def chapter6_spherical_onsager_actions(sphere, distributions, block_size=128):
    source = np.asarray(distributions, dtype=float)
    weighted = source * sphere.weights[None, :]
    result = np.empty_like(source)
    for start in range(0, len(sphere.weights), block_size):
        stop = min(start + block_size, len(sphere.weights))
        cosine = sphere.directions[start:stop] @ sphere.directions.T
        kernel = np.sqrt(np.maximum(0.0, 1.0 - cosine * cosine))
        result[:, start:stop] = weighted @ kernel.T
    return result
```

Use `Q=<f(3uu-I)/2>` and `<P2>_ab=(2/3)Q_a:Q_b` for the mean-field kernel.

- [ ] **Step 4: Run the quadrature and kernel tests**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py -k 'quadrature or isotropic or y22'`

Expected: all selected tests pass; the isotropic `|sin gamma|` average agrees with `pi/4` within the stated quadrature tolerance.

- [ ] **Step 5: Commit the full-sphere operators**

```bash
git add src/chromonic/chapter6_spherical_entropy.py tests/test_chapter6_spherical_entropy.py
git commit -m "feat: add full-sphere cylinder operators"
```

### Task 3: Unified Full-Sphere Helmholtz Ledger

**Files:**
- Modify: `src/chromonic/chapter6_spherical_entropy.py`
- Modify: `tests/test_chapter6_spherical_entropy.py`

**Interfaces:**
- Consumes: Task 2 sphere and kernel functions; `chapter6_spherocylinder_geometry`.
- Produces: `Chapter6SphericalFreeEnergyState`
- Produces: `evaluate_chapter6_spherical_free_energy(quadrature, lengths, aggregate_densities, distributions, beta, stacking_energy, rod_diameter, maier_saupe_strength=0.0, require_apolar=True, apolar_tolerance=1e-12, kernel_block_size=128) -> Chapter6SphericalFreeEnergyState`
- Produces: `chapter6_watson_odfs(quadrature, concentrations, directors) -> np.ndarray`

- [ ] **Step 1: Write failing tests for decomposition, rotations, and axisymmetric reduction**

```python
def test_generic_biaxial_free_energy_is_rotation_invariant():
    sphere = chapter6_full_sphere_quadrature(24, 72)
    tensor = np.array([[0.8, -0.3, 0.2], [-0.3, -0.1, 0.4], [0.2, 0.4, -0.7]])
    rotation = _axis_angle_rotation(np.array([1.0, 2.0, -1.0]), 0.73)
    first = _tensor_odf(sphere, tensor)
    second = _tensor_odf(sphere, rotation @ tensor @ rotation.T)
    state_a = _free_state(sphere, first)
    state_b = _free_state(sphere, second)
    assert state_a.free_energy_density == pytest.approx(
        state_b.free_energy_density, abs=3e-5
    )


def test_axisymmetric_state_matches_tracked_legendre_ledger():
    sphere = chapter6_full_sphere_quadrature(24, 48)
    basis = even_legendre_wlc_basis(8, 24)
    mu = sphere.polar_nodes
    p2 = 0.5 * (3.0 * mu**2 - 1.0)
    p4 = (35.0 * mu**4 - 30.0 * mu**2 + 3.0) / 8.0
    polar = np.vstack([1.0 + 0.25 * p2, 1.0 + 0.35 * p2 + 0.08 * p4])
    full = np.repeat(polar, 48, axis=1)
    spherical = evaluate_chapter6_spherical_free_energy(
        sphere, np.array([1.0, 2.0]), np.array([0.08, 0.03]), full,
        beta=1.0, stacking_energy=0.3, rod_diameter=0.05,
        maier_saupe_strength=0.2,
    )
    axisymmetric = evaluate_chapter6_spherocylinder_free_energy(
        basis, np.array([1.0, 2.0]), np.array([0.08, 0.03]), polar,
        solvent_density=0.7, beta=1.0, stacking_energy=0.3,
        rod_diameter=0.05, solvent_diameter=0.2,
        maier_saupe_strength=0.2,
    )
    assert spherical.orientational_free_energy_density == pytest.approx(
        axisymmetric.orientational_free_energy_density, abs=2e-13
    )
    assert spherical.rod_rod_free_energy_density == pytest.approx(
        axisymmetric.rod_rod_free_energy_density, abs=5e-5
    )
    assert spherical.maier_saupe_free_energy_density == pytest.approx(
        axisymmetric.maier_saupe_free_energy_density, abs=2e-13
    )
```

- [ ] **Step 2: Run the free-energy tests and verify RED**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py -k 'free_energy or rotation or axisymmetric'`

Expected: failures for the missing free-energy state/evaluator.

- [ ] **Step 3: Implement normalization, apolar validation, and all free-energy terms**

```python
@dataclass(frozen=True)
class Chapter6SphericalFreeEnergyState:
    quadrature: Chapter6SphereQuadrature
    lengths: np.ndarray
    aggregate_densities: np.ndarray
    distributions: np.ndarray
    beta: float
    stacking_energy: float
    rod_diameter: float
    maier_saupe_strength: float
    orientation_tensors: np.ndarray
    total_segment_orientation_tensor: np.ndarray
    onsager_actions: np.ndarray
    p2_actions: np.ndarray
    pair_angular_averages: np.ndarray
    pair_p2_averages: np.ndarray
    stacking_free_energy_density: float
    aggregate_mixing_free_energy_density: float
    orientational_free_energy_density: float
    rod_rod_free_energy_density: float
    maier_saupe_free_energy_density: float
    free_energy_density: float
```

Normalize each ODF under sphere weights, check the antipodal error, import the
finite-cylinder pair constants/prefactors from the tracked geometry function,
and evaluate equations (5)-(12) of the design.

- [ ] **Step 4: Run the complete Task 3 tests**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py -k 'free_energy or rotation or axisymmetric or aligned'`

Expected: term-by-term axisymmetric agreement and rotational covariance pass.

- [ ] **Step 5: Commit the unified free-energy ledger**

```bash
git add src/chromonic/chapter6_spherical_entropy.py tests/test_chapter6_spherical_entropy.py
git commit -m "feat: unify full-sphere cylinder free energy"
```

### Task 4: Analytic ODF Derivative and Backtracked Solver

**Files:**
- Modify: `src/chromonic/chapter6_spherical_entropy.py`
- Modify: `tests/test_chapter6_spherical_entropy.py`

**Interfaces:**
- Consumes: `Chapter6SphericalFreeEnergyState`.
- Produces: `Chapter6SphericalODFDerivative`
- Produces: `evaluate_chapter6_spherical_odf_derivative(state) -> Chapter6SphericalODFDerivative`
- Produces: `Chapter6SphericalODFRoot`
- Produces: `solve_chapter6_spherical_odfs(quadrature, lengths, aggregate_densities, initial_distributions, beta, stacking_energy, rod_diameter, maier_saupe_strength=0.0, tolerance=1e-9, max_iterations=200, initial_mix=0.2, minimum_mix=1e-7, kernel_block_size=128) -> Chapter6SphericalODFRoot`

- [ ] **Step 1: Write failing directional-derivative and solver tests**

```python
def test_analytic_euler_fields_match_directional_finite_differences():
    state = _generic_two_species_state()
    derivative = evaluate_chapter6_spherical_odf_derivative(state)
    for species in range(2):
        direction = _normalized_apolar_zero_mass_direction(state, species)
        numerical = _central_free_energy_difference(state, species, direction, 1e-6)
        analytic = state.aggregate_densities[species] * np.dot(
            state.quadrature.weights,
            direction * derivative.euler_fields[species],
        )
        assert numerical == pytest.approx(analytic, rel=2e-6, abs=2e-8)


def test_backtracked_full_sphere_iteration_reduces_stationarity_residual():
    root = _solve_low_density_biaxial_seed()
    assert root.stationary
    assert np.all(np.diff(root.free_energy_history) <= 1e-12)
    assert root.stationarity_history[-1] < 1e-8
    assert root.stationarity_history[-1] < root.stationarity_history[0]
```

- [ ] **Step 2: Run derivative/solver tests and verify RED**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py -k 'derivative or stationarity or solver'`

Expected: failures for missing derivative/root interfaces.

- [ ] **Step 3: Implement the Euler ledger**

```python
@dataclass(frozen=True)
class Chapter6SphericalODFDerivative:
    state: Chapter6SphericalFreeEnergyState
    ideal_fields: np.ndarray
    excluded_fields: np.ndarray
    meanfield_fields: np.ndarray
    interaction_fields: np.ndarray
    euler_fields: np.ndarray
    gauge_constants: np.ndarray
    stationarity_residuals: np.ndarray
    max_stationarity_residual: float
```

Use equation (13), with the gauge for species `a` equal to
`integral f_a euler_a dmu_0`.

- [ ] **Step 4: Implement the damped log-ODF fixed-point solver**

```python
@dataclass(frozen=True)
class Chapter6SphericalODFRoot:
    state: Chapter6SphericalFreeEnergyState
    derivative: Chapter6SphericalODFDerivative
    free_energy_history: tuple[float, ...]
    stationarity_history: tuple[float, ...]
    accepted_mix_history: tuple[float, ...]
    iterations: int
    stationary: bool
    status: str
```

At each step, compute `target_a=exp(-V_a)/Z_a`, mix old and target log ODFs,
renormalize, and halve the mixing parameter until the free energy does not
increase. Stop only when the gauge-fixed Euler residual is below tolerance.

- [ ] **Step 5: Run all focused tests**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py`

Expected: every full-sphere entropy test passes.

- [ ] **Step 6: Commit the variational closure**

```bash
git add src/chromonic/chapter6_spherical_entropy.py tests/test_chapter6_spherical_entropy.py
git commit -m "feat: solve full-sphere cylinder ODFs"
```

### Task 5: Reproduction, Research Ledger, and Final Verification

**Files:**
- Create: `scripts/check_chapter6_spherical_entropy.py`
- Create: `research_log/2026-07-13-chapter6-spherical-entropy.md`
- Modify: `tests/test_chapter6_spherical_entropy.py`

**Interfaces:**
- Consumes: all Task 1-4 public interfaces.
- Produces: a deterministic diagnostic for thesis bridge, `Y_22` spectrum,
  rotation covariance, axisymmetric reduction, strong-alignment trend,
  derivative closure, and stationary-root convergence.

- [ ] **Step 1: Write the reproduction script with explicit gates**

```python
checks = {
    "cell_virial_bridge": abs(bridge.cubic_remainder_ratio - 1.0) < 5e-4,
    "isotropic_kernel": isotropic_error < 2e-5,
    "nonaxisymmetric_y22": y22_error < 2e-5,
    "rotation_covariance": rotation_error < 5e-5,
    "axisymmetric_reduction": axisymmetric_error < 5e-5,
    "variational_derivative": derivative_error < 3e-6,
    "odf_stationarity": root.stationary and root.derivative.max_stationarity_residual < 1e-8,
    "angular_cutoff_convergence": last_difference < previous_difference and last_difference < 2e-5,
    "finite_density_apolar_solver": finite_root.stationary and apolar_error < 2e-14,
    "strong_meanfield_log_solver": strong_root.stationary and min_log_odf < -745,
    "alignment_limit": aligned_angular_average < nematic_angular_average < np.pi / 4,
}
if not all(checks.values()):
    raise SystemExit("chapter6_full_sphere_entropy_check_failed")
```

- [ ] **Step 2: Add a test that imports and runs the checker entry point**

Run: `pytest -q tests/test_chapter6_spherical_entropy.py`

Expected: checker smoke test passes without relying on external files.

- [ ] **Step 3: Run the standalone reproduction**

Run: `PYTHONPATH=src:. python scripts/check_chapter6_spherical_entropy.py`

Expected final line: `check=passed: Chapter 6 full-sphere hard-particle entropy closed through second virial order`.

- [ ] **Step 4: Write the research log**

Record the exact equations, numerical errors, convergence histories, the
distinction between full-`S^2` and axisymmetric ODFs, the thesis low-density
bridge, and the claim boundary. Cite the 2024 FMT result only as the next
finite-density layer, not as evidence that this implementation contains FMT.

- [ ] **Step 5: Request an independent review and address concrete findings**

Review scope: normalization, factor-of-two/factor-of-`4pi` errors, apolarity,
finite-spherocylinder geometry, derivative consistency, solver acceptance,
axisymmetric reduction, and overclaiming of finite-density closure.

- [ ] **Step 6: Run verification before completion**

```bash
python -m py_compile src/chromonic/chapter6_spherical_entropy.py scripts/check_chapter6_spherical_entropy.py
pytest -q tests/test_chapter6_spherical_entropy.py
PYTHONPATH=src:. python scripts/check_chapter6_spherical_entropy.py
pytest -q
git diff --check
```

The known unrelated `tests/test_chapter5_residual.py` missing-attribute failure
must be reported separately if it persists; do not edit those dirty files.

- [ ] **Step 7: Commit only owned files**

```bash
git add scripts/check_chapter6_spherical_entropy.py \
  research_log/2026-07-13-chapter6-spherical-entropy.md \
  tests/test_chapter6_spherical_entropy.py
git commit -m "research: close full-sphere cylinder entropy"
```
