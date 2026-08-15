# Chapter 5 Length-Orientation Binodal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a derivative-consistent Chapter 5 phase functional with length-dependent ODFs, then use it as the thermodynamic backend for a cloud-shadow root.

**Architecture:** Add a focused `chapter5_binodal.py` module rather than changing the historical fixed-ODF scaffold in `chapter5_residual.py`. The phase evaluator reuses the length-dependent Onsager field and natural iteration from `odf.py`; the cloud solver minimizes the nematic ODF internally for every trial shadow density vector.

**Tech Stack:** Python, NumPy, pytest, existing Gauss-Legendre angular grid and Onsager kernel utilities.

## Global Constraints

- Use one free-energy density to generate free energy, every `mu_l`, pressure, and ODF stationarity.
- Preserve the thesis factor `2 d rho_mol l H` in the length-dependent ODF equation.
- Keep the existing fixed-ODF parent-binodal code unchanged as a historical diagnostic.
- Add no dependency beyond NumPy.
- Do not call an identical-phase root a nontrivial cloud point.

---

### Task 1: Length-Orientation Phase Functional

**Files:**
- Create: `src/chromonic/chapter5_binodal.py`
- Create: `tests/test_chapter5_binodal.py`

**Interfaces:**
- Consumes: `AngularGrid`, `normalize_odf`, `orientational_entropy`, `length_dependent_onsager_field`, and `boltzmann_odf` from `chromonic.odf`.
- Produces: `evaluate_chapter5_phase_functional(...) -> Chapter5PhaseFunctionalState`.

- [ ] **Step 1: Write the failing isotropic-limit and derivative tests**

```python
def test_phase_functional_recovers_isotropic_onsager_limit():
    state = evaluate_chapter5_phase_functional(
        grid=axisymmetric_grid(48),
        lengths=np.array([1.0, 2.0, 3.0]),
        aggregate_densities=np.array([0.08, 0.03, 0.01]),
        distributions=np.ones((3, 48)),
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=0.2,
    )
    assert np.isclose(state.angular_pair_average, np.pi / 4, rtol=2e-4)
    assert np.isclose(
        state.osmotic_pressure,
        state.aggregate_density + state.excluded_volume_free_energy_density,
    )

def test_phase_functional_chemical_potentials_match_density_derivatives():
    grid = axisymmetric_grid(48)
    lengths = np.array([1.0, 2.0, 3.0])
    densities = np.array([0.08, 0.03, 0.01])
    distributions = np.vstack(
        [np.exp(0.2 * length * legendre_p2(grid.nodes)) for length in lengths]
    )

    def evaluate(density_vector):
        return evaluate_chapter5_phase_functional(
            grid=grid,
            lengths=lengths,
            aggregate_densities=density_vector,
            distributions=distributions,
            beta=1.0,
            stacking_energy=1.4,
            excluded_volume_scale=0.2,
        )

    state = evaluate(densities)
    for index in range(state.lengths.size):
        shifted = state.aggregate_densities.copy()
        shifted[index] += 1e-6
        derivative = (
            evaluate(shifted).free_energy_density
            - state.free_energy_density
        ) / 1e-6
        assert np.isclose(derivative, state.aggregate_chemical_potentials[index], rtol=2e-5)
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k phase_functional`

Expected: FAIL because `chromonic.chapter5_binodal` does not exist.

- [ ] **Step 3: Implement the phase state and evaluator**

The state must expose the validated lengths, densities, normalized ODFs,
aggregate and molecular densities, molecular weights, row orientational
entropies, shared Onsager field, row pair averages, total pair average,
free-energy components, chemical potentials, pressure, candidate stationary
ODFs, row residuals, maximum ODF residual, and order parameters.

- [ ] **Step 4: Run the Task 1 tests and verify GREEN**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k phase_functional`

Expected: PASS with density-derivative relative errors below `2e-5`.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/chromonic/chapter5_binodal.py tests/test_chapter5_binodal.py
git commit -m "feat: add chapter5 length orientation phase functional"
```

### Task 2: Stationary ODF Bridge

**Files:**
- Modify: `src/chromonic/chapter5_binodal.py`
- Modify: `tests/test_chapter5_binodal.py`

**Interfaces:**
- Consumes: `evaluate_chapter5_phase_functional(...)` and `solve_length_dependent_onsager_odf(...)`.
- Produces: `solve_chapter5_phase_odf(...) -> Chapter5PhaseODFResult`.

- [ ] **Step 1: Write the failing stationarity test**

```python
def test_phase_odf_solver_closes_variational_equation():
    result = solve_chapter5_phase_odf(
        grid=axisymmetric_grid(48),
        lengths=np.array([1.0, 2.0, 3.0]),
        aggregate_densities=np.array([0.25, 0.12, 0.05]),
        initial_distributions=nematic_seed,
        beta=1.0,
        stacking_energy=1.4,
        excluded_volume_scale=1.0,
        damping=0.2,
        tolerance=1e-9,
    )
    assert result.converged
    assert result.state.max_odf_residual < 1e-8
```

- [ ] **Step 2: Run the test and verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k phase_odf_solver`

Expected: FAIL because `solve_chapter5_phase_odf` does not exist.

- [ ] **Step 3: Implement the solver bridge**

Compute molecular weights from the trial density vector, call the existing
length-dependent natural iteration with concentration equal to the molecular
density, and evaluate the final ODFs with the phase functional.

- [ ] **Step 4: Run the Task 2 test and verify GREEN**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k phase_odf_solver`

Expected: PASS and report a nonzero nematic order parameter for the seeded
high-density state.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/chromonic/chapter5_binodal.py tests/test_chapter5_binodal.py
git commit -m "feat: bridge chapter5 phase functional to odf solver"
```

### Task 3: Cloud-Shadow Residual and Root

**Files:**
- Modify: `src/chromonic/chapter5_binodal.py`
- Modify: `tests/test_chapter5_binodal.py`
- Create: `scripts/check_chapter5_cloud_shadow_functional.py`
- Create: `research_log/2026-07-10-chapter5-cloud-shadow-functional.md`
- Modify: `docs/open-problems.md`

**Interfaces:**
- Consumes: `solve_chapter5_phase_odf(...)`.
- Produces: `evaluate_chapter5_cloud_shadow_residual(...)` and `solve_chapter5_cloud_shadow_root(...)`.

- [ ] **Step 1: Write a failing balanced-equation test**

```python
def test_cloud_shadow_residual_has_balanced_length_resolved_equations():
    residual = evaluate_chapter5_cloud_shadow_residual(
        parent_length_probabilities=parent,
        log_cloud_aggregate_density=np.log(0.1),
        log_shadow_aggregate_densities=np.log(shadow),
        **model,
    )
    assert residual.residual_vector.shape == (parent.size + 1,)
    assert residual.chemical_potential_residuals.shape == parent.shape
```

- [ ] **Step 2: Run the test and verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k cloud_shadow`

Expected: FAIL because the cloud-shadow API does not exist.

- [ ] **Step 3: Implement residual and damped finite-difference Newton root**

Use one log cloud-density scale and one log density per shadow length. Solve
the nematic ODF internally at each residual evaluation. Return separate
chemical-potential, pressure, and ODF convergence diagnostics, plus a
`nontrivial` flag based on density, composition, and order-parameter contrast.

- [ ] **Step 4: Verify root behavior and document the physical result**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py`

Expected: all tests PASS. If only the identical-phase root is found, document
that as a valid negative result and continue from a Landau-seeded nematic
shadow; do not label it a binodal.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/chromonic/chapter5_binodal.py tests/test_chapter5_binodal.py scripts/check_chapter5_cloud_shadow_functional.py research_log/2026-07-10-chapter5-cloud-shadow-functional.md docs/open-problems.md
git commit -m "feat: add chapter5 cloud shadow functional root"
```
