# Chapter 5 Interior Binodal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Continue the derivative-consistent Chapter 5 cloud-shadow solution into a finite-phase-fraction binodal satisfying the full parent lever rule.

**Architecture:** Eliminate the isotropic density vector exactly with `rho_I = (rho_parent - v rho_N)/(1-v)`, where `v = sigmoid(eta)`. Solve only the shadow log-density vector and phase-fraction logit against length-resolved chemical-potential equality and pressure equality; minimize the nematic ODF internally at every residual evaluation.

**Tech Stack:** Python, NumPy, pytest, existing `chapter5_binodal.py` functional and ODF solver.

## Global Constraints

- Generate `mu_l`, pressure, and ODF stationarity from the same phase functional.
- Enforce the length-resolved lever rule algebraically, not as a low-order projection.
- Reject trial states with nonpositive inferred isotropic densities.
- Keep the nematic iterate on the ordered ODF branch.
- Do not call the cloud boundary or an identical-phase state an interior binodal.

---

### Task 1: Interior Residual

**Files:**
- Modify: `src/chromonic/chapter5_binodal.py`
- Modify: `tests/test_chapter5_binodal.py`

**Interfaces:**
- Consumes: `evaluate_chapter5_phase_functional(...)` and `solve_chapter5_phase_odf(...)`.
- Produces: `evaluate_chapter5_interior_binodal_residual(...) -> Chapter5InteriorBinodalResidual`.

- [ ] **Step 1: Write the failing balanced-residual test**

```python
def test_interior_residual_enforces_full_length_lever_rule():
    residual = evaluate_chapter5_interior_binodal_residual(
        grid=axisymmetric_grid(num_points=16),
        lengths=np.array([1.0, 2.0, 3.0]),
        parent_aggregate_densities=parent,
        log_nematic_aggregate_densities=np.log(nematic),
        nematic_fraction_logit=0.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.3,
        odf_tolerance=1e-6,
        odf_max_iterations=800,
        azimuth_points=32,
    )
    assert residual.residual_vector.shape == (parent.size + 1,)
    assert residual.lever_rule_residuals.shape == parent.shape
    assert np.max(np.abs(residual.lever_rule_residuals)) < 1e-14
```

- [ ] **Step 2: Run and verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k interior_residual`

Expected: FAIL because the interior residual API does not exist.

- [ ] **Step 3: Implement algebraic lever-rule elimination**

Map the phase-fraction logit to `v`, infer the isotropic vector, evaluate the isotropic uniform ODF and minimized nematic ODF, and return the `L` chemical-potential residuals plus one pressure residual.

- [ ] **Step 4: Run and verify GREEN**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k interior_residual`

Expected: PASS with lever-rule residual at machine precision.

### Task 2: Interior Root

**Files:**
- Modify: `src/chromonic/chapter5_binodal.py`
- Modify: `tests/test_chapter5_binodal.py`

**Interfaces:**
- Consumes: `evaluate_chapter5_interior_binodal_residual(...)`.
- Produces: `solve_chapter5_interior_binodal_root(...) -> Chapter5InteriorBinodalRoot`.

- [ ] **Step 1: Write the failing monodisperse midpoint test**

```python
def test_interior_root_recovers_monodisperse_tie_line_midpoint():
    root = solve_chapter5_interior_binodal_root(
        grid=axisymmetric_grid(num_points=24),
        lengths=np.array([1.0]),
        parent_aggregate_densities=np.array([(rho_I + rho_N) / 2]),
        initial_log_nematic_aggregate_densities=np.log([rho_N]),
        initial_nematic_fraction_logit=0.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        shadow_seed_strength=8.0,
        odf_damping=0.25,
        odf_tolerance=1e-8,
        odf_max_iterations=2000,
        root_tolerance=1e-5,
        max_iterations=12,
        finite_difference_step=5e-4,
        azimuth_points=64,
    )
    assert root.converged
    assert np.isclose(root.result.nematic_fraction, 0.5, atol=2e-3)
```

- [ ] **Step 2: Run and verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k interior_root_recovers`

Expected: FAIL because the root solver does not exist.

- [ ] **Step 3: Implement damped finite-difference Newton**

Use the `L+1` residual and unknown vectors, reject candidates with invalid lever-rule inference or loss of nematic order, and report separate thermodynamic, ODF, and nontriviality status.

- [ ] **Step 4: Run and verify GREEN**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k interior_root_recovers`

Expected: PASS with chemical-potential, pressure, and lever-rule residuals below tolerance.

### Task 3: Polydisperse Interior Continuation

**Files:**
- Modify: `src/chromonic/chapter5_binodal.py`
- Modify: `tests/test_chapter5_binodal.py`
- Create: `scripts/check_chapter5_interior_binodal.py`
- Create: `research_log/2026-07-10-chapter5-interior-binodal.md`
- Modify: `docs/open-problems.md`

**Interfaces:**
- Consumes: a converged `Chapter5CloudShadowRoot` and `solve_chapter5_interior_binodal_root(...)`.
- Produces: `continue_chapter5_interior_binodal(...) -> Chapter5InteriorBinodalContinuation`.

- [ ] **Step 1: Write the failing continuation test**

Continue a fixed parent shape from its cloud density through several increasing total parent densities. Require every point to have `0 < v < 1`, full lever-rule closure, a stationary nematic ODF, and a mean-length fractionation ratio above one.

- [ ] **Step 2: Run and verify RED**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py -k interior_continuation`

Expected: FAIL because the continuation API does not exist.

- [ ] **Step 3: Implement continuation and evidence output**

Use the previous interior root as the next initial state. Record parent density, phase fraction, both phase distributions, mean lengths, enrichment ratios, and all residual norms.

- [ ] **Step 4: Verify and document**

Run: `PYTHONPATH=src:. pytest -q tests/test_chapter5_binodal.py`

Expected: all Chapter 5 binodal tests PASS. Document any parent-density point at which the interior branch terminates rather than extrapolating beyond it.
