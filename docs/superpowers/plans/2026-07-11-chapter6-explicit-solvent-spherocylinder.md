# Chapter 6 Explicit-Solvent Spherocylinder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and solve a derivative-consistent, arbitrary-polar-orientation hard-spherocylinder/hard-sphere free energy with annealed stacking, Onsager exclusion, Maier-Saupe attraction, explicit solvent, and I-N coexistence.

**Architecture:** A new theory-only module uses the existing half-range even-Legendre basis but no Chapter 6 effective-cell or offset diagnostics.  One common orientation field generates every length-dependent rigid-rod ODF.  Orientation-independent hard-body terms are absorbed into an effective monomer chemical potential, leaving a finite phase root with modal field coefficients plus three scalars.

**Tech Stack:** Python 3.11, NumPy, pytest, existing `chromonic.odf` quadrature and `chromonic.chapter5_wlc` basis/Newton conventions.

## Global Constraints

- Do not modify or commit the existing untracked `src/chromonic/chapter6_entropy.py`, `src/chromonic/unified_free_energy.py`, or their tests.
- Do not add `k_N`, molecular excess coefficients, osmotic offsets, fitted pressure shifts, or target-matching parameters.
- Use the exact second-virial spherocylinder/hard-sphere geometry in the design specification.
- The orientation scope is homogeneous, apolar, and uniaxial with arbitrary polar ODFs, matching the thesis `f(theta)` notation.
- Use one Helmholtz ledger for free energy, ODF stationarity, chemical potentials, and pressure.
- Use `apply_patch` for manual edits and stage only the four owned artifacts named in the design.
- Run Python checks with `PYTHONPATH=src:.` and `-W error::RuntimeWarning`.
- A finite nonlinear root, a normalizable infinite-length tail, and cutoff refinement are separate claims.

---

### Task 1: Exact Hard-Body Geometry and Helmholtz Ledger

**Files:**
- Create: `src/chromonic/chapter6_spherocylinder.py`
- Create: `tests/test_chapter6_spherocylinder.py`

**Interfaces:**
- Produces `Chapter6SpherocylinderGeometry`, `Chapter6SpherocylinderFreeEnergyState`, `chapter6_spherocylinder_geometry`, and `evaluate_chapter6_spherocylinder_free_energy`.
- The free-energy evaluator consumes already normalized length ODFs and densities; Task 2 supplies self-consistent states.

- [ ] **Step 1: Write geometry limit tests**

```python
import numpy as np
import pytest

from chromonic.chapter6_spherocylinder import (
    chapter6_spherocylinder_geometry,
)


def test_spherocylinder_pair_geometry_recovers_sphere_and_point_limits():
    sphere = chapter6_spherocylinder_geometry(
        lengths=np.array([0.0]),
        rod_diameter=2.0,
        solvent_diameter=2.0,
    )
    expected_sphere_excluded = 4.0 * np.pi * 2.0**3 / 3.0
    assert sphere.rod_pair_orientation_independent[0, 0] == pytest.approx(
        expected_sphere_excluded
    )
    assert sphere.rod_solvent_excluded[0] == pytest.approx(
        expected_sphere_excluded
    )
    assert sphere.solvent_pair_excluded == pytest.approx(
        expected_sphere_excluded
    )

    point = chapter6_spherocylinder_geometry(
        lengths=np.array([3.0]),
        rod_diameter=1.2,
        solvent_diameter=0.0,
    )
    rod_volume = np.pi * 1.2**2 * 3.0 / 4.0 + np.pi * 1.2**3 / 6.0
    assert point.rod_solvent_excluded[0] == pytest.approx(rod_volume)


def test_spherocylinder_alignment_keeps_endcap_excluded_volume():
    geometry = chapter6_spherocylinder_geometry(
        lengths=np.array([2.0, 5.0]),
        rod_diameter=0.4,
        solvent_diameter=0.2,
    )
    assert np.all(geometry.rod_pair_orientation_independent > 0.0)
    assert geometry.angular_pair_prefactors[0, 1] == pytest.approx(
        2.0 * 0.4 * 2.0 * 5.0
    )
```

- [ ] **Step 2: Run the geometry tests and verify red**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_spherocylinder.py \
  -W error::RuntimeWarning
```

Expected: collection fails because `chapter6_spherocylinder` does not exist.

- [ ] **Step 3: Implement validated geometry dataclass and formulas**

```python
@dataclass(frozen=True)
class Chapter6SpherocylinderGeometry:
    lengths: np.ndarray
    rod_diameter: float
    solvent_diameter: float
    rod_pair_orientation_independent: np.ndarray
    angular_pair_prefactors: np.ndarray
    rod_solvent_excluded: np.ndarray
    rod_solvent_length_coefficient: float
    rod_solvent_constant: float
    solvent_pair_excluded: float


def chapter6_spherocylinder_geometry(
    lengths: np.ndarray,
    rod_diameter: float,
    solvent_diameter: float,
) -> Chapter6SpherocylinderGeometry:
    lengths = np.asarray(lengths, dtype=float)
    if lengths.ndim != 1 or len(lengths) == 0:
        raise ValueError("lengths must be a nonempty one-dimensional array")
    if np.any(~np.isfinite(lengths)) or np.any(lengths < 0.0):
        raise ValueError("lengths must be finite and nonnegative")
    d = _positive(rod_diameter, "rod_diameter")
    ds = _nonnegative(solvent_diameter, "solvent_diameter")
    constant = (
        np.pi * d**2 * (lengths[:, None] + lengths[None, :])
        + 4.0 * np.pi * d**3 / 3.0
    )
    angular = 2.0 * d * lengths[:, None] * lengths[None, :]
    cross_length = np.pi * (d + ds) ** 2 / 4.0
    cross_constant = np.pi * (d + ds) ** 3 / 6.0
    cross = cross_length * lengths + cross_constant
    solvent = 4.0 * np.pi * ds**3 / 3.0
    return Chapter6SpherocylinderGeometry(
        lengths=lengths.copy(),
        rod_diameter=d,
        solvent_diameter=ds,
        rod_pair_orientation_independent=constant,
        angular_pair_prefactors=angular,
        rod_solvent_excluded=cross,
        rod_solvent_length_coefficient=float(cross_length),
        rod_solvent_constant=float(cross_constant),
        solvent_pair_excluded=float(solvent),
    )
```

- [ ] **Step 4: Write the full-ledger identity test**

```python
from chromonic.chapter5_wlc import even_legendre_wlc_basis
from chromonic.chapter6_spherocylinder import (
    evaluate_chapter6_spherocylinder_free_energy,
)
from chromonic.odf import boltzmann_odf, legendre_p2, uniform_odf


def test_spherocylinder_free_energy_is_sum_of_one_ledger():
    basis = even_legendre_wlc_basis(8, 96)
    odfs = np.vstack(
        [
            uniform_odf(basis.grid),
            boltzmann_odf(basis.grid, -2.0 * legendre_p2(basis.grid.nodes)),
        ]
    )
    state = evaluate_chapter6_spherocylinder_free_energy(
        basis=basis,
        lengths=np.array([1.0, 3.0]),
        aggregate_densities=np.array([0.2, 0.05]),
        distributions=odfs,
        solvent_density=0.4,
        beta=1.0,
        stacking_energy=0.7,
        rod_diameter=0.2,
        solvent_diameter=0.1,
        maier_saupe_strength=0.3,
    )
    components = (
        state.stacking_free_energy_density
        + state.aggregate_mixing_free_energy_density
        + state.solvent_mixing_free_energy_density
        + state.orientational_free_energy_density
        + state.rod_rod_free_energy_density
        + state.rod_solvent_free_energy_density
        + state.solvent_solvent_free_energy_density
        + state.maier_saupe_free_energy_density
    )
    assert state.free_energy_density == pytest.approx(components)
    assert np.allclose(state.pair_angular_averages, state.pair_angular_averages.T)
```

- [ ] **Step 5: Implement the free-energy state from direct quadrature**

The dataclass stores geometry, normalized ODFs, order parameters, all eight
terms, total aggregate and molecular densities, and the Maier-Saupe order
density.  Compute pair angular averages with the analytic modal action:

```python
coefficients = distributions @ (
    basis.grid.weights[:, None] * basis.basis_values.T
)
pair_angular = (
    coefficients * basis.onsager_eigenvalues[None, :]
) @ coefficients.T
```

Use the exact expressions from the design, including the `1/2` over all
rod-rod pairs and `-0.5*U*M**2`.

- [ ] **Step 6: Run Task 1 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_spherocylinder.py \
  -W error::RuntimeWarning
git add src/chromonic/chapter6_spherocylinder.py \
  tests/test_chapter6_spherocylinder.py
git diff --cached --check
git commit -m "feat: add Chapter 6 spherocylinder ledger"
```

---

### Task 2: Common-Field ODF and Explicit-Solvent Phase Root

**Files:**
- Modify: `src/chromonic/chapter6_spherocylinder.py`
- Modify: `tests/test_chapter6_spherocylinder.py`

**Interfaces:**
- Produces `Chapter6SpherocylinderPhaseResidual`, `Chapter6SpherocylinderPhaseRoot`, `evaluate_chapter6_spherocylinder_phase_residual`, and `solve_chapter6_spherocylinder_phase`.
- Reuses `Chapter5WLCBasis` only as the generic even-Legendre basis container.

- [ ] **Step 1: Write the field-to-ODF and isotropic closure tests**

```python
from chromonic.chapter6_spherocylinder import (
    evaluate_chapter6_spherocylinder_phase_residual,
)


def test_common_field_generates_length_dependent_positive_odfs():
    basis = even_legendre_wlc_basis(8, 96)
    residual = evaluate_chapter6_spherocylinder_phase_residual(
        basis=basis,
        length_indices=np.arange(1, 5, dtype=float),
        molecular_density=0.8,
        field_coefficients=np.array([-0.3, 0.04, -0.006, 0.0]),
        monomer_chemical_potential_effective=-0.5,
        log_aggregate_density=-1.0,
        log_solvent_density=-0.7,
        solvent_reservoir_chemical_potential=-0.2,
        beta=1.0,
        stacking_energy=0.4,
        length_unit=1.0,
        rod_diameter=0.1,
        solvent_diameter=0.2,
        maier_saupe_strength=0.0,
    )
    state = residual.state
    assert np.all(state.distributions > 0.0)
    assert np.allclose(state.distributions @ basis.grid.weights, 1.0)
    assert state.order_parameters[-1] > state.order_parameters[0]


def test_zero_field_phase_residual_has_zero_modal_components():
    basis = even_legendre_wlc_basis(8, 96)
    # Obtain scalar seeds from the isotropic helper implemented with Task 2.
    root = solve_chapter6_spherocylinder_phase(
        basis=basis,
        length_indices=np.arange(1, 4, dtype=float),
        molecular_density=0.2,
        initial_field_coefficients=np.zeros(4),
        initial_monomer_chemical_potential_effective=-1.0,
        initial_log_aggregate_density=-2.0,
        initial_log_solvent_density=-1.0,
        solvent_reservoir_chemical_potential=-0.5,
        beta=1.0,
        stacking_energy=0.3,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.2,
        maier_saupe_strength=0.0,
        tolerance=1e-9,
        max_iterations=60,
    )
    assert root.converged
    assert np.max(np.abs(root.result.field_residuals)) < 1e-9
    assert abs(root.result.state.total_order_parameter) < 1e-10
```

- [ ] **Step 2: Run the new tests and verify red**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_spherocylinder.py \
  -k "common_field or zero_field" -W error::RuntimeWarning
```

Expected: import failures for the new phase interfaces.

- [ ] **Step 3: Implement stable common-field ODFs and mass action**

For physical lengths `L_l=L0*l`, field `Psi=sum_(k>=1) psi_k phi_k`, compute

```python
log_weight = -lengths[:, None] * field_values[None, :]
shift = np.max(log_weight, axis=1)
partition = np.sum(
    basis.grid.weights[None, :]
    * np.exp(log_weight-shift[:, None]),
    axis=1,
)
log_q = shift + np.log(partition)
distributions = np.exp(log_weight-log_q[:, None])
```

Define

```text
mu_eff = mu_monomer
         -2D kappa_0 L0^2 rho_mol
         -pi D^2 L0 rho_agg
         -rho_s pi(D+D_s)^2 L0/4,

A0 = beta J + pi D^2 L0 rho_mol
     +(4pi D^3/3)rho_agg
     +rho_s pi(D+D_s)^3/6,

log rho_l = l mu_eff + log Q_l - A0.
```

Return explicit residuals for field modes, molecular mass, aggregate count,
and solvent chemical potential.  Scale the two density residuals relatively;
leave the field and solvent-chemical-potential residuals unscaled.

- [ ] **Step 4: Implement the field residual and physical multiplier recovery**

```text
weighted_mode_k = sum_l rho_l L_l F_lk,
M = sum_l rho_l L_l S_l,
target_k = 2D kappa_(2k) weighted_mode_k
           -delta_(k1) U M/sqrt(5),
R_field,k = psi_k-target_k,

mu_monomer = mu_eff
              +2D kappa_0 L0^2 rho_mol
              +pi D^2 L0 rho_agg
              +rho_s pi(D+D_s)^2 L0/4.
```

- [ ] **Step 5: Implement damped Newton and root diagnostics**

Use variables

```text
[all retained nonconstant psi_k modes, mu_eff, log rho_agg, log rho_s].
```

Copy the finite-difference Jacobian and Armijo-like damping pattern from
`chapter5_wlc._solve_wlc_damped_newton`; do not import the private helper.
The root stores residual and step histories and distinguishes
`spherocylinder_phase_converged` from `spherocylinder_phase_not_converged`.

- [ ] **Step 6: Run Task 2 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_spherocylinder.py \
  -W error::RuntimeWarning
git add src/chromonic/chapter6_spherocylinder.py \
  tests/test_chapter6_spherocylinder.py
git diff --cached --check
git commit -m "feat: solve explicit-solvent spherocylinder phases"
```

---

### Task 3: Chemical Potentials, Pressure, and Infinite-Length Tail

**Files:**
- Modify: `src/chromonic/chapter6_spherocylinder.py`
- Modify: `tests/test_chapter6_spherocylinder.py`

**Interfaces:**
- Produces `Chapter6SpherocylinderThermodynamicState`, `Chapter6SpherocylinderTailDiagnostic`, `evaluate_chapter6_spherocylinder_thermodynamics`, and `diagnose_chapter6_spherocylinder_tail`.

- [ ] **Step 1: Write fixed-ODF density derivative tests**

```python
def test_spherocylinder_chemical_potentials_match_density_derivatives():
    basis = even_legendre_wlc_basis(8, 96)
    lengths = np.array([1.0, 2.0, 4.0])
    densities = np.array([0.15, 0.08, 0.03])
    odfs = np.vstack(
        [boltzmann_odf(basis.grid, -a * legendre_p2(basis.grid.nodes))
         for a in (0.2, 0.8, 2.0)]
    )
    common = dict(
        basis=basis,
        lengths=lengths,
        distributions=odfs,
        solvent_density=0.25,
        beta=1.0,
        stacking_energy=0.6,
        rod_diameter=0.15,
        solvent_diameter=0.1,
        maier_saupe_strength=0.2,
    )
    thermo = evaluate_chapter6_spherocylinder_thermodynamics(
        aggregate_densities=densities,
        **common,
    )
    h = 1e-6
    plus = densities.copy(); plus[1] += h
    minus = densities.copy(); minus[1] -= h
    f_plus = evaluate_chapter6_spherocylinder_free_energy(
        aggregate_densities=plus, **common
    ).free_energy_density
    f_minus = evaluate_chapter6_spherocylinder_free_energy(
        aggregate_densities=minus, **common
    ).free_energy_density
    assert thermo.aggregate_chemical_potentials[1] == pytest.approx(
        (f_plus-f_minus)/(2*h), rel=3e-5
    )

    solvent_plus = evaluate_chapter6_spherocylinder_free_energy(
        aggregate_densities=densities,
        **{**common, "solvent_density": 0.25+h},
    ).free_energy_density
    solvent_minus = evaluate_chapter6_spherocylinder_free_energy(
        aggregate_densities=densities,
        **{**common, "solvent_density": 0.25-h},
    ).free_energy_density
    assert thermo.solvent_chemical_potential == pytest.approx(
        (solvent_plus-solvent_minus)/(2*h), rel=3e-5
    )
```

- [ ] **Step 2: Write pressure and tail tests**

```python
def test_spherocylinder_pressure_matches_both_ledger_identities():
    basis = even_legendre_wlc_basis(8, 96)
    densities = np.array([0.15, 0.08, 0.03])
    thermo = evaluate_chapter6_spherocylinder_thermodynamics(
        basis=basis,
        lengths=np.array([1.0, 2.0, 4.0]),
        aggregate_densities=densities,
        distributions=np.vstack(
            [boltzmann_odf(basis.grid, -a*legendre_p2(basis.grid.nodes))
             for a in (0.2, 0.8, 2.0)]
        ),
        solvent_density=0.25,
        beta=1.0,
        stacking_energy=0.6,
        rod_diameter=0.15,
        solvent_diameter=0.1,
        maier_saupe_strength=0.2,
    )
    legendre = (
        np.dot(densities, thermo.aggregate_chemical_potentials)
        + thermo.free_energy.solvent_density * thermo.solvent_chemical_potential
        - thermo.free_energy.free_energy_density
    )
    virial = (
        thermo.free_energy.aggregate_density
        + thermo.free_energy.solvent_density
        + thermo.free_energy.rod_rod_free_energy_density
        + thermo.free_energy.rod_solvent_free_energy_density
        + thermo.free_energy.solvent_solvent_free_energy_density
        + thermo.free_energy.maier_saupe_free_energy_density
    )
    assert thermo.osmotic_pressure == pytest.approx(legendre)
    assert thermo.osmotic_pressure == pytest.approx(virial)


def test_spherocylinder_tail_is_effective_multiplier_minus_field_minimum():
    # Solve a finite phase with Lmax=8 and compare the exact diagnostic.
    tail = diagnose_chapter6_spherocylinder_tail(root)
    expected = (
        root.result.monomer_chemical_potential_effective
        - np.min(root.result.state.field_values)
    )
    assert tail.tail_exponent == pytest.approx(expected)
    assert tail.normalizable is (expected < 0.0)
```

- [ ] **Step 3: Implement derivative-consistent thermodynamics**

At fixed ODF, implement the direct derivatives of all terms.  Then compute
pressure from the Legendre transform and independently store the homogeneous
virial identity error.  Reject a state if either density is nonpositive.

- [ ] **Step 4: Implement the exact finite-modal tail diagnostic**

Store `minimum_field`, `monomer_chemical_potential_effective`, tail exponent,
terminal molecular weight, normalizability, and status.  Do not use the last
finite length to estimate the asymptotic exponent.

- [ ] **Step 5: Run Task 3 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_spherocylinder.py \
  -W error::RuntimeWarning
git add src/chromonic/chapter6_spherocylinder.py \
  tests/test_chapter6_spherocylinder.py
git diff --cached --check
git commit -m "feat: add spherocylinder thermodynamic ledger"
```

---

### Task 4: Branch-Preserving I-N Coexistence and Two-Component Lever Rule

**Files:**
- Modify: `src/chromonic/chapter6_spherocylinder.py`
- Modify: `tests/test_chapter6_spherocylinder.py`

**Interfaces:**
- Produces `Chapter6SpherocylinderCoexistenceResidual`, `Chapter6SpherocylinderCoexistenceRoot`, `evaluate_chapter6_spherocylinder_coexistence_point`, `solve_chapter6_spherocylinder_coexistence`, and `chapter6_spherocylinder_parent_composition`.

- [ ] **Step 1: Write the physical multiplier elimination test**

```python
def test_spherocylinder_coexistence_point_eliminates_monomer_chemical_potential():
    basis = even_legendre_wlc_basis(12, 96)
    point = evaluate_chapter6_spherocylinder_coexistence_point(
        basis=basis,
        length_indices=np.arange(1, 5, dtype=float),
        nematic_molecular_density=40.0,
        initial_isotropic_molecular_density=25.0,
        initial_nematic_field_coefficients=np.array(
            [-0.7, -0.05, -0.008, -0.001, 0.0, 0.0]
        ),
        initial_nematic_monomer_chemical_potential_effective=-0.7,
        initial_nematic_log_aggregate_density=np.log(40.0/3.5),
        initial_nematic_log_solvent_density=-2.0,
        solvent_reservoir_chemical_potential=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        maier_saupe_strength=0.0,
        phase_tolerance=1e-8,
        phase_max_iterations=60,
    )
    assert point.nematic.converged
    assert abs(point.monomer_chemical_potential_residual) < 1e-9
    assert np.isfinite(point.pressure_residual)
```

- [ ] **Step 2: Implement isotropic scalar elimination**

At fixed isotropic molecular density and solvent reservoir, field modes are
exactly zero.  Solve the three scalar residuals for `mu_eff`, `log rho_agg`,
and `log rho_s`, then bisect isotropic molecular density until its physical
monomer chemical potential equals the nematic value.  Use log-sum-exp for the
length sums and instantiate the full isotropic state at the final root.

- [ ] **Step 3: Write the slender monodisperse coexistence benchmark**

```python
def test_spherocylinder_slender_monodisperse_binodal_matches_onsager():
    basis = even_legendre_wlc_basis(20, 160)
    root = solve_chapter6_spherocylinder_coexistence(
        basis=basis,
        length_indices=np.array([1.0]),
        initial_isotropic_molecular_density=4190.0,
        initial_nematic_molecular_density=5340.0,
        initial_nematic_field_coefficients=np.array(
            [-1.8, 0.2, -0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ),
        initial_nematic_monomer_chemical_potential_effective=0.0,
        initial_nematic_log_aggregate_density=np.log(5340.0),
        initial_nematic_log_solvent_density=-100.0,
        solvent_reservoir_chemical_potential=-100.0,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.001,
        solvent_diameter=0.0,
        maier_saupe_strength=0.0,
        phase_tolerance=1e-8,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=50,
    )
    c_i = 0.001 * root.result.isotropic_molecular_density
    c_n = 0.001 * root.result.nematic_molecular_density
    assert c_i == pytest.approx(4.1884, rel=5e-3)
    assert c_n == pytest.approx(5.3361, rel=5e-3)
```

- [ ] **Step 4: Implement ordered-branch geometric scan and log bisection**

Follow `solve_chapter5_wlc_coexistence`: inherit the nearest ordered endpoint's
field and all scalar seeds, reject `|S|<=1e-4`, scan geometrically for a
pressure sign change, and bisect in log nematic density.  `converged` means
finite thermodynamic closure; status reports tail failure separately.

- [ ] **Step 5: Write and implement the two-component lever-rule test**

```python
def test_spherocylinder_parent_composition_obeys_both_lever_rules():
    parent = chapter6_spherocylinder_parent_composition(root, 0.35)
    r_i = root.result.isotropic.result.state
    r_n = root.result.nematic.result.state
    assert parent.molecular_density == pytest.approx(
        0.65*r_i.molecular_density + 0.35*r_n.molecular_density
    )
    assert parent.solvent_density == pytest.approx(
        0.65*r_i.solvent_density + 0.35*r_n.solvent_density
    )
```

- [ ] **Step 6: Run Task 4 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_spherocylinder.py \
  -W error::RuntimeWarning
git add src/chromonic/chapter6_spherocylinder.py \
  tests/test_chapter6_spherocylinder.py
git diff --cached --check
git commit -m "feat: solve explicit-solvent spherocylinder coexistence"
```

---

### Task 5: Solvent, Maier-Saupe, and Cutoff Refinement

**Files:**
- Modify: `src/chromonic/chapter6_spherocylinder.py`
- Modify: `tests/test_chapter6_spherocylinder.py`

**Interfaces:**
- Produces `Chapter6SpherocylinderRefinementPoint`, `Chapter6SpherocylinderRefinementScan`, and `scan_chapter6_spherocylinder_refinement`.
- Each point stores reservoir chemical potential, solvent partitioning, modal and length cutoffs, coexistence densities, mean lengths, order, tail, and all residuals.

- [ ] **Step 1: Write a reduced refinement test**

```python
def test_spherocylinder_refinement_preserves_solvent_mode_length_order():
    scan = scan_chapter6_spherocylinder_refinement(
        solvent_reservoir_chemical_potentials=(-4.0, -2.0),
        maximum_degrees=(4, 6),
        length_cutoffs=(2, 3),
        quadrature_points=64,
        beta=1.0,
        stacking_energy=0.0,
        length_unit=1.0,
        rod_diameter=0.05,
        solvent_diameter=0.1,
        maier_saupe_strength=0.0,
        initial_isotropic_molecular_density=40.0,
        initial_nematic_molecular_density=60.0,
        phase_tolerance=1e-7,
        coexistence_tolerance=2e-5,
        phase_max_iterations=60,
        coexistence_max_iterations=40,
    )
    assert len(scan.points) == 8
    assert [p.solvent_reservoir_chemical_potential for p in scan.points[:4]] == [
        -4.0, -4.0, -4.0, -4.0
    ]
    assert all(p.root.converged for p in scan.points)
```

- [ ] **Step 2: Implement three-axis continuation and verdicts**

Continuation order is solvent activity, modal cutoff, then length cutoff.
Inherit the same-mode/same-length previous solvent point first, then the
previous mode at the same length, then the previous length.  Zero-pad added
field modes.  When increasing `Lmax`, retain the field and density seeds but
replace a non-normalizable multiplier seed by
`min(mu_eff, min(Psi_bar)-0.05)` so the newly added tail starts inside the
normalizable basin instead of overwhelming the mass residual.

Classify in this order:

```text
spherocylinder_coexistence_not_converged
spherocylinder_tail_non_normalizable
spherocylinder_length_cutoff_not_converged
spherocylinder_modal_cutoff_not_converged
spherocylinder_binodal_converged
```

Use terminal molecular weight `<1e-4` and relative changes `<1e-3` in both
coexistence molecular densities, both mean lengths, and both solvent densities.

- [ ] **Step 3: Add a Maier-Saupe switch test**

```python
def test_maier_saupe_field_enters_only_p2_mode_and_is_derivative_consistent():
    # Evaluate the same state at U=0 and U>0.
    assert np.allclose(
        with_u.meanfield_target_coefficients[1:],
        0.0,
        atol=1e-14,
    )
    assert with_u.meanfield_target_coefficients[0] < 0.0
    # A finite difference in the P2 order density matches -U*M.
```

- [ ] **Step 4: Run Task 5 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_spherocylinder.py \
  -W error::RuntimeWarning
git add src/chromonic/chapter6_spherocylinder.py \
  tests/test_chapter6_spherocylinder.py
git diff --cached --check
git commit -m "feat: refine solvent-dependent spherocylinder binodal"
```

---

### Task 6: Reproduction Script, Research Verdict, and Regression Gates

**Files:**
- Create: `scripts/check_chapter6_spherocylinder_binodal.py`
- Create: `research_log/2026-07-11-chapter6-spherocylinder-binodal.md`

**Interfaces:**
- The script is the authoritative finite-grid reproduction path.
- The log records generated output and distinguishes exact second-virial closure from unimplemented SPT/FVT and electrostatics.

- [x] **Step 1: Create the full reproduction script**

Run this fixed reproduction grid:

```text
mu_s^R = -6,-4,-2,0
maximum degree = 12,16,20
Lmax = 20,40,80,160
U = 0,0.02
L0 = 1, D = 0.05, D_s = 0.1, beta J = 0
initial rho_I = 40.0, initial rho_N = 60.0
finite-difference Jacobian step = 1e-6 for the high-mode reproduction scan
```

The `U=0` grid is the finite-cutoff coexistence closure and every point must
close pressure as well as both chemical potentials.  The `U=0.02` grid is a
topology diagnostic: if the ordered branch terminates before pressure changes
sign, report that non-root explicitly rather than treating the converged
single-phase states as a binodal.  Such a branch-termination diagnosis is not
a numerical failure provided both phase equations and the imposed chemical
potentials remain closed.

Print one row per point:

```text
mu_s degree Lmax U rho_I rho_N rho_sI rho_sN
mean_I mean_N S_N tau terminal_weight
phase_residual mu_residual solvent_mu_residual pressure_residual root_status
```

Exit nonzero only for finite thermodynamic root failure.  Tail or refinement
failure remains a bounded physical verdict with `check=passed`.

- [x] **Step 2: Run focused and adjacent regression tests**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter6_spherocylinder.py \
  -W error::RuntimeWarning
PYTHONPATH=src:. pytest -q tests/test_chapter5_wlc.py \
  -W error::RuntimeWarning
PYTHONPATH=src:. pytest -q tests/test_chapter6_entropy.py \
  tests/test_unified_free_energy.py -W error::RuntimeWarning
```

- [x] **Step 3: Run the reproduction script**

```bash
PYTHONPATH=src:. python -W error \
  scripts/check_chapter6_spherocylinder_binodal.py
```

- [x] **Step 4: Write the generated research log**

Include exact geometry, Helmholtz terms, Euler equation, mass action, solvent
chemical potential, pressure identity, tail formula, full generated table,
residual maxima, solvent partitioning, length fractionation, Maier-Saupe
response, and requirement-by-requirement claim boundaries.  Explicitly compare
the result to the thesis aligned `g(L)` formula and explain why the second
virial functional is the controlled arbitrary-orientation answer.

- [x] **Step 5: Run the full suite and classify unrelated failures**

```bash
PYTHONPATH=src:. pytest -q -W error::RuntimeWarning
```

The currently known unrelated failure is
`tests/test_chapter5_residual.py:4989`, missing
`restart_adjacent_interval_parent_homotopy_constrained_predictor_history`.
Verify non-ownership with:

```bash
git diff main...HEAD -- \
  src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
```

- [x] **Step 6: Commit only owned artifacts**

```bash
git add \
  src/chromonic/chapter6_spherocylinder.py \
  tests/test_chapter6_spherocylinder.py \
  scripts/check_chapter6_spherocylinder_binodal.py \
  research_log/2026-07-11-chapter6-spherocylinder-binodal.md
git diff --cached --check
git commit -m "feat: close Chapter 6 explicit-solvent binodal"
```

## Final Claim Gate

Report only the strongest condition supported by generated evidence:

```text
Finite phase root:
    common-field, molecular-mass, aggregate-count, and solvent-mu residuals close.

Finite explicit-solvent binodal:
    both phase roots plus monomer-mu and pressure equality close.

Normalizable annealed binodal:
    finite binodal plus tau<0 in both phases.

Length/modal converged uniaxial solution:
    normalizable binodal plus terminal-weight, Lmax, and Legendre gates.
```

Even the final condition is a homogeneous uniaxial second-virial result.  It
does not claim finite-packing SPT/FVT accuracy, full biaxial `Y_lm`, spatial
order, or microscopic electrostatic parameter closure.
