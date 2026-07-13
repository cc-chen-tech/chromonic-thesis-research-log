# Chapter 6 Full-Sphere Annealed WLC Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Close the homogeneous full-`S^2` annealed wormlike-chain equations with exact infinite aggregate-length summation and a unified spherocylinder/Onsager/Maier-Saupe free-energy ledger.

**Architecture:** Add one real-spherical-harmonic module. It builds the complete even-`l`, all-`m` Galerkin basis, evaluates the WLC transfer matrix, sums the annealed spectrum analytically, and solves the fixed-density field/activity equations. Existing Chapter 5 axisymmetric WLC and Chapter 6 rigid full-sphere implementations remain independent limit references.

**Tech Stack:** Python 3.9+, NumPy, pytest; no SciPy or new runtime dependency.

## Global Constraints

- Use normalized measure `dOmega/(4 pi)` and `Y_00=1`.
- Retain every real order `m=-l,...,l` for even `l<=maximum_degree`.
- Never enumerate lengths in production thermodynamic code.
- Require the dominant transfer exponent to be strictly negative.
- Distinguish finite-modal and finite-quadrature results from continuous-`S^2` claims.
- Call solved states stationary roots, not global minima or equilibrium phases.
- Do not modify dirty Chapter 5 residual, ODF, or open-problem files.
- Use TDD and commit only files owned by each task.

---

### Task 1: Real Apolar Spherical-Harmonic Basis

**Files:**
- Create: `src/chromonic/chapter6_spherical_wlc.py`
- Create: `tests/test_chapter6_spherical_wlc.py`

**Interfaces:**
- Consumes: `Chapter6SphereQuadrature`, `validate_chapter6_sphere_quadrature`, and `onsager_legendre_eigenvalue`.
- Produces: `Chapter6SphericalWLCBasis` and `chapter6_real_apolar_wlc_basis(maximum_degree, quadrature)`.

- [x] **Step 1: Write failing basis tests**

Test degrees/orders, `Y_00=1`, Gram closure, apolarity, real `Y_22`,
`G_0=I`, and the Onsager eigenvalue repeated across every `m`.

```python
sphere = chapter6_full_sphere_quadrature(20, 48)
basis = chapter6_real_apolar_wlc_basis(4, sphere)
assert basis.mode_degrees.tolist() == [0] + [2] * 5 + [4] * 9
assert np.max(abs(basis.gram_matrix-np.eye(15))) < 2e-12
assert np.max(abs(basis.basis_values[:, sphere.antipodal_indices]
                  -basis.basis_values)) < 2e-12
```

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k basis`

Expected: import failure for `chromonic.chapter6_spherical_wlc`.

- [x] **Step 3: Implement normalized real harmonics and Gaunt matrices**

Use `numpy.polynomial.legendre.legder` for associated Legendre functions and
`math.lgamma` for factorial ratios. Compute

```python
gram = np.einsum("ax,bx,x->ab", values, values, weights)
gaunt = np.einsum("cx,ax,bx,x->cab", values, values, values, weights)
```

Reject odd/negative cutoffs, underresolved quadratures, and Gram errors above
`2e-10`.

- [x] **Step 4: Verify GREEN and commit**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k basis`

Commit: `git commit -m "feat: build full-sphere apolar WLC basis"`

---

### Task 2: Full-Sphere WLC Transfer Operator

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc.py`

**Interfaces:**
- Consumes: Task 1 basis.
- Produces: `Chapter6SphericalWLCPropagator` and `evaluate_chapter6_spherical_wlc_propagator(basis, lengths, field_coefficients, persistence_length)`.

- [x] **Step 1: Write failing propagator tests**

With only `m=0` field coefficients nonzero, compare the full generator `m=0`
block, every `log Q_n`, and every `m=0` segment coefficient to
`evaluate_chapter5_wlc_propagator`. Require all `m!=0` segment coefficients to
vanish.

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k propagator`

Expected: missing propagator interface.

- [x] **Step 3: Implement equations (2)-(4)**

Build

```python
generator = diag(-l*(l+1)/(2*lp)) - einsum("c,cab->ab", h, G[1:])
```

Diagonalize with `numpy.linalg.eigh`; evaluate stable shifted exponentials and
divided differences exactly as in the Chapter 5 reference, without importing
its private helpers.

- [x] **Step 4: Add rotation-degeneracy and invalid-control tests**

At zero field, verify eigenvalues `-l(l+1)/(2l_p)` have degeneracy `2l+1`.
Reject malformed fields, nonpositive persistence, and nonincreasing lengths.

- [x] **Step 5: Verify GREEN and commit**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k propagator`

Commit: `git commit -m "feat: evaluate full-sphere WLC propagator"`

---

### Task 3: Exact Infinite Annealed Spectral Population

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc.py`

**Interfaces:**
- Consumes: Task 2 propagator.
- Produces: `Chapter6SphericalWLCPopulation` and `evaluate_chapter6_spherical_wlc_population(propagator, molecular_density, lambda_effective)`.

- [x] **Step 1: Write failing explicit-length reconstruction test**

Evaluate one nonaxisymmetric field for lengths `1..500`. Compare aggregate,
molecular, second-length, and every molecular harmonic moment against the
explicit sum formed from Task 2 partition factors and segment coefficients.

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k population`

Expected: missing population interface.

- [x] **Step 3: Implement equations (5)-(7)**

Use stable `-expm1(x)` denominators. Compute the geometric moments and divided
difference of `C(x)`, choose `amplitude=molecular_density/raw_mass`, and return
normalized harmonic coefficients.

- [x] **Step 4: Add tail and representability tests**

Reject `max(epsilon-lambda)>=0`; distinguish mathematically negative tails
whose first three moments overflow the selected floating type.

- [x] **Step 5: Verify GREEN and commit**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k population`

Commit: `git commit -m "feat: sum full-sphere annealed WLC spectrum"`

---

### Task 4: Unified Phase Ledger And Isotropic Limit

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc.py`

**Interfaces:**
- Consumes: Task 3 population.
- Produces: `Chapter6SphericalWLCGeometry`, `chapter6_spherical_wlc_geometry(rod_diameter)`, `Chapter6SphericalWLCPhaseResidual`, `evaluate_chapter6_spherical_wlc_phase_residual(...)`, and `evaluate_chapter6_spherical_wlc_isotropic_state(...)`.

- [x] **Step 1: Write failing spherocylinder isotropic-limit test**

For several persistence lengths, compare aggregate density, mean length,
physical monomer multiplier, every free-energy term, and pressure to
`evaluate_chapter6_spherical_annealed_isotropic_state`.

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k isotropic`

Expected: missing geometry and phase-ledger interfaces.

- [x] **Step 3: Implement equations (8)-(12)**

Store activity/field residuals, physical multiplier, explicit ideal-stacking,
hard, Maier-Saupe, total free energy, virial pressure, Legendre pressure, tail,
and rotationally invariant `S_2`.

- [x] **Step 4: Verify the Chapter 5 zero-end-cap projection**

Set `b=c=0`, `g=excluded_volume_scale`; compare one axisymmetric phase residual
to `evaluate_chapter5_wlc_infinite_phase_residual` after mapping `m=0` modes.

- [x] **Step 5: Verify GREEN and commit**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k 'isotropic or ledger'`

Commit: `git commit -m "feat: unify full-sphere WLC thermodynamics"`

---

### Task 5: Stationary Solver, Limits, And Reproduction

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc.py`
- Create: `scripts/check_chapter6_spherical_wlc.py`
- Create: `research_log/2026-07-13-chapter6-spherical-wlc.md`

**Interfaces:**
- Consumes: Task 4 residual.
- Produces: `Chapter6SphericalWLCPhaseRoot` and `solve_chapter6_spherical_wlc_phase(...)`.

- [x] **Step 1: Write failing isotropic and ordered solver tests**

Require an isotropic seed to close all residuals. Use a rotated real-`l=2`
field seed in a strong-order regime; require residual `<1e-8`, negative spectral
tail, positive `S_2`, and pressure-identity error `<1e-8`.

- [x] **Step 2: Verify RED**

Run: `pytest -q tests/test_chapter6_spherical_wlc.py -k solver`

Expected: missing solver interface.

- [x] **Step 3: Implement damped Newton solve**

Finite-difference every field coefficient and `lambda_effective`; solve the
least-squares Newton step and backtrack until the maximum residual decreases.
Return `stationary=True` only when all gates close.

- [x] **Step 4: Add controlled rigid-limit test**

For one smooth nonaxisymmetric field, evaluate increasing `(l_p,L)` pairs and
compare aggregate density plus low-order molecular harmonics to the pointwise
rigid geometric population. Require a decreasing error sequence; report rather
than hide any unresolved modal plateau.

- [x] **Step 5: Build deterministic checker and research log**

The checker prints separate gates for basis, axisymmetric projection, exact
length sum, isotropic spherocylinder limit, ordered stationarity, rigid-limit
trend, angular cutoff, and pressure identity. The log states every finite-modal
and finite-quadrature limitation.

- [x] **Step 6: Run final verification**

```bash
python -m py_compile src/chromonic/chapter6_spherical_wlc.py scripts/check_chapter6_spherical_wlc.py
pytest -q tests/test_chapter6_spherical_wlc.py
pytest -q tests/test_chapter5_wlc.py tests/test_chapter5_wlc_infinite.py \
  tests/test_chapter6_spherical_annealed.py tests/test_chapter6_spherical_entropy.py
PYTHONPATH=src:. python scripts/check_chapter6_spherical_wlc.py
git diff --check
```

- [x] **Step 7: Independent review and commit**

Review harmonic normalization, Gaunt signs, transfer-field sign, divided
difference, activity/end-cap factors, physical/effective multiplier relation,
pressure identity, axisymmetric projection, rigid-limit wording, and all modal
claim boundaries.

Commit: `git commit -m "research: close homogeneous full-sphere annealed WLC"`

## Execution Outcome

All tasks and independent-review gates passed. The delivered closure contains
every real apolar harmonic through a chosen even cutoff, exact all-integer
aggregate-length resolvents, the unified finite-spherocylinder/Onsager/
Maier-Saupe ledger, and a full-mode stationary solver. The axisymmetric limit,
rotation covariance, isotropic rigid ledger, pressure identity, and one joint
high-persistence/modal rigid-limit trend are reproducible.

The result remains finite-modal and finite-quadrature. The joint rigid-limit
sequence does not replace separate persistence, harmonic, and sphere-cutoff
limits, and no full-sphere WLC coexistence root is claimed in this stage.
