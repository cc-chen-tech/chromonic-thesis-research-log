# Chapter 5 WLC Spherical Bifurcation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and verify the complete spherical-harmonic isotropic spectrum and exact annealed WLC Onsager-Maier-Saupe spinodal.

**Architecture:** Add one focused analytic module that reuses the validated axisymmetric WLC susceptibility and mass-balance functions, then expands each degree into its `2l+1` spherical modes. Keep the existing Chapter 5 and Chapter 6 solvers unchanged and use the Chapter 6 residual only as an independent Jacobian oracle.

**Tech Stack:** Python, NumPy, pytest, existing `chromonic.odf`, `chapter5_wlc_bifurcation`, and `chapter6_spherocylinder` modules.

## Global Constraints

- Use the isotropic measure `dOmega/(4pi)` and `Psi_lm=sqrt(4pi)Y_lm`.
- Restrict physical modes to strictly increasing positive even degrees.
- Use `F_MS=-U/10 sum_m |M_2m|^2`, matching the existing axisymmetric `-U(rho S)^2/2` convention.
- The unified gain is `[-2d kappa_l+(U/5)delta_l2]Xi_l`.
- Reuse existing geometric mass balance and WLC susceptibility code; do not add an angular grid or duplicate the propagator.
- Reject negative couplings and the null interaction `d=U=0`.
- Do not modify the pre-existing dirty Chapter 5 residual, ODF, or linear-stability files.

---

### Task 1: Full spherical spectrum

**Files:**
- Create: `src/chromonic/chapter5_wlc_spherical_bifurcation.py`
- Create: `tests/test_chapter5_wlc_spherical_bifurcation.py`

**Interfaces:**
- Consumes: `evaluate_chapter5_wlc_bifurcation(...)` and its degree-resolved susceptibility densities.
- Produces: `Chapter5WLCSphericalSpectrum` and `evaluate_chapter5_wlc_spherical_spectrum(...)`.

- [ ] **Step 1: Write failing spectrum tests**

Add tests that import the new API and assert:

```python
spectrum = evaluate_chapter5_wlc_spherical_spectrum(
    molecular_density=2.0,
    length_cutoff=80,
    beta=1.0,
    stacking_energy=0.0,
    excluded_volume_scale=1.0,
    maier_saupe_strength=0.4,
    persistence_length=10.0,
    angular_degrees=(2, 4, 6),
)
assert spectrum.degree_degeneracies.tolist() == [5, 9, 13]
assert len(spectrum.mode_degrees) == 27
assert np.array_equal(spectrum.mode_orders[:5], np.arange(-2, 3))
assert spectrum.leading_degree == 2
assert spectrum.leading_degeneracy == 5
```

Within each degree, assert identical Onsager eigenvalues, susceptibility
densities, gains, and residual eigenvalues. Add a second test with `U=0` that
compares the unique degree gains to `evaluate_chapter5_wlc_bifurcation(...)`.
Add validation tests for negative `U`, odd degrees, duplicate degrees, and
`d=U=0`.

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
pytest -q tests/test_chapter5_wlc_spherical_bifurcation.py
```

Expected: collection error because the module does not exist.

- [ ] **Step 3: Implement the spectrum**

Define an immutable dataclass containing the axisymmetric source state,
couplings, effective scale, degree labels, `(l,m)` labels, separated Onsager
and mean-field gains, total gains, residual eigenvalues, and leading
degeneracy. Implement

```python
def chapter5_wlc_unified_effective_excluded_volume_scale(
    excluded_volume_scale: float,
    maier_saupe_strength: float,
) -> float:
    return excluded_volume_scale + 16.0 * maier_saupe_strength / (5.0 * np.pi)
```

with validation. Build unique-degree gains from

```python
excluded_gain = -2.0 * d * kappa_l * Xi_l
meanfield_gain = np.where(l == 2, U * Xi_l / 5.0, 0.0)
```

and expand each value over `m=-l,...,l` using `np.repeat` and concatenated
integer ranges.

- [ ] **Step 4: Run spectrum tests and verify GREEN**

Run the same pytest command. Expected: all Task 1 tests pass.

### Task 2: Exact unified spinodal and rigid expansion

**Files:**
- Modify: `src/chromonic/chapter5_wlc_spherical_bifurcation.py`
- Modify: `tests/test_chapter5_wlc_spherical_bifurcation.py`

**Interfaces:**
- Consumes: `solve_chapter5_wlc_infinite_spinodal`, `chapter5_wlc_rigid_spinodal`, and `chapter5_wlc_high_stiffness_spinodal` at the effective scale.
- Produces: `Chapter5WLCUnifiedSpinodal`, `solve_chapter5_wlc_unified_infinite_spinodal(...)`, `chapter5_wlc_unified_rigid_spinodal(...)`, and `chapter5_wlc_unified_high_stiffness_spinodal(...)`.

- [ ] **Step 1: Write failing unified-root tests**

Add tests asserting:

```python
d_eff = d + 16.0 * U / (5.0 * np.pi)
unified = solve_chapter5_wlc_unified_infinite_spinodal(..., d, U, lp)
reference = solve_chapter5_wlc_infinite_spinodal(..., d_eff, lp)
assert unified.molecular_density == pytest.approx(reference.molecular_density)
assert unified.onsager_gain + unified.meanfield_gain == pytest.approx(1.0)
```

Cover `U=0`, pure mean field `d=0,U>0`, and a mixed case. For the rigid
endpoint, assert

```python
(np.pi*d/16.0 + U/5.0) * rho0 * np.sqrt(1.0 + 4.0*rho0/q) == approx(1.0)
```

For `l_p=2000,4000`, compare exact roots to the first-order high-stiffness
formula and assert the error ratio is approximately four.

- [ ] **Step 2: Run the new root tests and verify RED**

Expected: imports or attributes for the root API are missing.

- [ ] **Step 3: Implement root wrappers with decomposed gains**

Use the exact effective-scale equivalence for the root density, ratio, mean
length, and susceptibility. Reconstruct

```python
Xi = rho * chi_bar
g_Onsager = np.pi * d * Xi / 16.0
g_MS = U * Xi / 5.0
```

and return both components plus their sum and residual. The rigid and
high-stiffness functions call the validated existing formulas at `d_eff` and
return the unified result or density without duplicating their bisection.

- [ ] **Step 4: Run all spherical-bifurcation tests and verify GREEN**

Run:

```bash
pytest -q tests/test_chapter5_wlc_spherical_bifurcation.py
```

Expected: all Task 1 and Task 2 tests pass.

### Task 3: Independent nonlinear-Jacobian check and research ledger

**Files:**
- Modify: `tests/test_chapter5_wlc_spherical_bifurcation.py`
- Create: `scripts/check_chapter5_wlc_spherical_bifurcation.py`
- Create: `research_log/2026-07-14-chapter5-wlc-spherical-bifurcation.md`
- Modify: `docs/superpowers/plans/2026-07-14-chapter5-wlc-spherical-bifurcation.md`

**Interfaces:**
- Consumes: the new spectrum/root API and the existing Chapter 6 phase residual.
- Produces: a reproducible spectrum/spinodal table and a bounded theory claim.

- [ ] **Step 1: Add the Chapter 6 Jacobian regression test**

Solve a low-density isotropic Chapter 6 spherocylinder phase with `L_0=1`,
then central-different its `P2` field residual at fixed scalar variables. With

```python
Xi_rigid = sum_n n**2 rho_n
expected = 1.0 - (np.pi*D/16.0 + U/5.0) * Xi_rigid
```

assert the numerical derivative matches `expected` within `2e-7`. This
independently checks the sign and `U/5` normalization.

- [ ] **Step 2: Run the Jacobian test and verify it passes only with the derived coefficient**

Run:

```bash
pytest -q tests/test_chapter5_wlc_spherical_bifurcation.py::test_unified_p2_eigenvalue_matches_chapter6_phase_residual_jacobian
```

Expected: pass; changing `U/5` to `U` would fail.

- [ ] **Step 3: Add the reproduction script**

Print:

1. the `(l,m)` degeneracy and unique gain table at one finite state;
2. exact spinodals for `U=(0,0.1,0.4,1.0)` and `l_p=(3,10,100,infinity)`;
3. the decomposition `g_Onsager+g_MS=1`;
4. the high-stiffness scaled remainder.

The script must reject a failed degeneracy, gain closure, monotone-`U`
threshold, or high-stiffness remainder check and finish with `check=passed`.

- [ ] **Step 4: Write the research ledger**

Document equations (1)-(10), generated values, the Chapter 6 Jacobian check,
and the exact claim boundary: the fivefold `Y_2m` subspace is the linear
instability, while uniaxial/biaxial selection, binodal coexistence, and
finite-`q` positional order remain nonlinear problems.

- [ ] **Step 5: Verify and commit**

Run:

```bash
pytest -q tests/test_chapter5_wlc_bifurcation.py \
  tests/test_chapter5_wlc_spherical_bifurcation.py \
  tests/test_chapter6_spherocylinder.py
PYTHONPATH=src:. python scripts/check_chapter5_wlc_spherical_bifurcation.py
git diff --check -- \
  docs/superpowers/plans/2026-07-14-chapter5-wlc-spherical-bifurcation.md \
  src/chromonic/chapter5_wlc_spherical_bifurcation.py \
  tests/test_chapter5_wlc_spherical_bifurcation.py \
  scripts/check_chapter5_wlc_spherical_bifurcation.py \
  research_log/2026-07-14-chapter5-wlc-spherical-bifurcation.md
```

Then run the full suite with `PYTHONPATH=src:. pytest -q`, record any known
non-owned Chapter 5 failure separately, stage only the owned files, and commit.
