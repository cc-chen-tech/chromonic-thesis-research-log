# Chapter 6 exact-length full-sphere WLC solvent implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a stability-aware, exact-in-aggregate-length, arbitrary-apolar-orientation WLC I-N coexistence theory at fixed explicit-solvent reservoir chemical potential.

**Architecture:** Compose the verified full-sphere WLC propagator/population with the exact second-virial spherocylinder solvent geometry in a new module. Eliminate solvent density inside aggregate activity at fixed molecular density and field, solve only the harmonic Euler equations, classify roots with the complete reduced Hessian, then eliminate monomer equality and bracket pressure on an unbroken ordered branch.

**Tech Stack:** Python 3.9+, NumPy, pytest; existing `chapter6_spherical_wlc`, `chapter6_spherocylinder`, and full-sphere quadrature APIs.

## Global constraints

- Preserve `R_Pi=Pi_I-Pi_N` everywhere.
- Sum all aggregate lengths spectrally; production code must not accept `Lmax`.
- Work at fixed solvent reservoir chemical potential and compare the solvent-eliminated semi-grand free energy.
- Use the complete symmetrized reduced Hessian spectrum for stability.
- Only adjacent original valid samples may bracket pressure.
- Continuation-root identity and complete fixed-frame harmonic signatures must be preserved.
- Report degree-4 and degree-8 results separately; neither alone proves modal convergence.
- Do not modify dirty Chapter 5 residual, ODF, or open-problem files.
- Use TDD and commit only owned files.

---

### Task 1: Exact geometry and nested solvent/activity elimination

**Files:**
- Create: `src/chromonic/chapter6_spherical_wlc_solvent.py`
- Create: `tests/test_chapter6_spherical_wlc_solvent.py`

**Interfaces:**
- Produces `Chapter6SphericalWLCSolventGeometry`, `Chapter6SphericalWLCSolventState`, `Chapter6SphericalWLCSolventReducedState`, `chapter6_spherical_wlc_solvent_geometry(...)`, and `evaluate_chapter6_spherical_wlc_solvent_reduced_state(...)`.
- Consumes the exact spectral population and base WLC phase evaluator from `chapter6_spherical_wlc.py`.

- [x] Write a failing geometry test that compares `b,c,g,A,B,C_s` with explicit sums from `chapter6_spherocylinder_geometry` for several integer lengths and arbitrary positive densities.
- [x] Run `pytest -q tests/test_chapter6_spherical_wlc_solvent.py -k geometry` and verify missing-interface RED.
- [x] Implement validated geometry using

```python
b = np.pi * D**2 * L0
c = 2.0 * np.pi * D**3 / 3.0
g = D * L0**2
A = np.pi * (D + Ds) ** 2 * L0 / 4.0
B = np.pi * (D + Ds) ** 3 / 6.0
Cs = 2.0 * np.pi * Ds**3 / 3.0
```

- [x] Write failing isotropic, rotated-uniaxial, and biaxial reduced-state tests requiring `|R_s|,|R_a|<1e-10`, positive solvent density, exact molecular mass, and negative WLC tail.
- [x] Implement the inner monotone solvent root and spectral-tail-safe activity elimination. Certify the monotone regime; expose resolution-limited roots only as diagnostics in the reentrant regime. Return scalar brackets, root counts, slopes, iteration counts, residuals, and explicit failure statuses.
- [x] Add invalid-control tests for nonpositive length unit/rod diameter, negative solvent diameter, malformed fields, invalid tolerances, and unbracketable spectral tails.
- [x] Run `pytest -q tests/test_chapter6_spherical_wlc_solvent.py -k "geometry or reduced"` and require GREEN.
- [x] Commit with `git commit -m "feat: eliminate full-sphere WLC solvent activity"`.

---

### Task 2: Semi-grand thermodynamics and homogeneous phase roots

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc_solvent.py`
- Modify: `tests/test_chapter6_spherical_wlc_solvent.py`

**Interfaces:**
- Produces `Chapter6SphericalWLCSolventPhaseRoot`, `evaluate_chapter6_spherical_wlc_solvent_phase_residual(...)`, `evaluate_chapter6_spherical_wlc_solvent_isotropic_state(...)`, and `solve_chapter6_spherical_wlc_solvent_phase(...)`.
- Extends `Chapter6SphericalWLCSolventState` with Helmholtz, semi-grand, physical multiplier, solvent chemical potential, virial pressure, Legendre pressure, and pressure-identity fields.

- [x] Write a failing thermodynamic-ledger test evaluating

```python
solvent_ideal = rho_s * (np.log(rho_s) - 1.0)
rod_solvent = rho_s * (A * M + B * N)
solvent_pair = Cs * rho_s**2
omega = base_F + solvent_ideal + rod_solvent + solvent_pair - mu_s_R * rho_s
lambda_physical = base_lambda - A * rho_s
Pi = -omega - lambda_physical * M
```

and independently compare the virial pressure.
- [x] Verify RED, then implement the derivative-consistent ledger and require pressure-identity error below `1e-9` for scalar-closed trial states.
- [x] Write failing isotropic and three rotated ordered root tests. Require field residual below `1e-8`, scalar residuals below `1e-10`, negative tails, and equal rotated scalar thermodynamics.
- [x] Implement damped Newton only in nonconstant harmonic fields; every finite-difference and line-search trial must re-eliminate equations (2)-(4) from the design.
- [x] Add the dilute-reservoir limit test: as `mu_s^R` decreases, solvent density and all deviations from the solvent-free full-sphere state decrease monotonically.
- [x] Run the complete focused test file and commit with `git commit -m "feat: solve full-sphere WLC solvent phases"`.

---

### Task 3: Competing roots and rotation-invariant stability

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc_solvent.py`
- Modify: `tests/test_chapter6_spherical_wlc_solvent.py`

**Interfaces:**
- Produces `Chapter6SphericalWLCSolventCompetition` and `classify_chapter6_spherical_wlc_solvent_roots(...)`.

- [x] Write a failing strong-order test in which isotropic and ordered roots both exist, but the full Hessian rejects the isotropic root and accepts the lower semi-grand ordered root.
- [x] Generate isotropic, three rotated uniaxial, two biaxial, and optional continuation seeds using the existing real-harmonic seed projector.
- [x] For every stationary root, central-difference the solvent-eliminated segment response and Euler Jacobian, construct

```python
H = -M * segment_response.T @ field_residual_jacobian
H = 0.5 * (H + H.T)
```

and store the full matrix, eigenvalues, antisymmetry error, and minimum eigenvalue.
- [x] Test the response Hessian against a direct semi-grand free-energy directional curvature and require rotated spectra to agree within the phase tolerance.
- [x] Deduplicate by semi-grand density, tail exponent, solvent density, and per-degree harmonic norms. Report an explicit insufficient-distinct-root status.
- [x] Run focused competition tests and commit with `git commit -m "feat: classify full-sphere WLC solvent roots"`.

---

### Task 4: Coexistence, exact fractionation, and parent composition

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc_solvent.py`
- Modify: `tests/test_chapter6_spherical_wlc_solvent.py`

**Interfaces:**
- Produces `Chapter6SphericalWLCSolventCoexistenceResidual`, `Chapter6SphericalWLCSolventBranchPoint`, `Chapter6SphericalWLCSolventBracketScan`, `Chapter6SphericalWLCSolventCoexistenceRoot`, `Chapter6SphericalWLCSolventFractionation`, and `Chapter6SphericalWLCSolventParent`.
- Produces `evaluate_chapter6_spherical_wlc_solvent_coexistence_point(...)`, `scan_chapter6_spherical_wlc_solvent_bracket(...)`, `solve_chapter6_spherical_wlc_solvent_coexistence(...)`, `evaluate_chapter6_spherical_wlc_solvent_fractionation(...)`, and `evaluate_chapter6_spherical_wlc_solvent_parent(...)`.

- [x] Write a failing coexistence-point test that independently checks equal physical monomer multiplier, both phases at the requested solvent chemical potential, `Pi_I-Pi_N`, `M_I<M_N`, order, and tails.
- [x] Implement isotropic-density bisection for the ordered physical multiplier and return the single pressure residual.
- [x] Write failing scan tests for strictly decreasing densities, explicit insufficient/interrupted/no-bracket/bracket statuses, and proof that an invalid original sample cannot be skipped.
- [x] Implement continuation-root selection from the final continuation seed and complete fixed-frame signature gates.
- [x] Write a failing pressure-root benchmark at `beta J=0`, `L0=1`, `D=0.05`, `Ds=0.1`, `lp=10`, `U=0`, and `mu_s^R=-4`. Compare full-sphere axisymmetric scalars against the refined finite-cutoff solvent benchmark within the documented cutoff uncertainty, not its raw last digits.
- [x] Bisect the first adjacent isotropic-to-nematic pressure bracket; preserve branch signatures and reclassify the final continuation root.
- [x] Write fractionation tests using `n=1..300`: explicit `rho_n`, exact aggregate/molecular reconstruction, positive long-chain enrichment, and negative phase tails.
- [x] Write parent tests for isotropic endpoint, midpoint, nematic endpoint, reconstructed parent solvent density, and rejection outside the molecular tie line.
- [x] Run the focused test file and commit with `git commit -m "feat: solve full-sphere WLC solvent coexistence"`.

---

### Task 5: Solvent-reservoir evidence and claim boundary

**Files:**
- Modify: `tests/test_chapter6_spherical_wlc_solvent.py`
- Create: `scripts/check_chapter6_spherical_wlc_solvent.py`
- Create: `research_log/2026-07-13-chapter6-spherical-wlc-solvent.md`
- Modify: `docs/superpowers/plans/2026-07-13-chapter6-full-sphere-wlc-solvent.md`

**Interfaces:**
- Consumes Tasks 1-4 and produces a deterministic quick/full reproduction report.

- [x] Write a failing subprocess reproduction test for the absent checker. Quick mode must report skipped degree-8 work as skipped, not passed.
- [x] Implement a quick degree-4 benchmark and a full degree-8 run at `mu_s^R=-4`.
- [x] Run at least `mu_s^R=(-6,-4,-2)` and report validated binodals or bounded no-bracket statuses. Record solvent partition, density shifts, order, mean-length ratio, and tail enrichment.
- [x] Write the research log with equations, axisymmetric comparison, reservoir table, full-sphere stability evidence, exact length law, branch gates, and explicit exclusions for ion-specific physics.
- [x] Run final verification:

```bash
python -m py_compile src/chromonic/chapter6_spherical_wlc_solvent.py \
  scripts/check_chapter6_spherical_wlc_solvent.py
pytest -q tests/test_chapter6_spherical_wlc_solvent.py
pytest -q tests/test_chapter6_spherical_wlc.py \
  tests/test_chapter6_wlc_solvent.py
PYTHONPATH=src:. python scripts/check_chapter6_spherical_wlc_solvent.py
git diff --check
```

- [x] Request independent review of geometry factors, nested scalar signs, physical multiplier, semi-grand pressure, Hessian identity, branch preservation, length reconstruction, and claim wording. Fix all critical/important findings.
- [x] Mark every plan checkbox complete and commit with `git commit -m "research: close full-sphere WLC solvent benchmark"`.
