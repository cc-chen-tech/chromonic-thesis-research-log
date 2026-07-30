# Chapter 6 Explicit-Solvent Full-Sphere Stability Implementation Plan

> **Status:** Paused after Task 2 on 2026-07-14.  The public solvent Hessian and
> analytic Goldstone certificate are committed, but degree-12 refinement and
> theorem packaging are deferred so the Chapter 5 minimal paper remains the
> primary research line.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the exact-length finite-spherocylinder WLC-solvent binodal against every retained full-sphere orientation perturbation through harmonic degree 12.

**Architecture:** Expose the nested-solvent/activity reduced Hessian as one public certificate, identify the two analytic rotational tangent directions in signed-`m` blocks, and evaluate physical curvature on their orthogonal complement.  Bind the result to fresh degree-4/8/12 explicit-solvent coexistence roots with a fail-closed checker.

**Tech Stack:** Python 3.11, NumPy, pytest, existing Chapter 6 full-sphere WLC-solvent APIs.

## Global Constraints

- Add no salt, counterion, crowding, fitted osmotic offset, or finite-packing correction.
- Preserve `R_Pi=Pi_I-Pi_N`, `beta mu_m=-lambda`, and fixed solvent-reservoir conventions.
- Re-eliminate solvent density and aggregate activity at every field perturbation.
- Sum every aggregate length spectrally; introduce no production `Lmax`.
- Project only the analytic rotation-tangent span; never remove modes by eigenvalue order.
- Claim finite-modal homogeneous local stability only.
- Do not stage or revert unrelated dirty workspace files.

---

### Task 1: Public solvent reduced-Hessian certificate

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc_solvent.py`
- Create: `tests/test_chapter6_spherical_wlc_solvent_stability.py`

**Interfaces:**
- Produces `Chapter6SphericalWLCSolventReducedHessian`.
- Produces `evaluate_chapter6_spherical_wlc_solvent_reduced_hessian(residual, perturbation_size=2e-4)`.
- Existing `classify_chapter6_spherical_wlc_solvent_roots(...)` consumes the evaluator.

- [x] **Step 1: Write the RED extraction test.**

Use the tracked degree-4 ordered competition fixture and require the public
certificate Hessian and spectrum to reproduce the classifier arrays within
`2e-10`.

- [x] **Step 2: Run the focused test and verify RED.**

```bash
python -m pytest -q \
  tests/test_chapter6_spherical_wlc_solvent_stability.py -k reduced_hessian
```

Expected: import failure for the missing public certificate.

- [x] **Step 3: Implement the nested-elimination Hessian.**

Validate source stationarity, semi-grand pressure identity, negative tail, and
positive finite perturbation.  At `h+/-delta e_j`, call
`evaluate_chapter6_spherical_wlc_solvent_reduced_state` so both scalar roots
close, then form

```python
segment_response[:, j] = (m_plus - m_minus) / (2.0 * delta)
residual_jacobian[:, j] = (R_plus - R_minus) / (2.0 * delta)
raw = -M * segment_response.T @ residual_jacobian
hessian = 0.5 * (raw + raw.T)
```

Store read-only response matrices, raw/symmetric Hessians, eigenvalues,
symmetry error/tolerance, perturbation size, source residual, and status.

- [x] **Step 4: Refactor the existing classifier.**

Replace its inline Hessian loop with the public evaluator while preserving
`reduced_hessians`, `reduced_hessian_eigenvalues`, symmetry errors, preferred
root selection, and curvature tolerance semantics.

- [x] **Step 5: Add rejection and direct-curvature tests.**

Require rejection of nonstationary roots, nonnegative tails, malformed steps,
and pressure-identity failures.  Compare one normalized direction with a
direct centered second difference of semi-grand free energy within the
existing `3e-3` budget.

- [x] **Step 6: Verify and commit Task 1.**

```bash
python -m pytest -q \
  tests/test_chapter6_spherical_wlc_solvent_stability.py \
  tests/test_chapter6_spherical_wlc_solvent.py
python -m py_compile src/chromonic/chapter6_spherical_wlc_solvent.py
git diff --check
git add src/chromonic/chapter6_spherical_wlc_solvent.py \
  tests/test_chapter6_spherical_wlc_solvent_stability.py
git commit -m "feat: extract solvent WLC reduced Hessian"
```

### Task 2: Signed-m and analytic Goldstone certificate

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc_solvent.py`
- Modify: `tests/test_chapter6_spherical_wlc_solvent_stability.py`

**Interfaces:**
- Produces `Chapter6SphericalWLCSolventAxisymmetricStability`.
- Produces `evaluate_chapter6_spherical_wlc_solvent_axisymmetric_stability(...)`.

- [x] **Step 1: Write the RED degree-4 symmetry test.**

For the z-aligned ordered solvent root require complete signed orders,
cross-block, paired-spectrum, and block-union defects below fixed budgets;
orthonormal analytic tangents; small tangent residuals; near-unit near-zero
subspace overlap; positive projected curvature; and read-only arrays.

- [x] **Step 2: Run and verify RED.**

```bash
python -m pytest -q \
  tests/test_chapter6_spherical_wlc_solvent_stability.py \
  -k axisymmetric_stability
```

Expected: missing stability API.

- [x] **Step 3: Implement signed-m decomposition and tangents.**

Extract every signed-order block from the public Hessian.  Construct normalized
`m=-1` and `m=+1` vectors using

```python
tangent[l, order] = np.sqrt(0.5 * l * (l + 1.0)) * field[l, 0]
```

Verify `||Ht-kappa t||`, the minimum singular value of overlap with the two
smallest-absolute numerical eigendirections, and block/spectrum identities.

- [x] **Step 4: Project the known tangent span.**

Use complete QR of the two tangent vectors.  Diagonalize `C.T @ H @ C` and
define local stability from its minimum plus all analytic-tangent and block
gates.  Reject isotropic and non-axisymmetric laboratory-frame sources.

- [x] **Step 5: Add the adversarial soft-mode regression.**

Monkeypatch a paired `m=+/-1` Hessian with curvature `+1e-3` along the analytic
rotation tangent and `-1e-4` along its physical orthogonal direction.  With
`goldstone_tolerance=2e-3`, require projected physical curvature `-1e-4` and
`locally_stable=False`.

- [x] **Step 6: Verify and commit Task 2.**

```bash
python -m pytest -q \
  tests/test_chapter6_spherical_wlc_solvent_stability.py \
  tests/test_chapter6_spherical_wlc_solvent.py
git add src/chromonic/chapter6_spherical_wlc_solvent.py \
  tests/test_chapter6_spherical_wlc_solvent_stability.py
git commit -m "feat: certify solvent WLC orientation stability"
```

### Task 3: Degree-4/8/12 authoritative refinement

**Files:**
- Create: `scripts/check_chapter6_spherical_wlc_solvent_stability.py`
- Modify: `tests/test_chapter6_spherical_wlc_solvent_stability.py`

**Interfaces:**
- Solves fresh exact-length explicit-solvent coexistence roots.
- Produces one fail-closed row per degree and signed-order curvature rows.

- [ ] **Step 1: Write RED injected-checker tests.**

Inject deterministic rows and require exact configurations
`(4,20,48)`, `(8,24,64)`, `(12,32,96)`, truthful smoke/full labels, three
closed rows, and the explicit continuum-open line.

- [ ] **Step 2: Implement authoritative root provenance.**

For each degree solve the finite-diameter exact-length tie line at
`beta J=0`, `D=0.05`, `Ds=0.1`, `l_p=10`, `U=0`, and `mu_s^R=-4`.  Use only
adjacent valid branch samples, reclassify the final root, and evaluate coarse
and fine stability certificates at steps `2e-4` and `1e-4`.

- [ ] **Step 3: Report physical and numerical evidence.**

Each row prints phase and solvent densities, order, mean-length ratio, tail
enrichment, multiplier/pressure residuals, cross-block and paired-spectrum
errors, Goldstone curvature/residual/overlap, projected minimum curvature,
step difference, and status.  Print every signed-`m` block minimum.

- [ ] **Step 4: Add modal gates.**

Require all rows closed and degree-8-to-12 drifts in both phase densities,
order, and fractionation ratio smaller than degree-4-to-8 drifts.  Print
`continuum_solvent_full_sphere_stability=OPEN/NOT PROVED`; perform no fit.

- [ ] **Step 5: Run real smoke and full modes.**

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_spherical_wlc_solvent_stability.py --mode smoke
PYTHONPATH=src:. python \
  scripts/check_chapter6_spherical_wlc_solvent_stability.py --mode full
```

If degree 12 cannot close, record the exact branch, scalar-root, or curvature
failure rather than weakening the gate.

- [ ] **Step 6: Verify and commit Task 3.**

```bash
python -m pytest -q tests/test_chapter6_spherical_wlc_solvent_stability.py
python -m py_compile \
  scripts/check_chapter6_spherical_wlc_solvent_stability.py
git add scripts/check_chapter6_spherical_wlc_solvent_stability.py \
  tests/test_chapter6_spherical_wlc_solvent_stability.py
git commit -m "feat: refine solvent full-sphere WLC stability"
```

### Task 4: Theorem record and independent review

**Files:**
- Create: `research_log/2026-07-14-chapter6-spherical-wlc-solvent-stability.md`
- Modify: `research_log/2026-07-13-chapter6-spherical-wlc-solvent.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-main-theorem-package.md`
- Modify: this plan.

- [ ] **Step 1: Write the theorem record and six-item ledger.**

Record equations (1)-(4), degree and signed-order tables, fractionation and
solvent-partition signs, Goldstone diagnostics, exact-length provenance, and a
six-item thesis completion matrix separating closed, finite-modal, and open
claims.

- [ ] **Step 2: Request independent review.**

Review semi-grand differentiation, nested scalar elimination, signed-`m`
indexing, analytic tangent convention, adversarial test, degree-12 provenance,
modal gates, and the finite-modal/global claim boundary.  Fix every Critical
or Important finding.

- [ ] **Step 3: Run final verification.**

```bash
python -m pytest -q \
  tests/test_chapter6_spherical_wlc_solvent_stability.py \
  tests/test_chapter6_spherical_wlc_solvent.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py \
  tests/test_chapter6_spherical_wlc.py \
  tests/test_chapter6_spherical_entropy.py \
  tests/test_chapter5_wlc_infinite.py
PYTHONPATH=src:. python \
  scripts/check_chapter6_spherical_wlc_solvent_stability.py --mode full
git diff --check
```

- [ ] **Step 4: Commit Task 4.**

```bash
git add research_log/2026-07-14-chapter6-spherical-wlc-solvent-stability.md \
  research_log/2026-07-13-chapter6-spherical-wlc-solvent.md \
  research_log/2026-07-14-chapter5-wlc-main-theorem-package.md \
  docs/superpowers/plans/2026-07-14-chapter6-solvent-full-sphere-stability.md
git commit -m "research: close solvent full-sphere WLC stability"
```
