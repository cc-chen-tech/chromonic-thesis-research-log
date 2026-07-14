# Chapter 6 WLC Axisymmetric Full-Sphere Stability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the axisymmetric exact-length WLC binodal against every retained full-sphere orientation perturbation and verify the conclusion through harmonic degree 12.

**Architecture:** Extract the existing fixed-density response Hessian into one public certificate, decompose an axisymmetric Hessian into signed-`m` blocks, classify the two rotational Goldstone modes, and bind the result to fresh degree-4/8/12 axisymmetric coexistence roots embedded in the full-sphere ledger.

**Tech Stack:** Python 3.11, NumPy, pytest, existing Chapter 5 infinite-WLC and Chapter 6 real-spherical-harmonic APIs.

## Global Constraints

- Add no salt, solvent, counterion, crowding, fitted osmotic offset, or new interaction.
- Preserve the existing `R_Pi=Pi_I-Pi_N` and `beta mu_m=-lambda` conventions.
- Sum all aggregate lengths spectrally; introduce no `Lmax` in production.
- Treat the `m=+/-1` rotational Goldstone modes separately from physical negative curvature.
- Claim local full-sphere stability only; do not claim global absence of disconnected or spatially ordered phases.
- Do not stage or revert unrelated dirty workspace files.

---

### Task 1: Shared reduced-Hessian certificate

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Create: `tests/test_chapter6_spherical_wlc_axisymmetric_stability.py`

**Interfaces:**
- Produces `Chapter6SphericalWLCReducedHessian`.
- Produces `evaluate_chapter6_spherical_wlc_reduced_hessian(residual, perturbation_size=2e-4)`.
- Existing `classify_chapter6_spherical_wlc_competing_roots(...)` consumes the new evaluator.

- [x] **Step 1: Write a RED extraction test.**

Construct the degree-4 competition already used by
`test_full_sphere_wlc_competition_rejects_unstable_isotropic_root`, select its
`z`-aligned ordered root, and require:

```python
certificate = evaluate_chapter6_spherical_wlc_reduced_hessian(
    aligned.result,
    perturbation_size=2e-4,
)
assert np.allclose(
    certificate.reduced_hessian,
    competition.reduced_hessians[aligned_index],
    atol=2e-10,
)
assert certificate.status == "spherical_wlc_reduced_hessian_closed"
```

- [x] **Step 2: Run the focused test and verify RED.**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py \
  -k reduced_hessian
```

Expected: import failure because the public certificate does not exist.

- [x] **Step 3: Implement equation (1).**

Validate stationarity, pressure identity, a negative spectral tail, and a
positive finite perturbation. Re-solve activity at `h+/-delta e_j`, construct

```python
segment_response[:, j] = (m_plus - m_minus) / (2 * delta)
residual_jacobian[:, j] = (R_plus - R_minus) / (2 * delta)
raw = -M * segment_response.T @ residual_jacobian
hessian = 0.5 * (raw + raw.T)
```

Store read-only source field, both response matrices, raw/symmetric Hessians,
full eigenvalues, symmetry defect, perturbation size, and a closed status.

- [x] **Step 4: Refactor the competing-root classifier.**

Replace its inline Hessian loop with the shared evaluator. Preserve all public
competition arrays and existing tolerances exactly.

- [x] **Step 5: Add rejection and direct-curvature tests.**

Require rejection of nonstationary residuals, positive tails, malformed
perturbations, and pressure-identity failures. Recheck one normalized direction
against the direct second difference of reduced free energy within `2e-6`.

- [x] **Step 6: Verify and commit Task 1.**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py \
  tests/test_chapter6_spherical_wlc.py
python -m py_compile src/chromonic/chapter6_spherical_wlc.py
git diff --check
git add src/chromonic/chapter6_spherical_wlc.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
git commit -m "feat: extract full-sphere WLC reduced Hessian"
```

### Task 2: Signed-m block and Goldstone certificate

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc_axisymmetric_stability.py`

**Interfaces:**
- Produces `Chapter6SphericalWLCAxisymmetricStability`.
- Produces `evaluate_chapter6_spherical_wlc_axisymmetric_stability(...)`.

- [x] **Step 1: Write a RED degree-4 symmetry test.**

For the `z`-aligned ordered root require:

```python
result = evaluate_chapter6_spherical_wlc_axisymmetric_stability(aligned.result)
assert result.signed_orders == tuple(range(-4, 5))
assert result.cross_block_max_abs < 5e-7
assert result.paired_block_spectrum_error < 5e-7
assert result.block_union_spectrum_error < 5e-7
assert np.max(np.abs(result.goldstone_curvatures)) < 5e-6
assert result.minimum_nongoldstone_curvature > 0.1
assert result.locally_stable
```

- [x] **Step 2: Run and verify RED.**

Expected: missing axisymmetric stability API.

- [x] **Step 3: Implement signed-m decomposition.**

Require the source field's `m != 0` norm below `axisymmetry_tolerance`. For
each signed order, extract `H[np.ix_(indices,indices)]` and its spectrum.
Compute:

```text
cross_block_max_abs,
max_m ||spec(H_m)-spec(H_-m)||_infinity,
||sort(union_m spec(H_m))-spec(H)||_infinity.
```

Construct the two analytic rotation tangents from
`sqrt(l(l+1)/2) h_(l0)` in the `m=+/-1` sectors. Verify their Hessian residuals
and overlap with the numerical near-zero eigenspace. Project their known span
from the Hessian and calculate the minimum physical curvature on its
orthogonal complement; do not classify Goldstone modes by eigenvalue order.

- [x] **Step 4: Gate closure and immutability.**

Return `spherical_wlc_axisymmetric_stability_closed` only when stationarity,
axisymmetry, block, paired-spectrum, union-spectrum, analytic-tangent,
Goldstone, and projected physical-curvature gates all close. Store all arrays
read-only. Reject isotropic and rotated laboratory-frame roots rather than
silently aligning them.

- [x] **Step 5: Add step-refinement and instability tests.**

Compare `delta=2e-4` and `1e-4`; require the non-Goldstone minimum and every
block minimum to agree within a fixed finite-difference budget. Use the
existing unstable isotropic root to verify the ordered/Goldstone contract
rejects it.

- [x] **Step 6: Verify and commit Task 2.**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py \
  tests/test_chapter6_spherical_wlc.py
git add src/chromonic/chapter6_spherical_wlc.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
git commit -m "feat: certify WLC axisymmetric orientation stability"
```

### Task 3: Degree-4/8/12 authoritative refinement

**Files:**
- Create: `scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py`
- Modify: `tests/test_chapter6_spherical_wlc_axisymmetric_stability.py`

**Interfaces:**
- Solves fresh Chapter 5 exact-length coexistence roots.
- Embeds each nematic field in the corresponding full-sphere basis.
- Produces one row per degree and a fail-closed summary.

- [x] **Step 1: Write a RED injected-checker test.**

Inject three source roots and stability certificates. Require the checker to
bind exact degrees `(4,8,12)`, exact sphere grids, the source nematic density,
`m=0` field embedding, full-sphere pressure/multiplier residuals, both
perturbation steps, tail normalizability, and positive enrichment exponent.

- [x] **Step 2: Implement truthful smoke/full modes.**

Smoke evaluates a deterministic degree-4 stationary point and prints
`authoritative_refinement=SKIPPED/NOT RUN`. Full mode solves degrees 4, 8, 12
on grids `(20,48)`, `(24,64)`, `(32,96)` and prints:

```text
L M_I M_N S2 tail_delta pressure_residual full_residual
cross_block paired_spectrum goldstone_max min_nongoldstone
step_difference status
```

- [x] **Step 3: Add modal gates.**

Require all three rows closed and

```python
abs(M_N_12-M_N_8) < abs(M_N_8-M_N_4)
abs(M_I_12-M_I_8) < abs(M_I_8-M_I_4)
```

Do not fit an infinite-degree extrapolation. Print
`continuum_full_sphere_stability=OPEN/NOT PROVED`.

- [x] **Step 4: Run real smoke/full.**

```bash
PYTHONPATH=src:. python \
  scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py --mode smoke
PYTHONPATH=src:. python \
  scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py --mode full
```

Record every degree/order curvature row and both perturbation-step results.

- [x] **Step 5: Verify and commit Task 3.**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
python -m py_compile \
  scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py
git add scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
git commit -m "feat: refine full-sphere WLC stability"
```

### Task 4: Theorem record and independent review

**Files:**
- Create: `research_log/2026-07-14-chapter6-wlc-axisymmetric-stability.md`
- Modify: `research_log/2026-07-13-chapter6-spherical-wlc-coexistence.md`
- Modify: `research_log/2026-07-14-chapter5-wlc-main-theorem-package.md`
- Modify: this plan.

- [x] **Step 1: Write the theorem record.**

Include equations (1)-(5), the signed-`m` block table, two Goldstone
curvatures, minimum non-Goldstone curvature, degree refinement, exact-length
tail/fractionation signs, and the local/global boundary.

- [x] **Step 2: Update the Chapter 5-6 narrative.**

State that arbitrary-orientation entropy and the unified homogeneous
Onsager/Maier-Saupe functional are closed through second virial order, and that
the axisymmetric exact-length binodal is locally stable against every retained
full-sphere perturbation through degree 12 if and only if the production gate
passes. Keep finite-diameter and continuum claims open.

- [x] **Step 3: Request independent review.**

Review equation (1), activity elimination, signed-`m` indexing, Goldstone
removal, block tolerances, step refinement, coexistence provenance, and claim
boundary. Fix every Critical or Important finding.

- [x] **Step 4: Run final verification.**

```bash
PYTHONPATH=src:. pytest -q \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py \
  tests/test_chapter6_spherical_wlc.py \
  tests/test_chapter6_spherical_entropy.py \
  tests/test_chapter5_wlc_infinite.py
PYTHONPATH=src:. python \
  scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py --mode full
git diff --check
```

- [x] **Step 5: Commit Task 4.**

```bash
git add research_log/2026-07-14-chapter6-wlc-axisymmetric-stability.md \
  research_log/2026-07-13-chapter6-spherical-wlc-coexistence.md \
  research_log/2026-07-14-chapter5-wlc-main-theorem-package.md \
  docs/superpowers/plans/2026-07-14-chapter6-wlc-axisymmetric-stability.md
git commit -m "research: close full-sphere WLC axisymmetric stability"
```
