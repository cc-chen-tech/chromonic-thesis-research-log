# Chapter 6 Continuum Fredholm Reduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove that the complete response-normalized Chapter 6 angular Hessian is molecular-density identity plus a compact self-adjoint correction, verify the exact finite Galerkin factorization, and expose a rigorous finite-plus-tail coercivity criterion.

**Architecture:** A focused module consumes the existing generalized-stability certificate and reconstructs its whitened Hessian from the susceptibility and unified Onsager/Maier-Saupe interaction operator. A second pure evaluator applies the min-max lower bound only to explicitly supplied certified tail and quotient errors. A dedicated checker evaluates fresh degree-4/8/12 sources but leaves unconditional continuum coercivity open.

**Tech Stack:** Python 3, NumPy, pytest, existing `chromonic.chapter6_spherical_wlc` stability APIs.

## Global Constraints

- Work at fixed finite persistence length and fixed molecular density.
- Treat the two rotational modes as an exact finite-dimensional quotient.
- Never infer a certified tail bound from successive cutoffs or fitted scaling.
- Keep `continuum_coercivity=OPEN/TAIL BOUND NOT SUPPLIED` in production output.
- Preserve all unrelated dirty worktree files.

---

### Task 1: Exact Finite Fredholm Factorization

**Files:**
- Create: `src/chromonic/chapter6_continuum_fredholm.py`
- Create: `tests/test_chapter6_continuum_fredholm.py`

**Interfaces:**
- Produces: `Chapter6FredholmFactorization`.
- Produces: `evaluate_chapter6_fredholm_factorization(stability, factorization_tolerance=2e-6)`.
- Consumes: a closed `Chapter6SphericalWLCGeneralizedStability` and its embedded basis, density, geometry, and mean-field strength.

- [ ] **Step 1: Write failing factorization tests**

Build the authoritative degree-4 generalized certificate and require:

```python
result = evaluate_chapter6_fredholm_factorization(generalized)
assert result.maximum_reconstruction_error < 2e-6
assert result.operator_reconstruction_error < 2e-6
assert np.max(result.goldstone_correction_residuals) < 2e-5
assert np.allclose(result.compact_correction,
                   result.compact_correction.T, atol=1e-12)
assert result.closed
```

Also replace the observed whitened Hessian by a shifted matrix and require a
non-closing result. Reject wrong types, nonpositive/nonfinite tolerances,
nonpositive density, inconsistent basis dimensions, and nonfinite inputs.

- [ ] **Step 2: Run the factorization subset and observe RED**

```bash
python -m pytest -q tests/test_chapter6_continuum_fredholm.py -k factorization
```

Expected: collection fails because the new module does not exist.

- [ ] **Step 3: Implement equations (1)--(5)**

Diagonalize the finite susceptibility `S=Q diag(s) Q.T` and construct

```python
S_half = (Q * np.sqrt(s)[None, :]) @ Q.T
W_diag = 2*density*excluded_scale*onsager_eigenvalues
W_diag[degree == 2] -= meanfield*density/5
C = S_half @ np.diag(W_diag) @ S_half
predicted = density * (np.eye(dimension) + C)
```

Map the two field-space rotation tangents by `S_half`, verify rank two, QR
orthonormalize them, and record `||C q + q||` for each tangent. Freeze every
returned array. `closed` requires the source certificate to be closed, both
reconstruction errors within tolerance, compact-correction symmetry, and
Goldstone residuals below `10*factorization_tolerance`.

- [ ] **Step 4: Run focused and existing generalized tests**

```bash
python -m pytest -q \
  tests/test_chapter6_continuum_fredholm.py \
  tests/test_chapter6_spherical_wlc_generalized_stability.py
```

Expected: all selected tests pass.

- [ ] **Step 5: Commit the finite factorization**

```bash
git add src/chromonic/chapter6_continuum_fredholm.py \
  tests/test_chapter6_continuum_fredholm.py
git commit -m "feat: factor Chapter 6 generalized Hessian"
```

### Task 2: Conditional Continuum Coercivity Certificate

**Files:**
- Modify: `src/chromonic/chapter6_continuum_fredholm.py`
- Modify: `tests/test_chapter6_continuum_fredholm.py`

**Interfaces:**
- Produces: `Chapter6ContinuumCoercivityCertificate`.
- Produces: `evaluate_chapter6_continuum_coercivity_certificate(factorization, normalized_tail_bound, normalized_quotient_bound=0.0)`.
- The bounds are dimensionless operator-norm upper bounds supplied by an independent proof.

- [ ] **Step 1: Write failing min-max tests**

For a closed degree-4 factorization, let

```python
margin = min(1.0, factorization.finite_physical_ratio)
```

Require a supplied total error `0.25*margin` to produce

```python
continuum_lower_ratio == pytest.approx(0.75*margin)
continuum_lower_curvature == pytest.approx(density*0.75*margin)
coercive is True
```

At total error exactly equal to or greater than `margin`, require
`coercive=False`. Reject wrong source types, open factorizations, booleans,
negative bounds, NaN, and infinity.

- [ ] **Step 2: Run the coercivity subset and observe RED**

```bash
python -m pytest -q tests/test_chapter6_continuum_fredholm.py -k coercivity
```

Expected: imports succeed but the coercivity API is absent.

- [ ] **Step 3: Implement the min-max lower bound**

Compute exactly:

```python
finite_augmented = min(1.0, source.finite_physical_ratio)
total_error = normalized_tail_bound + normalized_quotient_bound
lower_ratio = finite_augmented - total_error
lower_curvature = source.molecular_density * lower_ratio
coercive = source.closed and lower_ratio > 0.0
```

Do not clamp negative lower bounds and do not estimate either input bound.

- [ ] **Step 4: Run the complete new test module**

```bash
python -m pytest -q tests/test_chapter6_continuum_fredholm.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit the conditional certificate**

```bash
git add src/chromonic/chapter6_continuum_fredholm.py \
  tests/test_chapter6_continuum_fredholm.py
git commit -m "feat: add conditional continuum coercivity certificate"
```

### Task 3: Authoritative Checker and Fredholm Theorem Log

**Files:**
- Create: `scripts/check_chapter6_continuum_fredholm.py`
- Modify: `tests/test_chapter6_continuum_fredholm.py`
- Create: `research_log/2026-07-18-chapter6-continuum-fredholm-reduction.md`
- Modify: `docs/superpowers/plans/2026-07-18-chapter6-continuum-fredholm-reduction.md`

**Interfaces:**
- Produces: checker `main(argv=None, row_evaluator=...) -> int` with smoke/full schedules.
- Reuses: the authoritative Chapter 6 source solver and generalized stability evaluator.
- Production rows contain no continuum tail bound and cannot certify full coercivity.

- [ ] **Step 1: Write failing checker tests**

Use injected rows to verify smoke visits degree 4 and full visits degrees
`(4,8,12)`. Fail closed with `first_failed_gate=<name>` for:

```text
phase_closed
generalized_closed
factorization_closed
reconstruction_error
goldstone_correction
finite_physical_curvature
```

Also inject a source exception and require
`first_failed_gate=authoritative_source`. Successful output must still contain
`continuum_coercivity=OPEN/TAIL BOUND NOT SUPPLIED`.

- [ ] **Step 2: Run checker tests and observe RED**

```bash
python -m pytest -q tests/test_chapter6_continuum_fredholm.py -k checker
```

Expected: collection fails because the checker module is absent.

- [ ] **Step 3: Implement production rows and gates**

At each cutoff, solve a fresh authoritative source, evaluate raw and
generalized stability, then evaluate the Fredholm factorization. Preserve the
axisymmetric continuation field across cutoffs. Record density, finite
physical curvature/ratio, reconstruction errors, correction spectral range,
and Goldstone correction residual. Catch expected solve/eigendecomposition
errors and print the first failed gate.

- [ ] **Step 4: Write the theorem and evidence log**

The log must derive:

1. `H=M(S+SWS)` from the full residual;
2. `G=M(I+S^(1/2)WS^(1/2))` in the response norm;
3. compact self-adjoint correction and essential spectrum `{M}`;
4. invariance of essential spectrum under finite rotational quotient;
5. finite-multiplicity characterization of possible instabilities;
6. the min-max finite-plus-tail lower bound;
7. why current data do not supply the required rigorous tail bound.

- [ ] **Step 5: Run production and regression verification**

```bash
PYTHONPATH=src python scripts/check_chapter6_continuum_fredholm.py --mode smoke
python -m pytest -q \
  tests/test_chapter6_continuum_fredholm.py \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter6_spherical_wlc_generalized_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
PYTHONPATH=src python scripts/check_chapter6_continuum_fredholm.py --mode full
```

Expected: all commands exit zero; production output retains the open tail-bound
line and ends with `check=passed: continuum Fredholm reduction closed`.

- [ ] **Step 6: Request independent review and close findings**

Review the continuum functional analysis, finite matrix normalization,
Goldstone quotient, conditional bound semantics, and claim boundary. Address
all Critical and Important findings and rerun Step 5.

- [ ] **Step 7: Commit and push**

```bash
git add scripts/check_chapter6_continuum_fredholm.py \
  tests/test_chapter6_continuum_fredholm.py \
  research_log/2026-07-18-chapter6-continuum-fredholm-reduction.md \
  docs/superpowers/plans/2026-07-18-chapter6-continuum-fredholm-reduction.md
git commit -m "research: prove Chapter 6 continuum Fredholm reduction"
git push origin feat/chapter5-annealed-coexistence
```
