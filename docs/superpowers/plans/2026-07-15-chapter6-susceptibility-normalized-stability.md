# Chapter 6 Susceptibility-Normalized Stability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a response-weighted full-sphere stability certificate and a high-degree terminal-mode continuation that distinguish compact WLC response from a physical Chapter 6 instability.

**Architecture:** Preserve the existing raw reduced-Hessian certificate as the finite-coordinate sign check. Build the generalized operator from `S=-sym(dm/dh)`, quotient the rotational orbit in the whitened susceptibility metric, and use a separate two-direction terminal evaluator for degrees where a complete dense Hessian is too costly. The production checker joins full spectra through degree 12 with terminal continuation through degree 20 and fails closed at every phase, response, symmetry, sign, and refinement gate.

**Tech Stack:** Python 3, NumPy dense symmetric eigensolvers, SciPy-backed repository solvers, pytest, existing `chromonic.chapter5_wlc_infinite` and `chromonic.chapter6_spherical_wlc` APIs.

## Global Constraints

- Keep the existing raw Hessian and axisymmetric-stability APIs unchanged.
- Define `A=dm/dh`, `S=-0.5*(A+A.T)`, and solve `H v = kappa S v` through symmetric whitening.
- Remove exactly the two analytic rotational tangents in the `S` metric; never remove eigenvalues by sorted position alone.
- Require `S` to be symmetric positive definite and preserve adversarial negative physical modes.
- Evaluate complete generalized spectra only at degrees 4, 8, and 12.
- Evaluate signed terminal directions at degrees 4, 8, 12, 16, and 20 with centered steps `2e-4` and `1e-4`.
- Use full-sphere quadratures `(40,128)` at degree 16 and `(48,160)` at degree 20.
- Fail closed if a high-degree solve, phase gate, tail gate, response gate, pair gate, or step-refinement gate fails.
- The claim is a finite-modal certificate through degree 12 and a terminal-mode mechanism through degree 20, not an infinite-dimensional coercivity theorem.
- Do not stage, modify, or revert unrelated exploratory files already present in the dirty worktree.

---

### Task 1: Susceptibility-Normalized Full-Spectrum Certificate

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Create: `tests/test_chapter6_spherical_wlc_generalized_stability.py`

**Interfaces:**
- Consumes: `Chapter6SphericalWLCAxisymmetricStability`, including `reduced_hessian.segment_response`, `reduced_hessian.reduced_hessian`, and `goldstone_tangents`.
- Produces: `Chapter6SphericalWLCGeneralizedStability` and `evaluate_chapter6_spherical_wlc_generalized_stability(stability, susceptibility_tolerance=1e-10, reconstruction_tolerance=2e-8, curvature_tolerance=0.0)`.
- The result records `susceptibility_metric`, its eigenvalues/condition number/symmetry defect, `whitened_hessian`, physical generalized eigenvalues, generalized Goldstone curvatures/residuals/subspace overlap, reconstruction errors, minimum physical curvature, `locally_stable`, and `status`.

- [x] **Step 1: Write failing generalized-certificate tests**

Add module-scoped degree-4 source and tests that assert:

```python
result = evaluate_chapter6_spherical_wlc_generalized_stability(stability)
assert np.min(result.susceptibility_eigenvalues) > 0.0
assert result.susceptibility_symmetry_error < 1e-6
assert result.susceptibility_reconstruction_error < 2e-12
assert result.generalized_reconstruction_error < 2e-10
assert result.generalized_goldstone_subspace_overlap > 1.0 - 5e-7
assert result.minimum_physical_curvature > 1.0
assert result.locally_stable
assert not result.whitened_hessian.flags.writeable
```

Also test invalid input/tolerance, a non-positive susceptibility eigenvalue, and an adversarial Hessian with two exact tangent zero modes plus one negative orthogonal mode; the last case must return `locally_stable=False` with a negative minimum rather than discarding that mode.

- [x] **Step 2: Run the focused tests and verify the API is absent**

Run: `python -m pytest -q tests/test_chapter6_spherical_wlc_generalized_stability.py -k generalized`

Expected: collection fails because the dataclass and evaluator cannot yet be imported.

- [x] **Step 3: Implement the generalized dataclass and whitening evaluator**

In `src/chromonic/chapter6_spherical_wlc.py`:

```python
@dataclass(frozen=True)
class Chapter6SphericalWLCGeneralizedStability:
    source: Chapter6SphericalWLCAxisymmetricStability
    susceptibility_metric: np.ndarray
    susceptibility_eigenvalues: np.ndarray
    susceptibility_condition_number: float
    susceptibility_symmetry_error: float
    susceptibility_reconstruction_error: float
    whitened_hessian: np.ndarray
    physical_generalized_eigenvalues: np.ndarray
    generalized_goldstone_curvatures: np.ndarray
    generalized_goldstone_residuals: np.ndarray
    generalized_goldstone_subspace_overlap: float
    generalized_reconstruction_error: float
    minimum_physical_curvature: float
    susceptibility_tolerance: float
    reconstruction_tolerance: float
    curvature_tolerance: float
    locally_stable: bool
    status: str
```

The evaluator must symmetrize the response, diagonalize `S`, reject eigenvalues at or below `susceptibility_tolerance`, construct `S_half` and `S_inverse_half`, and form

```python
whitened = _symmetrize(S_inverse_half @ hessian @ S_inverse_half)
mapped_tangents = S_half @ stability.goldstone_tangents.T
tangent_basis = np.linalg.qr(mapped_tangents, mode="complete")[0]
physical_basis = tangent_basis[:, 2:]
physical = _symmetrize(physical_basis.T @ whitened @ physical_basis)
```

Compute tangent Rayleigh curvatures/residuals, overlap with the two smallest-absolute whitened eigenvectors, reconstruction errors for `S` and `H=S_half @ whitened @ S_half`, and immutable output arrays. `locally_stable` requires the source raw certificate to be locally stable, all reconstruction/Goldstone gates to close, and the physical generalized minimum to exceed `-curvature_tolerance`.

- [x] **Step 4: Run focused and existing raw-certificate tests**

Run: `python -m pytest -q tests/test_chapter6_spherical_wlc_generalized_stability.py tests/test_chapter6_spherical_wlc_axisymmetric_stability.py`

Expected: all selected tests pass and existing raw certificate values remain unchanged.

- [x] **Step 5: Commit the certificate**

```bash
git add src/chromonic/chapter6_spherical_wlc.py tests/test_chapter6_spherical_wlc_generalized_stability.py
git commit -m "feat: add susceptibility-normalized WLC stability"
```

### Task 2: Signed Terminal-Mode Directional Evaluator

**Files:**
- Modify: `src/chromonic/chapter6_spherical_wlc.py`
- Modify: `tests/test_chapter6_spherical_wlc_generalized_stability.py`

**Interfaces:**
- Consumes: a stationary ordered axisymmetric `Chapter6SphericalWLCPhaseResidual` and existing `evaluate_chapter6_spherical_wlc_reduced_state` activity elimination.
- Produces: `Chapter6SphericalWLCTerminalCurvature` and `evaluate_chapter6_spherical_wlc_terminal_curvature(residual, perturbation_size=2e-4)`.
- Arrays are ordered by signed terminal orders `(-L,+L)` and record coordinate indices, segment responses `a_L`, residual responses `b_L`, raw curvatures `H_L=-M_N a_L b_L`, normalized curvatures `kappa_L=H_L/(-a_L)`, density ratios `kappa_L/M_N`, and signed-pair errors.

- [x] **Step 1: Add failing terminal-direction tests**

For the same degree-4 stationary source, compare each directional result to the matching diagonal entries of the complete response/Jacobian/Hessian:

```python
terminal = evaluate_chapter6_spherical_wlc_terminal_curvature(source, 2e-4)
assert terminal.signed_orders == (-4, 4)
assert np.allclose(terminal.segment_responses, np.diag(full.segment_response)[indices], atol=2e-10)
assert np.allclose(terminal.residual_responses, np.diag(full.residual_jacobian)[indices], atol=2e-10)
assert np.allclose(terminal.raw_curvatures, np.diag(full.reduced_hessian)[indices], atol=2e-10)
assert np.all(terminal.segment_responses < 0.0)
assert np.all(terminal.raw_curvatures > 0.0)
assert np.allclose(terminal.normalized_curvatures / source.state.target_molecular_density, 1.0, atol=0.03)
```

Add centered-step agreement, signed-pair agreement, immutable arrays, wrong type, isotropic source, rotated source, odd maximum degree, and non-closing perturbed activity tests.

- [x] **Step 2: Run the terminal subset and verify it fails before implementation**

Run: `python -m pytest -q tests/test_chapter6_spherical_wlc_generalized_stability.py -k terminal`

Expected: collection or execution fails because the terminal API is absent.

- [x] **Step 3: Implement the terminal dataclass and two-direction evaluation**

Validate a stationary ordered axisymmetric source, identify exactly one field coordinate in each of the `m=-L` and `m=+L` blocks, and reconstruct the reduced-state arguments from the source exactly as the full Hessian evaluator does. For each coordinate, evaluate centered `+/-perturbation_size` states, require both activity solves to close, and calculate:

```python
a_l = (m_plus[index] - m_minus[index]) / (2.0 * step)
b_l = (r_plus[index] - r_minus[index]) / (2.0 * step)
h_l = -molecular_density * a_l * b_l
kappa_l = h_l / (-a_l)
ratio_l = kappa_l / molecular_density
```

Reject nonfinite or zero `a_l`. Record, but do not silently repair, sign or pair failures. Freeze every result array.

- [x] **Step 4: Run terminal, generalized, and raw stability tests**

Run: `python -m pytest -q tests/test_chapter6_spherical_wlc_generalized_stability.py tests/test_chapter6_spherical_wlc_axisymmetric_stability.py`

Expected: all tests pass.

- [x] **Step 5: Commit the terminal evaluator**

```bash
git add src/chromonic/chapter6_spherical_wlc.py tests/test_chapter6_spherical_wlc_generalized_stability.py
git commit -m "feat: track terminal WLC curvature modes"
```

### Task 3: Degree-20 Continuation and Fail-Closed Checker

**Files:**
- Modify: `scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py`
- Create: `scripts/check_chapter6_spherical_wlc_generalized_stability.py`
- Modify: `tests/test_chapter6_spherical_wlc_generalized_stability.py`

**Interfaces:**
- Produces from the existing checker: `_solve_authoritative_source(config, initial_field_coefficients=None)`, returning the converged axisymmetric coexistence result, its embedded full-sphere residual, and the full-sphere coexistence residual. Existing `_evaluate_authoritative_row` delegates to it without changing CLI output.
- Produces in the new checker: immutable refinement configs/rows, `FULL_SPECTRUM_DEGREES=(4,8,12)`, `TERMINAL_DEGREES=(4,8,12,16,20)`, and `main(argv=None, row_evaluator=...) -> int`.
- Degree 16 uses `(40,128)` and degree 20 uses `(48,160)`; each initial axial field is the previous converged field padded with zeros.

- [x] **Step 1: Add failing checker-contract tests**

Use injected fake row evaluators so unit tests remain fast. Assert that full mode visits degrees `(4,8,12,16,20)`, requests full generalized spectra only for `(4,8,12)`, requests both terminal steps at every degree, and returns nonzero when any one of these is false:

```python
row.closed is False
row.susceptibility_positive is False
row.minimum_physical_curvature <= 0.0
row.terminal_pair_error > 5e-6
row.terminal_step_difference > 5e-4
row.tail_enrichment_exponent <= 0.0
row.density_ratio_min <= 0.0
```

Also verify `--mode smoke` evaluates only degree 4 and that the existing raw checker still emits its prior columns/status.

- [x] **Step 2: Run checker tests and verify the new module is absent**

Run: `python -m pytest -q tests/test_chapter6_spherical_wlc_generalized_stability.py -k checker`

Expected: collection fails because the new checker cannot yet be imported.

- [x] **Step 3: Extract the authoritative source solver without changing results**

Move the solve/embed/coexistence portion of `_evaluate_authoritative_row` into `_solve_authoritative_source`. Accept an optional axial field, require its shape to equal `maximum_degree//2`, and return the converged axial result plus embedded full residual and coexistence. Keep existing degree 4/8/12 reference seeds as fallback. Run:

`python -m pytest -q tests/test_chapter6_spherical_wlc_axisymmetric_stability.py`

Expected: all existing checker and numerical tests pass with unchanged values.

- [x] **Step 4: Implement the generalized checker schedule and row gates**

For degree 4/8/12, compute raw stability at both steps and the generalized certificate at the coarse step. For every degree, compute terminal responses at both steps. Continue degrees 16 and 20 from the previous axial field; do not reuse a failed source. Record:

```text
L, quadrature, M_I, M_N, S2, tail_delta,
min_eig(S), cond(S), min_kappa_physical,
-a_L, H_L, kappa_L, kappa_L/M_N,
signed-pair errors, step errors, L^2 H_L, -L^2 a_L, status.
```

Require positive terminal response-normalized curvature, paired agreement below `5e-6`, terminal step difference below `5e-4`, full directional-vs-dense agreement below `5e-6` where a dense certificate exists, positive tail enrichment, normalizable tails, and every existing phase/coexistence gate. Print explicit `not_converged` status and return `1` for any failed row.

- [x] **Step 5: Run checker tests, smoke mode, and production full mode**

Run:

```bash
python -m pytest -q tests/test_chapter6_spherical_wlc_generalized_stability.py tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
PYTHONPATH=src python scripts/check_chapter6_spherical_wlc_generalized_stability.py --mode smoke
PYTHONPATH=src python scripts/check_chapter6_spherical_wlc_generalized_stability.py --mode full
```

Expected: tests and smoke pass. Full mode must either pass all five degrees or exit nonzero with the first failed physical/numerical gate printed; a degree-16/20 failure cannot be reported as lower-degree closure.

- [x] **Step 6: Commit the checker**

```bash
git add scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py scripts/check_chapter6_spherical_wlc_generalized_stability.py tests/test_chapter6_spherical_wlc_generalized_stability.py
git commit -m "research: extend WLC stability to terminal degree 20"
```

### Task 4: Research Claim Ledger, Regression, and Publication

**Files:**
- Create: `research_log/2026-07-15-chapter6-wlc-generalized-stability.md`
- Modify only if generated evidence requires it: `docs/open-problems.md`

**Interfaces:**
- Consumes: exact production checker output and committed APIs from Tasks 1–3.
- Produces: reviewer-facing equations, numerical table, pass/fail ledger, and an explicit claim boundary tied to reproducible commands and commit SHAs.

- [ ] **Step 1: Write the research log from measured output**

Include equations `S=-sym(dm/dh)`, `H v=kappa S v`, the susceptibility-metric Goldstone quotient, and `H_L=-M_N a_L b_L`, `kappa_L=M_N b_L`. Tabulate all measured degrees and both steps. Separate three statement classes under explicit headings:

```text
Established by finite-modal computation
Numerically supported terminal asymptotics
Not established
```

The final section must state that this work does not prove uniform continuum coercivity, global absence of disconnected biaxial phases, or material-specific chromonic behavior.

- [ ] **Step 2: Run focused and repository regressions**

Run:

```bash
python -m pytest -q tests/test_chapter6_spherical_wlc_generalized_stability.py tests/test_chapter6_spherical_wlc_axisymmetric_stability.py tests/test_chapter5_wlc_infinite_rigid.py
PYTHONPATH=src python scripts/check_chapter6_spherical_wlc_generalized_stability.py --mode full
PYTHONPATH=src python scripts/build_chapter5_minimal_paper.py --check
```

Expected: all tests/checkers pass. If the full high-degree checker fails, document the failed degree and gate as a negative result and do not claim terminal closure through degree 20.

- [ ] **Step 3: Review the exact scoped diff and claim/evidence consistency**

Run:

```bash
git diff --check
git diff -- src/chromonic/chapter6_spherical_wlc.py scripts/check_chapter6_spherical_wlc_axisymmetric_stability.py scripts/check_chapter6_spherical_wlc_generalized_stability.py tests/test_chapter6_spherical_wlc_generalized_stability.py research_log/2026-07-15-chapter6-wlc-generalized-stability.md
rg -n "uniform|continuum|proved|stable|degree 20|not established" research_log/2026-07-15-chapter6-wlc-generalized-stability.md
```

Expected: no whitespace errors, no unrelated files in the scoped diff, and every strong claim is paired with a numerical or analytic gate.

- [ ] **Step 4: Commit only the research ledger and any justified open-problem update**

```bash
git add research_log/2026-07-15-chapter6-wlc-generalized-stability.md
git commit -m "research: record susceptibility-normalized WLC stability"
```

If `docs/open-problems.md` was changed solely to reflect the verified result, stage it explicitly in the same commit; otherwise leave the user's pre-existing modification untouched.

- [ ] **Step 5: Push the scoped commits and verify the remote branch**

```bash
git push origin feat/chapter5-annealed-coexistence
git rev-parse HEAD
git ls-remote origin refs/heads/feat/chapter5-annealed-coexistence
```

Expected: local and remote SHAs match. Report remaining dirty files separately as pre-existing exploration, not as part of this Chapter 6 result.
