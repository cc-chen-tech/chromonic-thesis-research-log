# Chapter 5 WLC Finite-Amplitude Reduction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify an exact finite-cutoff, one-dimensional WLC free-energy profile by constraining the `P2` field and eliminating stable angular modes plus the annealed mass multiplier.

**Architecture:** A focused module wraps the existing WLC phase residual and restores the off-shell field-density Legendre term omitted by its on-shell free-energy ledger.  A damped Newton solve closes `P4,P6,...` and mass at fixed `P2`; continuation then traces the constrained manifold, while scalar bisection recovers complete stationary phases from the remaining `P2` residual.

**Tech Stack:** Python 3, NumPy, pytest, existing Chapter 5 WLC residual, free-energy, phase, and coexistence APIs.

## Global Constraints

- Do not use a polynomial Landau truncation to locate finite-amplitude phases.
- Do not assume `dPhi/da=R_2`; verify only that their zeros coincide.
- Keep the existing full phase and coexistence solvers as independent references.
- A failed continuation point must remain explicit.
- Commit only files owned by this plan.

---

### Task 1: Fixed-Amplitude Stable-Mode Elimination

**Files:**
- Create: `src/chromonic/chapter5_wlc_reduced_free_energy.py`
- Create: `tests/test_chapter5_wlc_reduced_free_energy.py`

**Interfaces:**
- Consumes: `evaluate_chapter5_wlc_phase_residual(...)` and `evaluate_chapter5_wlc_free_energy(...)`.
- Produces: `Chapter5WLCReducedFreeEnergyState`, `Chapter5WLCConstrainedState`, and `solve_chapter5_wlc_constrained_amplitude(...)`.

- [x] **Step 1: Write failing validation and isotropic-closure tests**

```python
def test_constrained_solver_requires_p2_basis():
    basis = even_legendre_wlc_basis(0, 32)
    with pytest.raises(ValueError, match="P2"):
        solve_chapter5_wlc_constrained_amplitude(...)


def test_zero_amplitude_reproduces_isotropic_state():
    result = solve_chapter5_wlc_constrained_amplitude(
        basis=basis,
        lengths=np.arange(1.0, 41.0),
        molecular_density=1.8,
        amplitude=0.0,
        initial_stable_field_coefficients=np.zeros(len(basis.degrees) - 2),
        initial_lambda_effective=1.0,
        beta=1.0,
        stacking_energy=-2.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )
    assert result.converged
    assert result.stable_residual_norm < 1e-9
    assert abs(result.p2_residual) < 1e-9
```

- [x] **Step 2: Run tests and verify import failure**

Run: `PYTHONPATH=src:. pytest tests/test_chapter5_wlc_reduced_free_energy.py -q`

Expected: collection fails because the new module does not exist.

- [x] **Step 3: Implement constrained state evaluation and damped Newton**

The implementation must assemble

```python
field = np.concatenate([[amplitude], stable_fields])
full = evaluate_chapter5_wlc_phase_residual(...)
reduced_residual = np.concatenate(
    [full.field_residuals[1:], [full.relative_mass_residual]]
)
```

and solve only `stable_fields` plus `lambda_effective`.  On convergence,
evaluate the existing free-energy ledger and restore

```python
anisotropic_excluded = excluded_volume_scale * rho**2 * np.dot(
    basis.onsager_eigenvalues[1:], total_modes[1:] ** 2
)
field_coupling = rho * np.dot(field, total_modes[1:])
Phi = on_shell_free_energy + 2 * anisotropic_excluded - field_coupling
```

Then expose `full.field_residuals[0]` as `p2_residual`.

- [x] **Step 4: Add independent nematic-root reproduction test**

Solve a complete ordered phase with `solve_chapter5_wlc_phase(...)`, constrain
its `P2` amplitude, perturb the stable-mode seed, and require agreement in all
field coefficients, multiplier, mean length, order parameter, and free energy
to relative tolerance `1e-7`.

- [x] **Step 5: Run focused and adjacent tests**

Run:

```bash
PYTHONPATH=src:. pytest \
  tests/test_chapter5_wlc_reduced_free_energy.py \
  tests/test_chapter5_wlc.py \
  -q
```

Expected: all tests pass.

- [x] **Step 6: Commit**

```bash
git add src/chromonic/chapter5_wlc_reduced_free_energy.py \
  tests/test_chapter5_wlc_reduced_free_energy.py
git commit -m "feat: eliminate stable WLC modes at fixed amplitude"
```

---

### Task 2: Continuation Profile and Stationary-Point Recovery

**Files:**
- Modify: `src/chromonic/chapter5_wlc_reduced_free_energy.py`
- Modify: `tests/test_chapter5_wlc_reduced_free_energy.py`

**Interfaces:**
- Consumes: `solve_chapter5_wlc_constrained_amplitude(...)`.
- Produces: `Chapter5WLCReducedProfile`, `scan_chapter5_wlc_reduced_profile(...)`, and `find_chapter5_wlc_profile_stationary_points(...)`.

- [x] **Step 1: Write failing continuation tests**

```python
def test_profile_preserves_requested_amplitude_order():
    amplitudes = np.linspace(0.0, -3.0, 31)
    profile = scan_chapter5_wlc_reduced_profile(..., amplitudes=amplitudes)
    assert np.allclose([point.amplitude for point in profile.points], amplitudes)
    assert profile.converged


def test_stationary_root_recovers_full_nematic_phase():
    roots = find_chapter5_wlc_profile_stationary_points(profile, ...)
    ordered = [root for root in roots if root.phase.state.total_order_parameter > 1e-3]
    assert len(ordered) >= 1
    assert ordered[0].phase.max_abs_residual < 1e-8
```

- [x] **Step 2: Implement branch-preserving continuation**

Use each converged point's stable fields and `lambda_effective` as the next
seed.  Return the points reached before the first failure, together with an
explicit `converged` flag and status.

- [x] **Step 3: Implement bracketed scalar root recovery**

For every adjacent converged pair with opposite signs of `p2_residual`, bisect
the amplitude.  At each midpoint, initialize from the nearer endpoint and
re-solve the stable manifold.  Accept only roots whose complete WLC residual
is below tolerance; deduplicate the isotropic endpoint and adjacent brackets.

- [x] **Step 4: Verify free-energy stationarity numerically**

At every interior recovered root, compute centered differences from nearby
constrained points and require

```python
abs((Phi(a+h) - Phi(a-h)) / (2*h)) < 2e-5
```

while separately requiring `abs(R_2)<1e-8`.  Do not compare the derivative's
magnitude directly with `R_2`.

- [x] **Step 5: Run focused and adjacent tests, then commit**

```bash
PYTHONPATH=src:. pytest \
  tests/test_chapter5_wlc_reduced_free_energy.py \
  tests/test_chapter5_wlc.py \
  tests/test_chapter5_wlc_subcritical.py \
  -q
git add src/chromonic/chapter5_wlc_reduced_free_energy.py \
  tests/test_chapter5_wlc_reduced_free_energy.py
git commit -m "feat: trace finite-amplitude WLC free-energy profiles"
```

---

### Task 3: Coexistence Reproduction and Research Ledger

**Files:**
- Create: `scripts/check_chapter5_wlc_reduced_free_energy.py`
- Create: `research_log/2026-07-13-chapter5-wlc-reduced-free-energy.md`
- Modify: `docs/superpowers/plans/2026-07-13-chapter5-wlc-finite-amplitude.md`

**Interfaces:**
- Consumes: reduced-profile APIs and `solve_chapter5_wlc_coexistence(...)`.
- Produces: a deterministic reproduction table and bounded physical claim.

- [x] **Step 1: Add a deterministic reproduction script**

For a moderate finite basis and length cutoff, solve the established I-N
coexistence state.  Re-solve the reduced isotropic point at `rho_I` and the
reduced ordered point at `rho_N`; print and gate:

```text
stable residual
P2 residual
free-energy difference from full phase
order-parameter difference
mean-length difference
physical multiplier difference
pressure difference
```

- [x] **Step 2: Record the mathematical reduction and numerical evidence**

The research log must state that stable-mode elimination is exact only within
the selected finite cutoffs, explain the stationarity check, and preserve the
modal-cutoff convergence blocker.

- [x] **Step 3: Run the checker and focused regression**

```bash
PYTHONPATH=src:. python scripts/check_chapter5_wlc_reduced_free_energy.py
PYTHONPATH=src:. pytest \
  tests/test_chapter5_wlc_reduced_free_energy.py \
  tests/test_chapter5_wlc.py \
  tests/test_chapter5_wlc_subcritical.py \
  -q
```

Expected: checker ends with `check=passed`; all selected tests pass.

- [x] **Step 4: Commit reproduction evidence**

```bash
git add scripts/check_chapter5_wlc_reduced_free_energy.py \
  research_log/2026-07-13-chapter5-wlc-reduced-free-energy.md
git commit -m "research: validate finite-amplitude WLC reduction"
```

- [x] **Step 5: Run full regression and ownership audit**

Run:

```bash
PYTHONPATH=src:. pytest -q -W error::RuntimeWarning
git diff main...HEAD -- \
  src/chromonic/chapter5_residual.py \
  tests/test_chapter5_residual.py
```

Any unrelated existing failure must be reported separately and must not be
fixed by this plan.

- [x] **Step 6: Mark plan evidence complete and commit**

Update this plan with exact command results and commit only this file.

## Final Claim Gate

The allowed conclusion is that the finite-cutoff annealed WLC theory admits a
non-polynomial one-dimensional constrained free-energy representation whose
stationary points reproduce the full phase and coexistence solutions.  This
does not establish infinite-length or infinite-modal convergence.

## Execution Evidence

Completed on 2026-07-13:

```text
reduced-profile reproduction script: check=passed
focused reduced-profile, WLC, and subcritical regression: passed
full repository suite: 497 passed, 1 failed in 1104.05s
```

The sole full-suite failure is the pre-existing
`tests/test_chapter5_residual.py:4989` missing-attribute assertion for
`restart_adjacent_interval_parent_homotopy_constrained_predictor_history`.
The production and test files involved have no `main...HEAD` difference owned
by this finite-amplitude work.
