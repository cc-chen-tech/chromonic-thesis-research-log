# Chapter 5 Semiflexible Gaussian Closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the rigid annealed nematic's non-normalizable long-chain tail with a finite-persistence-length closure derived from one self-consistent Gaussian free energy, then determine whether a cutoff-converged I-N binodal exists.

**Architecture:** Add an independent `chapter5_semiflexible.py` module for the Gaussian nematic ledger, its fixed-density phase root, large-length tail audit, and branch-preserving coexistence continuation. Reuse only the exact annealed isotropic evaluator and one-component molecular lever rule from `chapter5_annealed.py`; keep both the rigid annealed and quenched-polydisperse solvers unchanged as reference calculations.

**Tech Stack:** Python 3, NumPy, existing `chromonic.odf` quadrature/kernel utilities, existing `chromonic.chapter5_annealed` isotropic branch, pytest.

## Global Constraints

- Implement the free energy and Euler equations in `2026-07-10-chapter5-semiflexible-gaussian-design.md`; do not add a fitted tail penalty, osmotic offset, `k_N`, or phase-only correction.
- Use one annealed molecular constraint, `sum_l l rho_l = rho_mol`, and one reaction multiplier, `beta mu_l + beta lambda_1 l = 0`.
- Compute chemical potentials, pressure, alignment stationarity, and tail asymptotics from the same Gaussian free-energy ledger.
- Use log coordinates for every positive unknown: `log rho_l` and `log alpha_l`.
- Treat `persistence_length=np.inf` only as a finite-cutoff Gaussian comparison. Never classify it as an infinite-tail semiflexible solution.
- A finite root is not a converged infinite-length result unless `tau_G < 0`, terminal molecular weight tends to zero, and mean lengths stabilize with increasing `Lmax`.
- Report Gaussian validity separately from solver convergence and tail convergence.
- Keep implementation NumPy-only and run every command with `PYTHONPATH=src:.`.
- Do not modify `chapter5_annealed.py`, `chapter5_binodal.py`, or their existing tests unless an independently reproduced bug makes that unavoidable.
- Do not include the already modified `docs/open-problems.md` in any task commit.

---

### Task 1: Gaussian Asymptotics and One-Free-Energy Ledger

**Files:**
- Create: `src/chromonic/chapter5_semiflexible.py`
- Create: `tests/test_chapter5_semiflexible.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleState:
    lengths: np.ndarray
    aggregate_densities: np.ndarray
    alignment_parameters: np.ndarray
    molecular_density: float
    aggregate_density: float
    mean_length: float
    order_parameters: np.ndarray
    ideal_stacking_free_energy_density: float
    orientational_free_energy_density: float
    flexibility_free_energy_density: float
    excluded_free_energy_density: float
    free_energy_density: float
    aggregate_chemical_potentials: np.ndarray
    osmotic_pressure: float
    alignment_residuals: np.ndarray
    terminal_molecular_weight: float
    minimum_significant_alignment: float
    gaussian_validity_status: str


def gaussian_odf_on_grid(grid: AngularGrid, alpha: float) -> np.ndarray: ...


def evaluate_chapter5_gaussian_semiflexible_free_energy(
    lengths: np.ndarray,
    aggregate_densities: np.ndarray,
    alignment_parameters: np.ndarray,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5GaussianSemiflexibleState: ...
```

- [ ] **Step 1: Write failing direct-quadrature tests for the Gaussian formulas**

Use a fine half-range grid and the existing Onsager kernel to compare the analytic strong-order expressions with direct angular quadrature:

```python
@pytest.mark.parametrize("alpha", [20.0, 50.0, 100.0])
def test_gaussian_entropy_and_order_match_strong_order_asymptotics(alpha):
    grid = axisymmetric_grid(256)
    distribution = gaussian_odf_on_grid(grid, alpha)

    assert orientational_entropy(grid, distribution) == pytest.approx(
        np.log(alpha) - 1.0, rel=0.04
    )
    assert nematic_order_parameter(grid, distribution) == pytest.approx(
        1.0 - 3.0 / alpha, rel=0.04
    )


def test_gaussian_pair_average_matches_direct_onsager_kernel():
    grid = axisymmetric_grid(192)
    kernel = onsager_kernel_matrix(grid, azimuth_points=384)
    alpha_l, alpha_m = 40.0, 75.0
    f_l = gaussian_odf_on_grid(grid, alpha_l)
    f_m = gaussian_odf_on_grid(grid, alpha_m)
    direct = np.dot(grid.weights * f_l, kernel @ f_m)
    asymptotic = np.sqrt(np.pi / 2.0) * np.sqrt(
        1.0 / alpha_l + 1.0 / alpha_m
    )

    assert direct == pytest.approx(asymptotic, rel=0.05)
```

- [ ] **Step 2: Run the tests and verify the missing-module failure**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_semiflexible.py -k "gaussian_entropy or gaussian_pair"
```

Expected: collection fails because `chromonic.chapter5_semiflexible` does not yet exist.

- [ ] **Step 3: Implement normalized Gaussian ODF and the analytic ledger**

Implement the apolar half-range distribution with a stable shifted exponent,

```python
theta = np.arccos(grid.nodes)
distribution = normalize_odf(grid, np.exp(-0.5 * alpha * theta**2))
```

and use

```text
C_G = sqrt(pi/2)
b_lm = C_G sqrt(1/alpha_l + 1/alpha_m)
c_l = l rho_l
```

to evaluate every named free-energy contribution. Implement the exact analytic derivatives

```text
beta mu_l = log rho_l + beta J + log alpha_l - 1
            + l alpha_l/(4 l_p)
            + 2 d sum_m c_m b_lm

beta Pi_N = sum_l rho_l + d sum_lm c_l c_m b_lm

R_alpha,l = sqrt(alpha_l)
            + l alpha_l^(3/2)/(4 l_p)
            - d C_G l sum_m c_m (1 + alpha_l/alpha_m)^(-1/2).
```

Set `1/l_p=0` when `l_p=np.inf`. Reject nonpositive/nonfinite densities, alignments, lengths, or finite persistence lengths.

- [ ] **Step 4: Add derivative-consistency and rigid-limit tests**

```python
def test_semiflexible_chemical_potentials_are_free_energy_derivatives():
    lengths = np.arange(1, 4, dtype=float)
    rho = np.array([0.18, 0.07, 0.025])
    alpha = np.array([18.0, 24.0, 31.0])
    state = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths, rho, alpha, 1.0, 0.7, 0.12, 8.0
    )

    numerical = np.empty_like(rho)
    for index in range(len(rho)):
        step = 1e-6 * rho[index]
        shifted = rho.copy()
        shifted[index] += step
        plus = evaluate_chapter5_gaussian_semiflexible_free_energy(
            lengths, shifted, alpha, 1.0, 0.7, 0.12, 8.0
        )
        numerical[index] = (plus.free_energy_density - state.free_energy_density) / step

    assert np.allclose(numerical, state.aggregate_chemical_potentials, rtol=2e-5)
    assert state.osmotic_pressure == pytest.approx(
        np.dot(rho, state.aggregate_chemical_potentials) - state.free_energy_density,
        rel=1e-12,
    )


def test_alignment_residual_is_the_free_energy_alpha_derivative():
    # Verify df/dalpha_l = rho_l R_alpha,l / alpha_l**(3/2).
    lengths = np.arange(1, 4, dtype=float)
    rho = np.array([0.18, 0.07, 0.025])
    alpha = np.array([18.0, 24.0, 31.0])
    state = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths, rho, alpha, 1.0, 0.7, 0.12, 8.0
    )

    numerical = np.empty_like(alpha)
    for index in range(len(alpha)):
        step = 1e-5 * alpha[index]
        plus_alpha = alpha.copy()
        minus_alpha = alpha.copy()
        plus_alpha[index] += step
        minus_alpha[index] -= step
        plus = evaluate_chapter5_gaussian_semiflexible_free_energy(
            lengths, rho, plus_alpha, 1.0, 0.7, 0.12, 8.0
        )
        minus = evaluate_chapter5_gaussian_semiflexible_free_energy(
            lengths, rho, minus_alpha, 1.0, 0.7, 0.12, 8.0
        )
        numerical[index] = (
            plus.free_energy_density - minus.free_energy_density
        ) / (2.0 * step)

    expected = rho * state.alignment_residuals / alpha**1.5
    assert np.allclose(numerical, expected, rtol=2e-5, atol=1e-10)


def test_flexibility_term_vanishes_in_rigid_gaussian_limit():
    finite = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths, rho, alpha, 1.0, 0.7, 0.12, 20.0
    )
    rigid = evaluate_chapter5_gaussian_semiflexible_free_energy(
        lengths, rho, alpha, 1.0, 0.7, 0.12, np.inf
    )
    assert rigid.flexibility_free_energy_density == 0.0
    assert finite.free_energy_density - rigid.free_energy_density == pytest.approx(
        finite.flexibility_free_energy_density
    )
```

- [ ] **Step 5: Run Task 1 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_semiflexible.py -k "gaussian or derivative or rigid"
git add src/chromonic/chapter5_semiflexible.py tests/test_chapter5_semiflexible.py
git commit -m "feat: add semiflexible Gaussian free energy"
```

---

### Task 2: Closed Fixed-Density Semiflexible Nematic Root

**Files:**
- Modify: `src/chromonic/chapter5_semiflexible.py`
- Modify: `tests/test_chapter5_semiflexible.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleResidual:
    state: Chapter5GaussianSemiflexibleState
    beta_lambda_1: float
    reaction_residuals: np.ndarray
    scaled_alignment_residuals: np.ndarray
    molecular_density_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleRoot:
    result: Chapter5GaussianSemiflexibleResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


def evaluate_chapter5_gaussian_semiflexible_residual(
    lengths: np.ndarray,
    molecular_density: float,
    log_aggregate_densities: np.ndarray,
    log_alignment_parameters: np.ndarray,
    beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5GaussianSemiflexibleResidual: ...


def solve_chapter5_gaussian_semiflexible_phase(
    lengths: np.ndarray,
    molecular_density: float,
    initial_log_aggregate_densities: np.ndarray,
    initial_log_alignment_parameters: np.ndarray,
    initial_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
    finite_difference_step: float = 1e-5,
) -> Chapter5GaussianSemiflexibleRoot: ...
```

- [ ] **Step 1: Write a manufactured-residual test**

For chosen positive `rho_l` and `alpha_l`, compute `mu_l` and `R_alpha,l` from the ledger, choose `beta_lambda_1` from `l=1`, and assert that the residual vector is ordered as

```text
[R_reaction,1...L, R_alpha,1/sqrt(alpha_1)...L, R_mass/rho_mol].
```

The manufactured state need not be a root; the test checks equation assembly, dimensions, and signs.

- [ ] **Step 2: Write a phase-root closure test**

Use `Lmax=3`, finite `l_p`, and a strongly ordered seed. Assert only structural properties:

```python
def test_semiflexible_phase_root_closes_mass_reaction_and_alignment():
    root = solve_chapter5_gaussian_semiflexible_phase(
        lengths=np.arange(1, 4, dtype=float),
        molecular_density=2.0,
        initial_log_aggregate_densities=np.log([0.25, 0.20, 0.45]),
        initial_log_alignment_parameters=np.log([12.0, 18.0, 25.0]),
        initial_beta_lambda_1=-2.0,
        beta=1.0,
        stacking_energy=0.0,
        excluded_volume_scale=1.0,
        persistence_length=10.0,
    )

    assert root.converged
    assert root.result.max_abs_residual < 1e-8
    assert np.all(root.result.state.aggregate_densities > 0.0)
    assert np.all(root.result.state.alignment_parameters > 0.0)
    assert root.result.state.order_parameters.max() > 0.0
```

If this exact density does not possess an ordered stationary point, determine the ordered interval by a small diagnostic continuation and replace only the density/seed with a documented reproducible point. Do not weaken the residual or order assertions.

- [ ] **Step 3: Implement damped Newton in log coordinates**

Assemble `2*Lmax+1` unknowns and equations. Use finite-difference Jacobians, `np.linalg.lstsq`, and backtracking requiring strict residual decrease. Reject candidates before exponentiation when a log would overflow, and reject excluded terms whose density products would become nonfinite.

Use root statuses:

```text
gaussian_phase_converged
gaussian_phase_not_converged
gaussian_ordered_branch_lost
```

The solver may return a nonconverged object, but it must not relabel a nearly isotropic root as an ordered nematic.

- [ ] **Step 4: Add warning-as-error and input-validation tests**

Exercise an intentionally enormous log-density candidate and verify a deterministic `ValueError` without a `RuntimeWarning`. Verify shape mismatches, nonmonotone lengths, and nonpositive persistence length are rejected.

- [ ] **Step 5: Run Task 2 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_semiflexible.py -k "residual or phase_root or overflow" -W error::RuntimeWarning
git add src/chromonic/chapter5_semiflexible.py tests/test_chapter5_semiflexible.py
git commit -m "feat: solve semiflexible Gaussian phase state"
```

---

### Task 3: Infinite-Tail and Gaussian-Validity Diagnostics

**Files:**
- Modify: `src/chromonic/chapter5_semiflexible.py`
- Modify: `tests/test_chapter5_semiflexible.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class Chapter5GaussianTailDiagnostic:
    alpha_infinity: float
    tail_exponent: float
    terminal_molecular_weight: float
    normalizable: bool
    tail_status: str
    gaussian_validity_status: str


def classify_chapter5_gaussian_validity(
    aggregate_densities: np.ndarray,
    lengths: np.ndarray,
    alignment_parameters: np.ndarray,
    molecular_weight_threshold: float = 1e-4,
) -> tuple[float, str]: ...


def diagnose_chapter5_gaussian_semiflexible_tail(
    root: Chapter5GaussianSemiflexibleRoot,
    excluded_volume_scale: float,
    persistence_length: float,
) -> Chapter5GaussianTailDiagnostic: ...
```

- [ ] **Step 1: Write classification boundary tests**

Test significant-support minima immediately below/at `3` and `10`; verify negligible species below the `1e-4` molecular-weight threshold do not change the classification.

- [ ] **Step 2: Write a manufactured `alpha_inf` and `tau_G` test**

Generate a finite-persistence state, evaluate the scalar asymptotic equation at a chosen `alpha_inf`, and choose a compatible `beta_lambda_1`. Verify the diagnostic recovers the positive scalar root and computes

```text
tau_G = -beta lambda_1
        - alpha_inf/(4 l_p)
        - 2 d C_G sum_m c_m sqrt(1/alpha_inf + 1/alpha_m).
```

Add separate cases for `tau_G<0` and `tau_G>=0`.

- [ ] **Step 3: Implement a bracketed scalar solve and distinct statuses**

Solve the monotone `alpha_inf` equation in `log alpha_inf` with geometric bracketing and bisection. Return:

```text
gaussian_tail_normalizable
gaussian_tail_non_normalizable
gaussian_rigid_tail_undefined
```

Do not reuse the largest finite-cutoff `alpha_l` as `alpha_inf`; it may only be a bracketing seed.

- [ ] **Step 4: Verify finite flexibility changes the asymptotic mechanism**

At fixed finite-cutoff state, test that the explicit `alpha_inf/(4 l_p)` contribution is positive and absent in the rigid comparison. Do not assert normalizability from this sign alone; the full `tau_G` controls the conclusion.

- [ ] **Step 5: Run Task 3 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_semiflexible.py -k "validity or alpha_infinity or tail"
git add src/chromonic/chapter5_semiflexible.py tests/test_chapter5_semiflexible.py
git commit -m "feat: diagnose semiflexible Gaussian tail"
```

---

### Task 4: Branch-Preserving Annealed I-N Coexistence

**Files:**
- Modify: `src/chromonic/chapter5_semiflexible.py`
- Modify: `tests/test_chapter5_semiflexible.py`

**Interfaces:**

```python
@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleCoexistenceResidual:
    isotropic: Chapter5AnnealedIsotropicState
    nematic: Chapter5GaussianSemiflexibleRoot
    isotropic_molecular_density: float
    nematic_molecular_density: float
    multiplier_residual: float
    pressure_residual: float
    residual_vector: np.ndarray
    max_abs_residual: float
    tail: Chapter5GaussianTailDiagnostic


@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleCoexistenceRoot:
    result: Chapter5GaussianSemiflexibleCoexistenceResidual
    residual_norm_history: tuple[float, ...]
    step_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    status: str


def solve_chapter5_gaussian_semiflexible_coexistence(
    lengths: np.ndarray,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    initial_log_nematic_densities: np.ndarray,
    initial_log_alignment_parameters: np.ndarray,
    initial_beta_lambda_1: float,
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    persistence_length: float,
    phase_tolerance: float = 1e-8,
    coexistence_tolerance: float = 1e-6,
    phase_max_iterations: int = 50,
    coexistence_max_iterations: int = 30,
    finite_difference_step: float = 1e-5,
) -> Chapter5GaussianSemiflexibleCoexistenceRoot: ...
```

- [ ] **Step 1: Write an exact isotropic-elimination test**

At a converged finite-persistence nematic trial density, solve the scalar monotone equation

```text
lambda_I(rho_I) = lambda_N(rho_N)
```

and assert the multiplier residual is below tolerance before pressure root finding. This isolates multiplier elimination from the outer branch algorithm.

- [ ] **Step 2: Write a nontrivial coexistence closure test**

Use `Lmax=3` or `4` and a finite `l_p` point discovered by ordered-branch continuation. Require:

```python
assert root.converged
assert root.result.isotropic_molecular_density < root.result.nematic_molecular_density
assert abs(root.result.multiplier_residual) < 1e-6
assert abs(root.result.pressure_residual) < 1e-6
assert root.result.nematic.result.state.order_parameters.max() > 0.1
assert root.result.nematic.result.max_abs_residual < 1e-7
```

Record the chosen seed in the test comment and later research log; do not hard-code an expected coexistence density until independent refinement exists.

- [ ] **Step 3: Implement one-dimensional pressure root with branch continuation**

For each trial `rho_N`:

1. solve the Gaussian nematic phase using the previous ordered root as seed;
2. solve the isotropic multiplier equality by bisection in `log rho_I` using `evaluate_chapter5_annealed_isotropic_state`;
3. evaluate `Pi_I-Pi_N`;
4. scan geometrically in `rho_N` until an ordered sign-changing bracket is found;
5. bisect in log density, always seeding from the nearest ordered endpoint.

Use final statuses from the design:

```text
gaussian_coexistence_not_converged
gaussian_ordered_branch_lost
gaussian_tail_non_normalizable
gaussian_marginal_requires_wlc_check
gaussian_invalid_requires_wlc_scft
gaussian_semiflexible_binodal_converged
```

`converged` means the finite-cutoff thermodynamic root closed. The status separately states whether the tail and Gaussian validity permit a stronger physical claim.

- [ ] **Step 4: Test the one-component molecular lever rule**

Expose either a small wrapper or reuse `chapter5_annealed_nematic_fraction`. Assert values at both coexistence endpoints and midpoint, and reject parent densities outside the tie line.

- [ ] **Step 5: Run Task 4 tests and commit**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_semiflexible.py -k "isotropic_elimination or coexistence or lever_rule" -W error::RuntimeWarning
git add src/chromonic/chapter5_semiflexible.py tests/test_chapter5_semiflexible.py
git commit -m "feat: solve semiflexible Gaussian coexistence"
```

---

### Task 5: Cutoff/Persistence Continuation and Reproducible Verdict

**Files:**
- Modify: `src/chromonic/chapter5_semiflexible.py`
- Modify: `tests/test_chapter5_semiflexible.py`
- Create: `scripts/check_chapter5_semiflexible_gaussian.py`
- Create: `research_log/2026-07-10-chapter5-semiflexible-gaussian.md`

**Interfaces:**

```python
@dataclass(frozen=True)
class Chapter5GaussianSemiflexibleCutoffPoint:
    persistence_length: float
    length_cutoff: int
    root: Chapter5GaussianSemiflexibleCoexistenceRoot
    isotropic_mean_length: float
    nematic_mean_length: float
    terminal_molecular_weight: float


@dataclass(frozen=True)
class Chapter5GaussianSemiflexiblePersistenceScan:
    points: tuple[Chapter5GaussianSemiflexibleCutoffPoint, ...]
    persistence_lengths: tuple[float, ...]
    length_cutoffs: tuple[int, ...]
    converged: bool
    status: str


def diagnose_chapter5_gaussian_semiflexible_cutoff(
    persistence_length: float,
    length_cutoffs: tuple[int, ...],
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    **solver_options: float | int,
) -> tuple[Chapter5GaussianSemiflexibleCutoffPoint, ...]: ...


def scan_chapter5_gaussian_semiflexible_persistence(
    persistence_lengths: tuple[float, ...],
    length_cutoffs: tuple[int, ...],
    beta: float,
    stacking_energy: float,
    excluded_volume_scale: float,
    initial_isotropic_molecular_density: float,
    initial_nematic_molecular_density: float,
    **solver_options: float | int,
) -> Chapter5GaussianSemiflexiblePersistenceScan: ...
```

- [ ] **Step 1: Write a small continuation test**

Use two adjacent cutoffs and one finite persistence length. Assert that both roots remain ordered, every stored density is positive, the terminal weight and `tau_G` are finite, and continuation returns points in requested order. Do not require monotonic densities or mean lengths unless the derived scan actually establishes them.

- [ ] **Step 2: Implement cutoff seed extension**

When increasing `Lmax`, retain solved entries and extrapolate new `log rho_l` from the last finite log-density slope. Seed new `log alpha_l` toward `log alpha_inf`. Across persistence lengths, reuse the closest converged cutoff point and re-solve all stationarity equations; never copy a root without re-minimization.

- [ ] **Step 3: Implement convergence classification**

For the last two or three cutoffs, report relative changes in `rho_I`, `rho_N`, `<l>_I`, and `<l>_N`, plus absolute terminal molecular weight and `tau_G`. Use explicit configurable thresholds in the diagnostic function; the default infinite-length verdict requires:

```text
tau_G < 0,
terminal molecular weight < 1e-4,
relative mean-length and coexistence-density changes < 1e-3,
finite-root residuals < coexistence tolerance,
Gaussian validity not invalid.
```

If the Gaussian support is marginal, preserve `gaussian_marginal_requires_wlc_check` even when the thermodynamic and cutoff tests pass.

- [ ] **Step 4: Add the full scan script**

Run

```text
l_p = 3, 5, 10, 30, 100, infinity
Lmax = 10, 20, 40, 80
```

and print one machine-readable row per point containing:

```text
l_p Lmax rho_I rho_N mean_I mean_N
alpha_min alpha_inf tau_G terminal_weight
max_phase_residual multiplier_residual pressure_residual
gaussian_status tail_status root_status
```

The script must exit nonzero only for numerical/thermodynamic failures. A physically meaningful `marginal`, `invalid`, or `tail_non_normalizable` result is a successful diagnostic and must be printed rather than hidden as an exception.

- [ ] **Step 5: Run focused and regression verification**

```bash
PYTHONPATH=src:. pytest -q tests/test_chapter5_semiflexible.py -W error::RuntimeWarning
PYTHONPATH=src:. pytest -q tests/test_chapter5_annealed.py tests/test_chapter5_binodal.py -W error::RuntimeWarning
PYTHONPATH=src:. python -W error scripts/check_chapter5_semiflexible_gaussian.py
```

If the full `Lmax=80` scan is too slow for the ordinary test gate, keep it in the reproduction script and test a reduced deterministic scan in pytest.

- [ ] **Step 6: Write the research log from generated output**

The log must include:

1. the exact Gaussian free energy and derivative identities;
2. the persistence/cutoff table generated by the script;
3. residual and warning-as-error verification;
4. whether `tau_G` is negative and stable under cutoff refinement;
5. whether terminal weight and mean lengths converge;
6. Gaussian validity on significant support;
7. a bounded verdict: converged Gaussian binodal, asymptotic-tail evidence only, or WLC-SCFT required.

Do not write “finite persistence length solves Chapter 5” unless all tail, cutoff, thermodynamic, and validity gates pass.

- [ ] **Step 7: Run the full suite and classify unrelated failures**

```bash
PYTHONPATH=src:. pytest -q -W error::RuntimeWarning
```

Compare any failure against `git diff main -- <file>` before attributing it to this feature. The currently known unrelated `chapter5_residual` missing-history-attribute failure must remain reported separately if still present.

- [ ] **Step 8: Commit only owned artifacts**

```bash
git add \
  src/chromonic/chapter5_semiflexible.py \
  tests/test_chapter5_semiflexible.py \
  scripts/check_chapter5_semiflexible_gaussian.py \
  research_log/2026-07-10-chapter5-semiflexible-gaussian.md
git diff --cached --check
git commit -m "feat: diagnose semiflexible Chapter 5 binodal"
```

## Final Claim Gate

Before reporting completion, distinguish these outcomes:

```text
Finite root only:
    reaction/alignment/mass and coexistence residuals close.

Tail regularized:
    finite root plus tau_G < 0.

Cutoff-converged Gaussian binodal:
    tail regularized plus stable densities/mean lengths and vanishing terminal weight.

Quantitatively credible Chapter 5 closure:
    cutoff-converged binodal plus gaussian_strong_order_valid.

WLC upgrade required:
    significant support is marginal or invalid, even if the tail is regularized.
```

Only the fourth outcome supports a quantitative semiflexible Gaussian solution. The first three are still substantive theoretical progress but retain the stated approximation boundary.
