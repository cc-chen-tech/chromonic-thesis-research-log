# Research Design

## Objective

Extend the Chapter 1-6 chromonic liquid crystal theory from Lu's 2019 thesis into
a reproducible computational framework.

The first milestone is not a complete new theory. The first milestone is to make
the existing thesis equations executable and testable.

## Approach

Use a layered model:

```text
Layer 0: Chapter 3 isotropic stacking-only model
Layer 1: isotropic model with translation and rotation terms
Layer 2: single-phase Onsager nematic ODF solver
Layer 3: I-N coexistence and length fractionation
Layer 4: Parsons-Lee finite-density correction
Layer 5: solvent/counterion/crowding effective parameters
```

Each layer must preserve the invariants from the previous layer.

## Numerical Strategy

### Length grid

Use a finite aggregate-length cutoff:

```text
l = 1, 2, ..., Lmax
```

Increase `Lmax` until average length and free energy are stable.

### Angular grid

For the first nematic solver, use an axisymmetric angular grid:

```text
mu = cos(theta) in [0, 1]
```

Later, compare with Legendre expansions.

### Constraints

Always enforce:

```text
sum_l l n_l = N
integral f_l(theta) dOmega = 1
n_l >= 0
f_l(theta) >= 0
```

### Solver sequence

1. Given parameters, solve `lambda_1`.
2. Compute provisional `n_l`.
3. Iterate ODFs `f_l(theta)` under the chosen interaction term.
4. Recompute `n_l` and free energy.
5. Stop when free energy and order parameters converge.

## Verification

Layer 0 checks:

- The stacking-only constraint residual is near zero.
- `sum_l l n_l = N`.
- Average length increases with stacking energy `J`.
- In the large-cutoff limit, average length approaches `1 + exp(beta J)`.
- The translation-energy Chapter 3.2 constraint is near zero:
  `theta beta^(-3/2) exp(-beta J) sum_l l^(3/2) exp(-beta lambda l) = 1`.
- In the translation-energy model, average length increases with `J` and
  decreases with the reduced translational prefactor `theta`.
- The rotation-energy Chapter 3.3 constraint is near zero:
  `theta beta^(-3) exp(-beta J) [exp(-beta lambda) + gamma sum_{l>=2}
  l^3(l-1)^2 exp(-beta lambda l)] = 1`.
- In the baseline rotation-energy model, average length increases with `J`.
  The effect of `gamma` must be interpreted together with the self-consistent
  shift in `lambda_1`; for the baseline parameters used in tests, increasing
  `gamma` decreases average length.
- The reduced-free-energy derivative identities from Eq. 3.112-3.114 are
  checked numerically with central differences on `beta lambda_1`.

Later checks:

- For Chapter 4, finite bordered-Hessian leading principal minors from order 3
  onward should be negative for the one-constraint minimum criterion across the
  stack-only, translation, and rotation isotropic baselines.
- The unbordered free-energy Hessian should be positive on the tangent space
  `sum_l l delta n_l = 0`.
- ODF quadrature preserves `integral f(mu) dmu = 1` on `mu in [0, 1]`.
- Isotropic ODF gives nematic order parameter near zero.
- A Boltzmann-style aligned ODF gives positive nematic order and finite
  orientational entropy.
- The axisymmetric Onsager kernel sends the isotropic ODF to the constant field
  `pi / 4` and is weighted self-adjoint under the quadrature inner product.
- A damped one-species Onsager natural-iteration step preserves ODF
  normalization and does not increase the tested discretized free energy.
- The one-species Onsager ODF solver records free-energy, residual, and
  order-parameter histories and reaches the tested fixed-point tolerance.
- Chapter 3 aggregate counts can be converted to molecular length weights
  `w_l = l n_l / sum_j j n_j` for length-dependent ODF updates.
- A first length-dependent Onsager update normalizes every `f_l(mu)` and gives
  stronger ordering for longer rods in the tested baseline.
- The length-dependent Onsager ODF solver records residual and `S_l` histories
  and reaches the tested fixed-point tolerance for fixed Chapter 3 `n_l`.
- Converged length-dependent ODFs can be converted into orientational partition
  factors `log Z_l` and fed into a modified finite-cutoff `lambda_1` equation.
- The first coupled Chapter 5 fixed point alternates between length-dependent
  ODF convergence and orientational partition-factor updates until both the
  molecular length weights and inner ODF residual are below tolerance.
- Reduced phase diagnostics report aggregate chemical potentials, osmotic
  pressure, and the mass-constrained stationarity residual
  `mu_l + beta lambda_1 l = constant`; these are the first residual pieces for
  a later I-N coexistence root solve.
- Pressure-matched residuals separate the trivial ideal-density pressure scale
  from the remaining length-dependent chemical-potential mismatch.
- Low-order length projections compress pressure-matched `delta_mu_l` into
  finite-dimensional targets such as constant and linear-in-length residuals
  before attempting a full binodal solve.
- Control scans track how low-order residual coefficients move under candidate
  root-solve parameters; a useful control direction should move the target
  coefficient toward zero in a physically admissible range.
- Effective-parameter scans should record both direction and scale: a parameter
  may move the residual in the right direction but still require an implausible
  extrapolation before it can be used alone for coexistence closure.
- Explicit length-dependent corrections can be tested as post-hoc log-factor
  biases before adding a full solvent/crowding model; these scans identify the
  shape and scale of the missing term.
- External length-dependent log factors should also be tested inside the
  coupled Chapter 5 fixed point, because nonlinear corrections change the
  length distribution and ODF weights rather than only the diagnostic residual.
- Any fitted effective-parameter zero should be re-evaluated by a fresh coupled
  fixed-point solve before treating the fitted value as a viable closure target.
- The first Parsons-Lee finite-density scaffold maps the excess scale
  `G(phi) - 1` onto the already tested nonlinear length correction; this is a
  bridge toward a full excluded-volume free-energy term, not yet the full term.
- The true multiplicative Parsons-Lee excluded-volume scale must be tracked
  separately from nonlinear length-dependent corrections; by itself it behaves
  like an effective concentration increase and is not guaranteed to reduce the
  low-order coexistence residual.
- Length-dependent aggregate corrections should separate affine gauge pieces
  from real nonlinear curvature; constant and linear terms can be absorbed by
  pressure or `lambda_1`-like shifts, while strong gauge-free curvature can
  destabilize the aggregate-length distribution if extrapolated too far.
- Bounded gauge-free curvature scans should report both residual improvement
  and average-length distortion; reducing the residual without preserving a
  plausible aggregate-length distribution is not a valid closure.
- Simple superposition of positive Parsons-Lee scaling and bounded gauge-free
  curvature does not currently close the residual; the next correction must
  change the aggregate length free-energy shape through a calibrated physical
  mechanism, not only by increasing excluded-volume strength.
- Saturating finite-length or screened-interaction shapes should be tested as
  stable physical components, but their residual impact must be compared
  against bounded power-law curvature and recorded when too weak by themselves.
- Combining bounded curvature with saturating length-scale corrections must be
  constrained by aggregate-length diagnostics; lower residuals that collapse
  the nematic average length are not viable calibration targets.
- Calibration scans should report the residual target and the aggregate-length
  target together; without an external length observable, the preferred
  correction basis is not unique.
- Target-length maps should be used before fitting a physical correction:
  different observed average aggregate lengths select different effective
  mechanisms even on the same residual objective.
- Aggregate-length observables should enter through a small auditable CSV
  schema before calibration; scenario rows must be labeled as scenarios and not
  confused with literature measurements.
- Literature sources that do not directly report an average aggregate length
  should be tracked separately as candidate sources until a numeric target is
  extracted from figures, tables, supplementary data, or new simulations.
- Each candidate source should have an explicit extraction task before it can
  become a calibration observable; a source is not allowed into numeric
  calibration until the task status records a numeric target as ready.
- The source/task observable pipeline should be audited before calibration:
  each registered source must have at least one extraction task, each task must
  reference a registered source, and only `numeric_target_ready` tasks may feed
  numeric aggregate-length target CSVs.
- Simulated aggregate-length distributions should use a separate CSV schema
  from scalar average-length targets. Header-only schema files are allowed, but
  numeric rows require a real trajectory reproduction or explicit digitized
  distribution and a stated cluster definition.
- Simulated distribution summaries should only combine rows from one simulation
  condition. The weighted average length is a derived observable from cluster
  counts, not a substitute for preserving the underlying distribution rows.
- A simulated distribution summary may become a scalar `AggregateLengthObservable`
  only through an explicit gate: the corresponding simulation extraction task
  must be `numeric_target_ready`, target `aggregate_distribution`, and point to
  the validated distribution artifact.
- Crowding diagnostics should first remain outside the Chapter 5 fixed point:
  compute Flory-Huggins `chi_c`, `chi_app`, and `chi_eff - chi_c` as a
  phase-separation margin before translating crowding into length-dependent
  log factors or coexistence constraints.
- Before adding more solvent/crowding or data-pipeline corrections, the Chapter
  5 Onsager problem must be kept theory-first: write the `Ghat_theta`, `H(mu)`,
  and `lambda_1` equations as a closed finite residual system, identify the
  analytic linear-eigenmode content, and only then map that residual to code.
- The reduced half-range Onsager kernel should keep the analytic constants
  visible: `Kbar[1] = pi / 4` and `Kbar[P_2] = -pi / 32 P_2` under the current
  `integral_0^1 f(mu) dmu = 1` convention.
- Nematic free energy decreases under converged ODF iteration.
- Coexistence satisfies chemical potential and osmotic pressure equality.
- Phase-boundary trends agree qualitatively with post-2019 literature.

## Decision Log

- Keep the source PDF outside the GitHub repository.
- Start with dimensionless variables where possible: set `k_B = 1`.
- Prefer numerical closure over symbolic eigenfunction derivation for the
  Onsager problem.
- Treat solvent/additive effects as effective parameters first.
