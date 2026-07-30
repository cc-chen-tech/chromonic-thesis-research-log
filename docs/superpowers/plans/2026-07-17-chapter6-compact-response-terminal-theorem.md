# Chapter 6 Compact-Response Terminal Theorem Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove and computationally certify the fixed-finite-persistence terminal theorem that raw WLC field curvature closes while susceptibility-normalized curvature tends to molecular density.

**Architecture:** A focused theorem module owns the exact Onsager spectrum and terminal factorization without changing the phase solver. A dedicated checker reuses the authoritative Chapter 6 source solver and accepts injected rows for fast fail-closed tests. The research log carries the functional-analytic compactness proof and explicitly separates it from finite-modal evidence.

**Tech Stack:** Python 3, NumPy, `math.lgamma`, pytest, existing `chromonic.chapter6_spherical_wlc` APIs.

## Global Constraints

- Work at fixed `0 < persistence_length < infinity`; do not interchange the rigid and high-degree limits.
- Treat compactness as an analytic proof, not as a numerical boolean certificate.
- Do not claim complete continuum response-normalized coercivity.
- Reuse freshly evaluated authoritative WLC sources; static tables are not fresh numerical evidence.
- Preserve all unrelated dirty worktree files.

---

### Task 1: Exact Onsager Terminal Spectrum

**Files:**
- Create: `src/chromonic/chapter6_terminal_theorem.py`
- Create: `tests/test_chapter6_terminal_theorem.py`

**Interfaces:**
- Produces: `chapter6_onsager_even_eigenvalue_closed_form(degree: int) -> float`.
- Produces: `evaluate_chapter6_onsager_terminal_spectrum(maximum_degree: int, minimum_degree: int = 2) -> Chapter6OnsagerTerminalSpectrum`.
- The spectrum arrays contain consecutive even degrees, exact eigenvalues, recurrence ratios with `NaN` at the first degree, and `-L**3*k_L`.

- [x] **Step 1: Write failing spectrum tests**

Add tests that import the absent API, compare degrees 2 through 20 with
`chromonic.odf.onsager_legendre_eigenvalue`, verify

```python
expected = ((2*n - 3)*(2*n - 1)) / (4*n*(n + 1))
assert result.recurrence_ratios[i] == pytest.approx(expected, abs=2e-14)
```

and require `-L**3*k_L` to increase toward one for degrees 20 through 400.
Reject booleans, non-integers, odd degrees, degree zero, reversed intervals,
and maximum degree below two.

- [x] **Step 2: Run the spectrum tests and observe RED**

Run:

```bash
python -m pytest -q tests/test_chapter6_terminal_theorem.py -k spectrum
```

Expected: collection fails because `chromonic.chapter6_terminal_theorem` does
not exist.

- [x] **Step 3: Implement the immutable spectrum API**

Use

```python
n = degree // 2
log_abs = (
    log(pi) + lgamma(2*n + 1) + lgamma(2*n - 1)
    - (4*n + 1)*log(2)
    - 2*lgamma(n + 1) - lgamma(n) - lgamma(n + 2)
)
value = -exp(log_abs)
```

Freeze copied NumPy arrays. Define `maximum_asymptotic_error` as the maximum
of `abs(scaled_eigenvalues - 1)` over the final quarter of the returned
degree interval.

- [x] **Step 4: Run spectrum tests and observe GREEN**

Run:

```bash
python -m pytest -q tests/test_chapter6_terminal_theorem.py -k spectrum
```

Expected: all spectrum tests pass.

- [x] **Step 5: Commit the spectrum implementation**

```bash
git add src/chromonic/chapter6_terminal_theorem.py tests/test_chapter6_terminal_theorem.py
git commit -m "feat: add exact Chapter 6 Onsager terminal spectrum"
```

### Task 2: Exact Terminal Residual Factorization

**Files:**
- Modify: `src/chromonic/chapter6_terminal_theorem.py`
- Modify: `tests/test_chapter6_terminal_theorem.py`

**Interfaces:**
- Consumes: `Chapter6SphericalWLCTerminalCurvature` from a stationary ordered phase.
- Produces: `evaluate_chapter6_terminal_factorization(terminal, factorization_tolerance=2e-8) -> Chapter6TerminalFactorization`.
- The evaluator predicts `b_L`, `H_L`, and `K_L/M` from the measured `a_L` and exact `k_L`.

- [x] **Step 1: Write failing factorization tests**

Use the existing degree-4 authoritative source fixture path, evaluate the
terminal response at `2e-4`, and require:

```python
assert np.allclose(result.predicted_residual_responses,
                   terminal.residual_responses, atol=2e-8)
assert np.allclose(result.predicted_raw_curvatures,
                   terminal.raw_curvatures, atol=2e-8)
assert np.allclose(result.predicted_density_ratios,
                   terminal.density_ratios, atol=2e-8)
assert result.closed
```

Construct a dataclass replacement with shifted observed residual responses
and require `closed=False`. Reject wrong types, degree two, nonfinite density
or geometry, and invalid tolerances.

- [x] **Step 2: Run the factorization subset and observe RED**

Run:

```bash
python -m pytest -q tests/test_chapter6_terminal_theorem.py -k factorization
```

Expected: imports succeed but the factorization API is absent.

- [x] **Step 3: Implement equation (5) fail closed**

Compute

```python
predicted_b = 1.0 - 2.0*density*scale*k_l*segment_response
predicted_h = -density*segment_response*predicted_b
predicted_ratio = predicted_b
```

Record maximum absolute mismatch across observed `b`, `H`, and `K/M`.
Return `closed=False` rather than repairing inconsistent observed values.
Freeze every returned array.

- [x] **Step 4: Run focused and Chapter 6 stability tests**

Run:

```bash
python -m pytest -q \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter6_spherical_wlc_generalized_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
```

Expected: all selected tests pass.

- [x] **Step 5: Commit the factorization**

```bash
git add src/chromonic/chapter6_terminal_theorem.py tests/test_chapter6_terminal_theorem.py
git commit -m "feat: certify Chapter 6 terminal factorization"
```

### Task 3: Production Checker and Analytic Proof Log

**Files:**
- Create: `scripts/check_chapter6_terminal_theorem.py`
- Modify: `tests/test_chapter6_terminal_theorem.py`
- Create: `research_log/2026-07-17-chapter6-compact-response-terminal-theorem.md`

**Interfaces:**
- Produces: checker `main(argv=None, row_evaluator=...) -> int` with `smoke` and `full` modes.
- Reuses: `scripts.check_chapter6_spherical_wlc_axisymmetric_stability._solve_authoritative_source` and the generalized checker's degree/mesh schedule.
- The proof log states hypotheses, lemmas, theorem, proof, finite-modal evidence, and open boundary.

- [x] **Step 1: Write failing checker tests**

Inject synthetic closed rows and assert smoke visits only degree 4 while full
visits `(4, 8, 12, 16, 20)`. Parameterize one failing row for each gate:

```text
spectrum_match
onsager_sign
asymptotic_contraction
factorization_closed
terminal_signs
density_ratio_endpoint
```

Each failure must return one and print `first_failed_gate=<name>`.

- [x] **Step 2: Run checker tests and observe RED**

Run:

```bash
python -m pytest -q tests/test_chapter6_terminal_theorem.py -k checker
```

Expected: collection fails because the checker module is absent.

- [x] **Step 3: Implement checker injection and production adapters**

Compute the degree-400 spectrum on every invocation and compare degrees
2 through 20 with the existing quadrature API. In production, call the raw
checker's authoritative source solver for each scheduled cutoff, evaluate a
fresh terminal object and its factorization, and preserve the returned axial
field as the continuation seed. Smoke performs one real degree-4 solve.

- [x] **Step 4: Write the compactness proof and claim ledger**

The research log must include:

1. compact heat-semigroup lemma for finite persistence length;
2. Duhamel-response compactness;
3. operator-norm convergence of the annealed sum under finite response moments;
4. finite-rank preservation under scalar activity elimination;
5. weakly-null terminal harmonic consequence;
6. exact spectrum derivation and Stirling asymptotic;
7. terminal factorization and limit theorem;
8. explicit statement that complete continuum coercivity remains open.

- [x] **Step 5: Run production smoke, focused tests, and full checker**

Run:

```bash
PYTHONPATH=src python scripts/check_chapter6_terminal_theorem.py --mode smoke
python -m pytest -q \
  tests/test_chapter6_terminal_theorem.py \
  tests/test_chapter6_spherical_wlc_generalized_stability.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py
PYTHONPATH=src python scripts/check_chapter6_terminal_theorem.py --mode full
```

Expected: every command exits zero; the full checker ends with
`check=passed: compact-response terminal theorem certified` and still prints
`complete_continuum_coercivity=OPEN/NOT PROVED`.

- [x] **Step 6: Request independent review and address findings**

Review the exact normalization, compactness assumptions, fail-closed checker
semantics, and claim boundary. Apply only technically justified findings, then
rerun Step 5.

- [x] **Step 7: Commit and push the theorem package**

```bash
git add scripts/check_chapter6_terminal_theorem.py \
  tests/test_chapter6_terminal_theorem.py \
  research_log/2026-07-17-chapter6-compact-response-terminal-theorem.md \
  docs/superpowers/plans/2026-07-17-chapter6-compact-response-terminal-theorem.md
git commit -m "research: prove compact-response terminal theorem"
git push origin feat/chapter5-annealed-coexistence
```
