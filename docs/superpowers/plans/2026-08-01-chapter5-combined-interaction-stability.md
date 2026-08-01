# Chapter 5 Combined Interaction Stability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a fail-closed finite-modal stability atlas for the exact-length annealed-WLC free energy with independent Onsager and Maier--Saupe controls.

**Architecture:** Keep `chapter6_spherical_wlc.py` as the only thermodynamic implementation. Add a thin analysis module that composes its isotropic, stationary-root, reduced-Hessian, Goldstone, competition, and coexistence interfaces; keep pure classification logic separate from expensive solver calls so adversarial gates can be tested cheaply.

**Tech Stack:** Python 3.9+, frozen dataclasses, NumPy, pytest, existing `chromonic.chapter6_spherical_wlc` solvers, standard-library JSON/CSV writers.

## Global Constraints

- Use `beta=1`, `J=0.3`, `l_p=10`, and `Chapter6SphericalWLCGeometry(0,0,d)`.
- Scan `d in {0,0.35,0.70}` and `U in {0,0.20,0.40}`; add points only for documented brackets.
- Use degrees `L=(4,8,12)` and quadratures `(20,48)`, `(24,64)`, `(32,96)`.
- Use Hessian steps `2e-4` and `1e-4`; refine every density derivative.
- Never duplicate the free-energy or Euler-residual formula outside `src/chromonic/chapter6_spherical_wlc.py`.
- Keep spinodal, local minimum, sampled preference, coexistence, and global phase selection distinct.
- Keep `continuum_full_sphere`, `finite_wavevector_stability`, and `global_phase_selection` false in every ledger.

## File Map

- Create `src/chromonic/chapter5_combined_stability.py`: result records, pure gates, solver composition, spinodal brackets, mechanical derivatives, coexistence checks, atlas assembly.
- Create `tests/test_chapter5_combined_stability.py`: endpoint, adversarial, integration, and checker tests.
- Create `scripts/check_chapter5_combined_stability.py`: smoke/full CLI and deterministic JSON/CSV output.
- Create `data/processed/chapter5-combined-stability/README.md`, `atlas.json`, and `atlas.csv`.
- Create `research_log/2026-08-01-chapter5-combined-interaction-stability.md`.
- Modify `paper/chapter5-minimal/claim-ledger.md` with one bounded finite-modal row.

---

### Task 1: Mechanism-normalized isotropic stability

**Files:**
- Create: `src/chromonic/chapter5_combined_stability.py`
- Create: `tests/test_chapter5_combined_stability.py`

**Interfaces:**
- Consumes: `evaluate_chapter6_spherical_wlc_isotropic_state` and `evaluate_chapter6_spherical_wlc_reduced_hessian`.
- Produces: `CombinedInteractionControls`, `MechanismSoftening`, `CombinedIsotropicStability`, `CombinedSpinodalBracket`, `evaluate_mechanism_softening`, `evaluate_combined_isotropic_stability`, `scan_combined_isotropic_spinodal`.

- [ ] **Step 1: Write failing tests for endpoint normalization and degree blocks**

```python
import math
import numpy as np
import pytest

from chromonic.chapter5_combined_stability import (
    CombinedInteractionControls,
    evaluate_combined_isotropic_stability,
    evaluate_mechanism_softening,
)
from chromonic.chapter6_spherical_entropy import chapter6_full_sphere_quadrature
from chromonic.chapter6_spherical_wlc import chapter6_real_apolar_wlc_basis


def test_mechanism_softening_uses_paired_ablations():
    result = evaluate_mechanism_softening(0.2, 0.5, 0.3)
    assert result.onsager_softening == pytest.approx(0.3)
    assert result.maier_saupe_softening == pytest.approx(0.1)
    assert result.maier_saupe_fraction == pytest.approx(0.25)
    assert math.isnan(evaluate_mechanism_softening(0.7, 0.7, 0.7).maier_saupe_fraction)


def test_isotropic_point_reports_p2_and_higher_even_blocks():
    basis = chapter6_real_apolar_wlc_basis(
        4, chapter6_full_sphere_quadrature(20, 48)
    )
    point = evaluate_combined_isotropic_stability(
        basis=basis,
        molecular_density=1.0,
        controls=CombinedInteractionControls(0.7, 0.4),
    )
    assert point.degrees == (2, 4)
    assert point.minimum_curvatures.shape == (2,)
    assert point.p2_curvature == point.minimum_curvatures[0]
    assert point.hessian_step_sign_consistent
    assert point.softening.onsager_softening >= 0.0
    assert point.softening.maier_saupe_softening >= 0.0
```

- [ ] **Step 2: Run the tests and verify the import failure**

Run: `pytest tests/test_chapter5_combined_stability.py -q`

Expected: FAIL with `ModuleNotFoundError: chromonic.chapter5_combined_stability`.

- [ ] **Step 3: Implement records and the paired-ablation formula**

```python
@dataclass(frozen=True)
class CombinedInteractionControls:
    onsager_scale: float
    maier_saupe_strength: float

    def __post_init__(self) -> None:
        values = (float(self.onsager_scale), float(self.maier_saupe_strength))
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("interaction controls must be finite and nonnegative")


@dataclass(frozen=True)
class MechanismSoftening:
    onsager_softening: float
    maier_saupe_softening: float
    maier_saupe_fraction: float


def evaluate_mechanism_softening(combined, onsager_ablated, maier_saupe_ablated):
    a_o = float(onsager_ablated - combined)
    a_ms = float(maier_saupe_ablated - combined)
    total = a_o + a_ms
    fraction = a_ms / total if a_o >= 0 and a_ms >= 0 and total > 0 else float("nan")
    return MechanismSoftening(a_o, a_ms, fraction)
```

Add frozen `CombinedIsotropicStability` with controls, density, even degrees,
non-writeable minimum-curvature vector, `p2_curvature`,
`higher_degree_minimum`, two-step drift/sign gate, softening, local-stability
flag, and source. Add frozen `CombinedSpinodalBracket` with the two adjacent
densities/curvatures and `bracket_found`.

- [ ] **Step 4: Implement the isotropic solver composition and bracket scan**

For one `(d,U,rho)`, construct `Chapter6SphericalWLCGeometry(0,0,d)`, call the
existing isotropic evaluator, and call the existing reduced-Hessian evaluator
at `2e-4` and `1e-4`. Group the fine Hessian using
`basis.mode_degrees[1:]`; use the minimum eigenvalue of each same-degree
principal block. Repeat only the degree-two computation at `(0,U)` and `(d,0)`
for the paired ablations. Mark local stability only if both steps have the same
sign and every retained even block is nonnegative within tolerance.

`scan_combined_isotropic_spinodal` must accept a strictly increasing positive
density vector and return only the first adjacent `positive -> nonpositive`
degree-two bracket. It must not invent a root when no sign change exists.

- [ ] **Step 5: Add pure Onsager, pure Maier--Saupe, null, mixed, and synthetic higher-mode tests**

The higher-mode adversarial test monkeypatches the reduced Hessian so `P2>0`
and `P4<0`, and asserts `locally_stable is False`. A synthetic curvature series
`(0.4,0.1,-0.2)` on densities `(1.0,1.5,2.0)` must bracket `(1.5,2.0)`.

- [ ] **Step 6: Run and commit Task 1**

```bash
pytest tests/test_chapter5_combined_stability.py -q
git add src/chromonic/chapter5_combined_stability.py tests/test_chapter5_combined_stability.py
git commit -m "feat: evaluate combined isotropic stability"
```

Expected: all Task 1 tests PASS.

### Task 2: Ordered angular and mechanical stability

**Files:**
- Modify: `src/chromonic/chapter5_combined_stability.py`
- Modify: `tests/test_chapter5_combined_stability.py`

**Interfaces:**
- Consumes: `solve_chapter6_spherical_wlc_phase`, `evaluate_chapter6_spherical_wlc_axisymmetric_stability`, and Task 1 records.
- Produces: `CombinedMechanicalStability`, `CombinedOrderedStability`, `evaluate_combined_mechanical_stability`, `evaluate_combined_ordered_stability`.

- [ ] **Step 1: Write failing pressure-derivative tests**

```python
from types import SimpleNamespace


def fake_phase_source(density, pressure, ordered):
    state = SimpleNamespace(
        target_molecular_density=float(density),
        virial_osmotic_pressure=float(pressure),
        second_rank_order_norm=0.5 if ordered else 0.0,
    )
    return SimpleNamespace(state=state)


def test_centered_pressure_derivative_refines(monkeypatch):
    source = fake_phase_source(density=2.0, pressure=4.0, ordered=True)
    monkeypatch.setattr(
        combined_stability,
        "_resolve_same_branch",
        lambda source, density, order_threshold: fake_phase_source(
            density=density, pressure=density**2, ordered=True
        ),
    )
    result = evaluate_combined_mechanical_stability(source)
    assert result.coarse_derivative == pytest.approx(4.0, rel=1e-6)
    assert result.fine_derivative == pytest.approx(4.0, rel=1e-6)
    assert result.mechanically_stable


def test_negative_pressure_derivative_is_rejected(monkeypatch):
    source = fake_phase_source(density=2.0, pressure=-4.0, ordered=True)
    monkeypatch.setattr(
        combined_stability,
        "_resolve_same_branch",
        lambda source, density, order_threshold: fake_phase_source(
            density=density, pressure=-density**2, ordered=True
        ),
    )
    assert not evaluate_combined_mechanical_stability(source).mechanically_stable
```

- [ ] **Step 2: Run the new tests and verify missing-interface failures**

Run: `pytest tests/test_chapter5_combined_stability.py -q`

Expected: FAIL because the Task 2 interfaces do not exist.

- [ ] **Step 3: Implement mechanical and angular records**

```python
@dataclass(frozen=True)
class CombinedMechanicalStability:
    relative_density_steps: tuple[float, float]
    coarse_derivative: float
    fine_derivative: float
    derivative_difference: float
    maximum_signature_step: float
    step_sign_consistent: bool
    mechanically_stable: bool


@dataclass(frozen=True)
class CombinedOrderedStability:
    source: Chapter6SphericalWLCPhaseResidual
    coarse_angular: Chapter6SphericalWLCAxisymmetricStability
    fine_angular: Chapter6SphericalWLCAxisymmetricStability
    angular_step_difference: float
    angular_stable: bool
    mechanical: CombinedMechanicalStability
```

- [ ] **Step 4: Implement same-branch continuation and refined derivatives**

For isotropic sources, `_resolve_same_branch` calls the existing isotropic
evaluator. For ordered sources, call `solve_chapter6_spherical_wlc_phase` with
the original field and multiplier as seeds and `require_ordered=True`. Reject
nonstationary roots or a normalized degree-norm signature step above `0.35`.

Compute centered pressure derivatives using relative density steps `1e-3` and
`5e-4`. Mechanical stability requires two finite positive derivatives, matching
signs, branch gates, and drift at most `max(5e-5,5e-3*abs(fine))`.

Evaluate the existing Goldstone-quotient certificate at Hessian steps `2e-4`
and `1e-4`. Angular stability requires both certificates to close and minimum
physical-curvature drift below `2e-5`.

- [ ] **Step 5: Add one real degree-4 mixed-root integration test and adversarial angular test**

Use the authoritative mixed point `d=0.7,U=0.4,rho=2.26104370`. Assert positive
Goldstone-quotient curvature and consistent compressibility sign. Monkeypatch a
negative non-Goldstone mode and assert the ordered classification rejects it.

- [ ] **Step 6: Run regressions and commit Task 2**

```bash
pytest tests/test_chapter5_combined_stability.py tests/test_chapter6_spherical_wlc_axisymmetric_stability.py -q
git add src/chromonic/chapter5_combined_stability.py tests/test_chapter5_combined_stability.py
git commit -m "feat: classify combined ordered branch stability"
```

Expected: all focused and upstream stability tests PASS.

### Task 3: Stable coexistence gate and atlas assembly

**Files:**
- Modify: `src/chromonic/chapter5_combined_stability.py`
- Modify: `tests/test_chapter5_combined_stability.py`

**Interfaces:**
- Consumes: Tasks 1--2, `classify_chapter6_spherical_wlc_competing_roots`, `scan_chapter6_spherical_wlc_coexistence_bracket`, `solve_chapter6_spherical_wlc_coexistence`.
- Produces: `StabilityLabel`, `CombinedCoexistenceStability`, `CombinedAtlasRow`, `CombinedInteractionAtlas`, `classify_coexistence_gates`, `evaluate_combined_coexistence_stability`, `evaluate_combined_interaction_atlas`.

- [ ] **Step 1: Write failing fail-closed coexistence and claim tests**

```python
def test_coexistence_requires_both_stable_endpoints():
    assert not classify_coexistence_gates(
        residual_closed=True,
        tails_normalizable=True,
        isotropic_angular_stable=True,
        isotropic_mechanical_stable=False,
        nematic_angular_stable=True,
        nematic_mechanical_stable=True,
    )


def test_atlas_keeps_broad_claims_false():
    atlas = SimpleNamespace(
        finite_modal=True,
        continuum_full_sphere=False,
        finite_wavevector_stability=False,
        global_phase_selection=False,
    )
    assert atlas.finite_modal
    assert not atlas.continuum_full_sphere
    assert not atlas.finite_wavevector_stability
    assert not atlas.global_phase_selection
```

- [ ] **Step 2: Run tests and verify missing-interface failures**

Run: `pytest tests/test_chapter5_combined_stability.py -q`

Expected: FAIL because Task 3 interfaces do not exist.

- [ ] **Step 3: Implement labels and frozen atlas records**

```python
class StabilityLabel(str, Enum):
    STABLE_ISOTROPIC = "stable_isotropic"
    METASTABLE_ISOTROPIC = "metastable_isotropic"
    LOCALLY_STABLE_NEMATIC = "locally_stable_nematic"
    ANGULAR_SADDLE = "angular_saddle"
    MECHANICALLY_UNSTABLE = "mechanically_unstable"
    CANDIDATE_COEXISTENCE = "candidate_coexistence"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class CombinedCoexistenceStability:
    controls: CombinedInteractionControls
    root: Chapter6SphericalWLCCoexistenceRoot
    isotropic: CombinedIsotropicStability
    isotropic_mechanical: CombinedMechanicalStability
    nematic: CombinedOrderedStability
    coexistence_closed: bool


@dataclass(frozen=True)
class CombinedAtlasRow:
    maximum_degree: int
    controls: CombinedInteractionControls
    label: StabilityLabel
    isotropic_spinodal_bracket: CombinedSpinodalBracket
    coexistence: CombinedCoexistenceStability | None
    finite_modal: bool = True
    continuum_full_sphere: bool = False
    finite_wavevector_stability: bool = False
    global_phase_selection: bool = False
```

Add `CombinedInteractionAtlas` with immutable rows, `finite_modal`, and
`cutoff_labels_agree`, plus the same three false broad-claim fields.

Implement `classify_coexistence_gates` as a pure `all(...)` of its six named
boolean inputs. Add a reusable test helper `_fake_closed_atlas()` that returns
a one-row `CombinedInteractionAtlas` with all finite gates closed and all three
broad-claim fields false; Task 4 checker tests consume this helper.

- [ ] **Step 4: Implement coexistence endpoint checks and grid assembly**

`evaluate_combined_coexistence_stability` must require multiplier and pressure
residuals below tolerance, normalizable tails, sampled preference, and angular
plus mechanical stability of both endpoints. It must re-evaluate the endpoints
rather than trusting the coexistence root's existing nematic-only gate.

`evaluate_combined_interaction_atlas` accepts explicit degree, raw-control, and
density schedules plus an injectable row evaluator. It enumerates the full
Cartesian control grid, records sampled free-energy preference only among
admissible roots, and never turns that preference into global stability. A
degree-8/degree-12 label disagreement makes the combined conclusion
`UNRESOLVED`.

- [ ] **Step 5: Add synthetic nine-point-grid, unstable-endpoint, and cutoff-disagreement tests**

Assert exact coverage of `{0,0.35,0.7} x {0,0.2,0.4}`. Assert nonstationary,
nonnormalizable, angular-saddle, or negative-compressibility roots cannot be
free-energy winners. Assert spinodal and coexistence densities remain separate
fields.

- [ ] **Step 6: Run regressions and commit Task 3**

```bash
pytest tests/test_chapter5_combined_stability.py tests/test_chapter6_spherical_wlc.py -q
git add src/chromonic/chapter5_combined_stability.py tests/test_chapter5_combined_stability.py
git commit -m "feat: assemble combined interaction stability atlas"
```

Expected: focused and coexistence regression tests PASS.

### Task 4: Reproducible checker and artifact schema

**Files:**
- Create: `scripts/check_chapter5_combined_stability.py`
- Modify: `tests/test_chapter5_combined_stability.py`
- Create: `data/processed/chapter5-combined-stability/README.md`

**Interfaces:**
- Consumes: `evaluate_combined_interaction_atlas`.
- Produces: `main(argv=None, row_evaluator=evaluate_combined_interaction_atlas) -> int`, deterministic JSON/CSV serializers, smoke/full modes.

- [ ] **Step 1: Write failing checker tests**

```python
def test_checker_smoke_is_truthful(capsys):
    status = combined_checker.main(
        ["--mode", "smoke"], row_evaluator=lambda **kwargs: _fake_closed_atlas()
    )
    output = capsys.readouterr().out
    assert status == 0
    assert "authoritative_atlas=SKIPPED/NOT RUN" in output
    assert "global_phase_selection=OPEN/NOT PROVED" in output


def test_checker_full_writes_stable_schema(tmp_path):
    json_path, csv_path = tmp_path / "atlas.json", tmp_path / "atlas.csv"
    status = combined_checker.main(
        ["--mode", "full", "--json", str(json_path), "--csv", str(csv_path)],
        row_evaluator=lambda **kwargs: _fake_closed_atlas(),
    )
    payload = json.loads(json_path.read_text())
    assert status == 0
    assert payload["schema_version"] == 1
    assert payload["model"]["beta"] == 1.0
    assert payload["claims"]["global_phase_selection"] is False
```

- [ ] **Step 2: Run tests and verify checker import failure**

Run: `pytest tests/test_chapter5_combined_stability.py -q`

Expected: FAIL because `scripts/check_chapter5_combined_stability.py` does not exist.

- [ ] **Step 3: Implement CLI and deterministic serialization**

Support `--mode {smoke,full}`, `--json PATH`, and `--csv PATH`. Smoke runs one
degree-4 mixed point, writes no authoritative artifacts, and prints
`authoritative_atlas=SKIPPED/NOT RUN`. Full runs the declared grid and writes
schema version 1 with model parameters, raw controls, numerical diagnostics,
git SHA, timestamp, and false broad-claim flags. Use
`json.dump(sort_keys=True,indent=2,allow_nan=False)` and `csv.DictWriter` with a
fixed column order; serialize undefined mechanism fractions as JSON `null`.

- [ ] **Step 4: Document schema and regeneration command**

`data/processed/chapter5-combined-stability/README.md` must include:

```bash
python scripts/check_chapter5_combined_stability.py --mode full \
  --json data/processed/chapter5-combined-stability/atlas.json \
  --csv data/processed/chapter5-combined-stability/atlas.csv
```

Describe every field and distinguish local, sampled, coexistence, and global
claims.

- [ ] **Step 5: Run checker tests and smoke mode**

```bash
pytest tests/test_chapter5_combined_stability.py -q
python scripts/check_chapter5_combined_stability.py --mode smoke
```

Expected: tests PASS; smoke exits 0 and prints explicit `SKIPPED/NOT RUN` and
`OPEN/NOT PROVED` markers.

- [ ] **Step 6: Commit Task 4**

```bash
git add scripts/check_chapter5_combined_stability.py tests/test_chapter5_combined_stability.py data/processed/chapter5-combined-stability/README.md
git commit -m "feat: add combined stability checker"
```

### Task 5: Authoritative run, mathematical conclusion, and final verification

**Files:**
- Generate: `data/processed/chapter5-combined-stability/atlas.json`
- Generate: `data/processed/chapter5-combined-stability/atlas.csv`
- Create: `research_log/2026-08-01-chapter5-combined-interaction-stability.md`
- Modify: `paper/chapter5-minimal/claim-ledger.md`

**Interfaces:**
- Consumes: Task 4 full checker.
- Produces: reproducible evidence, bounded interpretation, clean reviewable branch.

- [ ] **Step 1: Run the authoritative finite-modal atlas**

```bash
python scripts/check_chapter5_combined_stability.py --mode full \
  --json data/processed/chapter5-combined-stability/atlas.json \
  --csv data/processed/chapter5-combined-stability/atlas.csv
```

Expected: exit 0 only when numerical integrity gates close. A physically
unstable but correctly classified row is valid output; missing roots, broken
residuals, cutoff disagreement, or numerical nonclassification fail closed.

- [ ] **Step 2: Audit JSON/CSV consistency and broad claim flags**

```bash
python -m json.tool data/processed/chapter5-combined-stability/atlas.json >/dev/null
python - <<'PY'
import csv, json
from pathlib import Path
root = Path("data/processed/chapter5-combined-stability")
payload = json.loads((root / "atlas.json").read_text())
rows = list(csv.DictReader((root / "atlas.csv").open()))
assert payload["schema_version"] == 1
assert len(rows) == len(payload["rows"])
assert payload["claims"] == {
    "continuum_full_sphere": False,
    "finite_wavevector_stability": False,
    "global_phase_selection": False,
}
print(f"audited_rows={len(rows)}")
PY
```

Expected: valid JSON, matching row counts, and three false broad claims.

- [ ] **Step 3: Write the research record only from `atlas.json`**

Include model/equations, raw grid, isotropic `P2` spinodal brackets,
higher-degree checks, mechanism-softening fractions, Goldstone-quotient
curvatures, compressibility derivatives, rejected branches, coexistence
residuals, cutoff drift, and a physical interpretation of cooperation or
competition. Explicitly leave continuum full-sphere coercivity, finite-q
stability, disconnected branches, and global phase selection open. Do not copy
numbers from terminal scrollback.

- [ ] **Step 4: Add the bounded claim-ledger row**

Use status `Reproducible finite-modal numerical evidence`, scope
`beta=1,J=0.3,l_p=10` plus the declared raw grid, verification paths to the
checker and atlas, and exclusions `continuum angular theorem, finite-q
stability, unsampled branch exclusion, global phase selection`.

- [ ] **Step 5: Run verification-before-completion**

```bash
pytest tests/test_chapter5_combined_stability.py \
  tests/test_chapter6_spherical_wlc.py \
  tests/test_chapter6_spherical_wlc_axisymmetric_stability.py -q
python scripts/check_chapter5_combined_stability.py --mode smoke
git diff --check
git status --short --branch
```

Expected: tests PASS, smoke exits 0, no whitespace errors, and only Task 5
artifacts remain uncommitted.

- [ ] **Step 6: Commit Task 5**

```bash
git add data/processed/chapter5-combined-stability/atlas.json \
  data/processed/chapter5-combined-stability/atlas.csv \
  research_log/2026-08-01-chapter5-combined-interaction-stability.md \
  paper/chapter5-minimal/claim-ledger.md
git commit -m "docs: record combined interaction stability atlas"
```

- [ ] **Step 7: Audit branch scope and request code review**

```bash
git log --oneline --decorate origin/main..HEAD
git diff --stat origin/main...HEAD
rg -n "global|continuum|finite.wave|spinodal|binodal|coexist" \
  research_log/2026-08-01-chapter5-combined-interaction-stability.md \
  paper/chapter5-minimal/claim-ledger.md
```

Use `superpowers:requesting-code-review` on `origin/main...HEAD`, address only
evidence-backed findings, rerun Step 5 after corrections, and require a clean
worktree before completion.
