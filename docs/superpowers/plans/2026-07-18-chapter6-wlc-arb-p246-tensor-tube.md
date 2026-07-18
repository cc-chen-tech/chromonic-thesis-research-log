# Chapter 6 WLC Arb P246 Tensor Tube Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify the complete fixed-mass fourth-response tensor on the
`P2/P4/P6` interaction-energy ball by exact 15-direction reconstruction and
parameterized Arb box cells.

**Architecture:** Reuse the validated univariate order-four Arb block jet for
15 exact tensor-frame directions.  Reconstruct all mixed tensor components
with a stored rational inverse, bound the tensor directly by its Frobenius
norm, then cover the physical Euclidean ball with adaptive anisotropic boxes.
Each box proves its own fixed-mass Newton graph and spectral-gap envelope.

**Tech Stack:** Python 3.9+ base package, optional `python-flint>=0.8.0`, NumPy,
standard-library `fractions.Fraction`, unittest/pytest, 128-bit Arb.

## Global Constraints

- Use the authoritative L60 source and live `P2/P4/P6` Gaunt matrices and
  interaction weights.
- Keep the existing P2 public API and committed P2 numerical enclosure valid.
- Do not construct a dense 1085 by 1085 multivariate block exponential.
- Store and apply the 15 by 15 reconstruction inverse as exact integer
  numerator/denominator pairs.
- Include finite lengths through `N=200` and analytic Arb tails for every
  `n>200`.
- Every base cell must prove strict parameterized interval-Newton inclusion.
- Derive each cell tail gap from its full coordinate box and full multiplier
  domain, not the physical-ball radius or Newton image alone.
- Round tensor upper bounds and positive products outward; round remaining
  allowances downward.
- Smoke checkers must never promote a source-specific flag.
- Keep all finite-angular, finite-low-tensor, low-block, projection,
  continuum-source, and coercivity flags false.
- Do not modify or stage unrelated dirty files.

---

### Task 1: Exact symmetric fourth-tensor reconstruction

**Files:**
- Create: `src/chromonic/chapter6_wlc_arb_symmetric_tensor.py`
- Create: `tests/test_chapter6_wlc_arb_symmetric_tensor.py`

**Interfaces:**
- Produces: `CHAPTER6_P246_TENSOR_DIRECTIONS` as the 15 declared integer
  triples.
- Produces: `CHAPTER6_P246_FOURTH_MULTI_INDICES` in deterministic lexicographic
  order.
- Produces: `Chapter6ArbSymmetricFourthTensor`.
- Produces `evaluate_chapter6_arb_symmetric_fourth_tensor(...)` returning
  `Chapter6ArbSymmetricFourthTensor`.

- [x] **Step 1: Write failing exact-frame tests**

Test the integer frame, exact rational inverse identity, a synthetic tensor
round trip, coordinate permutation, and rejection of 14 or 16 values.

```python
def test_exact_frame_reconstructs_synthetic_tensor():
    components = {
        (4, 0, 0): Fraction(7, 5),
        (3, 1, 0): Fraction(-2, 7),
        (2, 1, 1): Fraction(3, 11),
        (0, 0, 4): Fraction(5, 13),
    }
    directional = evaluate_exact_homogeneous_values(components)
    result = evaluate_chapter6_arb_symmetric_fourth_tensor(directional)
    for alpha, expected in components.items():
        assert result.component_balls[alpha].contains(
            expected.numerator / expected.denominator
        )
```

- [x] **Step 2: Verify red**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python -m unittest \
  tests.test_chapter6_wlc_arb_symmetric_tensor -v
```

Expected: import failure because the reconstruction module is absent.

- [x] **Step 3: Implement exact rational reconstruction**

Use the 15 directions from the design spec.  Build the integer evaluation
matrix in tests, but store the reviewed inverse in production as tuples
`(numerator, denominator)`.  For each interval value `q(v/||v||)`, first form

```python
homogeneous_value = directional_ball * sum(entry * entry for entry in v) ** 2
```

then apply the rational inverse in Arb.  Compute

```python
frobenius_squared = sum(
    multinomial(alpha) * abs(component_ball).upper() ** 2
    for alpha in FOURTH_MULTI_INDICES
)
```

and return an outward float upper bound of its square root.  Set only
`symmetric_fourth_tensor_enclosed=True`.

- [x] **Step 4: Verify green in both environments**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python -m unittest \
  tests.test_chapter6_wlc_arb_symmetric_tensor -v
PYTHONPATH=src python3 -m pytest -q \
  tests/test_chapter6_wlc_arb_symmetric_tensor.py
```

Expected: Flint tests pass; base Python imports and skips Arb evaluation.

- [x] **Step 5: Commit Task 1 exact files**

```bash
git add src/chromonic/chapter6_wlc_arb_symmetric_tensor.py \
  tests/test_chapter6_wlc_arb_symmetric_tensor.py
git commit -m "feat: add exact P246 tensor reconstruction"
```

### Task 2: Generic live directional fixed-mass jet

**Files:**
- Modify: `src/chromonic/chapter6_wlc_arb_fixed_mass_p2.py`
- Modify: `tests/test_chapter6_wlc_arb_fixed_mass_p2.py`
- Create: `tests/test_chapter6_wlc_arb_directional_jet.py`

**Interfaces:**
- Produces `evaluate_chapter6_arb_fixed_mass_direction_jet(...)` with generator,
  Gaunt matrices, interaction weights, direction coordinates, fixed-mass
  parameters, cutoff, and precision arguments.
- Existing `evaluate_chapter6_arb_fixed_mass_p2_jet(...)` remains unchanged and
  delegates to the generic implementation with one direction.

- [x] **Step 1: Write failing scalar, P2-reduction, and combination tests**

Require:

```python
generic_p2 = evaluate_chapter6_arb_fixed_mass_direction_jet(
    generator=generator,
    gaunt_matrices=(g2,),
    interaction_weights=(w2,),
    direction_coordinates=(1.0,),
    ...,
)
```

to enclose every committed P2 multiplier coefficient and normalized fourth
response.  Add a scalar two-direction model where the combined generator is
known analytically.  Reject mismatched tuple lengths, a non-unit coordinate
vector, nonpositive weights, and nonsymmetric Gaunt matrices.

- [x] **Step 2: Verify red**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python -m unittest \
  tests.test_chapter6_wlc_arb_directional_jet -v
```

- [x] **Step 3: Construct one live Arb direction matrix and reuse the
  fixed-mass evaluator**

Construct the Arb direction without binary64 matrix combination:

```python
D_u = -sum(
    enclose(u_j) * enclose(w_j).sqrt() * enclose_matrix(G_j)
    for j in range(d)
)
```

Pass `D_u` to the existing interval-Newton, finite recurrence, multiplier
recursion, and all-length tail path.  The P2 wrapper must use the same path.
Preserve all broader false flags.

- [x] **Step 4: Verify P2 compatibility and generic tests**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python -m unittest \
  tests.test_chapter6_wlc_arb_directional_jet \
  tests.test_chapter6_wlc_arb_fixed_mass_p2 \
  tests.test_check_chapter6_wlc_arb_fixed_mass_p2 -v
```

- [x] **Step 5: Commit Task 2 exact files**

```bash
git add src/chromonic/chapter6_wlc_arb_fixed_mass_p2.py \
  tests/test_chapter6_wlc_arb_fixed_mass_p2.py \
  tests/test_chapter6_wlc_arb_directional_jet.py
git commit -m "feat: generalize Chapter 6 Arb directional jets"
```

### Task 3: Source-center P246 fourth-tensor certificate

**Files:**
- Create: `src/chromonic/chapter6_wlc_arb_p246_center.py`
- Create: `scripts/check_chapter6_wlc_arb_p246_center.py`
- Create: `tests/test_chapter6_wlc_arb_p246_center.py`
- Create: `tests/test_check_chapter6_wlc_arb_p246_center.py`
- Create: `research_log/2026-07-18-chapter6-wlc-arb-p246-center.md`

**Interfaces:**
- Produces: `Chapter6ArbP246CenterTensor`.
- Produces `evaluate_chapter6_arb_p246_center_tensor(...)` with source matrices,
  fixed-mass parameters, spectral gap, working radius, allowance, cutoff, and
  precision arguments.

- [x] **Step 1: Write failing center and claim-boundary tests**

The authoritative result must enclose all 15 directional fourth derivatives,
all 15 reconstructed components, and the exploratory reference scales

```text
frobenius upper near 0.774947545143485
radius charge near 0.009547325673867313.
```

Use containment/tolerance gates, not exact binary64 equality.  Require
`p246_center_tensor_enclosed=1` and every ball/source/broader flag false in the
generic result.  Smoke mode must not claim live source evaluation.

- [x] **Step 2: Verify red**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python -m unittest \
  tests.test_chapter6_wlc_arb_p246_center \
  tests.test_check_chapter6_wlc_arb_p246_center -v
```

- [x] **Step 3: Implement the 15-jet center evaluator**

Normalize each integer direction in Arb, evaluate its fixed-mass jet, multiply
the directional fourth interval by `||v||^4`, reconstruct components with Task
1, and charge

```python
center_charge = outward_product(frobenius_upper, working_energy_radius)
```

to a diagnostic allowance.  This is a center theorem only.

- [x] **Step 4: Implement smoke/full checker and failure gates**

Full mode rebuilds the source, occupation gap, weights, matrices, and energy
radius.  Reject stale directions, fewer than 15 closed jets, rational-frame
failure, inward charge arithmetic, source promotion in smoke, and any broader
claim promotion.

- [x] **Step 5: Run and record the authoritative center result**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python \
  scripts/check_chapter6_wlc_arb_p246_center.py --mode full
```

Record exact component intervals, Frobenius upper bound, charge, timing, and
claim boundary in the research log.

- [x] **Step 6: Commit and push the center package**

```bash
git add src/chromonic/chapter6_wlc_arb_p246_center.py \
  scripts/check_chapter6_wlc_arb_p246_center.py \
  tests/test_chapter6_wlc_arb_p246_center.py \
  tests/test_check_chapter6_wlc_arb_p246_center.py \
  research_log/2026-07-18-chapter6-wlc-arb-p246-center.md
git commit -m "feat: enclose Chapter 6 P246 center tensor"
git push origin feat/chapter5-annealed-coexistence
```

### Task 4: Three-coordinate parameterized box cell

**Files:**
- Create: `src/chromonic/chapter6_wlc_arb_p246_ball.py`
- Create: `tests/test_chapter6_wlc_arb_p246_ball.py`

**Interfaces:**
- Produces: `Chapter6ArbP246BoxCell`.
- Produces `evaluate_chapter6_arb_p246_box_cell(...)` with source matrices,
  fixed-mass parameters, coordinate box, multiplier domain, reference gap,
  cutoff, and precision arguments.

- [x] **Step 1: Write failing scalar three-coordinate cell tests**

Use a scalar generator with three affine coefficients and an analytic
fixed-mass solution.  Require strict Newton inclusion, positive susceptibility,
15 closed directional jets, zero-containing mass residuals, reconstructed
tensor containment, and a positive cell spectral gap.  Mutate each gate
independently.

- [x] **Step 2: Verify red**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python -m unittest \
  tests.test_chapter6_wlc_arb_p246_ball.Chapter6ArbP246BoxCellTests -v
```

- [x] **Step 3: Implement full-box source and gap enclosure**

Build

```python
parameter_generator = generator + sum(D_j * X_j for j in range(3))
```

in Arb.  Compute the full-box row-norm displacement and the full multiplier
domain displacement.  Set

```python
cell_gap = nextafter(
    reference_gap - generator_displacement - lambda_domain_displacement,
    -inf,
)
```

and reject a nonpositive gap.  Use this same gap for the Newton denominator,
base residual, every directional derivative, and every length tail.

- [x] **Step 4: Implement one Newton graph plus 15 derivative jets**

The base root is solved once per box.  Reuse its Newton image and susceptibility
for each normalized direction.  Reconstruct the cell tensor and expose only
`p246_box_cell_enclosed=1`.

- [x] **Step 5: Verify cell tests and adjacent P2 regression**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python -m unittest \
  tests.test_chapter6_wlc_arb_p246_ball \
  tests.test_chapter6_wlc_arb_p2_segment \
  tests.test_chapter6_wlc_arb_fixed_mass_p2 -v
```

- [x] **Step 6: Commit Task 4 exact files**

```bash
git add src/chromonic/chapter6_wlc_arb_p246_ball.py \
  tests/test_chapter6_wlc_arb_p246_ball.py
git commit -m "feat: add Chapter 6 P246 box cells"
```

### Task 5: Adaptive physical-ball cover and source-specific tube

**Files:**
- Modify: `src/chromonic/chapter6_wlc_arb_p246_ball.py`
- Modify: `tests/test_chapter6_wlc_arb_p246_ball.py`
- Create: `scripts/check_chapter6_wlc_arb_p246_ball.py`
- Create: `tests/test_check_chapter6_wlc_arb_p246_ball.py`
- Create: `research_log/2026-07-18-chapter6-wlc-arb-p246-ball.md`

**Interfaces:**
- Produces: `Chapter6ArbP246BallTube`.
- Produces `evaluate_chapter6_arb_p246_ball_tube(...)` with the center
  certificate, source matrices, physical radius, reference gap, allowance,
  anisotropic cover settings, cutoff, and precision arguments.

- [ ] **Step 1: Write failing geometry and cover tests**

Test exact box/ball intersection for the origin, axes, tangent faces, outside
corners, and all eight octants.  Require every point in a dense diagnostic
surface set to belong to at least one retained box, while the actual proof gate
uses exact interval endpoint coverage rather than sampling.

- [ ] **Step 2: Implement deterministic anisotropic cover**

Partition `[-r_E,r_E]^3`, discard boxes with

```python
sum(min_abs(interval) ** 2 for interval in coordinates) > r_E ** 2,
```

and refine only failed intersecting boxes.  Record parent/child relationships,
depth, failure reason, and exact adjacency.  The union of all accepted and
pending intersecting leaves must be checked against the original partition;
no failed leaf may disappear from the ledger.

- [ ] **Step 3: Add tube and budget gates**

Require every retained leaf to close, then set

```python
M4 = max(cell.frobenius_upper for cell in cells)
charge = outward_product(M4, physical_energy_radius)
remaining = downward(allowance - charge)
```

The generic tube may set `p246_ball_tensor_tube_enclosed=1` but must leave
`source_specific_p246_ball_certified=0`.

- [ ] **Step 4: Implement authoritative checker**

Full mode rebuilds the L60 source, occupation gap, live directions, energy
radius, and finite allowance.  It independently validates every source and
cover identity before promoting only
`source_specific_p246_ball_certified=1`.  Smoke mode keeps that flag false.

- [ ] **Step 5: Run mesh refinement and record the exact outcome**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python \
  scripts/check_chapter6_wlc_arb_p246_ball.py --mode full
```

If the declared maximum depth does not close, record the exact failed cells and
keep the source-specific flag false.  Do not replace failure with a larger
allowance or a sampled direction claim.

- [ ] **Step 6: Commit and push the ball package**

```bash
git add src/chromonic/chapter6_wlc_arb_p246_ball.py \
  tests/test_chapter6_wlc_arb_p246_ball.py \
  scripts/check_chapter6_wlc_arb_p246_ball.py \
  tests/test_check_chapter6_wlc_arb_p246_ball.py \
  research_log/2026-07-18-chapter6-wlc-arb-p246-ball.md
git commit -m "feat: certify Chapter 6 P246 ball tube"
git push origin feat/chapter5-annealed-coexistence
```

### Task 6: Integrated validation and next-tail ledger

**Files:**
- Modify: `research_log/2026-07-18-chapter6-wlc-arb-p246-ball.md`
- Modify only if the new checker proves the corresponding status:
  `docs/open-problems.md`

**Interfaces:**
- No new code interface.
- Produces a precise ledger separating P246 retained modes from `P8-L60` and
  continuum angular tails.

- [ ] **Step 1: Run complete Flint and base regression suites**

```bash
PYTHONPATH=src /tmp/chromonic-arb-venv/bin/python -m unittest \
  tests.test_chapter6_wlc_arb_block_jet \
  tests.test_chapter6_wlc_arb_fixed_mass_p2 \
  tests.test_chapter6_wlc_arb_p2_segment \
  tests.test_chapter6_wlc_arb_symmetric_tensor \
  tests.test_chapter6_wlc_arb_directional_jet \
  tests.test_chapter6_wlc_arb_p246_center \
  tests.test_chapter6_wlc_arb_p246_ball -v

PYTHONPATH=src python3 -m pytest -q \
  tests/test_chapter6_wlc_arb_*.py \
  tests/test_check_chapter6_wlc_arb_*.py
```

- [ ] **Step 2: Run static validation**

```bash
PYTHONPYCACHEPREFIX=/tmp/chromonic-pyc PYTHONPATH=src \
  /tmp/chromonic-arb-venv/bin/python -m py_compile \
  src/chromonic/chapter6_wlc_arb_*.py \
  scripts/check_chapter6_wlc_arb_*.py
git diff --check
```

- [ ] **Step 3: Perform independent claim-boundary review**

Review source linkage, exact frame inversion, ball coverage, cell gaps,
outward arithmetic, all-length tails, and false broader flags.  Fix every
Critical or Important finding and rerun the affected tests.

- [ ] **Step 4: Write the next exact theorem target**

State that a successful P246 result controls only the first three retained
even modes.  The next package must bound `P8-L60`, transfer the finite angular
cutoff, and only then consider `finite_low_tensor_certified`.

- [ ] **Step 5: Commit and push exact ledger files**

```bash
git add research_log/2026-07-18-chapter6-wlc-arb-p246-ball.md
git commit -m "docs: record Chapter 6 P246 tensor closure"
git push origin feat/chapter5-annealed-coexistence
```
