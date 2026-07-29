# Chapter 5 Full-Sphere High-Response Tail Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Certify, or fail closed on, the complete degree-14-and-above full-sphere response tail at the baseline exact stationary source.

**Architecture:** A dimension-free addition-theorem envelope reduces every normalized real-harmonic insertion to one unit block-norm matrix. A small Arb Metzler comparison then bounds the all-length grand response uniformly, fixed-mass positivity transfers that bound to the physical response, and an exact Onsager shell sum converts it into a complete high-block trace and nonrotational continuum separation.

**Tech Stack:** Python 3.9, NumPy, python-flint/Arb, pytest, existing Chapter 5 S24/S28 certificate stack.

## Global Constraints

- Baseline controls remain `beta=1,J=0,d=1,U=0,l_p=10`.
- The first omitted full-sphere degree is exactly 14.
- Every scientific command runs with `PYTHONWARNINGS=error`.
- No finite cutoff trend substitutes for an outward enclosure.
- `continuum_high_tail_enclosed=true` requires `delta_tail<0.377207476411`.
- `continuum_goldstone_quotient` and `continuum_coercivity` remain false.
- The pre-existing untracked `tmp/` directory is never staged or removed.

---

### Task 1: Generalize the normalized insertion envelope to full-sphere harmonics

**Files:**
- Modify: `src/chromonic/chapter6_wlc_high_direction_hull.py`
- Modify: `tests/test_chapter6_wlc_high_direction_hull.py`

**Interfaces:**
- Consumes: `evaluate_chapter6_normalized_high_block_operator_envelope(*, high_multiplicity: int, block_count: int)`.
- Produces: `real_spherical_harmonic_addition_bound: bool` on `Chapter6NormalizedHighBlockOperatorEnvelope`.

- [ ] **Step 1: Write the failing addition-theorem tests**

Add tests that require the result to record both the real-harmonic addition
theorem and contractivity:

```python
def test_normalized_high_envelope_covers_every_real_spherical_order():
    result = evaluate_chapter6_normalized_high_block_operator_envelope(
        high_multiplicity=1,
        block_count=3,
    )
    assert result.closed
    assert result.real_spherical_harmonic_addition_bound
    assert result.single_direction_operator_norm_upper == 1.0
    np.testing.assert_array_equal(
        result.block_operator_norm_upper,
        np.ones((3, 3)),
    )


def test_normalized_high_envelope_rejects_missing_addition_theorem():
    result = replace(
        evaluate_chapter6_normalized_high_block_operator_envelope(
            high_multiplicity=1,
            block_count=3,
        ),
        real_spherical_harmonic_addition_bound=False,
    )
    assert not result.closed
```

- [ ] **Step 2: Run the focused tests and observe the missing field**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src \
  .venv/bin/python -m pytest -q \
  tests/test_chapter6_wlc_high_direction_hull.py
```

Expected: failure because the dataclass does not yet expose the
addition-theorem premise.

- [ ] **Step 3: Add the full-sphere premise**

Add the boolean field and require it in `closed`. Set it true in the
evaluator with the documented identity

```text
sum_(m=-l)^l Y_lm(u)^2 = 2l+1
```

for the real orthonormal basis. Update the docstring so the unit bound applies
to `Y_lm/sqrt(2l+1)`, not only to `P_l`.

- [ ] **Step 4: Re-run the focused tests**

Expected: every high-direction-hull test passes under warnings-as-errors.

- [ ] **Step 5: Commit**

```bash
git add src/chromonic/chapter6_wlc_high_direction_hull.py \
  tests/test_chapter6_wlc_high_direction_hull.py
git commit -m "generalize normalized high envelope to full sphere"
```

### Task 2: Add an Arb block grand-response majorant

**Files:**
- Create: `src/chromonic/chapter6_wlc_block_response_majorant.py`
- Create: `tests/test_chapter6_wlc_block_response_majorant.py`

**Interfaces:**
- Consumes: a symmetric Metzler base comparison, a nonnegative symmetric insertion block-norm matrix, activity, molecular density, endpoint block and precision.
- Produces:

```python
@dataclass(frozen=True)
class Chapter6ArbBlockGrandResponseMajorant:
    block_count: int
    endpoint_block_index: int
    precision_bits: int
    base_comparison_spectral_upper: float
    comparison_gap_lower: float
    normalized_grand_response_upper: float
    base_comparison_spectrum_enclosed: bool
    ordered_two_insertion_paths_enclosed: bool
    infinite_length_sum_certified: bool
    fixed_mass_dominated_by_grand_response: bool
    full_sphere_insertion_envelope_consumed: bool
    closed: bool
    status: str


def evaluate_chapter6_arb_block_grand_response_majorant(
    *,
    base_comparison_matrix: object,
    insertion_block_norm_matrix: object,
    endpoint_block_index: int,
    activity_prefactor: float,
    molecular_density: float,
    full_sphere_insertion_envelope_consumed: bool,
    precision_bits: int = 128,
) -> Chapter6ArbBlockGrandResponseMajorant
```

- [ ] **Step 1: Write scalar and two-block failing tests**

For a scalar base `[-tau]` and insertion `[h]`, compare the Arb result with

```python
q = math.exp(-tau)
expected = (
    activity
    / density
    * h**2
    * q
    * (1.0 + q)
    / (1.0 - q) ** 3
)
```

Require `result.normalized_grand_response_upper >= expected` and relative
overhead below `1e-10`. Add a two-block test that independently sums
matrix-exponential second derivatives through length 200 and is enclosed by
the Arb result.

- [ ] **Step 2: Write invalid-input and fail-closed tests**

Cover:

```python
[
    {"base_comparison_matrix": [[0.1]]},        # nondecaying
    {"insertion_block_norm_matrix": [[-1.0]]}, # negative norm entry
    {"endpoint_block_index": 2},               # out of range
    {"activity_prefactor": 0.0},
    {"molecular_density": math.nan},
    {"full_sphere_insertion_envelope_consumed": False},
]
```

The false full-sphere flag returns an open result; malformed numerical inputs
raise `TypeError` or `ValueError`.

- [ ] **Step 3: Run tests and verify they fail before implementation**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src \
  .venv/bin/python -m pytest -q \
  tests/test_chapter6_wlc_block_response_majorant.py
```

Expected: import failure for the new module.

- [ ] **Step 4: Implement the Arb comparison**

Use the existing validated symmetric comparison and spectral enclosure.
Convert the base and insertion matrices to Arb, then call
`evaluate_chapter6_arb_sparse_ordered_two_insertion_aggregate_series` with:

```python
common_generator_coefficient_blocks=(base_ball,)
first_direction_ball=insertion_ball
second_direction_ball=insertion_ball
output_row=endpoint_block_index
output_column=endpoint_block_index
```

For identical insertions, multiply the order-zero aggregate coefficient by
`2*activity/molecular_density`. Round the absolute upper endpoint outward.
Require the comparison spectral upper to be negative and record
`exp(-gap)<1`.

The fixed-mass domination flag is true because the fixed-mass covariance is
the grand covariance minus a positive rank-one Schur term.

- [ ] **Step 5: Run the new tests**

Expected: scalar, two-block, validation and false-premise tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/chromonic/chapter6_wlc_block_response_majorant.py \
  tests/test_chapter6_wlc_block_response_majorant.py
git commit -m "add Arb full-sphere block response majorant"
```

### Task 3: Add the directed full-sphere tail certificate

**Files:**
- Create: `src/chromonic/chapter5_wlc_full_sphere_tail.py`
- Create: `tests/test_chapter5_wlc_full_sphere_tail.py`

**Interfaces:**
- Consumes: S28 retained separation, Task 2 uniform response upper, exact Onsager tail inputs and enclosure flags.
- Produces:

```python
@dataclass(frozen=True)
class Chapter5WLCFullSphereHighTailCertificate:
    retained_maximum_degree: int
    first_high_degree: int
    molecular_density: float
    angular_excluded_scale: float
    retained_separation_lower_bound: float
    normalized_grand_response_upper: float
    onsager_shell_tail_upper: float
    physical_shell_weight_tail_upper: float
    high_response_trace_upper: float
    nonrotational_continuum_separation_lower_bound: float
    exact_onsager_tail_enclosed: bool
    uniform_full_sphere_response_enclosed: bool
    full_sphere_generator_comparison_enclosed: bool
    positive_fixed_mass_response_certified: bool
    continuum_high_tail_enclosed: bool
    continuum_goldstone_quotient: bool
    continuum_coercivity: bool
    status: str


def certify_chapter5_wlc_full_sphere_high_tail(
    *,
    retained_maximum_degree: int,
    molecular_density: float,
    angular_excluded_scale: float,
    retained_separation_lower_bound: float,
    normalized_grand_response_upper: float,
    exact_onsager_tail_enclosed: bool,
    uniform_full_sphere_response_enclosed: bool,
    full_sphere_generator_comparison_enclosed: bool,
    positive_fixed_mass_response_certified: bool,
    terminal_degree: int = 4096,
) -> Chapter5WLCFullSphereHighTailCertificate
```

- [ ] **Step 1: Write closing and no-go tests**

Require a synthetic response constant that gives:

```python
assert result.high_response_trace_upper < 0.1
assert result.nonrotational_continuum_separation_lower_bound > 0.2
assert result.continuum_high_tail_enclosed
assert not result.continuum_goldstone_quotient
assert not result.continuum_coercivity
```

Then increase the response constant until the trace exceeds the retained
separation and require:

```python
assert not result.continuum_high_tail_enclosed
assert result.status == "chapter5_wlc_full_sphere_high_tail_open"
```

- [ ] **Step 2: Add directed-arithmetic and invalid-control tests**

Independently recompute

```text
2*d*rho*tail.recurrence_tail_upper_bound
```

and require the stored physical shell tail to be no smaller. Reject odd or
too-small retained degree, nonpositive density/separation, negative response,
nonboolean flags, and a terminal degree not above the retained cutoff.

- [ ] **Step 3: Run tests and observe import failure**

Run the new test file under warnings-as-errors.

- [ ] **Step 4: Implement the pure certificate**

Call `chapter6_onsager_weighted_tail_bound(retained_maximum_degree)`. Use
`Decimal.from_float` with 100-digit `ROUND_CEILING` for:

```text
physical_tail = 2*d*rho*onsager_tail
trace_tail    = C_fs*physical_tail
separation    = gamma-trace_tail
```

Convert upper quantities with `nextafter(value, math.inf)` and the lower
separation with `nextafter(value, -math.inf)`. Close only when every premise is true and the
lower separation is strictly positive.

- [ ] **Step 5: Run tests**

Expected: all pure certificate tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/chromonic/chapter5_wlc_full_sphere_tail.py \
  tests/test_chapter5_wlc_full_sphere_tail.py
git commit -m "add full-sphere high-tail certificate"
```

### Task 4: Bind the production certificate to S24 and S28

**Files:**
- Modify: `scripts/check_chapter5_wlc_high_cubic_pilot.py`
- Create: `scripts/check_chapter5_wlc_full_sphere_high_tail.py`
- Create: `tests/test_check_chapter5_wlc_full_sphere_high_tail.py`

**Interfaces:**
- Consumes: S24 authoritative source completion, its reconstructed source-cross comparison, S28 retained lower bound, Tasks 1-3.
- Produces: a fail-closed production transcript with the exact markers in the design.

- [ ] **Step 1: Factor the S24 comparison evidence without changing its result**

Introduce:

```python
@dataclass(frozen=True)
class Chapter5WLCSourceRectangleComparisonEvidence:
    source_cache_signature: str
    base_comparison_matrix: np.ndarray
    activity_prefactor: float
    molecular_density: float
    source_rectangle_enclosed: bool
    source_support_exhausted: bool
    status: str


def _evaluate_source_rectangle_comparison_evidence(
) -> Chapter5WLCSourceRectangleComparisonEvidence
```

Factor the already executed `_source_cross_data` calculation from the
S24 full path. The existing S24 row must consume this same object, so the new
checker cannot drift to a second hard-coded comparison.

- [ ] **Step 2: Add S24 regression tests**

Require the existing S24 checker transcript and all existing focused tests to
remain byte-for-byte or numerically unchanged. Add a test that mutating the
source signature or setting `source_support_exhausted=False` makes the new
evidence object open.

- [ ] **Step 3: Write the new checker failure tests**

Use injected dataclasses to cover:

- missing S24 source enclosure;
- altered source signature;
- nondecaying base comparison;
- open Task 2 response;
- incomplete Onsager tail;
- inflated printed tail separation;
- `continuum_goldstone_quotient=true`;
- `continuum_coercivity=true`.

Every case returns exit 1 with one named `first_failed_gate`.

- [ ] **Step 4: Implement the production evaluator**

The evaluator must:

```python
source = source_checker._evaluate_full_row()
comparison = source_checker._evaluate_source_rectangle_comparison_evidence()
envelope = evaluate_chapter6_normalized_high_block_operator_envelope(
    high_multiplicity=1,
    block_count=len(comparison.base_comparison_matrix),
)
majorant = evaluate_chapter6_arb_block_grand_response_majorant(
    base_comparison_matrix=comparison.base_comparison_matrix,
    insertion_block_norm_matrix=envelope.block_operator_norm_upper,
    endpoint_block_index=0,
    activity_prefactor=comparison.activity_prefactor,
    molecular_density=comparison.molecular_density,
    full_sphere_insertion_envelope_consumed=envelope.closed,
)
tail = certify_chapter5_wlc_full_sphere_high_tail(
    retained_maximum_degree=12,
    molecular_density=comparison.molecular_density,
    angular_excluded_scale=1.0,
    retained_separation_lower_bound=0.377207476411,
    normalized_grand_response_upper=(
        majorant.normalized_grand_response_upper
    ),
    exact_onsager_tail_enclosed=True,
    uniform_full_sphere_response_enclosed=majorant.closed,
    full_sphere_generator_comparison_enclosed=False,
    positive_fixed_mass_response_certified=True,
)
```

The retained lower value must be parsed/replayed from the authoritative S28
evaluator, not independently typed in production code.

- [ ] **Step 5: Run the production checker**

Run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src \
  .venv/bin/python scripts/check_chapter5_wlc_full_sphere_high_tail.py
```

Accept either:

```text
continuum_high_tail_enclosed=true
```

with exit 0 and positive printed separation, or a documented comparison-route
no-go with `continuum_high_tail_enclosed=false`. Do not reinterpret a no-go as
a negative physical mode.

The implemented route produced the no-go outcome.  The S24 comparison is
axisymmetric and its uniform signed-order extension remains open, so the
full-sphere generator premise is false.  Even the optimistic direct reuse
gives response upper bound `317.9039` and candidate high trace `111.6378`,
far above the retained separation `0.3772075`.

- [ ] **Step 6: Commit**

```bash
git add scripts/check_chapter5_wlc_high_cubic_pilot.py \
  scripts/check_chapter5_wlc_full_sphere_high_tail.py \
  tests/test_check_chapter5_wlc_full_sphere_high_tail.py
git commit -m "bind full-sphere tail to continuum source"
```

### Task 5: Document, verify and publish the incremental result

**Files:**
- Create: `research_log/2026-07-28-chapter5-wlc-full-sphere-high-tail.md`
- Modify: `paper/chapter5-minimal/README.md`
- Modify: `paper/chapter5-minimal/manuscript.md`
- Modify: `paper/chapter5-minimal/claim-ledger.md`

**Interfaces:**
- Consumes: the exact production transcript from Task 4.
- Produces: claim S29 if the tail closes, or an explicit proof-route no-go with the high-tail marker remaining false.

- [ ] **Step 1: Write the research record**

Include the addition-theorem normalization, grand-to-fixed-mass inequality,
Arb comparison construction, shell-tail arithmetic, every production number,
and the exact rotational boundary.

- [ ] **Step 2: Update the paper package**

If the tail closes, state only:

```text
The degree-14-and-above response tail is enclosed, and every nonrotational
continuum signed-order block retains a positive separation.
```

Keep the exact continuum Goldstone quotient and final continuum coercivity
open. If the comparison is too loose, record only the no-go.

- [ ] **Step 3: Run focused verification**

Run all new tests plus the S24, S27 and S28 focused suites under
warnings-as-errors.

- [ ] **Step 4: Run authoritative checkers**

Run:

```bash
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/check_chapter5_wlc_high_cubic_pilot.py --mode full
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/check_chapter5_wlc_correlated_source_response.py
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/check_chapter5_wlc_full_sphere_high_tail.py
PYTHONWARNINGS=error PYTHONPATH=src .venv/bin/python \
  scripts/build_chapter5_minimal_paper.py --check
```

Require explicit exit 0 for every claimed positive certificate.

- [ ] **Step 5: Run the complete suite**

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONWARNINGS=error PYTHONPATH=src \
  .venv/bin/python -m pytest -q
```

- [ ] **Step 6: Freeze and publish**

Check `git diff --check`, stage only the declared files, commit, push, and
open a draft PR based on
`research/chapter5-gate6-correlated-source-response`. Report the frozen SHA,
every command and exit result, and the still-open Goldstone/coercivity
boundary.
