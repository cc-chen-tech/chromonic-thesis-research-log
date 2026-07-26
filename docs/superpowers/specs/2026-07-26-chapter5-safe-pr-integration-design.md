# Chapter 5 Safe PR Integration Design

## Goal

Integrate the mature Chapter 5 work from PRs #9 and #10 into
`feat/chapter5-annealed-coexistence` without promoting numerical diagnostics
into rigorous global uniqueness claims.

## Scope

The integration has two stages.

### Stage 1: PR #9

PR #9 retains its fixed-finite-angular-basis common-tangent reduction and
high-rigidity continuation. Before merge:

1. Add an off-shell regression test for
   `d F_bar / d w_2 = -rho (d f_2 / d w_2)_constrained R_2`.
   The test must use a finite nonzero `R_2`, so a sign or scale error cannot
   pass merely because both sides vanish at a stationary root.
2. Add `initial_persistence_length` to the rigid-continuation public API.
   Validate that it is finite and positive, and use it as the source value for
   adaptive logarithmic subdivision.
3. Validate public solver controls before continuation and allow configuration
   errors to remain `ValueError`; only genuine numerical solve failures may be
   recorded as lost-branch attempts.
4. Replace the manuscript and research-log phrase “independently
   reconstructs” with “independently reevaluates” unless the checker starts
   from a deliberately perturbed state and demonstrates residual reduction.

These changes do not enlarge the scientific claim. PR #9 remains an exact
implicit finite-amplitude reduction at fixed angular basis, conditional on
tail normalizability and local nondegeneracy.

### Stage 2: PR #10

PR #10 retains the complete square coexistence residual, its finite-modal
Jacobian, and numerical nondegeneracy at the nine retained endpoints.

The bounded branch enumerator is changed to fail closed:

1. Distinct disjoint root-enclosing cells must never be merged merely because
   their numerical root centers are close.
2. Ordinary binary64 interval-like arithmetic must not produce a rigorous
   Krawczyk or coverage certificate. Its outputs are numerical diagnostics
   only.
3. `coverage_complete`, `interval_enclosed`, uniform-local-uniqueness, and
   bounded-global-uniqueness claims remain false unless a future
   directed-rounding backend supplies rigorous residual and Jacobian
   enclosures.
4. The paper builder must verify the exact authoritative persistence-length
   schedule `(10, 20, 30, 50, 70, 100, 150, 200, 300)`, not merely a row count
   of nine.
5. Documentation must describe the bounded-domain search in the actual solver
   coordinates and must not identify it with the full physical domain.

No Arb Krawczyk implementation is added in this integration. That is a
separate theorem-strengthening project.

## Error Handling

- Invalid thermodynamic or numerical controls raise `ValueError` at the public
  API boundary.
- Numerical continuation failures remain structured
  `Chapter5WLCContinuationFailure` records with their attempt trace.
- Missing rigorous interval arithmetic yields an explicit unavailable or
  diagnostic status. It must never silently become a positive uniqueness
  certificate.

## Testing

All behavior changes follow red-green testing:

- an off-shell constrained-free-energy identity test;
- an initial-persistence subdivision test;
- an invalid-control error-preservation test;
- a close, distinct two-root regression test;
- a test that binary64 interval callbacks cannot promote rigorous coverage;
- exact endpoint-schedule builder tests for duplicate, missing, and reordered
  rows.

Each PR must pass its focused Chapter 5 tests, authoritative checkers,
deterministic paper build, `git diff --check`, and the full repository test
suite before merge. Skips and warnings are reported rather than hidden.

## Merge Sequence

1. Fix, verify, push, mark ready, and merge PR #9 into
   `feat/chapter5-annealed-coexistence`.
2. Incorporate the updated #9 history into `feat/chapter5-binodal-certificates`
   without rewriting shared remote history.
3. Fix and verify PR #10, retarget it to
   `feat/chapter5-annealed-coexistence`, then mark ready and merge it.
4. Leave PRs #11 and #12 open as drafts. They contain active work whose theorem
   boundaries are not yet closed.

## Success Criteria

- PRs #9 and #10 are merged into the true Chapter 5 mainline branch.
- No rigorous global or uniform uniqueness flag is promoted by ordinary
  floating-point arithmetic.
- The nine endpoint calculations and local numerical nondegeneracy evidence
  remain reproducible.
- The user's dirty primary worktree is unchanged by the integration work.
