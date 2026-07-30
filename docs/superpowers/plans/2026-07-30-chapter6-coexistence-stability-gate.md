# Chapter 6 Coexistence Stability Gate Implementation Plan

**Goal:** Attach the completed finite P10/P12 C1 certificate to the exact
Chapter 5 coexistence source as an explicit post-solution admissibility gate.

**Architecture:** Keep the thermodynamic solver and stability artifacts
unchanged. Add a pure theorem ledger that conjunctively checks coexistence,
source identity, artifact integrity, and C1 margin. Add a checker whose smoke
mode is framework-only and whose full mode recomputes the authoritative
source identity and replays immutable artifacts.

**Tech Stack:** Python 3.12, NumPy, pytest, existing Chapter 5 infinite-length
coexistence solver, existing Chapter 6 artifact checkers.

## Constraints

- Base on frozen PR #23 head `f6c204f71e4e7502d99ec0ecd368079fcf19ec32`.
- Do not modify PR #23 or any certificate artifact.
- Do not start P14/P16 or another angular grid.
- Do not add thermodynamic terms already present in Chapter 5.
- Keep nonzero-high-base, continuum, full-sphere, global-selection, and
  modal-converged-binodal claims false.

### Task 1: Red tests for the theorem ledger

- [x] Add a closed synthetic row and one failure test per independent gate.
- [x] Confirm import failure.
- [x] Implement the pure finite theorem ledger.
- [x] Rerun focused tests.

### Task 2: Red tests for the checker

- [x] Add smoke-output and broad-claim tests.
- [x] Add injected full-row gate tests.
- [x] Implement smoke and authoritative checker paths.
- [x] Rerun focused tests.

### Task 3: Authoritative source and artifact replay

- [x] Solve the degree-12 Chapter 5 coexistence source.
- [x] Continue the same nematic density to the degree-60 certificate source.
- [x] Verify physical signature and density identity.
- [x] Replay P2468 integrity and 478-leaf P10/P12 C1 artifacts.
- [x] Record exact values and exit status.

### Task 4: Freeze the bounded theorem

- [ ] Add the research log and explicit claim boundary.
- [ ] Run focused tests, complete related Chapter 6 regressions, checker
  replay, and `git diff --check`.
- [ ] Commit and push the isolated branch.
- [ ] Open a draft follow-up PR stacked on PR #23 after clean-head
  verification.
