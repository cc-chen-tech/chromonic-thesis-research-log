# Chapter 6 fixed-mass one-high transport implementation plan

1. Add order-one algebra tests for the fixed-mass envelope identity and the
   all-length one-high resolvent derivative.
2. Generalize the existing Arb correlated one-high jet implementation to
   order one without changing the order-three API.
3. Add tests for a shell comparison majorant, including exact selection-rule
   zeros, fail-closed spectral decay, and fixed-mass claim boundaries.
4. Implement the finite-shell plus infinite-tail comparison certificate.
5. Build an authoritative checker from the frozen Chapter 6 source,
   source-adjacent low-mode bounds, structured source tail, and normalized
   `P242` direction.
6. Run smoke and full checker modes. Keep the new theorem flag false unless
   the full Arb upper is below the frozen sharp Schur target.
7. If the target closes, update the research log, claim ledger, and
   manuscript with the exact theorem boundary.
8. Run focused tests, the complete Chapter 6 regression, paper tests,
   deterministic paper audit, `git diff --check`, and repeat the relevant
   checks from a clean detached checkout at the frozen head.

