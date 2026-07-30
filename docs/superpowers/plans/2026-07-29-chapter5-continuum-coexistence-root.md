# Chapter 5 continuous-angle coexistence root implementation plan

## Current status

- Stage A is closed: the typed P20--S24 bridge verifies strict density and
  multiplier overlap, tail normalizability, endpoint separation, and the
  exact lever-rule reduction while leaving every continuum-root gate false.
- Stage B has closed the ten-ray retained-low center response over
  `rho_N +/- 1e-6`, propagated the same interval through the correlated high
  comparison, and analytically transferred the retained-low response over
  the full density--source product rectangle.  Exact density scaling also
  closes the complete high response and a typed source tube of half-width
  `9e-7`, strictly inside the P20 root box.  A sufficiently sharp multiplier
  image and the thermodynamic transfer remain open.
- Stage C has fixed the off-shell identity: pressure is not stationary after
  eliminating the fixed-mass multiplier.  Multiplier and pressure transfer
  must therefore be enclosed together.  That joint transfer remains open.

## Stage A: close and audit the interfaces

1. Add failing tests for a typed P20--S24 compatibility ledger.
2. Require the real finite-modal local-root certificate, S24 provenance,
   strict density/multiplier overlap, positive endpoint gap, and exact lever
   reduction.
3. Reject mismatched parameters, point evidence presented as a density tube,
   or thermodynamic flags without typed interval evidence.
4. Add a checker that reconstructs P20 and S24 and prints every still-open
   gate.

## Stage B: parameterize the continuous nematic source

1. Add density as an interval parameter to the S24 source residual.
2. Enclose density derivatives of the low source, high source, and physical
   multiplier.
3. Prove an interval-Newton source tube over a nonzero `rho_N` interval
   contained in the P20 root box.
4. Record the exact source, evaluator, and checkpoint hashes.

## Stage C: transfer thermodynamics and certify the joint root

1. Derive Arb intervals for the continuous corrections to nematic free energy,
   physical multiplier, and osmotic pressure.
2. Insert their value and Jacobian intervals into the P20 coexistence box.
3. Run Krawczyk on the corrected joint residual.
4. Append the affine parent lever row and certify its nonzero Jacobian.
5. Only then emit `continuous_coexistence_root_certified=true`.

## Stage D: a short persistence interval

1. Add log-`l_p` derivatives to the source tube and thermodynamic transfer.
2. Build overlapping predictor-corrector tubes near `l_p=10`.
3. Fail closed on every uncovered interval.

## Verification

Every stage runs under `PYTHONWARNINGS=error` and includes focused tests,
the authoritative checker, the existing P20 local-root checker, the S24
source checker, the exact parent checker, and the Chapter 5 paper builder.
