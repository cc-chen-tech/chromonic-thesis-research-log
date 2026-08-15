# Chapter 5 Near-Critical k_N Replay

## Question

The previous near-critical affine audit showed that the remaining I-N
chemical-potential residual is almost entirely length-linear:

```text
mu_l^N - mu_l^I ~= -k_N l.
```

This note checks whether the required `k_N` works when inserted into the real
Chapter 5 phase-state ledger as a nematic molecular excess term:

```text
F_missing,N = k_N sum_l l rho_l^N.
```

This is still not a physical derivation of `k_N`; it is a replay through the
actual `F -> mu_l, Pi` interface.

## Implementation

Added:

```text
diagnose_chapter5_near_critical_kN_replay(...)
```

The diagnostic:

1. computes the near-critical affine correction target;
2. rebuilds the isotropic phase state without correction;
3. rebuilds the nematic phase state with
   `molecular_excess_coefficient = k_N_required`;
4. re-evaluates the I-N coexistence residual.

Unlike the affine diagnostic, this replay deliberately does not insert the
constant `a_N` term. That tests whether the physically relevant molecular
channel alone is enough near the `P_2` threshold.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_near_critical_kN_replay.py
```

## Output

```text
chapter5_near_critical_kN_replay
critical_d_rho=3.80780557159
source_max_corrected_mu_residual=8.89005801483e-15
max_replayed_mu_residual=2.30429009207e-11
max_replayed_pressure_residual=3.5527136788e-15
max_replayed_global_molecule_residual=0

reduced_distance  d_rho          fractionation_ratio  k_N_replayed       mu_residual        pressure_residual
0.002             3.81542118273  1.00000051282        3.49165894367e-06  2.30429009207e-11 -3.5527136788e-15
0.005             3.82684459945  1.0000024738         3.50824289382e-06  5.55999690732e-13  0
0.01              3.8458836273   1.00000938648        3.58712560001e-06  8.52651282912e-14  0
0.02              3.88396168302  1.00003654567        4.14167865706e-06  4.6753712013e-12  -1.7763568394e-15
```

## Interpretation

The near-critical `k_N` target is not just a projection artifact. Replaying it
through the actual phase-state ledger closes the length-resolved
chemical-potential residual to `2.4e-11` scale, while leaving pressure
unchanged to floating-point precision.

This confirms that, near the `P_2` threshold, the missing I-N closure channel
can be represented by a pressure-neutral nematic molecular excess term:

```text
mu_l,N -> mu_l,N + k_N l
Pi_N unchanged.
```

The remaining problem is therefore a true phase-equilibrium problem:

```text
choose phase densities / cloud constraint / k_N source
so that mu_l equality, pressure equality, and lever rule close together.
```

## Next Step

Use `k_N` as an unknown or controlled physical parameter in a near-critical
cloud/root solve. Since the replay is pressure-neutral, any nonzero pressure
gap in a true density-varying cloud root must be handled by density selection,
finite-density excess, or a separate osmotic/solvent term, not by `k_N` alone.
