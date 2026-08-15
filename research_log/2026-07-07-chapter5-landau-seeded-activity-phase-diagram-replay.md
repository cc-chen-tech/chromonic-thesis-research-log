# Chapter 5 Landau-Seeded Activity Phase-Diagram Replay

## Question

The activity-dependent stacking response,

```text
J_eff,N(a) = 1.4 + 3.49165894167e-06
             + 1.41149987654e-07 log(a/1),
```

closes the derivative ledger. The next requirement for the Chapter 5
coexistence problem is to expose the associated phase-state quantities:

```text
activity, J_eff,N, density, phase fraction, L_I, L_N, fractionation.
```

This is the low-order phase-diagram interface before attempting a full
parent-binodal or cloud-shadow continuation.

## Implementation

Added:

```text
Chapter5LandauSeededActivityPhaseDiagramReplay
diagnose_chapter5_landau_seeded_activity_phase_diagram_replay(...)
scripts/check_chapter5_landau_seeded_activity_phase_diagram_replay.py
```

The diagnostic reuses the already closed Landau-seeded low-order roots and
records the phase-state outputs controlled by `J_eff,N(a)`.

## Command

```bash
PYTHONPATH=src:. python3 scripts/check_chapter5_landau_seeded_activity_phase_diagram_replay.py
```

## Output

```text
chapter5_landau_seeded_activity_phase_diagram_replay
replay_kind=activity_stacking_low_order_phase_diagram_replay
max_replayed_residual=2.69269051365e-11
max_total_shift_error=6.77626357803e-21

reduced_distance  activity       J_eff_N        aggregate_density  phase_fraction  L_I           L_N           fractionation_ratio  max_residual
0.002             1              1.40000349166  1.81047746042      0.37            1.10468076198 1.10468132847 1.00000051281        4.58741036694e-13
0.005             1.12465968548  1.40000350824  1.81158295171      0.37            1.1040058461  1.1040085772  1.0000024738         2.69269051365e-11
0.01              1.96668435053  1.40000358713  1.81341122674      0.37            1.10288997031 1.10290032257 1.00000938648        1.24250880851e-12
0.02              100            1.40000414168  1.81701503487      0.37            1.10069147376 1.10073169926 1.00003654567        3.33750225807e-14
```

## Interpretation

The current low-order phase table shows a controlled activity-driven trend:

```text
J_eff,N increases:          1.40000349166 -> 1.40000414168
aggregate density increases: 1.81047746042 -> 1.81701503487
fractionation increases:     1.00000051281 -> 1.00003654567
```

The residual remains below `2.7e-11`, and the activity-stacking shift still
reconstructs the required length channel to `6.8e-21`.

This is not yet the full Chapter 5 binodal. It is a reproducible low-order
phase-diagram interface: a future full solve must promote this table from fixed
phase fraction and near-critical branch points to a parent-binodal or
cloud-shadow root with phase fraction and parent density determined by
chemical-potential equality, pressure equality, and lever rules.

## Next Step

Use this table as the continuation seed for either:

```text
parent-binodal root:
  unknowns = parent density, phase fraction, rho_l^I, rho_l^N, ODF_N

cloud-shadow root:
  unknowns = cloud density, shadow density, shadow length distribution, ODF_N
```

with `J_eff,N(a)` replacing the previous naked `k_N(a)` molecular channel.
