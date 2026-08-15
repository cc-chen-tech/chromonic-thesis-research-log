# Unified Onsager/Maier-Saupe length-trend scan

## Purpose

The thesis treats Onsager excluded-volume and Maier-Saupe mean-field attraction
mostly as separate mechanisms. The unresolved physical question is how they
combine to decide whether longer aggregates are penalized or favored.

This diagnostic keeps a fixed ODF and writes the length-linear part of the
chemical potential as

```text
Delta mu_l = [a_excl + a_MS] l + length-independent terms,
```

where

```text
a_excl = 2 D L0^2 <|sin gamma|> rho_mol,
a_MS   = -U rho_mol S^2.
```

The crossover is therefore

```text
U_c = 2 D L0^2 <|sin gamma|> / S^2.
```

## Diagnostic

Script:

```text
PYTHONPATH=src:. python scripts/check_unified_onsager_maier_saupe_length_trend_scan.py
```

Output:

```text
unified_onsager_maier_saupe_length_trend_scan
critical_maier_saupe_strength=0.327046061891
predicted_zero_strength=0.327046061891
crossover_bracket=(0.25, 0.5)
minimum_scanned_strength_favoring_long_aggregates=0.5
U,excluded_slope,meanfield_slope,net_slope,trend,dominant
0,0.143675963427,-0,0.143675963427,long_aggregates_penalized,excluded_volume
0.25,0.143675963427,-0.109828538063,0.0338474253638,long_aggregates_penalized,excluded_volume
0.5,0.143675963427,-0.219657076126,-0.0759811126991,long_aggregates_favored,maier_saupe
1,0.143675963427,-0.439314152252,-0.295638188825,long_aggregates_favored,maier_saupe
2,0.143675963427,-0.878628304503,-0.734952341076,long_aggregates_favored,maier_saupe
```

## Interpretation

At this representative ordered ODF, Onsager excluded volume contributes a
positive length slope:

```text
a_excl = 0.143675963427.
```

This penalizes long aggregates. Maier-Saupe attraction contributes a negative
length slope proportional to `U`:

```text
a_MS(U=0.25) = -0.109828538063,
a_MS(U=0.5)  = -0.219657076126.
```

The sign flips at

```text
U_c = 0.327046061891.
```

Thus the unified free energy gives a concrete criterion:

- `U < U_c`: excluded volume dominates, long aggregates are penalized;
- `U > U_c`: Maier-Saupe attraction dominates, long aggregates are favored.

This is not yet a full phase diagram because the ODF and phase densities are
held fixed. It is the local mechanism ledger needed before coupling this
unified free energy into the Chapter 5/6 binodal solvers.
