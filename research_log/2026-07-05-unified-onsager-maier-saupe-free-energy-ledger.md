# Unified Onsager and Maier-Saupe Free-Energy Ledger

## Question

The thesis treats Maier-Saupe attraction and Onsager excluded volume mostly as
separate models. The unresolved step is to put them into one free-energy object
so their signs and length dependence can be compared directly.

## First Unified Ledger

For a finite aggregate length distribution `rho_l` and a shared axisymmetric
ODF `f`, the implemented first ledger is:

```text
F / kT
  = F_stack
  + F_mix
  + F_orient
  + F_excluded
  + F_meanfield
```

with:

```text
F_stack = beta J sum_l rho_l

F_mix = sum_l rho_l (log rho_l - 1)

F_orient = (sum_l rho_l) integral f(mu) log f(mu) dmu

F_excluded = D L0^2 <|sin gamma|>_f (sum_l l rho_l)^2

F_meanfield = -1/2 epsilon (sum_l l rho_l)^2 S[f]^2.
```

The excluded-volume expression comes from:

```text
1/2 sum_l sum_m rho_l rho_m
  2 (l L0) (m L0) D <|sin gamma|>_f.
```

## Sign Boundary

The useful sign audit is:

```text
Onsager excluded volume:
  positive, penalizes molecular density and angular disorder through <|sin gamma|>

Maier-Saupe mean field:
  negative for epsilon > 0 and S != 0, favors aligned dense nematic states
```

Therefore a Maier-Saupe attraction should not be used as an unnamed patch for
the Chapter 5 coexistence residual. It has the opposite physical meaning from a
positive nematic length penalty unless its length-resolved chemical-potential
derivative is checked explicitly.

## Boundary

This is a ledger, not yet a binodal solver. The next step is to differentiate
this free energy with respect to `rho_l` and phase variables, then insert the
result into the same `F -> mu, Pi` coexistence interface used by the Chapter 5
work.
