# Mrad Chi Eff Diagnostic

The Mrad crowding source has now been turned into a small Flory-Huggins
diagnostic. This is the first code-facing solvent/crowding scaffold after the
observable-source routing work.

## Formulas

For solute lattice size `N1` and solvent lattice size `N2`, the exact
Flory-Huggins critical value is:

```text
chi_c = 0.5 * (1/sqrt(N1) + 1/sqrt(N2))^2
```

For the Mrad large-solute case with `N2 = 1`, the approximation recorded in the
paper is:

```text
chi_app = 0.5 + 1/sqrt(N1)
```

The diagnostic margin is:

```text
phase_separation_margin = chi_eff - chi_c
```

## Command

```bash
PYTHONPATH=src python3 scripts/check_mrad_chi_eff_diagnostic.py
```

## Current Output

For `N1 = 100` and `N2 = 1`, the scaffold reports:

```text
chi_eff  chi_critical  chi_app  phase_separation_margin  is_phase_separating
0.92     0.605         0.6      0.315                    True
0.955    0.605         0.6      0.35                     True
```

## Interpretation

This is not yet a Chapter 5 correction term. It is a separate
phase-separation/crowding diagnostic. The next step, if needed, is to decide how
`chi_eff - chi_c` should influence the aggregate free energy:

1. keep it as a phase-separation label only,
2. map it to an external length-dependent log-factor shape,
3. or add a separate two-phase Flory-Huggins free-energy term.
