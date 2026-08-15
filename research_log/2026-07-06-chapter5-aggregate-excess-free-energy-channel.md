# Chapter 5 Aggregate-Excess Free-Energy Channel

## Question

The full-length affine reservoir target decomposes the nematic chemical
potential correction into:

```text
a_N + k_N l
```

The `k_N l` part already had a phase-state free-energy channel through the
molecular excess term. The constant `a_N` part was still only a residual
diagnostic. This pass moves it into the same thermodynamic ledger.

## Free-Energy Term

Add a phase-specific aggregate standard-potential term:

```text
f_agg = a_alpha sum_l rho_{alpha,l}
```

Then:

```text
mu_{alpha,l} -> mu_{alpha,l} + a_alpha
Pi_alpha = sum_l rho_l mu_l - f
```

so the pressure is unchanged because the term is homogeneous of degree one in
aggregate density.

For the parent-binodal residual convention:

```text
Delta mu_l = mu_l^I - mu_l^N
Delta Pi = Pi_I - Pi_N
```

a nematic aggregate excess coefficient shifts:

```text
Delta mu_l -> Delta mu_l - a_N
```

without shifting `Delta Pi`.

## Result

The calibrated full-length affine reservoir controls now close the actual
phase-state ledger, not only a postprocessed residual vector. At the standard
nontrivial parent-binodal/modal point, passing:

```text
a_N = calibrated aggregate coefficient
k_N = calibrated molecular coefficient
omega_N = calibrated osmotic offset
```

into the nematic phase state gives:

```text
max_chemical_potential_residual < 1e-5
abs(pressure_residual) < 1e-14
max_lever_rule_residual < 1e-14
```

## Interpretation

This is a stricter thermodynamic closure than the previous affine residual
diagnostic. The required three reservoir responses:

```text
a_N(z), k_N(z), omega_N(z)
```

now all correspond to explicit terms in the `F -> mu_l, Pi` interface:

- `a_N`: aggregate standard-potential / solvation offset;
- `k_N`: length-proportional molecular or stacking shift;
- `omega_N`: solvent/counterion grand-potential offset.

This still does not derive the reservoir model. It makes the target derivation
well-posed inside the coexistence machinery.

## Verification

```text
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "aggregate_excess or affine_reservoir_calibration"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "phase_state_from_densities or aggregate_excess or molecular_excess or osmotic_offset or parent_binodal or affine_reservoir or molecular_osmotic or low_order_density_fraction_residual"
```

Results:

- `2 passed, 85 deselected`
- `29 passed, 58 deselected`
