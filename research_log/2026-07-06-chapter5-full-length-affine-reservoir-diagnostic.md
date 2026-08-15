# Chapter 5 Full-Length Affine Reservoir Diagnostic

## Question

The one-latent cloud/shadow roots close only the constant and linear
projections of the chemical-potential residual. For the Chapter 5
length-fractionation problem, that is only defensible if the full
length-resolved residual is almost affine in aggregate length.

The diagnostic introduced here tests exactly that. Given a full
parent-binodal residual with convention:

```text
Delta mu_l = mu_l^I - mu_l^N
Delta Pi = Pi_I - Pi_N
```

it fits:

```text
Delta mu_l ~= a_N + k_N l
omega_N = -Delta Pi
```

where `a_N` is a nematic aggregate standard-potential/reservoir term,
`k_N` is the length-proportional molecular/stacking reservoir term, and
`omega_N` is the nematic osmotic grand-potential offset.

## Result

At the standard nontrivial parent-binodal/modal test point:

```text
chapter5_parent_binodal_affine_reservoir
nematic_aggregate_excess_coefficient = -0.100084294918
nematic_molecular_excess_coefficient = 0.000661912462766
nematic_osmotic_offset_free_energy_density = 0.2
max_corrected_chemical_potential_residual = 9.03702655528e-07
corrected_pressure_residual = 0
max_corrected_binodal_residual = 9.03702655528e-07
```

The uncorrected full chemical-potential residual was about `9.94e-2`, so the
affine reservoir removes essentially all of the full length-resolved mismatch
at this point. The remaining non-affine part is below `1e-6`.

## Interpretation

This makes the earlier low-order cloud/shadow closure more credible: at least
for this branch point, closing the constant and linear chemical-potential
projection is not hiding a large nonlinear-in-length residual.

It also sharpens the physical mechanism target. A predictive reservoir model
must explain three coupled outputs, not only the length-proportional stacking
shift:

```text
a_N(z)       aggregate standard-potential / solvation offset
k_N(z)       molecular or stacking shift
omega_N(z)   osmotic grand-potential offset
```

A free `a_N, k_N, omega_N` calibration is not a theory of the phase diagram.
The next step is to derive or constrain these three responses from a
solvent/counterion/crowding free energy, then continue the cloud/shadow roots
across density and branch parameters.

## Verification

```text
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py scripts/check_chapter5_parent_binodal_affine_reservoir.py
PYTHONPATH=src python3 scripts/check_chapter5_parent_binodal_affine_reservoir.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "affine_reservoir or parent_binodal_log_state or modal_residual_appends"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "parent_binodal or affine_reservoir or molecular_osmotic or osmotic_offset_closes or low_order_density_fraction_residual"
```

Results:

- `4 passed, 81 deselected`
- `23 passed, 62 deselected`
