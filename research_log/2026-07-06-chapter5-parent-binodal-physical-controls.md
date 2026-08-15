# Chapter 5 Parent-Binodal Physical Controls

The combined parent-binodal/modal residual now exposes the phase-specific
molecular and osmotic closure terms that already existed in the phase-state
free-energy ledger.

The new control parameters are:

- `isotropic_molecular_excess_coefficient`
- `nematic_molecular_excess_coefficient`
- `isotropic_molecular_excess_quadratic_coefficient`
- `nematic_molecular_excess_quadratic_coefficient`
- `isotropic_osmotic_offset_free_energy_density`
- `nematic_osmotic_offset_free_energy_density`

They are passed through both
`evaluate_chapter5_parent_binodal_residual_from_log_state(...)` and
`evaluate_chapter5_parent_binodal_modal_residual_from_log_state(...)`, and the
two finite-difference solvers forward the same controls during Jacobian
evaluation.

Sign convention check:

- The parent-binodal chemical residual is `mu_l^I - mu_l^N`.
- A nematic linear molecular excess `k_N sum_l rho_l^N l` shifts the residual
  by `-k_N l`.
- The parent-binodal pressure residual is `Pi_I - Pi_N`.
- A nematic osmotic free-energy offset `omega_N` shifts the nematic pressure by
  `-omega_N`, so the residual shifts by `+omega_N`.

This is not yet a new physical binodal result. These controls give the
combined root problem the physical channels needed for the next solve, but
they do not by themselves repair the old boundary failure: chemical-potential
and pressure blocks can move, while the length-resolved lever rule still
requires an interior phase fraction, compatible parent distribution, or a
cloud-shadow continuation setup.

Verification:

```text
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "parent_binodal_log_state or modal_residual_appends"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "parent_binodal or molecular_osmotic or osmotic_offset_closes or low_order_density_fraction_residual"
```

Results:

- `3 passed, 81 deselected`
- `22 passed, 62 deselected`
