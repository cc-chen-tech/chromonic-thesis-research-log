# Chapter 5 Parent-Binodal Boundary Collapse

## Question

The nontrivial parent-binodal/modal root repeatedly reduces the
chemical-potential and modal-stationarity blocks, but collapses toward a phase
fraction boundary and leaves a lever-rule residual.  This note makes that
failure mode explicit, so it is not mistaken for an interior binodal.

## Diagnostic

The routing rule is:

```text
if phase fraction is near 0 or 1
and chemical potentials are closed
and modal stationarity is closed
and the lever rule is not closed:
    route to cloud/shadow problem
```

For this diagnostic, the pressure block is treated as a routing tolerance
rather than a final binodal tolerance, because the purpose is to decide whether
the next solve should be an interior parent-binodal root or a cloud/shadow root.

## Command

```bash
PYTHONPATH=src python3 scripts/check_chapter5_parent_binodal_boundary_collapse.py
```

## Output

```text
chapter5_parent_binodal_boundary_collapse
classification=cloud_limit_required
recommended_next_problem=isotropic_shadow_from_nematic_cloud
majority_phase=nematic
minority_phase=isotropic
nematic_fraction=0.996950176578
distance_to_nearest_boundary=0.00304982342172
boundary_hit=True
chemical_potential_closed=True
pressure_closed=True
lever_rule_closed=False
modal_stationarity_closed=True
max_chemical_potential_residual=1.85409021469e-10
pressure_residual=-0.00122208136345
max_lever_rule_residual=0.00913588687873
max_stationarity_residual=6.48370246381e-14
max_abs_residual=0.00913588687873
chapter5_cloud_shadow_boundary_residual
problem=isotropic_shadow_from_nematic_cloud
residual_kind=chemical_potential_pressure_no_lever_rule
cloud_phase=nematic
shadow_phase=isotropic
cloud_fraction_at_parent_boundary=0.996950176578
shadow_fraction_at_parent_boundary=0.00304982342172
cloud_mean_length=1.06840460093
shadow_mean_length=1.065592116
fractionation_ratio_shadow_over_cloud=0.99736758441
cloud_total_molecule_density=2.11852270472
shadow_total_molecule_density=2.11164363226
max_cloud_shadow_chemical_potential_residual=1.85409021469e-10
cloud_shadow_pressure_residual=0.00122208136345
cloud_shadow_max_abs_residual=0.00122208136345
max_parent_cloud_distribution_residual=0.00912516369401
chapter5_cloud_shadow_osmotic_pressure_closure
offset_phase=cloud
offset_phase_name=nematic
untouched_phase_name=isotropic
pressure_sign_convention=cloud_pressure_minus_shadow_pressure
required_osmotic_offset_free_energy_density=0.00122208136345
corrected_pressure_residual=0
max_corrected_chemical_potential_residual=1.85409021469e-10
max_corrected_cloud_shadow_residual=1.85409021469e-10
interpretation=positive_cloud_offset_lowers_cloud_pressure
```

## Interpretation

The current nontrivial parent-binodal/modal solve is not an interior I-N
binodal.  It has the structure of a boundary/cloud-limit solution:

- the nematic phase occupies essentially all of the mixture in the parent-root
  parameterization;
- length-resolved chemical potentials are closed to `1.9e-10`;
- nematic modal stationarity is closed to `6.5e-14`;
- the remaining dominant residual is the length-resolved lever rule
  (`9.1e-3`).

Therefore the next mathematical problem should be formulated as:

```text
nematic cloud + isotropic shadow
```

rather than continuing to force the same state into an interior
parent-binodal solver.

The sign matters.  Since `v_N = 0.99695`, the majority phase at the boundary is
nematic.  The appropriate cloud limit for this specific parent-root attempt is
therefore a nematic cloud with a vanishing isotropic shadow.  The older verbal
shortcut "isotropic cloud + nematic shadow" would correspond to the opposite
boundary, `v_N -> 0`.

## Consequence

This is progress toward the Chapter 5 I-N coexistence problem because it
separates two tasks that were previously conflated:

```text
interior parent binodal:
  solve phase fraction and length-resolved lever rule

cloud/shadow continuation:
  solve equality of pressure and chemical potential at vanishing minority phase
```

The new `Chapter5CloudShadowBoundaryResidual` performs that split.  It drops the
lever-rule block, keeps the length-resolved chemical-potential and pressure
blocks, and reports the parent-cloud distribution mismatch separately.  For this
state the reduced cloud/shadow residual is `1.22e-3`, much smaller than the
parent-binodal residual `9.14e-3`, showing that the remaining problem is pressure
closure for the correct cloud/shadow formulation rather than a failed ODF solve.

The pressure block has a clean thermodynamic target.  With the residual
convention `Pi_cloud - Pi_shadow`, a pure osmotic offset added to the cloud
free-energy density lowers the cloud pressure by the same amount and leaves
length-resolved chemical potentials unchanged.  Therefore this boundary state
would be closed, at the cloud/shadow-equality level, by a positive nematic-cloud
offset

```text
omega_cloud,N = 0.00122208136345.
```

After that offset, the remaining cloud/shadow equality residual is just the
chemical-potential residual `1.85e-10`.  This is not a microscopic derivation;
it is the next mechanism target for salt, counterion release/binding, crowding,
or solvent activity.
