# Chapter 5 Affine Reservoir Branch Targets

## Question

The single-point full-length affine reservoir diagnostic showed that the
parent-binodal chemical-potential residual is almost exactly affine in length.
The next question is whether this remains true along a finite Chapter 5 branch,
and whether the required reservoir controls form a coherent trend.

Use the full length-resolved residual:

```text
Delta mu_l = mu_l^I - mu_l^N
Delta Pi = Pi_I - Pi_N
```

and fit:

```text
Delta mu_l ~= a_N + k_N l
omega_N = -Delta Pi
```

for each branch point.

## Result

For fixed phase densities:

```text
rho_I = 1.9
rho_N = 2.1
phi_N = 0.37
```

the branch scan gives:

```text
d_rho          <l>_N/<l>_I      a_N              k_N              omega_N
4.56936668591  1.00270600864   -0.100083458556  0.000661668226  0.2
4.95014724307  1.00501771136   -0.100083458409  0.002184462468  0.2
5.33092780022  1.00721839597   -0.100083458558  0.005118284641  0.2
5.71170835738  1.00899470273   -0.100083454063  0.009818883749  0.2
```

The maximum corrected full-length binodal residual after removing
`a_N + k_N l` and `omega_N` is:

```text
2.06640260458e-14
```

## Interpretation

This is stronger than the earlier projection-only check. Along this tested
branch, the full length-resolved chemical-potential mismatch is effectively
affine in `l`, so a reservoir model with an aggregate standard-potential
offset and a molecular/stacking offset is enough to represent the required
full-length chemical correction.

The trend is also physically useful:

- `k_N` increases monotonically as nematic length fractionation increases.
- `a_N` is nearly constant for this fixed-density scan.
- `omega_N` is constant here because the pressure mismatch is set by the fixed
  aggregate-density difference.

The remaining theory problem is now sharper: derive `a_N(z)`, `k_N(z)`, and
`omega_N(z)` from a solvent/counterion/crowding free-energy mechanism, then use
those functions in a cloud/shadow continuation rather than calibrating them
pointwise.

## Verification

```text
python3 -m py_compile src/chromonic/chapter5_residual.py tests/test_chapter5_residual.py scripts/scan_chapter5_parent_binodal_affine_reservoir_branch.py
PYTHONPATH=src python3 scripts/scan_chapter5_parent_binodal_affine_reservoir_branch.py
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "affine_reservoir_branch or affine_reservoir_calibration"
PYTHONPATH=src python3 -W error::RuntimeWarning -m pytest tests/test_chapter5_residual.py -k "parent_binodal or affine_reservoir or molecular_osmotic or osmotic_offset_closes or low_order_density_fraction_residual"
```

Results:

- `2 passed, 84 deselected`
- `24 passed, 62 deselected`
