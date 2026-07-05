# Chapter 5 Positive Penalty Branch Scan

## Question

The previous switch diagnostic applied one positive nematic penalty family at a
single Chapter 5 branch point. This note continues the same switched residual
diagnostic across several above-critical branch points.

This is not yet a full binodal solve. The total molecular density and nematic
fraction are still fixed. The purpose is narrower:

```text
track the required positive length penalty
track isotropic/nematic mean-length fractionation
track the residual curvature left by physical-shape penalty candidates
```

## Command

```bash
PYTHONPATH=src python3 scripts/scan_chapter5_positive_penalty_branch.py
```

## Output

```text
chapter5_positive_penalty_branch_scan
beta=1.0
stacking_energy=1.4
lmax=12
critical_d_rho=3.80780557159
total_molecule_density=2.13755890267
nematic_fraction=0.5
projection_tolerance=1e-08
branch_converged=True

kind	shape_parameter_name	shape_parameter	d_rho	target_linear_shift	isotropic_mean_length	nematic_mean_length	fractionation_ratio	low_order_converged	max_corrected_residual
linear_nematic_penalty	none	nan	4.56936668591	0.000661668225711	1.06776816488	1.07065755476	1.00270600864	True	1.37052305269e-12
linear_nematic_penalty	none	nan	4.95014724307	0.00218446246814	1.05398919744	1.05927781101	1.00501771136	True	1.47562340819e-10
linear_nematic_penalty	none	nan	5.33092780022	0.00511828464115	1.04274543436	1.05027238381	1.00721839597	True	5.58837698339e-13
linear_nematic_penalty	none	nan	5.71170835738	0.00981888374889	1.03361902833	1.04291612423	1.00899470273	True	4.49373360051e-09
screened_nematic_penalty	screening_length	64	4.56936668591	0.000661668225711	1.06776816488	1.07065755476	1.00270600864	True	9.60900989577e-05
screened_nematic_penalty	screening_length	64	4.95014724307	0.00218446246814	1.05398919744	1.05927781101	1.00501771136	True	0.000317236495919
screened_nematic_penalty	screening_length	64	5.33092780022	0.00511828464115	1.04274543436	1.05027238381	1.00721839597	True	0.000743297699969
screened_nematic_penalty	screening_length	64	5.71170835738	0.00981888374889	1.03361902833	1.04291612423	1.00899470273	True	0.00142594193642
surface_nematic_penalty	exponent	0.75	4.56936668591	0.000661668225711	1.06776816488	1.07065755476	1.00270600864	True	0.000366650580323
surface_nematic_penalty	exponent	0.75	4.95014724307	0.00218446246814	1.05398919744	1.05927781101	1.00501771136	True	0.0012104775402
surface_nematic_penalty	exponent	0.75	5.33092780022	0.00511828464115	1.04274543436	1.05027238381	1.00721839597	True	0.00283619789142
surface_nematic_penalty	exponent	0.75	5.71170835738	0.00981888374889	1.03361902833	1.04291612423	1.00899470273	True	0.0054409479626
```

## Interpretation

The required positive linear target increases along this above-critical branch:

```text
6.62e-4 -> 2.18e-3 -> 5.12e-3 -> 9.82e-3
```

The reduced fractionation trend is consistent across these points:

```text
<l>_N / <l>_I = 1.0027 -> 1.0050 -> 1.0072 -> 1.0090
```

So, in this scaffold, the nematic branch is enriched in longer aggregates. This
is still a branch diagnostic, not a final two-phase binodal, because phase
fraction and total density have not yet been solved simultaneously.

The physical-shape residuals grow with branch strength. For the best screened
candidate tested so far:

```text
screened l_s = 64 residual: 9.61e-5 -> 1.43e-3
```

For the surface-like candidate:

```text
surface p = 0.75 residual: 3.67e-4 -> 5.44e-3
```

Thus a fixed positive shape can close the constant/linear coexistence moments,
but it does not remain close to the exact finite-length linear surrogate as the
nematic branch strengthens.

## Boundary

This is the first reduced fractionation scaffold:

```text
input: continued single-phase isotropic/nematic branch diagnostics
fixed: total molecular density, nematic fraction
output: required positive penalty, residual curvature, mean-length split
```

The next mathematical step is to promote total density and phase fraction from
fixed inputs to unknowns in a finite root problem, while keeping the positive
correction family switchable. That is the first real binodal/fractionation root,
rather than a branch diagnostic.
